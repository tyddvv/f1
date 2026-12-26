//! PostgreSQL-style Hybrid / Grace Hash Join (`nodeHash.c`).
//!
//! Mirrors `src/backend/executor/nodeHash.c` and `nodeHashjoin.c`:
//! - **In-memory chained hash table** for batch 0 during the build phase.
//! - **Skew optimization**: keys identified as Most Common Values (MCVs) are
//!   placed in a dedicated in-memory skew hash table and are *never* spilled to
//!   disk, preventing skewed hot keys from causing repeated disk I/O.
//! - **Dynamic batch doubling (`ExecHashIncreaseNumBatches`)**: whenever the
//!   in-memory build table exceeds `work_mem_bytes`, `num_batches` doubles
//!   (1 -> 2 -> 4 -> ...) and entries belonging to batches `> 0` are spilled to
//!   temporary batch files on disk.
//! - **Multi-batch probe**: batch-0 and skew probe rows match immediately in
//!   memory; rows for batches `1..num_batches` are partitioned into probe spill
//!   files and joined one batch at a time.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

/// Maximum number of disk batches (matches power-of-two batching up to 1024).
const MAX_BATCHES: usize = 1024;

/// Default number of chained buckets in the in-memory batch-0 hash table.
const DEFAULT_BUCKETS: usize = 64;

#[derive(Debug, Clone)]
struct JoinEntry {
    hash: u64,
    key: Vec<u8>,
    payload: Vec<u8>,
}

/// Output record emitted by [`HybridHashJoin::probe`] for each matching pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinMatch {
    /// Join key bytes.
    pub key: Vec<u8>,
    /// Payload bytes from the build (inner) relation.
    pub build_payload: Vec<u8>,
    /// Payload bytes from the probe (outer) relation.
    pub probe_payload: Vec<u8>,
}

/// Runtime statistics describing how the hash join executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashJoinStats {
    /// Final number of batches (`1` means the entire build side fit in `work_mem`).
    pub num_batches: usize,
    /// Number of build rows kept in the in-memory skew table.
    pub skew_rows: usize,
    /// Number of build rows spilled to disk batches.
    pub spilled_build_rows: usize,
    /// Number of probe rows spilled to disk batches.
    pub spilled_probe_rows: usize,
}

/// Hybrid / Grace Hash Join with in-memory skew buckets and multi-batch disk
/// spilling (`nodeHash.c`).
pub struct HybridHashJoin {
    work_mem_bytes: usize,
    num_batches: usize,
    used_bytes: usize,
    buckets: Vec<Vec<JoinEntry>>,
    skew_keys: HashSet<Vec<u8>>,
    skew_buckets: Vec<Vec<JoinEntry>>,
    spill_dir: PathBuf,
    spilled_build_rows: usize,
    spilled_probe_rows: usize,
    skew_rows: usize,
}

impl HybridHashJoin {
    /// Creates a new `HybridHashJoin` with the given `work_mem_bytes` budget,
    /// temporary `spill_dir` for batch files, and optional `skew_keys` (MCVs)
    /// to keep pinned in memory.
    pub fn new(
        work_mem_bytes: usize,
        spill_dir: impl Into<PathBuf>,
        skew_keys: HashSet<Vec<u8>>,
    ) -> io::Result<Self> {
        let spill_dir = spill_dir.into();
        fs::create_dir_all(&spill_dir)?;

        let mut buckets = Vec::with_capacity(DEFAULT_BUCKETS);
        buckets.resize_with(DEFAULT_BUCKETS, Vec::new);

        let mut skew_buckets = Vec::with_capacity(DEFAULT_BUCKETS);
        skew_buckets.resize_with(DEFAULT_BUCKETS, Vec::new);

        Ok(Self {
            work_mem_bytes: work_mem_bytes.max(64),
            num_batches: 1,
            used_bytes: 0,
            buckets,
            skew_keys,
            skew_buckets,
            spill_dir,
            spilled_build_rows: 0,
            spilled_probe_rows: 0,
            skew_rows: 0,
        })
    }

    /// Inserts a row from the inner (build) relation into the hash join table.
    ///
    /// - Skew keys go into the dedicated in-memory skew table.
    /// - Non-skew batch-0 keys go into the in-memory table; if `used_bytes`
    ///   exceeds `work_mem_bytes`, `num_batches` doubles and non-batch-0 rows
    ///   spill to disk.
    /// - Rows belonging to batches `> 0` are appended directly to their disk
    ///   spill file.
    pub fn build_row(&mut self, key: Vec<u8>, payload: Vec<u8>) -> io::Result<()> {
        let hash = hash_bytes(&key);
        let row_bytes = Self::entry_bytes(&key, &payload);

        if self.skew_keys.contains(&key) {
            let b = Self::bucket_index(hash, self.skew_buckets.len());
            self.skew_buckets[b].push(JoinEntry { hash, key, payload });
            self.skew_rows += 1;
            return Ok(());
        }

        let batch = Self::batch_for_hash(hash, self.num_batches);
        if batch == 0 {
            let b = Self::bucket_index(hash, self.buckets.len());
            self.buckets[b].push(JoinEntry { hash, key, payload });
            self.used_bytes += row_bytes;

            while self.used_bytes > self.work_mem_bytes && self.num_batches < MAX_BATCHES {
                self.increase_num_batches()?;
            }
        } else {
            self.append_spill_row("build", batch, hash, &key, &payload)?;
            self.spilled_build_rows += 1;
        }

        Ok(())
    }

    /// Probes the built hash table with an iterator of `(key, probe_payload)`
    /// rows from the outer relation, executing any spilled disk batches
    /// automatically and returning all matching [`JoinMatch`] pairs.
    pub fn probe<I>(&mut self, probe_rows: I) -> io::Result<Vec<JoinMatch>>
    where
        I: IntoIterator<Item = (Vec<u8>, Vec<u8>)>,
    {
        let mut matches = Vec::new();

        // Phase 1: probe in-memory skew table + batch 0; spill probe batches > 0.
        for (key, probe_payload) in probe_rows {
            let hash = hash_bytes(&key);

            if self.skew_keys.contains(&key) {
                let b = Self::bucket_index(hash, self.skew_buckets.len());
                for entry in &self.skew_buckets[b] {
                    if entry.hash == hash && entry.key == key {
                        matches.push(JoinMatch {
                            key: key.clone(),
                            build_payload: entry.payload.clone(),
                            probe_payload: probe_payload.clone(),
                        });
                    }
                }
                continue;
            }

            let batch = Self::batch_for_hash(hash, self.num_batches);
            if batch == 0 {
                let b = Self::bucket_index(hash, self.buckets.len());
                for entry in &self.buckets[b] {
                    if entry.hash == hash && entry.key == key {
                        matches.push(JoinMatch {
                            key: key.clone(),
                            build_payload: entry.payload.clone(),
                            probe_payload: probe_payload.clone(),
                        });
                    }
                }
            } else {
                self.append_spill_row("probe", batch, hash, &key, &probe_payload)?;
                self.spilled_probe_rows += 1;
            }
        }

        // Phase 2: join each spilled batch `1..num_batches` in ascending order.
        // Because `num_batches` may have doubled after earlier rows were spilled
        // to `build_batch_b`, some rows in `build_batch_b` may now belong to a
        // higher batch `target > b` (`(h & (old-1)) <= (h & (new-1))`). Forward
        // those rows to `build_batch_{target}` before joining batch `b`
        // (mirrors PostgreSQL's `ExecHashJoinNewBatch`).
        for batch in 1..self.num_batches {
            let build_path = self.spill_path("build", batch);
            if !build_path.exists() {
                continue;
            }

            for chain in &mut self.buckets {
                chain.clear();
            }

            for entry in Self::read_spill_rows(&build_path)? {
                let target_batch = Self::batch_for_hash(entry.hash, self.num_batches);
                if target_batch == batch {
                    let b = Self::bucket_index(entry.hash, self.buckets.len());
                    self.buckets[b].push(entry);
                } else {
                    debug_assert!(target_batch > batch);
                    self.append_spill_row(
                        "build",
                        target_batch,
                        entry.hash,
                        &entry.key,
                        &entry.payload,
                    )?;
                }
            }

            let probe_path = self.spill_path("probe", batch);
            if !probe_path.exists() {
                continue;
            }

            for probe_entry in Self::read_spill_rows(&probe_path)? {
                let b = Self::bucket_index(probe_entry.hash, self.buckets.len());
                for build_entry in &self.buckets[b] {
                    if build_entry.hash == probe_entry.hash && build_entry.key == probe_entry.key {
                        matches.push(JoinMatch {
                            key: probe_entry.key.clone(),
                            build_payload: build_entry.payload.clone(),
                            probe_payload: probe_entry.payload.clone(),
                        });
                    }
                }
            }
        }

        Ok(matches)
    }

    /// Returns execution statistics (batch count, skew rows, spilled rows).
    pub fn stats(&self) -> HashJoinStats {
        HashJoinStats {
            num_batches: self.num_batches,
            skew_rows: self.skew_rows,
            spilled_build_rows: self.spilled_build_rows,
            spilled_probe_rows: self.spilled_probe_rows,
        }
    }

    /// Doubles `num_batches` and spills batch-0 entries whose new batch is
    /// non-zero out to disk (`ExecHashIncreaseNumBatches`).
    fn increase_num_batches(&mut self) -> io::Result<()> {
        let new_batches = self.num_batches * 2;
        self.num_batches = new_batches;

        let mut new_used = 0usize;
        let mut spilled_entries = Vec::new();

        for chain in &mut self.buckets {
            let old_chain = std::mem::take(chain);
            for entry in old_chain {
                let batch = Self::batch_for_hash(entry.hash, new_batches);
                if batch == 0 {
                    new_used += Self::entry_bytes(&entry.key, &entry.payload);
                    chain.push(entry);
                } else {
                    spilled_entries.push((batch, entry));
                }
            }
        }

        for (batch, entry) in spilled_entries {
            self.append_spill_row("build", batch, entry.hash, &entry.key, &entry.payload)?;
            self.spilled_build_rows += 1;
        }

        self.used_bytes = new_used;
        Ok(())
    }

    fn spill_path(&self, side: &str, batch: usize) -> PathBuf {
        self.spill_dir.join(format!("{side}_batch_{batch}.bin"))
    }

    fn append_spill_row(
        &self,
        side: &str,
        batch: usize,
        hash: u64,
        key: &[u8],
        payload: &[u8],
    ) -> io::Result<()> {
        let path = self.spill_path(side, batch);
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&hash.to_le_bytes())?;
        writer.write_all(&(key.len() as u32).to_le_bytes())?;
        writer.write_all(&(payload.len() as u32).to_le_bytes())?;
        writer.write_all(key)?;
        writer.write_all(payload)?;
        writer.flush()
    }

    fn read_spill_rows(path: &PathBuf) -> io::Result<Vec<JoinEntry>> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut rows = Vec::new();
        let mut hdr = [0u8; 16];

        loop {
            match reader.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(err) => return Err(err),
            }
            let hash = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
            let key_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
            let payload_len = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;

            let mut key = vec![0u8; key_len];
            let mut payload = vec![0u8; payload_len];
            reader.read_exact(&mut key)?;
            reader.read_exact(&mut payload)?;

            rows.push(JoinEntry { hash, key, payload });
        }

        Ok(rows)
    }

    #[inline]
    fn entry_bytes(key: &[u8], payload: &[u8]) -> usize {
        key.len() + payload.len() + 16
    }

    /// Uses upper hash bits for batch selection so bucket indexing (lower bits)
    /// remains independent of batch partitioning.
    #[inline]
    fn batch_for_hash(hash: u64, num_batches: usize) -> usize {
        if num_batches <= 1 {
            0
        } else {
            ((hash >> 32) as usize) & (num_batches - 1)
        }
    }

    #[inline]
    fn bucket_index(hash: u64, num_buckets: usize) -> usize {
        (hash as usize) & (num_buckets - 1)
    }
}

impl Drop for HybridHashJoin {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.spill_dir);
    }
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}
