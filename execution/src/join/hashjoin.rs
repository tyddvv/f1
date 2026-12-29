//! PostgreSQL-style Hybrid Hash Join executor (`src/backend/executor/nodeHashjoin.c`
//! and `src/backend/executor/nodeHash.c`).
//!
//! Implements PostgreSQL's single unified Hybrid Hash Join algorithm covering
//! both in-memory and out-of-core execution:
//! - **Simple / In-Memory Fast Path (`num_batches == 1`):** When the build
//!   (inner) hash table fits within `work_mem_bytes`, executes completely in
//!   memory with zero temporary disk I/O.
//! - **Dynamic Multi-Batch Spilling (`ExecHashIncreaseNumBatches`):** When the
//!   in-memory build table exceeds `work_mem_bytes`, doubles `num_batches`
//!   (`1 -> 2 -> 4 -> ...`), keeping **batch 0 pinned in memory** while spilling
//!   batches `1..num_batches` to buffered temporary files on disk, then probing
//!   spilled batches one at a time (forwarding re-partitioned build rows via
//!   `ExecHashJoinNewBatch`). Includes PostgreSQL's `grow_enabled` guard to
//!   prevent runaway batch doubling on un-hinted hash skew.
//! - **Skew Optimization (MCV Buckets):** Keys marked as Most Common Values
//!   (`with_skew_keys`) live in a dedicated in-memory skew hash table and are
//!   never spilled to disk.
//! - **Full SQL Join Coverage:** Supports `INNER`, `LEFT`, `RIGHT`, `FULL`,
//!   `SEMI`, and `ANTI` joins with optional non-equi `joinqual` filters and
//!   strict SQL `NULL` semantics (`NULL = NULL` never matches).

use crate::agg::{read_row, write_row, AggValue};
use crate::join::{
    combine_null_inner, combine_outer_null, combine_rows, encode_join_key, extract_join_key,
    row_mem_bytes, JoinFilter, JoinKeySpec, JoinType,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum power-of-two batch count (`1024`).
const MAX_BATCHES: usize = 1024;

/// Initial number of chained hash buckets per in-memory hash table.
const DEFAULT_BUCKETS: usize = 64;

/// Maximum bucket count for automatic in-memory rehashing.
const MAX_BUCKETS: usize = 1 << 20;

static HASHJOIN_RUN_SEQ: AtomicU64 = AtomicU64::new(0);

/// Execution telemetry mirroring PostgreSQL `EXPLAIN (ANALYZE)` Hash Join stats.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HashJoinNodeStats {
    /// Total outer (probe) tuples consumed.
    pub outer_tuples: u64,
    /// Total inner (build) tuples consumed.
    pub inner_tuples: u64,
    /// Total output rows emitted.
    pub tuples_emitted: u64,
    /// Final number of hash batches (`1` means the entire build side fit in `work_mem`).
    pub num_batches: usize,
    /// Peak in-memory bytes occupied by hash table entries (batch 0 + skew table).
    pub peak_mem_bytes: usize,
    /// Number of build rows kept pinned in the in-memory MCV skew table.
    pub skew_rows: usize,
    /// Number of build rows spilled to temporary disk batch files.
    pub spilled_build_rows: usize,
    /// Number of probe rows spilled to temporary disk batch files.
    pub spilled_probe_rows: usize,
    /// Total bytes written to temporary batch spill files on disk.
    pub disk_bytes_written: u64,
}

#[derive(Debug, Clone)]
struct BuildEntry {
    hash: u64,
    key_bytes: Vec<u8>,
    row: Vec<AggValue>,
    matched: bool,
}

/// Chained in-memory hash table with automatic bucket resizing.
struct ChainedHashTable {
    buckets: Vec<Vec<BuildEntry>>,
    count: usize,
    used_bytes: usize,
    first_hash: Option<u64>,
    multiple_hashes: bool,
}

impl ChainedHashTable {
    fn new() -> Self {
        let mut buckets = Vec::with_capacity(DEFAULT_BUCKETS);
        buckets.resize_with(DEFAULT_BUCKETS, Vec::new);
        Self {
            buckets,
            count: 0,
            used_bytes: 0,
            first_hash: None,
            multiple_hashes: false,
        }
    }

    fn insert(&mut self, entry: BuildEntry) {
        if self.count >= self.buckets.len() * 2 && self.buckets.len() < MAX_BUCKETS {
            self.grow_buckets();
        }
        match self.first_hash {
            None => self.first_hash = Some(entry.hash),
            Some(h) if h != entry.hash => self.multiple_hashes = true,
            Some(_) => {}
        }
        let bytes = entry_mem_bytes(&entry.key_bytes, &entry.row);
        let idx = bucket_index(entry.hash, self.buckets.len());
        self.buckets[idx].push(entry);
        self.count += 1;
        self.used_bytes += bytes;
    }

    fn clear(&mut self) {
        for chain in &mut self.buckets {
            chain.clear();
        }
        self.count = 0;
        self.used_bytes = 0;
        self.first_hash = None;
        self.multiple_hashes = false;
    }

    fn bucket_mut(&mut self, hash: u64) -> &mut [BuildEntry] {
        let idx = bucket_index(hash, self.buckets.len());
        &mut self.buckets[idx]
    }

    fn grow_buckets(&mut self) {
        let new_len = self.buckets.len() * 2;
        let mut new_buckets = Vec::with_capacity(new_len);
        new_buckets.resize_with(new_len, Vec::new);
        for chain in &mut self.buckets {
            for entry in chain.drain(..) {
                let idx = bucket_index(entry.hash, new_len);
                new_buckets[idx].push(entry);
            }
        }
        self.buckets = new_buckets;
    }
}

/// Buffered per-batch temporary spill files automatically cleaned up on `Drop`.
struct BatchSpillFiles {
    run_dir: PathBuf,
    build_writers: HashMap<usize, BufWriter<File>>,
    probe_writers: HashMap<usize, BufWriter<File>>,
    bytes_written: u64,
}

impl BatchSpillFiles {
    fn new(run_dir: PathBuf) -> Self {
        Self {
            run_dir,
            build_writers: HashMap::new(),
            probe_writers: HashMap::new(),
            bytes_written: 0,
        }
    }

    fn ensure_dir(&self) -> io::Result<()> {
        fs::create_dir_all(&self.run_dir)
    }

    fn spill_path(&self, side: &str, batch: usize) -> PathBuf {
        self.run_dir.join(format!("{side}_batch_{batch:04}.spill"))
    }

    fn write_build(
        &mut self,
        batch: usize,
        hash: u64,
        key_bytes: &[u8],
        row: &[AggValue],
    ) -> io::Result<()> {
        if !self.build_writers.contains_key(&batch) {
            self.ensure_dir()?;
            let path = self.spill_path("build", batch);
            let file = OpenOptions::new().create(true).append(true).open(path)?;
            self.build_writers.insert(batch, BufWriter::new(file));
        }
        let writer = self.build_writers.get_mut(&batch).unwrap();
        let written = write_spill_record(writer, hash, key_bytes, row)?;
        self.bytes_written += written;
        Ok(())
    }

    fn write_probe(
        &mut self,
        batch: usize,
        hash: u64,
        key_bytes: &[u8],
        row: &[AggValue],
    ) -> io::Result<()> {
        if !self.probe_writers.contains_key(&batch) {
            self.ensure_dir()?;
            let path = self.spill_path("probe", batch);
            let file = OpenOptions::new().create(true).append(true).open(path)?;
            self.probe_writers.insert(batch, BufWriter::new(file));
        }
        let writer = self.probe_writers.get_mut(&batch).unwrap();
        let written = write_spill_record(writer, hash, key_bytes, row)?;
        self.bytes_written += written;
        Ok(())
    }

    fn finish_probe_writes(&mut self) -> io::Result<()> {
        for (_, mut w) in self.probe_writers.drain() {
            w.flush()?;
        }
        Ok(())
    }

    fn open_build_reader(&mut self, batch: usize) -> io::Result<Option<BufReader<File>>> {
        if let Some(mut w) = self.build_writers.remove(&batch) {
            w.flush()?;
        }
        let path = self.spill_path("build", batch);
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(BufReader::new(File::open(path)?)))
    }

    fn open_probe_reader(&mut self, batch: usize) -> io::Result<Option<BufReader<File>>> {
        if let Some(mut w) = self.probe_writers.remove(&batch) {
            w.flush()?;
        }
        let path = self.spill_path("probe", batch);
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(BufReader::new(File::open(path)?)))
    }
}

impl Drop for BatchSpillFiles {
    fn drop(&mut self) {
        self.build_writers.clear();
        self.probe_writers.clear();
        if self.run_dir.exists() {
            let _ = fs::remove_dir_all(&self.run_dir);
        }
    }
}

/// PostgreSQL-style Hybrid Hash Join executor (`nodeHashjoin.c` / `nodeHash.c`).
pub struct HashJoinNode {
    join_type: JoinType,
    keys: JoinKeySpec,
    work_mem_bytes: usize,
    temp_dir: PathBuf,
    skew_keys: HashSet<Vec<u8>>,
    filter: Option<JoinFilter>,
    outer_width: Option<usize>,
    inner_width: Option<usize>,
    stats: HashJoinNodeStats,
}

impl HashJoinNode {
    /// Creates a Hybrid Hash Join node with the given `work_mem_bytes` budget
    /// and temporary `temp_dir` for multi-batch disk spilling.
    pub fn new(
        join_type: JoinType,
        keys: JoinKeySpec,
        work_mem_bytes: usize,
        temp_dir: PathBuf,
    ) -> Self {
        Self {
            join_type,
            keys,
            work_mem_bytes: work_mem_bytes.max(128),
            temp_dir,
            skew_keys: HashSet::new(),
            filter: None,
            outer_width: None,
            inner_width: None,
            stats: HashJoinNodeStats::default(),
        }
    }

    /// Configures Most Common Value (MCV) skew keys to pin in the dedicated
    /// in-memory skew hash table so they are never spilled to disk.
    #[must_use]
    pub fn with_skew_keys<I>(mut self, skew_keys: I) -> Self
    where
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        self.skew_keys = skew_keys
            .into_iter()
            .filter(|k| !k.iter().any(|v| matches!(v, AggValue::Null)))
            .map(|k| encode_join_key(&k))
            .collect();
        self
    }

    /// Attaches an additional non-equi filter (`joinqual`) evaluated on
    /// candidate hash-key matches.
    #[must_use]
    pub fn with_filter<F>(mut self, filter: F) -> Self
    where
        F: Fn(&[AggValue], &[AggValue]) -> bool + 'static,
    {
        self.filter = Some(Box::new(filter));
        self
    }

    /// Explicitly configures outer and inner column widths for `NULL`-padding
    /// when one side is empty.
    #[must_use]
    pub fn with_column_widths(mut self, outer_width: usize, inner_width: usize) -> Self {
        self.outer_width = Some(outer_width);
        self.inner_width = Some(inner_width);
        self
    }

    /// Executes the Hybrid Hash Join: builds the hash table over `inner`, then
    /// probes with `outer` (executing any spilled batches automatically).
    pub fn execute<O, I>(&mut self, outer: O, inner: I) -> io::Result<Vec<Vec<AggValue>>>
    where
        O: IntoIterator<Item = Vec<AggValue>>,
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        self.keys.validate()?;
        self.stats = HashJoinNodeStats {
            num_batches: 1,
            ..HashJoinNodeStats::default()
        };

        let seq = HASHJOIN_RUN_SEQ.fetch_add(1, Ordering::Relaxed);
        let run_dir = self.temp_dir.join(format!("pg_hj_{seq}"));
        let mut spills = BatchSpillFiles::new(run_dir);

        let mut table = ChainedHashTable::new();
        let mut skew_table = ChainedHashTable::new();
        let mut num_batches = 1usize;
        let mut inner_width = self.inner_width.unwrap_or(0);
        let mut null_inner_rows = Vec::new();

        // Phase 1: Build hash table over the inner relation (`MultiExecHash`).
        self.build_phase(
            inner,
            &mut table,
            &mut skew_table,
            &mut num_batches,
            &mut inner_width,
            &mut null_inner_rows,
            &mut spills,
        )?;

        // Phase 2: Probe skew table + batch 0 in memory; spill probe > 0.
        let mut out = Vec::new();
        let mut outer_width = self.outer_width.unwrap_or(0);
        self.probe_phase_batch0(
            outer,
            &mut table,
            &mut skew_table,
            num_batches,
            inner_width,
            &mut outer_width,
            &mut spills,
            &mut out,
        )?;

        // Phase 3: Process spilled batches `1..num_batches` sequentially.
        self.probe_spilled_batches(
            &mut table,
            skew_table.used_bytes,
            num_batches,
            outer_width,
            inner_width,
            &mut spills,
            &mut out,
        )?;

        // Emit NULL-keyed inner rows that were bypassed during build (`RIGHT` / `FULL`).
        if matches!(self.join_type, JoinType::Right | JoinType::Full) {
            for inner_row in null_inner_rows {
                out.push(combine_null_inner(outer_width, &inner_row));
                self.stats.tuples_emitted += 1;
            }
        }

        self.stats.num_batches = num_batches;
        self.stats.disk_bytes_written = spills.bytes_written;
        // `spills` drops here and removes the temporary run directory.
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_phase<I>(
        &mut self,
        inner: I,
        table: &mut ChainedHashTable,
        skew_table: &mut ChainedHashTable,
        num_batches: &mut usize,
        inner_width: &mut usize,
        null_inner_rows: &mut Vec<Vec<AggValue>>,
        spills: &mut BatchSpillFiles,
    ) -> io::Result<()>
    where
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        for row in inner {
            self.stats.inner_tuples += 1;
            if *inner_width == 0 {
                *inner_width = row.len();
            }

            let Some(key_vals) = extract_join_key(&self.keys.inner_cols, &row) else {
                // SQL NULL keys never match; preserve only for RIGHT / FULL joins.
                if matches!(self.join_type, JoinType::Right | JoinType::Full) {
                    null_inner_rows.push(row);
                }
                continue;
            };

            let key_bytes = encode_join_key(&key_vals);
            let hash = hash_bytes(&key_bytes);

            if self.skew_keys.contains(&key_bytes) {
                skew_table.insert(BuildEntry {
                    hash,
                    key_bytes,
                    row,
                    matched: false,
                });
                self.stats.skew_rows += 1;
                self.stats.peak_mem_bytes = self
                    .stats
                    .peak_mem_bytes
                    .max(table.used_bytes + skew_table.used_bytes);
                continue;
            }

            let batch = batch_for_hash(hash, *num_batches);
            if batch == 0 {
                table.insert(BuildEntry {
                    hash,
                    key_bytes,
                    row,
                    matched: false,
                });
                self.stats.peak_mem_bytes = self
                    .stats
                    .peak_mem_bytes
                    .max(table.used_bytes + skew_table.used_bytes);

                // PG `growEnabled` guard: only double batches when batch 0 holds
                // at least two distinct hashes (identical hashes can never split).
                while table.used_bytes > self.work_mem_bytes
                    && *num_batches < MAX_BATCHES
                    && table.multiple_hashes
                {
                    let spilled = increase_num_batches(table, num_batches, spills)?;
                    self.stats.spilled_build_rows += spilled;
                }
            } else {
                spills.write_build(batch, hash, &key_bytes, &row)?;
                self.stats.spilled_build_rows += 1;
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_phase_batch0<O>(
        &mut self,
        outer: O,
        table: &mut ChainedHashTable,
        skew_table: &mut ChainedHashTable,
        num_batches: usize,
        inner_width: usize,
        outer_width: &mut usize,
        spills: &mut BatchSpillFiles,
        out: &mut Vec<Vec<AggValue>>,
    ) -> io::Result<()>
    where
        O: IntoIterator<Item = Vec<AggValue>>,
    {
        for outer_row in outer {
            self.stats.outer_tuples += 1;
            if *outer_width == 0 {
                *outer_width = outer_row.len();
            }

            let Some(key_vals) = extract_join_key(&self.keys.outer_cols, &outer_row) else {
                self.emit_unmatched_outer(&outer_row, inner_width, out);
                continue;
            };

            let key_bytes = encode_join_key(&key_vals);
            let hash = hash_bytes(&key_bytes);

            if self.skew_keys.contains(&key_bytes) {
                self.probe_table(skew_table, hash, &key_bytes, &outer_row, inner_width, out);
                continue;
            }

            let batch = batch_for_hash(hash, num_batches);
            if batch == 0 {
                self.probe_table(table, hash, &key_bytes, &outer_row, inner_width, out);
            } else {
                spills.write_probe(batch, hash, &key_bytes, &outer_row)?;
                self.stats.spilled_probe_rows += 1;
            }
        }

        spills.finish_probe_writes()?;

        if matches!(self.join_type, JoinType::Right | JoinType::Full) {
            self.emit_unmatched_table(skew_table, *outer_width, out);
            self.emit_unmatched_table(table, *outer_width, out);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_spilled_batches(
        &mut self,
        table: &mut ChainedHashTable,
        skew_mem_bytes: usize,
        num_batches: usize,
        outer_width: usize,
        inner_width: usize,
        spills: &mut BatchSpillFiles,
        out: &mut Vec<Vec<AggValue>>,
    ) -> io::Result<()> {
        for batch in 1..num_batches {
            table.clear();

            if let Some(mut build_reader) = spills.open_build_reader(batch)? {
                while let Some((hash, key_bytes, row)) = read_spill_record(&mut build_reader)? {
                    let target_batch = batch_for_hash(hash, num_batches);
                    if target_batch == batch {
                        table.insert(BuildEntry {
                            hash,
                            key_bytes,
                            row,
                            matched: false,
                        });
                        self.stats.peak_mem_bytes = self
                            .stats
                            .peak_mem_bytes
                            .max(table.used_bytes + skew_mem_bytes);
                    } else {
                        debug_assert!(target_batch > batch);
                        spills.write_build(target_batch, hash, &key_bytes, &row)?;
                    }
                }
            }

            if let Some(mut probe_reader) = spills.open_probe_reader(batch)? {
                while let Some((hash, key_bytes, outer_row)) = read_spill_record(&mut probe_reader)?
                {
                    self.probe_table(table, hash, &key_bytes, &outer_row, inner_width, out);
                }
            }

            if matches!(self.join_type, JoinType::Right | JoinType::Full) {
                self.emit_unmatched_table(table, outer_width, out);
            }
        }
        Ok(())
    }

    /// Returns execution statistics from the most recent [`HashJoinNode::execute`] call.
    pub fn stats(&self) -> HashJoinNodeStats {
        self.stats
    }

    fn probe_table(
        &mut self,
        table: &mut ChainedHashTable,
        hash: u64,
        key_bytes: &[u8],
        outer_row: &[AggValue],
        inner_width: usize,
        out: &mut Vec<Vec<AggValue>>,
    ) {
        let mut matched = false;
        let filter = self.filter.as_deref();
        for entry in table.bucket_mut(hash) {
            if entry.hash == hash
                && entry.key_bytes.as_slice() == key_bytes
                && filter.is_none_or(|f| f(outer_row, &entry.row))
            {
                matched = true;
                entry.matched = true;
                match self.join_type {
                    JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                        out.push(combine_rows(outer_row, &entry.row));
                        self.stats.tuples_emitted += 1;
                    }
                    JoinType::Semi => {
                        out.push(outer_row.to_vec());
                        self.stats.tuples_emitted += 1;
                        break;
                    }
                    JoinType::Anti => break,
                }
            }
        }

        if !matched {
            self.emit_unmatched_outer(outer_row, inner_width, out);
        }
    }

    fn emit_unmatched_outer(
        &mut self,
        outer_row: &[AggValue],
        inner_width: usize,
        out: &mut Vec<Vec<AggValue>>,
    ) {
        match self.join_type {
            JoinType::Left | JoinType::Full => {
                out.push(combine_outer_null(outer_row, inner_width));
                self.stats.tuples_emitted += 1;
            }
            JoinType::Anti => {
                out.push(outer_row.to_vec());
                self.stats.tuples_emitted += 1;
            }
            JoinType::Inner | JoinType::Right | JoinType::Semi => {}
        }
    }

    fn emit_unmatched_table(
        &mut self,
        table: &ChainedHashTable,
        outer_width: usize,
        out: &mut Vec<Vec<AggValue>>,
    ) {
        for chain in &table.buckets {
            for entry in chain {
                if !entry.matched {
                    out.push(combine_null_inner(outer_width, &entry.row));
                    self.stats.tuples_emitted += 1;
                }
            }
        }
    }
}

/// Doubles `num_batches` and spills batch-0 entries whose new batch is `> 0`
/// to disk (`ExecHashIncreaseNumBatches`). Returns the number of rows spilled.
fn increase_num_batches(
    table: &mut ChainedHashTable,
    num_batches: &mut usize,
    spills: &mut BatchSpillFiles,
) -> io::Result<usize> {
    let new_batches = *num_batches * 2;
    *num_batches = new_batches;

    let mut new_used = 0usize;
    let mut new_count = 0usize;
    let mut new_first_hash: Option<u64> = None;
    let mut new_multiple_hashes = false;
    let mut spilled_count = 0usize;

    for chain in &mut table.buckets {
        let old_chain = std::mem::take(chain);
        for entry in old_chain {
            let batch = batch_for_hash(entry.hash, new_batches);
            if batch == 0 {
                match new_first_hash {
                    None => new_first_hash = Some(entry.hash),
                    Some(h) if h != entry.hash => new_multiple_hashes = true,
                    Some(_) => {}
                }
                new_used += entry_mem_bytes(&entry.key_bytes, &entry.row);
                new_count += 1;
                chain.push(entry);
            } else {
                spills.write_build(batch, entry.hash, &entry.key_bytes, &entry.row)?;
                spilled_count += 1;
            }
        }
    }

    table.used_bytes = new_used;
    table.count = new_count;
    table.first_hash = new_first_hash;
    table.multiple_hashes = new_multiple_hashes;
    Ok(spilled_count)
}

fn write_spill_record<W: Write>(
    writer: &mut W,
    hash: u64,
    key_bytes: &[u8],
    row: &[AggValue],
) -> io::Result<u64> {
    writer.write_all(&hash.to_le_bytes())?;
    writer.write_all(&(key_bytes.len() as u32).to_le_bytes())?;
    writer.write_all(key_bytes)?;
    let row_written = write_row(writer, row)?;
    Ok(12 + key_bytes.len() as u64 + row_written)
}

fn read_spill_record<R: Read>(reader: &mut R) -> io::Result<Option<(u64, Vec<u8>, Vec<AggValue>)>> {
    let mut hdr = [0u8; 12];
    match reader.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let hash = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
    let key_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let mut key_bytes = vec![0u8; key_len];
    reader.read_exact(&mut key_bytes)?;
    let row = read_row(reader)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated row in hash join spill file",
        )
    })?;
    Ok(Some((hash, key_bytes, row)))
}

#[inline]
fn entry_mem_bytes(key_bytes: &[u8], row: &[AggValue]) -> usize {
    std::mem::size_of::<BuildEntry>() + key_bytes.len() + row_mem_bytes(row)
}

/// Uses upper 32 hash bits for batch selection so lower-bit bucket indexing
/// stays independent of batch partitioning.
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

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}
