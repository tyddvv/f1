//! PostgreSQL-style Hybrid Hash Join executor (`src/backend/executor/nodeHashjoin.c`
//! and `src/backend/executor/nodeHash.c`).
//!
//! Implements PostgreSQL's unified Hybrid Hash Join algorithm covering both
//! in-memory and out-of-core execution, plus partitioned edge-case handling:
//! - **Simple / In-Memory Fast Path (`num_batches == 1`):** When the build
//!   (inner) hash table fits within `work_mem_bytes`, executes completely in
//!   memory with zero temporary disk I/O.
//! - **Dynamic Multi-Batch Spilling (`ExecHashIncreaseNumBatches`):** When the
//!   in-memory build table exceeds `work_mem_bytes`, doubles `num_batches`
//!   (`1 -> 2 -> 4 -> ...`), keeping **batch 0 pinned in memory** while spilling
//!   batches `1..num_batches` to buffered temporary files on disk.
//! - **Phase-3 Spilled-Batch Re-Splitting (`ExecHashJoinNewBatch`):** If a
//!   spilled partition `b >= 1` still exceeds `work_mem_bytes` when reloaded in
//!   Phase 3, dynamically doubles `num_batches` again and forwards both build
//!   and probe rows belonging to higher batches (`> b`).
//! - **Single-Key Chunked Block Nested Loop Fallback:** When a single heavily
//!   skewed join key (identical hash, unsplittable by hashing) has more build
//!   rows than fit in `work_mem_bytes`, spills its overflow build rows to a
//!   sequential per-batch chunk file and joins them in `work_mem`-bounded
//!   sequential passes over the batch's probe stream.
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
    /// Number of times a spilled batch (`>= 1`) was dynamically re-split in
    /// Phase 3 (`ExecHashJoinNewBatch`) to stay within `work_mem_bytes`.
    pub batch_resplits: usize,
    /// Number of extra sequential Block Nested Loop chunks processed when a
    /// single join key exceeded `work_mem_bytes`.
    pub bnl_chunks: usize,
    /// Peak in-memory bytes occupied by hash table entries (active batch + skew table).
    pub peak_mem_bytes: usize,
    /// Number of build rows kept pinned in the in-memory MCV skew table.
    pub skew_rows: usize,
    /// Number of build rows spilled to temporary disk batch/chunk files.
    pub spilled_build_rows: usize,
    /// Number of probe rows spilled to temporary disk batch files.
    pub spilled_probe_rows: usize,
    /// Total bytes written to temporary spill files on disk.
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
    bnl_build_writer: Option<(usize, BufWriter<File>)>,
    bytes_written: u64,
}

impl BatchSpillFiles {
    fn new(run_dir: PathBuf) -> Self {
        Self {
            run_dir,
            build_writers: HashMap::new(),
            probe_writers: HashMap::new(),
            bnl_build_writer: None,
            bytes_written: 0,
        }
    }

    fn ensure_dir(&self) -> io::Result<()> {
        fs::create_dir_all(&self.run_dir)
    }

    fn spill_path(&self, side: &str, batch: usize) -> PathBuf {
        self.run_dir.join(format!("{side}_batch_{batch:04}.spill"))
    }

    fn bnl_build_path(&self, batch: usize) -> PathBuf {
        self.run_dir.join(format!("bnl_build_{batch:04}.spill"))
    }

    fn bnl_probe_path(&self, batch: usize, pass: usize) -> PathBuf {
        self.run_dir
            .join(format!("bnl_probe_{batch:04}_p{pass:04}.spill"))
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

    fn write_bnl_build(
        &mut self,
        batch: usize,
        hash: u64,
        key_bytes: &[u8],
        row: &[AggValue],
    ) -> io::Result<()> {
        let needs_open = !matches!(self.bnl_build_writer, Some((b, _)) if b == batch);
        if needs_open {
            self.flush_bnl_build()?;
            self.ensure_dir()?;
            let path = self.bnl_build_path(batch);
            let file = OpenOptions::new().create(true).append(true).open(path)?;
            self.bnl_build_writer = Some((batch, BufWriter::new(file)));
        }
        let (_, writer) = self.bnl_build_writer.as_mut().unwrap();
        let written = write_spill_record(writer, hash, key_bytes, row)?;
        self.bytes_written += written;
        Ok(())
    }

    fn flush_bnl_build(&mut self) -> io::Result<()> {
        if let Some((_, mut w)) = self.bnl_build_writer.take() {
            w.flush()?;
        }
        Ok(())
    }

    fn open_bnl_build_reader(&mut self, batch: usize) -> io::Result<Option<BufReader<File>>> {
        self.flush_bnl_build()?;
        let path = self.bnl_build_path(batch);
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(BufReader::new(File::open(path)?)))
    }

    fn remove_bnl_build(&mut self, batch: usize) -> io::Result<()> {
        self.flush_bnl_build()?;
        let path = self.bnl_build_path(batch);
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }

    fn create_bnl_probe_writer(&self, batch: usize, pass: usize) -> io::Result<BufWriter<File>> {
        self.ensure_dir()?;
        let path = self.bnl_probe_path(batch, pass);
        Ok(BufWriter::new(File::create(path)?))
    }

    fn open_bnl_probe_reader(
        &self,
        batch: usize,
        pass: usize,
    ) -> io::Result<Option<BufReader<File>>> {
        let path = self.bnl_probe_path(batch, pass);
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(BufReader::new(File::open(path)?)))
    }

    fn remove_bnl_probe(&self, batch: usize, pass: usize) {
        let path = self.bnl_probe_path(batch, pass);
        let _ = fs::remove_file(path);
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
        self.bnl_build_writer = None;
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
    /// probes with `outer` (executing any spilled batches and BNL chunks
    /// automatically).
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
        let mut batch0_bnl_overflow = false;

        // Phase 1: Build hash table over the inner relation (`MultiExecHash`).
        self.build_phase(
            inner,
            &mut table,
            &mut skew_table,
            &mut num_batches,
            &mut inner_width,
            &mut null_inner_rows,
            &mut batch0_bnl_overflow,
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
            batch0_bnl_overflow,
            &mut spills,
            &mut out,
        )?;

        // Phase 3: Process spilled batches `1..num_batches` sequentially
        // (with dynamic re-splitting and single-key BNL chunking).
        self.probe_spilled_batches(
            &mut table,
            skew_table.used_bytes,
            &mut num_batches,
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
        batch0_bnl_overflow: &mut bool,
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
                self.insert_into_active_batch(
                    table,
                    0,
                    num_batches,
                    skew_table.used_bytes,
                    hash,
                    key_bytes,
                    row,
                    batch0_bnl_overflow,
                    spills,
                )?;
            } else {
                spills.write_build(batch, hash, &key_bytes, &row)?;
                self.stats.spilled_build_rows += 1;
            }
        }

        Ok(())
    }

    /// Inserts a build row into `current_batch`'s in-memory hash table,
    /// dynamically doubling `num_batches` when multiple hashes exceed
    /// `work_mem_bytes`, or spilling overflow rows to `bnl_build_{current_batch}`
    /// when a single unsplittable hash exceeds `work_mem_bytes`.
    #[allow(clippy::too_many_arguments)]
    fn insert_into_active_batch(
        &mut self,
        table: &mut ChainedHashTable,
        current_batch: usize,
        num_batches: &mut usize,
        skew_mem_bytes: usize,
        hash: u64,
        key_bytes: Vec<u8>,
        row: Vec<AggValue>,
        bnl_overflow: &mut bool,
        spills: &mut BatchSpillFiles,
    ) -> io::Result<()> {
        let entry_bytes = entry_mem_bytes(&key_bytes, &row);
        let unsplittable = (!table.multiple_hashes && table.first_hash == Some(hash))
            || *num_batches >= MAX_BATCHES;

        if table.count > 0 && table.used_bytes + entry_bytes > self.work_mem_bytes && unsplittable {
            spills.write_bnl_build(current_batch, hash, &key_bytes, &row)?;
            self.stats.spilled_build_rows += 1;
            *bnl_overflow = true;
            return Ok(());
        }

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

        while table.used_bytes > self.work_mem_bytes
            && *num_batches < MAX_BATCHES
            && table.multiple_hashes
        {
            let spilled = increase_num_batches_for_batch(
                table,
                current_batch,
                num_batches,
                bnl_overflow,
                spills,
            )?;
            self.stats.spilled_build_rows += spilled;
            if current_batch > 0 {
                self.stats.batch_resplits += 1;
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
        batch0_bnl_overflow: bool,
        spills: &mut BatchSpillFiles,
        out: &mut Vec<Vec<AggValue>>,
    ) -> io::Result<()>
    where
        O: IntoIterator<Item = Vec<AggValue>>,
    {
        let mut bnl_probe_writer: Option<BufWriter<File>> = None;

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
                if batch0_bnl_overflow {
                    let matched =
                        self.probe_table_chunk(table, hash, &key_bytes, &outer_row, false, out);
                    let skip_future =
                        matches!(self.join_type, JoinType::Semi | JoinType::Anti) && matched;
                    if !skip_future {
                        if bnl_probe_writer.is_none() {
                            bnl_probe_writer = Some(spills.create_bnl_probe_writer(0, 0)?);
                        }
                        let w = bnl_probe_writer.as_mut().unwrap();
                        spills.bytes_written +=
                            write_bnl_probe_record(w, hash, &key_bytes, matched, &outer_row)?;
                    }
                } else {
                    self.probe_table(table, hash, &key_bytes, &outer_row, inner_width, out);
                }
            } else {
                spills.write_probe(batch, hash, &key_bytes, &outer_row)?;
                self.stats.spilled_probe_rows += 1;
            }
        }

        if let Some(mut w) = bnl_probe_writer {
            w.flush()?;
        }
        spills.finish_probe_writes()?;

        if matches!(self.join_type, JoinType::Right | JoinType::Full) {
            self.emit_unmatched_table(skew_table, *outer_width, out);
            self.emit_unmatched_table(table, *outer_width, out);
        }

        if batch0_bnl_overflow {
            self.run_bnl_remaining_chunks(
                table,
                0,
                skew_table.used_bytes,
                *outer_width,
                inner_width,
                spills,
                out,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn probe_spilled_batches(
        &mut self,
        table: &mut ChainedHashTable,
        skew_mem_bytes: usize,
        num_batches: &mut usize,
        outer_width: usize,
        inner_width: usize,
        spills: &mut BatchSpillFiles,
        out: &mut Vec<Vec<AggValue>>,
    ) -> io::Result<()> {
        let mut batch = 1usize;
        while batch < *num_batches {
            table.clear();
            let mut batch_bnl_overflow = false;

            if let Some(mut build_reader) = spills.open_build_reader(batch)? {
                while let Some((hash, key_bytes, row)) = read_spill_record(&mut build_reader)? {
                    let target_batch = batch_for_hash(hash, *num_batches);
                    if target_batch == batch {
                        self.insert_into_active_batch(
                            table,
                            batch,
                            num_batches,
                            skew_mem_bytes,
                            hash,
                            key_bytes,
                            row,
                            &mut batch_bnl_overflow,
                            spills,
                        )?;
                    } else {
                        debug_assert!(target_batch > batch);
                        spills.write_build(target_batch, hash, &key_bytes, &row)?;
                    }
                }
            }

            let mut bnl_probe_writer: Option<BufWriter<File>> = None;
            if let Some(mut probe_reader) = spills.open_probe_reader(batch)? {
                while let Some((hash, key_bytes, outer_row)) = read_spill_record(&mut probe_reader)?
                {
                    let target_batch = batch_for_hash(hash, *num_batches);
                    if target_batch != batch {
                        debug_assert!(target_batch > batch);
                        spills.write_probe(target_batch, hash, &key_bytes, &outer_row)?;
                        self.stats.spilled_probe_rows += 1;
                        continue;
                    }

                    if batch_bnl_overflow {
                        let matched =
                            self.probe_table_chunk(table, hash, &key_bytes, &outer_row, false, out);
                        let skip_future =
                            matches!(self.join_type, JoinType::Semi | JoinType::Anti) && matched;
                        if !skip_future {
                            if bnl_probe_writer.is_none() {
                                bnl_probe_writer = Some(spills.create_bnl_probe_writer(batch, 0)?);
                            }
                            let w = bnl_probe_writer.as_mut().unwrap();
                            spills.bytes_written +=
                                write_bnl_probe_record(w, hash, &key_bytes, matched, &outer_row)?;
                        }
                    } else {
                        self.probe_table(table, hash, &key_bytes, &outer_row, inner_width, out);
                    }
                }
            }

            if let Some(mut w) = bnl_probe_writer {
                w.flush()?;
            }

            if matches!(self.join_type, JoinType::Right | JoinType::Full) {
                self.emit_unmatched_table(table, outer_width, out);
            }

            if batch_bnl_overflow {
                self.run_bnl_remaining_chunks(
                    table,
                    batch,
                    skew_mem_bytes,
                    outer_width,
                    inner_width,
                    spills,
                    out,
                )?;
            }

            batch += 1;
        }
        Ok(())
    }

    /// Streams remaining overflow build rows from `bnl_build_{batch}` in
    /// `work_mem`-bounded chunks, sequentially scanning the batch's probe
    /// stream for each chunk (Block Nested Loop fallback for oversized keys).
    #[allow(clippy::too_many_arguments)]
    fn run_bnl_remaining_chunks(
        &mut self,
        table: &mut ChainedHashTable,
        batch: usize,
        skew_mem_bytes: usize,
        outer_width: usize,
        inner_width: usize,
        spills: &mut BatchSpillFiles,
        out: &mut Vec<Vec<AggValue>>,
    ) -> io::Result<()> {
        let Some(mut build_reader) = spills.open_bnl_build_reader(batch)? else {
            return Ok(());
        };

        let mut pending = read_spill_record(&mut build_reader)?;
        let mut probe_pass = 0usize;

        while pending.is_some() {
            table.clear();
            while let Some((hash, key_bytes, row)) = pending.take() {
                let bytes = entry_mem_bytes(&key_bytes, &row);
                if table.count > 0 && table.used_bytes + bytes > self.work_mem_bytes {
                    pending = Some((hash, key_bytes, row));
                    break;
                }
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
                pending = read_spill_record(&mut build_reader)?;
            }

            if table.count == 0 {
                break;
            }
            self.stats.bnl_chunks += 1;
            let is_last_chunk = pending.is_none();

            let mut next_probe_writer: Option<BufWriter<File>> = None;
            if let Some(mut probe_reader) = spills.open_bnl_probe_reader(batch, probe_pass)? {
                while let Some((hash, key_bytes, matched_so_far, outer_row)) =
                    read_bnl_probe_record(&mut probe_reader)?
                {
                    let chunk_matched = self.probe_table_chunk(
                        table,
                        hash,
                        &key_bytes,
                        &outer_row,
                        matched_so_far,
                        out,
                    );
                    let now_matched = matched_so_far || chunk_matched;

                    if is_last_chunk {
                        if !now_matched {
                            self.emit_unmatched_outer(&outer_row, inner_width, out);
                        }
                    } else {
                        let skip_future = matches!(self.join_type, JoinType::Semi | JoinType::Anti)
                            && now_matched;
                        if !skip_future {
                            if next_probe_writer.is_none() {
                                next_probe_writer =
                                    Some(spills.create_bnl_probe_writer(batch, probe_pass + 1)?);
                            }
                            let w = next_probe_writer.as_mut().unwrap();
                            spills.bytes_written += write_bnl_probe_record(
                                w,
                                hash,
                                &key_bytes,
                                now_matched,
                                &outer_row,
                            )?;
                        }
                    }
                }
            }
            if let Some(mut w) = next_probe_writer {
                w.flush()?;
            }
            spills.remove_bnl_probe(batch, probe_pass);
            probe_pass += 1;

            if matches!(self.join_type, JoinType::Right | JoinType::Full) {
                self.emit_unmatched_table(table, outer_width, out);
            }
        }

        drop(build_reader);
        spills.remove_bnl_build(batch)?;
        spills.remove_bnl_probe(batch, probe_pass);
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
        let matched = self.probe_table_chunk(table, hash, key_bytes, outer_row, false, out);
        if !matched {
            self.emit_unmatched_outer(outer_row, inner_width, out);
        }
    }

    /// Probes one in-memory build chunk for `outer_row`, returning whether any
    /// build entry matched in this chunk. Defers unmatched outer emission so
    /// multi-chunk Block Nested Loop joins can track `matched_so_far`.
    fn probe_table_chunk(
        &mut self,
        table: &mut ChainedHashTable,
        hash: u64,
        key_bytes: &[u8],
        outer_row: &[AggValue],
        already_matched: bool,
        out: &mut Vec<Vec<AggValue>>,
    ) -> bool {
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
                        if !already_matched {
                            out.push(outer_row.to_vec());
                            self.stats.tuples_emitted += 1;
                        }
                        break;
                    }
                    JoinType::Anti => break,
                }
            }
        }
        matched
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

/// Doubles `num_batches` and spills entries in `current_batch` whose new batch
/// is `!= current_batch` (strictly `> current_batch`) out to disk
/// (`ExecHashIncreaseNumBatches`). Also re-partitions any BNL overflow file for
/// `current_batch` if present.
fn increase_num_batches_for_batch(
    table: &mut ChainedHashTable,
    current_batch: usize,
    num_batches: &mut usize,
    bnl_overflow: &mut bool,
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
            if batch == current_batch {
                match new_first_hash {
                    None => new_first_hash = Some(entry.hash),
                    Some(h) if h != entry.hash => new_multiple_hashes = true,
                    Some(_) => {}
                }
                new_used += entry_mem_bytes(&entry.key_bytes, &entry.row);
                new_count += 1;
                chain.push(entry);
            } else {
                debug_assert!(batch > current_batch);
                spills.write_build(batch, entry.hash, &entry.key_bytes, &entry.row)?;
                spilled_count += 1;
            }
        }
    }

    table.used_bytes = new_used;
    table.count = new_count;
    table.first_hash = new_first_hash;
    table.multiple_hashes = new_multiple_hashes;

    // If `current_batch` had earlier single-key BNL overflow rows, re-route any
    // rows that now hash to a higher batch `> current_batch`.
    if *bnl_overflow {
        if let Some(mut reader) = spills.open_bnl_build_reader(current_batch)? {
            let mut kept = Vec::new();
            while let Some((hash, key_bytes, row)) = read_spill_record(&mut reader)? {
                let batch = batch_for_hash(hash, new_batches);
                if batch == current_batch {
                    kept.push((hash, key_bytes, row));
                } else {
                    debug_assert!(batch > current_batch);
                    spills.write_build(batch, hash, &key_bytes, &row)?;
                    spilled_count += 1;
                }
            }
            drop(reader);
            spills.remove_bnl_build(current_batch)?;
            *bnl_overflow = !kept.is_empty();
            for (hash, key_bytes, row) in kept {
                spills.write_bnl_build(current_batch, hash, &key_bytes, &row)?;
            }
        } else {
            *bnl_overflow = false;
        }
    }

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

fn write_bnl_probe_record<W: Write>(
    writer: &mut W,
    hash: u64,
    key_bytes: &[u8],
    matched: bool,
    row: &[AggValue],
) -> io::Result<u64> {
    writer.write_all(&hash.to_le_bytes())?;
    writer.write_all(&[u8::from(matched)])?;
    writer.write_all(&(key_bytes.len() as u32).to_le_bytes())?;
    writer.write_all(key_bytes)?;
    let row_written = write_row(writer, row)?;
    Ok(13 + key_bytes.len() as u64 + row_written)
}

type BnlProbeRecord = (u64, Vec<u8>, bool, Vec<AggValue>);

fn read_bnl_probe_record<R: Read>(reader: &mut R) -> io::Result<Option<BnlProbeRecord>> {
    let mut hdr = [0u8; 13];
    match reader.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let hash = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
    let matched = hdr[8] != 0;
    let key_len = u32::from_le_bytes(hdr[9..13].try_into().unwrap()) as usize;
    let mut key_bytes = vec![0u8; key_len];
    reader.read_exact(&mut key_bytes)?;
    let row = read_row(reader)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated row in BNL probe spill file",
        )
    })?;
    Ok(Some((hash, key_bytes, matched, row)))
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
