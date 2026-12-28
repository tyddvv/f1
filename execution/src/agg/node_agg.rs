//! PostgreSQL-style Aggregation executor (`src/backend/executor/nodeAgg.c`).
//!
//! Implements all four PostgreSQL [`AggStrategy`] modes:
//! 1. [`AggStrategy::Plain`] (`AGG_PLAIN`) — Ungrouped aggregation in `O(1)`
//!    memory (always emits 1 row even on empty input).
//! 2. [`AggStrategy::Sorted`] (`AGG_SORTED` / `GroupAggregate`) — Streams
//!    presorted input in `O(1)` memory, or sorts via [`Tuplesort`] (quicksort
//!    or external K-way merge) before streaming.
//! 3. [`AggStrategy::Hashed`] (`AGG_HASHED` / `HashAggregate`) — Uses
//!    [`SimpleHash`] (`simplehash.h`) mapping `group_key -> Vec<AggState>`,
//!    with PostgreSQL 13+ hash-partitioned disk spilling when distinct groups
//!    exceed `work_mem`.
//! 4. [`AggStrategy::Mixed`] (`AGG_MIXED` / `GROUPING SETS`) — Evaluates
//!    multiple grouping sets (`ROLLUP`, `CUBE`, `GROUPING SETS`), filling
//!    non-grouped columns with `NULL`.

use crate::agg::function::{
    decode_row, encode_row, normalize_group_keys, read_row, write_row, AggSpec, AggState, AggValue,
    GroupRow,
};
use crate::sort::{NullsOrder, SortDirection, SortMethod, Tuplesort};
use access::hash::SimpleHash;
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

/// Number of hash-spill partitions created when `HashAggregate` exceeds
/// `work_mem` (mirrors `HASHAGG_INITIAL_PARTITIONS` in `nodeAgg.c`).
pub const HASHAGG_SPILL_PARTITIONS: usize = 16;

/// PostgreSQL `AggStrategy` (`src/include/nodes/nodes.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggStrategy {
    /// Ungrouped aggregation (`AGG_PLAIN`).
    Plain,
    /// Sort-based grouping (`AGG_SORTED` / `GroupAggregate`).
    Sorted,
    /// Hash-based grouping (`AGG_HASHED` / `HashAggregate` with PG 13+ disk spill).
    Hashed,
    /// Combined `GROUPING SETS` / `ROLLUP` / `CUBE` (`AGG_MIXED`).
    Mixed,
}

/// Execution telemetry mirroring PostgreSQL `EXPLAIN (ANALYZE)` Aggregate stats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AggStats {
    /// Aggregation strategy executed.
    pub strategy: AggStrategy,
    /// Total input rows consumed.
    pub tuples_input: u64,
    /// Total output group rows emitted.
    pub groups_emitted: u64,
    /// Peak in-memory bytes used by hash table entries / states.
    pub peak_mem_bytes: usize,
    /// Number of disk spill partitions created (`0` if everything fit in `work_mem`).
    pub partitions_spilled: usize,
    /// Total bytes written to temporary spill files on disk.
    pub disk_bytes_written: u64,
    /// Whether `Sorted` mode had to spill to an external merge sort.
    pub used_external_sort: bool,
}

/// Temporary disk-backed hash spill partitions cleaned up automatically on `Drop`.
struct SpillPartitions {
    paths: Vec<Option<PathBuf>>,
    writers: Vec<Option<BufWriter<File>>>,
    temp_dir: PathBuf,
    pass_id: u64,
    bytes_written: u64,
    created_count: usize,
}

impl SpillPartitions {
    fn new(temp_dir: &Path, pass_id: u64, num_partitions: usize) -> io::Result<Self> {
        fs::create_dir_all(temp_dir)?;
        Ok(Self {
            paths: vec![None; num_partitions],
            writers: (0..num_partitions).map(|_| None).collect(),
            temp_dir: temp_dir.to_path_buf(),
            pass_id,
            bytes_written: 0,
            created_count: 0,
        })
    }

    fn write_to(&mut self, part: usize, row: &[AggValue]) -> io::Result<()> {
        if self.writers[part].is_none() {
            let path = self
                .temp_dir
                .join(format!("pg_hashagg_p{}_b{:03}.spill", self.pass_id, part));
            let file = File::create(&path)?;
            self.paths[part] = Some(path);
            self.writers[part] = Some(BufWriter::new(file));
            self.created_count += 1;
        }
        let writer = self.writers[part].as_mut().unwrap();
        let written = write_row(writer, row)?;
        self.bytes_written += written;
        Ok(())
    }

    fn finish_writing(&mut self) -> io::Result<Vec<PathBuf>> {
        let mut active = Vec::new();
        for (writer_slot, path_slot) in self.writers.iter_mut().zip(&self.paths) {
            if let Some(mut w) = writer_slot.take() {
                w.flush()?;
                if let Some(p) = path_slot {
                    active.push(p.clone());
                }
            }
        }
        Ok(active)
    }
}

impl Drop for SpillPartitions {
    fn drop(&mut self) {
        self.writers.clear();
        for path in self.paths.iter().flatten() {
            let _ = fs::remove_file(path);
        }
    }
}

/// PostgreSQL-style Aggregate executor node (`AggState` / `ExecAgg` in `nodeAgg.c`).
pub struct AggNode {
    strategy: AggStrategy,
    group_cols: Vec<usize>,
    grouping_sets: Vec<Vec<usize>>,
    aggs: Vec<AggSpec>,
    work_mem_bytes: usize,
    input_presorted: bool,
    temp_dir: PathBuf,
    stats: AggStats,
    next_pass_id: u64,
}

impl AggNode {
    /// Creates an ungrouped `AGG_PLAIN` node (e.g., `SELECT COUNT(*), AVG(x) FROM t`).
    pub fn new_plain(aggs: Vec<AggSpec>) -> Self {
        Self::with_config(
            AggStrategy::Plain,
            Vec::new(),
            Vec::new(),
            aggs,
            usize::MAX,
            true,
            PathBuf::new(),
        )
    }

    /// Creates a sort-based `AGG_SORTED` (`GroupAggregate`) node.
    ///
    /// When `input_presorted` is `true`, streams input in `O(1)` memory without
    /// sorting (e.g., fed by an `nbtree` index scan). When `false`, sorts input
    /// via [`Tuplesort`] bounded by `work_mem_bytes`.
    pub fn new_sorted(
        group_cols: Vec<usize>,
        aggs: Vec<AggSpec>,
        work_mem_bytes: usize,
        input_presorted: bool,
        temp_dir: PathBuf,
    ) -> Self {
        Self::with_config(
            AggStrategy::Sorted,
            group_cols,
            Vec::new(),
            aggs,
            work_mem_bytes,
            input_presorted,
            temp_dir,
        )
    }

    /// Creates a hash-based `AGG_HASHED` (`HashAggregate`) node backed by
    /// [`SimpleHash`] with PostgreSQL 13+ partitioned disk spilling whenever
    /// distinct groups exceed `work_mem_bytes`.
    pub fn new_hashed(
        group_cols: Vec<usize>,
        aggs: Vec<AggSpec>,
        work_mem_bytes: usize,
        temp_dir: PathBuf,
    ) -> Self {
        Self::with_config(
            AggStrategy::Hashed,
            group_cols,
            Vec::new(),
            aggs,
            work_mem_bytes,
            false,
            temp_dir,
        )
    }

    /// Creates a `GROUPING SETS` / `ROLLUP` / `CUBE` (`AGG_MIXED`) node.
    ///
    /// `all_group_cols` defines the canonical output key columns; each entry in
    /// `grouping_sets` is a subset of `all_group_cols` (omitted columns are
    /// emitted as [`AggValue::Null`]).
    pub fn new_mixed(
        all_group_cols: Vec<usize>,
        grouping_sets: Vec<Vec<usize>>,
        aggs: Vec<AggSpec>,
        work_mem_bytes: usize,
        temp_dir: PathBuf,
    ) -> Self {
        Self::with_config(
            AggStrategy::Mixed,
            all_group_cols,
            grouping_sets,
            aggs,
            work_mem_bytes,
            false,
            temp_dir,
        )
    }

    fn with_config(
        strategy: AggStrategy,
        group_cols: Vec<usize>,
        grouping_sets: Vec<Vec<usize>>,
        aggs: Vec<AggSpec>,
        work_mem_bytes: usize,
        input_presorted: bool,
        temp_dir: PathBuf,
    ) -> Self {
        Self {
            strategy,
            group_cols,
            grouping_sets,
            aggs,
            work_mem_bytes: work_mem_bytes.max(128),
            input_presorted,
            temp_dir,
            stats: AggStats {
                strategy,
                tuples_input: 0,
                groups_emitted: 0,
                peak_mem_bytes: 0,
                partitions_spilled: 0,
                disk_bytes_written: 0,
                used_external_sort: false,
            },
            next_pass_id: 0,
        }
    }

    /// Executes the aggregation over `input`, returning all finalized
    /// [`GroupRow`]s.
    pub fn execute<I>(&mut self, input: I) -> io::Result<Vec<GroupRow>>
    where
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        self.stats = AggStats {
            strategy: self.strategy,
            tuples_input: 0,
            groups_emitted: 0,
            peak_mem_bytes: 0,
            partitions_spilled: 0,
            disk_bytes_written: 0,
            used_external_sort: false,
        };

        match self.strategy {
            AggStrategy::Plain => Ok(self.exec_plain(input)),
            AggStrategy::Sorted => self.exec_sorted(input),
            AggStrategy::Hashed => self.exec_hashed(input),
            AggStrategy::Mixed => self.exec_mixed(input),
        }
    }

    /// Returns execution statistics from the most recent [`AggNode::execute`] call.
    pub fn stats(&self) -> AggStats {
        self.stats
    }

    /// `AGG_PLAIN`: accumulates a single group in `O(1)` memory.
    fn exec_plain<I>(&mut self, input: I) -> Vec<GroupRow>
    where
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let mut states = self.init_states();
        for row in input {
            self.stats.tuples_input += 1;
            self.advance_states(&mut states, &row);
        }
        self.stats.peak_mem_bytes = states.iter().map(AggState::mem_bytes).sum();
        self.stats.groups_emitted = 1;
        vec![GroupRow {
            group_keys: Vec::new(),
            values: finalize_states(&states),
        }]
    }

    /// `AGG_SORTED` (`GroupAggregate`): streams presorted input or sorts via
    /// [`Tuplesort`] first, then groups consecutive equal keys in `O(1)` memory.
    fn exec_sorted<I>(&mut self, input: I) -> io::Result<Vec<GroupRow>>
    where
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let mut out = Vec::new();
        let mut cur_keys: Option<Vec<AggValue>> = None;
        let mut cur_states = self.init_states();

        if self.input_presorted {
            for row in input {
                self.stats.tuples_input += 1;
                let keys = extract_group_keys(&self.group_cols, &row);
                self.stream_sorted_row(keys, &row, &mut cur_keys, &mut cur_states, &mut out);
            }
        } else {
            let mut sort = Tuplesort::new(
                self.work_mem_bytes,
                SortDirection::Asc,
                NullsOrder::NullsLast,
                self.temp_dir.clone(),
            );
            for row in input {
                self.stats.tuples_input += 1;
                let norm_key = normalize_group_keys(&self.group_cols, &row);
                let payload = encode_row(&row);
                sort.put_tuple(Some(&norm_key), payload)?;
            }
            sort.perform_sort()?;
            let sort_stats = sort.stats();
            self.stats.peak_mem_bytes = self.stats.peak_mem_bytes.max(sort_stats.peak_mem_bytes);
            self.stats.disk_bytes_written += sort_stats.disk_bytes_written;
            self.stats.used_external_sort = sort_stats.method == SortMethod::ExternalMerge;

            while let Some(tup) = sort.get_tuple()? {
                let row = decode_row(&tup.payload)?;
                let keys = extract_group_keys(&self.group_cols, &row);
                self.stream_sorted_row(keys, &row, &mut cur_keys, &mut cur_states, &mut out);
            }
        }

        if let Some(keys) = cur_keys.take() {
            self.stats.groups_emitted += 1;
            out.push(GroupRow {
                group_keys: keys,
                values: finalize_states(&cur_states),
            });
        }

        Ok(out)
    }

    fn stream_sorted_row(
        &mut self,
        keys: Vec<AggValue>,
        row: &[AggValue],
        cur_keys: &mut Option<Vec<AggValue>>,
        cur_states: &mut Vec<AggState>,
        out: &mut Vec<GroupRow>,
    ) {
        if let Some(prev) = cur_keys.as_ref() {
            if *prev != keys {
                self.stats.groups_emitted += 1;
                out.push(GroupRow {
                    group_keys: cur_keys.replace(keys).unwrap(),
                    values: finalize_states(cur_states),
                });
                *cur_states = self.init_states();
            }
        } else {
            *cur_keys = Some(keys);
        }
        self.advance_states(cur_states, row);
        let mem: usize = cur_states.iter().map(AggState::mem_bytes).sum();
        self.stats.peak_mem_bytes = self.stats.peak_mem_bytes.max(mem);
    }

    /// `AGG_HASHED` (`HashAggregate`): aggregates in [`SimpleHash`] with PG 13+
    /// partitioned disk spilling when groups exceed `work_mem_bytes`.
    fn exec_hashed<I>(&mut self, input: I) -> io::Result<Vec<GroupRow>>
    where
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let mut out = Vec::new();
        let group_cols = self.group_cols.clone();
        self.hash_agg_pass(input, &group_cols, 0, true, &mut out)?;
        Ok(out)
    }

    /// Runs one pass of `HashAggregate` over `rows` at recursion `depth`.
    ///
    /// - Existing groups in `SimpleHash` always update in-place in RAM.
    /// - New groups exceeding `work_mem_bytes` (once at least 1 group is in RAM)
    ///   are routed into [`HASHAGG_SPILL_PARTITIONS`] temporary files on disk.
    /// - After emitting all in-memory groups, recursively processes each spilled
    ///   partition file with salt `depth + 1`.
    fn hash_agg_pass<I>(
        &mut self,
        rows: I,
        group_cols: &[usize],
        depth: u64,
        count_as_input: bool,
        out: &mut Vec<GroupRow>,
    ) -> io::Result<()>
    where
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let mut table: SimpleHash<Vec<AggValue>, Vec<AggState>> = SimpleHash::new();
        let mut used_mem = 0usize;
        let mut spill: Option<SpillPartitions> = None;

        for row in rows {
            if count_as_input {
                self.stats.tuples_input += 1;
            }
            let keys = extract_group_keys(group_cols, &row);

            if let Some(states) = table.get_mut(&keys) {
                let before: usize = states.iter().map(AggState::mem_bytes).sum();
                self.advance_states(states, &row);
                let after: usize = states.iter().map(AggState::mem_bytes).sum();
                used_mem = used_mem.saturating_sub(before) + after;
                self.stats.peak_mem_bytes = self.stats.peak_mem_bytes.max(used_mem);
                continue;
            }

            // New group: check whether it fits within work_mem_bytes.
            let mut new_states = self.init_states();
            self.advance_states(&mut new_states, &row);
            let entry_mem = estimate_entry_mem(&keys, &new_states);

            if !table.is_empty() && used_mem + entry_mem > self.work_mem_bytes {
                // PG 13+ spill path: route unseen groups to hash-partitioned temp files.
                if spill.is_none() {
                    let pass_id = self.next_pass_id;
                    self.next_pass_id += 1;
                    spill = Some(SpillPartitions::new(
                        &self.temp_dir,
                        pass_id,
                        HASHAGG_SPILL_PARTITIONS,
                    )?);
                }
                let part = hash_group_partition(&keys, depth, HASHAGG_SPILL_PARTITIONS);
                spill.as_mut().unwrap().write_to(part, &row)?;
            } else {
                table.insert(keys, new_states);
                used_mem += entry_mem;
                self.stats.peak_mem_bytes = self.stats.peak_mem_bytes.max(used_mem);
            }
        }

        // Emit all groups accumulated in memory for this pass.
        for (keys, states) in table.iter() {
            self.stats.groups_emitted += 1;
            out.push(GroupRow {
                group_keys: keys.clone(),
                values: finalize_states(states),
            });
        }
        drop(table);

        // Recursively re-aggregate each spilled partition file.
        if let Some(mut spill_set) = spill {
            self.stats.partitions_spilled += spill_set.created_count;
            self.stats.disk_bytes_written += spill_set.bytes_written;
            let active_files = spill_set.finish_writing()?;

            for path in active_files {
                let file = File::open(&path)?;
                let mut reader = BufReader::new(file);
                let mut part_rows = Vec::new();
                while let Some(row) = read_row(&mut reader)? {
                    part_rows.push(row);
                }
                self.hash_agg_pass(part_rows, group_cols, depth + 1, false, out)?;
            }
            // `spill_set` drops here and deletes all temporary spill files.
        }

        Ok(())
    }

    /// `AGG_MIXED` (`GROUPING SETS` / `ROLLUP` / `CUBE`): evaluates each
    /// grouping set and pads omitted grouping columns with `AggValue::Null`.
    fn exec_mixed<I>(&mut self, input: I) -> io::Result<Vec<GroupRow>>
    where
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let rows: Vec<Vec<AggValue>> = input.into_iter().collect();
        self.stats.tuples_input = rows.len() as u64;

        let canonical_cols = self.group_cols.clone();
        let sets = self.grouping_sets.clone();
        let mut all_out = Vec::new();

        for gset in sets {
            if gset.is_empty() {
                // Empty grouping set `()`: plain grand-total aggregate.
                let mut states = self.init_states();
                for row in &rows {
                    self.advance_states(&mut states, row);
                }
                self.stats.groups_emitted += 1;
                all_out.push(GroupRow {
                    group_keys: vec![AggValue::Null; canonical_cols.len()],
                    values: finalize_states(&states),
                });
            } else {
                let mut set_out = Vec::new();
                self.hash_agg_pass(rows.iter().cloned(), &gset, 0, false, &mut set_out)?;
                // Expand each emitted row's `group_keys` to match `canonical_cols`,
                // placing `NULL` in columns omitted by this grouping set.
                for row in set_out {
                    let mut padded = vec![AggValue::Null; canonical_cols.len()];
                    for (pos, &col) in canonical_cols.iter().enumerate() {
                        if let Some(src_idx) = gset.iter().position(|&c| c == col) {
                            padded[pos] = row.group_keys[src_idx].clone();
                        }
                    }
                    all_out.push(GroupRow {
                        group_keys: padded,
                        values: row.values,
                    });
                }
            }
        }

        Ok(all_out)
    }

    fn init_states(&self) -> Vec<AggState> {
        self.aggs.iter().map(|s| AggState::init(s.func)).collect()
    }

    fn advance_states(&self, states: &mut [AggState], row: &[AggValue]) {
        for (state, &spec) in states.iter_mut().zip(&self.aggs) {
            state.advance(spec, row);
        }
    }
}

fn extract_group_keys(group_cols: &[usize], row: &[AggValue]) -> Vec<AggValue> {
    group_cols
        .iter()
        .map(|&idx| row.get(idx).cloned().unwrap_or(AggValue::Null))
        .collect()
}

fn finalize_states(states: &[AggState]) -> Vec<AggValue> {
    states.iter().map(AggState::finalize).collect()
}

fn estimate_entry_mem(keys: &[AggValue], states: &[AggState]) -> usize {
    let key_bytes: usize = keys.iter().map(AggValue::mem_bytes).sum();
    let state_bytes: usize = states.iter().map(AggState::mem_bytes).sum();
    std::mem::size_of::<Vec<AggValue>>()
        + std::mem::size_of::<Vec<AggState>>()
        + key_bytes
        + state_bytes
}

fn hash_group_partition(keys: &[AggValue], salt: u64, num_partitions: usize) -> usize {
    let mut hasher = DefaultHasher::new();
    salt.hash(&mut hasher);
    keys.hash(&mut hasher);
    (hasher.finish() as usize) % num_partitions
}
