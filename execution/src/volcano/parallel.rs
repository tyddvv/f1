//! PostgreSQL-style Intra-Query Parallel Volcano Operators
//! (`nodeGatherMerge.c`, `nodeAgg.c` Partial/Finalize, `nodeHashjoin.c`
//! Shared Parallel Hash Join).
//!
//! - [`GatherMergeOperator`] — k-way min-heap merge of pre-sorted parallel
//!   worker output streams into a single globally ordered Volcano stream.
//! - [`ParallelAggOperator`] — 2-phase **Partial `HashAggregate` → Gather →
//!   Finalize `HashAggregate`** across `num_workers` workers using
//!   [`AggState::combine`].
//! - [`ParallelHashJoinOperator`] — barrier-synchronized **Shared Parallel
//!   Hash Join** (`PHJ_BUILD_HASH_INNERS` → `Barrier` → `PHJ_PROBE` → `Gather`).

use crate::agg::{AggSpec, AggState, AggValue};
use crate::sort::{NullsOrder, SortDirection};
use crate::volcano::adapters::SortKeySpec;
use crate::volcano::{Operator, Tuple};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Barrier, Mutex};
use std::thread;

// ---------------------------------------------------------------------------
// 1. GatherMergeOperator (`nodeGatherMerge.c`)
// ---------------------------------------------------------------------------

struct MergeEntry {
    key_tuple: Tuple,
    stream_idx: usize,
    sort_keys: Vec<SortKeySpec>,
}

fn compare_tuples_by_keys(a: &[AggValue], b: &[AggValue], keys: &[SortKeySpec]) -> Ordering {
    for spec in keys {
        let va = a.get(spec.col_idx).unwrap_or(&AggValue::Null);
        let vb = b.get(spec.col_idx).unwrap_or(&AggValue::Null);
        let ord = match (matches!(va, AggValue::Null), matches!(vb, AggValue::Null)) {
            (true, true) => Ordering::Equal,
            (true, false) => match spec.nulls {
                NullsOrder::NullsFirst => Ordering::Less,
                NullsOrder::NullsLast => Ordering::Greater,
            },
            (false, true) => match spec.nulls {
                NullsOrder::NullsFirst => Ordering::Greater,
                NullsOrder::NullsLast => Ordering::Less,
            },
            (false, false) => {
                let raw = va.cmp(vb);
                match spec.direction {
                    SortDirection::Asc => raw,
                    SortDirection::Desc => raw.reverse(),
                }
            }
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

impl PartialEq for MergeEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for MergeEntry {}

impl PartialOrd for MergeEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MergeEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_tuples_by_keys(&self.key_tuple, &other.key_tuple, &self.sort_keys)
            .then_with(|| self.stream_idx.cmp(&other.stream_idx))
    }
}

/// PostgreSQL-style `Gather Merge` Volcano operator (`nodeGatherMerge.c`).
///
/// Merges `K` pre-sorted parallel worker streams into a single globally sorted
/// pull-based [`Operator`] stream using a `K`-way min-heap (`O(N log K)`).
pub struct GatherMergeOperator {
    source_streams: Vec<Vec<Tuple>>,
    cursors: Vec<VecDeque<Tuple>>,
    sort_keys: Vec<SortKeySpec>,
    heap: BinaryHeap<Reverse<MergeEntry>>,
    is_open: bool,
}

impl GatherMergeOperator {
    /// Creates a [`GatherMergeOperator`] merging pre-sorted worker `streams`
    /// ordered by `sort_keys`.
    pub fn new(streams: Vec<Vec<Tuple>>, sort_keys: Vec<SortKeySpec>) -> Self {
        Self {
            source_streams: streams,
            cursors: Vec::new(),
            sort_keys,
            heap: BinaryHeap::new(),
            is_open: false,
        }
    }
}

impl Operator for GatherMergeOperator {
    fn open(&mut self) -> io::Result<()> {
        self.cursors = self
            .source_streams
            .iter()
            .map(|s| VecDeque::from(s.clone()))
            .collect();
        self.heap.clear();

        for (idx, cursor) in self.cursors.iter_mut().enumerate() {
            if let Some(tuple) = cursor.pop_front() {
                self.heap.push(Reverse(MergeEntry {
                    key_tuple: tuple,
                    stream_idx: idx,
                    sort_keys: self.sort_keys.clone(),
                }));
            }
        }
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "GatherMergeOperator::next called before open",
            ));
        }
        let Some(Reverse(entry)) = self.heap.pop() else {
            return Ok(None);
        };
        let stream_idx = entry.stream_idx;
        if let Some(next_tuple) = self.cursors[stream_idx].pop_front() {
            self.heap.push(Reverse(MergeEntry {
                key_tuple: next_tuple,
                stream_idx,
                sort_keys: self.sort_keys.clone(),
            }));
        }
        Ok(Some(entry.key_tuple))
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.cursors.clear();
        self.heap.clear();
        Ok(())
    }

    fn name(&self) -> &'static str {
        "GatherMerge"
    }
}

// ---------------------------------------------------------------------------
// 2. ParallelAggOperator (`Partial HashAggregate -> Gather -> Finalize HashAggregate`)
// ---------------------------------------------------------------------------

/// Telemetry recorded by [`ParallelAggOperator`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ParallelAggStats {
    /// Number of parallel workers executed.
    pub workers_used: usize,
    /// Total input rows processed across all workers.
    pub input_rows: usize,
    /// Total partial group states emitted by workers before leader finalization.
    pub partial_groups_merged: usize,
    /// Final distinct output groups produced.
    pub output_groups: usize,
}

/// PostgreSQL-style **2-Phase Parallel `HashAggregate`** Volcano operator:
/// 1. **Partial `HashAggregate`** in `num_workers` workers (each builds a local
///    per-group [`AggState`] map over its disjoint partition).
/// 2. **Gather + Finalize `HashAggregate`** in the Leader merging worker partial
///    states via [`AggState::combine`] and emitting finalized group rows.
pub struct ParallelAggOperator {
    input_rows: Vec<Tuple>,
    group_cols: Vec<usize>,
    agg_specs: Vec<AggSpec>,
    num_workers: usize,
    output: VecDeque<Tuple>,
    stats: ParallelAggStats,
    is_open: bool,
}

impl ParallelAggOperator {
    /// Creates a [`ParallelAggOperator`] aggregating `input_rows` by
    /// `group_cols` across `num_workers` parallel workers.
    pub fn new(
        input_rows: Vec<Tuple>,
        group_cols: Vec<usize>,
        agg_specs: Vec<AggSpec>,
        num_workers: usize,
    ) -> Self {
        Self {
            input_rows,
            group_cols,
            agg_specs,
            num_workers: num_workers.max(1),
            output: VecDeque::new(),
            stats: ParallelAggStats::default(),
            is_open: false,
        }
    }

    /// Returns execution telemetry from the most recent run.
    pub fn stats(&self) -> ParallelAggStats {
        self.stats
    }
}

impl Operator for ParallelAggOperator {
    fn open(&mut self) -> io::Result<()> {
        let total_rows = self.input_rows.len();
        let workers = self.num_workers.min(total_rows.max(1));
        let chunk_size = total_rows.div_ceil(workers).max(1);

        let group_cols = &self.group_cols;
        let agg_specs = &self.agg_specs;

        // Phase 1: Partial HashAggregate inside each parallel worker.
        let partial_maps: Vec<HashMap<Vec<AggValue>, Vec<AggState>>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for chunk in self.input_rows.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut local: HashMap<Vec<AggValue>, Vec<AggState>> = HashMap::new();
                    for row in chunk {
                        let key: Vec<AggValue> = group_cols
                            .iter()
                            .map(|&col| row.get(col).cloned().unwrap_or(AggValue::Null))
                            .collect();
                        let states = local.entry(key).or_insert_with(|| {
                            agg_specs.iter().map(|s| AggState::init(s.func)).collect()
                        });
                        for (st, spec) in states.iter_mut().zip(agg_specs.iter()) {
                            st.advance(*spec, row);
                        }
                    }
                    local
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("parallel agg worker panicked"))
                .collect()
        });

        // Phase 2: Gather + Finalize HashAggregate in Leader via `AggState::combine`.
        let mut merged: HashMap<Vec<AggValue>, Vec<AggState>> = HashMap::new();
        let mut partial_groups_merged = 0usize;
        for local_map in partial_maps {
            partial_groups_merged += local_map.len();
            for (key, partial_states) in local_map {
                merged
                    .entry(key)
                    .and_modify(|existing| {
                        for (dst, src) in existing.iter_mut().zip(partial_states.iter()) {
                            dst.combine(src);
                        }
                    })
                    .or_insert(partial_states);
            }
        }

        // Plain aggregate (`GROUP BY` empty) with 0 input rows emits 1 row (`COUNT(*) = 0`).
        if merged.is_empty() && self.group_cols.is_empty() {
            let init_states = self
                .agg_specs
                .iter()
                .map(|s| AggState::init(s.func))
                .collect();
            merged.insert(Vec::new(), init_states);
        }

        let mut rows: Vec<Tuple> = merged
            .into_iter()
            .map(|(mut key, states)| {
                for st in &states {
                    key.push(st.finalize());
                }
                key
            })
            .collect();
        rows.sort();

        self.output = VecDeque::from(rows);
        self.stats = ParallelAggStats {
            workers_used: workers,
            input_rows: total_rows,
            partial_groups_merged,
            output_groups: self.output.len(),
        };
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "ParallelAggOperator::next called before open",
            ));
        }
        Ok(self.output.pop_front())
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.output.clear();
        Ok(())
    }

    fn name(&self) -> &'static str {
        "ParallelHashAggregate"
    }
}

// ---------------------------------------------------------------------------
// 3. ParallelHashJoinOperator (`PHJ_BUILD_HASH_INNERS -> Barrier -> PHJ_PROBE -> Gather`)
// ---------------------------------------------------------------------------

/// Telemetry recorded by [`ParallelHashJoinOperator`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ParallelHashJoinStats {
    /// Number of parallel workers executed.
    pub workers_used: usize,
    /// Total build-side (inner) tuples inserted into the shared hash table.
    pub build_rows: usize,
    /// Total probe-side (outer) tuples probed against the shared hash table.
    pub probe_rows: usize,
    /// Total joined output tuples gathered.
    pub output_rows: usize,
}

/// PostgreSQL-style **Shared Parallel Hash Join** Volcano operator
/// (`nodeHashjoin.c` / `nodeHash.c`):
/// 1. All `num_workers` workers concurrently build a lock-striped shared hash
///    table over the inner relation (`PHJ_BUILD_HASH_INNERS`).
/// 2. Workers synchronize at a phase [`Barrier`].
/// 3. All `num_workers` workers concurrently probe the outer relation against
///    the shared hash table (`PHJ_PROBE`) and stream joined tuples to `Gather`.
pub struct ParallelHashJoinOperator {
    outer_rows: Vec<Tuple>,
    inner_rows: Vec<Tuple>,
    outer_key_col: usize,
    inner_key_col: usize,
    num_workers: usize,
    output: VecDeque<Tuple>,
    stats: ParallelHashJoinStats,
    is_open: bool,
}

impl ParallelHashJoinOperator {
    /// Creates a [`ParallelHashJoinOperator`] joining `outer_rows[outer_key_col]`
    /// with `inner_rows[inner_key_col]` across `num_workers` workers.
    pub fn new(
        outer_rows: Vec<Tuple>,
        inner_rows: Vec<Tuple>,
        outer_key_col: usize,
        inner_key_col: usize,
        num_workers: usize,
    ) -> Self {
        Self {
            outer_rows,
            inner_rows,
            outer_key_col,
            inner_key_col,
            num_workers: num_workers.max(1),
            output: VecDeque::new(),
            stats: ParallelHashJoinStats::default(),
            is_open: false,
        }
    }

    /// Returns execution telemetry from the most recent join.
    pub fn stats(&self) -> ParallelHashJoinStats {
        self.stats
    }
}

impl Operator for ParallelHashJoinOperator {
    fn open(&mut self) -> io::Result<()> {
        let num_buckets = 64usize;
        let shared_table: Vec<Mutex<HashMap<AggValue, Vec<Tuple>>>> = (0..num_buckets)
            .map(|_| Mutex::new(HashMap::new()))
            .collect();

        let workers = self.num_workers.max(1);
        let barrier = Barrier::new(workers);
        let build_cursor = AtomicUsize::new(0);
        let probe_cursor = AtomicUsize::new(0);

        let inner = &self.inner_rows;
        let outer = &self.outer_rows;
        let inner_key_col = self.inner_key_col;
        let outer_key_col = self.outer_key_col;
        let table_ref = &shared_table;
        let barrier_ref = &barrier;
        let build_ref = &build_cursor;
        let probe_ref = &probe_cursor;

        let worker_outputs: Vec<Vec<Tuple>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(move || {
                    // Phase 1: Parallel Hash Build (`PHJ_BUILD_HASH_INNERS`).
                    loop {
                        let idx = build_ref.fetch_add(1, AtomicOrdering::AcqRel);
                        if idx >= inner.len() {
                            break;
                        }
                        let row = &inner[idx];
                        let key = row.get(inner_key_col).cloned().unwrap_or(AggValue::Null);
                        if matches!(key, AggValue::Null) {
                            continue;
                        }
                        let b = hash_agg_value(&key) % num_buckets;
                        table_ref[b]
                            .lock()
                            .expect("parallel hash bucket poisoned")
                            .entry(key)
                            .or_default()
                            .push(row.clone());
                    }

                    // Phase Barrier: wait until all workers complete the shared hash build.
                    barrier_ref.wait();

                    // Phase 2: Parallel Hash Probe (`PHJ_PROBE`).
                    let mut local_matches = Vec::new();
                    loop {
                        let idx = probe_ref.fetch_add(1, AtomicOrdering::AcqRel);
                        if idx >= outer.len() {
                            break;
                        }
                        let outer_row = &outer[idx];
                        let key = outer_row
                            .get(outer_key_col)
                            .cloned()
                            .unwrap_or(AggValue::Null);
                        if matches!(key, AggValue::Null) {
                            continue;
                        }
                        let b = hash_agg_value(&key) % num_buckets;
                        let guard = table_ref[b].lock().expect("parallel hash bucket poisoned");
                        if let Some(matches) = guard.get(&key) {
                            for inner_row in matches {
                                let mut combined =
                                    Vec::with_capacity(outer_row.len() + inner_row.len());
                                combined.extend_from_slice(outer_row);
                                combined.extend_from_slice(inner_row);
                                local_matches.push(combined);
                            }
                        }
                    }
                    local_matches
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("parallel hash join worker panicked"))
                .collect()
        });

        self.output.clear();
        for batch in worker_outputs {
            for row in batch {
                self.output.push_back(row);
            }
        }

        self.stats = ParallelHashJoinStats {
            workers_used: workers,
            build_rows: self.inner_rows.len(),
            probe_rows: self.outer_rows.len(),
            output_rows: self.output.len(),
        };
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "ParallelHashJoinOperator::next called before open",
            ));
        }
        Ok(self.output.pop_front())
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.output.clear();
        Ok(())
    }

    fn name(&self) -> &'static str {
        "ParallelHashJoin"
    }
}

fn hash_agg_value(v: &AggValue) -> usize {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish() as usize
}
