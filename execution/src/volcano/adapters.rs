//! Volcano [`Operator`] implementations for PostgreSQL's core execution
//! operators in this crate:
//! - [`SortOperator`] (`nodeSort.c` over [`Tuplesort`])
//! - [`AggOperator`] (`nodeAgg.c` over [`AggNode`])
//! - [`NestLoopOperator`] (`nodeNestloop.c` — true pull-based tuple-at-a-time
//!   Volcano Nested Loop Join with `ExecReScan` and optional PG 14+ `Memoize`)
//! - [`IndexNestLoopOperator`] (pull-based Parameterized Index Nested Loop Join
//!   over [`InnerIndexProbe`])
//! - [`MergeJoinOperator`] (`nodeMergejoin.c` over [`MergeJoinNode`])
//! - [`HashJoinOperator`] (`nodeHashjoin.c` over [`HashJoinNode`])

use crate::agg::{decode_row, encode_row, AggNode, AggStats, AggValue};
use crate::join::{
    combine_outer_null, combine_rows, extract_join_key, row_mem_bytes, HashJoinNode,
    HashJoinNodeStats, InnerIndexProbe, JoinFilter, JoinKeySpec, JoinType, MergeJoinNode,
    MergeJoinStats, NestLoopStats,
};
use crate::sort::{NullsOrder, SortDirection, SortKeyValue, Tuplesort, TuplesortStats};
use crate::volcano::{drain_operator, BoxedOperator, Operator, Tuple};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static VOLCANO_SORT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Specification for a single `ORDER BY` key column in [`SortOperator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortKeySpec {
    /// Column index in the input tuple.
    pub col_idx: usize,
    /// Ascending or descending direction.
    pub direction: SortDirection,
    /// Null ordering (`NULLS FIRST` or `NULLS LAST`).
    pub nulls: NullsOrder,
}

impl SortKeySpec {
    /// Creates an ascending (`NULLS LAST`) sort key on `col_idx`.
    pub fn asc(col_idx: usize) -> Self {
        Self {
            col_idx,
            direction: SortDirection::Asc,
            nulls: NullsOrder::NullsLast,
        }
    }

    /// Creates a descending (`NULLS FIRST`) sort key on `col_idx`.
    pub fn desc(col_idx: usize) -> Self {
        Self {
            col_idx,
            direction: SortDirection::Desc,
            nulls: NullsOrder::NullsFirst,
        }
    }

    /// Creates a sort key with explicit direction and null ordering.
    pub fn new(col_idx: usize, direction: SortDirection, nulls: NullsOrder) -> Self {
        Self {
            col_idx,
            direction,
            nulls,
        }
    }
}

/// PostgreSQL-style `Sort` Volcano operator (`src/backend/executor/nodeSort.c`)
/// backed by [`Tuplesort`].
///
/// On the first [`Operator::next`] call, pulls all tuples from its child into
/// [`Tuplesort`] (supporting in-memory quicksort, Top-N bounded heapsort, and
/// `work_mem`-bounded external K-way merge sort) and then streams sorted tuples
/// one by one.
pub struct SortOperator<'a> {
    child: BoxedOperator<'a>,
    keys: Vec<SortKeySpec>,
    work_mem_bytes: usize,
    bound: Option<usize>,
    temp_dir: PathBuf,
    sorter: Option<Tuplesort>,
    run_temp_dir: Option<PathBuf>,
    last_stats: Option<TuplesortStats>,
    is_open: bool,
}

impl<'a> SortOperator<'a> {
    /// Creates a [`SortOperator`] over `child`.
    pub fn new(
        child: BoxedOperator<'a>,
        keys: Vec<SortKeySpec>,
        work_mem_bytes: usize,
        temp_dir: PathBuf,
    ) -> Self {
        Self {
            child,
            keys,
            work_mem_bytes,
            bound: None,
            temp_dir,
            sorter: None,
            run_temp_dir: None,
            last_stats: None,
            is_open: false,
        }
    }

    /// Enables PostgreSQL's Top-N bounded heapsort optimization (`LIMIT bound`).
    #[must_use]
    pub fn with_bound(mut self, bound: usize) -> Self {
        self.bound = Some(bound);
        self
    }

    /// Returns telemetry from the active or most recently completed sort run.
    pub fn stats(&self) -> Option<TuplesortStats> {
        self.sorter
            .as_ref()
            .map(Tuplesort::stats)
            .or(self.last_stats)
    }

    fn cleanup_sorter(&mut self) {
        if let Some(sorter) = self.sorter.take() {
            self.last_stats = Some(sorter.stats());
            drop(sorter);
        }
        if let Some(dir) = self.run_temp_dir.take() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

impl Drop for SortOperator<'_> {
    fn drop(&mut self) {
        self.cleanup_sorter();
    }
}

impl Operator for SortOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.cleanup_sorter();
        self.child.open()?;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other("SortOperator::next called before open"));
        }
        if self.sorter.is_none() {
            let seq = VOLCANO_SORT_SEQ.fetch_add(1, Ordering::Relaxed);
            let run_dir = self.temp_dir.join(format!("volcano_sort_{seq}"));
            let mut sorter = Tuplesort::new(
                self.work_mem_bytes,
                SortDirection::Asc,
                NullsOrder::NullsLast,
                run_dir.clone(),
            );
            if let Some(bound) = self.bound {
                sorter = sorter.with_bound(bound);
            }
            self.run_temp_dir = Some(run_dir);

            while let Some(row) = self.child.next()? {
                let key_vals: Vec<SortKeyValue> = self
                    .keys
                    .iter()
                    .map(|spec| {
                        row.get(spec.col_idx)
                            .map_or(SortKeyValue::Null, AggValue::to_sort_key_value)
                    })
                    .collect();
                let key_refs: Vec<(&SortKeyValue, SortDirection, NullsOrder)> = self
                    .keys
                    .iter()
                    .zip(&key_vals)
                    .map(|(spec, val)| (val, spec.direction, spec.nulls))
                    .collect();
                let payload = encode_row(&row);
                sorter.put_typed_tuple(&key_refs, payload)?;
            }
            sorter.perform_sort()?;
            self.last_stats = Some(sorter.stats());
            self.sorter = Some(sorter);
        }

        let sorter = self.sorter.as_mut().expect("sorter initialized above");
        match sorter.get_tuple()? {
            Some(tup) => Ok(Some(decode_row(&tup.payload)?)),
            None => Ok(None),
        }
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.cleanup_sorter();
        self.child.close()
    }

    fn name(&self) -> &'static str {
        "Sort"
    }
}

/// PostgreSQL-style `Aggregate` Volcano operator (`src/backend/executor/nodeAgg.c`)
/// wrapping [`AggNode`].
///
/// Emits each finalized [`crate::agg::GroupRow`] as a flat [`Tuple`] containing
/// `group_keys` followed by `values`.
pub struct AggOperator<'a> {
    child: BoxedOperator<'a>,
    node: AggNode,
    output: VecDeque<Tuple>,
    computed: bool,
    is_open: bool,
}

impl<'a> AggOperator<'a> {
    /// Creates an [`AggOperator`] driving `node` from `child`.
    pub fn new(child: BoxedOperator<'a>, node: AggNode) -> Self {
        Self {
            child,
            node,
            output: VecDeque::new(),
            computed: false,
            is_open: false,
        }
    }

    /// Returns execution statistics from the underlying [`AggNode`].
    pub fn stats(&self) -> AggStats {
        self.node.stats()
    }
}

impl Operator for AggOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.child.open()?;
        self.output.clear();
        self.computed = false;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other("AggOperator::next called before open"));
        }
        if !self.computed {
            let input_rows = drain_operator(self.child.as_mut())?;
            let groups = self.node.execute(input_rows)?;
            self.output = groups
                .into_iter()
                .map(|g| {
                    let mut row = Vec::with_capacity(g.group_keys.len() + g.values.len());
                    row.extend(g.group_keys);
                    row.extend(g.values);
                    row
                })
                .collect();
            self.computed = true;
        }
        Ok(self.output.pop_front())
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.output.clear();
        self.computed = false;
        self.child.close()
    }

    fn name(&self) -> &'static str {
        "Aggregate"
    }
}

/// Bounded PG 14+ `Memoize` cache used by [`NestLoopOperator`] and
/// [`IndexNestLoopOperator`].
struct VolcanoMemoizeCache {
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<Vec<AggValue>, (Vec<Tuple>, usize)>,
    order: VecDeque<Vec<AggValue>>,
}

impl VolcanoMemoizeCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(64),
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, key: &[AggValue]) -> Option<&[Tuple]> {
        self.entries.get(key).map(|(rows, _)| rows.as_slice())
    }

    fn insert(&mut self, key: Vec<AggValue>, rows: Vec<Tuple>, evictions: &mut u64) {
        let entry_bytes = Self::entry_mem_bytes(&key, &rows);
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some((_, old_bytes)) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
        }
        while self.used_bytes + entry_bytes > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, old_bytes)) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
                *evictions += 1;
            }
        }
        self.used_bytes += entry_bytes;
        self.order.push_back(key.clone());
        self.entries.insert(key, (rows, entry_bytes));
    }

    fn entry_mem_bytes(key: &[AggValue], rows: &[Tuple]) -> usize {
        let key_bytes: usize = key.iter().map(AggValue::mem_bytes).sum();
        let rows_bytes: usize = rows.iter().map(|r| row_mem_bytes(r)).sum();
        std::mem::size_of::<Vec<AggValue>>()
            + std::mem::size_of::<Vec<Tuple>>()
            + key_bytes
            + rows_bytes
    }
}

enum VolcanoNestLoopPred {
    Equi(JoinKeySpec),
    Theta(JoinFilter),
}

/// True pull-based PostgreSQL Nested Loop Join Volcano operator
/// (`src/backend/executor/nodeNestloop.c`).
///
/// Pulls one outer tuple at a time via `outer.next()`, rescans `inner` via
/// `inner.rescan()`, and yields matching joined tuples lazily on each
/// [`Operator::next`] call without materializing the full join output.
///
/// Wrap `inner` in [`crate::volcano::Materialize`] to mirror PostgreSQL's
/// `NestLoop -> Materialize` plan, or enable `.with_memoize(work_mem_bytes)`
/// for PG 14+ parameter caching on equi-joins.
pub struct NestLoopOperator<'a> {
    outer: BoxedOperator<'a>,
    inner: BoxedOperator<'a>,
    join_type: JoinType,
    predicate: VolcanoNestLoopPred,
    filter: Option<JoinFilter>,
    inner_width: Option<usize>,
    memoize_bytes: Option<usize>,

    // Runtime state across `next()` calls.
    is_open: bool,
    current_outer: Option<Tuple>,
    current_outer_key: Option<Vec<AggValue>>,
    current_outer_matched: bool,
    need_inner_rescan: bool,
    observed_inner_width: usize,
    pending_out: VecDeque<Tuple>,
    memoize: Option<VolcanoMemoizeCache>,
    stats: NestLoopStats,
}

impl<'a> NestLoopOperator<'a> {
    /// Creates an equi-join [`NestLoopOperator`] (`outer[k] = inner[k]`).
    pub fn new(
        outer: BoxedOperator<'a>,
        inner: BoxedOperator<'a>,
        join_type: JoinType,
        keys: JoinKeySpec,
    ) -> Self {
        Self {
            outer,
            inner,
            join_type,
            predicate: VolcanoNestLoopPred::Equi(keys),
            filter: None,
            inner_width: None,
            memoize_bytes: None,
            is_open: false,
            current_outer: None,
            current_outer_key: None,
            current_outer_matched: false,
            need_inner_rescan: false,
            observed_inner_width: 0,
            pending_out: VecDeque::new(),
            memoize: None,
            stats: NestLoopStats::default(),
        }
    }

    /// Creates a general theta-join [`NestLoopOperator`] with predicate
    /// `predicate(outer_row, inner_row) -> bool`.
    pub fn new_theta<F>(
        outer: BoxedOperator<'a>,
        inner: BoxedOperator<'a>,
        join_type: JoinType,
        predicate: F,
    ) -> Self
    where
        F: Fn(&[AggValue], &[AggValue]) -> bool + 'static,
    {
        Self {
            outer,
            inner,
            join_type,
            predicate: VolcanoNestLoopPred::Theta(Box::new(predicate)),
            filter: None,
            inner_width: None,
            memoize_bytes: None,
            is_open: false,
            current_outer: None,
            current_outer_key: None,
            current_outer_matched: false,
            need_inner_rescan: false,
            observed_inner_width: 0,
            pending_out: VecDeque::new(),
            memoize: None,
            stats: NestLoopStats::default(),
        }
    }

    /// Attaches an additional non-equi `joinqual` filter.
    #[must_use]
    pub fn with_filter<F>(mut self, filter: F) -> Self
    where
        F: Fn(&[AggValue], &[AggValue]) -> bool + 'static,
    {
        self.filter = Some(Box::new(filter));
        self
    }

    /// Explicitly configures inner column width for `NULL`-padding on `LEFT`
    /// joins when the inner side is empty.
    #[must_use]
    pub fn with_inner_width(mut self, inner_width: usize) -> Self {
        self.inner_width = Some(inner_width);
        self
    }

    /// Enables PostgreSQL 14+ `Memoize` parameter caching bounded by
    /// `work_mem_bytes` (effective on equi-joins).
    #[must_use]
    pub fn with_memoize(mut self, work_mem_bytes: usize) -> Self {
        self.memoize_bytes = Some(work_mem_bytes);
        self
    }

    /// Returns execution statistics accumulated so far.
    pub fn stats(&self) -> NestLoopStats {
        self.stats
    }

    fn passes_filter(&self, outer: &[AggValue], inner: &[AggValue]) -> bool {
        self.filter.as_ref().is_none_or(|pred| pred(outer, inner))
    }

    fn emit_outer_unmatched(&mut self, outer_row: &[AggValue]) -> Option<Tuple> {
        match self.join_type {
            JoinType::Left => {
                self.stats.tuples_emitted += 1;
                Some(combine_outer_null(outer_row, self.observed_inner_width))
            }
            JoinType::Anti => {
                self.stats.tuples_emitted += 1;
                Some(outer_row.to_vec())
            }
            JoinType::Inner | JoinType::Semi => None,
            JoinType::Right | JoinType::Full => unreachable!("validated in open()"),
        }
    }

    /// Serves an equi-join outer tuple through the `Memoize` cache, enqueueing
    /// any output tuples in `self.pending_out`.
    fn process_equi_with_memoize(
        &mut self,
        outer_row: &Tuple,
        outer_key: &Vec<AggValue>,
        inner_cols: &[usize],
    ) -> io::Result<()> {
        let cached = self
            .memoize
            .as_ref()
            .and_then(|cache| cache.get(outer_key).map(<[Tuple]>::to_vec));

        let matches = if let Some(hit) = cached {
            self.stats.memoize_hits += 1;
            hit
        } else {
            self.stats.memoize_misses += 1;
            self.stats.inner_scans += 1;
            self.inner.rescan()?;
            let mut found = Vec::new();
            while let Some(inner_row) = self.inner.next()? {
                if self.observed_inner_width == 0 {
                    self.observed_inner_width = inner_row.len();
                }
                self.stats.inner_tuples_read += 1;
                if let Some(ik) = extract_join_key(inner_cols, &inner_row) {
                    if ik == *outer_key {
                        found.push(inner_row);
                    }
                }
            }
            if let Some(cache) = self.memoize.as_mut() {
                cache.insert(
                    outer_key.clone(),
                    found.clone(),
                    &mut self.stats.memoize_evictions,
                );
            }
            found
        };

        let mut matched_any = false;
        for inner_row in &matches {
            if self.observed_inner_width == 0 {
                self.observed_inner_width = inner_row.len();
            }
            if !self.passes_filter(outer_row, inner_row) {
                continue;
            }
            matched_any = true;
            match self.join_type {
                JoinType::Inner | JoinType::Left => {
                    self.stats.tuples_emitted += 1;
                    self.pending_out
                        .push_back(combine_rows(outer_row, inner_row));
                }
                JoinType::Semi => {
                    self.stats.tuples_emitted += 1;
                    self.pending_out.push_back(outer_row.clone());
                    break;
                }
                JoinType::Anti => break,
                JoinType::Right | JoinType::Full => unreachable!("validated in open()"),
            }
        }
        if !matched_any {
            if let Some(row) = self.emit_outer_unmatched(outer_row) {
                self.pending_out.push_back(row);
            }
        }
        Ok(())
    }
}

impl Operator for NestLoopOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        if matches!(self.join_type, JoinType::Right | JoinType::Full) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "NestLoopOperator does not support {:?} join (use MergeJoinOperator or HashJoinOperator)",
                    self.join_type
                ),
            ));
        }
        if let VolcanoNestLoopPred::Equi(keys) = &self.predicate {
            keys.validate()?;
        }

        self.outer.open()?;
        self.inner.open()?;
        self.is_open = true;
        self.current_outer = None;
        self.current_outer_key = None;
        self.current_outer_matched = false;
        self.need_inner_rescan = false;
        self.observed_inner_width = self.inner_width.unwrap_or(0);
        self.pending_out.clear();
        self.stats = NestLoopStats::default();
        self.memoize = match (&self.predicate, self.memoize_bytes) {
            (VolcanoNestLoopPred::Equi(_), Some(bytes)) => Some(VolcanoMemoizeCache::new(bytes)),
            _ => None,
        };
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "NestLoopOperator::next called before open",
            ));
        }

        loop {
            if let Some(buffered) = self.pending_out.pop_front() {
                return Ok(Some(buffered));
            }

            // Advance to next outer tuple if we don't have one active.
            if self.current_outer.is_none() {
                let Some(outer_row) = self.outer.next()? else {
                    return Ok(None);
                };
                self.stats.outer_tuples += 1;

                if let VolcanoNestLoopPred::Equi(keys) = &self.predicate {
                    let outer_key = extract_join_key(&keys.outer_cols, &outer_row);
                    let Some(ok) = outer_key else {
                        // NULL join key never matches in SQL equi-join.
                        if let Some(unmatched) = self.emit_outer_unmatched(&outer_row) {
                            return Ok(Some(unmatched));
                        }
                        continue;
                    };

                    if self.memoize.is_some() {
                        let inner_cols = keys.inner_cols.clone();
                        self.process_equi_with_memoize(&outer_row, &ok, &inner_cols)?;
                        continue;
                    }
                    self.current_outer_key = Some(ok);
                } else {
                    self.current_outer_key = None;
                }

                self.current_outer = Some(outer_row);
                self.current_outer_matched = false;
                if self.need_inner_rescan {
                    self.inner.rescan()?;
                }
                self.need_inner_rescan = true;
                self.stats.inner_scans += 1;
            }

            // Pull next inner tuple for the current outer tuple.
            if let Some(inner_row) = self.inner.next()? {
                if self.observed_inner_width == 0 {
                    self.observed_inner_width = inner_row.len();
                }
                self.stats.inner_tuples_read += 1;

                let outer_row = self.current_outer.as_ref().expect("current_outer set");
                let key_matches = match &self.predicate {
                    VolcanoNestLoopPred::Equi(keys) => {
                        let outer_key =
                            self.current_outer_key.as_ref().expect("equi outer key set");
                        extract_join_key(&keys.inner_cols, &inner_row)
                            .is_some_and(|ik| ik == *outer_key)
                    }
                    VolcanoNestLoopPred::Theta(pred) => pred(outer_row, &inner_row),
                };

                if !key_matches || !self.passes_filter(outer_row, &inner_row) {
                    continue;
                }

                self.current_outer_matched = true;
                match self.join_type {
                    JoinType::Inner | JoinType::Left => {
                        self.stats.tuples_emitted += 1;
                        return Ok(Some(combine_rows(outer_row, &inner_row)));
                    }
                    JoinType::Semi => {
                        let emitted = self.current_outer.take().expect("current_outer set");
                        self.current_outer_key = None;
                        self.stats.tuples_emitted += 1;
                        return Ok(Some(emitted));
                    }
                    JoinType::Anti => {
                        // Matched at least once -> discard this outer tuple.
                        self.current_outer = None;
                        self.current_outer_key = None;
                    }
                    JoinType::Right | JoinType::Full => unreachable!("validated in open()"),
                }
            } else {
                // Inner scan exhausted for current outer tuple.
                let outer_row = self.current_outer.take().expect("current_outer set");
                self.current_outer_key = None;
                if !self.current_outer_matched {
                    if let Some(unmatched) = self.emit_outer_unmatched(&outer_row) {
                        return Ok(Some(unmatched));
                    }
                }
            }
        }
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.current_outer = None;
        self.current_outer_key = None;
        self.pending_out.clear();
        self.memoize = None;
        let outer_res = self.outer.close();
        let inner_res = self.inner.close();
        outer_res?;
        inner_res
    }

    fn name(&self) -> &'static str {
        "NestLoop"
    }
}

/// True pull-based Parameterized Index Nested Loop Join Volcano operator
/// wrapping an [`InnerIndexProbe`] (`BTreeIndexProbe`, `HashIndexProbe`, or
/// `FnIndexProbe`).
pub struct IndexNestLoopOperator<'a, P: InnerIndexProbe> {
    outer: BoxedOperator<'a>,
    probe: P,
    join_type: JoinType,
    outer_cols: Vec<usize>,
    filter: Option<JoinFilter>,
    inner_width: Option<usize>,
    memoize_bytes: Option<usize>,

    is_open: bool,
    observed_inner_width: usize,
    pending_out: VecDeque<Tuple>,
    memoize: Option<VolcanoMemoizeCache>,
    stats: NestLoopStats,
}

impl<'a, P: InnerIndexProbe> IndexNestLoopOperator<'a, P> {
    /// Creates an [`IndexNestLoopOperator`] probing `probe` for each tuple
    /// pulled from `outer`.
    pub fn new(
        outer: BoxedOperator<'a>,
        probe: P,
        join_type: JoinType,
        outer_cols: Vec<usize>,
    ) -> Self {
        Self {
            outer,
            probe,
            join_type,
            outer_cols,
            filter: None,
            inner_width: None,
            memoize_bytes: None,
            is_open: false,
            observed_inner_width: 0,
            pending_out: VecDeque::new(),
            memoize: None,
            stats: NestLoopStats::default(),
        }
    }

    /// Attaches an additional non-equi `joinqual` filter.
    #[must_use]
    pub fn with_filter<F>(mut self, filter: F) -> Self
    where
        F: Fn(&[AggValue], &[AggValue]) -> bool + 'static,
    {
        self.filter = Some(Box::new(filter));
        self
    }

    /// Explicitly configures inner column width for `NULL`-padding on `LEFT`
    /// joins when no inner row is ever returned.
    #[must_use]
    pub fn with_inner_width(mut self, inner_width: usize) -> Self {
        self.inner_width = Some(inner_width);
        self
    }

    /// Enables PG 14+ `Memoize` parameter caching above index probes.
    #[must_use]
    pub fn with_memoize(mut self, work_mem_bytes: usize) -> Self {
        self.memoize_bytes = Some(work_mem_bytes);
        self
    }

    /// Returns execution statistics accumulated so far.
    pub fn stats(&self) -> NestLoopStats {
        self.stats
    }

    fn passes_filter(&self, outer: &[AggValue], inner: &[AggValue]) -> bool {
        self.filter.as_ref().is_none_or(|pred| pred(outer, inner))
    }

    fn emit_outer_unmatched(&mut self, outer_row: &[AggValue]) -> Option<Tuple> {
        match self.join_type {
            JoinType::Left => {
                self.stats.tuples_emitted += 1;
                Some(combine_outer_null(outer_row, self.observed_inner_width))
            }
            JoinType::Anti => {
                self.stats.tuples_emitted += 1;
                Some(outer_row.to_vec())
            }
            JoinType::Inner | JoinType::Semi => None,
            JoinType::Right | JoinType::Full => unreachable!("validated in open()"),
        }
    }
}

impl<P: InnerIndexProbe> Operator for IndexNestLoopOperator<'_, P> {
    fn open(&mut self) -> io::Result<()> {
        if matches!(self.join_type, JoinType::Right | JoinType::Full) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "IndexNestLoopOperator does not support {:?} join (use MergeJoinOperator or HashJoinOperator)",
                    self.join_type
                ),
            ));
        }
        self.outer.open()?;
        self.is_open = true;
        self.observed_inner_width = self.inner_width.unwrap_or(0);
        self.pending_out.clear();
        self.stats = NestLoopStats::default();
        self.memoize = self.memoize_bytes.map(VolcanoMemoizeCache::new);
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "IndexNestLoopOperator::next called before open",
            ));
        }

        loop {
            if let Some(buffered) = self.pending_out.pop_front() {
                return Ok(Some(buffered));
            }

            let Some(outer_row) = self.outer.next()? else {
                return Ok(None);
            };
            self.stats.outer_tuples += 1;

            let Some(outer_key) = extract_join_key(&self.outer_cols, &outer_row) else {
                if let Some(unmatched) = self.emit_outer_unmatched(&outer_row) {
                    return Ok(Some(unmatched));
                }
                continue;
            };

            let cached = self
                .memoize
                .as_ref()
                .and_then(|cache| cache.get(&outer_key).map(<[Tuple]>::to_vec));

            let matches = if let Some(hit) = cached {
                self.stats.memoize_hits += 1;
                hit
            } else {
                if self.memoize.is_some() {
                    self.stats.memoize_misses += 1;
                }
                self.stats.inner_scans += 1;
                self.stats.index_probes += 1;
                let fetched = self.probe.probe(&outer_key)?;
                self.stats.inner_tuples_read += fetched.len() as u64;
                if let Some(cache) = self.memoize.as_mut() {
                    cache.insert(
                        outer_key,
                        fetched.clone(),
                        &mut self.stats.memoize_evictions,
                    );
                }
                fetched
            };

            let mut matched_any = false;
            for inner_row in &matches {
                if self.observed_inner_width == 0 {
                    self.observed_inner_width = inner_row.len();
                }
                if !self.passes_filter(&outer_row, inner_row) {
                    continue;
                }
                matched_any = true;
                match self.join_type {
                    JoinType::Inner | JoinType::Left => {
                        self.stats.tuples_emitted += 1;
                        self.pending_out
                            .push_back(combine_rows(&outer_row, inner_row));
                    }
                    JoinType::Semi => {
                        self.stats.tuples_emitted += 1;
                        self.pending_out.push_back(outer_row.clone());
                        break;
                    }
                    JoinType::Anti => break,
                    JoinType::Right | JoinType::Full => unreachable!("validated in open()"),
                }
            }

            if !matched_any {
                if let Some(unmatched) = self.emit_outer_unmatched(&outer_row) {
                    return Ok(Some(unmatched));
                }
            }
        }
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.pending_out.clear();
        self.memoize = None;
        self.outer.close()
    }

    fn name(&self) -> &'static str {
        "IndexNestLoop"
    }
}

/// PostgreSQL-style Sort-Merge Join Volcano operator (`nodeMergejoin.c`)
/// wrapping [`MergeJoinNode`].
pub struct MergeJoinOperator<'a> {
    outer: BoxedOperator<'a>,
    inner: BoxedOperator<'a>,
    node: MergeJoinNode,
    output: VecDeque<Tuple>,
    computed: bool,
    is_open: bool,
}

impl<'a> MergeJoinOperator<'a> {
    /// Creates a [`MergeJoinOperator`] pulling from `outer` and `inner`.
    pub fn new(outer: BoxedOperator<'a>, inner: BoxedOperator<'a>, node: MergeJoinNode) -> Self {
        Self {
            outer,
            inner,
            node,
            output: VecDeque::new(),
            computed: false,
            is_open: false,
        }
    }

    /// Returns execution statistics from the underlying [`MergeJoinNode`].
    pub fn stats(&self) -> MergeJoinStats {
        self.node.stats()
    }
}

impl Operator for MergeJoinOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.outer.open()?;
        if let Err(err) = self.inner.open() {
            let _ = self.outer.close();
            return Err(err);
        }
        self.output.clear();
        self.computed = false;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "MergeJoinOperator::next called before open",
            ));
        }
        if !self.computed {
            let outer_rows = drain_operator(self.outer.as_mut())?;
            let inner_rows = drain_operator(self.inner.as_mut())?;
            self.output = self.node.execute(outer_rows, inner_rows)?.into();
            self.computed = true;
        }
        Ok(self.output.pop_front())
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.output.clear();
        self.computed = false;
        let outer_res = self.outer.close();
        let inner_res = self.inner.close();
        outer_res?;
        inner_res
    }

    fn name(&self) -> &'static str {
        "MergeJoin"
    }
}

/// PostgreSQL-style Hybrid Hash Join Volcano operator (`nodeHashjoin.c`)
/// wrapping [`HashJoinNode`].
pub struct HashJoinOperator<'a> {
    outer: BoxedOperator<'a>,
    inner: BoxedOperator<'a>,
    node: HashJoinNode,
    output: VecDeque<Tuple>,
    computed: bool,
    is_open: bool,
}

impl<'a> HashJoinOperator<'a> {
    /// Creates a [`HashJoinOperator`] pulling probe rows from `outer` and
    /// build rows from `inner`.
    pub fn new(outer: BoxedOperator<'a>, inner: BoxedOperator<'a>, node: HashJoinNode) -> Self {
        Self {
            outer,
            inner,
            node,
            output: VecDeque::new(),
            computed: false,
            is_open: false,
        }
    }

    /// Returns execution statistics from the underlying [`HashJoinNode`].
    pub fn stats(&self) -> HashJoinNodeStats {
        self.node.stats()
    }
}

impl Operator for HashJoinOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.outer.open()?;
        if let Err(err) = self.inner.open() {
            let _ = self.outer.close();
            return Err(err);
        }
        self.output.clear();
        self.computed = false;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "HashJoinOperator::next called before open",
            ));
        }
        if !self.computed {
            let outer_rows = drain_operator(self.outer.as_mut())?;
            let inner_rows = drain_operator(self.inner.as_mut())?;
            self.output = self.node.execute(outer_rows, inner_rows)?.into();
            self.computed = true;
        }
        Ok(self.output.pop_front())
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.output.clear();
        self.computed = false;
        let outer_res = self.outer.close();
        let inner_res = self.inner.close();
        outer_res?;
        inner_res
    }

    fn name(&self) -> &'static str {
        "HashJoin"
    }
}
