//! PostgreSQL-style Nested Loop Join (`nodeNestloop.c`), Memoize cache
//! (`nodeMemoize.c`), and Parameterized Index Nested Loop Join.
//!
//! Mirrors PostgreSQL's Nested Loop execution strategies:
//! - **Naïve / Materialized Nested Loop ([`NestLoopNode`]):** Tuple-at-a-time
//!   outer loop rescanning the inner input for each outer row. Supports both
//!   equi-joins and arbitrary theta-join predicates (`a.x < b.y`, range joins,
//!   etc.), as well as `INNER`, `LEFT`, `SEMI`, and `ANTI` join semantics.
//! - **PG 14+ `Memoize` Cache (`.with_memoize(work_mem_bytes)`):** Bounded
//!   in-memory parameter cache (`outer_key -> Vec<inner_row>`) sitting above a
//!   parameterized inner scan or index probe to avoid repeated lookups on
//!   duplicate outer keys.
//! - **Index Nested Loop Join ([`IndexNestLoopNode`]):** Probes an inner index
//!   for each non-`NULL` outer join key via [`InnerIndexProbe`] — with built-in
//!   on-disk [`BTreeIndexProbe`] (`nbtree`) and [`HashIndexProbe`] (linear
//!   hashing with heap key recheck) adapters backed by
//!   [`access::TableAccessMethod`].

use crate::agg::{decode_row, AggValue};
use crate::join::{
    combine_outer_null, combine_rows, encode_join_key, extract_join_key, normalize_join_key,
    row_mem_bytes, JoinFilter, JoinKeySpec, JoinType,
};
use access::{BTreeIndex, HashIndex, HeapRelation, TableAccessMethod};
use std::collections::{HashMap, VecDeque};
use std::io;

/// Execution telemetry mirroring PostgreSQL `EXPLAIN (ANALYZE)` Nested Loop and
/// Memoize stats.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NestLoopStats {
    /// Total outer tuples consumed.
    pub outer_tuples: u64,
    /// Number of inner scans or index probes executed (excluding Memoize hits).
    pub inner_scans: u64,
    /// Total inner candidate tuples examined across all outer rows.
    pub inner_tuples_read: u64,
    /// Total output rows emitted.
    pub tuples_emitted: u64,
    /// Number of parameterized index probes issued (`IndexNestLoopNode`).
    pub index_probes: u64,
    /// Number of outer rows satisfied from the `Memoize` cache.
    pub memoize_hits: u64,
    /// Number of `Memoize` cache misses that triggered an inner scan/probe.
    pub memoize_misses: u64,
    /// Number of cached entries evicted to stay within `work_mem_bytes`.
    pub memoize_evictions: u64,
}

/// Bounded PG 14+ `Memoize` cache (`nodeMemoize.c`) mapping parameterized outer
/// join keys to matching inner rows.
struct MemoizeCache {
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<Vec<AggValue>, (Vec<Vec<AggValue>>, usize)>,
    order: VecDeque<Vec<AggValue>>,
}

impl MemoizeCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(64),
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, key: &[AggValue]) -> Option<&[Vec<AggValue>]> {
        self.entries.get(key).map(|(rows, _)| rows.as_slice())
    }

    fn insert(&mut self, key: Vec<AggValue>, rows: Vec<Vec<AggValue>>, evictions: &mut u64) {
        let entry_bytes = Self::entry_mem_bytes(&key, &rows);
        if entry_bytes > self.max_bytes {
            // Single entry exceeds memoize budget: skip caching (PG `MEMOIZE_OVERFLOW`).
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

    fn entry_mem_bytes(key: &[AggValue], rows: &[Vec<AggValue>]) -> usize {
        let key_bytes: usize = key.iter().map(AggValue::mem_bytes).sum();
        let rows_bytes: usize = rows.iter().map(|r| row_mem_bytes(r)).sum();
        std::mem::size_of::<Vec<AggValue>>()
            + std::mem::size_of::<Vec<Vec<AggValue>>>()
            + key_bytes
            + rows_bytes
    }
}

enum NestLoopPredicate {
    Equi(JoinKeySpec),
    Theta(JoinFilter),
}

/// PostgreSQL-style Nested Loop Join executor (`src/backend/executor/nodeNestloop.c`).
///
/// Supports `Inner`, `Left`, `Semi`, and `Anti` joins (matching PostgreSQL's
/// `nodeNestloop.c`, which delegates `Right` and `Full` joins to `MergeJoin`
/// or `HashJoin`).
pub struct NestLoopNode {
    join_type: JoinType,
    predicate: NestLoopPredicate,
    filter: Option<JoinFilter>,
    outer_width: Option<usize>,
    inner_width: Option<usize>,
    memoize_bytes: Option<usize>,
    stats: NestLoopStats,
}

impl NestLoopNode {
    /// Creates an equi-join Nested Loop node (`outer[k] = inner[k]`).
    pub fn new(join_type: JoinType, keys: JoinKeySpec) -> Self {
        Self {
            join_type,
            predicate: NestLoopPredicate::Equi(keys),
            filter: None,
            outer_width: None,
            inner_width: None,
            memoize_bytes: None,
            stats: NestLoopStats::default(),
        }
    }

    /// Creates a general theta-join Nested Loop node with an arbitrary
    /// join predicate `predicate(outer_row, inner_row) -> bool` (e.g., range
    /// joins `a.ts >= b.start AND a.ts < b.end` or inequalities `a.x < b.y`).
    pub fn new_theta<F>(join_type: JoinType, predicate: F) -> Self
    where
        F: Fn(&[AggValue], &[AggValue]) -> bool + 'static,
    {
        Self {
            join_type,
            predicate: NestLoopPredicate::Theta(Box::new(predicate)),
            filter: None,
            outer_width: None,
            inner_width: None,
            memoize_bytes: None,
            stats: NestLoopStats::default(),
        }
    }

    /// Attaches an additional non-equi filter (`joinqual`) evaluated on
    /// candidate matching pairs.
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

    /// Enables PostgreSQL 14+ `Memoize` caching bounded by `work_mem_bytes`
    /// (effective on equi-join keys).
    #[must_use]
    pub fn with_memoize(mut self, work_mem_bytes: usize) -> Self {
        self.memoize_bytes = Some(work_mem_bytes);
        self
    }

    /// Executes the Nested Loop Join, materializing `inner` once in memory
    /// (mirrors `NestLoop` over a `Materialize` child node).
    pub fn execute<O, I>(&mut self, outer: O, inner: I) -> io::Result<Vec<Vec<AggValue>>>
    where
        O: IntoIterator<Item = Vec<AggValue>>,
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let inner_rows: Vec<Vec<AggValue>> = inner.into_iter().collect();
        let inner_width = self
            .inner_width
            .or_else(|| inner_rows.first().map(Vec::len))
            .unwrap_or(0);
        self.exec_with_inner_provider(outer, inner_width, || Ok(inner_rows.iter().cloned()))
    }

    /// Executes a naïve unmaterialized Nested Loop Join where `inner_scan` is
    /// re-invoked for every outer tuple (unless satisfied by `Memoize`).
    pub fn execute_rescan<O, F, I>(
        &mut self,
        outer: O,
        inner_scan: F,
    ) -> io::Result<Vec<Vec<AggValue>>>
    where
        O: IntoIterator<Item = Vec<AggValue>>,
        F: FnMut() -> io::Result<I>,
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let inner_width = self.inner_width.unwrap_or(0);
        self.exec_with_inner_provider(outer, inner_width, inner_scan)
    }

    /// Returns execution statistics from the most recent execution.
    pub fn stats(&self) -> NestLoopStats {
        self.stats
    }

    fn exec_with_inner_provider<O, F, I>(
        &mut self,
        outer: O,
        initial_inner_width: usize,
        mut inner_provider: F,
    ) -> io::Result<Vec<Vec<AggValue>>>
    where
        O: IntoIterator<Item = Vec<AggValue>>,
        F: FnMut() -> io::Result<I>,
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        validate_nestloop_join_type(self.join_type)?;
        if let NestLoopPredicate::Equi(keys) = &self.predicate {
            keys.validate()?;
        }

        self.stats = NestLoopStats::default();
        let mut out = Vec::new();
        let mut inner_width = initial_inner_width;
        let mut memoize = match (&self.predicate, self.memoize_bytes) {
            (NestLoopPredicate::Equi(_), Some(bytes)) => Some(MemoizeCache::new(bytes)),
            _ => None,
        };

        for outer_row in outer {
            self.stats.outer_tuples += 1;

            match &self.predicate {
                NestLoopPredicate::Equi(keys) => {
                    let keys_outer = keys.outer_cols.clone();
                    let keys_inner = keys.inner_cols.clone();
                    self.exec_equi_row(
                        &outer_row,
                        &keys_outer,
                        &keys_inner,
                        &mut inner_width,
                        &mut memoize,
                        &mut inner_provider,
                        &mut out,
                    )?;
                }
                NestLoopPredicate::Theta(_) => {
                    self.exec_theta_row(
                        &outer_row,
                        &mut inner_width,
                        &mut inner_provider,
                        &mut out,
                    )?;
                }
            }
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_equi_row<F, I>(
        &mut self,
        outer_row: &[AggValue],
        outer_cols: &[usize],
        inner_cols: &[usize],
        inner_width: &mut usize,
        memoize: &mut Option<MemoizeCache>,
        inner_provider: &mut F,
        out: &mut Vec<Vec<AggValue>>,
    ) -> io::Result<()>
    where
        F: FnMut() -> io::Result<I>,
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let Some(outer_key) = extract_join_key(outer_cols, outer_row) else {
            // SQL NULL key never matches in equi-join.
            emit_unmatched_outer(
                self.join_type,
                outer_row,
                *inner_width,
                out,
                &mut self.stats.tuples_emitted,
            );
            return Ok(());
        };

        if let Some(cache) = memoize.as_mut() {
            if let Some(cached_matches) = cache.get(&outer_key) {
                self.stats.memoize_hits += 1;
                self.stats.inner_tuples_read += cached_matches.len() as u64;
                emit_against_candidates(
                    self.join_type,
                    outer_row,
                    cached_matches,
                    self.filter.as_deref(),
                    *inner_width,
                    out,
                    &mut self.stats.tuples_emitted,
                );
                return Ok(());
            }
            self.stats.memoize_misses += 1;
            self.stats.inner_scans += 1;
            let mut key_matches = Vec::new();
            for inner_row in inner_provider()? {
                self.stats.inner_tuples_read += 1;
                if *inner_width == 0 {
                    *inner_width = inner_row.len();
                }
                if extract_join_key(inner_cols, &inner_row).as_deref() == Some(outer_key.as_slice())
                {
                    key_matches.push(inner_row);
                }
            }
            emit_against_candidates(
                self.join_type,
                outer_row,
                &key_matches,
                self.filter.as_deref(),
                *inner_width,
                out,
                &mut self.stats.tuples_emitted,
            );
            cache.insert(outer_key, key_matches, &mut self.stats.memoize_evictions);
            return Ok(());
        }

        self.stats.inner_scans += 1;
        let mut matched = false;
        for inner_row in inner_provider()? {
            self.stats.inner_tuples_read += 1;
            if *inner_width == 0 {
                *inner_width = inner_row.len();
            }
            let eq =
                extract_join_key(inner_cols, &inner_row).as_deref() == Some(outer_key.as_slice());
            if eq && eval_filter(self.filter.as_deref(), outer_row, &inner_row) {
                matched = true;
                match self.join_type {
                    JoinType::Inner | JoinType::Left => {
                        out.push(combine_rows(outer_row, &inner_row));
                        self.stats.tuples_emitted += 1;
                    }
                    JoinType::Semi => {
                        out.push(outer_row.to_vec());
                        self.stats.tuples_emitted += 1;
                        break;
                    }
                    JoinType::Anti => break,
                    JoinType::Right | JoinType::Full => unreachable!(),
                }
            }
        }
        if !matched {
            emit_unmatched_outer(
                self.join_type,
                outer_row,
                *inner_width,
                out,
                &mut self.stats.tuples_emitted,
            );
        }
        Ok(())
    }

    fn exec_theta_row<F, I>(
        &mut self,
        outer_row: &[AggValue],
        inner_width: &mut usize,
        inner_provider: &mut F,
        out: &mut Vec<Vec<AggValue>>,
    ) -> io::Result<()>
    where
        F: FnMut() -> io::Result<I>,
        I: IntoIterator<Item = Vec<AggValue>>,
    {
        let NestLoopPredicate::Theta(pred) = &self.predicate else {
            unreachable!();
        };
        self.stats.inner_scans += 1;
        let mut matched = false;
        for inner_row in inner_provider()? {
            self.stats.inner_tuples_read += 1;
            if *inner_width == 0 {
                *inner_width = inner_row.len();
            }
            if pred(outer_row, &inner_row)
                && eval_filter(self.filter.as_deref(), outer_row, &inner_row)
            {
                matched = true;
                match self.join_type {
                    JoinType::Inner | JoinType::Left => {
                        out.push(combine_rows(outer_row, &inner_row));
                        self.stats.tuples_emitted += 1;
                    }
                    JoinType::Semi => {
                        out.push(outer_row.to_vec());
                        self.stats.tuples_emitted += 1;
                        break;
                    }
                    JoinType::Anti => break,
                    JoinType::Right | JoinType::Full => unreachable!(),
                }
            }
        }
        if !matched {
            emit_unmatched_outer(
                self.join_type,
                outer_row,
                *inner_width,
                out,
                &mut self.stats.tuples_emitted,
            );
        }
        Ok(())
    }
}

/// Parameterized inner index lookup interface for [`IndexNestLoopNode`].
pub trait InnerIndexProbe {
    /// Returns all inner rows whose indexed join key equals `key`.
    fn probe(&mut self, key: &[AggValue]) -> io::Result<Vec<Vec<AggValue>>>;
}

/// Closure-backed [`InnerIndexProbe`] adapter for custom or in-memory indexes.
pub struct FnIndexProbe<F> {
    func: F,
}

impl<F> FnIndexProbe<F>
where
    F: FnMut(&[AggValue]) -> io::Result<Vec<Vec<AggValue>>>,
{
    /// Wraps `func` as an [`InnerIndexProbe`].
    pub fn new(func: F) -> Self {
        Self { func }
    }
}

impl<F> InnerIndexProbe for FnIndexProbe<F>
where
    F: FnMut(&[AggValue]) -> io::Result<Vec<Vec<AggValue>>>,
{
    fn probe(&mut self, key: &[AggValue]) -> io::Result<Vec<Vec<AggValue>>> {
        (self.func)(key)
    }
}

/// On-disk [`BTreeIndex`] (`nbtree`) parameterized probe backed by
/// [`TableAccessMethod`].
///
/// Expects index keys encoded via [`normalize_join_key`] and heap tuples
/// encoded via [`crate::agg::encode_row`].
pub struct BTreeIndexProbe<'a> {
    access_method: &'a TableAccessMethod<'a>,
    index: &'a BTreeIndex<'a>,
    relation: HeapRelation,
}

impl<'a> BTreeIndexProbe<'a> {
    /// Creates a parameterized B-Tree index probe over `index` and `relation`.
    pub fn new(
        access_method: &'a TableAccessMethod<'a>,
        index: &'a BTreeIndex<'a>,
        relation: HeapRelation,
    ) -> Self {
        Self {
            access_method,
            index,
            relation,
        }
    }
}

impl InnerIndexProbe for BTreeIndexProbe<'_> {
    fn probe(&mut self, key: &[AggValue]) -> io::Result<Vec<Vec<AggValue>>> {
        let encoded_key = normalize_join_key(key);
        let raw_rows = self
            .access_method
            .btree_index_lookup(self.index, self.relation, &encoded_key)
            .map_err(|e| io::Error::other(e.to_string()))?;
        let mut rows = Vec::with_capacity(raw_rows.len());
        for raw in raw_rows {
            rows.push(decode_row(&raw)?);
        }
        Ok(rows)
    }
}

/// On-disk [`HashIndex`] (Linear Hashing) parameterized probe backed by
/// [`TableAccessMethod`].
///
/// Expects index keys encoded via [`encode_join_key`] and heap tuples encoded
/// via [`crate::agg::encode_row`]. Because PostgreSQL hash indexes store only
/// 32-bit hash codes, each fetched heap tuple is rechecked against `inner_cols`
/// to filter out hash collisions.
pub struct HashIndexProbe<'a> {
    access_method: &'a TableAccessMethod<'a>,
    index: &'a HashIndex<'a>,
    relation: HeapRelation,
    inner_cols: Vec<usize>,
}

impl<'a> HashIndexProbe<'a> {
    /// Creates a parameterized Hash index probe over `index` and `relation`,
    /// rechecking decoded rows on `inner_cols`.
    pub fn new(
        access_method: &'a TableAccessMethod<'a>,
        index: &'a HashIndex<'a>,
        relation: HeapRelation,
        inner_cols: Vec<usize>,
    ) -> Self {
        Self {
            access_method,
            index,
            relation,
            inner_cols,
        }
    }
}

impl InnerIndexProbe for HashIndexProbe<'_> {
    fn probe(&mut self, key: &[AggValue]) -> io::Result<Vec<Vec<AggValue>>> {
        let encoded_key = encode_join_key(key);
        let raw_rows = self
            .access_method
            .hash_index_lookup(self.index, self.relation, &encoded_key)
            .map_err(|e| io::Error::other(e.to_string()))?;
        let mut rows = Vec::with_capacity(raw_rows.len());
        for raw in raw_rows {
            let row = decode_row(&raw)?;
            // PostgreSQL hash index recheck to eliminate 32-bit hash collisions.
            if extract_join_key(&self.inner_cols, &row).as_deref() == Some(key) {
                rows.push(row);
            }
        }
        Ok(rows)
    }
}

/// PostgreSQL-style Parameterized Index Nested Loop Join (`NestLoop` driving a
/// parameterized `Index Scan`, optionally wrapped in a PG 14+ `Memoize` node).
pub struct IndexNestLoopNode {
    join_type: JoinType,
    outer_cols: Vec<usize>,
    filter: Option<JoinFilter>,
    inner_width: Option<usize>,
    memoize_bytes: Option<usize>,
    stats: NestLoopStats,
}

impl IndexNestLoopNode {
    /// Creates an Index Nested Loop Join extracting probe keys from `outer_cols`.
    pub fn new(join_type: JoinType, outer_cols: Vec<usize>) -> Self {
        Self {
            join_type,
            outer_cols,
            filter: None,
            inner_width: None,
            memoize_bytes: None,
            stats: NestLoopStats::default(),
        }
    }

    /// Attaches an additional non-equi filter (`joinqual`) evaluated after the
    /// index probe returns candidate inner rows.
    #[must_use]
    pub fn with_filter<F>(mut self, filter: F) -> Self
    where
        F: Fn(&[AggValue], &[AggValue]) -> bool + 'static,
    {
        self.filter = Some(Box::new(filter));
        self
    }

    /// Explicitly configures the inner relation's column width for `LEFT` join
    /// `NULL`-padding when an outer row has no index matches.
    #[must_use]
    pub fn with_inner_width(mut self, inner_width: usize) -> Self {
        self.inner_width = Some(inner_width);
        self
    }

    /// Enables PostgreSQL 14+ `Memoize` caching bounded by `work_mem_bytes` on
    /// top of the parameterized index probe.
    #[must_use]
    pub fn with_memoize(mut self, work_mem_bytes: usize) -> Self {
        self.memoize_bytes = Some(work_mem_bytes);
        self
    }

    /// Executes the Index Nested Loop Join over `outer` using `probe`.
    pub fn execute<O, P>(&mut self, outer: O, probe: &mut P) -> io::Result<Vec<Vec<AggValue>>>
    where
        O: IntoIterator<Item = Vec<AggValue>>,
        P: InnerIndexProbe,
    {
        validate_nestloop_join_type(self.join_type)?;
        self.stats = NestLoopStats::default();
        let mut out = Vec::new();
        let mut inner_width = self.inner_width.unwrap_or(0);
        let mut memoize = self.memoize_bytes.map(MemoizeCache::new);

        for outer_row in outer {
            self.stats.outer_tuples += 1;

            let Some(outer_key) = extract_join_key(&self.outer_cols, &outer_row) else {
                emit_unmatched_outer(
                    self.join_type,
                    &outer_row,
                    inner_width,
                    &mut out,
                    &mut self.stats.tuples_emitted,
                );
                continue;
            };

            if let Some(cache) = memoize.as_mut() {
                if let Some(cached) = cache.get(&outer_key) {
                    self.stats.memoize_hits += 1;
                    self.stats.inner_tuples_read += cached.len() as u64;
                    emit_against_candidates(
                        self.join_type,
                        &outer_row,
                        cached,
                        self.filter.as_deref(),
                        inner_width,
                        &mut out,
                        &mut self.stats.tuples_emitted,
                    );
                    continue;
                }
                self.stats.memoize_misses += 1;
            }

            self.stats.inner_scans += 1;
            self.stats.index_probes += 1;
            let candidates = probe.probe(&outer_key)?;
            self.stats.inner_tuples_read += candidates.len() as u64;
            if inner_width == 0 {
                if let Some(first) = candidates.first() {
                    inner_width = first.len();
                }
            }

            emit_against_candidates(
                self.join_type,
                &outer_row,
                &candidates,
                self.filter.as_deref(),
                inner_width,
                &mut out,
                &mut self.stats.tuples_emitted,
            );

            if let Some(cache) = memoize.as_mut() {
                cache.insert(outer_key, candidates, &mut self.stats.memoize_evictions);
            }
        }

        Ok(out)
    }

    /// Returns execution statistics from the most recent execution.
    pub fn stats(&self) -> NestLoopStats {
        self.stats
    }
}

fn validate_nestloop_join_type(join_type: JoinType) -> io::Result<()> {
    match join_type {
        JoinType::Inner | JoinType::Left | JoinType::Semi | JoinType::Anti => Ok(()),
        JoinType::Right | JoinType::Full => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "PostgreSQL NestLoop does not support RIGHT or FULL outer joins; use MergeJoinNode or HashJoinNode",
        )),
    }
}

type JoinFilterRef<'a> = &'a dyn Fn(&[AggValue], &[AggValue]) -> bool;

#[inline]
fn eval_filter(filter: Option<JoinFilterRef<'_>>, outer: &[AggValue], inner: &[AggValue]) -> bool {
    filter.is_none_or(|f| f(outer, inner))
}

fn emit_against_candidates(
    join_type: JoinType,
    outer_row: &[AggValue],
    candidates: &[Vec<AggValue>],
    filter: Option<JoinFilterRef<'_>>,
    inner_width: usize,
    out: &mut Vec<Vec<AggValue>>,
    emitted: &mut u64,
) {
    let mut matched = false;
    for inner_row in candidates {
        if eval_filter(filter, outer_row, inner_row) {
            matched = true;
            match join_type {
                JoinType::Inner | JoinType::Left => {
                    out.push(combine_rows(outer_row, inner_row));
                    *emitted += 1;
                }
                JoinType::Semi => {
                    out.push(outer_row.to_vec());
                    *emitted += 1;
                    break;
                }
                JoinType::Anti => break,
                JoinType::Right | JoinType::Full => unreachable!(),
            }
        }
    }
    if !matched {
        emit_unmatched_outer(join_type, outer_row, inner_width, out, emitted);
    }
}

fn emit_unmatched_outer(
    join_type: JoinType,
    outer_row: &[AggValue],
    inner_width: usize,
    out: &mut Vec<Vec<AggValue>>,
    emitted: &mut u64,
) {
    match join_type {
        JoinType::Left => {
            out.push(combine_outer_null(outer_row, inner_width));
            *emitted += 1;
        }
        JoinType::Anti => {
            out.push(outer_row.to_vec());
            *emitted += 1;
        }
        JoinType::Inner | JoinType::Semi => {}
        JoinType::Right | JoinType::Full => unreachable!(),
    }
}
