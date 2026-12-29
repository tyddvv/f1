//! PostgreSQL-style Sort-Merge Join executor (`src/backend/executor/nodeMergejoin.c`).
//!
//! Implements `ExecMergeJoin` over either presorted input streams (e.g., from
//! an `nbtree` index scan) or unsorted inputs automatically sorted via
//! [`Tuplesort`] (in-memory Bentley–McIlroy quicksort or `work_mem`-bounded
//! external K-way merge sort):
//! - **Mark/Restore (`MJ_MARK_INNER` / `MJ_RESTORE_INNER`):** Buffers only the
//!   current equal-key run on the inner side so many-to-many duplicate keys
//!   emit all `m × n` matches in streaming fashion without materializing the
//!   entire inner relation.
//! - **Full SQL join coverage:** Supports `INNER`, `LEFT`, `RIGHT`, `FULL`,
//!   `SEMI`, and `ANTI` joins with optional non-equi `joinqual` filters and
//!   strict SQL `NULL` semantics (`NULL = NULL` never matches, while unmatched
//!   `NULL`-keyed rows are still preserved on outer/anti sides).

use crate::agg::{decode_row, encode_row, AggValue};
use crate::join::{
    combine_null_inner, combine_outer_null, combine_rows, extract_join_key, normalize_join_key,
    row_mem_bytes, JoinFilter, JoinKeySpec, JoinType,
};
use crate::sort::{NullsOrder, SortDirection, SortMethod, Tuplesort};
use std::cmp::Ordering;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

static MERGE_RUN_SEQ: AtomicU64 = AtomicU64::new(0);

/// Execution telemetry mirroring PostgreSQL `EXPLAIN (ANALYZE)` Merge Join stats.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MergeJoinStats {
    /// Total outer tuples consumed.
    pub outer_tuples: u64,
    /// Total inner tuples consumed.
    pub inner_tuples: u64,
    /// Total output rows emitted.
    pub tuples_emitted: u64,
    /// Number of inner Mark/Restore rewinds executed for duplicate outer keys.
    pub mark_restore_count: u64,
    /// Peak in-memory bytes used (across sorts and marked duplicate runs).
    pub peak_mem_bytes: usize,
    /// Whether sorting the outer side spilled to an external K-way merge sort.
    pub outer_used_external_sort: bool,
    /// Whether sorting the inner side spilled to an external K-way merge sort.
    pub inner_used_external_sort: bool,
    /// Total bytes written to temporary sort tape files on disk.
    pub disk_bytes_written: u64,
}

/// RAII cleanup guard removing temporary per-side `Tuplesort` directories.
struct TempSubdirGuard {
    dirs: Vec<PathBuf>,
}

impl TempSubdirGuard {
    fn new() -> Self {
        Self { dirs: Vec::new() }
    }

    fn register(&mut self, dir: PathBuf) {
        self.dirs.push(dir);
    }
}

impl Drop for TempSubdirGuard {
    fn drop(&mut self) {
        for dir in &self.dirs {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

enum SortedStream<'a> {
    Presorted {
        iter: Box<dyn Iterator<Item = Vec<AggValue>> + 'a>,
        key_cols: Vec<usize>,
    },
    Sorted(Box<Tuplesort>),
}

impl SortedStream<'_> {
    fn next_entry(&mut self) -> io::Result<Option<(Option<Vec<u8>>, Vec<AggValue>)>> {
        match self {
            Self::Presorted { iter, key_cols } => match iter.next() {
                Some(row) => {
                    let key = extract_join_key(key_cols, &row).map(|k| normalize_join_key(&k));
                    Ok(Some((key, row)))
                }
                None => Ok(None),
            },
            Self::Sorted(sort) => match sort.get_tuple()? {
                Some(tup) => {
                    let row = decode_row(&tup.payload)?;
                    let key = if tup.is_null { None } else { Some(tup.key) };
                    Ok(Some((key, row)))
                }
                None => Ok(None),
            },
        }
    }
}

/// PostgreSQL-style Sort-Merge Join executor (`src/backend/executor/nodeMergejoin.c`).
pub struct MergeJoinNode {
    join_type: JoinType,
    keys: JoinKeySpec,
    work_mem_bytes: usize,
    outer_presorted: bool,
    inner_presorted: bool,
    temp_dir: PathBuf,
    filter: Option<JoinFilter>,
    outer_width: Option<usize>,
    inner_width: Option<usize>,
    stats: MergeJoinStats,
}

impl MergeJoinNode {
    /// Creates a Sort-Merge Join node.
    ///
    /// When `outer_presorted` or `inner_presorted` is `true`, that side is
    /// streamed directly in ascending normalized-key order without sorting.
    /// Otherwise, it is sorted via [`Tuplesort`] bounded by `work_mem_bytes`
    /// (spilling to external K-way merge sort on disk if needed).
    pub fn new(
        join_type: JoinType,
        keys: JoinKeySpec,
        work_mem_bytes: usize,
        outer_presorted: bool,
        inner_presorted: bool,
        temp_dir: PathBuf,
    ) -> Self {
        Self {
            join_type,
            keys,
            work_mem_bytes: work_mem_bytes.max(128),
            outer_presorted,
            inner_presorted,
            temp_dir,
            filter: None,
            outer_width: None,
            inner_width: None,
            stats: MergeJoinStats::default(),
        }
    }

    /// Attaches an additional non-equi filter (`joinqual`) evaluated after
    /// merge-key equality matches.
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

    /// Executes the Sort-Merge Join over `outer` and `inner`.
    pub fn execute<'a, O, I>(&mut self, outer: O, inner: I) -> io::Result<Vec<Vec<AggValue>>>
    where
        O: IntoIterator<Item = Vec<AggValue>>,
        O::IntoIter: 'a,
        I: IntoIterator<Item = Vec<AggValue>>,
        I::IntoIter: 'a,
    {
        self.keys.validate()?;
        self.stats = MergeJoinStats::default();

        let mut dir_guard = TempSubdirGuard::new();
        let seq = MERGE_RUN_SEQ.fetch_add(1, AtomicOrdering::Relaxed);

        let mut outer_stream = self.prepare_side(
            outer,
            &self.keys.outer_cols.clone(),
            self.outer_presorted,
            true,
            seq,
            &mut dir_guard,
        )?;
        let mut inner_stream = self.prepare_side(
            inner,
            &self.keys.inner_cols.clone(),
            self.inner_presorted,
            false,
            seq,
            &mut dir_guard,
        )?;

        let mut cur_outer = self.pull_outer(&mut outer_stream)?;
        let mut cur_inner = self.pull_inner(&mut inner_stream)?;

        let outer_width = self
            .outer_width
            .or_else(|| cur_outer.as_ref().map(|(_, r)| r.len()))
            .unwrap_or(0);
        let inner_width = self
            .inner_width
            .or_else(|| cur_inner.as_ref().map(|(_, r)| r.len()))
            .unwrap_or(0);

        let mut out = Vec::new();

        while cur_outer.is_some() && cur_inner.is_some() {
            // SQL NULL join keys never match (`NULL = NULL` is UNKNOWN).
            if cur_outer.as_ref().unwrap().0.is_none() {
                let (_, outer_row) = cur_outer.take().unwrap();
                self.emit_unmatched_outer(&outer_row, inner_width, &mut out);
                cur_outer = self.pull_outer(&mut outer_stream)?;
                continue;
            }
            if cur_inner.as_ref().unwrap().0.is_none() {
                let (_, inner_row) = cur_inner.take().unwrap();
                self.emit_unmatched_inner(outer_width, &inner_row, &mut out);
                cur_inner = self.pull_inner(&mut inner_stream)?;
                continue;
            }

            let cmp = cur_outer
                .as_ref()
                .unwrap()
                .0
                .as_deref()
                .unwrap()
                .cmp(cur_inner.as_ref().unwrap().0.as_deref().unwrap());

            match cmp {
                Ordering::Less => {
                    let (_, outer_row) = cur_outer.take().unwrap();
                    self.emit_unmatched_outer(&outer_row, inner_width, &mut out);
                    cur_outer = self.pull_outer(&mut outer_stream)?;
                }
                Ordering::Greater => {
                    let (_, inner_row) = cur_inner.take().unwrap();
                    self.emit_unmatched_inner(outer_width, &inner_row, &mut out);
                    cur_inner = self.pull_inner(&mut inner_stream)?;
                }
                Ordering::Equal => {
                    self.join_equal_key_group(
                        &mut outer_stream,
                        &mut inner_stream,
                        &mut cur_outer,
                        &mut cur_inner,
                        outer_width,
                        inner_width,
                        &mut out,
                    )?;
                }
            }
        }

        // Drain any unmatched trailing outer rows (needed for LEFT / FULL / ANTI).
        if matches!(
            self.join_type,
            JoinType::Left | JoinType::Full | JoinType::Anti
        ) {
            while let Some((_, outer_row)) = cur_outer.take() {
                self.emit_unmatched_outer(&outer_row, inner_width, &mut out);
                cur_outer = self.pull_outer(&mut outer_stream)?;
            }
        }

        // Drain any unmatched trailing inner rows (needed for RIGHT / FULL).
        if matches!(self.join_type, JoinType::Right | JoinType::Full) {
            while let Some((_, inner_row)) = cur_inner.take() {
                self.emit_unmatched_inner(outer_width, &inner_row, &mut out);
                cur_inner = self.pull_inner(&mut inner_stream)?;
            }
        }

        // Drop streams before `dir_guard` removes temporary sort subdirectories.
        drop(outer_stream);
        drop(inner_stream);

        Ok(out)
    }

    /// Returns execution statistics from the most recent [`MergeJoinNode::execute`] call.
    pub fn stats(&self) -> MergeJoinStats {
        self.stats
    }

    fn prepare_side<'a, S>(
        &mut self,
        input: S,
        key_cols: &[usize],
        presorted: bool,
        is_outer: bool,
        seq: u64,
        dir_guard: &mut TempSubdirGuard,
    ) -> io::Result<SortedStream<'a>>
    where
        S: IntoIterator<Item = Vec<AggValue>>,
        S::IntoIter: 'a,
    {
        if presorted {
            return Ok(SortedStream::Presorted {
                iter: Box::new(input.into_iter()),
                key_cols: key_cols.to_vec(),
            });
        }

        let side_label = if is_outer { "outer" } else { "inner" };
        let side_dir = self.temp_dir.join(format!("pg_mj_{seq}_{side_label}"));
        dir_guard.register(side_dir.clone());

        let mut sort = Tuplesort::new(
            self.work_mem_bytes,
            SortDirection::Asc,
            NullsOrder::NullsLast,
            side_dir,
        );
        for row in input {
            let key = extract_join_key(key_cols, &row).map(|k| normalize_join_key(&k));
            let payload = encode_row(&row);
            sort.put_tuple(key.as_deref(), payload)?;
        }
        sort.perform_sort()?;
        let sort_stats = sort.stats();
        self.stats.peak_mem_bytes = self.stats.peak_mem_bytes.max(sort_stats.peak_mem_bytes);
        self.stats.disk_bytes_written += sort_stats.disk_bytes_written;
        if is_outer {
            self.stats.outer_used_external_sort = sort_stats.method == SortMethod::ExternalMerge;
        } else {
            self.stats.inner_used_external_sort = sort_stats.method == SortMethod::ExternalMerge;
        }

        Ok(SortedStream::Sorted(Box::new(sort)))
    }

    /// Executes PostgreSQL's Mark/Restore (`MJ_MARK_INNER` / `MJ_RESTORE_INNER`)
    /// loop for one equal-key duplicate group.
    #[allow(clippy::too_many_arguments)]
    fn join_equal_key_group(
        &mut self,
        outer_stream: &mut SortedStream<'_>,
        inner_stream: &mut SortedStream<'_>,
        cur_outer: &mut Option<(Option<Vec<u8>>, Vec<AggValue>)>,
        cur_inner: &mut Option<(Option<Vec<u8>>, Vec<AggValue>)>,
        outer_width: usize,
        inner_width: usize,
        out: &mut Vec<Vec<AggValue>>,
    ) -> io::Result<()> {
        let (group_key_opt, first_inner) = cur_inner.take().unwrap();
        let group_key = group_key_opt.unwrap();
        let mut marked_inner: Vec<(Vec<AggValue>, bool)> = vec![(first_inner, false)];
        let mut group_mem = row_mem_bytes(&marked_inner[0].0);

        loop {
            let next_inner = self.pull_inner(inner_stream)?;
            match next_inner {
                Some((Some(k), row)) if k == group_key => {
                    group_mem += row_mem_bytes(&row);
                    marked_inner.push((row, false));
                }
                other => {
                    *cur_inner = other;
                    break;
                }
            }
        }
        self.stats.peak_mem_bytes = self.stats.peak_mem_bytes.max(group_mem);

        let mut outer_in_group = 0usize;
        while matches!(
            cur_outer.as_ref(),
            Some((Some(ok), _)) if ok.as_slice() == group_key.as_slice()
        ) {
            let (_, outer_row) = cur_outer.take().unwrap();
            if outer_in_group > 0 {
                self.stats.mark_restore_count += 1;
            }
            outer_in_group += 1;

            let mut outer_matched = false;
            for (inner_row, inner_matched) in &mut marked_inner {
                if self.eval_filter(&outer_row, inner_row) {
                    outer_matched = true;
                    *inner_matched = true;
                    match self.join_type {
                        JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                            out.push(combine_rows(&outer_row, inner_row));
                            self.stats.tuples_emitted += 1;
                        }
                        JoinType::Semi => {
                            out.push(outer_row.clone());
                            self.stats.tuples_emitted += 1;
                            break;
                        }
                        JoinType::Anti => break,
                    }
                }
            }

            if !outer_matched {
                self.emit_unmatched_outer(&outer_row, inner_width, out);
            }

            *cur_outer = self.pull_outer(outer_stream)?;
        }

        if matches!(self.join_type, JoinType::Right | JoinType::Full) {
            for (inner_row, matched) in marked_inner {
                if !matched {
                    self.emit_unmatched_inner(outer_width, &inner_row, out);
                }
            }
        }
        Ok(())
    }

    fn pull_outer(
        &mut self,
        stream: &mut SortedStream<'_>,
    ) -> io::Result<Option<(Option<Vec<u8>>, Vec<AggValue>)>> {
        let next = stream.next_entry()?;
        if next.is_some() {
            self.stats.outer_tuples += 1;
        }
        Ok(next)
    }

    fn pull_inner(
        &mut self,
        stream: &mut SortedStream<'_>,
    ) -> io::Result<Option<(Option<Vec<u8>>, Vec<AggValue>)>> {
        let next = stream.next_entry()?;
        if next.is_some() {
            self.stats.inner_tuples += 1;
        }
        Ok(next)
    }

    #[inline]
    fn eval_filter(&self, outer: &[AggValue], inner: &[AggValue]) -> bool {
        self.filter.as_ref().is_none_or(|f| f(outer, inner))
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

    fn emit_unmatched_inner(
        &mut self,
        outer_width: usize,
        inner_row: &[AggValue],
        out: &mut Vec<Vec<AggValue>>,
    ) {
        match self.join_type {
            JoinType::Right | JoinType::Full => {
                out.push(combine_null_inner(outer_width, inner_row));
                self.stats.tuples_emitted += 1;
            }
            JoinType::Inner | JoinType::Left | JoinType::Semi | JoinType::Anti => {}
        }
    }
}
