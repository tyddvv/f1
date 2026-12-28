//! PostgreSQL-style `Tuplesort` engine (`src/backend/utils/sort/tuplesort.c`).
//!
//! Supports all three PostgreSQL sort execution strategies automatically:
//! 1. **In-Memory quicksort (`SortMethod::Quicksort`):** When all input tuples
//!    fit within `work_mem`, sorts in-place using Bentley–McIlroy 3-way
//!    quicksort ([`crate::sort::pg_qsort_by`]) with `datum1` abbreviated keys.
//! 2. **Top-N Bounded Heapsort (`SortMethod::TopNHeapsort`):** When a `LIMIT k`
//!    bound is set (`with_bound(k)`), maintains a bounded binary heap of size
//!    `k` in memory so arbitrarily large inputs are sorted in `O(n log k)` time
//!    and `O(k)` memory without spilling to disk.
//! 3. **External K-Way Merge Sort (`SortMethod::ExternalMerge`):** When an
//!    unbounded sort exceeds `work_mem`, sorts `work_mem`-sized runs in memory,
//!    spills them to [`LogicalTapeSet`] on disk, and streams the final sorted
//!    output through a K-way merge min-heap.

use crate::sort::hyperloglog::HyperLogLog;
use crate::sort::logtape::{LogicalTapeSet, TapeReader};
use crate::sort::normalize::{normalize_composite_key, SortKeyValue};
use crate::sort::qsort::{abbreviate_key_bytes, pg_qsort_by};
use std::cmp::Ordering;
use std::io;
use std::path::PathBuf;

/// Default number of input tuples before running PostgreSQL's `HyperLogLog`
/// `abbreviate_abort` check (`10_000` in `varstr_abbrev_abort`).
pub const DEFAULT_ABBREV_CHECK_THRESHOLD: u64 = 10_000;

/// Sort direction (`ASC` vs `DESC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortDirection {
    /// Ascending order (`a < b`).
    Asc,
    /// Descending order (`a > b`).
    Desc,
}

/// `NULL` ordering preference (`NULLS FIRST` vs `NULLS LAST`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullsOrder {
    /// `NULL` values sort before all non-`NULL` values.
    NullsFirst,
    /// `NULL` values sort after all non-`NULL` values.
    NullsLast,
}

/// Strategy chosen by [`Tuplesort`] (mirrors `EXPLAIN (ANALYZE)` `Sort Method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortMethod {
    /// Sort has not been finalized yet.
    InProgress,
    /// In-memory Bentley–McIlroy 3-way quicksort.
    Quicksort,
    /// In-memory Top-N bounded binary heapsort (`LIMIT k`).
    TopNHeapsort,
    /// External K-way merge sort over disk-spilled runs.
    ExternalMerge,
}

/// Execution telemetry mirroring PostgreSQL's `EXPLAIN (ANALYZE)` Sort output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuplesortStats {
    /// Sort method executed.
    pub method: SortMethod,
    /// Total tuples fed into `put_tuple`.
    pub tuples_input: u64,
    /// Peak in-memory bytes used by buffered `SortTuple`s.
    pub peak_mem_bytes: usize,
    /// Number of sorted runs spilled to disk (`0` for in-memory sorts).
    pub runs_created: usize,
    /// Total bytes written to temporary run files on disk.
    pub disk_bytes_written: u64,
    /// Whether `datum1` abbreviated-key comparisons were aborted by the
    /// `HyperLogLog` cardinality check (`varstr_abbrev_abort`).
    pub abbreviated_aborted: bool,
}

/// A single tuple held by [`Tuplesort`], mirroring PostgreSQL's `SortTuple`
/// with an inline `datum1` abbreviated key for fast register comparisons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortTuple {
    /// Abbreviated leading 8 bytes of `key` in big-endian order (`datum1`).
    pub datum1: u64,
    /// Whether the sort key is SQL `NULL`.
    pub is_null: bool,
    /// Full sort key bytes (empty when `is_null` is `true`).
    pub key: Vec<u8>,
    /// Arbitrary tuple payload bytes (e.g., serialized heap row or TID).
    pub payload: Vec<u8>,
}

impl SortTuple {
    /// Constructs a [`SortTuple`] from an optional key (`None` = SQL `NULL`)
    /// and payload bytes.
    pub fn new(key: Option<&[u8]>, payload: Vec<u8>) -> Self {
        match key {
            Some(k) => Self {
                datum1: abbreviate_key_bytes(k),
                is_null: false,
                key: k.to_vec(),
                payload,
            },
            None => Self {
                datum1: 0,
                is_null: true,
                key: Vec::new(),
                payload,
            },
        }
    }

    /// Estimated in-memory footprint in bytes for `work_mem` accounting.
    pub fn mem_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.key.len() + self.payload.len()
    }
}

/// Compares two [`SortTuple`]s using PostgreSQL's `datum1` abbreviated-key fast
/// path before falling back to full key byte comparison.
#[inline]
pub fn compare_sort_tuples(
    a: &SortTuple,
    b: &SortTuple,
    direction: SortDirection,
    nulls: NullsOrder,
) -> Ordering {
    compare_sort_tuples_mode(a, b, direction, nulls, true)
}

#[inline]
fn compare_sort_tuples_mode(
    a: &SortTuple,
    b: &SortTuple,
    direction: SortDirection,
    nulls: NullsOrder,
    use_abbreviated: bool,
) -> Ordering {
    match (a.is_null, b.is_null) {
        (true, true) => return Ordering::Equal,
        (true, false) => {
            return match nulls {
                NullsOrder::NullsFirst => Ordering::Less,
                NullsOrder::NullsLast => Ordering::Greater,
            };
        }
        (false, true) => {
            return match nulls {
                NullsOrder::NullsFirst => Ordering::Greater,
                NullsOrder::NullsLast => Ordering::Less,
            };
        }
        (false, false) => {}
    }

    let base_ord = if use_abbreviated {
        // Fast path: single 64-bit integer comparison on abbreviated `datum1`.
        match a.datum1.cmp(&b.datum1) {
            Ordering::Equal => a.key.cmp(&b.key),
            non_eq => non_eq,
        }
    } else {
        a.key.cmp(&b.key)
    };

    match direction {
        SortDirection::Asc => base_ord,
        SortDirection::Desc => base_ord.reverse(),
    }
}

struct MergeHeapEntry {
    tuple: SortTuple,
    run_id: usize,
}

enum TuplesortState {
    /// Collecting input tuples in memory (unbounded or before hitting Top-N bound).
    Initial,
    /// Top-N bounded max-heap (worst tuple at index 0, size == `bound`).
    BoundedHeap,
    /// Spilling sorted runs to disk (`LogicalTapeSet`).
    BuildingRuns,
    /// Sorted in memory (`memtuples` ready for streaming via `read_cursor`).
    SortedInMem,
    /// External K-way merge ready for streaming via `merge_heap` + `tape_readers`.
    MergeStreaming,
}

/// PostgreSQL-style `Tuplesort` supporting in-memory Bentley–McIlroy quicksort,
/// Top-N bounded heapsort, and `work_mem`-bounded external K-way merge sort.
pub struct Tuplesort {
    work_mem_bytes: usize,
    direction: SortDirection,
    nulls: NullsOrder,
    bound: Option<usize>,
    temp_dir: PathBuf,

    state: TuplesortState,
    method: SortMethod,
    memtuples: Vec<SortTuple>,
    used_mem_bytes: usize,
    peak_mem_bytes: usize,
    tuples_input: u64,
    read_cursor: usize,

    tapes: Option<LogicalTapeSet>,
    tape_readers: Vec<TapeReader>,
    merge_heap: Vec<MergeHeapEntry>,

    use_abbreviated: bool,
    abbreviated_aborted: bool,
    next_abbrev_check: u64,
    abbrev_card: HyperLogLog,
    full_card: HyperLogLog,
}

impl Tuplesort {
    /// Creates a new unbounded [`Tuplesort`] with `work_mem_bytes` memory
    /// budget, sort direction, null ordering, and temporary spill directory.
    pub fn new(
        work_mem_bytes: usize,
        direction: SortDirection,
        nulls: NullsOrder,
        temp_dir: PathBuf,
    ) -> Self {
        Self {
            work_mem_bytes: work_mem_bytes.max(128),
            direction,
            nulls,
            bound: None,
            temp_dir,
            state: TuplesortState::Initial,
            method: SortMethod::InProgress,
            memtuples: Vec::new(),
            used_mem_bytes: 0,
            peak_mem_bytes: 0,
            tuples_input: 0,
            read_cursor: 0,
            tapes: None,
            tape_readers: Vec::new(),
            merge_heap: Vec::new(),
            use_abbreviated: true,
            abbreviated_aborted: false,
            next_abbrev_check: DEFAULT_ABBREV_CHECK_THRESHOLD,
            abbrev_card: HyperLogLog::default(),
            full_card: HyperLogLog::default(),
        }
    }

    /// Enables PostgreSQL's Top-N bounded heapsort optimization (`LIMIT bound`).
    #[must_use]
    pub fn with_bound(mut self, bound: usize) -> Self {
        self.bound = Some(bound);
        self
    }

    /// Overrides the tuple count threshold at which PostgreSQL's `HyperLogLog`
    /// `abbreviate_abort` effectiveness check runs (defaults to
    /// [`DEFAULT_ABBREV_CHECK_THRESHOLD`]).
    #[must_use]
    pub fn with_abbrev_check_threshold(mut self, threshold: u64) -> Self {
        self.next_abbrev_check = threshold.max(1);
        self
    }

    /// Feeds a multi-column typed tuple into the sort by normalizing all
    /// columns into a single order-preserving binary key
    /// ([`normalize_composite_key`]).
    ///
    /// Intended for a [`Tuplesort`] configured with `SortDirection::Asc`.
    pub fn put_typed_tuple(
        &mut self,
        cols: &[(&SortKeyValue, SortDirection, NullsOrder)],
        payload: Vec<u8>,
    ) -> io::Result<()> {
        let normalized = normalize_composite_key(cols);
        self.put_tuple(Some(&normalized), payload)
    }

    /// Feeds a single tuple into the sort (`tuplesort_puttuple`).
    pub fn put_tuple(&mut self, key: Option<&[u8]>, payload: Vec<u8>) -> io::Result<()> {
        self.tuples_input += 1;

        if self.bound == Some(0) {
            return Ok(());
        }

        let tuple = if self.use_abbreviated {
            let t = SortTuple::new(key, payload);
            if !t.is_null {
                self.abbrev_card.add_u64(t.datum1);
                self.full_card.add_bytes(&t.key);
                if self.tuples_input >= self.next_abbrev_check {
                    self.maybe_abort_abbreviation();
                }
            }
            t
        } else {
            SortTuple {
                datum1: 0,
                is_null: key.is_none(),
                key: key.map(<[u8]>::to_vec).unwrap_or_default(),
                payload,
            }
        };
        let tup_bytes = tuple.mem_bytes();

        match self.state {
            TuplesortState::BoundedHeap => {
                // Compare incoming tuple against the worst tuple at heap root [0].
                // If incoming < worst, replace root and sift down (O(log k)).
                if self.cmp_tuples(&tuple, &self.memtuples[0]) == Ordering::Less {
                    self.used_mem_bytes = self
                        .used_mem_bytes
                        .saturating_sub(self.memtuples[0].mem_bytes())
                        + tup_bytes;
                    self.memtuples[0] = tuple;
                    self.max_heap_sift_down(0);
                    self.peak_mem_bytes = self.peak_mem_bytes.max(self.used_mem_bytes);
                }
                Ok(())
            }
            TuplesortState::Initial | TuplesortState::BuildingRuns => {
                self.memtuples.push(tuple);
                self.used_mem_bytes += tup_bytes;
                self.peak_mem_bytes = self.peak_mem_bytes.max(self.used_mem_bytes);

                // Check Top-N bounded heap transition (mirrors make_bounded_heap in tuplesort.c).
                if let Some(limit) = self.bound {
                    if self.memtuples.len() >= limit * 2 {
                        self.make_bounded_heap(limit);
                        return Ok(());
                    }
                }

                // Unbounded sort exceeded work_mem -> sort & spill a run to disk.
                if self.bound.is_none() && self.used_mem_bytes > self.work_mem_bytes {
                    self.dump_run()?;
                }
                Ok(())
            }
            TuplesortState::SortedInMem | TuplesortState::MergeStreaming => {
                Err(io::Error::other("cannot call put_tuple after perform_sort"))
            }
        }
    }

    /// Finalizes sorting and prepares for streaming output via
    /// [`Tuplesort::get_tuple`] (`tuplesort_performsort`).
    pub fn perform_sort(&mut self) -> io::Result<()> {
        match self.state {
            TuplesortState::Initial => {
                self.sort_memtuples();
                if let Some(limit) = self.bound {
                    self.memtuples.truncate(limit);
                    self.method = SortMethod::TopNHeapsort;
                } else {
                    self.method = SortMethod::Quicksort;
                }
                self.read_cursor = 0;
                self.state = TuplesortState::SortedInMem;
                Ok(())
            }
            TuplesortState::BoundedHeap => {
                // Sort the retained `<= bound` tuples into final output order.
                self.sort_memtuples();
                self.method = SortMethod::TopNHeapsort;
                self.read_cursor = 0;
                self.state = TuplesortState::SortedInMem;
                Ok(())
            }
            TuplesortState::BuildingRuns => {
                if !self.memtuples.is_empty() {
                    self.dump_run()?;
                }
                self.begin_external_merge()?;
                self.method = SortMethod::ExternalMerge;
                self.state = TuplesortState::MergeStreaming;
                Ok(())
            }
            TuplesortState::SortedInMem | TuplesortState::MergeStreaming => Ok(()),
        }
    }

    /// Pulls the next sorted [`SortTuple`] in Volcano iterator style
    /// (`tuplesort_gettuple`). Returns `Ok(None)` when exhausted.
    pub fn get_tuple(&mut self) -> io::Result<Option<SortTuple>> {
        match self.state {
            TuplesortState::SortedInMem => {
                if self.read_cursor >= self.memtuples.len() {
                    return Ok(None);
                }
                let tup = self.memtuples[self.read_cursor].clone();
                self.read_cursor += 1;
                Ok(Some(tup))
            }
            TuplesortState::MergeStreaming => {
                if self.merge_heap.is_empty() {
                    return Ok(None);
                }
                let run_id = self.merge_heap[0].run_id;
                let next_from_run = self.tape_readers[run_id].next_tuple()?;

                let result = if let Some(replacement) = next_from_run {
                    // Replace root in-place and sift down (`tuplesort_heap_replace_top`).
                    let prev = std::mem::replace(
                        &mut self.merge_heap[0],
                        MergeHeapEntry {
                            tuple: replacement,
                            run_id,
                        },
                    );
                    self.min_heap_sift_down(0);
                    prev.tuple
                } else {
                    // This run is exhausted: swap root with last element and pop.
                    let last = self.merge_heap.pop().unwrap();
                    if self.merge_heap.is_empty() {
                        last.tuple
                    } else {
                        let prev = std::mem::replace(&mut self.merge_heap[0], last);
                        self.min_heap_sift_down(0);
                        prev.tuple
                    }
                };
                Ok(Some(result))
            }
            TuplesortState::Initial
            | TuplesortState::BoundedHeap
            | TuplesortState::BuildingRuns => {
                Err(io::Error::other("must call perform_sort before get_tuple"))
            }
        }
    }

    /// Drains all remaining sorted tuples into a `Vec`.
    pub fn collect_all(&mut self) -> io::Result<Vec<SortTuple>> {
        let mut out = Vec::new();
        while let Some(tup) = self.get_tuple()? {
            out.push(tup);
        }
        Ok(out)
    }

    /// Returns execution statistics (`EXPLAIN (ANALYZE)` Sort metrics).
    pub fn stats(&self) -> TuplesortStats {
        let (runs_created, disk_bytes_written) = self
            .tapes
            .as_ref()
            .map_or((0, 0), |t| (t.num_runs(), t.bytes_written()));
        TuplesortStats {
            method: self.method,
            tuples_input: self.tuples_input,
            peak_mem_bytes: self.peak_mem_bytes,
            runs_created,
            disk_bytes_written,
            abbreviated_aborted: self.abbreviated_aborted,
        }
    }

    /// Mirrors PostgreSQL's `varstr_abbrev_abort`: aborts `datum1` abbreviation
    /// if the HyperLogLog-estimated distinct count of 8-byte prefixes is less
    /// than 25% of the full-key distinct count.
    fn maybe_abort_abbreviation(&mut self) {
        let abbrev_est = self.abbrev_card.estimate();
        let full_est = self.full_card.estimate();
        if full_est > 10.0 && abbrev_est < full_est * 0.25 {
            self.use_abbreviated = false;
            self.abbreviated_aborted = true;
        } else {
            self.next_abbrev_check = self.next_abbrev_check.saturating_mul(2);
        }
    }

    #[inline]
    fn cmp_tuples(&self, a: &SortTuple, b: &SortTuple) -> Ordering {
        compare_sort_tuples_mode(a, b, self.direction, self.nulls, self.use_abbreviated)
    }

    fn sort_memtuples(&mut self) {
        let dir = self.direction;
        let nulls = self.nulls;
        let use_abbrev = self.use_abbreviated;
        pg_qsort_by(&mut self.memtuples, &mut |a, b| {
            compare_sort_tuples_mode(a, b, dir, nulls, use_abbrev)
        });
    }

    /// Transitions from `Initial` to `BoundedHeap` of size `limit`, keeping the
    /// `limit` smallest tuples with the worst (largest) at index `0`.
    fn make_bounded_heap(&mut self, limit: usize) {
        self.sort_memtuples();
        self.memtuples.truncate(limit);
        // Reverse so index 0 is the worst (largest) among the top-N, then build max-heap.
        let n = self.memtuples.len();
        for i in (0..n / 2).rev() {
            self.max_heap_sift_down(i);
        }
        self.used_mem_bytes = self.memtuples.iter().map(SortTuple::mem_bytes).sum();
        self.state = TuplesortState::BoundedHeap;
    }

    /// Sifts down in the Top-N max-heap (largest/worst tuple at root 0).
    fn max_heap_sift_down(&mut self, mut idx: usize) {
        let n = self.memtuples.len();
        loop {
            let left = 2 * idx + 1;
            let right = left + 1;
            let mut largest = idx;
            if left < n
                && self.cmp_tuples(&self.memtuples[left], &self.memtuples[largest])
                    == Ordering::Greater
            {
                largest = left;
            }
            if right < n
                && self.cmp_tuples(&self.memtuples[right], &self.memtuples[largest])
                    == Ordering::Greater
            {
                largest = right;
            }
            if largest == idx {
                break;
            }
            self.memtuples.swap(idx, largest);
            idx = largest;
        }
    }

    /// Sorts `memtuples` in memory and spills them as a sorted run on disk
    /// (`dumptuples` in `tuplesort.c`).
    fn dump_run(&mut self) -> io::Result<()> {
        self.sort_memtuples();
        if self.tapes.is_none() {
            self.tapes = Some(LogicalTapeSet::new(&self.temp_dir)?);
        }
        let tapes = self.tapes.as_mut().unwrap();
        tapes.write_run(&self.memtuples)?;
        self.memtuples.clear();
        self.used_mem_bytes = 0;
        self.state = TuplesortState::BuildingRuns;
        Ok(())
    }

    /// Opens streaming readers for all spilled runs and seeds the K-way merge
    /// min-heap (`beginmerge` in `tuplesort.c`).
    fn begin_external_merge(&mut self) -> io::Result<()> {
        let tapes = self
            .tapes
            .as_ref()
            .ok_or_else(|| io::Error::other("missing tape set for external merge"))?;
        let num_runs = tapes.num_runs();
        self.tape_readers = Vec::with_capacity(num_runs);
        self.merge_heap = Vec::with_capacity(num_runs);

        for run_id in 0..num_runs {
            let mut reader = tapes.open_run(run_id)?;
            if let Some(first) = reader.next_tuple()? {
                self.merge_heap.push(MergeHeapEntry {
                    tuple: first,
                    run_id,
                });
            }
            self.tape_readers.push(reader);
        }

        // Heapify in O(K) so index 0 is always the smallest next tuple.
        let n = self.merge_heap.len();
        for i in (0..n / 2).rev() {
            self.min_heap_sift_down(i);
        }
        Ok(())
    }

    /// Sifts down in the K-way merge min-heap (smallest tuple at root 0).
    fn min_heap_sift_down(&mut self, mut idx: usize) {
        let n = self.merge_heap.len();
        loop {
            let left = 2 * idx + 1;
            let right = left + 1;
            let mut smallest = idx;
            if left < n
                && self.cmp_tuples(
                    &self.merge_heap[left].tuple,
                    &self.merge_heap[smallest].tuple,
                ) == Ordering::Less
            {
                smallest = left;
            }
            if right < n
                && self.cmp_tuples(
                    &self.merge_heap[right].tuple,
                    &self.merge_heap[smallest].tuple,
                ) == Ordering::Less
            {
                smallest = right;
            }
            if smallest == idx {
                break;
            }
            self.merge_heap.swap(idx, smallest);
            idx = smallest;
        }
    }
}
