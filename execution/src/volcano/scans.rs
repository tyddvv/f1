//! PostgreSQL-style table and index scan Volcano operators:
//! - [`SeqScanOperator`] (`nodeSeqscan.c` over [`access::HeapSeqScan`])
//! - [`IndexScanOperator`] (`nodeIndexscan.c` over [`BTreeIndex`],
//!   [`HashIndex`], or [`BloomIndex`] with lazy `heap_fetch`)
//! - [`IndexOnlyScanOperator`] (`nodeIndexonlyscan.c` over [`BTreeIndex`] with
//!   zero heap fetches)

use crate::agg::decode_row;
use crate::volcano::pipeline::{RowDecoder, TuplePredicate};
use crate::volcano::{Operator, Tuple};
use access::{
    BTreeIndex, BitmapHeapScan, BloomIndex, BrinIndex, BrinPredicate, BrinScanStats, HashIndex,
    HeapRelation, HeapSeqScan, ItemPointer, SeqScanStats, TableAccessMethod, DEFAULT_WORK_MEM,
};
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Key decoder converting an index key byte slice into a [`Tuple`] for
/// [`IndexOnlyScanOperator`].
pub type IndexKeyDecoder = Box<dyn Fn(&[u8]) -> io::Result<Tuple>>;

/// PostgreSQL-style Sequential Scan Volcano operator (`nodeSeqscan.c`).
///
/// Streams live tuples directly from [`access::HeapSeqScan`] page-by-page
/// through the buffer pool, with optional `BAS_BULKREAD` ring-buffer strategy
/// and synchronized sequential scanning (`syncscan.c`).
pub struct SeqScanOperator<'a> {
    access: &'a TableAccessMethod<'a>,
    relation: HeapRelation,
    synchronized: bool,
    bulkread: bool,
    decoder: RowDecoder,
    scan: Option<HeapSeqScan<'a>>,
    last_stats: SeqScanStats,
}

impl<'a> SeqScanOperator<'a> {
    /// Creates a [`SeqScanOperator`] over `relation` using [`decode_row`] as
    /// the default heap-bytes decoder.
    pub fn new(access: &'a TableAccessMethod<'a>, relation: HeapRelation) -> Self {
        Self {
            access,
            relation,
            synchronized: false,
            bulkread: false,
            decoder: Box::new(decode_row),
            scan: None,
            last_stats: SeqScanStats::default(),
        }
    }

    /// Enables PostgreSQL synchronized sequential scanning (`syncscan.c`).
    #[must_use]
    pub fn with_sync_scan(mut self, enabled: bool) -> Self {
        self.synchronized = enabled;
        self
    }

    /// Enables PostgreSQL's `BAS_BULKREAD` ring-buffer access strategy.
    #[must_use]
    pub fn with_bulkread_strategy(mut self) -> Self {
        self.bulkread = true;
        self
    }

    /// Overrides the raw-bytes-to-[`Tuple`] decoder.
    #[must_use]
    pub fn with_decoder<F>(mut self, decoder: F) -> Self
    where
        F: Fn(&[u8]) -> io::Result<Tuple> + 'static,
    {
        self.decoder = Box::new(decoder);
        self
    }

    /// Returns execution statistics from the active or most recent scan.
    pub fn stats(&self) -> SeqScanStats {
        self.scan
            .as_ref()
            .map_or(self.last_stats, HeapSeqScan::stats)
    }
}

impl Operator for SeqScanOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        let mut scan = if self.synchronized {
            self.access.seq_scan_sync(self.relation)
        } else {
            self.access.seq_scan(self.relation)
        }
        .map_err(|err| io::Error::other(err.to_string()))?;

        if self.bulkread {
            scan = scan.with_bulkread_strategy();
        }
        self.last_stats = scan.stats();
        self.scan = Some(scan);
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        let Some(scan) = self.scan.as_mut() else {
            return Err(io::Error::other("SeqScanOperator::next called before open"));
        };
        let next_raw = scan
            .next_tuple()
            .map_err(|err| io::Error::other(err.to_string()))?;
        self.last_stats = scan.stats();
        match next_raw {
            Some(heap_tuple) => Ok(Some((self.decoder)(&heap_tuple.data)?)),
            None => Ok(None),
        }
    }

    fn close(&mut self) -> io::Result<()> {
        if let Some(scan) = self.scan.take() {
            self.last_stats = scan.stats();
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        "SeqScan"
    }
}

/// Execution telemetry for [`IndexScanOperator`] and [`IndexOnlyScanOperator`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct IndexScanStats {
    /// Total candidate TIDs / index entries returned by the index probe.
    pub tids_matched: usize,
    /// Number of heap tuple fetches (`heap_fetch`) issued (`0` for
    /// [`IndexOnlyScanOperator`]).
    pub heap_fetches: usize,
    /// Number of tuples yielded after recheck filtering.
    pub tuples_returned: usize,
    /// Number of candidate tuples rejected by the recheck predicate (e.g.,
    /// hash collisions or Bloom false positives).
    pub tuples_filtered_by_recheck: usize,
}

enum IndexSource<'a> {
    BTreeEq {
        index: &'a BTreeIndex<'a>,
        key: Vec<u8>,
    },
    BTreeRange {
        index: &'a BTreeIndex<'a>,
        start: Option<Vec<u8>>,
        end: Option<Vec<u8>>,
        reverse: bool,
    },
    HashEq {
        index: &'a HashIndex<'a>,
        key: Vec<u8>,
    },
    BloomSearch {
        index: &'a BloomIndex<'a>,
        query: Vec<(usize, Vec<u8>)>,
    },
}

/// PostgreSQL-style Index Scan Volcano operator (`nodeIndexscan.c`).
///
/// Supports B-Tree exact/forward-range/reverse-range scans, Hash equality
/// scans, and Bloom multi-column signature scans. Fetches heap tuples lazily
/// one `ItemPointer` at a time inside [`Operator::next`] via
/// [`TableAccessMethod::fetch_tuple`], so a parent [`crate::volcano::Limit`]
/// avoids unnecessary heap page reads.
pub struct IndexScanOperator<'a> {
    access: &'a TableAccessMethod<'a>,
    relation: HeapRelation,
    source: IndexSource<'a>,
    decoder: RowDecoder,
    recheck_filter: Option<TuplePredicate>,
    pending_tids: VecDeque<ItemPointer>,
    is_open: bool,
    stats: IndexScanStats,
}

impl<'a> IndexScanOperator<'a> {
    /// Creates an exact-match B-Tree Index Scan (`key = target`).
    pub fn btree_eq(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        index: &'a BTreeIndex<'a>,
        key: Vec<u8>,
    ) -> Self {
        Self::from_source(access, relation, IndexSource::BTreeEq { index, key })
    }

    /// Creates a forward inclusive B-Tree range scan over `[start, end]` in
    /// ascending `(key, ctid)` order.
    pub fn btree_range(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        index: &'a BTreeIndex<'a>,
        start: Option<Vec<u8>>,
        end: Option<Vec<u8>>,
    ) -> Self {
        Self::from_source(
            access,
            relation,
            IndexSource::BTreeRange {
                index,
                start,
                end,
                reverse: false,
            },
        )
    }

    /// Creates a backward inclusive B-Tree range scan over `[start, end]` in
    /// descending `(key, ctid)` order (avoids an explicit `Sort` for
    /// `ORDER BY col DESC`).
    pub fn btree_reverse_range(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        index: &'a BTreeIndex<'a>,
        start: Option<Vec<u8>>,
        end: Option<Vec<u8>>,
    ) -> Self {
        Self::from_source(
            access,
            relation,
            IndexSource::BTreeRange {
                index,
                start,
                end,
                reverse: true,
            },
        )
    }

    /// Creates a Hash Index equality scan.
    ///
    /// Because PostgreSQL hash indexes store only 32-bit hash codes, attach a
    /// [`with_recheck_filter`](Self::with_recheck_filter) predicate to filter
    /// out hash collisions.
    pub fn hash_eq(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        index: &'a HashIndex<'a>,
        key: Vec<u8>,
    ) -> Self {
        Self::from_source(access, relation, IndexSource::HashEq { index, key })
    }

    /// Creates a Bloom Index multi-column equality scan.
    ///
    /// Because Bloom filters can return false positives, attach a
    /// [`with_recheck_filter`](Self::with_recheck_filter) predicate to verify
    /// exact column equality after fetching the heap tuple.
    pub fn bloom_search(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        index: &'a BloomIndex<'a>,
        query: Vec<(usize, Vec<u8>)>,
    ) -> Self {
        Self::from_source(access, relation, IndexSource::BloomSearch { index, query })
    }

    fn from_source(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        source: IndexSource<'a>,
    ) -> Self {
        Self {
            access,
            relation,
            source,
            decoder: Box::new(decode_row),
            recheck_filter: None,
            pending_tids: VecDeque::new(),
            is_open: false,
            stats: IndexScanStats::default(),
        }
    }

    /// Overrides the raw-bytes-to-[`Tuple`] decoder.
    #[must_use]
    pub fn with_decoder<F>(mut self, decoder: F) -> Self
    where
        F: Fn(&[u8]) -> io::Result<Tuple> + 'static,
    {
        self.decoder = Box::new(decoder);
        self
    }

    /// Attaches a recheck predicate evaluated on each fetched heap tuple
    /// (required for lossy hash/Bloom index lookups).
    #[must_use]
    pub fn with_recheck_filter<F>(mut self, predicate: F) -> Self
    where
        F: Fn(&[crate::agg::AggValue]) -> bool + 'static,
    {
        self.recheck_filter = Some(Box::new(predicate));
        self
    }

    /// Returns execution statistics accumulated so far.
    pub fn stats(&self) -> IndexScanStats {
        self.stats
    }
}

impl Operator for IndexScanOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.pending_tids.clear();
        self.stats = IndexScanStats::default();

        let tids: Vec<ItemPointer> = match &self.source {
            IndexSource::BTreeEq { index, key } => index
                .search(key)
                .map_err(|err| io::Error::other(err.to_string()))?,
            IndexSource::BTreeRange {
                index,
                start,
                end,
                reverse,
            } => {
                let entries = if *reverse {
                    index.reverse_range_scan(start.as_deref(), end.as_deref())
                } else {
                    index.range_scan(start.as_deref(), end.as_deref())
                }
                .map_err(|err| io::Error::other(err.to_string()))?;
                entries.into_iter().map(|(_, ctid)| ctid).collect()
            }
            IndexSource::HashEq { index, key } => index
                .search(key)
                .map_err(|err| io::Error::other(err.to_string()))?,
            IndexSource::BloomSearch { index, query } => {
                let refs: Vec<(usize, &[u8])> = query
                    .iter()
                    .map(|(col, bytes)| (*col, bytes.as_slice()))
                    .collect();
                index
                    .search(&refs)
                    .map_err(|err| io::Error::other(err.to_string()))?
            }
        };

        self.stats.tids_matched = tids.len();
        self.pending_tids = tids.into();
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "IndexScanOperator::next called before open",
            ));
        }

        while let Some(ctid) = self.pending_tids.pop_front() {
            self.stats.heap_fetches += 1;
            let Some(bytes) = self
                .access
                .fetch_tuple(self.relation, ctid)
                .map_err(|err| io::Error::other(err.to_string()))?
            else {
                continue;
            };
            let decoded = (self.decoder)(&bytes)?;
            if let Some(recheck) = &self.recheck_filter {
                if !recheck(&decoded) {
                    self.stats.tuples_filtered_by_recheck += 1;
                    continue;
                }
            }
            self.stats.tuples_returned += 1;
            return Ok(Some(decoded));
        }

        Ok(None)
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.pending_tids.clear();
        Ok(())
    }

    fn name(&self) -> &'static str {
        "IndexScan"
    }
}

/// PostgreSQL-style Index-Only Scan Volcano operator (`nodeIndexonlyscan.c`).
///
/// Serves queries directly from [`BTreeIndex`] leaf keys without touching the
/// heap relation (`heap_fetches == 0`).
pub struct IndexOnlyScanOperator<'a> {
    index: &'a BTreeIndex<'a>,
    start: Option<Vec<u8>>,
    end: Option<Vec<u8>>,
    reverse: bool,
    key_decoder: IndexKeyDecoder,
    pending_keys: VecDeque<Vec<u8>>,
    is_open: bool,
    stats: IndexScanStats,
}

impl<'a> IndexOnlyScanOperator<'a> {
    /// Creates a forward inclusive Index-Only Scan over `[start, end]`.
    pub fn btree_range<F>(
        index: &'a BTreeIndex<'a>,
        start: Option<Vec<u8>>,
        end: Option<Vec<u8>>,
        key_decoder: F,
    ) -> Self
    where
        F: Fn(&[u8]) -> io::Result<Tuple> + 'static,
    {
        Self {
            index,
            start,
            end,
            reverse: false,
            key_decoder: Box::new(key_decoder),
            pending_keys: VecDeque::new(),
            is_open: false,
            stats: IndexScanStats::default(),
        }
    }

    /// Creates a backward inclusive Index-Only Scan over `[start, end]`.
    pub fn btree_reverse_range<F>(
        index: &'a BTreeIndex<'a>,
        start: Option<Vec<u8>>,
        end: Option<Vec<u8>>,
        key_decoder: F,
    ) -> Self
    where
        F: Fn(&[u8]) -> io::Result<Tuple> + 'static,
    {
        Self {
            index,
            start,
            end,
            reverse: true,
            key_decoder: Box::new(key_decoder),
            pending_keys: VecDeque::new(),
            is_open: false,
            stats: IndexScanStats::default(),
        }
    }

    /// Returns execution statistics (`heap_fetches` is always `0`).
    pub fn stats(&self) -> IndexScanStats {
        self.stats
    }
}

impl Operator for IndexOnlyScanOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        self.pending_keys.clear();
        self.stats = IndexScanStats::default();

        let entries = if self.reverse {
            self.index
                .reverse_range_scan(self.start.as_deref(), self.end.as_deref())
        } else {
            self.index
                .range_scan(self.start.as_deref(), self.end.as_deref())
        }
        .map_err(|err| io::Error::other(err.to_string()))?;

        self.stats.tids_matched = entries.len();
        self.pending_keys = entries.into_iter().map(|(k, _)| k).collect();
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "IndexOnlyScanOperator::next called before open",
            ));
        }
        let Some(key_bytes) = self.pending_keys.pop_front() else {
            return Ok(None);
        };
        let tuple = (self.key_decoder)(&key_bytes)?;
        self.stats.tuples_returned += 1;
        Ok(Some(tuple))
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.pending_keys.clear();
        Ok(())
    }

    fn name(&self) -> &'static str {
        "IndexOnlyScan"
    }
}

/// Thread-safe row decoder for [`ParallelSeqScanOperator`].
pub type SyncRowDecoder = Box<dyn Fn(&[u8]) -> io::Result<Tuple> + Send + Sync>;

/// Thread-safe pushed-down filter predicate for [`ParallelSeqScanOperator`].
pub type SyncTuplePredicate = Box<dyn Fn(&[crate::agg::AggValue]) -> bool + Send + Sync>;

/// Execution telemetry for [`ParallelSeqScanOperator`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ParallelSeqScanStats {
    /// Number of worker threads launched.
    pub workers_used: usize,
    /// Total blocks in the heap relation.
    pub total_blocks: u32,
    /// Total blocks visited across all workers.
    pub blocks_visited: usize,
    /// Total live tuples decoded across all workers (before filter).
    pub tuples_scanned: usize,
    /// Total tuples returned after pushed-down filter evaluation.
    pub tuples_returned: usize,
}

/// PostgreSQL-style Parallel Sequential Scan + Gather Volcano operator
/// (`Parallel Seq Scan` + `nodeGather.c`).
///
/// Spawns `num_workers` threads sharing a lock-free
/// [`access::ParallelSeqScanState`] block allocator
/// (`table_block_parallelscan_nextpage`) over [`TableAccessMethod`]. Each
/// worker claims disjoint block chunks, reads pages concurrently through the
/// shared buffer pool, decodes tuples, and evaluates any pushed-down filter
/// predicate in parallel before returning results to the Gather coordinator.
pub struct ParallelSeqScanOperator<'a> {
    access: &'a TableAccessMethod<'a>,
    relation: HeapRelation,
    num_workers: usize,
    chunk_size: u32,
    decoder: SyncRowDecoder,
    filter: Option<SyncTuplePredicate>,
    gathered: VecDeque<Tuple>,
    is_open: bool,
    stats: ParallelSeqScanStats,
}

impl<'a> ParallelSeqScanOperator<'a> {
    /// Creates a [`ParallelSeqScanOperator`] scanning `relation` across
    /// `num_workers` worker threads (clamped to at least `1`).
    pub fn new(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        num_workers: usize,
    ) -> Self {
        Self {
            access,
            relation,
            num_workers: num_workers.max(1),
            chunk_size: 1,
            decoder: Box::new(decode_row),
            filter: None,
            gathered: VecDeque::new(),
            is_open: false,
            stats: ParallelSeqScanStats::default(),
        }
    }

    /// Configures how many contiguous heap blocks each worker claims per
    /// atomic `fetch_add` (defaults to `1`).
    #[must_use]
    pub fn with_chunk_size(mut self, chunk_size: u32) -> Self {
        self.chunk_size = chunk_size.max(1);
        self
    }

    /// Pushes a filter predicate down into the parallel workers so filtering
    /// runs concurrently across threads before gathering results.
    #[must_use]
    pub fn with_filter<F>(mut self, predicate: F) -> Self
    where
        F: Fn(&[crate::agg::AggValue]) -> bool + Send + Sync + 'static,
    {
        self.filter = Some(Box::new(predicate));
        self
    }

    /// Overrides the raw-bytes-to-[`Tuple`] decoder.
    #[must_use]
    pub fn with_decoder<F>(mut self, decoder: F) -> Self
    where
        F: Fn(&[u8]) -> io::Result<Tuple> + Send + Sync + 'static,
    {
        self.decoder = Box::new(decoder);
        self
    }

    /// Returns execution statistics from the most recent scan.
    pub fn stats(&self) -> ParallelSeqScanStats {
        self.stats
    }
}

impl Operator for ParallelSeqScanOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        let state = self
            .access
            .parallel_seq_scan_state(self.relation, self.chunk_size)
            .map_err(|err| io::Error::other(err.to_string()))?;

        let total_blocks = state.total_blocks();
        let workers = self.num_workers.min(total_blocks.max(1) as usize);
        let tuples_scanned = AtomicUsize::new(0);

        let access = self.access;
        let relation = self.relation;
        let decoder = &self.decoder;
        let filter = &self.filter;
        let state_ref = &state;
        let scanned_ref = &tuples_scanned;

        let worker_results: Vec<io::Result<Vec<Tuple>>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(move || -> io::Result<Vec<Tuple>> {
                    let mut local = Vec::new();
                    while let Some((start, end)) = state_ref.claim_next_chunk() {
                        for blk in start..end {
                            let heap_tuples = access
                                .scan_block(relation, blk, None)
                                .map_err(|err| io::Error::other(err.to_string()))?;
                            scanned_ref.fetch_add(heap_tuples.len(), Ordering::Relaxed);
                            for ht in heap_tuples {
                                let tuple = decoder(&ht.data)?;
                                if filter.as_ref().is_none_or(|pred| pred(&tuple)) {
                                    local.push(tuple);
                                }
                            }
                        }
                    }
                    Ok(local)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| io::Error::other("parallel seq scan worker panicked"))?
                })
                .collect()
        });

        self.gathered.clear();
        for res in worker_results {
            for tuple in res? {
                self.gathered.push_back(tuple);
            }
        }

        self.stats = ParallelSeqScanStats {
            workers_used: workers,
            total_blocks,
            blocks_visited: state.blocks_claimed(),
            tuples_scanned: tuples_scanned.load(Ordering::Relaxed),
            tuples_returned: self.gathered.len(),
        };
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other(
                "ParallelSeqScanOperator::next called before open",
            ));
        }
        Ok(self.gathered.pop_front())
    }

    fn close(&mut self) -> io::Result<()> {
        self.is_open = false;
        self.gathered.clear();
        Ok(())
    }

    fn name(&self) -> &'static str {
        "ParallelSeqScan"
    }
}

/// PostgreSQL-style BRIN Data-Skipping Scan Volcano operator
/// (`Bitmap Index Scan` on [`BrinIndex`] + `Bitmap Heap Scan` with recheck).
///
/// Prunes non-matching block ranges via [`BrinIndex::bitmap_scan`] (`bringetbitmap`)
/// and only reads candidate heap pages via [`BitmapHeapScan`], rechecking each
/// decoded tuple against `recheck_filter`.
pub struct BrinScanOperator<'a> {
    access: &'a TableAccessMethod<'a>,
    relation: HeapRelation,
    index: &'a BrinIndex,
    predicate: BrinPredicate<'a>,
    decoder: RowDecoder,
    recheck_filter: Option<TuplePredicate>,
    scan: Option<BitmapHeapScan<'a>>,
    brin_stats: BrinScanStats,
    tuples_returned: usize,
}

impl<'a> BrinScanOperator<'a> {
    /// Creates a [`BrinScanOperator`] evaluating `predicate` against `index`.
    pub fn new(
        access: &'a TableAccessMethod<'a>,
        relation: HeapRelation,
        index: &'a BrinIndex,
        predicate: BrinPredicate<'a>,
    ) -> Self {
        Self {
            access,
            relation,
            index,
            predicate,
            decoder: Box::new(decode_row),
            recheck_filter: None,
            scan: None,
            brin_stats: BrinScanStats::default(),
            tuples_returned: 0,
        }
    }

    /// Attaches the exact tuple recheck predicate evaluated on tuples from
    /// non-skipped block ranges.
    #[must_use]
    pub fn with_recheck_filter<F>(mut self, predicate: F) -> Self
    where
        F: Fn(&[crate::agg::AggValue]) -> bool + 'static,
    {
        self.recheck_filter = Some(Box::new(predicate));
        self
    }

    /// Overrides the raw-bytes-to-[`Tuple`] decoder.
    #[must_use]
    pub fn with_decoder<F>(mut self, decoder: F) -> Self
    where
        F: Fn(&[u8]) -> io::Result<Tuple> + 'static,
    {
        self.decoder = Box::new(decoder);
        self
    }

    /// Returns BRIN zone-map pruning statistics (`ranges_skipped`,
    /// `blocks_skipped`, etc.).
    pub fn brin_stats(&self) -> BrinScanStats {
        self.brin_stats
    }

    /// Returns total tuples yielded after recheck filtering.
    pub fn tuples_returned(&self) -> usize {
        self.tuples_returned
    }
}

impl Operator for BrinScanOperator<'_> {
    fn open(&mut self) -> io::Result<()> {
        let (tbm, stats) = self.index.bitmap_scan(&self.predicate, DEFAULT_WORK_MEM);
        self.brin_stats = stats;
        self.tuples_returned = 0;
        self.scan = Some(self.access.bitmap_heap_scan(self.relation, &tbm));
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        let Some(scan) = self.scan.as_mut() else {
            return Err(io::Error::other(
                "BrinScanOperator::next called before open",
            ));
        };

        loop {
            let next_raw = scan
                .next_tuple()
                .map_err(|err| io::Error::other(err.to_string()))?;
            let Some(heap_tuple) = next_raw else {
                return Ok(None);
            };
            let decoded = (self.decoder)(&heap_tuple.data)?;
            if let Some(recheck) = &self.recheck_filter {
                if !recheck(&decoded) {
                    continue;
                }
            }
            self.tuples_returned += 1;
            return Ok(Some(decoded));
        }
    }

    fn close(&mut self) -> io::Result<()> {
        self.scan = None;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "BrinScan"
    }
}
