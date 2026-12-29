//! PostgreSQL-style Bitmap Heap Scan (`src/backend/executor/nodeBitmapHeapscan.c`)
//! and Bitmap Index Scan helpers.
//!
//! Executes the second phase of a bitmap scan:
//! 1. Iterates pages from a [`TIDBitmap`] in strictly ascending physical
//!    [`BlockNumber`] order, visiting each heap block at most once.
//! 2. Fetches heap pages either synchronously through [`BufferPoolManager`] or
//!    asynchronously with lookahead prefetching via [`ReadStream`] and
//!    [`AsyncIoEngine`].
//! 3. For **Exact** pages, inspects only the listed line pointers (following
//!    HOT `Redirect` pointers if present and skipping `Dead`/`Unused` slots).
//!    For **Lossy** pages, scans all live (`Normal`) tuples on the page and
//!    marks them for predicate recheck.
//! 4. Supports Volcano-style pull iteration (`next_tuple` / `next_tuple_filtered`)
//!    with optional [`BufferAccessStrategy`] ring buffers and execution stats.

use crate::bitmap::tidbitmap::{TBMIterateResult, TIDBitmap};
use crate::bloom::{BloomIndex, BloomIndexError};
use crate::btree::{BTreeError, BTreeIndex};
use crate::hash::{HashIndex, HashIndexError};
use crate::HeapRelation;
use buffer::{
    AsyncIoEngine, BufferAccessStrategy, BufferError, BufferPoolManager, BufferTag, ReadStream,
};
use disk_manager::{BlockNumber, ForkNumber, ItemFlags, ItemPointer, OffsetNumber, Page, BLCKSZ};
use std::collections::VecDeque;
use std::fmt;

/// Maximum HOT redirect hops followed on a single page before aborting to
/// prevent infinite loops on corrupt pages.
const MAX_REDIRECT_HOPS: usize = 16;

/// Errors returned by [`BitmapHeapScan`] operations.
#[derive(Debug)]
pub enum BitmapScanError {
    /// Underlying buffer pool or disk I/O error.
    Buffer(BufferError),
}

impl fmt::Display for BitmapScanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(err) => write!(f, "bitmap heap scan buffer error: {err}"),
        }
    }
}

impl std::error::Error for BitmapScanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Buffer(err) => Some(err),
        }
    }
}

impl From<BufferError> for BitmapScanError {
    fn from(err: BufferError) -> Self {
        Self::Buffer(err)
    }
}

/// A single live heap tuple yielded by [`BitmapHeapScan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitmapHeapTuple {
    /// Physical tuple address (`(block, offset)`).
    pub ctid: ItemPointer,
    /// Raw serialized tuple bytes copied from the slotted heap [`Page`].
    pub data: Vec<u8>,
    /// Whether the caller/executor must recheck index predicates against this
    /// tuple (always `true` for lossy pages and hash-index-derived pages).
    pub recheck: bool,
}

/// Execution counters collected during a [`BitmapHeapScan`], mirroring
/// PostgreSQL's `EXPLAIN (ANALYZE)` `Heap Blocks: exact=N lossy=M` output.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BitmapScanStats {
    /// Number of heap pages visited in exact mode.
    pub exact_blocks_visited: usize,
    /// Number of heap pages visited in lossy mode.
    pub lossy_blocks_visited: usize,
    /// Total tuples returned to the caller.
    pub tuples_returned: usize,
    /// Number of candidate tuples evaluated against a recheck predicate.
    pub tuples_rechecked: usize,
    /// Number of candidate tuples eliminated by the recheck predicate.
    pub tuples_filtered_by_recheck: usize,
    /// Number of heap pages prefetched via [`ReadStream`] (0 in sync mode).
    pub prefetched_blocks: usize,
    /// Number of lookahead blocks already present in `BufTable` (0 in sync mode).
    pub cache_hits: usize,
}

enum PageSource<'a> {
    Sync,
    Prefetch(ReadStream<'a, std::vec::IntoIter<BlockNumber>>),
}

/// Volcano-style Bitmap Heap Scan operator over a [`HeapRelation`].
pub struct BitmapHeapScan<'a> {
    bpm: &'a BufferPoolManager,
    relation: HeapRelation,
    pages: VecDeque<TBMIterateResult>,
    page_tuples: VecDeque<BitmapHeapTuple>,
    source: PageSource<'a>,
    strategy: Option<BufferAccessStrategy>,
    stats: BitmapScanStats,
}

impl<'a> BitmapHeapScan<'a> {
    /// Starts a synchronous Bitmap Heap Scan driven by `bitmap`.
    ///
    /// Heap pages are fetched in strictly ascending [`BlockNumber`] order via
    /// [`BufferPoolManager::read_buffer_with_strategy`].
    pub fn new(bpm: &'a BufferPoolManager, relation: HeapRelation, bitmap: &TIDBitmap) -> Self {
        let pages: VecDeque<TBMIterateResult> = bitmap.begin_iterate().collect();
        Self {
            bpm,
            relation,
            pages,
            page_tuples: VecDeque::new(),
            source: PageSource::Sync,
            strategy: None,
            stats: BitmapScanStats::default(),
        }
    }

    /// Starts a Bitmap Heap Scan with asynchronous lookahead prefetching backed
    /// by [`ReadStream`] and [`AsyncIoEngine`] (mirroring PostgreSQL's
    /// `effective_io_concurrency` / `ReadStream` integration).
    pub fn with_prefetch(
        bpm: &'a BufferPoolManager,
        relation: HeapRelation,
        bitmap: &TIDBitmap,
        engine: &'a AsyncIoEngine,
        lookahead: usize,
    ) -> Self {
        let pages: VecDeque<TBMIterateResult> = bitmap.begin_iterate().collect();
        let blocks: Vec<BlockNumber> = pages.iter().map(TBMIterateResult::blockno).collect();
        let stream = ReadStream::new(
            relation.locator,
            ForkNumber::Main,
            blocks.into_iter(),
            engine,
            lookahead,
        );
        Self {
            bpm,
            relation,
            pages,
            page_tuples: VecDeque::new(),
            source: PageSource::Prefetch(stream),
            strategy: None,
            stats: BitmapScanStats::default(),
        }
    }

    /// Attaches a [`BufferAccessStrategy`] ring buffer (e.g., `BulkRead`) to
    /// prevent large bitmap scans from polluting the shared buffer pool.
    #[must_use]
    pub fn with_strategy(mut self, strategy: BufferAccessStrategy) -> Self {
        self.strategy = Some(strategy);
        self
    }

    /// Returns a snapshot of the scan's execution statistics so far.
    pub fn stats(&self) -> BitmapScanStats {
        let mut s = self.stats;
        if let PageSource::Prefetch(ref stream) = self.source {
            s.prefetched_blocks = stream.prefetched_count();
            s.cache_hits = stream.cache_hit_count();
        }
        s
    }

    /// Pulls the next live heap tuple in physical `(block, offset)` order.
    ///
    /// Tuples from lossy pages or exact pages marked `recheck = true` are
    /// returned with [`BitmapHeapTuple::recheck`] set to `true`.
    pub fn next_tuple(&mut self) -> Result<Option<BitmapHeapTuple>, BitmapScanError> {
        loop {
            if let Some(tuple) = self.page_tuples.pop_front() {
                self.stats.tuples_returned += 1;
                return Ok(Some(tuple));
            }
            if !self.load_next_page()? {
                return Ok(None);
            }
        }
    }

    /// Pulls the next live heap tuple, evaluating `recheck_pred(ctid, data)`
    /// **only** when the tuple's `recheck` flag is `true` (lossy page or
    /// lossy index scan).
    ///
    /// Exact non-recheck tuples bypass `recheck_pred` completely, matching
    /// PostgreSQL's `BitmapHeapNext` recheck path.
    pub fn next_tuple_filtered<F>(
        &mut self,
        mut recheck_pred: F,
    ) -> Result<Option<BitmapHeapTuple>, BitmapScanError>
    where
        F: FnMut(ItemPointer, &[u8]) -> bool,
    {
        loop {
            if let Some(tuple) = self.page_tuples.pop_front() {
                if tuple.recheck {
                    self.stats.tuples_rechecked += 1;
                    if !recheck_pred(tuple.ctid, &tuple.data) {
                        self.stats.tuples_filtered_by_recheck += 1;
                        continue;
                    }
                }
                self.stats.tuples_returned += 1;
                return Ok(Some(tuple));
            }
            if !self.load_next_page()? {
                return Ok(None);
            }
        }
    }

    /// Drains the scan and returns all live tuples in physical `(block, offset)` order.
    pub fn collect_all(&mut self) -> Result<Vec<BitmapHeapTuple>, BitmapScanError> {
        let mut out = Vec::new();
        while let Some(tuple) = self.next_tuple()? {
            out.push(tuple);
        }
        Ok(out)
    }

    /// Drains the scan, applying `recheck_pred` to any tuple requiring recheck.
    pub fn collect_filtered<F>(
        &mut self,
        mut recheck_pred: F,
    ) -> Result<Vec<BitmapHeapTuple>, BitmapScanError>
    where
        F: FnMut(ItemPointer, &[u8]) -> bool,
    {
        let mut out = Vec::new();
        while let Some(tuple) = self.next_tuple_filtered(&mut recheck_pred)? {
            out.push(tuple);
        }
        Ok(out)
    }

    /// Pins the next bitmap page, extracts its matching live tuples into
    /// `self.page_tuples`, and immediately unpins the buffer frame.
    fn load_next_page(&mut self) -> Result<bool, BitmapScanError> {
        let Some(entry) = self.pages.pop_front() else {
            return Ok(false);
        };

        let blockno = entry.blockno();
        let buf_id = match &mut self.source {
            PageSource::Sync => {
                let tag = BufferTag::new(self.relation.locator, ForkNumber::Main, blockno);
                self.bpm
                    .read_buffer_with_strategy(tag, self.strategy.as_mut())?
            }
            PageSource::Prefetch(stream) => {
                let Some((_, buf_id)) = stream.next_buffer(self.bpm, self.strategy.as_mut())?
                else {
                    return Ok(false);
                };
                buf_id
            }
        };

        {
            let guard = self.bpm.blocks().read(buf_id);
            match entry {
                TBMIterateResult::Exact {
                    blockno,
                    recheck,
                    offsets,
                } => {
                    self.stats.exact_blocks_visited += 1;
                    for offset in offsets {
                        if let Some((resolved_offset, bytes)) = resolve_item_bytes(&guard, offset) {
                            self.page_tuples.push_back(BitmapHeapTuple {
                                ctid: ItemPointer {
                                    block: blockno,
                                    offset: resolved_offset,
                                },
                                data: bytes.to_vec(),
                                recheck,
                            });
                        }
                    }
                }
                TBMIterateResult::Lossy { blockno } => {
                    self.stats.lossy_blocks_visited += 1;
                    for (offset, bytes) in guard.items() {
                        self.page_tuples.push_back(BitmapHeapTuple {
                            ctid: ItemPointer {
                                block: blockno,
                                offset,
                            },
                            data: bytes.to_vec(),
                            recheck: true,
                        });
                    }
                }
            }
        }

        self.bpm.unpin_buffer(buf_id, false)?;
        Ok(true)
    }
}

/// Resolves a 1-based `offset` on `page`, following any HOT `ItemFlags::Redirect`
/// chain up to [`MAX_REDIRECT_HOPS`]. Returns `None` for `Dead`, `Unused`, or
/// out-of-range offsets.
pub(crate) fn resolve_item_bytes(
    page: &Page,
    mut offset: OffsetNumber,
) -> Option<(OffsetNumber, &[u8])> {
    for _ in 0..MAX_REDIRECT_HOPS {
        let id = page.item_id(offset)?;
        match id.lp_flags {
            ItemFlags::Normal => {
                let start = usize::from(id.lp_off);
                let end = start + usize::from(id.lp_len);
                if end > BLCKSZ {
                    return None;
                }
                return Some((offset, &page.as_bytes()[start..end]));
            }
            ItemFlags::Redirect => {
                offset = id.lp_off;
            }
            ItemFlags::Unused | ItemFlags::Dead => return None,
        }
    }
    None
}

/// Executes a Bitmap Index Scan for exact equality against a [`BTreeIndex`],
/// inserting all matching [`ItemPointer`]s into `bitmap` with `recheck = false`.
///
/// Returns the number of TIDs added to `bitmap`.
pub fn bitmap_index_scan_btree_eq(
    index: &BTreeIndex<'_>,
    key: &[u8],
    bitmap: &mut TIDBitmap,
) -> Result<usize, BTreeError> {
    let tids = index.search(key)?;
    let count = tids.len();
    bitmap.add_tuples(&tids, false);
    Ok(count)
}

/// Executes a Bitmap Index Scan for an inclusive range `[start, end]` against
/// a [`BTreeIndex`], inserting all matching [`ItemPointer`]s into `bitmap`
/// with `recheck = false`.
///
/// Returns the number of TIDs added to `bitmap`.
pub fn bitmap_index_scan_btree_range(
    index: &BTreeIndex<'_>,
    start: Option<&[u8]>,
    end: Option<&[u8]>,
    bitmap: &mut TIDBitmap,
) -> Result<usize, BTreeError> {
    let entries = index.range_scan(start, end)?;
    let count = entries.len();
    for (_, ctid) in entries {
        bitmap.add_tuple(ctid, false);
    }
    Ok(count)
}

/// Executes a Bitmap Index Scan for equality against a [`HashIndex`], inserting
/// all candidate [`ItemPointer`]s into `bitmap` with **`recheck = true`**
/// (because PostgreSQL hash indexes store only 32-bit hash codes and require
/// heap-tuple rechecking to resolve hash collisions).
///
/// Returns the number of candidate TIDs added to `bitmap`.
pub fn bitmap_index_scan_hash_eq(
    index: &HashIndex<'_>,
    key: &[u8],
    bitmap: &mut TIDBitmap,
) -> Result<usize, HashIndexError> {
    let tids = index.search(key)?;
    let count = tids.len();
    bitmap.add_tuples(&tids, true);
    Ok(count)
}

/// Executes a Bitmap Index Scan for multi-column equality predicates against a
/// [`BloomIndex`], inserting all candidate [`ItemPointer`]s into `bitmap` with
/// **`recheck = true`** (because Bloom signatures can produce false positives
/// and always require heap-tuple rechecking).
///
/// Returns the number of candidate TIDs added to `bitmap`.
pub fn bitmap_index_scan_bloom_eq(
    index: &BloomIndex<'_>,
    predicates: &[(usize, &[u8])],
    bitmap: &mut TIDBitmap,
) -> Result<usize, BloomIndexError> {
    let tids = index.search(predicates)?;
    let count = tids.len();
    bitmap.add_tuples(&tids, true);
    Ok(count)
}
