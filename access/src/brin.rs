//! PostgreSQL-style BRIN (Block Range Index / Zone Maps)
//! (`src/backend/access/brin/brin.c`, `brin_minmax.c`).
//!
//! Divides a heap relation into contiguous ranges of `pages_per_range` blocks
//! (PostgreSQL default: `128`) and records a compact `min`/`max` + nullability
//! summary for each range. At query time, ranges whose `[min, max]` interval
//! cannot satisfy the query predicate are skipped completely — producing a
//! lossy [`TIDBitmap`] (`bringetbitmap`) containing only candidate block ranges
//! for [`crate::BitmapHeapScan`] to visit and recheck.

use crate::bitmap::TIDBitmap;
use crate::{HeapRelation, TableAccessMethod};
use buffer::BufferError;
use disk_manager::BlockNumber;

/// PostgreSQL's default `pages_per_range` storage parameter for BRIN indexes.
pub const DEFAULT_BRIN_PAGES_PER_RANGE: u32 = 128;

/// Zone-map predicate evaluated against [`BrinRangeSummary`] intervals.
///
/// Key slices are compared lexicographically (unsigned byte order), matching
/// order-preserving normalized keys (e.g., `normalize_single_key`,
/// `normalize_join_key`, big-endian unsigned integers, or UTF-8 text).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrinPredicate<'a> {
    /// `col = key`
    Eq(&'a [u8]),
    /// `col < key`
    Lt(&'a [u8]),
    /// `col <= key`
    Le(&'a [u8]),
    /// `col > key`
    Gt(&'a [u8]),
    /// `col >= key`
    Ge(&'a [u8]),
    /// `col BETWEEN low AND high` (inclusive on both ends).
    Between {
        /// Inclusive lower bound.
        low: &'a [u8],
        /// Inclusive upper bound.
        high: &'a [u8],
    },
    /// `col IS NULL`
    IsNull,
    /// `col IS NOT NULL`
    IsNotNull,
}

/// Min/Max and nullability summary for a single contiguous heap block range
/// `[start_block, end_block)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrinRangeSummary {
    /// First heap block in this range (inclusive).
    pub start_block: BlockNumber,
    /// End heap block in this range (exclusive).
    pub end_block: BlockNumber,
    /// Minimum non-NULL key observed in this range.
    pub min_key: Option<Vec<u8>>,
    /// Maximum non-NULL key observed in this range.
    pub max_key: Option<Vec<u8>>,
    /// Whether at least one `NULL` key was observed in this range.
    pub has_nulls: bool,
    /// Whether every tuple in this range had a `NULL` key (no non-NULL values).
    pub all_nulls: bool,
    /// Number of tuples summarized in this range.
    pub tuple_count: u64,
}

impl BrinRangeSummary {
    fn new(start_block: BlockNumber, end_block: BlockNumber) -> Self {
        Self {
            start_block,
            end_block,
            min_key: None,
            max_key: None,
            has_nulls: false,
            all_nulls: true,
            tuple_count: 0,
        }
    }

    /// Incorporates a tuple key (`None` = SQL `NULL`) into this range summary.
    pub fn update(&mut self, key: Option<&[u8]>) {
        self.tuple_count += 1;
        match key {
            None => {
                self.has_nulls = true;
            }
            Some(bytes) => {
                self.all_nulls = false;
                if self.min_key.as_deref().is_none_or(|cur| bytes < cur) {
                    self.min_key = Some(bytes.to_vec());
                }
                if self.max_key.as_deref().is_none_or(|cur| bytes > cur) {
                    self.max_key = Some(bytes.to_vec());
                }
            }
        }
    }

    /// Returns `true` if this block range *may* contain tuples satisfying `pred`.
    /// Returning `false` guarantees zero tuples in `[start_block, end_block)`
    /// can match, allowing the entire range to be skipped.
    pub fn matches(&self, pred: &BrinPredicate<'_>) -> bool {
        if self.tuple_count == 0 {
            return false;
        }
        match pred {
            BrinPredicate::IsNull => self.has_nulls,
            BrinPredicate::IsNotNull => !self.all_nulls,
            BrinPredicate::Eq(target) => match (self.min_key.as_deref(), self.max_key.as_deref()) {
                (Some(min), Some(max)) => *target >= min && *target <= max,
                _ => false,
            },
            BrinPredicate::Lt(bound) => self.min_key.as_deref().is_some_and(|min| min < *bound),
            BrinPredicate::Le(bound) => self.min_key.as_deref().is_some_and(|min| min <= *bound),
            BrinPredicate::Gt(bound) => self.max_key.as_deref().is_some_and(|max| max > *bound),
            BrinPredicate::Ge(bound) => self.max_key.as_deref().is_some_and(|max| max >= *bound),
            BrinPredicate::Between { low, high } => {
                if low > high {
                    return false;
                }
                match (self.min_key.as_deref(), self.max_key.as_deref()) {
                    (Some(min), Some(max)) => max >= *low && min <= *high,
                    _ => false,
                }
            }
        }
    }
}

/// Execution telemetry for a BRIN index scan (`bringetbitmap`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BrinScanStats {
    /// Total number of block ranges stored in the BRIN index.
    pub ranges_total: usize,
    /// Number of block ranges whose summary matched the predicate.
    pub ranges_matched: usize,
    /// Number of block ranges skipped completely (data skipping).
    pub ranges_skipped: usize,
    /// Number of heap blocks added to the candidate [`TIDBitmap`].
    pub blocks_matched: usize,
    /// Number of heap blocks skipped without any heap I/O.
    pub blocks_skipped: usize,
}

/// PostgreSQL-style BRIN (Block Range Index) storing per-range `min`/`max`
/// zone maps over a [`HeapRelation`].
#[derive(Debug, Clone)]
pub struct BrinIndex {
    pages_per_range: u32,
    nblocks: u32,
    ranges: Vec<BrinRangeSummary>,
}

impl BrinIndex {
    /// Creates an empty [`BrinIndex`] with the given `pages_per_range`
    /// (clamped to at least `1`).
    pub fn new(pages_per_range: u32) -> Self {
        Self {
            pages_per_range: pages_per_range.max(1),
            nblocks: 0,
            ranges: Vec::new(),
        }
    }

    /// Builds a [`BrinIndex`] by scanning `relation` once and summarizing each
    /// contiguous range of `pages_per_range` heap blocks.
    ///
    /// `key_extractor` maps raw heap tuple bytes to `Option<Vec<u8>>` (`None`
    /// for SQL `NULL`).
    pub fn build_from_heap<F>(
        access: &TableAccessMethod<'_>,
        relation: HeapRelation,
        pages_per_range: u32,
        mut key_extractor: F,
    ) -> Result<Self, BufferError>
    where
        F: FnMut(&[u8]) -> Option<Vec<u8>>,
    {
        let mut scan = access.seq_scan(relation)?.with_bulkread_strategy();
        let nblocks = scan.stats().total_blocks;
        let ppr = pages_per_range.max(1);
        let num_ranges = nblocks.div_ceil(ppr) as usize;

        let mut ranges = Vec::with_capacity(num_ranges);
        for r in 0..num_ranges {
            let start = (r as u32) * ppr;
            let end = (start + ppr).min(nblocks);
            ranges.push(BrinRangeSummary::new(start, end));
        }

        while let Some(tuple) = scan.next_tuple()? {
            let range_idx = (tuple.ctid.block / ppr) as usize;
            if let Some(summary) = ranges.get_mut(range_idx) {
                let key = key_extractor(&tuple.data);
                summary.update(key.as_deref());
            }
        }

        Ok(Self {
            pages_per_range: ppr,
            nblocks,
            ranges,
        })
    }

    /// Incrementally updates the range summary for `block` upon inserting a
    /// tuple with `key` (`None` = SQL `NULL`), extending range metadata if
    /// `block >= nblocks`.
    pub fn insert(&mut self, block: BlockNumber, key: Option<&[u8]>) {
        if block >= self.nblocks {
            self.nblocks = block + 1;
        }
        let range_idx = (block / self.pages_per_range) as usize;
        while self.ranges.len() <= range_idx {
            let r = self.ranges.len() as u32;
            let start = r * self.pages_per_range;
            let end = (start + self.pages_per_range).min(self.nblocks);
            self.ranges.push(BrinRangeSummary::new(start, end));
        }
        let summary = &mut self.ranges[range_idx];
        if block + 1 > summary.end_block {
            summary.end_block = block + 1;
        }
        summary.update(key);
    }

    /// Returns the configured `pages_per_range`.
    pub fn pages_per_range(&self) -> u32 {
        self.pages_per_range
    }

    /// Returns all per-range summaries.
    pub fn ranges(&self) -> &[BrinRangeSummary] {
        &self.ranges
    }

    /// Evaluates `pred` against every block range summary and returns a lossy
    /// [`TIDBitmap`] containing only candidate blocks (`bringetbitmap`), along
    /// with data-skipping telemetry.
    pub fn bitmap_scan(
        &self,
        pred: &BrinPredicate<'_>,
        work_mem: usize,
    ) -> (TIDBitmap, BrinScanStats) {
        let mut tbm = TIDBitmap::new(work_mem);
        let mut stats = BrinScanStats {
            ranges_total: self.ranges.len(),
            ..BrinScanStats::default()
        };

        for summary in &self.ranges {
            let range_blocks = (summary.end_block.saturating_sub(summary.start_block)) as usize;
            if summary.matches(pred) {
                stats.ranges_matched += 1;
                stats.blocks_matched += range_blocks;
                for blk in summary.start_block..summary.end_block {
                    tbm.add_page_lossy(blk);
                }
            } else {
                stats.ranges_skipped += 1;
                stats.blocks_skipped += range_blocks;
            }
        }

        (tbm, stats)
    }
}
