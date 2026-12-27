//! PostgreSQL-style `TIDBitmap` (`src/backend/nodes/tidbitmap.c`).
//!
//! Stores a set of heap tuple locations ([`ItemPointer`]s) collected from one
//! or more index scans, supporting:
//! - **Exact pages:** Per-page 2048-bit offset bitmaps (`[u64; 32]`) covering
//!   every possible 1-based [`OffsetNumber`] on an 8 KiB slotted page.
//! - **Lossy chunks:** When memory usage exceeds the configured `max_bytes`
//!   (`work_mem`), exact pages are automatically degraded (`lossify`) into
//!   compact per-chunk page bitmaps (`PAGES_PER_CHUNK = 256` pages per chunk),
//!   recording only that a heap page must be scanned in full with predicate
//!   recheck.
//! - **Bitmap set algebra:** [`TIDBitmap::union`] (`BitmapOr`) and
//!   [`TIDBitmap::intersect`] (`BitmapAnd`), preserving exactness whenever
//!   possible (intersecting an exact page with a lossy page keeps the exact
//!   offsets and sets `recheck = true`, matching PostgreSQL's `tbm_intersect`).
//! - **Physical block order iteration:** [`TIDBitmap::begin_iterate`] yields
//!   pages in strictly ascending [`BlockNumber`] order for sequential heap I/O
//!   and lookahead prefetching.

use disk_manager::{BlockNumber, ItemPointer, OffsetNumber};
use std::collections::BTreeMap;

/// Default memory budget (`work_mem`) for a [`TIDBitmap`]: 4 MiB.
pub const DEFAULT_WORK_MEM: usize = 4 * 1024 * 1024;

/// Number of `u64` words in an exact page's offset bitmap (`32 * 64 = 2048` bits).
///
/// An 8 KiB page with a 24-byte header and 4-byte line pointers can hold at
/// most `(8192 - 24) / 4 = 2042` line pointers, so 2048 bits covers every
/// possible 1-based [`OffsetNumber`] on a page.
pub const WORDS_PER_PAGE: usize = 32;

/// Maximum 1-based [`OffsetNumber`] representable in an exact page bitmap.
pub const MAX_OFFSETS_PER_PAGE: OffsetNumber = (WORDS_PER_PAGE * 64) as OffsetNumber;

/// Number of `u64` words in a lossy chunk bitmap (`4 * 64 = 256` pages per chunk).
pub const WORDS_PER_CHUNK: usize = 4;

/// Number of heap pages covered by a single lossy chunk (`PAGES_PER_CHUNK`).
pub const PAGES_PER_CHUNK: u32 = (WORDS_PER_CHUNK * 64) as u32;

/// Accounted memory size (in bytes) of one exact page entry in the bitmap.
pub const EXACT_PAGE_BYTES: usize = 288;

/// Accounted memory size (in bytes) of one lossy chunk entry in the bitmap.
pub const LOSSY_CHUNK_BYTES: usize = 48;

/// Per-page exact tuple bitmap (`PagetableEntry` in exact mode).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ExactPage {
    recheck: bool,
    words: [u64; WORDS_PER_PAGE],
}

impl ExactPage {
    fn new(recheck: bool) -> Self {
        Self {
            recheck,
            words: [0u64; WORDS_PER_PAGE],
        }
    }

    fn set_offset(&mut self, offset: OffsetNumber) {
        let bit = usize::from(offset - 1);
        self.words[bit / 64] |= 1u64 << (bit % 64);
    }

    fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    fn offsets(&self) -> Vec<OffsetNumber> {
        let mut out = Vec::new();
        for (word_idx, &word) in self.words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let offset = (word_idx * 64 + tz + 1) as OffsetNumber;
                out.push(offset);
                w &= w - 1;
            }
        }
        out
    }
}

/// Compact bitmap representing [`PAGES_PER_CHUNK`] consecutive lossy heap pages.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LossyChunk {
    words: [u64; WORDS_PER_CHUNK],
}

impl LossyChunk {
    fn new() -> Self {
        Self {
            words: [0u64; WORDS_PER_CHUNK],
        }
    }

    fn set_page(&mut self, page_in_chunk: u32) -> bool {
        let idx = (page_in_chunk / 64) as usize;
        let mask = 1u64 << (page_in_chunk % 64);
        let was_set = (self.words[idx] & mask) != 0;
        self.words[idx] |= mask;
        !was_set
    }

    fn clear_page(&mut self, page_in_chunk: u32) -> bool {
        let idx = (page_in_chunk / 64) as usize;
        let mask = 1u64 << (page_in_chunk % 64);
        let was_set = (self.words[idx] & mask) != 0;
        self.words[idx] &= !mask;
        was_set
    }

    fn contains_page(&self, page_in_chunk: u32) -> bool {
        let idx = (page_in_chunk / 64) as usize;
        let mask = 1u64 << (page_in_chunk % 64);
        (self.words[idx] & mask) != 0
    }

    fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    fn blocks(&self, chunk_no: u32) -> Vec<BlockNumber> {
        let base = chunk_no.saturating_mul(PAGES_PER_CHUNK);
        let mut out = Vec::new();
        for (word_idx, &word) in self.words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros();
                let bit = (word_idx as u32) * 64 + tz;
                out.push(base + bit);
                w &= w - 1;
            }
        }
        out
    }
}

/// One heap page yielded by [`TBMIterator`] during a Bitmap Heap Scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TBMIterateResult {
    /// Exact page: only the listed 1-based `offsets` (in ascending order) need
    /// to be fetched from `blockno`.
    Exact {
        /// Heap block number.
        blockno: BlockNumber,
        /// Whether index predicates must still be rechecked (e.g., hash index
        /// or intersected with a lossy bitmap).
        recheck: bool,
        /// Sorted 1-based line pointer offsets to inspect on this page.
        offsets: Vec<OffsetNumber>,
    },
    /// Lossy page: every live tuple on `blockno` must be inspected and
    /// rechecked against the index predicates.
    Lossy {
        /// Heap block number.
        blockno: BlockNumber,
    },
}

impl TBMIterateResult {
    /// Returns the heap [`BlockNumber`] for this entry.
    pub fn blockno(&self) -> BlockNumber {
        match self {
            Self::Exact { blockno, .. } | Self::Lossy { blockno } => *blockno,
        }
    }

    /// Returns `true` if this page was degraded to lossy mode.
    pub fn is_lossy(&self) -> bool {
        matches!(self, Self::Lossy { .. })
    }

    /// Returns `true` if tuples from this page require predicate recheck.
    pub fn needs_recheck(&self) -> bool {
        match self {
            Self::Exact { recheck, .. } => *recheck,
            Self::Lossy { .. } => true,
        }
    }
}

/// In-memory tuple-identifier bitmap mirroring PostgreSQL's `TIDBitmap`.
///
/// Maintains the invariant that any [`BlockNumber`] appears in **at most one**
/// of `exact_pages` or `lossy_chunks`.
#[derive(Debug, Clone)]
pub struct TIDBitmap {
    max_bytes: usize,
    exact_pages: BTreeMap<BlockNumber, ExactPage>,
    lossy_chunks: BTreeMap<u32, LossyChunk>,
    lossy_page_count: usize,
}

impl Default for TIDBitmap {
    fn default() -> Self {
        Self::new(DEFAULT_WORK_MEM)
    }
}

impl TIDBitmap {
    /// Creates an empty [`TIDBitmap`] with a `max_bytes` (`work_mem`) budget.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            exact_pages: BTreeMap::new(),
            lossy_chunks: BTreeMap::new(),
            lossy_page_count: 0,
        }
    }

    /// Returns the configured memory budget (`work_mem`) in bytes.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Returns the current accounted memory usage in bytes.
    pub fn memory_usage(&self) -> usize {
        self.exact_pages.len() * EXACT_PAGE_BYTES + self.lossy_chunks.len() * LOSSY_CHUNK_BYTES
    }

    /// Returns the number of pages currently tracked in exact mode.
    pub fn exact_page_count(&self) -> usize {
        self.exact_pages.len()
    }

    /// Returns the number of pages currently tracked in lossy mode.
    pub fn lossy_page_count(&self) -> usize {
        self.lossy_page_count
    }

    /// Returns the total number of distinct heap pages in the bitmap.
    pub fn total_page_count(&self) -> usize {
        self.exact_pages.len() + self.lossy_page_count
    }

    /// Returns `true` if no pages are recorded in this bitmap.
    pub fn is_empty(&self) -> bool {
        self.exact_pages.is_empty() && self.lossy_page_count == 0
    }

    /// Returns `true` if `blockno` is currently marked lossy.
    pub fn is_block_lossy(&self, blockno: BlockNumber) -> bool {
        let chunk_no = blockno / PAGES_PER_CHUNK;
        let bit = blockno % PAGES_PER_CHUNK;
        self.lossy_chunks
            .get(&chunk_no)
            .is_some_and(|chunk| chunk.contains_page(bit))
    }

    /// Adds a single [`ItemPointer`] to the bitmap.
    ///
    /// Set `recheck = true` when the originating index scan cannot guarantee an
    /// exact match (for example, a hash index that only stores 32-bit hash
    /// codes).
    pub fn add_tuple(&mut self, tid: ItemPointer, recheck: bool) {
        if tid.offset == 0 {
            return;
        }
        if tid.offset > MAX_OFFSETS_PER_PAGE {
            self.mark_block_lossy(tid.block);
            return;
        }
        if self.is_block_lossy(tid.block) {
            return;
        }

        let entry = self
            .exact_pages
            .entry(tid.block)
            .or_insert_with(|| ExactPage::new(recheck));
        entry.recheck |= recheck;
        entry.set_offset(tid.offset);

        self.maybe_lossify();
    }

    /// Adds a slice of [`ItemPointer`]s to the bitmap (`tbm_add_tuples`).
    pub fn add_tuples(&mut self, tids: &[ItemPointer], recheck: bool) {
        for &tid in tids {
            self.add_tuple(tid, recheck);
        }
    }

    /// Marks an entire heap block as lossy (`tbm_add_page` / lossy mode).
    pub fn add_page_lossy(&mut self, blockno: BlockNumber) {
        self.mark_block_lossy(blockno);
    }

    /// Combines `other` into `self` using bitwise OR (`tbm_union` / `BitmapOr`).
    ///
    /// - `Exact | Exact` -> `Exact` (union of offsets, `recheck = a || b`)
    /// - `Exact | Lossy` or `Lossy | Lossy` -> `Lossy`
    pub fn union(&mut self, other: &Self) {
        // 1. Merge all lossy pages from `other`.
        for (&chunk_no, other_chunk) in &other.lossy_chunks {
            for blockno in other_chunk.blocks(chunk_no) {
                self.mark_block_lossy(blockno);
            }
        }

        // 2. Merge all exact pages from `other`.
        for (&blockno, other_page) in &other.exact_pages {
            if self.is_block_lossy(blockno) {
                continue;
            }
            if let Some(self_page) = self.exact_pages.get_mut(&blockno) {
                self_page.recheck |= other_page.recheck;
                for (dst, &src) in self_page.words.iter_mut().zip(other_page.words.iter()) {
                    *dst |= src;
                }
            } else {
                self.exact_pages.insert(blockno, other_page.clone());
            }
        }

        self.maybe_lossify();
    }

    /// Intersects `self` with `other` using bitwise AND (`tbm_intersect` / `BitmapAnd`).
    ///
    /// - `Exact & Exact` -> `Exact` (intersection of offsets, `recheck = a || b`;
    ///   dropped if no offsets remain)
    /// - `Exact & Lossy` or `Lossy & Exact` -> `Exact` with `recheck = true`
    /// - `Lossy & Lossy` -> `Lossy`
    pub fn intersect(&mut self, other: &Self) {
        // 1. Filter/intersect existing exact pages in `self`.
        self.exact_pages.retain(|&blockno, self_page| {
            if other.is_block_lossy(blockno) {
                self_page.recheck = true;
                return true;
            }
            let Some(other_page) = other.exact_pages.get(&blockno) else {
                return false;
            };
            self_page.recheck |= other_page.recheck;
            for (dst, &src) in self_page.words.iter_mut().zip(other_page.words.iter()) {
                *dst &= src;
            }
            !self_page.is_empty()
        });

        // 2. Filter/intersect existing lossy pages in `self`.
        let mut promoted_exact: Vec<(BlockNumber, ExactPage)> = Vec::new();
        let mut cleared_lossy: Vec<BlockNumber> = Vec::new();

        for (&chunk_no, chunk) in &self.lossy_chunks {
            for blockno in chunk.blocks(chunk_no) {
                if other.is_block_lossy(blockno) {
                    // Both lossy -> stays lossy.
                } else if let Some(other_page) = other.exact_pages.get(&blockno) {
                    // Lossy & Exact -> promote to Exact with recheck = true.
                    let mut promoted = other_page.clone();
                    promoted.recheck = true;
                    promoted_exact.push((blockno, promoted));
                    cleared_lossy.push(blockno);
                } else {
                    // Not present in `other` -> drop.
                    cleared_lossy.push(blockno);
                }
            }
        }

        for blockno in cleared_lossy {
            self.clear_block_lossy(blockno);
        }
        for (blockno, page) in promoted_exact {
            self.exact_pages.insert(blockno, page);
        }

        self.maybe_lossify();
    }

    /// Creates an iterator yielding every page in the bitmap in strictly
    /// ascending physical [`BlockNumber`] order (`tbm_begin_iterate`).
    pub fn begin_iterate(&self) -> TBMIterator {
        let mut entries = Vec::with_capacity(self.total_page_count());

        let mut exact_iter = self.exact_pages.iter().peekable();
        let mut lossy_blocks = self.collect_lossy_blocks().into_iter().peekable();

        loop {
            match (exact_iter.peek(), lossy_blocks.peek()) {
                (Some(&(&e_blk, e_page)), Some(&l_blk)) => {
                    if e_blk < l_blk {
                        entries.push(TBMIterateResult::Exact {
                            blockno: e_blk,
                            recheck: e_page.recheck,
                            offsets: e_page.offsets(),
                        });
                        exact_iter.next();
                    } else {
                        entries.push(TBMIterateResult::Lossy { blockno: l_blk });
                        lossy_blocks.next();
                    }
                }
                (Some(&(&e_blk, e_page)), None) => {
                    entries.push(TBMIterateResult::Exact {
                        blockno: e_blk,
                        recheck: e_page.recheck,
                        offsets: e_page.offsets(),
                    });
                    exact_iter.next();
                }
                (None, Some(&l_blk)) => {
                    entries.push(TBMIterateResult::Lossy { blockno: l_blk });
                    lossy_blocks.next();
                }
                (None, None) => break,
            }
        }

        TBMIterator {
            entries: entries.into_iter(),
        }
    }

    fn collect_lossy_blocks(&self) -> Vec<BlockNumber> {
        let mut out = Vec::with_capacity(self.lossy_page_count);
        for (&chunk_no, chunk) in &self.lossy_chunks {
            out.extend(chunk.blocks(chunk_no));
        }
        out
    }

    fn mark_block_lossy(&mut self, blockno: BlockNumber) {
        self.exact_pages.remove(&blockno);
        let chunk_no = blockno / PAGES_PER_CHUNK;
        let bit = blockno % PAGES_PER_CHUNK;
        let chunk = self
            .lossy_chunks
            .entry(chunk_no)
            .or_insert_with(LossyChunk::new);
        if chunk.set_page(bit) {
            self.lossy_page_count += 1;
        }
    }

    fn clear_block_lossy(&mut self, blockno: BlockNumber) {
        let chunk_no = blockno / PAGES_PER_CHUNK;
        let bit = blockno % PAGES_PER_CHUNK;
        let mut remove_chunk = false;
        if let Some(chunk) = self.lossy_chunks.get_mut(&chunk_no) {
            if chunk.clear_page(bit) {
                self.lossy_page_count -= 1;
            }
            remove_chunk = chunk.is_empty();
        }
        if remove_chunk {
            self.lossy_chunks.remove(&chunk_no);
        }
    }

    /// Degrades exact pages into lossy chunks whenever memory usage exceeds
    /// `max_bytes`, targeting `max_bytes / 2` to avoid thrashing on every
    /// subsequent insert (mirrors PostgreSQL's `tbm_lossify`).
    fn maybe_lossify(&mut self) {
        if self.memory_usage() <= self.max_bytes {
            return;
        }
        let target = self.max_bytes / 2;
        while !self.exact_pages.is_empty() && self.memory_usage() > target {
            if let Some((blockno, _)) = self.exact_pages.pop_last() {
                self.mark_block_lossy(blockno);
            }
        }
    }
}

/// Ordered iterator over a [`TIDBitmap`] yielding [`TBMIterateResult`] entries
/// in strictly ascending [`BlockNumber`] order.
#[derive(Debug, Clone)]
pub struct TBMIterator {
    entries: std::vec::IntoIter<TBMIterateResult>,
}

impl TBMIterator {
    /// Returns the number of remaining pages to visit.
    pub fn remaining(&self) -> usize {
        self.entries.len()
    }
}

impl Iterator for TBMIterator {
    type Item = TBMIterateResult;

    fn next(&mut self) -> Option<Self::Item> {
        self.entries.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.entries.size_hint()
    }
}

impl ExactSizeIterator for TBMIterator {}
