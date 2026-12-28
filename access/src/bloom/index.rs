//! PostgreSQL-style on-disk Bloom Index Access Method (`contrib/bloom`).
//!
//! Built directly on top of [`BufferPoolManager`] and 8 KiB [`disk_manager::Page`]s:
//! - Supports multi-column equality queries on **any subset** of up to 32
//!   indexed columns without requiring a leading-column prefix.
//! - Stores a fixed-width bit signature alongside each heap [`ItemPointer`]
//!   on packed data pages, with a metapage `not_full_pages` cache for `O(1)`
//!   insertion free-space lookup.
//! - Always requires heap-tuple rechecking on lookup (`recheck = true`) to
//!   eliminate Bloom false positives.
//! - Supports bulk vacuum / deletion (`delete_tids`) mirroring `blbulkdelete`
//!   in `contrib/bloom/blvacuum.c`, compacting pages and recycling freed space
//!   back into the metapage's `not_full_pages` list.

use crate::bloom::page::{
    build_query_signature, build_tuple_signature, decode_metapage, encode_metapage, new_data_page,
    page_add_tuple, page_read_tuples, page_rewrite_tuples, page_scan_matching, read_opaque,
    BloomMetaData, BloomOptions, BloomPageError, BloomSignature, BloomTuple, BLOOM_DELETED,
    BLOOM_METAPAGE_BLKNO, BLOOM_META_MAX_NOT_FULL,
};
use buffer::{BufferError, BufferPoolManager, BufferTag};
use disk_manager::{ForkNumber, ItemPointer, RelFileLocator};
use std::collections::HashSet;
use std::fmt;

/// Errors returned by [`BloomIndex`] operations.
#[derive(Debug)]
pub enum BloomIndexError {
    /// Underlying buffer pool or disk I/O error.
    Buffer(BufferError),
    /// Page format, metapage, or option validation error.
    Page(BloomPageError),
}

impl fmt::Display for BloomIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(err) => write!(f, "bloom index buffer error: {err}"),
            Self::Page(err) => write!(f, "bloom index page error: {err}"),
        }
    }
}

impl std::error::Error for BloomIndexError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Buffer(err) => Some(err),
            Self::Page(err) => Some(err),
        }
    }
}

impl From<BufferError> for BloomIndexError {
    fn from(err: BufferError) -> Self {
        Self::Buffer(err)
    }
}

impl From<BloomPageError> for BloomIndexError {
    fn from(err: BloomPageError) -> Self {
        Self::Page(err)
    }
}

/// Statistics returned by [`BloomIndex::delete_tids`] (mirroring
/// `IndexBulkDeleteResult` from `blbulkdelete` / `blvacuumcleanup`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BloomVacuumStats {
    /// Number of data pages scanned.
    pub pages_scanned: u32,
    /// Number of tuples removed.
    pub tuples_removed: u64,
    /// Number of live tuples remaining in the index.
    pub tuples_remaining: u64,
    /// Number of data pages emptied and marked [`BLOOM_DELETED`].
    pub pages_deleted: u32,
}

/// On-disk PostgreSQL `contrib/bloom` index backed by [`BufferPoolManager`].
pub struct BloomIndex<'a> {
    bpm: &'a BufferPoolManager,
    locator: RelFileLocator,
}

impl<'a> BloomIndex<'a> {
    /// Creates and initializes a new on-disk Bloom index at `locator` with
    /// Block 0 as the metapage.
    pub fn create(
        bpm: &'a BufferPoolManager,
        locator: RelFileLocator,
        opts: BloomOptions,
    ) -> Result<Self, BloomIndexError> {
        opts.validate()?;

        let dm = bpm.disk_manager();
        if !dm.exists(locator, ForkNumber::Main) {
            dm.create_relation(locator, ForkNumber::Main)
                .map_err(BufferError::Io)?;
        }

        let meta = BloomMetaData {
            opts,
            total_pages: 0,
            num_tuples: 0,
            not_full_pages: Vec::new(),
        };

        let meta_page = encode_metapage(&meta);
        let (_, meta_buf) = bpm.extend_relation(locator, ForkNumber::Main, meta_page, None)?;
        bpm.unpin_buffer(meta_buf, true)?;

        Ok(Self { bpm, locator })
    }

    /// Opens an existing on-disk Bloom index at `locator` and validates its
    /// metapage.
    pub fn open(
        bpm: &'a BufferPoolManager,
        locator: RelFileLocator,
    ) -> Result<Self, BloomIndexError> {
        let index = Self { bpm, locator };
        let _ = index.read_meta()?;
        Ok(index)
    }

    /// Reads the current metapage snapshot (Block 0).
    pub fn read_meta(&self) -> Result<BloomMetaData, BloomIndexError> {
        let tag = BufferTag::new(self.locator, ForkNumber::Main, BLOOM_METAPAGE_BLKNO);
        let buf_id = self.bpm.read_buffer(tag)?;
        let res = {
            let guard = self.bpm.blocks().read(buf_id);
            decode_metapage(&guard)
        };
        self.bpm.unpin_buffer(buf_id, false)?;
        Ok(res?)
    }

    /// Computes the [`BloomSignature`] for a row's column values using this
    /// index's configured [`BloomOptions`].
    pub fn sign_tuple(&self, values: &[Option<&[u8]>]) -> Result<BloomSignature, BloomIndexError> {
        let meta = self.read_meta()?;
        Ok(build_tuple_signature(&meta.opts, values)?)
    }

    /// Computes the query [`BloomSignature`] for a list of `(col_idx, value)`
    /// equality predicates using this index's configured [`BloomOptions`].
    pub fn sign_query(
        &self,
        predicates: &[(usize, &[u8])],
    ) -> Result<BloomSignature, BloomIndexError> {
        let meta = self.read_meta()?;
        Ok(build_query_signature(&meta.opts, predicates)?)
    }

    /// Inserts a multi-column tuple `(values, ctid)` into the Bloom index
    /// (mirrors `blinsert` in `contrib/bloom/blinsert.c`).
    ///
    /// `values` must have length `meta.opts.num_cols`, where `None` denotes SQL
    /// `NULL` (sets no signature bits).
    pub fn insert(
        &self,
        values: &[Option<&[u8]>],
        ctid: ItemPointer,
    ) -> Result<(), BloomIndexError> {
        let mut meta = self.read_meta()?;
        let sign = build_tuple_signature(&meta.opts, values)?;
        let tuple = BloomTuple {
            heap_ptr: ctid,
            sign,
        };

        let max_tuples = meta.opts.max_tuples_per_page();
        let mut inserted = false;

        // Try cached non-full pages first (mirrors metapage->notFullPage).
        while let Some(&blkno) = meta.not_full_pages.first() {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, blkno);
            let buf_id = self.bpm.read_buffer(tag)?;
            let (did_insert, now_full) = {
                let mut guard = self.bpm.blocks().write(buf_id);
                let ok = page_add_tuple(&mut guard, &meta.opts, &tuple, blkno)?;
                let full = usize::from(read_opaque(&guard).maxoff) >= max_tuples;
                (ok, full)
            };
            self.bpm.unpin_buffer(buf_id, did_insert)?;

            if now_full || !did_insert {
                meta.not_full_pages.remove(0);
            }
            if did_insert {
                inserted = true;
                break;
            }
        }

        // No cached non-full page had space; extend the relation with a new data page.
        if !inserted {
            let mut page = new_data_page();
            let new_blk = meta.total_pages + 1;
            let ok = page_add_tuple(&mut page, &meta.opts, &tuple, new_blk)?;
            debug_assert!(ok, "freshly allocated bloom page must accept one tuple");
            let is_full = usize::from(read_opaque(&page).maxoff) >= max_tuples;

            let (actual_tag, buf_id) =
                self.bpm
                    .extend_relation(self.locator, ForkNumber::Main, page, None)?;
            self.bpm.unpin_buffer(buf_id, true)?;

            let actual_blk = actual_tag.block_num;
            meta.total_pages = actual_blk;
            if !is_full && meta.not_full_pages.len() < BLOOM_META_MAX_NOT_FULL {
                meta.not_full_pages.push(actual_blk);
            }
        }

        meta.num_tuples += 1;
        self.write_meta(&meta)?;
        Ok(())
    }

    /// Scans the Bloom index for all candidate heap [`ItemPointer`]s matching
    /// every `(col_idx, value)` equality predicate (mirrors `blgetbitmap` in
    /// `contrib/bloom/blscan.c`).
    ///
    /// **Important:** Because Bloom signatures are lossy, callers must recheck
    /// the returned heap tuples against the original equality predicates.
    pub fn search(
        &self,
        predicates: &[(usize, &[u8])],
    ) -> Result<Vec<ItemPointer>, BloomIndexError> {
        let meta = self.read_meta()?;
        let query_sig = build_query_signature(&meta.opts, predicates)?;
        let mut results = Vec::new();

        for blkno in 1..=meta.total_pages {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, blkno);
            let buf_id = self.bpm.read_buffer(tag)?;
            let res = {
                let guard = self.bpm.blocks().read(buf_id);
                page_scan_matching(&guard, &meta.opts, &query_sig, blkno, &mut results)
            };
            self.bpm.unpin_buffer(buf_id, false)?;
            res?;
        }

        Ok(results)
    }

    /// Bulk-deletes all index entries pointing to any [`ItemPointer`] in
    /// `dead_tids`, compacting modified pages and refreshing the metapage's
    /// `not_full_pages` cache (mirrors `blbulkdelete` in
    /// `contrib/bloom/blvacuum.c`).
    pub fn delete_tids(
        &self,
        dead_tids: &HashSet<ItemPointer>,
    ) -> Result<BloomVacuumStats, BloomIndexError> {
        let mut meta = self.read_meta()?;
        let max_tuples = meta.opts.max_tuples_per_page();
        let mut stats = BloomVacuumStats::default();
        let mut new_not_full = Vec::new();

        for blkno in 1..=meta.total_pages {
            stats.pages_scanned += 1;
            let tag = BufferTag::new(self.locator, ForkNumber::Main, blkno);
            let buf_id = self.bpm.read_buffer(tag)?;

            let mut dirty = false;
            let (live_count, was_deleted) = {
                let mut guard = self.bpm.blocks().write(buf_id);
                let opaque = read_opaque(&guard);
                if (opaque.flags & BLOOM_DELETED) != 0 {
                    (0usize, true)
                } else {
                    let tuples = page_read_tuples(&guard, &meta.opts, blkno)?;
                    let before = tuples.len();
                    let live: Vec<BloomTuple> = tuples
                        .into_iter()
                        .filter(|t| !dead_tids.contains(&t.heap_ptr))
                        .collect();
                    let after = live.len();

                    if after < before {
                        stats.tuples_removed += (before - after) as u64;
                        **guard = page_rewrite_tuples(&meta.opts, &live);
                        dirty = true;
                        if after == 0 {
                            stats.pages_deleted += 1;
                        }
                    }
                    (after, after == 0)
                }
            };

            self.bpm.unpin_buffer(buf_id, dirty)?;
            stats.tuples_remaining += live_count as u64;

            // Both deleted (now empty) pages and partially full pages can
            // accept future inserts.
            if (was_deleted || live_count < max_tuples)
                && new_not_full.len() < BLOOM_META_MAX_NOT_FULL
            {
                new_not_full.push(blkno);
            }
        }

        meta.num_tuples = stats.tuples_remaining;
        meta.not_full_pages = new_not_full;
        self.write_meta(&meta)?;

        Ok(stats)
    }

    fn write_meta(&self, meta: &BloomMetaData) -> Result<(), BloomIndexError> {
        let tag = BufferTag::new(self.locator, ForkNumber::Main, BLOOM_METAPAGE_BLKNO);
        let buf_id = self.bpm.read_buffer(tag)?;
        {
            let mut guard = self.bpm.blocks().write(buf_id);
            **guard = encode_metapage(meta);
        }
        self.bpm.unpin_buffer(buf_id, true)?;
        Ok(())
    }
}
