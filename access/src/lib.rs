//! Access methods (heap scans, index lookups, tuple mutations, hash tables).
//!
//! Translates logical table and index operations into page-level requests
//! against the [`buffer`] crate.

pub mod bitmap;
pub mod bloom;
pub mod btree;
pub mod hash;

use buffer::{AsyncIoEngine, BufferPoolManager};
use disk_manager::RelFileLocator;

pub use bitmap::{
    bitmap_index_scan_bloom_eq, bitmap_index_scan_btree_eq, bitmap_index_scan_btree_range,
    bitmap_index_scan_hash_eq, BitmapHeapScan, BitmapHeapTuple, BitmapScanError, BitmapScanStats,
    TBMIterateResult, TBMIterator, TIDBitmap, DEFAULT_WORK_MEM, EXACT_PAGE_BYTES,
    LOSSY_CHUNK_BYTES, MAX_OFFSETS_PER_PAGE, PAGES_PER_CHUNK,
};
pub use bloom::{
    hash_bytes_extended, optimal_k_hash_funcs, BloomFilter, BloomFilterError, BloomIndex,
    BloomIndexError, BloomMetaData, BloomOptions, BloomPageError, BloomPageOpaque, BloomSignature,
    BloomTuple, BloomVacuumStats,
};
pub use btree::{BTPageOpaque, BTreeError, BTreeIndex, BTreeMetaData, CompositeKey};
pub use hash::{
    DsHash, DynaHash, HashIndex, HashIndexError, HashJoinStats, HashMetaData, HashPageOpaque,
    HybridHashJoin, JoinMatch, SimpleHash,
};

/// Descriptor for a heap relation accessed via sequential or TID scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapRelation {
    /// Physical locator for the relation on disk.
    pub locator: RelFileLocator,
}

/// Entry point for table access operations backed by a [`BufferPoolManager`].
pub struct TableAccessMethod<'a> {
    buffer_pool: &'a BufferPoolManager,
}

impl<'a> TableAccessMethod<'a> {
    /// Creates a new table access method handle bound to `buffer_pool`.
    pub fn new(buffer_pool: &'a BufferPoolManager) -> Self {
        Self { buffer_pool }
    }

    /// Starts a synchronous [`BitmapHeapScan`] over `relation` driven by `bitmap`.
    pub fn bitmap_heap_scan(
        &self,
        relation: HeapRelation,
        bitmap: &TIDBitmap,
    ) -> BitmapHeapScan<'a> {
        BitmapHeapScan::new(self.buffer_pool, relation, bitmap)
    }

    /// Starts a [`BitmapHeapScan`] over `relation` with asynchronous lookahead
    /// prefetching via [`buffer::ReadStream`] and `engine`.
    pub fn bitmap_heap_scan_with_prefetch(
        &self,
        relation: HeapRelation,
        bitmap: &TIDBitmap,
        engine: &'a AsyncIoEngine,
        lookahead: usize,
    ) -> BitmapHeapScan<'a> {
        BitmapHeapScan::with_prefetch(self.buffer_pool, relation, bitmap, engine, lookahead)
    }
}
