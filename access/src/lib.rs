//! Access methods (heap scans, index lookups, tuple mutations, hash tables).
//!
//! Translates logical table and index operations into page-level requests
//! against the [`buffer`] crate.

pub mod bitmap;
pub mod bloom;
pub mod brin;
pub mod btree;
pub mod cluster;
pub mod hash;
pub mod seqscan;

use buffer::{AsyncIoEngine, BufferAccessStrategy, BufferError, BufferPoolManager, BufferTag};
use disk_manager::{BlockNumber, ForkNumber, RelFileLocator};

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
pub use brin::{
    BrinIndex, BrinPredicate, BrinRangeSummary, BrinScanStats, DEFAULT_BRIN_PAGES_PER_RANGE,
};
pub use btree::{BTPageOpaque, BTreeError, BTreeIndex, BTreeMetaData, CompositeKey};
pub use cluster::{cluster_heap_by_btree, ClusterStats};
pub use disk_manager::ItemPointer;
pub use hash::{
    DsHash, DynaHash, HashIndex, HashIndexError, HashJoinStats, HashMetaData, HashPageOpaque,
    HybridHashJoin, JoinMatch, SimpleHash,
};
pub use seqscan::{HeapSeqScan, HeapTuple, ParallelSeqScanState, SeqScanStats};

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

    /// Returns a reference to the underlying [`BufferPoolManager`].
    pub fn buffer_pool(&self) -> &'a BufferPoolManager {
        self.buffer_pool
    }

    /// Starts a sequential heap scan (`Seq Scan`) over `relation`.
    pub fn seq_scan(&self, relation: HeapRelation) -> Result<HeapSeqScan<'a>, BufferError> {
        HeapSeqScan::new(self.buffer_pool, relation)
    }

    /// Starts a synchronized sequential heap scan (`syncscan.c`) over `relation`.
    pub fn seq_scan_sync(&self, relation: HeapRelation) -> Result<HeapSeqScan<'a>, BufferError> {
        HeapSeqScan::synchronized(self.buffer_pool, relation)
    }

    /// Creates a shared [`ParallelSeqScanState`] for parallel heap scanning
    /// across multiple worker threads (`table_block_parallelscan_nextpage`).
    pub fn parallel_seq_scan_state(
        &self,
        relation: HeapRelation,
        chunk_size: u32,
    ) -> Result<ParallelSeqScanState, BufferError> {
        let nblocks = self
            .buffer_pool
            .disk_manager()
            .nblocks(relation.locator, ForkNumber::Main)?;
        Ok(ParallelSeqScanState::new(relation, nblocks, chunk_size))
    }

    /// Reads all live tuples from a single heap block, immediately unpinning
    /// the buffer frame afterward.
    pub fn scan_block(
        &self,
        relation: HeapRelation,
        blockno: BlockNumber,
        strategy: Option<&mut BufferAccessStrategy>,
    ) -> Result<Vec<HeapTuple>, BufferError> {
        let tag = BufferTag::new(relation.locator, ForkNumber::Main, blockno);
        let buf_id = self.buffer_pool.read_buffer_with_strategy(tag, strategy)?;
        let tuples: Vec<HeapTuple> = {
            let guard = self.buffer_pool.blocks().read(buf_id);
            guard
                .items()
                .into_iter()
                .map(|(offset, bytes)| HeapTuple {
                    ctid: ItemPointer {
                        block: blockno,
                        offset,
                    },
                    data: bytes.to_vec(),
                })
                .collect()
        };
        self.buffer_pool.unpin_buffer(buf_id, false)?;
        Ok(tuples)
    }

    /// Rewrites `source` in ascending `index` key order into a new heap
    /// relation at `target_locator` (`CLUSTER table USING index`).
    pub fn cluster_by_btree(
        &self,
        source: HeapRelation,
        index: &BTreeIndex<'_>,
        target_locator: RelFileLocator,
    ) -> Result<(HeapRelation, ClusterStats), BTreeError> {
        cluster_heap_by_btree(self, source, index, target_locator)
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

    /// Fetches a single live heap tuple at `ctid` from `relation`, following
    /// any HOT redirect chain and returning `Ok(None)` if the slot is unused
    /// or dead (`heap_fetch`).
    pub fn fetch_tuple(
        &self,
        relation: HeapRelation,
        ctid: ItemPointer,
    ) -> Result<Option<Vec<u8>>, BufferError> {
        let tag = BufferTag::new(relation.locator, ForkNumber::Main, ctid.block);
        let buf_id = self.buffer_pool.read_buffer(tag)?;
        let result = {
            let guard = self.buffer_pool.blocks().read(buf_id);
            bitmap::scan::resolve_item_bytes(&guard, ctid.offset).map(|(_, bytes)| bytes.to_vec())
        };
        self.buffer_pool.unpin_buffer(buf_id, false)?;
        Ok(result)
    }

    /// Probes a [`BTreeIndex`] for exact `key` matches and fetches all
    /// corresponding live heap tuples from `relation`.
    pub fn btree_index_lookup(
        &self,
        index: &BTreeIndex<'_>,
        relation: HeapRelation,
        key: &[u8],
    ) -> Result<Vec<Vec<u8>>, BTreeError> {
        let tids = index.search(key)?;
        let mut rows = Vec::with_capacity(tids.len());
        for ctid in tids {
            if let Some(bytes) = self.fetch_tuple(relation, ctid)? {
                rows.push(bytes);
            }
        }
        Ok(rows)
    }

    /// Probes a [`HashIndex`] for `key` and fetches all candidate live heap
    /// tuples from `relation`.
    ///
    /// Because PostgreSQL hash indexes store only 32-bit hash codes, callers
    /// must recheck the decoded tuple against the exact join key to filter out
    /// hash collisions.
    pub fn hash_index_lookup(
        &self,
        index: &HashIndex<'_>,
        relation: HeapRelation,
        key: &[u8],
    ) -> Result<Vec<Vec<u8>>, HashIndexError> {
        let tids = index.search(key)?;
        let mut rows = Vec::with_capacity(tids.len());
        for ctid in tids {
            if let Some(bytes) = self.fetch_tuple(relation, ctid)? {
                rows.push(bytes);
            }
        }
        Ok(rows)
    }
}
