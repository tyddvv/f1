//! Buffer pool manager (Layer 4).
//!
//! Sits directly above [`disk_manager`] and caches fixed-size 8 KiB pages in
//! memory. Mirrors PostgreSQL's `src/backend/storage/buffer/`:
//! - [`tag`] — `BufferTag` (`RelFileLocator`, `ForkNumber`, `BlockNumber`) and
//!   partitioned hashing (`BufTableHashCode` / `BufTableHashPartition`).
//! - [`table`] — partitioned `BufTable` (`buf_table.c`) mapping `BufferTag` ->
//!   `BufferId` under 128 independent partition locks.
//! - [`blocks`] — `BufferBlocks` array holding `N` fixed-size 8 KiB page frames
//!   indexed by `BufferId`.
//! - [`desc`] — `BufferDesc` per-frame metadata with packed atomic `state`
//!   (`refcount`, `usage_count`, `BM_DIRTY`, `BM_VALID`, `BM_TAG_VALID`).
//! - [`freelist`] — `StrategyControl` freelist, clock-sweep eviction, and
//!   [`BufferAccessStrategy`] ring buffers (`freelist.c`).

pub mod blocks;
pub mod desc;
pub mod freelist;
pub mod table;
pub mod tag;

use disk_manager::DiskManager;

pub use blocks::BufferBlocks;
pub use desc::{
    BufferDesc, BM_DIRTY, BM_IO_ERROR, BM_IO_IN_PROGRESS, BM_JUST_DIRTIED, BM_MAX_USAGE_COUNT,
    BM_PERMANENT, BM_TAG_VALID, BM_VALID, BUF_REFCOUNT_MASK, BUF_USAGECOUNT_MASK,
    BUF_USAGECOUNT_ONE, BUF_USAGECOUNT_SHIFT,
};
pub use freelist::{BufferAccessStrategy, BufferAccessStrategyType, StrategyControl};
pub use table::BufTable;
pub use tag::{BufferId, BufferTag, NUM_BUFFER_PARTITIONS};

/// Backwards-compatible alias for [`BufferTag`].
pub type PageTag = BufferTag;

/// Manages an in-memory cache of pages backed by a [`DiskManager`].
pub struct BufferPoolManager {
    disk_manager: DiskManager,
    buf_table: BufTable,
    blocks: BufferBlocks,
    descs: Vec<BufferDesc>,
    strategy: StrategyControl,
    capacity: usize,
}

impl BufferPoolManager {
    /// Creates a new buffer pool manager with the given frame capacity.
    pub fn new(disk_manager: DiskManager, capacity: usize) -> Self {
        let descs = (0..capacity).map(BufferDesc::new).collect();
        Self {
            disk_manager,
            buf_table: BufTable::new(capacity),
            blocks: BufferBlocks::new(capacity),
            descs,
            strategy: StrategyControl::new(capacity),
            capacity,
        }
    }

    /// Returns the maximum number of pages this pool can hold in memory.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns a reference to the underlying [`DiskManager`].
    pub fn disk_manager(&self) -> &DiskManager {
        &self.disk_manager
    }

    /// Returns a reference to the partitioned page lookup table ([`BufTable`]).
    pub fn buf_table(&self) -> &BufTable {
        &self.buf_table
    }

    /// Returns a reference to the underlying 8 KiB frame array ([`BufferBlocks`]).
    pub fn blocks(&self) -> &BufferBlocks {
        &self.blocks
    }

    /// Returns the slice of per-frame descriptors ([`BufferDesc`]).
    pub fn descs(&self) -> &[BufferDesc] {
        &self.descs
    }

    /// Returns a reference to the clock-sweep replacement controller ([`StrategyControl`]).
    pub fn strategy(&self) -> &StrategyControl {
        &self.strategy
    }
}
