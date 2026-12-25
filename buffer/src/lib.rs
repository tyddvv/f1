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

pub mod blocks;
pub mod table;
pub mod tag;

use disk_manager::DiskManager;

pub use blocks::BufferBlocks;
pub use table::BufTable;
pub use tag::{BufferId, BufferTag, NUM_BUFFER_PARTITIONS};

/// Backwards-compatible alias for [`BufferTag`].
pub type PageTag = BufferTag;

/// Manages an in-memory cache of pages backed by a [`DiskManager`].
pub struct BufferPoolManager {
    disk_manager: DiskManager,
    buf_table: BufTable,
    blocks: BufferBlocks,
    capacity: usize,
}

impl BufferPoolManager {
    /// Creates a new buffer pool manager with the given frame capacity.
    pub fn new(disk_manager: DiskManager, capacity: usize) -> Self {
        Self {
            disk_manager,
            buf_table: BufTable::new(capacity),
            blocks: BufferBlocks::new(capacity),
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
}
