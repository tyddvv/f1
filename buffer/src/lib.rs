//! Buffer pool manager (Layer 4).
//!
//! Sits directly above [`disk_manager`] and caches fixed-size 8 KiB pages in
//! memory. Future work: frame table, pin/unpin reference counting, dirty-page
//! tracking, and eviction policies (Clock / LRU-K).

use disk_manager::{BlockNumber, DiskManager, ForkNumber, RelFileLocator};

/// Unique identifier for a cached page across all relations and forks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageTag {
    /// Physical relation identifier.
    pub locator: RelFileLocator,
    /// Relation fork (`Main`, `Fsm`, `Vm`, `Init`).
    pub fork: ForkNumber,
    /// Zero-based block number within the fork.
    pub block: BlockNumber,
}

/// Manages an in-memory cache of pages backed by a [`DiskManager`].
pub struct BufferPoolManager {
    disk_manager: DiskManager,
    capacity: usize,
}

impl BufferPoolManager {
    /// Creates a new buffer pool manager with the given frame capacity.
    pub fn new(disk_manager: DiskManager, capacity: usize) -> Self {
        Self {
            disk_manager,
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
}
