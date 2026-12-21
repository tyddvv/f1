//! Access methods (Layer 3).
//!
//! Translates logical table and index operations (sequential scans, index
//! lookups, heap tuple inserts/updates/deletes) into page-level requests
//! against the [`buffer_pool`].

use buffer_pool::BufferPoolManager;
use disk_manager::RelFileLocator;

/// Descriptor for a heap relation accessed via sequential or TID scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapRelation {
    /// Physical locator for the relation on disk.
    pub locator: RelFileLocator,
}

/// Entry point for table access operations backed by a [`BufferPoolManager`].
pub struct TableAccessMethod<'a> {
    #[allow(dead_code)]
    buffer_pool: &'a BufferPoolManager,
}

impl<'a> TableAccessMethod<'a> {
    /// Creates a new table access method handle bound to `buffer_pool`.
    pub fn new(buffer_pool: &'a BufferPoolManager) -> Self {
        Self { buffer_pool }
    }
}
