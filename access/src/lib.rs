//! Access methods (heap scans, index lookups, tuple mutations, hash tables).
//!
//! Translates logical table and index operations into page-level requests
//! against the [`buffer`] crate.

pub mod btree;
pub mod hash;

use buffer::BufferPoolManager;
use disk_manager::RelFileLocator;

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
    #[allow(dead_code)]
    buffer_pool: &'a BufferPoolManager,
}

impl<'a> TableAccessMethod<'a> {
    /// Creates a new table access method handle bound to `buffer_pool`.
    pub fn new(buffer_pool: &'a BufferPoolManager) -> Self {
        Self { buffer_pool }
    }
}
