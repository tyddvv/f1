//! PostgreSQL-style partitioned buffer lookup hash table (`buf_table.c`).
//!
//! Maps [`BufferTag`] -> [`BufferId`] across [`NUM_BUFFER_PARTITIONS`]
//! independently locked hash partitions (`BufMappingPartitionLock`), each
//! protected by a 128-byte cache-line padded PostgreSQL [`LWLockPadded`]
//! (`LWLockTranche::BufferMapping`).
//!
//! Splitting the mapping table into 128 `LWLock` partitions allows concurrent
//! backends accessing pages in different partitions to perform lookups,
//! inserts, and evictions without contending on a single global lock.

use crate::tag::{BufferId, BufferTag, NUM_BUFFER_PARTITIONS};
use common::sync::{LWLock, LWLockPadded, LWLockTranche};
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::RwLock;

struct BufTablePartition {
    latch: LWLockPadded,
    entries: RwLock<HashMap<BufferTag, BufferId>>,
}

/// Partitioned hash table mapping [`BufferTag`] to [`BufferId`].
///
/// Mirrors PostgreSQL's `SharedBufHash` from `src/backend/storage/buffer/buf_table.c`.
pub struct BufTable {
    partitions: Vec<BufTablePartition>,
}

impl BufTable {
    /// Initializes a new buffer lookup table sized for `nbuffers` frames (`InitBufTable`).
    pub fn new(nbuffers: usize) -> Self {
        let per_partition = nbuffers.div_ceil(NUM_BUFFER_PARTITIONS);
        let mut partitions = Vec::with_capacity(NUM_BUFFER_PARTITIONS);
        for _ in 0..NUM_BUFFER_PARTITIONS {
            partitions.push(BufTablePartition {
                latch: LWLockPadded::new(LWLockTranche::BufferMapping),
                entries: RwLock::new(HashMap::with_capacity(per_partition)),
            });
        }
        Self { partitions }
    }

    /// Returns the number of lock partitions ([`NUM_BUFFER_PARTITIONS`]).
    pub fn num_partitions(&self) -> usize {
        self.partitions.len()
    }

    /// Returns a reference to partition `part`'s [`LWLock`]
    /// (`BufMappingPartitionLock`).
    pub fn partition_latch(&self, part: usize) -> &LWLock {
        &self.partitions[part].latch
    }

    /// Looks up `tag` using a precomputed `hash_code` (`BufTableLookup`).
    ///
    /// Acquires only the target partition's shared [`LWLock`].
    pub fn lookup(&self, tag: &BufferTag, hash_code: u32) -> Option<BufferId> {
        let part = &self.partitions[BufferTag::partition_for_hash(hash_code)];
        let _lw = part.latch.acquire_shared();
        let map = part
            .entries
            .read()
            .expect("BufTable partition lock poisoned");
        map.get(tag).copied()
    }

    /// Convenience wrapper around [`BufTable::lookup`] that computes `hash_code`.
    pub fn lookup_tag(&self, tag: &BufferTag) -> Option<BufferId> {
        self.lookup(tag, tag.hash_code())
    }

    /// Inserts `tag -> buf_id` using a precomputed `hash_code` (`BufTableInsert`).
    ///
    /// Acquires only the target partition's exclusive [`LWLock`].
    ///
    /// Returns:
    /// - `None` if the entry was newly inserted.
    /// - `Some(existing_id)` if `tag` was already present (leaving the existing
    ///   mapping untouched, matching PostgreSQL's `HASH_ENTER` collision path).
    pub fn insert(&self, tag: BufferTag, hash_code: u32, buf_id: BufferId) -> Option<BufferId> {
        let part = &self.partitions[BufferTag::partition_for_hash(hash_code)];
        let _lw = part.latch.acquire_exclusive();
        let mut map = part
            .entries
            .write()
            .expect("BufTable partition lock poisoned");
        match map.entry(tag) {
            Entry::Occupied(entry) => Some(*entry.get()),
            Entry::Vacant(entry) => {
                entry.insert(buf_id);
                None
            }
        }
    }

    /// Convenience wrapper around [`BufTable::insert`] that computes `hash_code`.
    pub fn insert_tag(&self, tag: BufferTag, buf_id: BufferId) -> Option<BufferId> {
        self.insert(tag, tag.hash_code(), buf_id)
    }

    /// Deletes `tag` using a precomputed `hash_code` (`BufTableDelete`).
    ///
    /// Acquires only the target partition's exclusive [`LWLock`] and returns the
    /// removed [`BufferId`] if present.
    pub fn delete(&self, tag: &BufferTag, hash_code: u32) -> Option<BufferId> {
        let part = &self.partitions[BufferTag::partition_for_hash(hash_code)];
        let _lw = part.latch.acquire_exclusive();
        let mut map = part
            .entries
            .write()
            .expect("BufTable partition lock poisoned");
        map.remove(tag)
    }

    /// Convenience wrapper around [`BufTable::delete`] that computes `hash_code`.
    pub fn delete_tag(&self, tag: &BufferTag) -> Option<BufferId> {
        self.delete(tag, tag.hash_code())
    }

    /// Returns the total number of mapped pages across all partitions.
    pub fn len(&self) -> usize {
        self.partitions
            .iter()
            .map(|p| {
                let _lw = p.latch.acquire_shared();
                p.entries
                    .read()
                    .expect("BufTable partition lock poisoned")
                    .len()
            })
            .sum()
    }

    /// Returns `true` if no pages are currently mapped in any partition.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
