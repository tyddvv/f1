//! PostgreSQL-style concurrent dynamic partitioned hash table (`dshash.c`).
//!
//! Mirrors `src/backend/lib/dshash.c` (Dynamic Shared-Memory Hash Table):
//! - Splits the key space across [`DSHASH_NUM_PARTITIONS`] (`128`) independent
//!   `RwLock`-protected partitions so concurrent readers/writers on different
//!   keys do not contend on a single global lock.
//! - Unlike fixed-size shared `dynahash`, each partition dynamically doubles
//!   its chained bucket array whenever its load factor exceeds
//!   [`DSHASH_MAX_LOAD_FACTOR`], enabling lock-scoped growth without stopping
//!   the whole table.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::RwLock;

/// Number of independent lock partitions (matches PG `DSHASH_NUM_PARTITIONS = 128`).
pub const DSHASH_NUM_PARTITIONS: usize = 128;

/// Log2 of [`DSHASH_NUM_PARTITIONS`].
const PARTITION_BITS: u32 = 7;

/// Initial bucket count per partition (must be a power of two).
const INITIAL_BUCKETS_PER_PARTITION: usize = 4;

/// Maximum average chain length per partition before that partition doubles.
pub const DSHASH_MAX_LOAD_FACTOR: usize = 2;

#[derive(Debug)]
struct Entry<K, V> {
    hash: u64,
    key: K,
    value: V,
}

#[derive(Debug)]
struct Partition<K, V> {
    buckets: Vec<Vec<Entry<K, V>>>,
    len: usize,
}

impl<K: Eq, V> Partition<K, V> {
    fn new(initial_buckets: usize) -> Self {
        let cap = initial_buckets.max(1).next_power_of_two();
        let mut buckets = Vec::with_capacity(cap);
        buckets.resize_with(cap, Vec::new);
        Self { buckets, len: 0 }
    }

    #[inline]
    fn bucket_index(&self, hash: u64) -> usize {
        // Use bits above the partition selector so buckets are independent of partition index.
        ((hash >> PARTITION_BITS) as usize) & (self.buckets.len() - 1)
    }

    fn insert(&mut self, hash: u64, key: K, value: V) -> Option<V> {
        let idx = self.bucket_index(hash);
        for entry in &mut self.buckets[idx] {
            if entry.hash == hash && entry.key == key {
                return Some(std::mem::replace(&mut entry.value, value));
            }
        }

        self.buckets[idx].push(Entry { hash, key, value });
        self.len += 1;

        if self.len > self.buckets.len() * DSHASH_MAX_LOAD_FACTOR {
            self.grow();
        }

        None
    }

    fn get(&self, hash: u64, key: &K) -> Option<&V> {
        let idx = self.bucket_index(hash);
        self.buckets[idx]
            .iter()
            .find(|e| e.hash == hash && &e.key == key)
            .map(|e| &e.value)
    }

    fn remove(&mut self, hash: u64, key: &K) -> Option<V> {
        let idx = self.bucket_index(hash);
        let chain = &mut self.buckets[idx];
        if let Some(pos) = chain.iter().position(|e| e.hash == hash && &e.key == key) {
            let entry = chain.swap_remove(pos);
            self.len -= 1;
            Some(entry.value)
        } else {
            None
        }
    }

    fn grow(&mut self) {
        let new_cap = self.buckets.len() * 2;
        let mut new_buckets = Vec::with_capacity(new_cap);
        new_buckets.resize_with(new_cap, Vec::new);
        let mask = new_cap - 1;

        for chain in self.buckets.drain(..) {
            for entry in chain {
                let idx = ((entry.hash >> PARTITION_BITS) as usize) & mask;
                new_buckets[idx].push(entry);
            }
        }
        self.buckets = new_buckets;
    }
}

/// Concurrent partitioned dynamic hash table (`dshash.c`).
///
/// Safe to share across threads via `Arc<DsHash<K, V>>`.
pub struct DsHash<K, V> {
    partitions: Vec<RwLock<Partition<K, V>>>,
}

impl<K: Eq + Hash, V> Default for DsHash<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> DsHash<K, V> {
    /// Creates a new concurrent partitioned hash table with
    /// [`DSHASH_NUM_PARTITIONS`] lock partitions.
    pub fn new() -> Self {
        let mut partitions = Vec::with_capacity(DSHASH_NUM_PARTITIONS);
        for _ in 0..DSHASH_NUM_PARTITIONS {
            partitions.push(RwLock::new(Partition::new(INITIAL_BUCKETS_PER_PARTITION)));
        }
        Self { partitions }
    }

    /// Returns the number of independent lock partitions.
    pub fn num_partitions(&self) -> usize {
        self.partitions.len()
    }

    /// Inserts `(key, value)` under the target partition's exclusive write lock.
    pub fn insert(&self, key: K, value: V) -> Option<V> {
        let hash = Self::hash_key(&key);
        let part = Self::partition_for_hash(hash);
        let mut guard = self.partitions[part]
            .write()
            .expect("DsHash partition lock poisoned");
        guard.insert(hash, key, value)
    }

    /// Looks up `key` under the target partition's shared read lock, returning
    /// a cloned copy of the value (`dshash_find`).
    pub fn get_cloned(&self, key: &K) -> Option<V>
    where
        V: Clone,
    {
        let hash = Self::hash_key(key);
        let part = Self::partition_for_hash(hash);
        let guard = self.partitions[part]
            .read()
            .expect("DsHash partition lock poisoned");
        guard.get(hash, key).cloned()
    }

    /// Runs a read-only closure `f` on the value for `key` while holding only
    /// the target partition's shared read lock (avoids cloning `V`).
    pub fn with_value<R>(&self, key: &K, f: impl FnOnce(&V) -> R) -> Option<R> {
        let hash = Self::hash_key(key);
        let part = Self::partition_for_hash(hash);
        let guard = self.partitions[part]
            .read()
            .expect("DsHash partition lock poisoned");
        guard.get(hash, key).map(f)
    }

    /// Removes `key` under the target partition's exclusive write lock
    /// (`dshash_delete_key`).
    pub fn remove(&self, key: &K) -> Option<V> {
        let hash = Self::hash_key(key);
        let part = Self::partition_for_hash(hash);
        let mut guard = self.partitions[part]
            .write()
            .expect("DsHash partition lock poisoned");
        guard.remove(hash, key)
    }

    /// Returns the total number of entries across all partitions.
    pub fn len(&self) -> usize {
        self.partitions
            .iter()
            .map(|p| p.read().expect("DsHash partition lock poisoned").len)
            .sum()
    }

    /// Returns `true` if no entries are stored in any partition.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the total bucket count across all partitions (reflects dynamic growth).
    pub fn total_buckets(&self) -> usize {
        self.partitions
            .iter()
            .map(|p| {
                p.read()
                    .expect("DsHash partition lock poisoned")
                    .buckets
                    .len()
            })
            .sum()
    }

    #[inline]
    fn partition_for_hash(hash: u64) -> usize {
        (hash as usize) & (DSHASH_NUM_PARTITIONS - 1)
    }

    #[inline]
    fn hash_key(key: &K) -> u64 {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        hasher.finish()
    }
}
