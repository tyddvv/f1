//! PostgreSQL-style dynamic chained hash table (`dynahash.c`).
//!
//! Mirrors `src/backend/utils/hash/dynahash.c`:
//! - **Separate chaining** per bucket.
//! - **Two-level segmented directory** (`directory[seg][slot]`) so growing the
//!   table allocates fixed-size segments instead of reallocating one huge array.
//! - **Incremental Litwin linear-hashing growth** using `low_mask`, `high_mask`,
//!   and `max_bucket`: whenever the average chain length exceeds `fill_factor`,
//!   only *one* bucket (`old_bucket = new_bucket & low_mask`) is split per
//!   expansion step instead of rehashing the entire table at once.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Default number of buckets per directory segment (matches PG `DEF_SEGSIZE`).
pub const DEFAULT_SEG_SIZE: usize = 256;

/// Default maximum average entries per bucket before splitting a bucket.
pub const DEFAULT_FILL_FACTOR: usize = 1;

#[derive(Debug, Clone)]
struct Entry<K, V> {
    hash: u64,
    key: K,
    value: V,
}

/// Dynamic chained hash table with segmented bucket directory and incremental
/// bucket splitting (`dynahash.c`).
#[derive(Debug, Clone)]
pub struct DynaHash<K, V> {
    directory: Vec<Vec<Vec<Entry<K, V>>>>,
    seg_size: usize,
    fill_factor: usize,
    max_bucket: usize,
    low_mask: usize,
    high_mask: usize,
    len: usize,
}

impl<K: Eq + Hash, V> Default for DynaHash<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> DynaHash<K, V> {
    /// Creates an empty `DynaHash` with PostgreSQL's default segment size (256)
    /// and fill factor (1).
    pub fn new() -> Self {
        Self::with_params(DEFAULT_SEG_SIZE, DEFAULT_FILL_FACTOR)
    }

    /// Creates an empty `DynaHash` with custom `seg_size` (buckets per segment)
    /// and `fill_factor` (max average chain length before splitting).
    pub fn with_params(seg_size: usize, fill_factor: usize) -> Self {
        assert!(seg_size > 0, "seg_size must be > 0");
        assert!(fill_factor > 0, "fill_factor must be > 0");

        let mut first_seg = Vec::with_capacity(seg_size);
        first_seg.resize_with(seg_size, Vec::new);

        // Start with 2 active buckets (0 and 1): low_mask = 0, high_mask = 1.
        Self {
            directory: vec![first_seg],
            seg_size,
            fill_factor,
            max_bucket: 1,
            low_mask: 0,
            high_mask: 1,
            len: 0,
        }
    }

    /// Returns the number of key-value entries currently stored.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the table contains no entries.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of active buckets (`max_bucket + 1`).
    pub fn bucket_count(&self) -> usize {
        self.max_bucket + 1
    }

    /// Returns the number of allocated directory segments.
    pub fn segment_count(&self) -> usize {
        self.directory.len()
    }

    /// Inserts `(key, value)`, returning the previous value if `key` already existed.
    ///
    /// Mirrors `hash_search(..., HASH_ENTER)` followed by `expand_table()` when
    /// average chain length exceeds `fill_factor`.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let hash = Self::hash_key(&key);
        let bucket_idx = self.bucket_for_hash(hash);

        let chain = self.bucket_mut(bucket_idx);
        for entry in chain.iter_mut() {
            if entry.hash == hash && entry.key == key {
                return Some(std::mem::replace(&mut entry.value, value));
            }
        }

        chain.push(Entry { hash, key, value });
        self.len += 1;

        if self.len / self.bucket_count() >= self.fill_factor {
            self.expand_table();
        }

        None
    }

    /// Looks up `key` by reference (`hash_search(..., HASH_FIND)`).
    pub fn get(&self, key: &K) -> Option<&V> {
        let hash = Self::hash_key(key);
        let bucket_idx = self.bucket_for_hash(hash);
        self.bucket(bucket_idx)
            .iter()
            .find(|e| e.hash == hash && &e.key == key)
            .map(|e| &e.value)
    }

    /// Looks up `key` and returns a mutable reference to its value.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let hash = Self::hash_key(key);
        let bucket_idx = self.bucket_for_hash(hash);
        self.bucket_mut(bucket_idx)
            .iter_mut()
            .find(|e| e.hash == hash && &e.key == key)
            .map(|e| &mut e.value)
    }

    /// Removes `key` from the table (`hash_search(..., HASH_REMOVE)`).
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let hash = Self::hash_key(key);
        let bucket_idx = self.bucket_for_hash(hash);
        let chain = self.bucket_mut(bucket_idx);
        if let Some(pos) = chain.iter().position(|e| e.hash == hash && &e.key == key) {
            let entry = chain.swap_remove(pos);
            self.len -= 1;
            Some(entry.value)
        } else {
            None
        }
    }

    /// Iterates over all `(key, value)` pairs currently stored in the table.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        let active = self.bucket_count();
        self.directory
            .iter()
            .flat_map(|seg| seg.iter())
            .take(active)
            .flat_map(|chain| chain.iter().map(|e| (&e.key, &e.value)))
    }

    /// Maps a 64-bit hash to an active bucket in `0..=max_bucket` using
    /// PostgreSQL's `calc_bucket()` formula.
    #[inline]
    fn bucket_for_hash(&self, hash: u64) -> usize {
        let mut bucket = (hash as usize) & self.high_mask;
        if bucket > self.max_bucket {
            bucket &= self.low_mask;
        }
        bucket
    }

    /// Splits a single bucket (`old_bucket = new_bucket & low_mask`) and
    /// activates `new_bucket = max_bucket + 1` (`expand_table()`).
    fn expand_table(&mut self) {
        let new_bucket = self.max_bucket + 1;
        let new_seg = new_bucket / self.seg_size;
        if new_seg >= self.directory.len() {
            let mut seg = Vec::with_capacity(self.seg_size);
            seg.resize_with(self.seg_size, Vec::new);
            self.directory.push(seg);
        }

        if new_bucket > self.high_mask {
            self.low_mask = self.high_mask;
            self.high_mask = (self.high_mask << 1) | 1;
        }

        let old_bucket = new_bucket & self.low_mask;
        self.max_bucket = new_bucket;

        // Re-partition entries in `old_bucket` between `old_bucket` and `new_bucket`.
        let old_entries = std::mem::take(self.bucket_mut(old_bucket));
        let mut stay = Vec::new();
        let mut moved = Vec::new();
        let high_mask = self.high_mask;

        for entry in old_entries {
            if ((entry.hash as usize) & high_mask) == new_bucket {
                moved.push(entry);
            } else {
                stay.push(entry);
            }
        }

        *self.bucket_mut(old_bucket) = stay;
        *self.bucket_mut(new_bucket) = moved;
    }

    #[inline]
    fn bucket(&self, bucket_idx: usize) -> &Vec<Entry<K, V>> {
        &self.directory[bucket_idx / self.seg_size][bucket_idx % self.seg_size]
    }

    #[inline]
    fn bucket_mut(&mut self, bucket_idx: usize) -> &mut Vec<Entry<K, V>> {
        &mut self.directory[bucket_idx / self.seg_size][bucket_idx % self.seg_size]
    }

    #[inline]
    fn hash_key(key: &K) -> u64 {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        hasher.finish()
    }
}
