//! PostgreSQL-style open-addressed Robin Hood hash table (`simplehash.h`).
//!
//! Mirrors `src/include/lib/simplehash.h` (introduced in PostgreSQL 10 for
//! performance-critical backend-local hash tables such as Hash Aggregation and
//! Memoize):
//! - **Flat contiguous array** of slots (no linked-list pointer chasing).
//! - **Linear probing + Robin Hood hashing**: on collision, if the incoming
//!   entry has traveled farther from its home bucket than the occupant, they
//!   swap—keeping maximum probe distance small and enabling early-exit lookups.
//! - **Backward-shift deletion** (no tombstones): deleting an entry shifts
//!   subsequent displaced entries one slot backward until an empty slot or a
//!   home-positioned entry is reached.
//! - **High fill factor** (`0.9`, matching PostgreSQL's `SH_FILLFACTOR`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Minimum power-of-two table capacity.
const MIN_CAPACITY: usize = 8;

#[derive(Debug, Clone)]
enum Slot<K, V> {
    Empty,
    InUse { hash: u64, key: K, value: V },
}

/// Open-addressed hash table using linear probing, Robin Hood displacement, and
/// backward-shift deletion (`simplehash.h`).
#[derive(Debug, Clone)]
pub struct SimpleHash<K, V> {
    slots: Vec<Slot<K, V>>,
    len: usize,
    grow_threshold: usize,
}

impl<K: Eq + Hash, V> Default for SimpleHash<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V> SimpleHash<K, V> {
    /// Creates an empty `SimpleHash` with default initial capacity.
    pub fn new() -> Self {
        Self::with_capacity(MIN_CAPACITY)
    }

    /// Creates an empty `SimpleHash` sized to hold at least `expected_entries`
    /// without immediately resizing.
    pub fn with_capacity(expected_entries: usize) -> Self {
        let cap = (expected_entries.saturating_mul(10) / 9 + 1)
            .max(MIN_CAPACITY)
            .next_power_of_two();
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || Slot::Empty);
        Self {
            slots,
            len: 0,
            grow_threshold: Self::compute_grow_threshold(cap),
        }
    }

    /// Returns the number of stored entries.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the table is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the total number of slots in the underlying flat array.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Inserts `(key, value)` using Robin Hood linear probing.
    ///
    /// Returns `Some(old_value)` if `key` was already present.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        if self.len >= self.grow_threshold {
            self.grow();
        }
        let hash = Self::hash_key(&key);
        self.insert_with_hash(hash, key, value)
    }

    /// Looks up `key`, terminating early as soon as an empty slot or a slot
    /// with a smaller probe distance than the current probe is encountered.
    pub fn get(&self, key: &K) -> Option<&V> {
        let hash = Self::hash_key(key);
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        let mut dist = 0usize;

        loop {
            match &self.slots[idx] {
                Slot::Empty => return None,
                Slot::InUse {
                    hash: h,
                    key: k,
                    value: v,
                } => {
                    if *h == hash && k == key {
                        return Some(v);
                    }
                    let existing_dist = self.probe_distance(*h, idx);
                    if existing_dist < dist {
                        return None;
                    }
                }
            }
            idx = (idx + 1) & mask;
            dist += 1;
        }
    }

    /// Looks up `key` and returns a mutable reference to its value.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let hash = Self::hash_key(key);
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        let mut dist = 0usize;

        loop {
            let stop = match &self.slots[idx] {
                Slot::Empty => true,
                Slot::InUse {
                    hash: h, key: k, ..
                } => {
                    if *h == hash && k == key {
                        break;
                    }
                    self.probe_distance(*h, idx) < dist
                }
            };
            if stop {
                return None;
            }
            idx = (idx + 1) & mask;
            dist += 1;
        }

        match &mut self.slots[idx] {
            Slot::InUse { value, .. } => Some(value),
            Slot::Empty => unreachable!(),
        }
    }

    /// Deletes `key` using **backward-shift deletion** (no tombstones).
    ///
    /// Mirrors `SH_DELETE` in PostgreSQL's `simplehash.h`.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let hash = Self::hash_key(key);
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        let mut dist = 0usize;

        loop {
            match &self.slots[idx] {
                Slot::Empty => return None,
                Slot::InUse {
                    hash: h, key: k, ..
                } => {
                    if *h == hash && k == key {
                        break;
                    }
                    if self.probe_distance(*h, idx) < dist {
                        return None;
                    }
                }
            }
            idx = (idx + 1) & mask;
            dist += 1;
        }

        let removed = match std::mem::replace(&mut self.slots[idx], Slot::Empty) {
            Slot::InUse { value, .. } => value,
            Slot::Empty => unreachable!(),
        };
        self.len -= 1;

        // Backward-shift any displaced entries that follow the vacated slot.
        let mut cur = idx;
        loop {
            let next = (cur + 1) & mask;
            let should_shift = match &self.slots[next] {
                Slot::Empty => false,
                Slot::InUse { hash: h, .. } => self.probe_distance(*h, next) > 0,
            };
            if !should_shift {
                break;
            }
            self.slots.swap(cur, next);
            cur = next;
        }

        Some(removed)
    }

    /// Returns the maximum probe distance across all currently stored entries
    /// (useful for verifying the Robin Hood invariant).
    pub fn max_probe_distance(&self) -> usize {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| match slot {
                Slot::Empty => None,
                Slot::InUse { hash, .. } => Some(self.probe_distance(*hash, idx)),
            })
            .max()
            .unwrap_or(0)
    }

    /// Iterates over all `(key, value)` pairs in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots.iter().filter_map(|slot| match slot {
            Slot::Empty => None,
            Slot::InUse { key, value, .. } => Some((key, value)),
        })
    }

    fn insert_with_hash(&mut self, mut hash: u64, mut key: K, mut value: V) -> Option<V> {
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        let mut dist = 0usize;

        loop {
            match &mut self.slots[idx] {
                Slot::Empty => {
                    self.slots[idx] = Slot::InUse { hash, key, value };
                    self.len += 1;
                    return None;
                }
                Slot::InUse {
                    hash: existing_hash,
                    key: existing_key,
                    value: existing_value,
                } => {
                    if *existing_hash == hash && *existing_key == key {
                        return Some(std::mem::replace(existing_value, value));
                    }

                    let existing_dist = Self::probe_distance_for(*existing_hash, idx, mask);
                    if existing_dist < dist {
                        // Robin Hood swap: steal this slot from the "richer" occupant.
                        std::mem::swap(existing_hash, &mut hash);
                        std::mem::swap(existing_key, &mut key);
                        std::mem::swap(existing_value, &mut value);
                        dist = existing_dist;
                    }
                }
            }
            idx = (idx + 1) & mask;
            dist += 1;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(MIN_CAPACITY);
        let mut new_slots = Vec::with_capacity(new_cap);
        new_slots.resize_with(new_cap, || Slot::Empty);

        let old_slots = std::mem::replace(&mut self.slots, new_slots);
        self.len = 0;
        self.grow_threshold = Self::compute_grow_threshold(new_cap);

        for slot in old_slots {
            if let Slot::InUse { hash, key, value } = slot {
                let _ = self.insert_with_hash(hash, key, value);
            }
        }
    }

    /// Distance from an entry's ideal home slot (`hash & mask`) to `slot_idx`.
    #[inline]
    fn probe_distance(&self, hash: u64, slot_idx: usize) -> usize {
        Self::probe_distance_for(hash, slot_idx, self.slots.len() - 1)
    }

    #[inline]
    fn probe_distance_for(hash: u64, slot_idx: usize, mask: usize) -> usize {
        let home = (hash as usize) & mask;
        slot_idx.wrapping_sub(home) & mask
    }

    #[inline]
    fn compute_grow_threshold(cap: usize) -> usize {
        // 90% load factor (SH_FILLFACTOR = 0.9), always leaving at least 1 empty slot.
        ((cap * 9) / 10).min(cap - 1).max(1)
    }

    #[inline]
    fn hash_key(key: &K) -> u64 {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        hasher.finish()
    }
}
