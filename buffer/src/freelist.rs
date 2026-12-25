//! PostgreSQL-style freelist and clock-sweep eviction (`freelist.c`).
//!
//! Mirrors `BufferStrategyControl` and `StrategyGetBuffer()` from
//! `src/backend/storage/buffer/freelist.c`:
//! 1. Pop an unused frame from `free_list` in `O(1)` if available.
//! 2. Otherwise sweep `next_victim_buffer` around `[0..nbuffers)`:
//!    - If `refcount == 0 && usage_count == 0`: claim (pin) the victim frame.
//!    - If `refcount == 0 && usage_count > 0`: decrement `usage_count` and advance.
//!    - If `refcount > 0`: skip pinned frames and advance.
//! 3. If every frame remains pinned after `nbuffers * (BM_MAX_USAGE_COUNT + 2)`
//!    steps, return `None` (no unpinned buffers available).

use crate::desc::{BufferDesc, BM_MAX_USAGE_COUNT};
use crate::tag::BufferId;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Clock-sweep replacement controller mirroring `BufferStrategyControl`.
pub struct StrategyControl {
    next_victim_buffer: AtomicUsize,
    free_list: Mutex<Vec<BufferId>>,
    nbuffers: usize,
}

impl StrategyControl {
    /// Initializes a strategy controller with all frames `0..nbuffers` on the freelist.
    pub fn new(nbuffers: usize) -> Self {
        // Push in reverse so popping yields 0, 1, 2, ... in ascending order.
        let free_list = (0..nbuffers).rev().collect();
        Self {
            next_victim_buffer: AtomicUsize::new(0),
            free_list: Mutex::new(free_list),
            nbuffers,
        }
    }

    /// Returns the number of frames currently waiting on the freelist.
    pub fn free_list_len(&self) -> usize {
        self.free_list
            .lock()
            .expect("StrategyControl freelist poisoned")
            .len()
    }

    /// Returns the current clock-hand position (`next_victim_buffer % nbuffers`).
    pub fn clock_hand(&self) -> usize {
        if self.nbuffers == 0 {
            return 0;
        }
        self.next_victim_buffer.load(Ordering::Relaxed) % self.nbuffers
    }

    /// Pushes an invalidated buffer back onto the freelist (`StrategyFreeBuffer`).
    pub fn return_to_freelist(&self, buf_id: BufferId) {
        self.free_list
            .lock()
            .expect("StrategyControl freelist poisoned")
            .push(buf_id);
    }

    /// Selects and pins a free or evicted victim frame (`StrategyGetBuffer`).
    ///
    /// Returns `Some(buf_id)` with `refcount == 1` on success, or `None` if all
    /// frames are currently pinned.
    pub fn get_victim(&self, descs: &[BufferDesc]) -> Option<BufferId> {
        if self.nbuffers == 0 || descs.is_empty() {
            return None;
        }

        // Fast path: grab an unused buffer directly from the freelist.
        while let Some(buf_id) = self
            .free_list
            .lock()
            .expect("StrategyControl freelist poisoned")
            .pop()
        {
            if let Some(desc) = descs.get(buf_id) {
                if desc.try_pin_for_eviction() {
                    return Some(buf_id);
                }
            }
        }

        // Clock-sweep path: decrement usage counts until a refcount=0, usage=0 frame is found.
        let max_scans = self.nbuffers * (BM_MAX_USAGE_COUNT as usize + 2);
        for _ in 0..max_scans {
            let buf_id = self.next_victim_buffer.fetch_add(1, Ordering::Relaxed) % self.nbuffers;
            let desc = &descs[buf_id];

            if desc.try_pin_for_eviction() {
                return Some(buf_id);
            }
            let _ = desc.decrement_usage_count();
        }

        None
    }
}
