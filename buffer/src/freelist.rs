//! PostgreSQL-style freelist, clock-sweep eviction, and ring buffers (`freelist.c`).
//!
//! Mirrors `BufferStrategyControl`, `StrategyGetBuffer()`, and
//! `BufferAccessStrategy` from `src/backend/storage/buffer/freelist.c`:
//! 1. If a [`BufferAccessStrategy`] ring buffer is supplied, attempt to reuse
//!    the next slot in its private ring (`GetBufferFromRing`) when the frame is
//!    unpinned and has `usage_count <= 1`.
//! 2. Otherwise pop an unused frame from `free_list` in `O(1)` if available.
//! 3. Otherwise sweep `next_victim_buffer` around `[0..nbuffers)`:
//!    - If `refcount == 0 && usage_count == 0`: claim (pin) the victim frame.
//!    - If `refcount == 0 && usage_count > 0`: decrement `usage_count` and advance.
//!    - If `refcount > 0`: skip pinned frames and advance.
//! 4. If every frame remains pinned after `nbuffers * (BM_MAX_USAGE_COUNT + 2)`
//!    steps, return `None` (no unpinned buffers available).
//!
//! Ring buffers prevent *sequential flooding*: a large sequential scan, bulk
//! write, or vacuum cycles through a small bounded ring of frames instead of
//! evicting hot working-set pages from the shared buffer pool.

use crate::desc::{BufferDesc, BM_MAX_USAGE_COUNT};
use crate::tag::BufferId;
use disk_manager::BLCKSZ;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Default ring size in bytes for `BAS_BULKREAD` (256 KiB, 32 × 8 KiB frames).
const BULKREAD_RING_BYTES: usize = 256 * 1024;

/// Default ring size in bytes for `BAS_BULKWRITE` (16 MiB, 2048 × 8 KiB frames).
const BULKWRITE_RING_BYTES: usize = 16 * 1024 * 1024;

/// Default ring size in bytes for `BAS_VACUUM` (256 KiB, 32 × 8 KiB frames).
const VACUUM_RING_BYTES: usize = 256 * 1024;

/// PostgreSQL-style buffer access strategy (`BufferAccessStrategyType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferAccessStrategyType {
    /// Normal shared clock-sweep replacement (`BAS_NORMAL`). No ring buffer.
    Normal,
    /// Large sequential scans (`BAS_BULKREAD`, 256 KiB ring).
    BulkRead,
    /// Bulk loads / table rewrites (`BAS_BULKWRITE`, 16 MiB ring).
    BulkWrite,
    /// Vacuum passes (`BAS_VACUUM`, 256 KiB ring).
    Vacuum,
}

/// Private ring buffer used to prevent sequential flooding (`BufferAccessStrategyData`).
///
/// Each sequential scan, bulk write, or vacuum creates its own strategy. The
/// ring holds up to `ring_size` frame IDs and recycles them in round-robin order
/// so the operation cannot sweep and evict hot pages across the whole pool.
#[derive(Debug, Clone)]
pub struct BufferAccessStrategy {
    btype: BufferAccessStrategyType,
    current: usize,
    current_was_in_ring: bool,
    buffers: Vec<Option<BufferId>>,
}

impl BufferAccessStrategy {
    /// Creates a ring buffer sized according to PostgreSQL's `GetAccessStrategy()`.
    ///
    /// Returns `None` for [`BufferAccessStrategyType::Normal`] or when
    /// `pool_size == 0`. For ring strategies, the default size is clamped to at
    /// most `pool_size / 8` (minimum `1`), matching PostgreSQL's safeguard
    /// against consuming too much of a small shared buffer pool.
    pub fn new(btype: BufferAccessStrategyType, pool_size: usize) -> Option<Self> {
        if pool_size == 0 {
            return None;
        }
        let target_bytes = match btype {
            BufferAccessStrategyType::Normal => return None,
            BufferAccessStrategyType::BulkRead => BULKREAD_RING_BYTES,
            BufferAccessStrategyType::BulkWrite => BULKWRITE_RING_BYTES,
            BufferAccessStrategyType::Vacuum => VACUUM_RING_BYTES,
        };
        let default_frames = target_bytes / BLCKSZ;
        let max_frames = (pool_size / 8).max(1);
        let ring_size = default_frames.min(max_frames);
        Self::with_size(btype, ring_size)
    }

    /// Creates a ring buffer with an explicit `ring_size`.
    ///
    /// Returns `None` for [`BufferAccessStrategyType::Normal`] or when
    /// `ring_size == 0`.
    pub fn with_size(btype: BufferAccessStrategyType, ring_size: usize) -> Option<Self> {
        if btype == BufferAccessStrategyType::Normal || ring_size == 0 {
            return None;
        }
        Some(Self {
            btype,
            current: 0,
            current_was_in_ring: false,
            buffers: vec![None; ring_size],
        })
    }

    /// Returns the strategy kind (`BAS_*`).
    pub fn strategy_type(&self) -> BufferAccessStrategyType {
        self.btype
    }

    /// Returns the number of slots in this ring buffer.
    pub fn ring_size(&self) -> usize {
        self.buffers.len()
    }

    /// Returns the index of the current ring slot.
    pub fn current_slot(&self) -> usize {
        self.current
    }

    /// Returns `true` if the most recent buffer returned by
    /// [`Self::get_buffer_from_ring`] came from this ring.
    pub fn current_was_in_ring(&self) -> bool {
        self.current_was_in_ring
    }

    /// Returns the current contents of all ring slots.
    pub fn slots(&self) -> &[Option<BufferId>] {
        &self.buffers
    }

    /// Attempts to claim the next reusable buffer from this ring
    /// (`GetBufferFromRing`).
    ///
    /// Advances `current` round-robin:
    /// - If the slot is empty (`None`), returns `None` so the caller allocates
    ///   a fresh frame and registers it with [`Self::add_buffer_to_ring`].
    /// - If the slot holds a [`BufferId`] that is currently unpinned with
    ///   `usage_count <= 1`, pins it (`refcount = 1`), marks
    ///   `current_was_in_ring = true`, and returns `Some(buf_id)`.
    /// - Otherwise (pinned or promoted to `usage_count > 1`), returns `None`
    ///   so the caller replaces the slot with a newly allocated frame.
    pub fn get_buffer_from_ring(&mut self, descs: &[BufferDesc]) -> Option<BufferId> {
        self.current += 1;
        if self.current >= self.buffers.len() {
            self.current = 0;
        }

        let buf_id = self.buffers[self.current];
        let Some(buf_id) = buf_id else {
            self.current_was_in_ring = false;
            return None;
        };

        if let Some(desc) = descs.get(buf_id) {
            if desc.try_pin_from_ring() {
                self.current_was_in_ring = true;
                return Some(buf_id);
            }
        }

        // Frame was pinned or became hot (usage_count > 1); fall back to normal
        // allocation and let the caller overwrite this slot.
        self.current_was_in_ring = false;
        None
    }

    /// Records `buf_id` in the current ring slot (`AddBufferToRing`).
    pub fn add_buffer_to_ring(&mut self, buf_id: BufferId) {
        self.buffers[self.current] = Some(buf_id);
    }

    /// Removes `buf_id` from the ring if it was just retrieved from it and this
    /// strategy is [`BufferAccessStrategyType::BulkRead`]
    /// (`StrategyRejectBuffer`).
    ///
    /// Used when a sequential scan receives a dirty ring buffer and refuses to
    /// issue synchronous disk writes, dropping that frame from its ring so the
    /// next allocation picks a clean frame instead.
    ///
    /// Returns `true` if the buffer was removed from the ring.
    pub fn reject_buffer(&mut self, buf_id: BufferId) -> bool {
        if self.btype != BufferAccessStrategyType::BulkRead {
            return false;
        }
        if self.current_was_in_ring && self.buffers[self.current] == Some(buf_id) {
            self.buffers[self.current] = None;
            self.current_was_in_ring = false;
            return true;
        }
        false
    }
}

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
        self.get_victim_with_strategy(descs, None)
    }

    /// Selects and pins a victim frame, consulting an optional
    /// [`BufferAccessStrategy`] ring buffer before falling back to the shared
    /// freelist and clock sweep (`StrategyGetBuffer` with `strategy != NULL`).
    ///
    /// When a ring buffer is provided:
    /// 1. First attempts `strategy.get_buffer_from_ring(descs)` to recycle an
    ///    unpinned, low-usage (`usage_count <= 1`) frame already in the ring.
    /// 2. If the ring slot is empty, pinned, or hot (`usage_count > 1`), falls
    ///    back to the shared freelist / clock sweep.
    /// 3. Records the newly allocated frame in the current ring slot via
    ///    `strategy.add_buffer_to_ring(buf_id)`.
    pub fn get_victim_with_strategy(
        &self,
        descs: &[BufferDesc],
        strategy: Option<&mut BufferAccessStrategy>,
    ) -> Option<BufferId> {
        if self.nbuffers == 0 || descs.is_empty() {
            return None;
        }

        if let Some(strat) = strategy {
            if let Some(buf_id) = strat.get_buffer_from_ring(descs) {
                return Some(buf_id);
            }
            let buf_id = self.get_victim_shared(descs)?;
            strat.add_buffer_to_ring(buf_id);
            return Some(buf_id);
        }

        self.get_victim_shared(descs)
    }

    fn get_victim_shared(&self, descs: &[BufferDesc]) -> Option<BufferId> {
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
