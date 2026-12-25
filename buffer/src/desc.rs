//! PostgreSQL-style `BufferDesc` metadata and atomic state word (`buf_internals.h`).
//!
//! Each frame in [`crate::blocks::BufferBlocks`] has a matching `BufferDesc`
//! holding its current [`BufferTag`] and a packed 32-bit atomic `state`:
//!
//! ```text
//! Bits    Width   Field
//! ------  ------  ---------------------------------------------------
//! 0..18   18      refcount     (pin count, 0..=262_143)
//! 18..22  4       usage_count  (clock-sweep counter, 0..=BM_MAX_USAGE_COUNT)
//! 22..32  10      status flags (BM_DIRTY, BM_VALID, BM_TAG_VALID, ...)
//! ```

use crate::tag::{BufferId, BufferTag};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::RwLock;

/// Bit mask for the 18-bit pin reference count (`BUF_REFCOUNT_MASK`).
pub const BUF_REFCOUNT_MASK: u32 = (1 << 18) - 1;

/// Bit shift for the 4-bit usage count (`BUF_USAGECOUNT_SHIFT`).
pub const BUF_USAGECOUNT_SHIFT: u32 = 18;

/// Value representing a single usage-count increment (`BUF_USAGECOUNT_ONE`).
pub const BUF_USAGECOUNT_ONE: u32 = 1 << BUF_USAGECOUNT_SHIFT;

/// Bit mask for the 4-bit usage count (`BUF_USAGECOUNT_MASK`).
pub const BUF_USAGECOUNT_MASK: u32 = 0x0F << BUF_USAGECOUNT_SHIFT;

/// Maximum `usage_count` used by PostgreSQL's clock-sweep algorithm (`BM_MAX_USAGE_COUNT`).
pub const BM_MAX_USAGE_COUNT: u32 = 5;

/// Flag: page contents have been modified and must be flushed before eviction.
pub const BM_DIRTY: u32 = 1 << 22;

/// Flag: frame contains a valid copy of the page identified by `tag`.
pub const BM_VALID: u32 = 1 << 23;

/// Flag: `tag` field holds a valid [`BufferTag`].
pub const BM_TAG_VALID: u32 = 1 << 24;

/// Flag: disk read or write I/O is currently in progress on this frame.
pub const BM_IO_IN_PROGRESS: u32 = 1 << 25;

/// Flag: most recent I/O operation on this frame failed.
pub const BM_IO_ERROR: u32 = 1 << 26;

/// Flag: frame was dirtied since the last write started.
pub const BM_JUST_DIRTIED: u32 = 1 << 27;

/// Flag: buffer belongs to a permanent (logged) relation.
pub const BM_PERMANENT: u32 = 1 << 29;

/// Per-frame descriptor mirroring PostgreSQL's `BufferDesc`.
pub struct BufferDesc {
    buf_id: BufferId,
    state: AtomicU32,
    tag: RwLock<Option<BufferTag>>,
}

impl BufferDesc {
    /// Initializes an empty descriptor for frame `buf_id` with zero pins, zero
    /// usage count, and no flags set.
    pub fn new(buf_id: BufferId) -> Self {
        Self {
            buf_id,
            state: AtomicU32::new(0),
            tag: RwLock::new(None),
        }
    }

    /// Returns the 0-based [`BufferId`] owned by this descriptor.
    pub fn buf_id(&self) -> BufferId {
        self.buf_id
    }

    /// Reads the raw packed 32-bit `state` word.
    pub fn raw_state(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }

    /// Returns the current pin count (`BUF_STATE_GET_REFCOUNT`).
    pub fn refcount(&self) -> u32 {
        self.raw_state() & BUF_REFCOUNT_MASK
    }

    /// Returns the current clock-sweep usage count (`BUF_STATE_GET_USAGECOUNT`).
    pub fn usage_count(&self) -> u32 {
        (self.raw_state() & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT
    }

    /// Returns the currently assigned [`BufferTag`], if any.
    pub fn tag(&self) -> Option<BufferTag> {
        *self.tag.read().expect("BufferDesc tag lock poisoned")
    }

    /// Assigns `tag` and sets `BM_TAG_VALID`.
    pub fn set_tag(&self, tag: BufferTag) {
        *self.tag.write().expect("BufferDesc tag lock poisoned") = Some(tag);
        self.state.fetch_or(BM_TAG_VALID, Ordering::Release);
    }

    /// Clears `tag` and unsets `BM_TAG_VALID` and `BM_VALID`.
    pub fn clear_tag(&self) {
        *self.tag.write().expect("BufferDesc tag lock poisoned") = None;
        self.state
            .fetch_and(!(BM_TAG_VALID | BM_VALID), Ordering::Release);
    }

    /// Atomically pins the buffer and bumps `usage_count` up to
    /// [`BM_MAX_USAGE_COUNT`] (mirrors PostgreSQL's `PinBuffer`).
    pub fn pin(&self) {
        let mut current = self.state.load(Ordering::Relaxed);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            assert!(refcount < BUF_REFCOUNT_MASK, "buffer refcount overflow");
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            let mut next = current + 1;
            if usage < BM_MAX_USAGE_COUNT {
                next += BUF_USAGECOUNT_ONE;
            }
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    /// Atomically unpins the buffer (mirrors PostgreSQL's `UnpinBuffer`).
    ///
    /// Panics if `refcount` is already zero.
    pub fn unpin(&self) {
        let mut current = self.state.load(Ordering::Relaxed);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            assert!(refcount > 0, "attempted to unpin buffer with refcount 0");
            let next = current - 1;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    /// Attempts to claim an unpinned, zero-usage frame for eviction by
    /// atomically incrementing `refcount` from `0` to `1`.
    pub fn try_pin_for_eviction(&self) -> bool {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            if refcount != 0 || usage != 0 {
                return false;
            }
            let next = current + 1;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    /// Attempts to reclaim a frame from a [`crate::freelist::BufferAccessStrategy`]
    /// ring buffer by atomically incrementing `refcount` from `0` to `1` if and
    /// only if `refcount == 0` and `usage_count <= 1`.
    ///
    /// Mirrors the eligibility check in PostgreSQL's `GetBufferFromRing()`:
    /// if another backend accessed the page enough to raise `usage_count` above
    /// `1`, the page is considered hot and must not be evicted by the ring.
    pub fn try_pin_from_ring(&self) -> bool {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            if refcount != 0 || usage > 1 {
                return false;
            }
            let next = current + 1;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    /// If unpinned and `usage_count > 0`, decrements `usage_count` by 1.
    ///
    /// Returns `true` if `usage_count` was decremented, `false` otherwise.
    pub fn decrement_usage_count(&self) -> bool {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            if refcount != 0 || usage == 0 {
                return false;
            }
            let next = current - BUF_USAGECOUNT_ONE;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    /// Sets `usage_count` to `1` if it is currently `0` (mirrors PostgreSQL's
    /// initial `usage_count = 1` when a freshly loaded page is placed into a
    /// buffer frame by `BufferAlloc`).
    pub fn ensure_min_usage_count(&self) {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            if usage >= 1 {
                return;
            }
            let next = current + BUF_USAGECOUNT_ONE;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    /// Returns `true` if `BM_DIRTY` is set.
    pub fn is_dirty(&self) -> bool {
        (self.raw_state() & BM_DIRTY) != 0
    }

    /// Sets `BM_DIRTY` and `BM_JUST_DIRTIED`.
    pub fn mark_dirty(&self) {
        self.state
            .fetch_or(BM_DIRTY | BM_JUST_DIRTIED, Ordering::Release);
    }

    /// Clears `BM_DIRTY` and `BM_JUST_DIRTIED` (after flushing to disk).
    pub fn clear_dirty(&self) {
        self.state
            .fetch_and(!(BM_DIRTY | BM_JUST_DIRTIED), Ordering::Release);
    }

    /// Returns `true` if `BM_VALID` is set.
    pub fn is_valid(&self) -> bool {
        (self.raw_state() & BM_VALID) != 0
    }

    /// Sets `BM_VALID`.
    pub fn mark_valid(&self) {
        self.state.fetch_or(BM_VALID, Ordering::Release);
    }

    /// Returns `true` if `BM_TAG_VALID` is set.
    pub fn has_valid_tag(&self) -> bool {
        (self.raw_state() & BM_TAG_VALID) != 0
    }

    /// Returns `true` if `flag` bits are all set in `state`.
    pub fn has_flag(&self, flag: u32) -> bool {
        (self.raw_state() & flag) == flag
    }
}
