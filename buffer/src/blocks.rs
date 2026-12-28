//! PostgreSQL-style `BufferBlocks` frame pool (`buf_init.c` / `bufmgr.h`).
//!
//! Stores `nbuffers` fixed-size 8 KiB ([`BLCKSZ`]) page frames indexed by
//! 0-based [`BufferId`], mirroring `BufferGetBlock(buf)` in PostgreSQL.
//!
//! Each frame is protected by its own 128-byte cache-line padded PostgreSQL
//! [`LWLockPadded`] (`LWLockTranche::BufferContent`) — matching PostgreSQL's
//! `BufferDesc.content_lock` — allowing concurrent shared readers via the
//! lock-free atomic fast path and sleeping contended writers/readers on their
//! per-backend `PGSemaphore` with zero `unsafe` code (`unsafe_code = "forbid"`).

use crate::tag::BufferId;
use common::sync::{LWLock, LWLockGuard, LWLockMode, LWLockPadded, LWLockTranche};
use disk_manager::{Page, BLCKSZ};
use std::ops::{Deref, DerefMut};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

struct BufferFrame {
    /// PostgreSQL buffer content latch (`BufferDesc.content_lock`).
    latch: LWLockPadded,
    /// Page payload accessed strictly while holding `latch`.
    page: RwLock<Box<Page>>,
}

/// Shared (`LWLockMode::Shared`) read guard for a buffered 8 KiB page frame.
///
/// Drops the inner page borrow *before* releasing the [`LWLockGuard`] so
/// queued waiters only wake after the borrow has ended.
pub struct BufferFrameReadGuard<'a> {
    guard: RwLockReadGuard<'a, Box<Page>>,
    _latch: LWLockGuard<'a>,
}

impl Deref for BufferFrameReadGuard<'_> {
    type Target = Box<Page>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

/// Exclusive (`LWLockMode::Exclusive`) write guard for a buffered 8 KiB page frame.
///
/// Drops the inner page borrow *before* releasing the [`LWLockGuard`] so
/// queued waiters only wake after mutations are completely visible.
pub struct BufferFrameWriteGuard<'a> {
    guard: RwLockWriteGuard<'a, Box<Page>>,
    _latch: LWLockGuard<'a>,
}

impl Deref for BufferFrameWriteGuard<'_> {
    type Target = Box<Page>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl DerefMut for BufferFrameWriteGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

/// Fixed-capacity array of 8 KiB page frames indexed by [`BufferId`].
///
/// Mirrors PostgreSQL's `BufferBlocks` array initialized in `InitBufferPool()`,
/// with per-frame [`LWLockPadded`] content latches (`BufferContent`).
pub struct BufferBlocks {
    frames: Vec<BufferFrame>,
}

impl BufferBlocks {
    /// Allocates `nbuffers` empty 8 KiB page frames (`InitBufferPool`).
    pub fn new(nbuffers: usize) -> Self {
        let mut frames = Vec::with_capacity(nbuffers);
        for _ in 0..nbuffers {
            frames.push(BufferFrame {
                latch: LWLockPadded::new(LWLockTranche::BufferContent),
                page: RwLock::new(Box::new(Page::new())),
            });
        }
        Self { frames }
    }

    /// Returns the total number of frames in the pool (`NBuffers`).
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Returns `true` if the pool contains zero frames.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Returns total page memory managed by this pool (`nbuffers * BLCKSZ`).
    pub fn total_bytes(&self) -> usize {
        self.frames.len() * BLCKSZ
    }

    /// Returns a reference to the PostgreSQL [`LWLock`] content latch for
    /// `buf_id` (for telemetry and diagnostics).
    pub fn latch(&self, buf_id: BufferId) -> &LWLock {
        &self.frames[buf_id].latch
    }

    /// Acquires a shared (`LWLockMode::Shared`) content latch and read guard
    /// for the page stored at `buf_id` (`LockBuffer(buf, BUFFER_LOCK_SHARE)`).
    ///
    /// Panics if `buf_id >= self.len()`.
    pub fn read(&self, buf_id: BufferId) -> BufferFrameReadGuard<'_> {
        let frame = &self.frames[buf_id];
        let latch = frame.latch.acquire_shared();
        let guard = frame
            .page
            .read()
            .expect("BufferBlocks frame lock poisoned");
        BufferFrameReadGuard {
            guard,
            _latch: latch,
        }
    }

    /// Non-blocking attempt to acquire a shared content latch for `buf_id`
    /// (`ConditionalLockBufferForCleanup` / `LWLockConditionalAcquire`).
    pub fn try_read(&self, buf_id: BufferId) -> Option<BufferFrameReadGuard<'_>> {
        let frame = &self.frames[buf_id];
        let latch = frame.latch.conditional_acquire(LWLockMode::Shared)?;
        let guard = frame
            .page
            .read()
            .expect("BufferBlocks frame lock poisoned");
        Some(BufferFrameReadGuard {
            guard,
            _latch: latch,
        })
    }

    /// Acquires an exclusive (`LWLockMode::Exclusive`) content latch and write
    /// guard for the page stored at `buf_id` (`LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE)`).
    ///
    /// Panics if `buf_id >= self.len()`.
    pub fn write(&self, buf_id: BufferId) -> BufferFrameWriteGuard<'_> {
        let frame = &self.frames[buf_id];
        let latch = frame.latch.acquire_exclusive();
        let guard = frame
            .page
            .write()
            .expect("BufferBlocks frame lock poisoned");
        BufferFrameWriteGuard {
            guard,
            _latch: latch,
        }
    }

    /// Non-blocking attempt to acquire an exclusive content latch for `buf_id`
    /// (`ConditionalLockBuffer`).
    pub fn try_write(&self, buf_id: BufferId) -> Option<BufferFrameWriteGuard<'_>> {
        let frame = &self.frames[buf_id];
        let latch = frame.latch.conditional_acquire(LWLockMode::Exclusive)?;
        let guard = frame
            .page
            .write()
            .expect("BufferBlocks frame lock poisoned");
        Some(BufferFrameWriteGuard {
            guard,
            _latch: latch,
        })
    }

    /// Copies the 8 KiB page currently stored at `buf_id`.
    pub fn copy_page_out(&self, buf_id: BufferId) -> Page {
        let guard = self.read(buf_id);
        (**guard).clone()
    }

    /// Replaces the contents of frame `buf_id` with `page`.
    pub fn load_page(&self, buf_id: BufferId, page: Page) {
        let mut guard = self.write(buf_id);
        **guard = page;
    }

    /// Resets frame `buf_id` to a fresh empty 8 KiB page.
    pub fn clear_frame(&self, buf_id: BufferId) {
        self.load_page(buf_id, Page::new());
    }
}
