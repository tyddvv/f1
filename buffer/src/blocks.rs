//! PostgreSQL-style `BufferBlocks` frame pool (`buf_init.c` / `bufmgr.h`).
//!
//! Stores `nbuffers` fixed-size 8 KiB ([`BLCKSZ`]) page frames indexed by
//! 0-based [`BufferId`], mirroring `BufferGetBlock(buf)` in PostgreSQL.
//!
//! Each frame is protected by its own `RwLock<Box<Page>>`, allowing concurrent
//! readers on the same frame and conflict-free reads/writes across different
//! frames with zero `unsafe` code (`unsafe_code = "forbid"`).

use crate::tag::BufferId;
use disk_manager::{Page, BLCKSZ};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Fixed-capacity array of 8 KiB page frames indexed by [`BufferId`].
///
/// Mirrors PostgreSQL's `BufferBlocks` array initialized in `InitBufferPool()`.
pub struct BufferBlocks {
    frames: Vec<RwLock<Box<Page>>>,
}

impl BufferBlocks {
    /// Allocates `nbuffers` empty 8 KiB page frames (`InitBufferPool`).
    pub fn new(nbuffers: usize) -> Self {
        let mut frames = Vec::with_capacity(nbuffers);
        for _ in 0..nbuffers {
            frames.push(RwLock::new(Box::new(Page::new())));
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

    /// Acquires a shared read guard for the page stored at `buf_id`.
    ///
    /// Panics if `buf_id >= self.len()`.
    pub fn read(&self, buf_id: BufferId) -> RwLockReadGuard<'_, Box<Page>> {
        self.frames[buf_id]
            .read()
            .expect("BufferBlocks frame lock poisoned")
    }

    /// Acquires an exclusive write guard for the page stored at `buf_id`.
    ///
    /// Panics if `buf_id >= self.len()`.
    pub fn write(&self, buf_id: BufferId) -> RwLockWriteGuard<'_, Box<Page>> {
        self.frames[buf_id]
            .write()
            .expect("BufferBlocks frame lock poisoned")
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
