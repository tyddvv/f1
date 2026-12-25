//! PostgreSQL-style Free Space Map (`_fsm` fork).
//!
//! Mirrors the core design from PostgreSQL's `src/backend/storage/freespace/`
//! (`freespace.c`, `fsmpage.c`, `fsm_internals.h`):
//! - Each heap page's remaining free space is quantized into a single `u8`
//!   category (`0..=255`), where each step represents `BLCKSZ / 256 = 32` bytes.
//! - Free-space values are rounded **down** when recorded so the FSM never
//!   overestimates available space; requested sizes are rounded **up** so any
//!   matching category is guaranteed to fit (modulo the 8-byte edge above 8160).
//! - Each 8 KiB FSM page (`ForkNumber::Fsm`) stores a binary max-heap tree of
//!   up to [`FSM_LEAF_NODES_PER_PAGE`] (`4069`) heap-page categories, allowing
//!   `O(log N)` (at most 12 steps) lookup and update per FSM page.
//!
//! On-disk layout of an 8 KiB FSM page:
//! ```text
//! +-----------------------------+  offset 0
//! | PageHeaderData (24 B)       |
//! +-----------------------------+  offset 24
//! | fp_next_slot (u32 LE, 4 B)  |
//! +-----------------------------+  offset 28
//! | Internal nodes (4095 B)     |  indices 0..4095   (max of children)
//! | Leaf nodes     (4069 B)     |  indices 4095..8164 (1 byte per heap page)
//! +-----------------------------+  BLCKSZ (8192)
//! ```

use crate::disk_manager::DiskManager;
use crate::page::{Page, BLCKSZ, PAGE_HEADER_SIZE};
use crate::relfile::{BlockNumber, ForkNumber, RelFileLocator};
use std::io;

/// Number of quantized free-space categories (`0..=255`).
pub const FSM_CATEGORIES: usize = 256;

/// Bytes per free-space category (`8192 / 256 = 32` bytes).
pub const FSM_CAT_STEP: usize = BLCKSZ / FSM_CATEGORIES;

/// Byte offset of `fp_next_slot` inside an 8 KiB FSM page.
const FSM_NEXT_SLOT_OFFSET: usize = PAGE_HEADER_SIZE;

/// Byte size of `fp_next_slot`.
const FSM_NEXT_SLOT_SIZE: usize = 4;

/// Byte offset where the binary max-tree (`fp_nodes`) begins.
const FSM_NODES_OFFSET: usize = FSM_NEXT_SLOT_OFFSET + FSM_NEXT_SLOT_SIZE;

/// Total tree nodes (internal + leaf) stored in a single 8 KiB FSM page (`8164`).
pub const FSM_NODES_PER_PAGE: usize = BLCKSZ - FSM_NODES_OFFSET;

/// Number of internal (non-leaf) nodes in the binary max-tree (`4095`).
pub const FSM_NON_LEAF_NODES_PER_PAGE: usize = (BLCKSZ / 2) - 1;

/// Number of heap pages tracked by a single 8 KiB FSM page (`4069`).
pub const FSM_LEAF_NODES_PER_PAGE: usize = FSM_NODES_PER_PAGE - FSM_NON_LEAF_NODES_PER_PAGE;

/// Quantizes available free space (in bytes) into an FSM category (`0..=255`).
///
/// Rounds **down** so the FSM never overestimates a page's free space.
pub const fn fsm_space_avail_to_cat(avail: usize) -> u8 {
    let cat = avail / FSM_CAT_STEP;
    if cat > 255 {
        255
    } else {
        cat as u8
    }
}

/// Quantizes required free space (in bytes) into the minimum FSM category (`1..=255`).
///
/// Rounds **up** so any page with `avail_cat >= needed_cat` has at least
/// `needed` bytes available (for all `needed <= 255 * FSM_CAT_STEP`).
pub const fn fsm_space_needed_to_cat(needed: usize) -> u8 {
    if needed == 0 {
        return 1;
    }
    let cat = needed.div_ceil(FSM_CAT_STEP);
    if cat > 255 {
        255
    } else {
        cat as u8
    }
}

/// Converts an FSM category back into the conservative lower-bound free bytes.
pub const fn fsm_cat_to_avail(cat: u8) -> usize {
    cat as usize * FSM_CAT_STEP
}

/// Wrapper around an 8 KiB [`Page`] formatted as a PostgreSQL FSM binary max-tree.
#[derive(Clone, Debug)]
pub struct FsmPage {
    page: Page,
}

impl Default for FsmPage {
    fn default() -> Self {
        Self::new()
    }
}

impl FsmPage {
    /// Creates an empty 8 KiB FSM page with all categories initialized to `0`.
    pub fn new() -> Self {
        Self { page: Page::new() }
    }

    /// Wraps a raw 8 KiB [`Page`] read from the `_fsm` fork.
    pub fn from_page(page: Page) -> Self {
        Self { page }
    }

    /// Consumes the wrapper and returns the underlying [`Page`].
    pub fn into_page(self) -> Page {
        self.page
    }

    /// Returns a reference to the underlying [`Page`].
    pub fn as_page(&self) -> &Page {
        &self.page
    }

    /// Returns a mutable reference to the underlying [`Page`].
    pub fn as_page_mut(&mut self) -> &mut Page {
        &mut self.page
    }

    /// Reads the `fp_next_slot` hint stored in the FSM page header area.
    pub fn next_slot(&self) -> u32 {
        let bytes = &self.page.as_bytes()
            [FSM_NEXT_SLOT_OFFSET..FSM_NEXT_SLOT_OFFSET + FSM_NEXT_SLOT_SIZE];
        u32::from_le_bytes(bytes.try_into().unwrap())
    }

    /// Writes `fp_next_slot` into the FSM page.
    pub fn set_next_slot(&mut self, slot: u32) {
        let mut raw = *self.page.as_bytes();
        raw[FSM_NEXT_SLOT_OFFSET..FSM_NEXT_SLOT_OFFSET + FSM_NEXT_SLOT_SIZE]
            .copy_from_slice(&slot.to_le_bytes());
        self.page = Page::from_bytes(raw);
    }

    /// Returns the maximum free-space category across all slots on this FSM page.
    pub fn root_avail(&self) -> u8 {
        self.node(0)
    }

    /// Returns the recorded free-space category for a 0-based leaf `slot`.
    pub fn get_avail(&self, slot: usize) -> u8 {
        if slot >= FSM_LEAF_NODES_PER_PAGE {
            return 0;
        }
        self.node(FSM_NON_LEAF_NODES_PER_PAGE + slot)
    }

    /// Updates the free-space category for `slot` and bubbles the max up to the root.
    ///
    /// Returns `true` if the stored category changed, `false` if it was already `cat`.
    pub fn set_avail(&mut self, slot: usize, cat: u8) -> bool {
        assert!(
            slot < FSM_LEAF_NODES_PER_PAGE,
            "FSM slot {slot} out of bounds (max {})",
            FSM_LEAF_NODES_PER_PAGE - 1
        );

        let mut idx = FSM_NON_LEAF_NODES_PER_PAGE + slot;
        if self.node(idx) == cat {
            return false;
        }

        let mut raw = *self.page.as_bytes();
        raw[FSM_NODES_OFFSET + idx] = cat;

        while idx > 0 {
            let parent = (idx - 1) / 2;
            let left = 2 * parent + 1;
            let right = 2 * parent + 2;

            let lval = if left < FSM_NODES_PER_PAGE {
                raw[FSM_NODES_OFFSET + left]
            } else {
                0
            };
            let rval = if right < FSM_NODES_PER_PAGE {
                raw[FSM_NODES_OFFSET + right]
            } else {
                0
            };

            let new_max = lval.max(rval);
            if raw[FSM_NODES_OFFSET + parent] == new_max {
                break;
            }
            raw[FSM_NODES_OFFSET + parent] = new_max;
            idx = parent;
        }

        self.page = Page::from_bytes(raw);
        true
    }

    /// Searches the binary max-tree for the lowest-numbered leaf slot whose
    /// category is at least `min_cat`.
    ///
    /// Runs in `O(log N)` (at most 12 node comparisons). Returns `None` if no
    /// slot on this page has enough free space.
    pub fn search_avail(&mut self, min_cat: u8) -> Option<u16> {
        if min_cat == 0 || self.root_avail() < min_cat {
            return None;
        }

        let mut idx = 0usize;
        while idx < FSM_NON_LEAF_NODES_PER_PAGE {
            let left = 2 * idx + 1;
            let right = 2 * idx + 2;

            if left < FSM_NODES_PER_PAGE && self.node(left) >= min_cat {
                idx = left;
            } else if right < FSM_NODES_PER_PAGE && self.node(right) >= min_cat {
                idx = right;
            } else {
                return None;
            }
        }

        let slot = (idx - FSM_NON_LEAF_NODES_PER_PAGE) as u16;
        let next = ((slot as usize + 1) % FSM_LEAF_NODES_PER_PAGE) as u32;
        self.set_next_slot(next);
        Some(slot)
    }

    /// Recomputes all internal max-tree nodes bottom-up from the leaf categories.
    pub fn rebuild_tree(&mut self) {
        let mut raw = *self.page.as_bytes();
        for parent in (0..FSM_NON_LEAF_NODES_PER_PAGE).rev() {
            let left = 2 * parent + 1;
            let right = 2 * parent + 2;
            let lval = if left < FSM_NODES_PER_PAGE {
                raw[FSM_NODES_OFFSET + left]
            } else {
                0
            };
            let rval = if right < FSM_NODES_PER_PAGE {
                raw[FSM_NODES_OFFSET + right]
            } else {
                0
            };
            raw[FSM_NODES_OFFSET + parent] = lval.max(rval);
        }
        self.page = Page::from_bytes(raw);
    }

    #[inline]
    fn node(&self, idx: usize) -> u8 {
        self.page.as_bytes()[FSM_NODES_OFFSET + idx]
    }
}

/// Maps a heap `BlockNumber` to `(fsm_page_block, slot_within_fsm_page)`.
pub const fn heap_block_to_fsm_location(heap_block: BlockNumber) -> (BlockNumber, usize) {
    let per_page = FSM_LEAF_NODES_PER_PAGE as u32;
    (heap_block / per_page, (heap_block % per_page) as usize)
}

/// Searches the relation's `_fsm` fork for a heap block with at least
/// `space_needed` bytes of free space (mirrors `GetPageWithFreeSpace`).
///
/// Returns `Ok(None)` if the `_fsm` fork does not exist or no recorded page
/// has enough free space.
pub fn get_page_with_free_space(
    dm: &DiskManager,
    locator: RelFileLocator,
    space_needed: usize,
) -> io::Result<Option<BlockNumber>> {
    if !dm.exists(locator, ForkNumber::Fsm) {
        return Ok(None);
    }

    let min_cat = fsm_space_needed_to_cat(space_needed);
    let fsm_blocks = dm.nblocks(locator, ForkNumber::Fsm)?;

    for fsm_block in 0..fsm_blocks {
        let page = dm.read_page(locator, ForkNumber::Fsm, fsm_block)?;
        let mut fsm_page = FsmPage::from_page(page);
        if let Some(slot) = fsm_page.search_avail(min_cat) {
            let heap_block = fsm_block * FSM_LEAF_NODES_PER_PAGE as u32 + slot as u32;
            return Ok(Some(heap_block));
        }
    }

    Ok(None)
}

/// Records the current free space (in bytes) of `heap_block` in the relation's
/// `_fsm` fork (mirrors `RecordPageWithFreeSpace`).
///
/// Creates and extends the `_fsm` fork automatically if needed.
pub fn record_page_with_free_space(
    dm: &DiskManager,
    locator: RelFileLocator,
    heap_block: BlockNumber,
    space_avail: usize,
) -> io::Result<()> {
    if !dm.exists(locator, ForkNumber::Fsm) {
        dm.create_relation(locator, ForkNumber::Fsm)?;
    }

    let (fsm_block, slot) = heap_block_to_fsm_location(heap_block);
    let mut existing_fsm_blocks = dm.nblocks(locator, ForkNumber::Fsm)?;

    while existing_fsm_blocks <= fsm_block {
        let mut empty = Page::new();
        empty.set_checksum();
        dm.extend_page(locator, ForkNumber::Fsm, existing_fsm_blocks, &empty)?;
        existing_fsm_blocks += 1;
    }

    let page = dm.read_page(locator, ForkNumber::Fsm, fsm_block)?;
    let mut fsm_page = FsmPage::from_page(page);
    let cat = fsm_space_avail_to_cat(space_avail);

    if fsm_page.set_avail(slot, cat) {
        let mut updated = fsm_page.into_page();
        updated.set_checksum();
        dm.write_page(locator, ForkNumber::Fsm, fsm_block, &updated)?;
    }

    Ok(())
}

/// Returns the recorded lower-bound free space (in bytes) for `heap_block`
/// from the `_fsm` fork (mirrors `GetRecordedFreeSpace`).
pub fn get_recorded_free_space(
    dm: &DiskManager,
    locator: RelFileLocator,
    heap_block: BlockNumber,
) -> io::Result<usize> {
    if !dm.exists(locator, ForkNumber::Fsm) {
        return Ok(0);
    }

    let (fsm_block, slot) = heap_block_to_fsm_location(heap_block);
    let fsm_blocks = dm.nblocks(locator, ForkNumber::Fsm)?;
    if fsm_block >= fsm_blocks {
        return Ok(0);
    }

    let page = dm.read_page(locator, ForkNumber::Fsm, fsm_block)?;
    let fsm_page = FsmPage::from_page(page);
    Ok(fsm_cat_to_avail(fsm_page.get_avail(slot)))
}

/// Scans every block of `ForkNumber::Main` and rebuilds the `_fsm` fork with
/// each page's actual `free_space()`.
pub fn rebuild_fsm(dm: &DiskManager, locator: RelFileLocator) -> io::Result<()> {
    if !dm.exists(locator, ForkNumber::Main) {
        return Ok(());
    }

    let main_blocks = dm.nblocks(locator, ForkNumber::Main)?;
    if main_blocks == 0 {
        return Ok(());
    }

    if !dm.exists(locator, ForkNumber::Fsm) {
        dm.create_relation(locator, ForkNumber::Fsm)?;
    }

    let per_page = FSM_LEAF_NODES_PER_PAGE as u32;
    let needed_fsm_pages = main_blocks.div_ceil(per_page);

    for fsm_block in 0..needed_fsm_pages {
        let mut fsm_page = FsmPage::new();
        let start_heap = fsm_block * per_page;
        let end_heap = (start_heap + per_page).min(main_blocks);

        for heap_block in start_heap..end_heap {
            let page = dm.read_page(locator, ForkNumber::Main, heap_block)?;
            let slot = (heap_block - start_heap) as usize;
            fsm_page.set_avail(slot, fsm_space_avail_to_cat(page.free_space()));
        }

        let mut raw_page = fsm_page.into_page();
        raw_page.set_checksum();
        let existing = dm.nblocks(locator, ForkNumber::Fsm)?;
        if fsm_block < existing {
            dm.write_page(locator, ForkNumber::Fsm, fsm_block, &raw_page)?;
        } else {
            dm.extend_page(locator, ForkNumber::Fsm, fsm_block, &raw_page)?;
        }
    }

    Ok(())
}
