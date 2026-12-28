//! PostgreSQL-style Lehman-Yao B-link tree (`nbtree`) implementation.
//!
//! Built directly on top of [`BufferPoolManager`] and 8 KiB slotted [`Page`]s,
//! following Philip Lehman and S. Bing Yao's 1981 *"Efficient Locking for
//! Concurrent Operations on B-Trees"* and PostgreSQL's `src/backend/access/nbtree/`:
//!
//! - **Lock-free descent (no lock coupling):** Searches read one page at a time
//!   without holding parent locks. If a concurrent split moved the target key to
//!   a newly created right sibling, the reader compares `target >= high_key` and
//!   follows `btpo_next` (the Lehman-Yao `right_link`).
//! - **Bottom-up, left-to-right latching:** Mutations lock leaf pages first,
//!   move right if needed, split into a new right sibling, link `left -> right`
//!   before updating the parent, and only then propagate the separator upward.
//!   This strict locking order prevents deadlocks.
//! - **Bidirectional leaf & internal sibling links:** Supports both forward
//!   (`btpo_next`) and backward (`btpo_prev`) range scans.
//! - **Unique-ified `(key, ctid)` ordering:** Duplicate keys are natively
//!   supported and deterministically ordered by heap [`ItemPointer`].

use crate::btree::page::{
    bt_truncate, decode_internal_page, decode_leaf_page, decode_metapage, encode_metapage,
    new_empty_btree_page, read_opaque, write_opaque, BTPageOpaque, BTreeMetaData, CompositeKey,
    DecodedInternalPage, DecodedLeafPage, InternalEntry, BTP_LEAF, BTP_ROOT, BTREE_METAPAGE,
    BTREE_VERSION, INVALID_BLOCK, MAX_KEY_SIZE,
};
use buffer::{BufferError, BufferPoolManager, BufferTag};
use common::sync::{LWLock, LWLockTranche};
use disk_manager::{BlockNumber, ForkNumber, ItemPointer, Page, RelFileLocator};
use std::fmt;

/// Errors returned by [`BTreeIndex`] operations.
#[derive(Debug)]
pub enum BTreeError {
    /// Underlying buffer pool or disk I/O failure.
    Buffer(BufferError),
    /// Metapage magic, version, or flags were invalid.
    CorruptMetapage,
    /// A B-tree page failed structural decoding or invariant checks.
    CorruptPage(BlockNumber),
    /// Key exceeded [`MAX_KEY_SIZE`].
    KeyTooLarge {
        /// Actual byte length of the key.
        len: usize,
        /// Maximum supported byte length.
        max: usize,
    },
}

impl fmt::Display for BTreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(err) => write!(f, "b-tree buffer error: {err}"),
            Self::CorruptMetapage => write!(f, "corrupt b-tree metapage"),
            Self::CorruptPage(blk) => write!(f, "corrupt b-tree page at block {blk}"),
            Self::KeyTooLarge { len, max } => {
                write!(f, "b-tree key too large ({len} bytes, max {max} bytes)")
            }
        }
    }
}

impl std::error::Error for BTreeError {}

impl From<BufferError> for BTreeError {
    fn from(err: BufferError) -> Self {
        Self::Buffer(err)
    }
}

/// On-disk Lehman-Yao B-link tree index backed by [`BufferPoolManager`].
///
/// Uses PostgreSQL's `nbtree` latching discipline:
/// - Per-page `BufferContent` [`LWLock`]s via [`buffer::BufferBlocks`]
///   (`LW_SHARED` during lock-free descent and scans, `LW_EXCLUSIVE` on leaf
///   mutations and splits, with left-to-right lock coupling across `btpo_next`).
/// - `extend_lock` [`LWLock`] serializing relation extension during page splits.
pub struct BTreeIndex<'a> {
    bpm: &'a BufferPoolManager,
    locator: RelFileLocator,
    /// Serializes relation extension (`extend_relation`) so concurrent splits
    /// always allocate distinct block numbers.
    extend_lock: LWLock,
}

impl<'a> BTreeIndex<'a> {
    /// Initializes a new on-disk Lehman-Yao B-link tree at `locator`:
    /// - Block `0`: metapage (`BTP_META`)
    /// - Block `1`: initial empty root leaf page (`BTP_LEAF | BTP_ROOT`)
    pub fn create(
        bpm: &'a BufferPoolManager,
        locator: RelFileLocator,
    ) -> Result<Self, BTreeError> {
        let dm = bpm.disk_manager();
        if !dm.exists(locator, ForkNumber::Main) {
            dm.create_relation(locator, ForkNumber::Main)
                .map_err(BufferError::Io)?;
        }

        let meta = BTreeMetaData {
            version: BTREE_VERSION,
            root: 1,
            level: 0,
            fastroot: 1,
            fastlevel: 0,
            num_tuples: 0,
        };

        // Block 0: metapage.
        let meta_page = encode_metapage(&meta);
        let (_, meta_buf) = bpm.extend_relation(locator, ForkNumber::Main, meta_page, None)?;
        bpm.unpin_buffer(meta_buf, true)?;

        // Block 1: initial empty root leaf page.
        let root_page = new_empty_btree_page(BTPageOpaque {
            btpo_prev: INVALID_BLOCK,
            btpo_next: INVALID_BLOCK,
            btpo_level: 0,
            btpo_flags: BTP_LEAF | BTP_ROOT,
            btpo_cycleid: 0,
        });
        let (_, root_buf) = bpm.extend_relation(locator, ForkNumber::Main, root_page, None)?;
        bpm.unpin_buffer(root_buf, true)?;

        Ok(Self {
            bpm,
            locator,
            extend_lock: LWLock::new(LWLockTranche::Custom("BTreeExtension")),
        })
    }

    /// Opens an existing B-link tree at `locator` and validates its metapage.
    pub fn open(bpm: &'a BufferPoolManager, locator: RelFileLocator) -> Result<Self, BTreeError> {
        let index = Self {
            bpm,
            locator,
            extend_lock: LWLock::new(LWLockTranche::Custom("BTreeExtension")),
        };
        let _ = index.read_meta()?;
        Ok(index)
    }

    /// Returns a reference to the relation-extension [`LWLock`].
    pub fn extension_latch(&self) -> &LWLock {
        &self.extend_lock
    }

    /// Reads a consistent snapshot of the metapage (Block 0).
    pub fn read_meta(&self) -> Result<BTreeMetaData, BTreeError> {
        let tag = BufferTag::new(self.locator, ForkNumber::Main, BTREE_METAPAGE);
        let buf_id = self.bpm.read_buffer(tag)?;
        let res = {
            let guard = self.bpm.blocks().read(buf_id);
            decode_metapage(&guard).ok_or(BTreeError::CorruptMetapage)
        };
        self.bpm.unpin_buffer(buf_id, false)?;
        res
    }

    /// Inserts `(key, ctid)` into the B-link tree.
    ///
    /// If the exact `(key, ctid)` pair already exists, this is a no-op.
    /// Duplicate `key` values with distinct `ctid`s are stored in ascending
    /// `(key, ctid)` order.
    pub fn insert(&self, key: &[u8], ctid: ItemPointer) -> Result<(), BTreeError> {
        if key.len() > MAX_KEY_SIZE {
            return Err(BTreeError::KeyTooLarge {
                len: key.len(),
                max: MAX_KEY_SIZE,
            });
        }

        let target = CompositeKey::new(key.to_vec(), ctid);
        let (leaf_blk, mut stack) = self.descend_to_leaf(&target)?;

        // Acquire exclusive BufferContent LWLock on the candidate leaf, moving
        // right via `btpo_next` with PostgreSQL `_bt_moveright` left-to-right
        // lock coupling if concurrent splits moved `target` past this page's high key.
        let mut cur_blk = leaf_blk;
        let mut cur_buf = self
            .bpm
            .read_buffer(BufferTag::new(self.locator, ForkNumber::Main, cur_blk))?;
        let mut cur_guard = self.bpm.blocks().write(cur_buf);

        loop {
            let mut leaf = decode_leaf_page(&cur_guard).ok_or(BTreeError::CorruptPage(cur_blk))?;

            // Lehman-Yao move-right check with exclusive lock coupling:
            // acquire right sibling's LWLock BEFORE releasing current page's LWLock.
            if let Some(hk) = &leaf.high_key {
                if target >= *hk && leaf.opaque.btpo_next != INVALID_BLOCK {
                    let next_blk = leaf.opaque.btpo_next;
                    let next_buf = self.bpm.read_buffer(BufferTag::new(
                        self.locator,
                        ForkNumber::Main,
                        next_blk,
                    ))?;
                    let next_guard = self.bpm.blocks().write(next_buf);
                    drop(cur_guard);
                    self.bpm.unpin_buffer(cur_buf, false)?;
                    cur_blk = next_blk;
                    cur_buf = next_buf;
                    cur_guard = next_guard;
                    continue;
                }
            }

            let action = self.apply_leaf_insert(&mut cur_guard, &mut leaf, &target, cur_blk)?;
            drop(cur_guard);

            match action {
                LeafInsertAction::AlreadyExists => {
                    self.bpm.unpin_buffer(cur_buf, false)?;
                    return Ok(());
                }
                LeafInsertAction::Inserted => {
                    self.bpm.unpin_buffer(cur_buf, true)?;
                    self.adjust_num_tuples(1)?;
                    return Ok(());
                }
                LeafInsertAction::Split {
                    left_blk,
                    left_level,
                    right_blk,
                    old_right_blk,
                    split_key,
                } => {
                    self.bpm.unpin_buffer(cur_buf, true)?;
                    // Update `old_right.btpo_prev = right_blk` if there was a right sibling.
                    if old_right_blk != INVALID_BLOCK {
                        self.update_prev_link(old_right_blk, right_blk)?;
                    }
                    // Propagate `(split_key -> right_blk)` into the parent level.
                    self.insert_into_parent(
                        &mut stack,
                        left_blk,
                        left_level,
                        split_key,
                        right_blk,
                    )?;
                    self.adjust_num_tuples(1)?;
                    return Ok(());
                }
            }
        }
    }

    /// Searches for all heap [`ItemPointer`]s matching `key` exactly.
    ///
    /// Uses lock-free Lehman-Yao descent (no parent locks held) and follows
    /// `btpo_next` across leaf boundaries with shared `BufferContent` [`LWLock`]
    /// lock coupling when duplicate keys span pages.
    pub fn search(&self, key: &[u8]) -> Result<Vec<ItemPointer>, BTreeError> {
        let lower = CompositeKey::lower_bound(key);
        let (mut cur_blk, _) = self.descend_to_leaf(&lower)?;
        let mut results = Vec::new();

        if cur_blk == INVALID_BLOCK {
            return Ok(results);
        }

        let mut cur_buf = self
            .bpm
            .read_buffer(BufferTag::new(self.locator, ForkNumber::Main, cur_blk))?;
        let mut cur_guard = self.bpm.blocks().read(cur_buf);

        loop {
            let leaf = decode_leaf_page(&cur_guard).ok_or(BTreeError::CorruptPage(cur_blk))?;

            // Move right if concurrent splits pushed `lower` past high key.
            let next_action = if let Some(hk) = &leaf.high_key {
                if lower >= *hk && leaf.opaque.btpo_next != INVALID_BLOCK {
                    Some(leaf.opaque.btpo_next)
                } else {
                    collect_matching_on_leaf(&leaf, key, &mut results)
                }
            } else {
                collect_matching_on_leaf(&leaf, key, &mut results)
            };

            if let Some(next_blk) = next_action {
                // Shared left-to-right lock coupling across leaf siblings.
                let next_buf = self.bpm.read_buffer(BufferTag::new(
                    self.locator,
                    ForkNumber::Main,
                    next_blk,
                ))?;
                let next_guard = self.bpm.blocks().read(next_buf);
                drop(cur_guard);
                self.bpm.unpin_buffer(cur_buf, false)?;
                cur_blk = next_blk;
                cur_buf = next_buf;
                cur_guard = next_guard;
            } else {
                drop(cur_guard);
                self.bpm.unpin_buffer(cur_buf, false)?;
                break;
            }
        }

        Ok(results)
    }

    /// Performs an inclusive forward range scan over `[start, end]`, returning
    /// `(key, ctid)` pairs in ascending `(key, ctid)` order using shared
    /// `BufferContent` [`LWLock`] lock coupling along `btpo_next`.
    ///
    /// Passing `None` for `start` scans from the beginning of the index;
    /// passing `None` for `end` scans through the end of the index.
    pub fn range_scan(
        &self,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
    ) -> Result<Vec<(Vec<u8>, ItemPointer)>, BTreeError> {
        if let (Some(s), Some(e)) = (start, end) {
            if s > e {
                return Ok(Vec::new());
            }
        }

        let mut cur_blk = match start {
            Some(s) => self.descend_to_leaf(&CompositeKey::lower_bound(s))?.0,
            None => self.descend_leftmost_leaf()?,
        };

        let mut results = Vec::new();
        if cur_blk == INVALID_BLOCK {
            return Ok(results);
        }

        let mut cur_buf = self
            .bpm
            .read_buffer(BufferTag::new(self.locator, ForkNumber::Main, cur_blk))?;
        let mut cur_guard = self.bpm.blocks().read(cur_buf);

        loop {
            let leaf = decode_leaf_page(&cur_guard).ok_or(BTreeError::CorruptPage(cur_blk))?;

            let next_blk = if let Some(s) = start {
                let lower = CompositeKey::lower_bound(s);
                if let Some(hk) = &leaf.high_key {
                    if lower >= *hk && leaf.opaque.btpo_next != INVALID_BLOCK {
                        Some(leaf.opaque.btpo_next)
                    } else {
                        collect_range_forward(&leaf, start, end, &mut results)
                    }
                } else {
                    collect_range_forward(&leaf, start, end, &mut results)
                }
            } else {
                collect_range_forward(&leaf, start, end, &mut results)
            };

            if let Some(blk) = next_blk {
                // Shared left-to-right lock coupling across leaf siblings.
                let next_buf = self.bpm.read_buffer(BufferTag::new(
                    self.locator,
                    ForkNumber::Main,
                    blk,
                ))?;
                let next_guard = self.bpm.blocks().read(next_buf);
                drop(cur_guard);
                self.bpm.unpin_buffer(cur_buf, false)?;
                cur_blk = blk;
                cur_buf = next_buf;
                cur_guard = next_guard;
            } else {
                drop(cur_guard);
                self.bpm.unpin_buffer(cur_buf, false)?;
                break;
            }
        }

        Ok(results)
    }

    /// Performs an inclusive backward range scan over `[start, end]`, returning
    /// `(key, ctid)` pairs in descending `(key, ctid)` order by walking
    /// `btpo_prev` sibling pointers.
    pub fn reverse_range_scan(
        &self,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
    ) -> Result<Vec<(Vec<u8>, ItemPointer)>, BTreeError> {
        if let (Some(s), Some(e)) = (start, end) {
            if s > e {
                return Ok(Vec::new());
            }
        }

        let mut cur_blk = match end {
            Some(e) => {
                let upper = CompositeKey::upper_bound(e);
                let (mut blk, _) = self.descend_to_leaf(&upper)?;
                // Walk right until `upper < high_key` or rightmost leaf.
                loop {
                    let tag = BufferTag::new(self.locator, ForkNumber::Main, blk);
                    let buf_id = self.bpm.read_buffer(tag)?;
                    let move_right = {
                        let guard = self.bpm.blocks().read(buf_id);
                        let leaf = decode_leaf_page(&guard).ok_or(BTreeError::CorruptPage(blk))?;
                        leaf.high_key
                            .as_ref()
                            .filter(|hk| upper >= **hk && leaf.opaque.btpo_next != INVALID_BLOCK)
                            .map(|_| leaf.opaque.btpo_next)
                    };
                    self.bpm.unpin_buffer(buf_id, false)?;
                    match move_right {
                        Some(next) => blk = next,
                        None => break blk,
                    }
                }
            }
            None => self.descend_rightmost_leaf()?,
        };

        let mut results = Vec::new();
        while cur_blk != INVALID_BLOCK {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;

            let prev_blk = {
                let guard = self.bpm.blocks().read(buf_id);
                let leaf = decode_leaf_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;

                let mut hit_lower_bound = false;
                for entry in leaf.entries.iter().rev() {
                    if let Some(e) = end {
                        if entry.key.as_slice() > e {
                            continue;
                        }
                    }
                    if let Some(s) = start {
                        if entry.key.as_slice() < s {
                            hit_lower_bound = true;
                            break;
                        }
                    }
                    results.push((entry.key.clone(), entry.ctid));
                }

                if hit_lower_bound || leaf.opaque.btpo_prev == INVALID_BLOCK {
                    None
                } else {
                    Some(leaf.opaque.btpo_prev)
                }
            };

            self.bpm.unpin_buffer(buf_id, false)?;
            match prev_blk {
                Some(blk) => cur_blk = blk,
                None => break,
            }
        }

        Ok(results)
    }

    /// Deletes the exact `(key, ctid)` entry from its leaf page.
    ///
    /// Returns `Ok(true)` if the entry was found and removed, or `Ok(false)` if
    /// it was not present.
    pub fn delete(&self, key: &[u8], ctid: ItemPointer) -> Result<bool, BTreeError> {
        let target = CompositeKey::new(key.to_vec(), ctid);
        let (mut cur_blk, _) = self.descend_to_leaf(&target)?;

        loop {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;

            let outcome = {
                let mut guard = self.bpm.blocks().write(buf_id);
                let mut leaf =
                    decode_leaf_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;

                if let Some(hk) = &leaf.high_key {
                    if target >= *hk && leaf.opaque.btpo_next != INVALID_BLOCK {
                        DeleteOutcome::MoveRight(leaf.opaque.btpo_next)
                    } else if let Ok(idx) = leaf.entries.binary_search(&target) {
                        leaf.entries.remove(idx);
                        **guard = leaf.encode();
                        DeleteOutcome::Deleted
                    } else {
                        DeleteOutcome::NotFound
                    }
                } else if let Ok(idx) = leaf.entries.binary_search(&target) {
                    leaf.entries.remove(idx);
                    **guard = leaf.encode();
                    DeleteOutcome::Deleted
                } else {
                    DeleteOutcome::NotFound
                }
            };

            match outcome {
                DeleteOutcome::MoveRight(next_blk) => {
                    self.bpm.unpin_buffer(buf_id, false)?;
                    cur_blk = next_blk;
                }
                DeleteOutcome::NotFound => {
                    self.bpm.unpin_buffer(buf_id, false)?;
                    return Ok(false);
                }
                DeleteOutcome::Deleted => {
                    self.bpm.unpin_buffer(buf_id, true)?;
                    self.adjust_num_tuples(-1)?;
                    return Ok(true);
                }
            }
        }
    }

    /// Verifies structural B-link tree invariants across every level (similar
    /// to PostgreSQL's `amcheck` / `bt_index_check`):
    /// - Valid checksums and opaque flags on every reachable page
    /// - Strictly ascending `(key, ctid)` order within every page
    /// - Every entry on a non-rightmost page is strictly `< high_key`
    /// - Every entry on the right sibling is `>= left.high_key`
    /// - Bidirectional sibling links (`left.next == right` and `right.prev == left`)
    /// - Total leaf entry count matches `meta.num_tuples`
    pub fn verify_invariants(&self) -> Result<(), BTreeError> {
        let meta = self.read_meta()?;
        let mut level_leftmost = meta.root;
        let mut expected_level = meta.level;
        let mut counted_leaf_tuples = 0u64;

        loop {
            let mut cur_blk = level_leftmost;
            let mut prev_blk = INVALID_BLOCK;
            let mut prev_high_key: Option<CompositeKey> = None;
            let mut next_level_leftmost = INVALID_BLOCK;

            while cur_blk != INVALID_BLOCK {
                let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
                let buf_id = self.bpm.read_buffer(tag)?;

                let (next_blk, high_key) = {
                    let guard = self.bpm.blocks().read(buf_id);
                    if !guard.verify_checksum() {
                        return Err(BTreeError::CorruptPage(cur_blk));
                    }
                    let opaque = read_opaque(&guard);
                    if opaque.btpo_level != expected_level || opaque.btpo_prev != prev_blk {
                        return Err(BTreeError::CorruptPage(cur_blk));
                    }

                    if opaque.is_leaf() {
                        let leaf =
                            decode_leaf_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;
                        for pair in leaf.entries.windows(2) {
                            if pair[0] >= pair[1] {
                                return Err(BTreeError::CorruptPage(cur_blk));
                            }
                        }
                        if let Some(prev_hk) = &prev_high_key {
                            if let Some(first) = leaf.entries.first() {
                                if first < prev_hk {
                                    return Err(BTreeError::CorruptPage(cur_blk));
                                }
                            }
                        }
                        if let Some(hk) = &leaf.high_key {
                            if let Some(last) = leaf.entries.last() {
                                if last >= hk {
                                    return Err(BTreeError::CorruptPage(cur_blk));
                                }
                            }
                        }
                        counted_leaf_tuples += leaf.entries.len() as u64;
                        (leaf.opaque.btpo_next, leaf.high_key)
                    } else {
                        let internal =
                            decode_internal_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;
                        if internal.entries.is_empty() || internal.entries[0].key.is_some() {
                            return Err(BTreeError::CorruptPage(cur_blk));
                        }
                        if next_level_leftmost == INVALID_BLOCK {
                            next_level_leftmost = internal.entries[0].child;
                        }
                        for pair in internal.entries[1..].windows(2) {
                            if pair[0].key >= pair[1].key {
                                return Err(BTreeError::CorruptPage(cur_blk));
                            }
                        }
                        if let Some(hk) = &internal.high_key {
                            if let Some(Some(last_sep)) = internal.entries.last().map(|e| &e.key) {
                                if last_sep >= hk {
                                    return Err(BTreeError::CorruptPage(cur_blk));
                                }
                            }
                        }
                        (internal.opaque.btpo_next, internal.high_key)
                    }
                };

                self.bpm.unpin_buffer(buf_id, false)?;
                prev_blk = cur_blk;
                prev_high_key = high_key;
                cur_blk = next_blk;
            }

            if expected_level == 0 {
                break;
            }
            if next_level_leftmost == INVALID_BLOCK {
                return Err(BTreeError::CorruptMetapage);
            }
            level_leftmost = next_level_leftmost;
            expected_level -= 1;
        }

        if counted_leaf_tuples != meta.num_tuples {
            return Err(BTreeError::CorruptMetapage);
        }

        Ok(())
    }

    /// Lock-free Lehman-Yao descent from root to the leaf page responsible for
    /// `target`, returning `(leaf_blkno, internal_stack)`.
    fn descend_to_leaf(
        &self,
        target: &CompositeKey,
    ) -> Result<(BlockNumber, Vec<BlockNumber>), BTreeError> {
        let meta = self.read_meta()?;
        let mut cur_blk = meta.root;
        let mut stack = Vec::new();

        loop {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;

            let step = {
                let guard = self.bpm.blocks().read(buf_id);
                let opaque = read_opaque(&guard);
                if opaque.is_leaf() {
                    DescentStep::ReachedLeaf(cur_blk)
                } else {
                    let internal =
                        decode_internal_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;
                    if let Some(hk) = &internal.high_key {
                        if target >= hk && internal.opaque.btpo_next != INVALID_BLOCK {
                            DescentStep::MoveRight(internal.opaque.btpo_next)
                        } else {
                            DescentStep::Descend {
                                parent: cur_blk,
                                child: internal.find_child(target),
                            }
                        }
                    } else {
                        DescentStep::Descend {
                            parent: cur_blk,
                            child: internal.find_child(target),
                        }
                    }
                }
            };

            self.bpm.unpin_buffer(buf_id, false)?;

            match step {
                DescentStep::ReachedLeaf(leaf) => return Ok((leaf, stack)),
                DescentStep::MoveRight(next) => cur_blk = next,
                DescentStep::Descend { parent, child } => {
                    stack.push(parent);
                    cur_blk = child;
                }
            }
        }
    }

    /// Descends from root to the leftmost leaf page via `-infinity` downlinks.
    fn descend_leftmost_leaf(&self) -> Result<BlockNumber, BTreeError> {
        let meta = self.read_meta()?;
        let mut cur_blk = meta.root;

        loop {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;
            let next_child = {
                let guard = self.bpm.blocks().read(buf_id);
                let opaque = read_opaque(&guard);
                if opaque.is_leaf() {
                    None
                } else {
                    let internal =
                        decode_internal_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;
                    Some(internal.entries[0].child)
                }
            };
            self.bpm.unpin_buffer(buf_id, false)?;

            match next_child {
                Some(child) => cur_blk = child,
                None => return Ok(cur_blk),
            }
        }
    }

    /// Descends from root to the rightmost leaf page, following `btpo_next` if
    /// concurrent splits extended the right edge.
    fn descend_rightmost_leaf(&self) -> Result<BlockNumber, BTreeError> {
        let meta = self.read_meta()?;
        let mut cur_blk = meta.root;

        loop {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;
            let step = {
                let guard = self.bpm.blocks().read(buf_id);
                let opaque = read_opaque(&guard);
                if opaque.btpo_next != INVALID_BLOCK {
                    RightmostStep::MoveRight(opaque.btpo_next)
                } else if opaque.is_leaf() {
                    RightmostStep::Done(cur_blk)
                } else {
                    let internal =
                        decode_internal_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;
                    let last_child = internal
                        .entries
                        .last()
                        .ok_or(BTreeError::CorruptPage(cur_blk))?
                        .child;
                    RightmostStep::Descend(last_child)
                }
            };
            self.bpm.unpin_buffer(buf_id, false)?;

            match step {
                RightmostStep::MoveRight(next) | RightmostStep::Descend(next) => cur_blk = next,
                RightmostStep::Done(leaf) => return Ok(leaf),
            }
        }
    }

    /// Re-descends from the current root down to `target_level` to locate the
    /// parent page when a concurrent root split invalidated our saved stack.
    fn find_page_at_level(
        &self,
        target_level: u32,
        key: &CompositeKey,
    ) -> Result<BlockNumber, BTreeError> {
        let meta = self.read_meta()?;
        let mut cur_blk = meta.root;

        loop {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;
            let step = {
                let guard = self.bpm.blocks().read(buf_id);
                let opaque = read_opaque(&guard);
                if opaque.btpo_level == target_level {
                    LevelSearchStep::Found(cur_blk)
                } else {
                    let internal =
                        decode_internal_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;
                    if let Some(hk) = &internal.high_key {
                        if key >= hk && internal.opaque.btpo_next != INVALID_BLOCK {
                            LevelSearchStep::MoveRight(internal.opaque.btpo_next)
                        } else {
                            LevelSearchStep::Descend(internal.find_child(key))
                        }
                    } else {
                        LevelSearchStep::Descend(internal.find_child(key))
                    }
                }
            };
            self.bpm.unpin_buffer(buf_id, false)?;

            match step {
                LevelSearchStep::Found(blk) => return Ok(blk),
                LevelSearchStep::MoveRight(next) | LevelSearchStep::Descend(next) => cur_blk = next,
            }
        }
    }

    fn apply_leaf_insert(
        &self,
        guard: &mut Page,
        leaf: &mut DecodedLeafPage,
        target: &CompositeKey,
        left_blk: BlockNumber,
    ) -> Result<LeafInsertAction, BTreeError> {
        match leaf.entries.binary_search(target) {
            Ok(_) => return Ok(LeafInsertAction::AlreadyExists),
            Err(idx) => leaf.entries.insert(idx, target.clone()),
        }

        if leaf.fits_on_page() {
            *guard = leaf.encode();
            return Ok(LeafInsertAction::Inserted);
        }

        // Split the leaf roughly in half by byte size and apply PostgreSQL
        // `_bt_truncate` suffix truncation to the separator / high key.
        let split_idx = choose_leaf_split_index(&leaf.entries);
        let right_entries = leaf.entries.split_off(split_idx);
        let split_key = bt_truncate(
            leaf.entries.last().expect("left split half is non-empty"),
            &right_entries[0],
        );

        let old_right_blk = leaf.opaque.btpo_next;
        let old_high_key = leaf.high_key.take();
        let left_level = leaf.opaque.btpo_level;

        // Allocate the new right sibling first so `left -> right` is immediately valid.
        let right_leaf = DecodedLeafPage {
            opaque: BTPageOpaque {
                btpo_prev: left_blk,
                btpo_next: old_right_blk,
                btpo_level: left_level,
                btpo_flags: BTP_LEAF,
                btpo_cycleid: 0,
            },
            high_key: old_high_key,
            entries: right_entries,
        };
        let right_blk = self.allocate_page(right_leaf.encode())?;

        // Update left page in-place while still holding its write lock:
        // link `left.btpo_next = right_blk`, set `high_key = split_key`,
        // and clear `BTP_ROOT` if it was the root.
        leaf.opaque.btpo_next = right_blk;
        leaf.opaque.btpo_flags &= !BTP_ROOT;
        leaf.high_key = Some(split_key.clone());
        *guard = leaf.encode();

        Ok(LeafInsertAction::Split {
            left_blk,
            left_level,
            right_blk,
            old_right_blk,
            split_key,
        })
    }

    /// Propagates `(split_key -> right_blk)` into the parent level, splitting
    /// internal pages upward and creating a new root if necessary.
    fn insert_into_parent(
        &self,
        stack: &mut Vec<BlockNumber>,
        mut left_blk: BlockNumber,
        mut left_level: u32,
        mut split_key: CompositeKey,
        mut right_blk: BlockNumber,
    ) -> Result<(), BTreeError> {
        loop {
            let parent_blk = if let Some(p) = stack.pop() {
                p
            } else {
                // We believe `left_blk` was the root. Lock metapage to check.
                if self.try_install_new_root(left_blk, left_level, &split_key, right_blk)? {
                    return Ok(());
                }
                // Another thread split the root concurrently; locate our actual parent.
                self.find_page_at_level(left_level + 1, &split_key)?
            };

            let mut cur_blk = parent_blk;
            let split_result = loop {
                let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
                let buf_id = self.bpm.read_buffer(tag)?;

                let action = {
                    let mut guard = self.bpm.blocks().write(buf_id);
                    let mut internal =
                        decode_internal_page(&guard).ok_or(BTreeError::CorruptPage(cur_blk))?;

                    if let Some(hk) = &internal.high_key {
                        if split_key >= *hk && internal.opaque.btpo_next != INVALID_BLOCK {
                            InternalInsertAction::MoveRight(internal.opaque.btpo_next)
                        } else {
                            self.apply_internal_insert(
                                &mut guard,
                                &mut internal,
                                &split_key,
                                right_blk,
                                cur_blk,
                            )?
                        }
                    } else {
                        self.apply_internal_insert(
                            &mut guard,
                            &mut internal,
                            &split_key,
                            right_blk,
                            cur_blk,
                        )?
                    }
                };

                match action {
                    InternalInsertAction::MoveRight(next_blk) => {
                        self.bpm.unpin_buffer(buf_id, false)?;
                        cur_blk = next_blk;
                    }
                    InternalInsertAction::Inserted => {
                        self.bpm.unpin_buffer(buf_id, true)?;
                        break None;
                    }
                    InternalInsertAction::Split {
                        parent_left_blk,
                        parent_level,
                        parent_right_blk,
                        old_right_blk,
                        promoted_key,
                    } => {
                        self.bpm.unpin_buffer(buf_id, true)?;
                        if old_right_blk != INVALID_BLOCK {
                            self.update_prev_link(old_right_blk, parent_right_blk)?;
                        }
                        break Some((
                            parent_left_blk,
                            parent_level,
                            promoted_key,
                            parent_right_blk,
                        ));
                    }
                }
            };

            match split_result {
                None => return Ok(()),
                Some((new_left, new_level, promoted, new_right)) => {
                    left_blk = new_left;
                    left_level = new_level;
                    split_key = promoted;
                    right_blk = new_right;
                }
            }
        }
    }

    fn apply_internal_insert(
        &self,
        guard: &mut Page,
        internal: &mut DecodedInternalPage,
        sep_key: &CompositeKey,
        right_child: BlockNumber,
        left_blk: BlockNumber,
    ) -> Result<InternalInsertAction, BTreeError> {
        let pos = 1 + internal.entries[1..].partition_point(|e| {
            e.key
                .as_ref()
                .is_some_and(|existing| existing < sep_key)
        });
        internal
            .entries
            .insert(pos, InternalEntry::separator(sep_key.clone(), right_child));

        if internal.fits_on_page() {
            *guard = internal.encode();
            return Ok(InternalInsertAction::Inserted);
        }

        // Split the internal page: `entries[split_idx]`'s key is promoted to the
        // parent (and becomes left's high key), while its child becomes the right
        // page's leftmost `-infinity` downlink.
        let split_idx = choose_internal_split_index(&internal.entries);
        let mut right_entries = internal.entries.split_off(split_idx);
        let promoted_entry = right_entries[0].clone();
        let promoted_key = promoted_entry
            .key
            .ok_or(BTreeError::CorruptPage(left_blk))?;
        right_entries[0] = InternalEntry::minus_inf(promoted_entry.child);

        let old_right_blk = internal.opaque.btpo_next;
        let old_high_key = internal.high_key.take();
        let parent_level = internal.opaque.btpo_level;

        let right_internal = DecodedInternalPage {
            opaque: BTPageOpaque {
                btpo_prev: left_blk,
                btpo_next: old_right_blk,
                btpo_level: parent_level,
                btpo_flags: 0,
                btpo_cycleid: 0,
            },
            high_key: old_high_key,
            entries: right_entries,
        };
        let parent_right_blk = self.allocate_page(right_internal.encode())?;

        internal.opaque.btpo_next = parent_right_blk;
        internal.opaque.btpo_flags &= !BTP_ROOT;
        internal.high_key = Some(promoted_key.clone());
        *guard = internal.encode();

        Ok(InternalInsertAction::Split {
            parent_left_blk: left_blk,
            parent_level,
            parent_right_blk,
            old_right_blk,
            promoted_key,
        })
    }

    /// Atomically installs a new root page above `(left_blk, right_blk)` if
    /// `left_blk` is still the root recorded in the metapage.
    fn try_install_new_root(
        &self,
        left_blk: BlockNumber,
        left_level: u32,
        split_key: &CompositeKey,
        right_blk: BlockNumber,
    ) -> Result<bool, BTreeError> {
        let tag = BufferTag::new(self.locator, ForkNumber::Main, BTREE_METAPAGE);
        let buf_id = self.bpm.read_buffer(tag)?;

        let installed = {
            let mut guard = self.bpm.blocks().write(buf_id);
            let mut meta = decode_metapage(&guard).ok_or(BTreeError::CorruptMetapage)?;
            if meta.root == left_blk {
                let new_level = left_level + 1;
                let new_root = DecodedInternalPage {
                    opaque: BTPageOpaque {
                        btpo_prev: INVALID_BLOCK,
                        btpo_next: INVALID_BLOCK,
                        btpo_level: new_level,
                        btpo_flags: BTP_ROOT,
                        btpo_cycleid: 0,
                    },
                    high_key: None,
                    entries: vec![
                        InternalEntry::minus_inf(left_blk),
                        InternalEntry::separator(split_key.clone(), right_blk),
                    ],
                };
                let new_root_blk = self.allocate_page(new_root.encode())?;
                meta.root = new_root_blk;
                meta.level = new_level;
                meta.fastroot = new_root_blk;
                meta.fastlevel = new_level;
                **guard = encode_metapage(&meta);
                true
            } else {
                false
            }
        };

        self.bpm.unpin_buffer(buf_id, installed)?;
        Ok(installed)
    }

    fn allocate_page(&self, page: Page) -> Result<BlockNumber, BTreeError> {
        let _guard = self.extend_lock.acquire_exclusive();
        let (tag, buf_id) =
            self.bpm
                .extend_relation(self.locator, ForkNumber::Main, page, None)?;
        self.bpm.unpin_buffer(buf_id, true)?;
        Ok(tag.block_num)
    }

    fn update_prev_link(
        &self,
        target_blk: BlockNumber,
        new_prev: BlockNumber,
    ) -> Result<(), BTreeError> {
        let tag = BufferTag::new(self.locator, ForkNumber::Main, target_blk);
        let buf_id = self.bpm.read_buffer(tag)?;
        {
            let mut guard = self.bpm.blocks().write(buf_id);
            let mut opaque = read_opaque(&guard);
            opaque.btpo_prev = new_prev;
            write_opaque(&mut guard, opaque);
            guard.set_checksum();
        }
        self.bpm.unpin_buffer(buf_id, true)?;
        Ok(())
    }

    fn adjust_num_tuples(&self, delta: i64) -> Result<(), BTreeError> {
        let tag = BufferTag::new(self.locator, ForkNumber::Main, BTREE_METAPAGE);
        let buf_id = self.bpm.read_buffer(tag)?;
        {
            let mut guard = self.bpm.blocks().write(buf_id);
            let mut meta = decode_metapage(&guard).ok_or(BTreeError::CorruptMetapage)?;
            if delta >= 0 {
                meta.num_tuples = meta.num_tuples.saturating_add(delta.unsigned_abs());
            } else {
                meta.num_tuples = meta.num_tuples.saturating_sub(delta.unsigned_abs());
            }
            **guard = encode_metapage(&meta);
        }
        self.bpm.unpin_buffer(buf_id, true)?;
        Ok(())
    }
}

enum DescentStep {
    ReachedLeaf(BlockNumber),
    MoveRight(BlockNumber),
    Descend {
        parent: BlockNumber,
        child: BlockNumber,
    },
}

enum RightmostStep {
    MoveRight(BlockNumber),
    Descend(BlockNumber),
    Done(BlockNumber),
}

enum LevelSearchStep {
    Found(BlockNumber),
    MoveRight(BlockNumber),
    Descend(BlockNumber),
}

enum LeafInsertAction {
    AlreadyExists,
    Inserted,
    Split {
        left_blk: BlockNumber,
        left_level: u32,
        right_blk: BlockNumber,
        old_right_blk: BlockNumber,
        split_key: CompositeKey,
    },
}

enum InternalInsertAction {
    MoveRight(BlockNumber),
    Inserted,
    Split {
        parent_left_blk: BlockNumber,
        parent_level: u32,
        parent_right_blk: BlockNumber,
        old_right_blk: BlockNumber,
        promoted_key: CompositeKey,
    },
}

enum DeleteOutcome {
    MoveRight(BlockNumber),
    Deleted,
    NotFound,
}

fn collect_matching_on_leaf(
    leaf: &DecodedLeafPage,
    key: &[u8],
    out: &mut Vec<ItemPointer>,
) -> Option<BlockNumber> {
    let start = leaf.entries.partition_point(|e| e.key.as_slice() < key);
    for entry in &leaf.entries[start..] {
        if entry.key.as_slice() == key {
            out.push(entry.ctid);
        } else {
            return None;
        }
    }
    // Duplicate keys might spill into the right sibling if `high_key.key == key`.
    if leaf.opaque.btpo_next != INVALID_BLOCK
        && leaf
            .high_key
            .as_ref()
            .is_some_and(|hk| hk.key.as_slice() <= key)
    {
        Some(leaf.opaque.btpo_next)
    } else {
        None
    }
}

fn collect_range_forward(
    leaf: &DecodedLeafPage,
    start: Option<&[u8]>,
    end: Option<&[u8]>,
    out: &mut Vec<(Vec<u8>, ItemPointer)>,
) -> Option<BlockNumber> {
    let first_idx = match start {
        Some(s) => leaf.entries.partition_point(|e| e.key.as_slice() < s),
        None => 0,
    };

    for entry in &leaf.entries[first_idx..] {
        if let Some(e) = end {
            if entry.key.as_slice() > e {
                return None;
            }
        }
        out.push((entry.key.clone(), entry.ctid));
    }

    if leaf.opaque.btpo_next == INVALID_BLOCK {
        return None;
    }
    if let (Some(e), Some(hk)) = (end, &leaf.high_key) {
        if hk.key.as_slice() > e {
            return None;
        }
    }
    Some(leaf.opaque.btpo_next)
}

fn choose_leaf_split_index(entries: &[CompositeKey]) -> usize {
    let total: usize = entries.iter().map(CompositeKey::encoded_leaf_len).sum();
    let half = total / 2;
    let mut acc = 0usize;
    for (i, e) in entries.iter().enumerate() {
        acc += e.encoded_leaf_len();
        if acc >= half && i > 0 && i < entries.len() {
            return i;
        }
    }
    entries.len() / 2
}

fn choose_internal_split_index(entries: &[InternalEntry]) -> usize {
    let total: usize = entries.iter().map(InternalEntry::encoded_len).sum();
    let half = total / 2;
    let mut acc = 0usize;
    for (i, e) in entries.iter().enumerate() {
        acc += e.encoded_len();
        // `i` must be in `1..entries.len()` so left keeps `entries[0]` (-inf)
        // and right gets at least `entries[i]` (which becomes right's -inf).
        if acc >= half && i >= 1 && i < entries.len() {
            return i;
        }
    }
    (entries.len() / 2).max(1)
}
