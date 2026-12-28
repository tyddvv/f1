//! On-disk page formats for PostgreSQL-style Lehman-Yao B-link trees (`nbtree`).
//!
//! Layout mirrors `src/include/access/nbtree.h`:
//! - **Block 0 (Metapage):** Stores [`BTREE_MAGIC`], format version, root block
//!   number and level, fastroot block number and level, and tuple count.
//! - **Internal & Leaf Pages:** Standard 8 KiB slotted [`Page`]s with a 16-byte
//!   [`BTPageOpaque`] trailer at `pd_special = BLCKSZ - 16`:
//!   - `btpo_prev`: left sibling block number ([`INVALID_BLOCK`] if leftmost)
//!   - `btpo_next`: right sibling block number — the Lehman-Yao `right_link`
//!     ([`INVALID_BLOCK`] if rightmost)
//!   - `btpo_level`: tree level (`0` = leaf, `> 0` = internal)
//!   - `btpo_flags`: `BTP_LEAF`, `BTP_ROOT`, `BTP_DELETED`, `BTP_META`, etc.
//!   - `btpo_cycleid`: vacuum cycle ID
//! - **High Key (`Offset 1`):** On every non-rightmost page (`btpo_next != INVALID_BLOCK`),
//!   slot 1 holds the **high key** — the exclusive upper bound for all keys on
//!   the page (equal to the minimum key of the right sibling).
//! - **Unique-ified Keys (PG 12+):** All index entries are totally ordered by
//!   `(key_bytes, ctid.block, ctid.offset)`, giving unambiguous duplicate handling
//!   and strict `< high_key` invariants during concurrent splits.

use disk_manager::{BlockNumber, ItemPointer, Page, BLCKSZ, ITEM_ID_SIZE, PAGE_HEADER_SIZE};
use std::cmp::Ordering;

/// PostgreSQL's `BTREE_MAGIC` constant identifying a B-tree metapage.
pub const BTREE_MAGIC: u32 = 0x0005_3162;

/// PostgreSQL's `BTREE_VERSION` (version 4 introduced TID tie-breaking & deduplication).
pub const BTREE_VERSION: u32 = 4;

/// Block number of the B-tree metapage (`BTREE_METAPAGE`).
pub const BTREE_METAPAGE: BlockNumber = 0;

/// Sentinel block number meaning "no sibling / no page" (`P_NONE`).
pub const INVALID_BLOCK: BlockNumber = u32::MAX;

/// Page flag: leaf page (`BTP_LEAF`).
pub const BTP_LEAF: u16 = 1 << 0;

/// Page flag: root page (`BTP_ROOT`).
pub const BTP_ROOT: u16 = 1 << 1;

/// Page flag: deleted page (`BTP_DELETED`).
pub const BTP_DELETED: u16 = 1 << 2;

/// Page flag: metapage (`BTP_META`).
pub const BTP_META: u16 = 1 << 3;

/// Page flag: half-dead page (`BTP_HALF_DEAD`).
pub const BTP_HALF_DEAD: u16 = 1 << 4;

/// Byte size of [`BTPageOpaque`] stored in `pd_special` at the end of every page.
pub const BT_OPAQUE_SIZE: usize = 16;

/// `pd_special` offset for B-tree leaf and internal pages.
pub const BT_PAGE_SPECIAL: usize = BLCKSZ - BT_OPAQUE_SIZE;

/// Maximum usable payload space on a single B-tree page (excluding header and opaque trailer).
pub const BT_USABLE_PAGE_SPACE: usize = BT_PAGE_SPECIAL - PAGE_HEADER_SIZE;

/// Maximum key length in bytes, mirroring PostgreSQL's `BTMaxItemSize` rule so
/// at least 3 entries always fit on a single 8 KiB page and splits always succeed.
pub const MAX_KEY_SIZE: usize = (BT_USABLE_PAGE_SPACE / 3) - INTERNAL_ITEM_OVERHEAD - ITEM_ID_SIZE;

/// Serialized header overhead for a leaf or high-key item:
/// `ctid.block (4) + ctid.offset (2) + key_len (2)`.
pub const LEAF_ITEM_OVERHEAD: usize = 8;

/// Serialized header overhead for an internal item:
/// `child_blkno (4) + ctid.block (4) + ctid.offset (2) + flags (1) + key_len (2)`.
pub const INTERNAL_ITEM_OVERHEAD: usize = 13;

/// Internal item flag indicating the leftmost `-infinity` downlink.
const ITEM_FLAG_MINUS_INF: u8 = 1;

/// Byte offset where metapage fields start (immediately after `PageHeaderData`).
const META_OFFSET: usize = PAGE_HEADER_SIZE;

/// Total-ordered composite key `(key_bytes, ctid)` mirroring PostgreSQL 12+
/// `nbtree` heap-TID tie-breaking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositeKey {
    /// Raw index key bytes compared lexicographically.
    pub key: Vec<u8>,
    /// Heap tuple pointer used as a deterministic tie-breaker for duplicate keys.
    pub ctid: ItemPointer,
}

impl CompositeKey {
    /// Creates a new composite key from raw key bytes and a heap [`ItemPointer`].
    pub fn new(key: Vec<u8>, ctid: ItemPointer) -> Self {
        Self { key, ctid }
    }

    /// Creates the smallest possible composite key for `key` (`ctid = (0, 0)`),
    /// used as the lower-bound search target for point and range scans.
    pub fn lower_bound(key: &[u8]) -> Self {
        Self {
            key: key.to_vec(),
            ctid: ItemPointer {
                block: 0,
                offset: 0,
            },
        }
    }

    /// Creates the largest possible composite key for `key` (`ctid = (u32::MAX, u16::MAX)`),
    /// used as the upper-bound search target for backward scans.
    pub fn upper_bound(key: &[u8]) -> Self {
        Self {
            key: key.to_vec(),
            ctid: ItemPointer {
                block: u32::MAX,
                offset: u16::MAX,
            },
        }
    }

    /// Serialized byte size of this key when encoded as a leaf item or high key.
    pub fn encoded_leaf_len(&self) -> usize {
        LEAF_ITEM_OVERHEAD + self.key.len()
    }
}

/// PostgreSQL-style suffix truncation (`_bt_truncate` in
/// `src/backend/access/nbtree/nbtutils.c`, PG 12+).
///
/// Given the last entry on the left split half (`last_left`) and the first
/// entry on the right split half (`first_right`) with `last_left < first_right`,
/// returns the shortest separator key `sep` such that
/// `last_left < sep <= first_right`:
/// - When `last_left.key < first_right.key`, strips all bytes beyond the first
///   distinguishing byte (`first_right.key[..=lcp]`) and resets the heap-TID
///   tie-breaker to `(0, 0)` (minus-infinity), maximizing internal-page fanout.
/// - When `last_left.key == first_right.key` (duplicate keys spanning the split
///   boundary), preserves `first_right` verbatim so the heap-TID tie-breaker
///   remains intact.
pub fn bt_truncate(last_left: &CompositeKey, first_right: &CompositeKey) -> CompositeKey {
    debug_assert!(
        last_left < first_right,
        "bt_truncate requires last_left < first_right"
    );

    if last_left.key == first_right.key {
        return first_right.clone();
    }

    let lcp = last_left
        .key
        .iter()
        .zip(&first_right.key)
        .take_while(|(a, b)| a == b)
        .count();

    let truncated_len = (lcp + 1).min(first_right.key.len());
    let truncated = CompositeKey {
        key: first_right.key[..truncated_len].to_vec(),
        ctid: ItemPointer {
            block: 0,
            offset: 0,
        },
    };
    debug_assert!(last_left < &truncated && &truncated <= first_right);
    truncated
}

impl Ord for CompositeKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key
            .cmp(&other.key)
            .then_with(|| self.ctid.block.cmp(&other.ctid.block))
            .then_with(|| self.ctid.offset.cmp(&other.ctid.offset))
    }
}

impl PartialOrd for CompositeKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// An entry stored on an internal B-tree page.
///
/// The first data entry on every internal page has `key = None` (representing
/// `-infinity`), mirroring PostgreSQL's `P_FIRSTDATAKEY` convention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InternalEntry {
    /// Separator key (`None` for the leftmost `-infinity` downlink).
    pub key: Option<CompositeKey>,
    /// Child page block number.
    pub child: BlockNumber,
}

impl InternalEntry {
    /// Creates the leftmost `-infinity` downlink entry pointing to `child`.
    pub const fn minus_inf(child: BlockNumber) -> Self {
        Self { key: None, child }
    }

    /// Creates a normal separator entry `(key -> child)`.
    pub const fn separator(key: CompositeKey, child: BlockNumber) -> Self {
        Self {
            key: Some(key),
            child,
        }
    }

    /// Serialized byte length of this internal entry.
    pub fn encoded_len(&self) -> usize {
        INTERNAL_ITEM_OVERHEAD + self.key.as_ref().map_or(0, |k| k.key.len())
    }
}

/// 16-byte trailer stored in the special space of every B-tree page
/// (`BTPageOpaqueData`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BTPageOpaque {
    /// Left sibling block number (`INVALID_BLOCK` if leftmost at this level).
    pub btpo_prev: BlockNumber,
    /// Right sibling block number (`INVALID_BLOCK` if rightmost at this level).
    pub btpo_next: BlockNumber,
    /// Tree level (`0` = leaf, `1+` = internal).
    pub btpo_level: u32,
    /// Bitmask of `BTP_*` flags.
    pub btpo_flags: u16,
    /// Vacuum cycle ID.
    pub btpo_cycleid: u16,
}

impl BTPageOpaque {
    /// Returns `true` if this page is a leaf page (`BTP_LEAF`).
    pub const fn is_leaf(self) -> bool {
        (self.btpo_flags & BTP_LEAF) != 0
    }

    /// Returns `true` if this page is the current root (`BTP_ROOT`).
    pub const fn is_root(self) -> bool {
        (self.btpo_flags & BTP_ROOT) != 0
    }

    /// Returns `true` if this page is the rightmost page at its level
    /// (`btpo_next == INVALID_BLOCK`).
    pub const fn is_rightmost(self) -> bool {
        self.btpo_next == INVALID_BLOCK
    }

    /// Encodes the 16-byte opaque trailer in little-endian byte order.
    pub fn encode(self) -> [u8; BT_OPAQUE_SIZE] {
        let mut buf = [0u8; BT_OPAQUE_SIZE];
        buf[0..4].copy_from_slice(&self.btpo_prev.to_le_bytes());
        buf[4..8].copy_from_slice(&self.btpo_next.to_le_bytes());
        buf[8..12].copy_from_slice(&self.btpo_level.to_le_bytes());
        buf[12..14].copy_from_slice(&self.btpo_flags.to_le_bytes());
        buf[14..16].copy_from_slice(&self.btpo_cycleid.to_le_bytes());
        buf
    }

    /// Decodes the 16-byte opaque trailer from `buf`.
    pub fn decode(buf: &[u8]) -> Self {
        Self {
            btpo_prev: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            btpo_next: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            btpo_level: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            btpo_flags: u16::from_le_bytes(buf[12..14].try_into().unwrap()),
            btpo_cycleid: u16::from_le_bytes(buf[14..16].try_into().unwrap()),
        }
    }
}

/// Decoded snapshot of the B-tree metapage (Block 0, `BTMetaPageData`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BTreeMetaData {
    /// Format version ([`BTREE_VERSION`]).
    pub version: u32,
    /// Block number of the true root page.
    pub root: BlockNumber,
    /// Tree level of the true root (`0` when root is a leaf).
    pub level: u32,
    /// Block number of the "fast" root (lowest single-page level).
    pub fastroot: BlockNumber,
    /// Tree level of `fastroot`.
    pub fastlevel: u32,
    /// Total live leaf entries currently stored in the index.
    pub num_tuples: u64,
}

/// Decoded in-memory representation of a leaf B-tree page.
#[derive(Debug, Clone)]
pub struct DecodedLeafPage {
    /// Page opaque metadata (sibling links, level, flags).
    pub opaque: BTPageOpaque,
    /// Exclusive upper-bound key (`Some` iff `!opaque.is_rightmost()`).
    pub high_key: Option<CompositeKey>,
    /// Sorted leaf entries `(key, ctid)`.
    pub entries: Vec<CompositeKey>,
}

impl DecodedLeafPage {
    /// Calculates the exact byte footprint required on an 8 KiB slotted page.
    pub fn serialized_bytes(&self) -> usize {
        let mut total = 0usize;
        if let Some(hk) = &self.high_key {
            total += ITEM_ID_SIZE + hk.encoded_leaf_len();
        }
        for e in &self.entries {
            total += ITEM_ID_SIZE + e.encoded_leaf_len();
        }
        total
    }

    /// Returns `true` if all entries (plus high key, if any) fit in an 8 KiB page.
    pub fn fits_on_page(&self) -> bool {
        self.serialized_bytes() <= BT_USABLE_PAGE_SPACE
    }

    /// Encodes this leaf page into a fresh, compacted 8 KiB [`Page`] with checksum.
    pub fn encode(&self) -> Page {
        let mut page = new_empty_btree_page(self.opaque);
        if let Some(hk) = &self.high_key {
            let bytes = encode_composite_key(hk);
            page.add_item(&bytes)
                .expect("high key must fit when encoding validated leaf page");
        }
        for entry in &self.entries {
            let bytes = encode_composite_key(entry);
            page.add_item(&bytes)
                .expect("leaf entry must fit when encoding validated leaf page");
        }
        page.set_checksum();
        page
    }
}

/// Decoded in-memory representation of an internal B-tree page.
#[derive(Debug, Clone)]
pub struct DecodedInternalPage {
    /// Page opaque metadata (sibling links, level, flags).
    pub opaque: BTPageOpaque,
    /// Exclusive upper-bound key (`Some` iff `!opaque.is_rightmost()`).
    pub high_key: Option<CompositeKey>,
    /// Sorted internal entries; `entries[0]` is always the `-infinity` downlink.
    pub entries: Vec<InternalEntry>,
}

impl DecodedInternalPage {
    /// Calculates the exact byte footprint required on an 8 KiB slotted page.
    pub fn serialized_bytes(&self) -> usize {
        let mut total = 0usize;
        if let Some(hk) = &self.high_key {
            total += ITEM_ID_SIZE + hk.encoded_leaf_len();
        }
        for e in &self.entries {
            total += ITEM_ID_SIZE + e.encoded_len();
        }
        total
    }

    /// Returns `true` if all entries (plus high key, if any) fit in an 8 KiB page.
    pub fn fits_on_page(&self) -> bool {
        self.serialized_bytes() <= BT_USABLE_PAGE_SPACE
    }

    /// Chooses the child [`BlockNumber`] to descend into for `target`.
    ///
    /// Finds the rightmost separator key `<= target` (or `entries[0]`, the
    /// `-infinity` downlink, if `target` is smaller than all separators).
    pub fn find_child(&self, target: &CompositeKey) -> BlockNumber {
        debug_assert!(!self.entries.is_empty());
        // `entries[1..]` all have `Some(key)` in strictly ascending order.
        let pos = self.entries[1..].partition_point(|e| {
            e.key
                .as_ref()
                .is_some_and(|sep| sep.cmp(target) != Ordering::Greater)
        });
        self.entries[pos].child
    }

    /// Encodes this internal page into a fresh, compacted 8 KiB [`Page`] with checksum.
    pub fn encode(&self) -> Page {
        let mut page = new_empty_btree_page(self.opaque);
        if let Some(hk) = &self.high_key {
            let bytes = encode_composite_key(hk);
            page.add_item(&bytes)
                .expect("high key must fit when encoding validated internal page");
        }
        for entry in &self.entries {
            let bytes = encode_internal_entry(entry);
            page.add_item(&bytes)
                .expect("internal entry must fit when encoding validated internal page");
        }
        page.set_checksum();
        page
    }
}

/// Initializes an empty 8 KiB B-tree page with `pd_special = BT_PAGE_SPECIAL`
/// and the given [`BTPageOpaque`] trailer.
pub fn new_empty_btree_page(opaque: BTPageOpaque) -> Page {
    let mut page = Page::new();
    let mut hdr = page.header();
    hdr.pd_upper = BT_PAGE_SPECIAL as u16;
    hdr.pd_special = BT_PAGE_SPECIAL as u16;
    page.set_header(hdr);
    write_opaque(&mut page, opaque);
    page.set_checksum();
    page
}

/// Reads the 16-byte [`BTPageOpaque`] trailer from `page`.
pub fn read_opaque(page: &Page) -> BTPageOpaque {
    BTPageOpaque::decode(&page.as_bytes()[BT_PAGE_SPECIAL..BLCKSZ])
}

/// Writes `opaque` into the 16-byte special space at the end of `page`.
pub fn write_opaque(page: &mut Page, opaque: BTPageOpaque) {
    let mut raw = *page.as_bytes();
    raw[BT_PAGE_SPECIAL..BLCKSZ].copy_from_slice(&opaque.encode());
    *page = Page::from_bytes(raw);
}

/// Decodes a leaf [`Page`] into its [`DecodedLeafPage`] representation.
pub fn decode_leaf_page(page: &Page) -> Option<DecodedLeafPage> {
    let opaque = read_opaque(page);
    if !opaque.is_leaf() {
        return None;
    }

    let raw_items = page.items();
    let mut iter = raw_items.into_iter();
    let high_key = if opaque.is_rightmost() {
        None
    } else {
        let (_, bytes) = iter.next()?;
        Some(decode_composite_key(bytes)?)
    };

    let mut entries = Vec::new();
    for (_, bytes) in iter {
        entries.push(decode_composite_key(bytes)?);
    }

    Some(DecodedLeafPage {
        opaque,
        high_key,
        entries,
    })
}

/// Decodes an internal [`Page`] into its [`DecodedInternalPage`] representation.
pub fn decode_internal_page(page: &Page) -> Option<DecodedInternalPage> {
    let opaque = read_opaque(page);
    if opaque.is_leaf() {
        return None;
    }

    let raw_items = page.items();
    let mut iter = raw_items.into_iter();
    let high_key = if opaque.is_rightmost() {
        None
    } else {
        let (_, bytes) = iter.next()?;
        Some(decode_composite_key(bytes)?)
    };

    let mut entries = Vec::new();
    for (_, bytes) in iter {
        entries.push(decode_internal_entry(bytes)?);
    }

    Some(DecodedInternalPage {
        opaque,
        high_key,
        entries,
    })
}

/// Encodes [`BTreeMetaData`] into Block 0 (the metapage) with `BTP_META` opaque trailer.
pub fn encode_metapage(meta: &BTreeMetaData) -> Page {
    let opaque = BTPageOpaque {
        btpo_prev: INVALID_BLOCK,
        btpo_next: INVALID_BLOCK,
        btpo_level: 0,
        btpo_flags: BTP_META,
        btpo_cycleid: 0,
    };
    let mut page = new_empty_btree_page(opaque);
    let mut raw = *page.as_bytes();
    let off = META_OFFSET;
    raw[off..off + 4].copy_from_slice(&BTREE_MAGIC.to_le_bytes());
    raw[off + 4..off + 8].copy_from_slice(&meta.version.to_le_bytes());
    raw[off + 8..off + 12].copy_from_slice(&meta.root.to_le_bytes());
    raw[off + 12..off + 16].copy_from_slice(&meta.level.to_le_bytes());
    raw[off + 16..off + 20].copy_from_slice(&meta.fastroot.to_le_bytes());
    raw[off + 20..off + 24].copy_from_slice(&meta.fastlevel.to_le_bytes());
    raw[off + 24..off + 32].copy_from_slice(&meta.num_tuples.to_le_bytes());
    page = Page::from_bytes(raw);
    page.set_checksum();
    page
}

/// Decodes [`BTreeMetaData`] from Block 0, returning `None` if `BTREE_MAGIC`
/// or `BTP_META` is invalid.
pub fn decode_metapage(page: &Page) -> Option<BTreeMetaData> {
    let opaque = read_opaque(page);
    if (opaque.btpo_flags & BTP_META) == 0 {
        return None;
    }

    let raw = page.as_bytes();
    let off = META_OFFSET;
    let magic = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
    if magic != BTREE_MAGIC {
        return None;
    }

    Some(BTreeMetaData {
        version: u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap()),
        root: u32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap()),
        level: u32::from_le_bytes(raw[off + 12..off + 16].try_into().unwrap()),
        fastroot: u32::from_le_bytes(raw[off + 16..off + 20].try_into().unwrap()),
        fastlevel: u32::from_le_bytes(raw[off + 20..off + 24].try_into().unwrap()),
        num_tuples: u64::from_le_bytes(raw[off + 24..off + 32].try_into().unwrap()),
    })
}

fn encode_composite_key(k: &CompositeKey) -> Vec<u8> {
    let mut buf = Vec::with_capacity(k.encoded_leaf_len());
    buf.extend_from_slice(&k.ctid.block.to_le_bytes());
    buf.extend_from_slice(&k.ctid.offset.to_le_bytes());
    buf.extend_from_slice(&(k.key.len() as u16).to_le_bytes());
    buf.extend_from_slice(&k.key);
    buf
}

fn decode_composite_key(bytes: &[u8]) -> Option<CompositeKey> {
    if bytes.len() < LEAF_ITEM_OVERHEAD {
        return None;
    }
    let block = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let offset = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    let key_len = u16::from_le_bytes(bytes[6..8].try_into().unwrap()) as usize;
    if bytes.len() != LEAF_ITEM_OVERHEAD + key_len {
        return None;
    }
    Some(CompositeKey {
        key: bytes[8..8 + key_len].to_vec(),
        ctid: ItemPointer { block, offset },
    })
}

fn encode_internal_entry(e: &InternalEntry) -> Vec<u8> {
    let mut buf = Vec::with_capacity(e.encoded_len());
    buf.extend_from_slice(&e.child.to_le_bytes());
    match &e.key {
        None => {
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.push(ITEM_FLAG_MINUS_INF);
            buf.extend_from_slice(&0u16.to_le_bytes());
        }
        Some(k) => {
            buf.extend_from_slice(&k.ctid.block.to_le_bytes());
            buf.extend_from_slice(&k.ctid.offset.to_le_bytes());
            buf.push(0);
            buf.extend_from_slice(&(k.key.len() as u16).to_le_bytes());
            buf.extend_from_slice(&k.key);
        }
    }
    buf
}

fn decode_internal_entry(bytes: &[u8]) -> Option<InternalEntry> {
    if bytes.len() < INTERNAL_ITEM_OVERHEAD {
        return None;
    }
    let child = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let block = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let offset = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
    let flags = bytes[10];
    let key_len = u16::from_le_bytes(bytes[11..13].try_into().unwrap()) as usize;
    if bytes.len() != INTERNAL_ITEM_OVERHEAD + key_len {
        return None;
    }
    if (flags & ITEM_FLAG_MINUS_INF) != 0 {
        Some(InternalEntry::minus_inf(child))
    } else {
        Some(InternalEntry::separator(
            CompositeKey {
                key: bytes[13..13 + key_len].to_vec(),
                ctid: ItemPointer { block, offset },
            },
            child,
        ))
    }
}
