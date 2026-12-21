//! PostgreSQL-style 8 KiB slotted page layout.
//!
//! Mirrors `PageHeaderData` and `ItemIdData` from `src/include/storage/bufpage.h`
//! and `src/include/storage/itemid.h`:
//!
//! ```text
//! +------------------------+  offset 0
//! | PageHeaderData (24 B)  |
//! +------------------------+  offset 24
//! | LinePtr 1 (ItemId 4 B) |  (grows downward -> pd_lower)
//! | LinePtr 2 (ItemId 4 B) |
//! | ...                    |
//! +------------------------+  pd_lower
//! |      free space        |
//! +------------------------+  pd_upper
//! | ...                    |
//! | Tuple 2 bytes          |  (grows upward <- pd_upper)
//! | Tuple 1 bytes          |
//! +------------------------+  pd_special (8192 by default)
//! | Special space (0 B)    |
//! +------------------------+  BLCKSZ (8192)
//! ```

use crate::relfile::BlockNumber;
use std::fmt;

/// Default PostgreSQL page size (`BLCKSZ`): 8 KiB.
pub const BLCKSZ: usize = 8192;

/// Size of `PageHeaderData` in bytes.
pub const PAGE_HEADER_SIZE: usize = 24;

/// Size of each `ItemIdData` line pointer in bytes.
pub const ITEM_ID_SIZE: usize = 4;

/// PostgreSQL page layout version (PG 8.3+ uses version 4).
pub const PG_PAGE_LAYOUT_VERSION: u16 = 4;

/// Maximum tuple payload size that fits in an empty page with one line pointer.
pub const MAX_TUPLE_SIZE: usize = BLCKSZ - PAGE_HEADER_SIZE - ITEM_ID_SIZE;

/// 1-based slot number within a page (`OffsetNumber` in PostgreSQL).
pub type OffsetNumber = u16;

/// Physical address of a tuple within a relation (`ItemPointerData` / `ctid`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ItemPointer {
    /// Zero-based block number within the relation fork.
    pub block: BlockNumber,
    /// One-based line pointer offset within the page.
    pub offset: OffsetNumber,
}

impl fmt::Display for ItemPointer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.block, self.offset)
    }
}

/// Errors that can occur when reading or mutating a `Page`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageError {
    /// Tuple does not fit in the page's remaining free space.
    NotEnoughSpace {
        /// Total bytes required (tuple length + optional line pointer).
        requested: usize,
        /// Remaining free bytes between `pd_lower` and `pd_upper`.
        available: usize,
    },
    /// Offset number is 0 or exceeds the number of line pointers on the page.
    InvalidOffset(OffsetNumber),
    /// Tuple payload exceeds the 15-bit `lp_len` field or `MAX_TUPLE_SIZE`.
    TupleTooLarge(usize),
}

impl fmt::Display for PageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PageError::NotEnoughSpace {
                requested,
                available,
            } => write!(
                f,
                "not enough space on page (requested {requested} bytes, available {available} bytes)"
            ),
            PageError::InvalidOffset(off) => write!(f, "invalid offset number: {off}"),
            PageError::TupleTooLarge(len) => write!(f, "tuple too large: {len} bytes"),
        }
    }
}

impl std::error::Error for PageError {}

/// Line pointer state flags (`LP_UNUSED`, `LP_NORMAL`, `LP_REDIRECT`, `LP_DEAD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ItemFlags {
    /// Slot is free and may be reused by a subsequent insert.
    Unused = 0,
    /// Slot points to a live tuple payload on this page.
    Normal = 1,
    /// Slot is a HOT redirect to another line pointer on this page.
    Redirect = 2,
    /// Slot's tuple is dead and awaiting reclamation by VACUUM.
    Dead = 3,
}

impl ItemFlags {
    fn from_bits(bits: u32) -> Self {
        match bits & 0b11 {
            0 => ItemFlags::Unused,
            1 => ItemFlags::Normal,
            2 => ItemFlags::Redirect,
            _ => ItemFlags::Dead,
        }
    }
}

/// Packed 32-bit line pointer (`ItemIdData`).
///
/// Bit layout (matches PostgreSQL):
/// - bits  0..15: `lp_off`   (byte offset to tuple from start of page)
/// - bits 15..17: `lp_flags` (`ItemFlags`)
/// - bits 17..32: `lp_len`   (byte length of tuple)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ItemId {
    /// Byte offset to the tuple from the start of the page.
    pub lp_off: u16,
    /// Line pointer state flags.
    pub lp_flags: ItemFlags,
    /// Byte length of the tuple payload.
    pub lp_len: u16,
}

impl ItemId {
    /// Packs `ItemId` into PostgreSQL's 32-bit `ItemIdData` representation.
    pub fn pack(self) -> u32 {
        (self.lp_off as u32 & 0x7FFF)
            | ((self.lp_flags as u32 & 0b11) << 15)
            | ((self.lp_len as u32 & 0x7FFF) << 17)
    }

    /// Unpacks a 32-bit `ItemIdData` value into an `ItemId`.
    pub fn unpack(raw: u32) -> Self {
        Self {
            lp_off: (raw & 0x7FFF) as u16,
            lp_flags: ItemFlags::from_bits(raw >> 15),
            lp_len: ((raw >> 17) & 0x7FFF) as u16,
        }
    }
}

/// Decoded view of the 24-byte `PageHeaderData`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageHeader {
    /// Log sequence number of last change to this page.
    pub pd_lsn: u64,
    /// Optional page checksum.
    pub pd_checksum: u16,
    /// Flag bits.
    pub pd_flags: u16,
    /// Byte offset to start of free space (end of line pointer array).
    pub pd_lower: u16,
    /// Byte offset to end of free space (start of tuple data).
    pub pd_upper: u16,
    /// Byte offset to start of special space (e.g., index metadata).
    pub pd_special: u16,
    /// Encoded page size (high byte) and layout version (low byte).
    pub pd_pagesize_version: u16,
    /// Oldest unpruned XID hint for HOT pruning.
    pub pd_prune_xid: u32,
}

/// An 8 KiB PostgreSQL slotted page stored in memory as a raw byte buffer.
#[derive(Clone)]
pub struct Page {
    data: [u8; BLCKSZ],
}

impl Default for Page {
    fn default() -> Self {
        Self::new()
    }
}

impl Page {
    /// Initializes an empty 8 KiB page with standard `PageHeaderData`.
    pub fn new() -> Self {
        let mut page = Self {
            data: [0u8; BLCKSZ],
        };
        let header = PageHeader {
            pd_lsn: 0,
            pd_checksum: 0,
            pd_flags: 0,
            pd_lower: PAGE_HEADER_SIZE as u16,
            pd_upper: BLCKSZ as u16,
            pd_special: BLCKSZ as u16,
            pd_pagesize_version: (BLCKSZ as u16 & 0xFF00) | PG_PAGE_LAYOUT_VERSION,
            pd_prune_xid: 0,
        };
        page.set_header(header);
        page
    }

    /// Constructs a `Page` directly from raw 8 KiB bytes read off disk.
    pub fn from_bytes(data: [u8; BLCKSZ]) -> Self {
        Self { data }
    }

    /// Returns a reference to the raw 8 KiB page bytes.
    pub fn as_bytes(&self) -> &[u8; BLCKSZ] {
        &self.data
    }

    /// Decodes the 24-byte `PageHeaderData`.
    pub fn header(&self) -> PageHeader {
        PageHeader {
            pd_lsn: u64::from_le_bytes(self.data[0..8].try_into().unwrap()),
            pd_checksum: u16::from_le_bytes(self.data[8..10].try_into().unwrap()),
            pd_flags: u16::from_le_bytes(self.data[10..12].try_into().unwrap()),
            pd_lower: u16::from_le_bytes(self.data[12..14].try_into().unwrap()),
            pd_upper: u16::from_le_bytes(self.data[14..16].try_into().unwrap()),
            pd_special: u16::from_le_bytes(self.data[16..18].try_into().unwrap()),
            pd_pagesize_version: u16::from_le_bytes(self.data[18..20].try_into().unwrap()),
            pd_prune_xid: u32::from_le_bytes(self.data[20..24].try_into().unwrap()),
        }
    }

    /// Encodes and writes `PageHeaderData` into the first 24 bytes.
    pub fn set_header(&mut self, header: PageHeader) {
        self.data[0..8].copy_from_slice(&header.pd_lsn.to_le_bytes());
        self.data[8..10].copy_from_slice(&header.pd_checksum.to_le_bytes());
        self.data[10..12].copy_from_slice(&header.pd_flags.to_le_bytes());
        self.data[12..14].copy_from_slice(&header.pd_lower.to_le_bytes());
        self.data[14..16].copy_from_slice(&header.pd_upper.to_le_bytes());
        self.data[16..18].copy_from_slice(&header.pd_special.to_le_bytes());
        self.data[18..20].copy_from_slice(&header.pd_pagesize_version.to_le_bytes());
        self.data[20..24].copy_from_slice(&header.pd_prune_xid.to_le_bytes());
    }

    /// Returns the number of bytes in the free-space hole (`pd_upper - pd_lower`).
    pub fn free_space(&self) -> usize {
        let h = self.header();
        h.pd_upper.saturating_sub(h.pd_lower) as usize
    }

    /// Returns the number of line pointers (slots) currently allocated on this page.
    pub fn item_count(&self) -> usize {
        let h = self.header();
        let bytes = h.pd_lower.saturating_sub(PAGE_HEADER_SIZE as u16) as usize;
        bytes / ITEM_ID_SIZE
    }

    /// Reads the `ItemId` at a 1-based `OffsetNumber`.
    pub fn item_id(&self, offset: OffsetNumber) -> Option<ItemId> {
        if offset == 0 || offset as usize > self.item_count() {
            return None;
        }
        let pos = PAGE_HEADER_SIZE + (offset as usize - 1) * ITEM_ID_SIZE;
        let raw = u32::from_le_bytes(self.data[pos..pos + 4].try_into().unwrap());
        Some(ItemId::unpack(raw))
    }

    fn write_item_id(&mut self, offset: OffsetNumber, item_id: ItemId) {
        let pos = PAGE_HEADER_SIZE + (offset as usize - 1) * ITEM_ID_SIZE;
        self.data[pos..pos + 4].copy_from_slice(&item_id.pack().to_le_bytes());
    }

    /// Inserts a tuple into the page, returning its 1-based `OffsetNumber`.
    ///
    /// Reuses an `Unused` line pointer slot if one exists; otherwise appends a
    /// new slot at `pd_lower`. Tuple bytes are always placed growing upward
    /// from `pd_upper`.
    pub fn add_item(&mut self, tuple: &[u8]) -> Result<OffsetNumber, PageError> {
        if tuple.len() > MAX_TUPLE_SIZE {
            return Err(PageError::TupleTooLarge(tuple.len()));
        }

        let count = self.item_count();
        let reusable_slot = (1..=count as OffsetNumber)
            .find(|&off| matches!(self.item_id(off), Some(id) if id.lp_flags == ItemFlags::Unused));

        let extra_slot_bytes = if reusable_slot.is_some() {
            0
        } else {
            ITEM_ID_SIZE
        };
        let needed = tuple.len() + extra_slot_bytes;
        let available = self.free_space();

        if needed > available {
            return Err(PageError::NotEnoughSpace {
                requested: needed,
                available,
            });
        }

        let mut header = self.header();
        let new_upper = header.pd_upper as usize - tuple.len();
        self.data[new_upper..new_upper + tuple.len()].copy_from_slice(tuple);
        header.pd_upper = new_upper as u16;

        let offset_num = if let Some(slot) = reusable_slot {
            slot
        } else {
            header.pd_lower += ITEM_ID_SIZE as u16;
            (count + 1) as OffsetNumber
        };

        self.set_header(header);
        self.write_item_id(
            offset_num,
            ItemId {
                lp_off: new_upper as u16,
                lp_flags: ItemFlags::Normal,
                lp_len: tuple.len() as u16,
            },
        );

        Ok(offset_num)
    }

    /// Returns the tuple bytes at a 1-based `OffsetNumber` if it is live (`Normal`).
    pub fn get_item(&self, offset: OffsetNumber) -> Option<&[u8]> {
        let id = self.item_id(offset)?;
        if id.lp_flags != ItemFlags::Normal {
            return None;
        }
        let start = id.lp_off as usize;
        let end = start + id.lp_len as usize;
        if end > BLCKSZ {
            return None;
        }
        Some(&self.data[start..end])
    }

    /// Marks the line pointer at `offset` as `Dead` (mirroring heap delete before VACUUM).
    pub fn delete_item(&mut self, offset: OffsetNumber) -> Result<(), PageError> {
        let mut id = self
            .item_id(offset)
            .ok_or(PageError::InvalidOffset(offset))?;
        id.lp_flags = ItemFlags::Dead;
        self.write_item_id(offset, id);
        Ok(())
    }

    /// Iterates over all live (`Normal`) tuples on this page along with their 1-based offsets.
    pub fn items(&self) -> Vec<(OffsetNumber, &[u8])> {
        let mut out = Vec::new();
        for off in 1..=self.item_count() as OffsetNumber {
            if let Some(bytes) = self.get_item(off) {
                out.push((off, bytes));
            }
        }
        out
    }

    /// Computes a deterministic 16-bit checksum over the page (with `pd_checksum` zeroed).
    pub fn compute_checksum(&self) -> u16 {
        let mut hash: u32 = 0x811c_9dc5; // FNV-1a 32-bit offset basis
        for (i, &byte) in self.data.iter().enumerate() {
            let b = if i == 8 || i == 9 { 0 } else { byte };
            hash ^= b as u32;
            hash = hash.wrapping_mul(0x0100_0193);
        }
        ((hash >> 16) ^ (hash & 0xFFFF)) as u16
    }

    /// Recomputes and stores `pd_checksum` in the page header.
    pub fn set_checksum(&mut self) {
        let checksum = self.compute_checksum();
        self.data[8..10].copy_from_slice(&checksum.to_le_bytes());
    }

    /// Verifies that the stored `pd_checksum` matches the page contents.
    pub fn verify_checksum(&self) -> bool {
        self.header().pd_checksum == self.compute_checksum()
    }
}

impl fmt::Debug for Page {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Page")
            .field("header", &self.header())
            .field("items", &self.item_count())
            .field("free_space", &self.free_space())
            .finish()
    }
}
