//! PostgreSQL-style heap tuple header and attribute data layout.
//!
//! Mirrors `HeapTupleHeaderData` from `src/include/access/htup_details.h` and
//! `heap_form_tuple` / `heap_deform_tuple` from
//! `src/backend/access/common/heaptuple.c`.
//!
//! ## On-disk Tuple Layout
//!
//! ```text
//! Offset   Size   Field
//! ------   ----   ------------------------------------------------------------
//! 0        4      t_xmin        Inserting transaction ID (0 = none/bootstrap)
//! 4        4      t_xmax        Deleting/locking transaction ID (0 = live)
//! 8        4      t_cid         Command ID within the transaction (or t_xvac)
//! 12       6      t_ctid        ItemPointer (u32 block + u16 offset)
//! 18       2      t_infomask2   Low 11 bits: natts; upper bits: flags
//! 20       2      t_infomask    Null, varwidth, MVCC hint & lock flags
//! 22       1      t_hoff        Offset to user data (aligned to MAXALIGN = 8)
//! 23       ...    t_bits[]      Optional null bitmap (present if HEAP_HASNULL)
//! t_hoff   ...    user data     Attributes in CREATE TABLE order, each aligned
//! ```
//!
//! In PostgreSQL's null bitmap (`t_bits`), bit `i` is `1` when attribute `i` is
//! **NOT NULL** and `0` when attribute `i` is **NULL**. NULL attributes take
//! zero bytes in the user data area.

use crate::page::ItemPointer;
use std::fmt;

/// Fixed size of `HeapTupleHeaderData` before `t_bits` and alignment padding.
pub const HEAP_TUPLE_HEADER_FIXED_SIZE: usize = 23;

/// Maximum alignment boundary used for `t_hoff` and 64-bit attributes (`MAXALIGN`).
pub const MAXALIGN: usize = 8;

/// Mask extracting `natts` (number of attributes) from `t_infomask2`.
pub const HEAP_NATTS_MASK: u16 = 0x07FF;

/// Maximum number of attributes supported by the 11-bit `natts` field.
pub const MAX_TUPLE_ATTRIBUTES: usize = HEAP_NATTS_MASK as usize;

/// `t_infomask` flag: tuple contains at least one NULL attribute (`t_bits` is present).
pub const HEAP_HASNULL: u16 = 0x0001;

/// `t_infomask` flag: tuple contains at least one variable-length attribute.
pub const HEAP_HASVARWIDTH: u16 = 0x0002;

/// `t_infomask` flag: `t_xmin` is known committed.
pub const HEAP_XMIN_COMMITTED: u16 = 0x0100;

/// `t_infomask` flag: `t_xmin` is known invalid/aborted.
pub const HEAP_XMIN_INVALID: u16 = 0x0200;

/// `t_infomask` flag: `t_xmax` is known committed.
pub const HEAP_XMAX_COMMITTED: u16 = 0x0400;

/// `t_infomask` flag: `t_xmax` is known invalid/aborted.
pub const HEAP_XMAX_INVALID: u16 = 0x0800;

/// `t_infomask2` flag: tuple was updated by a HOT (Heap-Only Tuple) update.
pub const HEAP_HOT_UPDATED: u16 = 0x4000;

/// `t_infomask2` flag: tuple is the target of a HOT update.
pub const HEAP_ONLY_TUPLE: u16 = 0x8000;

/// Transaction ID stored inside tuple headers (`TransactionId` in PostgreSQL).
pub type TransactionId = u32;

/// Command ID stored inside tuple headers (`CommandId` in PostgreSQL).
pub type CommandId = u32;

/// Aligns `offset` upward to the nearest multiple of `align` (must be a power of two).
pub const fn align_up(offset: usize, align: usize) -> usize {
    let mask = align - 1;
    (offset + mask) & !mask
}

/// Returns the number of bytes required for a null bitmap covering `natts` attributes.
pub const fn null_bitmap_size(natts: usize) -> usize {
    natts.div_ceil(8)
}

/// Computes `t_hoff`: the 8-byte-aligned offset where user attribute data begins.
pub const fn compute_t_hoff(natts: usize, has_nulls: bool) -> usize {
    let bitmap = if has_nulls {
        null_bitmap_size(natts)
    } else {
        0
    };
    align_up(HEAP_TUPLE_HEADER_FIXED_SIZE + bitmap, MAXALIGN)
}

/// Errors produced when encoding or decoding a heap tuple.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TupleError {
    /// Raw buffer is shorter than the fixed header or declared `t_hoff`.
    Truncated {
        /// Minimum bytes required.
        expected: usize,
        /// Bytes actually present.
        actual: usize,
    },
    /// Number of supplied values does not match the schema length.
    AttributeCountMismatch {
        /// Expected attribute count.
        expected: usize,
        /// Provided attribute count.
        actual: usize,
    },
    /// Schema exceeds the 11-bit `natts` limit (`2047`).
    TooManyAttributes(usize),
    /// A datum's runtime type does not match the schema column type.
    TypeMismatch {
        /// Zero-based column index.
        column: usize,
        /// Expected column type name.
        expected: &'static str,
        /// Actual datum type name.
        actual: &'static str,
    },
    /// A `NULL` value was supplied for a `NOT NULL` column.
    NullNotAllowed {
        /// Zero-based column index.
        column: usize,
    },
    /// Computed `t_hoff` exceeds `u8::MAX` (255 bytes).
    HeaderOverflow(usize),
}

impl fmt::Display for TupleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TupleError::Truncated { expected, actual } => {
                write!(f, "tuple truncated: expected at least {expected} bytes, got {actual}")
            }
            TupleError::AttributeCountMismatch { expected, actual } => {
                write!(f, "attribute count mismatch: expected {expected}, got {actual}")
            }
            TupleError::TooManyAttributes(n) => {
                write!(f, "too many tuple attributes: {n} (max {MAX_TUPLE_ATTRIBUTES})")
            }
            TupleError::TypeMismatch {
                column,
                expected,
                actual,
            } => write!(f, "type mismatch at column {column}: expected {expected}, got {actual}"),
            TupleError::NullNotAllowed { column } => {
                write!(f, "NULL value not allowed for NOT NULL column {column}")
            }
            TupleError::HeaderOverflow(hoff) => {
                write!(f, "tuple header offset {hoff} exceeds u8::MAX")
            }
        }
    }
}

impl std::error::Error for TupleError {}

/// Decoded representation of PostgreSQL's `HeapTupleHeaderData`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapTupleHeader {
    /// Inserting transaction ID (`t_xmin`).
    pub t_xmin: TransactionId,
    /// Deleting or locking transaction ID (`t_xmax`, `0` if live).
    pub t_xmax: TransactionId,
    /// Command ID within the transaction (`t_cid`).
    pub t_cid: CommandId,
    /// Current physical TID of this tuple or newer version (`t_ctid`).
    pub t_ctid: ItemPointer,
    /// Attribute count (low 11 bits) and extended flags (`t_infomask2`).
    pub t_infomask2: u16,
    /// Null/varwidth/MVCC hint bit flags (`t_infomask`).
    pub t_infomask: u16,
    /// Offset from the start of the tuple to the first attribute byte (`t_hoff`).
    pub t_hoff: u8,
    /// Optional null bitmap (`1` = NOT NULL, `0` = NULL). Empty when `HEAP_HASNULL` is unset.
    pub t_bits: Vec<u8>,
}

impl HeapTupleHeader {
    /// Constructs a new header for a freshly inserted tuple.
    pub fn new(
        t_xmin: TransactionId,
        t_cid: CommandId,
        t_ctid: ItemPointer,
        natts: usize,
        has_nulls: bool,
        has_varwidth: bool,
    ) -> Result<Self, TupleError> {
        if natts > MAX_TUPLE_ATTRIBUTES {
            return Err(TupleError::TooManyAttributes(natts));
        }
        let hoff = compute_t_hoff(natts, has_nulls);
        if hoff > u8::MAX as usize {
            return Err(TupleError::HeaderOverflow(hoff));
        }

        let mut t_infomask = 0u16;
        let t_bits = if has_nulls {
            t_infomask |= HEAP_HASNULL;
            // Initialize all bits to 1 (NOT NULL); callers clear bits for NULLs.
            vec![0xFFu8; null_bitmap_size(natts)]
        } else {
            Vec::new()
        };
        if has_varwidth {
            t_infomask |= HEAP_HASVARWIDTH;
        }

        Ok(Self {
            t_xmin,
            t_xmax: 0,
            t_cid,
            t_ctid,
            t_infomask2: (natts as u16) & HEAP_NATTS_MASK,
            t_infomask,
            t_hoff: hoff as u8,
            t_bits,
        })
    }

    /// Returns the number of attributes encoded in `t_infomask2`.
    pub fn natts(&self) -> usize {
        (self.t_infomask2 & HEAP_NATTS_MASK) as usize
    }

    /// Returns `true` if `HEAP_HASNULL` is set in `t_infomask`.
    pub fn has_nulls(&self) -> bool {
        (self.t_infomask & HEAP_HASNULL) != 0
    }

    /// Returns `true` if `HEAP_HASVARWIDTH` is set in `t_infomask`.
    pub fn has_varwidth(&self) -> bool {
        (self.t_infomask & HEAP_HASVARWIDTH) != 0
    }

    /// Marks attribute `index` (0-based) as `NULL` by clearing its bit in `t_bits`.
    pub fn set_null(&mut self, index: usize) {
        if let Some(byte) = self.t_bits.get_mut(index / 8) {
            *byte &= !(1u8 << (index % 8));
        }
    }

    /// Returns `true` if attribute `index` (0-based) is `NULL`.
    pub fn is_null(&self, index: usize) -> bool {
        if !self.has_nulls() {
            return false;
        }
        match self.t_bits.get(index / 8) {
            Some(byte) => (byte & (1u8 << (index % 8))) == 0,
            None => true,
        }
    }

    /// Encodes the header (including `t_bits` and zero padding up to `t_hoff`) into bytes.
    pub fn encode(&self) -> Vec<u8> {
        let hoff = self.t_hoff as usize;
        let mut buf = vec![0u8; hoff];
        buf[0..4].copy_from_slice(&self.t_xmin.to_le_bytes());
        buf[4..8].copy_from_slice(&self.t_xmax.to_le_bytes());
        buf[8..12].copy_from_slice(&self.t_cid.to_le_bytes());
        buf[12..16].copy_from_slice(&self.t_ctid.block.to_le_bytes());
        buf[16..18].copy_from_slice(&self.t_ctid.offset.to_le_bytes());
        buf[18..20].copy_from_slice(&self.t_infomask2.to_le_bytes());
        buf[20..22].copy_from_slice(&self.t_infomask.to_le_bytes());
        buf[22] = self.t_hoff;

        if self.has_nulls() {
            let end = HEAP_TUPLE_HEADER_FIXED_SIZE + self.t_bits.len();
            buf[HEAP_TUPLE_HEADER_FIXED_SIZE..end].copy_from_slice(&self.t_bits);
        }

        buf
    }

    /// Decodes a `HeapTupleHeader` from the leading bytes of a serialized tuple.
    pub fn decode(bytes: &[u8]) -> Result<Self, TupleError> {
        if bytes.len() < HEAP_TUPLE_HEADER_FIXED_SIZE {
            return Err(TupleError::Truncated {
                expected: HEAP_TUPLE_HEADER_FIXED_SIZE,
                actual: bytes.len(),
            });
        }

        let t_xmin = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let t_xmax = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let t_cid = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let block = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let offset = u16::from_le_bytes(bytes[16..18].try_into().unwrap());
        let t_infomask2 = u16::from_le_bytes(bytes[18..20].try_into().unwrap());
        let t_infomask = u16::from_le_bytes(bytes[20..22].try_into().unwrap());
        let t_hoff = bytes[22];

        let hoff = t_hoff as usize;
        if bytes.len() < hoff || hoff < HEAP_TUPLE_HEADER_FIXED_SIZE {
            return Err(TupleError::Truncated {
                expected: hoff.max(HEAP_TUPLE_HEADER_FIXED_SIZE),
                actual: bytes.len(),
            });
        }

        let natts = (t_infomask2 & HEAP_NATTS_MASK) as usize;
        let t_bits = if (t_infomask & HEAP_HASNULL) != 0 {
            let bitmap_len = null_bitmap_size(natts);
            let end = HEAP_TUPLE_HEADER_FIXED_SIZE + bitmap_len;
            if hoff < end {
                return Err(TupleError::Truncated {
                    expected: end,
                    actual: hoff,
                });
            }
            bytes[HEAP_TUPLE_HEADER_FIXED_SIZE..end].to_vec()
        } else {
            Vec::new()
        };

        Ok(Self {
            t_xmin,
            t_xmax,
            t_cid,
            t_ctid: ItemPointer { block, offset },
            t_infomask2,
            t_infomask,
            t_hoff,
            t_bits,
        })
    }
}
