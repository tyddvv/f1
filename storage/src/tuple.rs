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

use crate::numeric::Numeric;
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

/// `t_infomask` flag: tuple contains at least one out-of-line TOAST pointer.
pub const HEAP_HASEXTERNAL: u16 = 0x0004;

/// `t_infomask` flag: `t_xmax` is a key-share row lock (`FOR KEY SHARE`).
pub const HEAP_XMAX_KEYSHR_LOCK: u16 = 0x0010;

/// `t_infomask` flag: `t_xmax` is an exclusive row lock (`FOR UPDATE` / `FOR NO KEY UPDATE`).
pub const HEAP_XMAX_EXCL_LOCK: u16 = 0x0040;

/// `t_infomask` flag: `t_xmax` is a share row lock (`FOR SHARE`), encoded in PostgreSQL
/// as `HEAP_XMAX_KEYSHR_LOCK | HEAP_XMAX_EXCL_LOCK`.
pub const HEAP_XMAX_SHR_LOCK: u16 = HEAP_XMAX_KEYSHR_LOCK | HEAP_XMAX_EXCL_LOCK;

/// `t_infomask` flag: `t_xmax` is strictly a row locker, not a deleter/updater.
pub const HEAP_XMAX_LOCK_ONLY: u16 = 0x0080;

/// `t_infomask` flag: `t_xmin` is known committed.
pub const HEAP_XMIN_COMMITTED: u16 = 0x0100;

/// `t_infomask` flag: `t_xmin` is known invalid/aborted.
pub const HEAP_XMIN_INVALID: u16 = 0x0200;

/// `t_infomask` flag: `t_xmax` is known committed.
pub const HEAP_XMAX_COMMITTED: u16 = 0x0400;

/// `t_infomask` flag: `t_xmax` is known invalid/aborted.
pub const HEAP_XMAX_INVALID: u16 = 0x0800;

/// `t_infomask2` flag: `UPDATE` modified key columns (or tuple was `DELETE`d).
pub const HEAP_KEYS_UPDATED: u16 = 0x2000;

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
                write!(
                    f,
                    "tuple truncated: expected at least {expected} bytes, got {actual}"
                )
            }
            TupleError::AttributeCountMismatch { expected, actual } => {
                write!(
                    f,
                    "attribute count mismatch: expected {expected}, got {actual}"
                )
            }
            TupleError::TooManyAttributes(n) => {
                write!(
                    f,
                    "too many tuple attributes: {n} (max {MAX_TUPLE_ATTRIBUTES})"
                )
            }
            TupleError::TypeMismatch {
                column,
                expected,
                actual,
            } => write!(
                f,
                "type mismatch at column {column}: expected {expected}, got {actual}"
            ),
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
    #[allow(clippy::similar_names)]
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

    /// Returns `true` if `t_xmax` represents a row lock only, not a delete/update.
    pub fn is_xmax_lock_only(&self) -> bool {
        (self.t_infomask & HEAP_XMAX_LOCK_ONLY) != 0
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

/// Supported SQL column types and their PostgreSQL alignment rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttrType {
    /// 1-byte boolean (`bool`, align 1).
    Bool,
    /// 2-byte signed integer (`SMALLINT` / `int2`, align 2).
    Int2,
    /// 4-byte signed integer (`INT` / `int4`, align 4).
    Int4,
    /// 8-byte signed integer (`BIGINT` / `int8`, align 8).
    Int8,
    /// 4-byte IEEE-754 float (`FLOAT` / `REAL` / `float4`, align 4).
    Float4,
    /// 8-byte IEEE-754 double (`DOUBLE` / `DOUBLE PRECISION` / `float8`, align 8).
    Float8,
    /// Variable-length UTF-8 string (`TEXT` / `VARCHAR`, 4-byte varlena header, align 4).
    Text,
    /// Variable-length binary bytes (`BYTEA`, 4-byte varlena header, align 4).
    Bytea,
    /// Exact arbitrary-precision decimal (`NUMERIC` / `DECIMAL`, base-10000 varlena, align 4).
    Numeric,
}

impl AttrType {
    /// Returns the alignment requirement in bytes (`attalign` in `pg_attribute`).
    pub const fn align(self) -> usize {
        match self {
            AttrType::Bool => 1,
            AttrType::Int2 => 2,
            AttrType::Int4
            | AttrType::Float4
            | AttrType::Text
            | AttrType::Bytea
            | AttrType::Numeric => 4,
            AttrType::Int8 | AttrType::Float8 => 8,
        }
    }

    /// Returns `true` if this is a variable-length (varlena) type.
    pub const fn is_varwidth(self) -> bool {
        matches!(self, AttrType::Text | AttrType::Bytea | AttrType::Numeric)
    }

    /// Returns the human-readable type name for error reporting.
    pub const fn name(self) -> &'static str {
        match self {
            AttrType::Bool => "BOOL",
            AttrType::Int2 => "INT2",
            AttrType::Int4 => "INT4",
            AttrType::Int8 => "INT8",
            AttrType::Float4 => "FLOAT4",
            AttrType::Float8 => "FLOAT8",
            AttrType::Text => "TEXT",
            AttrType::Bytea => "BYTEA",
            AttrType::Numeric => "NUMERIC",
        }
    }
}

/// Column definition mirroring a subset of `pg_attribute` (`Form_pg_attribute`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnDef {
    /// Column name.
    pub name: String,
    /// Column data type.
    pub ty: AttrType,
    /// Whether `NULL` values are forbidden (`attnotnull`).
    pub not_null: bool,
}

impl ColumnDef {
    /// Creates a new column definition.
    pub fn new(name: impl Into<String>, ty: AttrType, not_null: bool) -> Self {
        Self {
            name: name.into(),
            ty,
            not_null,
        }
    }
}

/// Runtime value of a single tuple attribute.
#[derive(Debug, Clone, PartialEq)]
pub enum Datum {
    /// SQL `NULL` (occupies 0 bytes in user data; cleared bit in `t_bits`).
    Null,
    /// Boolean value (`1` byte).
    Bool(bool),
    /// 16-bit integer (`2` bytes LE).
    Int2(i16),
    /// 32-bit integer (`4` bytes LE).
    Int4(i32),
    /// 64-bit integer (`8` bytes LE).
    Int8(i64),
    /// 32-bit float (`4` bytes LE).
    Float4(f32),
    /// 64-bit float (`8` bytes LE).
    Float8(f64),
    /// Variable-length UTF-8 text (4-byte length prefix + UTF-8 bytes).
    Text(String),
    /// Variable-length byte array (4-byte length prefix + raw bytes).
    Bytea(Vec<u8>),
    /// Exact arbitrary-precision decimal (4-byte length prefix + base-10000 payload).
    Numeric(Numeric),
}

impl Datum {
    /// Returns the runtime type name for error reporting.
    pub const fn type_name(&self) -> &'static str {
        match self {
            Datum::Null => "NULL",
            Datum::Bool(_) => "BOOL",
            Datum::Int2(_) => "INT2",
            Datum::Int4(_) => "INT4",
            Datum::Int8(_) => "INT8",
            Datum::Float4(_) => "FLOAT4",
            Datum::Float8(_) => "FLOAT8",
            Datum::Text(_) => "TEXT",
            Datum::Bytea(_) => "BYTEA",
            Datum::Numeric(_) => "NUMERIC",
        }
    }

    fn matches_type(&self, ty: AttrType) -> bool {
        matches!(
            (self, ty),
            (Datum::Bool(_), AttrType::Bool)
                | (Datum::Int2(_), AttrType::Int2)
                | (Datum::Int4(_), AttrType::Int4)
                | (Datum::Int8(_), AttrType::Int8)
                | (Datum::Float4(_), AttrType::Float4)
                | (Datum::Float8(_), AttrType::Float8)
                | (Datum::Text(_), AttrType::Text)
                | (Datum::Bytea(_), AttrType::Bytea)
                | (Datum::Numeric(_), AttrType::Numeric)
        )
    }
}

/// Complete heap tuple (`HeapTupleHeaderData` + aligned attribute data bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapTuple {
    /// Decoded tuple header.
    pub header: HeapTupleHeader,
    /// Complete serialized bytes (header + null bitmap + padding + attribute data).
    pub data: Vec<u8>,
}

impl HeapTuple {
    /// Builds a serialized PostgreSQL-style heap tuple from `schema` and `values`
    /// in `CREATE TABLE` order (mirrors `heap_form_tuple`).
    ///
    /// - Attributes are stored in column declaration order.
    /// - Each non-NULL attribute is aligned according to [`AttrType::align`].
    /// - `NULL` attributes set `HEAP_HASNULL`, clear their bit in `t_bits`, and
    ///   consume zero bytes in the data area.
    /// - Variable-length (`Text`, `Bytea`) attributes set `HEAP_HASVARWIDTH` and
    ///   are prefixed with a 4-byte little-endian byte length.
    #[allow(clippy::similar_names)]
    pub fn form(
        t_xmin: TransactionId,
        t_cid: CommandId,
        t_ctid: ItemPointer,
        schema: &[ColumnDef],
        values: &[Datum],
    ) -> Result<Self, TupleError> {
        if schema.len() != values.len() {
            return Err(TupleError::AttributeCountMismatch {
                expected: schema.len(),
                actual: values.len(),
            });
        }

        let mut has_nulls = false;
        let mut has_varwidth = false;

        for (col_idx, (col, val)) in schema.iter().zip(values.iter()).enumerate() {
            if matches!(val, Datum::Null) {
                if col.not_null {
                    return Err(TupleError::NullNotAllowed { column: col_idx });
                }
                has_nulls = true;
            } else {
                if !val.matches_type(col.ty) {
                    return Err(TupleError::TypeMismatch {
                        column: col_idx,
                        expected: col.ty.name(),
                        actual: val.type_name(),
                    });
                }
                if col.ty.is_varwidth() {
                    has_varwidth = true;
                }
            }
        }

        let mut header =
            HeapTupleHeader::new(t_xmin, t_cid, t_ctid, schema.len(), has_nulls, has_varwidth)?;

        if has_nulls {
            for (col_idx, val) in values.iter().enumerate() {
                if matches!(val, Datum::Null) {
                    header.set_null(col_idx);
                }
            }
        }

        let mut data = header.encode();

        for (col, val) in schema.iter().zip(values.iter()) {
            if matches!(val, Datum::Null) {
                continue;
            }

            let aligned = align_up(data.len(), col.ty.align());
            if aligned > data.len() {
                data.resize(aligned, 0);
            }

            match val {
                Datum::Null => unreachable!(),
                Datum::Bool(v) => data.push(u8::from(*v)),
                Datum::Int2(v) => data.extend_from_slice(&v.to_le_bytes()),
                Datum::Int4(v) => data.extend_from_slice(&v.to_le_bytes()),
                Datum::Int8(v) => data.extend_from_slice(&v.to_le_bytes()),
                Datum::Float4(v) => data.extend_from_slice(&v.to_le_bytes()),
                Datum::Float8(v) => data.extend_from_slice(&v.to_le_bytes()),
                Datum::Text(s) => {
                    let bytes = s.as_bytes();
                    data.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                    data.extend_from_slice(bytes);
                }
                Datum::Bytea(bytes) => {
                    data.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                    data.extend_from_slice(bytes);
                }
                Datum::Numeric(n) => {
                    let encoded = n.encode();
                    data.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
                    data.extend_from_slice(&encoded);
                }
            }
        }

        Ok(Self { header, data })
    }

    /// Decodes raw tuple bytes into `(HeapTupleHeader, Vec<Datum>)` using `schema`
    /// (mirrors `heap_deform_tuple`).
    pub fn deform(
        bytes: &[u8],
        schema: &[ColumnDef],
    ) -> Result<(HeapTupleHeader, Vec<Datum>), TupleError> {
        let header = HeapTupleHeader::decode(bytes)?;
        if header.natts() != schema.len() {
            return Err(TupleError::AttributeCountMismatch {
                expected: schema.len(),
                actual: header.natts(),
            });
        }

        let mut cursor = header.t_hoff as usize;
        let mut values = Vec::with_capacity(schema.len());

        for (col_idx, col) in schema.iter().enumerate() {
            if header.is_null(col_idx) {
                values.push(Datum::Null);
                continue;
            }

            cursor = align_up(cursor, col.ty.align());

            let datum = match col.ty {
                AttrType::Bool => {
                    ensure_bytes(bytes, cursor, 1)?;
                    let v = bytes[cursor] != 0;
                    cursor += 1;
                    Datum::Bool(v)
                }
                AttrType::Int2 => {
                    ensure_bytes(bytes, cursor, 2)?;
                    let v = i16::from_le_bytes(bytes[cursor..cursor + 2].try_into().unwrap());
                    cursor += 2;
                    Datum::Int2(v)
                }
                AttrType::Int4 => {
                    ensure_bytes(bytes, cursor, 4)?;
                    let v = i32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
                    cursor += 4;
                    Datum::Int4(v)
                }
                AttrType::Int8 => {
                    ensure_bytes(bytes, cursor, 8)?;
                    let v = i64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
                    cursor += 8;
                    Datum::Int8(v)
                }
                AttrType::Float4 => {
                    ensure_bytes(bytes, cursor, 4)?;
                    let v = f32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
                    cursor += 4;
                    Datum::Float4(v)
                }
                AttrType::Float8 => {
                    ensure_bytes(bytes, cursor, 8)?;
                    let v = f64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
                    cursor += 8;
                    Datum::Float8(v)
                }
                AttrType::Text => {
                    ensure_bytes(bytes, cursor, 4)?;
                    let len =
                        u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
                    cursor += 4;
                    ensure_bytes(bytes, cursor, len)?;
                    let s = String::from_utf8_lossy(&bytes[cursor..cursor + len]).into_owned();
                    cursor += len;
                    Datum::Text(s)
                }
                AttrType::Bytea => {
                    ensure_bytes(bytes, cursor, 4)?;
                    let len =
                        u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
                    cursor += 4;
                    ensure_bytes(bytes, cursor, len)?;
                    let b = bytes[cursor..cursor + len].to_vec();
                    cursor += len;
                    Datum::Bytea(b)
                }
                AttrType::Numeric => {
                    ensure_bytes(bytes, cursor, 4)?;
                    let len =
                        u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
                    cursor += 4;
                    ensure_bytes(bytes, cursor, len)?;
                    let n = Numeric::decode(&bytes[cursor..cursor + len]).map_err(|_| {
                        TupleError::Truncated {
                            expected: cursor + len,
                            actual: bytes.len(),
                        }
                    })?;
                    cursor += len;
                    Datum::Numeric(n)
                }
            };

            values.push(datum);
        }

        Ok((header, values))
    }

    /// Returns the total byte length of the encoded tuple (header + data).
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the tuple contains no bytes (always `false` for valid tuples).
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the raw encoded tuple bytes ready to be passed to [`crate::page::Page::add_item`].
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Returns the user-data slice starting at `t_hoff`.
    pub fn user_data(&self) -> &[u8] {
        &self.data[self.header.t_hoff as usize..]
    }
}

fn ensure_bytes(bytes: &[u8], cursor: usize, needed: usize) -> Result<(), TupleError> {
    let end = cursor.saturating_add(needed);
    if end > bytes.len() {
        return Err(TupleError::Truncated {
            expected: end,
            actual: bytes.len(),
        });
    }
    Ok(())
}
