//! On-disk 8 KiB page layout, signatures, and serialization for PostgreSQL's
//! `contrib/bloom` index access method.
//!
//! Mirrors `contrib/bloom/bloom.h` and `contrib/bloom/blutils.c`:
//! - **Metapage (Block 0):** Stores [`BLOOM_MAGICK_NUMBER`], [`BloomOptions`]
//!   (signature length in 16-bit words and per-column bit counts), total page
//!   and tuple counters, and the `not_full_pages` free-space cache.
//! - **Data Pages (Blocks `1..=total_pages`):** Pack fixed-size [`BloomTuple`]s
//!   (`heap_ptr: ItemPointer` + `sign: [u16; bloom_length]`) contiguously
//!   starting right after `PageHeaderData` (`pd_lower` tracks the end of the
//!   packed tuples), with an 8-byte [`BloomPageOpaque`] trailer at
//!   `pd_special = BLCKSZ - 8`.
//! - **Signatures:** Each non-`NULL` column value is hashed with
//!   [`hash_bytes_extended`] seeded by column index and expanded via a
//!   deterministic PRNG to set `opts.bits[col]` bits in the tuple signature.

use crate::bloom::filter::hash_bytes_extended;
use disk_manager::{BlockNumber, ItemPointer, Page, BLCKSZ, PAGE_HEADER_SIZE};
use std::fmt;

/// Magic number stored in the Bloom index metapage (`BLOOM_MAGICK_NUMBER` in
/// PostgreSQL's `contrib/bloom/bloom.h`).
pub const BLOOM_MAGICK_NUMBER: u32 = 0xDBAC_0DED;

/// Constant page identifier stored in every [`BloomPageOpaque`] trailer.
pub const BLOOM_PAGE_ID: u16 = 0xFF83;

/// Block number of the Bloom index metapage (`BLOOM_METAPAGE_BLKNO`).
pub const BLOOM_METAPAGE_BLKNO: BlockNumber = 0;

/// Page flag marking the metapage (`BLOOM_META`).
pub const BLOOM_META: u16 = 0x0001;

/// Page flag marking a deleted/empty data page (`BLOOM_DELETED`).
pub const BLOOM_DELETED: u16 = 0x0002;

/// Maximum number of indexed columns (`INDEX_MAX_KEYS` in PostgreSQL).
pub const INDEX_MAX_KEYS: usize = 32;

/// Number of bits in each signature word (`SIGNWORDBITS`, `u16`).
pub const SIGN_WORD_BITS: usize = 16;

/// Default signature length in 16-bit words (`5 * 16 = 80` bits, matching
/// PostgreSQL `contrib/bloom`'s default `length = 80`).
pub const DEFAULT_BLOOM_LENGTH: u16 = 5;

/// Maximum signature length in 16-bit words (`256 * 16 = 4096` bits, matching
/// PostgreSQL `contrib/bloom`'s `MAX_BLOOM_LENGTH`).
pub const MAX_BLOOM_LENGTH: u16 = 256;

/// Default number of signature bits set per indexed column (`2`).
pub const DEFAULT_BLOOM_BITS: u16 = 2;

/// Byte size of [`BloomPageOpaque`] at the end of every Bloom index page.
pub const BLOOM_OPAQUE_SIZE: usize = 8;

/// `pd_special` offset for all Bloom index pages (`BLCKSZ - 8`).
pub const BLOOM_PAGE_SPECIAL: usize = BLCKSZ - BLOOM_OPAQUE_SIZE;

/// Byte offset where the metapage `not_full_pages` array begins.
const META_NOT_FULL_OFFSET: usize = PAGE_HEADER_SIZE + 88;

/// Maximum number of non-full page block numbers cached in the metapage (`2018`).
pub const BLOOM_META_MAX_NOT_FULL: usize = (BLOOM_PAGE_SPECIAL - META_NOT_FULL_OFFSET) / 4;

/// Serialized size of a `BloomTuple`'s `ItemPointer` prefix (`block: u32 + offset: u16`).
const TUPLE_TID_SIZE: usize = 6;

/// Errors produced when validating or decoding Bloom index pages and options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BloomPageError {
    /// Invalid [`BloomOptions`] configuration.
    InvalidOptions(String),
    /// Metapage magic number, opaque page ID, or layout is corrupt.
    CorruptMetapage,
    /// Data page opaque trailer or `pd_lower` is corrupt.
    CorruptDataPage(BlockNumber),
    /// Column index exceeded `num_cols`.
    ColumnOutOfRange {
        /// Requested 0-based column index.
        col: usize,
        /// Configured number of indexed columns.
        num_cols: usize,
    },
    /// Supplied tuple values slice did not match `num_cols`.
    ColumnCountMismatch {
        /// Expected number of columns.
        expected: usize,
        /// Actual number of columns passed.
        actual: usize,
    },
}

impl fmt::Display for BloomPageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOptions(msg) => write!(f, "invalid bloom index options: {msg}"),
            Self::CorruptMetapage => write!(f, "corrupt bloom index metapage"),
            Self::CorruptDataPage(blk) => write!(f, "corrupt bloom index data page {blk}"),
            Self::ColumnOutOfRange { col, num_cols } => {
                write!(
                    f,
                    "bloom column index {col} out of range (num_cols={num_cols})"
                )
            }
            Self::ColumnCountMismatch { expected, actual } => {
                write!(
                    f,
                    "bloom tuple column count mismatch: expected {expected}, got {actual}"
                )
            }
        }
    }
}

impl std::error::Error for BloomPageError {}

/// Configuration options stored in the Bloom index metapage (`BloomOptions` in
/// `contrib/bloom/bloom.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomOptions {
    /// Signature length in 16-bit words (`1..=MAX_BLOOM_LENGTH`).
    pub bloom_length: u16,
    /// Number of indexed columns (`1..=INDEX_MAX_KEYS`).
    pub num_cols: u16,
    /// Number of bits set per column (`bits[0..num_cols]`).
    pub bits: [u16; INDEX_MAX_KEYS],
}

impl BloomOptions {
    /// Creates options for `num_cols` columns using PostgreSQL's defaults
    /// (`bloom_length = 5` words / 80 bits, `2` bits per column).
    pub fn with_defaults(num_cols: usize) -> Result<Self, BloomPageError> {
        let mut bits = [DEFAULT_BLOOM_BITS; INDEX_MAX_KEYS];
        for slot in bits.iter_mut().skip(num_cols.min(INDEX_MAX_KEYS)) {
            *slot = 0;
        }
        let opts = Self {
            bloom_length: DEFAULT_BLOOM_LENGTH,
            num_cols: u16::try_from(num_cols).map_err(|_| {
                BloomPageError::InvalidOptions(format!("num_cols {num_cols} exceeds u16"))
            })?,
            bits,
        };
        opts.validate()?;
        Ok(opts)
    }

    /// Creates custom Bloom options with signature length in **bits** (rounded
    /// up to a multiple of 16) and explicit per-column bit counts.
    pub fn new(length_bits: usize, col_bits: &[u16]) -> Result<Self, BloomPageError> {
        if length_bits == 0 {
            return Err(BloomPageError::InvalidOptions(
                "signature length_bits must be > 0".into(),
            ));
        }
        let words = length_bits.div_ceil(SIGN_WORD_BITS);
        let bloom_length = u16::try_from(words).map_err(|_| {
            BloomPageError::InvalidOptions(format!("length_bits {length_bits} too large"))
        })?;
        if col_bits.is_empty() || col_bits.len() > INDEX_MAX_KEYS {
            return Err(BloomPageError::InvalidOptions(format!(
                "num_cols must be in 1..={INDEX_MAX_KEYS}, got {}",
                col_bits.len()
            )));
        }

        let mut bits = [0u16; INDEX_MAX_KEYS];
        bits[..col_bits.len()].copy_from_slice(col_bits);

        let opts = Self {
            bloom_length,
            num_cols: col_bits.len() as u16,
            bits,
        };
        opts.validate()?;
        Ok(opts)
    }

    /// Validates all option invariants.
    pub fn validate(&self) -> Result<(), BloomPageError> {
        if self.bloom_length == 0 || self.bloom_length > MAX_BLOOM_LENGTH {
            return Err(BloomPageError::InvalidOptions(format!(
                "bloom_length must be in 1..={MAX_BLOOM_LENGTH}, got {}",
                self.bloom_length
            )));
        }
        if self.num_cols == 0 || usize::from(self.num_cols) > INDEX_MAX_KEYS {
            return Err(BloomPageError::InvalidOptions(format!(
                "num_cols must be in 1..={INDEX_MAX_KEYS}, got {}",
                self.num_cols
            )));
        }
        let max_bits = self.signature_bits();
        for (col, &bits) in self
            .bits
            .iter()
            .take(usize::from(self.num_cols))
            .enumerate()
        {
            let b = usize::from(bits);
            if b == 0 || b > max_bits {
                return Err(BloomPageError::InvalidOptions(format!(
                    "bits[{col}] must be in 1..={max_bits}, got {b}"
                )));
            }
        }
        Ok(())
    }

    /// Total number of bits in each tuple signature (`bloom_length * 16`).
    pub fn signature_bits(&self) -> usize {
        usize::from(self.bloom_length) * SIGN_WORD_BITS
    }

    /// Serialized byte size of a single [`BloomTuple`] on disk.
    pub fn tuple_size(&self) -> usize {
        TUPLE_TID_SIZE + usize::from(self.bloom_length) * 2
    }

    /// Maximum number of [`BloomTuple`]s that fit on a single 8 KiB data page.
    pub fn max_tuples_per_page(&self) -> usize {
        (BLOOM_PAGE_SPECIAL - PAGE_HEADER_SIZE) / self.tuple_size()
    }
}

/// Bit-vector signature stored in each [`BloomTuple`] and query predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomSignature {
    /// Fixed-length array of 16-bit signature words.
    pub words: Vec<u16>,
}

impl BloomSignature {
    /// Creates an all-zero signature of `bloom_length` 16-bit words.
    pub fn zeroed(bloom_length: u16) -> Self {
        Self {
            words: vec![0u16; usize::from(bloom_length)],
        }
    }

    /// Sets `bits_to_set` bit positions for `(col, value)` using PostgreSQL's
    /// `hash_bytes_extended` seeded by column index plus a deterministic
    /// `SplitMix64` generator (`signValue` in `contrib/bloom/blutils.c`).
    pub fn sign_value(&mut self, col: usize, value: &[u8], bits_to_set: u16) {
        let total_bits = self.words.len() * SIGN_WORD_BITS;
        if total_bits == 0 {
            return;
        }

        let mut state = hash_bytes_extended(value, (col as u64).wrapping_add(1));
        for _ in 0..bits_to_set {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let bit = (z as usize) % total_bits;
            self.words[bit / SIGN_WORD_BITS] |= 1u16 << (bit % SIGN_WORD_BITS);
        }
    }

    /// Returns `true` if every `1` bit in `query` is also set in `self`
    /// (`(self & query) == query`).
    pub fn contains(&self, query: &Self) -> bool {
        debug_assert_eq!(self.words.len(), query.words.len());
        self.words
            .iter()
            .zip(&query.words)
            .all(|(&tup, &q)| (tup & q) == q)
    }

    /// Returns the total number of `1` bits set in this signature.
    pub fn ones_count(&self) -> usize {
        self.words.iter().map(|&w| w.count_ones() as usize).sum()
    }
}

/// Builds a [`BloomSignature`] for a full tuple row (`None` represents `NULL`,
/// which sets no signature bits, matching PostgreSQL `contrib/bloom`).
pub fn build_tuple_signature(
    opts: &BloomOptions,
    values: &[Option<&[u8]>],
) -> Result<BloomSignature, BloomPageError> {
    let expected = usize::from(opts.num_cols);
    if values.len() != expected {
        return Err(BloomPageError::ColumnCountMismatch {
            expected,
            actual: values.len(),
        });
    }

    let mut sig = BloomSignature::zeroed(opts.bloom_length);
    for (col, val) in values.iter().enumerate() {
        if let Some(bytes) = val {
            sig.sign_value(col, bytes, opts.bits[col]);
        }
    }
    Ok(sig)
}

/// Builds a query [`BloomSignature`] from `(col_idx, value)` equality
/// predicates on any subset of indexed columns.
pub fn build_query_signature(
    opts: &BloomOptions,
    predicates: &[(usize, &[u8])],
) -> Result<BloomSignature, BloomPageError> {
    let num_cols = usize::from(opts.num_cols);
    let mut sig = BloomSignature::zeroed(opts.bloom_length);
    for &(col, bytes) in predicates {
        if col >= num_cols {
            return Err(BloomPageError::ColumnOutOfRange { col, num_cols });
        }
        sig.sign_value(col, bytes, opts.bits[col]);
    }
    Ok(sig)
}

/// A single on-disk Bloom index entry (`BloomTuple` in `contrib/bloom/bloom.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomTuple {
    /// Physical heap tuple address (`ctid`).
    pub heap_ptr: ItemPointer,
    /// Multi-column bit signature for the heap tuple.
    pub sign: BloomSignature,
}

/// 8-byte trailer stored in the special space of every Bloom index page
/// (`BloomPageOpaqueData`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloomPageOpaque {
    /// Number of packed [`BloomTuple`]s on this data page (`0` for metapage).
    pub maxoff: u16,
    /// Page flags (`0`, [`BLOOM_META`], or [`BLOOM_DELETED`]).
    pub flags: u16,
    /// Constant page identifier ([`BLOOM_PAGE_ID`]).
    pub bloom_page_id: u16,
    /// Reserved alignment padding.
    pub reserved: u16,
}

impl BloomPageOpaque {
    /// Encodes the 8-byte opaque trailer in little-endian order.
    pub fn encode(self) -> [u8; BLOOM_OPAQUE_SIZE] {
        let mut buf = [0u8; BLOOM_OPAQUE_SIZE];
        buf[0..2].copy_from_slice(&self.maxoff.to_le_bytes());
        buf[2..4].copy_from_slice(&self.flags.to_le_bytes());
        buf[4..6].copy_from_slice(&self.bloom_page_id.to_le_bytes());
        buf[6..8].copy_from_slice(&self.reserved.to_le_bytes());
        buf
    }

    /// Decodes the 8-byte opaque trailer from `buf`.
    pub fn decode(buf: &[u8]) -> Self {
        Self {
            maxoff: u16::from_le_bytes(buf[0..2].try_into().unwrap()),
            flags: u16::from_le_bytes(buf[2..4].try_into().unwrap()),
            bloom_page_id: u16::from_le_bytes(buf[4..6].try_into().unwrap()),
            reserved: u16::from_le_bytes(buf[6..8].try_into().unwrap()),
        }
    }
}

/// Decoded snapshot of the Bloom index metapage (Block 0).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomMetaData {
    /// Signature length and per-column bit configuration.
    pub opts: BloomOptions,
    /// Number of allocated data pages (blocks `1..=total_pages`).
    pub total_pages: u32,
    /// Total live tuples currently stored across all data pages.
    pub num_tuples: u64,
    /// Cached block numbers of data pages known to have free space.
    pub not_full_pages: Vec<BlockNumber>,
}

/// Encodes a [`BloomMetaData`] snapshot into an 8 KiB metapage.
pub fn encode_metapage(meta: &BloomMetaData) -> Page {
    let mut page = Page::new();
    let mut header = page.header();
    header.pd_special = BLOOM_PAGE_SPECIAL as u16;
    header.pd_upper = BLOOM_PAGE_SPECIAL as u16;

    let count = meta.not_full_pages.len().min(BLOOM_META_MAX_NOT_FULL);
    header.pd_lower = (META_NOT_FULL_OFFSET + count * 4) as u16;
    page.set_header(header);

    let mut raw = *page.as_bytes();
    let mut pos = PAGE_HEADER_SIZE;

    raw[pos..pos + 4].copy_from_slice(&BLOOM_MAGICK_NUMBER.to_le_bytes());
    pos += 4;
    raw[pos..pos + 2].copy_from_slice(&meta.opts.bloom_length.to_le_bytes());
    pos += 2;
    raw[pos..pos + 2].copy_from_slice(&meta.opts.num_cols.to_le_bytes());
    pos += 2;
    for &b in &meta.opts.bits {
        raw[pos..pos + 2].copy_from_slice(&b.to_le_bytes());
        pos += 2;
    }
    raw[pos..pos + 4].copy_from_slice(&meta.total_pages.to_le_bytes());
    pos += 4;
    raw[pos..pos + 8].copy_from_slice(&meta.num_tuples.to_le_bytes());
    pos += 8;
    raw[pos..pos + 4].copy_from_slice(&(count as u32).to_le_bytes());
    pos += 4;
    debug_assert_eq!(pos, META_NOT_FULL_OFFSET);

    for &blk in meta.not_full_pages.iter().take(count) {
        raw[pos..pos + 4].copy_from_slice(&blk.to_le_bytes());
        pos += 4;
    }

    let opaque = BloomPageOpaque {
        maxoff: 0,
        flags: BLOOM_META,
        bloom_page_id: BLOOM_PAGE_ID,
        reserved: 0,
    };
    raw[BLOOM_PAGE_SPECIAL..BLCKSZ].copy_from_slice(&opaque.encode());

    Page::from_bytes(raw)
}

/// Decodes and validates a Bloom index metapage.
pub fn decode_metapage(page: &Page) -> Result<BloomMetaData, BloomPageError> {
    let raw = page.as_bytes();
    let header = page.header();
    if usize::from(header.pd_special) != BLOOM_PAGE_SPECIAL {
        return Err(BloomPageError::CorruptMetapage);
    }

    let opaque = BloomPageOpaque::decode(&raw[BLOOM_PAGE_SPECIAL..BLCKSZ]);
    if opaque.bloom_page_id != BLOOM_PAGE_ID || (opaque.flags & BLOOM_META) == 0 {
        return Err(BloomPageError::CorruptMetapage);
    }

    let mut pos = PAGE_HEADER_SIZE;
    let magick = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
    if magick != BLOOM_MAGICK_NUMBER {
        return Err(BloomPageError::CorruptMetapage);
    }
    pos += 4;

    let bloom_length = u16::from_le_bytes(raw[pos..pos + 2].try_into().unwrap());
    pos += 2;
    let num_cols = u16::from_le_bytes(raw[pos..pos + 2].try_into().unwrap());
    pos += 2;

    let mut bits = [0u16; INDEX_MAX_KEYS];
    for slot in &mut bits {
        *slot = u16::from_le_bytes(raw[pos..pos + 2].try_into().unwrap());
        pos += 2;
    }

    let opts = BloomOptions {
        bloom_length,
        num_cols,
        bits,
    };
    opts.validate()
        .map_err(|_| BloomPageError::CorruptMetapage)?;

    let total_pages = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
    pos += 4;
    let num_tuples = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
    pos += 8;
    let count = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if count > BLOOM_META_MAX_NOT_FULL {
        return Err(BloomPageError::CorruptMetapage);
    }

    let mut not_full_pages = Vec::with_capacity(count);
    for _ in 0..count {
        let blk = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        not_full_pages.push(blk);
        pos += 4;
    }

    Ok(BloomMetaData {
        opts,
        total_pages,
        num_tuples,
        not_full_pages,
    })
}

/// Initializes a new empty Bloom data page.
pub fn new_data_page() -> Page {
    let mut page = Page::new();
    let mut header = page.header();
    header.pd_lower = PAGE_HEADER_SIZE as u16;
    header.pd_upper = BLOOM_PAGE_SPECIAL as u16;
    header.pd_special = BLOOM_PAGE_SPECIAL as u16;
    page.set_header(header);

    let mut raw = *page.as_bytes();
    let opaque = BloomPageOpaque {
        maxoff: 0,
        flags: 0,
        bloom_page_id: BLOOM_PAGE_ID,
        reserved: 0,
    };
    raw[BLOOM_PAGE_SPECIAL..BLCKSZ].copy_from_slice(&opaque.encode());
    Page::from_bytes(raw)
}

/// Reads the [`BloomPageOpaque`] trailer from `page`.
pub fn read_opaque(page: &Page) -> BloomPageOpaque {
    BloomPageOpaque::decode(&page.as_bytes()[BLOOM_PAGE_SPECIAL..BLCKSZ])
}

/// Appends `tuple` to a Bloom data page if there is room.
///
/// Returns `Ok(true)` if inserted, or `Ok(false)` if the page is full.
pub fn page_add_tuple(
    page: &mut Page,
    opts: &BloomOptions,
    tuple: &BloomTuple,
    blkno: BlockNumber,
) -> Result<bool, BloomPageError> {
    let mut opaque = read_opaque(page);
    if opaque.bloom_page_id != BLOOM_PAGE_ID {
        return Err(BloomPageError::CorruptDataPage(blkno));
    }

    let tuple_size = opts.tuple_size();
    let max_tuples = opts.max_tuples_per_page();
    if usize::from(opaque.maxoff) >= max_tuples {
        return Ok(false);
    }

    let offset = PAGE_HEADER_SIZE + usize::from(opaque.maxoff) * tuple_size;
    if offset + tuple_size > BLOOM_PAGE_SPECIAL {
        return Ok(false);
    }

    let mut raw = *page.as_bytes();
    write_tuple_at(&mut raw, offset, tuple);

    opaque.maxoff += 1;
    opaque.flags &= !BLOOM_DELETED;
    raw[BLOOM_PAGE_SPECIAL..BLCKSZ].copy_from_slice(&opaque.encode());

    let mut updated = Page::from_bytes(raw);
    let mut header = updated.header();
    header.pd_lower = (offset + tuple_size) as u16;
    header.pd_upper = BLOOM_PAGE_SPECIAL as u16;
    header.pd_special = BLOOM_PAGE_SPECIAL as u16;
    updated.set_header(header);
    *page = updated;

    Ok(true)
}

/// Scans all packed [`BloomTuple`]s on a data page and collects every
/// `heap_ptr` whose signature contains `query`.
pub fn page_scan_matching(
    page: &Page,
    opts: &BloomOptions,
    query: &BloomSignature,
    blkno: BlockNumber,
    out: &mut Vec<ItemPointer>,
) -> Result<(), BloomPageError> {
    let opaque = read_opaque(page);
    if opaque.bloom_page_id != BLOOM_PAGE_ID {
        return Err(BloomPageError::CorruptDataPage(blkno));
    }
    if (opaque.flags & BLOOM_DELETED) != 0 || opaque.maxoff == 0 {
        return Ok(());
    }

    let raw = page.as_bytes();
    let tuple_size = opts.tuple_size();
    let word_count = usize::from(opts.bloom_length);
    let count = usize::from(opaque.maxoff);

    if PAGE_HEADER_SIZE + count * tuple_size > BLOOM_PAGE_SPECIAL {
        return Err(BloomPageError::CorruptDataPage(blkno));
    }

    for i in 0..count {
        let base = PAGE_HEADER_SIZE + i * tuple_size;
        let sig_base = base + TUPLE_TID_SIZE;
        let mut matched = true;
        for (w, &q_word) in query.words.iter().enumerate().take(word_count) {
            let off = sig_base + w * 2;
            let t_word = u16::from_le_bytes(raw[off..off + 2].try_into().unwrap());
            if (t_word & q_word) != q_word {
                matched = false;
                break;
            }
        }
        if matched {
            let block = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
            let offset = u16::from_le_bytes(raw[base + 4..base + 6].try_into().unwrap());
            out.push(ItemPointer { block, offset });
        }
    }

    Ok(())
}

/// Decodes all packed [`BloomTuple`]s on a data page.
pub fn page_read_tuples(
    page: &Page,
    opts: &BloomOptions,
    blkno: BlockNumber,
) -> Result<Vec<BloomTuple>, BloomPageError> {
    let opaque = read_opaque(page);
    if opaque.bloom_page_id != BLOOM_PAGE_ID {
        return Err(BloomPageError::CorruptDataPage(blkno));
    }
    if (opaque.flags & BLOOM_DELETED) != 0 || opaque.maxoff == 0 {
        return Ok(Vec::new());
    }

    let raw = page.as_bytes();
    let tuple_size = opts.tuple_size();
    let word_count = usize::from(opts.bloom_length);
    let count = usize::from(opaque.maxoff);

    if PAGE_HEADER_SIZE + count * tuple_size > BLOOM_PAGE_SPECIAL {
        return Err(BloomPageError::CorruptDataPage(blkno));
    }

    let mut tuples = Vec::with_capacity(count);
    for i in 0..count {
        let base = PAGE_HEADER_SIZE + i * tuple_size;
        let block = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
        let offset = u16::from_le_bytes(raw[base + 4..base + 6].try_into().unwrap());
        let mut words = Vec::with_capacity(word_count);
        let sig_base = base + TUPLE_TID_SIZE;
        for w in 0..word_count {
            let off = sig_base + w * 2;
            words.push(u16::from_le_bytes(raw[off..off + 2].try_into().unwrap()));
        }
        tuples.push(BloomTuple {
            heap_ptr: ItemPointer { block, offset },
            sign: BloomSignature { words },
        });
    }
    Ok(tuples)
}

/// Rewrites a data page with `live_tuples` (compacting after vacuum). If
/// `live_tuples` is empty, marks the page with [`BLOOM_DELETED`].
pub fn page_rewrite_tuples(opts: &BloomOptions, live_tuples: &[BloomTuple]) -> Page {
    let mut page = new_data_page();
    let mut raw = *page.as_bytes();
    let tuple_size = opts.tuple_size();

    for (i, tup) in live_tuples.iter().enumerate() {
        let base = PAGE_HEADER_SIZE + i * tuple_size;
        write_tuple_at(&mut raw, base, tup);
    }

    let flags = if live_tuples.is_empty() {
        BLOOM_DELETED
    } else {
        0
    };
    let opaque = BloomPageOpaque {
        maxoff: live_tuples.len() as u16,
        flags,
        bloom_page_id: BLOOM_PAGE_ID,
        reserved: 0,
    };
    raw[BLOOM_PAGE_SPECIAL..BLCKSZ].copy_from_slice(&opaque.encode());

    page = Page::from_bytes(raw);
    let mut header = page.header();
    header.pd_lower = (PAGE_HEADER_SIZE + live_tuples.len() * tuple_size) as u16;
    header.pd_upper = BLOOM_PAGE_SPECIAL as u16;
    header.pd_special = BLOOM_PAGE_SPECIAL as u16;
    page.set_header(header);
    page
}

fn write_tuple_at(raw: &mut [u8; BLCKSZ], base: usize, tuple: &BloomTuple) {
    raw[base..base + 4].copy_from_slice(&tuple.heap_ptr.block.to_le_bytes());
    raw[base + 4..base + 6].copy_from_slice(&tuple.heap_ptr.offset.to_le_bytes());
    let mut pos = base + TUPLE_TID_SIZE;
    for &word in &tuple.sign.words {
        raw[pos..pos + 2].copy_from_slice(&word.to_le_bytes());
        pos += 2;
    }
}
