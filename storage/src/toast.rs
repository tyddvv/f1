//! PostgreSQL-style TOAST (The Oversized-Attribute Storage Technique).
//!
//! Mirrors the core mechanism from PostgreSQL's `heaptoast.c` / `detoast.c`:
//! - Values larger than [`TOAST_TUPLE_THRESHOLD`] (~2 KiB, `BLCKSZ / 4`) are
//!   optionally compressed and sliced into chunks of up to
//!   [`TOAST_MAX_CHUNK_SIZE`] bytes.
//! - Chunks are stored out-of-line as tuples inside a dedicated TOAST relation
//!   file managed by [`DiskManager`].
//! - The main heap tuple stores only an 18-byte [`ToastPointer`]
//!   (`varatt_external`), keeping the tuple well within the 8 KiB page limit.
//!
//! Note: compression uses a simple lossless Run-Length Encoding (`Rle`) as a
//! zero-dependency stand-in for PostgreSQL's `pglz` / `lz4`.

use crate::disk_manager::DiskManager;
use crate::relfile::{ForkNumber, Oid, RelFileLocator};
use std::fmt;
use std::io;

/// Byte length above which an attribute is considered oversized (~`BLCKSZ / 4`).
pub const TOAST_TUPLE_THRESHOLD: usize = 2000;

/// Maximum raw payload bytes stored in a single TOAST chunk tuple.
pub const TOAST_MAX_CHUNK_SIZE: usize = 2000;

/// Serialized size of a `ToastPointer` (`varatt_external` = 2-byte tag + 16-byte body).
pub const TOAST_POINTER_SIZE: usize = 18;

/// `va_tag` byte for an on-disk external TOAST pointer (`VARTAG_ONDISK` in PostgreSQL).
const VARTAG_ONDISK: u8 = 0x01;

/// `va_header` byte marking a 1-byte-header external varlena (`0x01` in PostgreSQL).
const VARATT_EXTERNAL_HEADER: u8 = 0x01;

/// Compression method applied before chunking a toasted value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ToastCompression {
    /// Stored uncompressed.
    None = 0,
    /// Lossless byte run-length encoding (lightweight stand-in for `pglz`/`lz4`).
    Rle = 1,
}

impl ToastCompression {
    fn from_bits(bits: u32) -> Result<Self, ToastError> {
        match bits {
            0 => Ok(ToastCompression::None),
            1 => Ok(ToastCompression::Rle),
            other => Err(ToastError::InvalidCompression(other)),
        }
    }
}

/// Errors produced when encoding, decoding, or detoasting TOAST data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToastError {
    /// Byte slice is shorter than expected for a pointer or chunk.
    Truncated {
        /// Minimum bytes required.
        expected: usize,
        /// Bytes actually present.
        actual: usize,
    },
    /// Buffer does not start with a valid on-disk TOAST pointer tag.
    InvalidPointerTag,
    /// Unknown compression method encoded in `va_extinfo`.
    InvalidCompression(u32),
    /// Decompressed or reassembled bytes did not match `raw_size`.
    SizeMismatch {
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// Referenced `value_id` had no chunks in the TOAST relation.
    MissingChunks(Oid),
}

impl fmt::Display for ToastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToastError::Truncated { expected, actual } => {
                write!(
                    f,
                    "TOAST data truncated: expected {expected} bytes, got {actual}"
                )
            }
            ToastError::InvalidPointerTag => write!(f, "invalid TOAST pointer tag"),
            ToastError::InvalidCompression(c) => write!(f, "invalid TOAST compression id: {c}"),
            ToastError::SizeMismatch { expected, actual } => {
                write!(
                    f,
                    "TOAST size mismatch: expected {expected} bytes, got {actual}"
                )
            }
            ToastError::MissingChunks(id) => write!(f, "missing TOAST chunks for value_id {id}"),
        }
    }
}

impl std::error::Error for ToastError {}

/// Returns `true` if a payload of `len` bytes exceeds [`TOAST_TUPLE_THRESHOLD`].
pub const fn should_toast(len: usize) -> bool {
    len > TOAST_TUPLE_THRESHOLD
}

/// Compact 18-byte on-disk pointer stored inside a main heap tuple (`varatt_external`).
///
/// ```text
/// Offset  Size  Field
/// ------  ----  ---------------------------------------------------------
/// 0       1     va_header     (0x01 = external varlena)
/// 1       1     va_tag        (0x01 = VARTAG_ONDISK)
/// 2       4     va_rawsize    Original uncompressed byte length (u32 LE)
/// 6       4     va_extinfo    Low 30 bits: ext_size; top 2 bits: compression
/// 10      4     va_valueid    Chunk ID in the TOAST relation (Oid / u32 LE)
/// 14      4     va_toastrelid Relfilenode OID of the TOAST relation (u32 LE)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToastPointer {
    /// Original uncompressed byte length of the attribute value.
    pub raw_size: u32,
    /// Stored byte length across all TOAST chunks (equals `raw_size` if uncompressed).
    pub ext_size: u32,
    /// Compression algorithm applied to the stored bytes.
    pub compression: ToastCompression,
    /// Unique identifier grouping this value's chunks in the TOAST relation.
    pub value_id: Oid,
    /// Relfilenode OID of the backing TOAST relation.
    pub toast_rel_id: Oid,
}

impl ToastPointer {
    /// Encodes this pointer into PostgreSQL's 18-byte `varatt_external` layout.
    pub fn encode(&self) -> [u8; TOAST_POINTER_SIZE] {
        let mut buf = [0u8; TOAST_POINTER_SIZE];
        let ext_info = (self.ext_size & 0x3FFF_FFFF) | ((self.compression as u32) << 30);
        buf[0] = VARATT_EXTERNAL_HEADER;
        buf[1] = VARTAG_ONDISK;
        buf[2..6].copy_from_slice(&self.raw_size.to_le_bytes());
        buf[6..10].copy_from_slice(&ext_info.to_le_bytes());
        buf[10..14].copy_from_slice(&self.value_id.to_le_bytes());
        buf[14..18].copy_from_slice(&self.toast_rel_id.to_le_bytes());
        buf
    }

    /// Decodes an 18-byte `varatt_external` pointer from raw bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, ToastError> {
        if bytes.len() < TOAST_POINTER_SIZE {
            return Err(ToastError::Truncated {
                expected: TOAST_POINTER_SIZE,
                actual: bytes.len(),
            });
        }
        if bytes[0] != VARATT_EXTERNAL_HEADER || bytes[1] != VARTAG_ONDISK {
            return Err(ToastError::InvalidPointerTag);
        }

        let raw_size = u32::from_le_bytes(bytes[2..6].try_into().unwrap());
        let ext_info = u32::from_le_bytes(bytes[6..10].try_into().unwrap());
        let ext_size = ext_info & 0x3FFF_FFFF;
        let compression = ToastCompression::from_bits(ext_info >> 30)?;
        let value_id = u32::from_le_bytes(bytes[10..14].try_into().unwrap());
        let toast_rel_id = u32::from_le_bytes(bytes[14..18].try_into().unwrap());

        Ok(Self {
            raw_size,
            ext_size,
            compression,
            value_id,
            toast_rel_id,
        })
    }
}

/// A single ordered chunk stored as a tuple inside a TOAST relation (`pg_toast_*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToastChunk {
    /// Identifier matching [`ToastPointer::value_id`].
    pub chunk_id: Oid,
    /// Zero-based sequence number of this chunk within the value.
    pub chunk_seq: u32,
    /// Raw chunk payload bytes (up to [`TOAST_MAX_CHUNK_SIZE`]).
    pub data: Vec<u8>,
}

impl ToastChunk {
    /// Serializes this chunk into bytes (`chunk_id` + `chunk_seq` + `len` + `data`).
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(12 + self.data.len());
        buf.extend_from_slice(&self.chunk_id.to_le_bytes());
        buf.extend_from_slice(&self.chunk_seq.to_le_bytes());
        buf.extend_from_slice(&(self.data.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.data);
        buf
    }

    /// Deserializes a chunk stored in a TOAST relation page.
    pub fn decode(bytes: &[u8]) -> Result<Self, ToastError> {
        if bytes.len() < 12 {
            return Err(ToastError::Truncated {
                expected: 12,
                actual: bytes.len(),
            });
        }
        let chunk_id = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let chunk_seq = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if bytes.len() < 12 + len {
            return Err(ToastError::Truncated {
                expected: 12 + len,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            chunk_id,
            chunk_seq,
            data: bytes[12..12 + len].to_vec(),
        })
    }
}

/// Manages out-of-line TOAST chunks stored in a dedicated relation via [`DiskManager`].
pub struct ToastTable<'a> {
    disk_manager: &'a DiskManager,
    locator: RelFileLocator,
    next_value_id: Oid,
}

impl<'a> ToastTable<'a> {
    /// Opens or creates a handle to the TOAST relation at `locator`.
    pub fn new(disk_manager: &'a DiskManager, locator: RelFileLocator) -> Self {
        Self {
            disk_manager,
            locator,
            next_value_id: 1,
        }
    }

    /// Returns the backing TOAST relation locator.
    pub fn locator(&self) -> RelFileLocator {
        self.locator
    }

    /// Stores `raw` out-of-line as chunks in the TOAST relation and returns a [`ToastPointer`].
    ///
    /// When `compress` is `true`, applies lossless RLE compression and keeps the
    /// compressed representation only if it is strictly smaller than `raw`.
    pub fn toast_value(&mut self, raw: &[u8], compress: bool) -> io::Result<ToastPointer> {
        if !self.disk_manager.exists(self.locator, ForkNumber::Main) {
            self.disk_manager
                .create_relation(self.locator, ForkNumber::Main)?;
        }

        let (compression, payload) = if compress {
            let compressed = rle_compress(raw);
            if compressed.len() < raw.len() {
                (ToastCompression::Rle, compressed)
            } else {
                (ToastCompression::None, raw.to_vec())
            }
        } else {
            (ToastCompression::None, raw.to_vec())
        };

        let value_id = self.next_value_id;
        self.next_value_id += 1;

        for (seq, slice) in payload.chunks(TOAST_MAX_CHUNK_SIZE).enumerate() {
            let chunk = ToastChunk {
                chunk_id: value_id,
                chunk_seq: seq as u32,
                data: slice.to_vec(),
            };
            self.disk_manager
                .insert_tuple(self.locator, ForkNumber::Main, &chunk.encode())?;
        }

        Ok(ToastPointer {
            raw_size: raw.len() as u32,
            ext_size: payload.len() as u32,
            compression,
            value_id,
            toast_rel_id: self.locator.rel_number,
        })
    }

    /// Reassembles (and decompresses, if needed) the value referenced by `ptr`.
    pub fn detoast_value(&self, ptr: &ToastPointer) -> io::Result<Vec<u8>> {
        let num_blocks = self.disk_manager.nblocks(self.locator, ForkNumber::Main)?;
        let mut chunks: Vec<ToastChunk> = Vec::new();

        for block in 0..num_blocks {
            let page = self
                .disk_manager
                .read_page(self.locator, ForkNumber::Main, block)?;
            for (_off, raw_tuple) in page.items() {
                let chunk = ToastChunk::decode(raw_tuple)
                    .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
                if chunk.chunk_id == ptr.value_id {
                    chunks.push(chunk);
                }
            }
        }

        if chunks.is_empty() && ptr.ext_size > 0 {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                ToastError::MissingChunks(ptr.value_id),
            ));
        }

        chunks.sort_by_key(|c| c.chunk_seq);

        let mut stored = Vec::with_capacity(ptr.ext_size as usize);
        for chunk in chunks {
            stored.extend_from_slice(&chunk.data);
        }

        if stored.len() != ptr.ext_size as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ToastError::SizeMismatch {
                    expected: ptr.ext_size as usize,
                    actual: stored.len(),
                },
            ));
        }

        let result = match ptr.compression {
            ToastCompression::None => stored,
            ToastCompression::Rle => rle_decompress(&stored)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?,
        };

        if result.len() != ptr.raw_size as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ToastError::SizeMismatch {
                    expected: ptr.raw_size as usize,
                    actual: result.len(),
                },
            ));
        }

        Ok(result)
    }
}

/// Simple lossless Run-Length Encoding: pairs of `(count: u8, byte: u8)`.
fn rle_compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < input.len() {
        let byte = input[i];
        let mut count: u8 = 1;
        while i + (count as usize) < input.len()
            && input[i + (count as usize)] == byte
            && count < u8::MAX
        {
            count += 1;
        }
        out.push(count);
        out.push(byte);
        i += count as usize;
    }
    out
}

/// Reverses [`rle_compress`].
fn rle_decompress(input: &[u8]) -> Result<Vec<u8>, ToastError> {
    #[allow(clippy::manual_is_multiple_of)]
    if input.len() % 2 != 0 {
        return Err(ToastError::Truncated {
            expected: input.len() + 1,
            actual: input.len(),
        });
    }
    let mut out = Vec::new();
    for pair in input.as_chunks::<2>().0 {
        let count = pair[0] as usize;
        let byte = pair[1];
        out.resize(out.len() + count, byte);
    }
    Ok(out)
}
