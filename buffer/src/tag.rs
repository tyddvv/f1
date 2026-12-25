//! PostgreSQL-style `BufferTag` identifying a disk block inside the buffer pool.
//!
//! Mirrors `struct buftag` from `src/include/storage/buf_internals.h` and
//! `BufTableHashCode` / `BufTableHashPartition` from
//! `src/backend/storage/buffer/buf_table.c`.

use disk_manager::{BlockNumber, ForkNumber, RelFileLocator};
use std::fmt;

/// Number of lock partitions guarding the buffer lookup hash table.
///
/// Matches PostgreSQL's `NUM_BUFFER_PARTITIONS` (`128`).
pub const NUM_BUFFER_PARTITIONS: usize = 128;

/// Zero-based index into the buffer pool descriptor and page arrays (`buf_id`).
pub type BufferId = usize;

/// Unique key for a page in the buffer lookup hash table (`BufferTag`).
///
/// Identical to PostgreSQL's `(RelFileLocator, ForkNumber, BlockNumber)` triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferTag {
    /// Physical relation identifier (tablespace, database, relfilenode).
    pub locator: RelFileLocator,
    /// Relation fork (`Main`, `Fsm`, `Vm`, `Init`).
    pub fork: ForkNumber,
    /// Zero-based block number within the fork.
    pub block_num: BlockNumber,
}

impl BufferTag {
    /// Creates a new `BufferTag`.
    pub const fn new(locator: RelFileLocator, fork: ForkNumber, block_num: BlockNumber) -> Self {
        Self {
            locator,
            fork,
            block_num,
        }
    }

    /// Computes a deterministic 32-bit hash code for this tag (`BufTableHashCode`).
    ///
    /// Uses FNV-1a over the canonical tag fields so the same tag always maps to
    /// the same partition regardless of process seed.
    pub fn hash_code(&self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        for byte in self.locator.spc_oid.to_le_bytes() {
            h ^= u32::from(byte);
            h = h.wrapping_mul(0x0100_0193);
        }
        for byte in self.locator.db_oid.to_le_bytes() {
            h ^= u32::from(byte);
            h = h.wrapping_mul(0x0100_0193);
        }
        for byte in self.locator.rel_number.to_le_bytes() {
            h ^= u32::from(byte);
            h = h.wrapping_mul(0x0100_0193);
        }
        let fork_byte = match self.fork {
            ForkNumber::Main => 0u8,
            ForkNumber::Fsm => 1u8,
            ForkNumber::Vm => 2u8,
            ForkNumber::Init => 3u8,
        };
        h ^= u32::from(fork_byte);
        h = h.wrapping_mul(0x0100_0193);
        for byte in self.block_num.to_le_bytes() {
            h ^= u32::from(byte);
            h = h.wrapping_mul(0x0100_0193);
        }
        h
    }

    /// Returns the lock partition index for `hash_code` (`BufTableHashPartition`).
    pub const fn partition_for_hash(hash_code: u32) -> usize {
        (hash_code as usize) % NUM_BUFFER_PARTITIONS
    }

    /// Returns the lock partition index for this tag.
    pub fn partition(&self) -> usize {
        Self::partition_for_hash(self.hash_code())
    }
}

impl fmt::Display for BufferTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "({}/{}/{}, {:?}, blk {})",
            self.locator.spc_oid,
            self.locator.db_oid,
            self.locator.rel_number,
            self.fork,
            self.block_num
        )
    }
}
