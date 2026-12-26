//! PostgreSQL's five hash table & hash index implementations.
//!
//! - [`dynahash`] — Dynamic separate-chaining hash table with segmented bucket
//!   directory and incremental Litwin bucket splits (`dynahash.c`).
//! - [`simplehash`] — Flat open-addressed hash table with linear probing,
//!   Robin Hood displacement, and backward-shift deletion (`simplehash.h`).
//! - [`dshash`] — Concurrent 128-partition dynamically growing hash table
//!   (`dshash.c`).
//! - [`hashjoin`] — Hybrid / Grace Hash Join with in-memory skew buckets and
//!   dynamic multi-batch disk spilling (`nodeHash.c`).
//! - [`hash_index`] — On-disk Linear Hashing index stored in 8 KiB slotted
//!   pages via [`buffer::BufferPoolManager`] (`src/backend/access/hash/`).

pub mod dshash;
pub mod dynahash;
pub mod hash_index;
pub mod hashjoin;
pub mod simplehash;

pub use dshash::{DsHash, DSHASH_MAX_LOAD_FACTOR, DSHASH_NUM_PARTITIONS};
pub use dynahash::{DynaHash, DEFAULT_FILL_FACTOR, DEFAULT_SEG_SIZE};
pub use hash_index::{
    hash_key_u32, hash_to_bucket, HashIndex, HashIndexError, HashMetaData, HashPageOpaque,
    HASH_MAGIC, HASH_METAPAGE, HASHO_PAGE_ID, INVALID_BLOCK, LH_BUCKET_PAGE, LH_META_PAGE,
    LH_OVERFLOW_PAGE, MAX_HASH_BUCKETS,
};
pub use hashjoin::{HashJoinStats, HybridHashJoin, JoinMatch};
pub use simplehash::SimpleHash;
