//! PostgreSQL's Bloom filter and Bloom index implementations.
//!
//! - [`filter`] — In-memory Bloom filter (`src/backend/lib/bloomfilter.c`)
//!   using PostgreSQL's `hash_bytes_extended` (Jenkins `lookup3`) and
//!   Kirsch–Mitzenmacher / Dillinger–Manolios enhanced double hashing.
//! - [`page`] — On-disk 8 KiB page layout, metapage, and multi-column
//!   signature generation for PostgreSQL's `contrib/bloom` index access method.
//! - [`index`] — On-disk [`BloomIndex`] backed by [`buffer::BufferPoolManager`]
//!   supporting arbitrary multi-column equality queries and bulk vacuum.

pub mod filter;
pub mod index;
pub mod page;

pub use filter::{
    hash_bytes_extended, optimal_k_hash_funcs, BloomFilter, BloomFilterError, MAX_BLOOM_BYTES,
    MAX_HASH_FUNCS,
};
pub use index::{BloomIndex, BloomIndexError, BloomVacuumStats};
pub use page::{
    BloomMetaData, BloomOptions, BloomPageError, BloomPageOpaque, BloomSignature, BloomTuple,
    BLOOM_DELETED, BLOOM_MAGICK_NUMBER, BLOOM_META, BLOOM_METAPAGE_BLKNO, BLOOM_META_MAX_NOT_FULL,
    BLOOM_OPAQUE_SIZE, BLOOM_PAGE_ID, BLOOM_PAGE_SPECIAL, DEFAULT_BLOOM_BITS, DEFAULT_BLOOM_LENGTH,
    INDEX_MAX_KEYS, MAX_BLOOM_LENGTH, SIGN_WORD_BITS,
};
