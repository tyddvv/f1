//! PostgreSQL-style Bitmap Index Scan, `TIDBitmap`, and Bitmap Heap Scan.
//!
//! Mirrors `src/backend/nodes/tidbitmap.c` and
//! `src/backend/executor/nodeBitmapHeapscan.c`:
//! - [`tidbitmap`] — [`TIDBitmap`] with exact per-page offset bitsets,
//!   automatic `work_mem`-bounded lossy chunk degradation, `union` (`BitmapOr`),
//!   `intersect` (`BitmapAnd`), and physical block order iteration.
//! - [`scan`] — [`BitmapHeapScan`] supporting synchronous and [`buffer::ReadStream`]
//!   prefetched heap reads, exact/lossy recheck filtering, and Bitmap Index Scan
//!   helpers for [`crate::BTreeIndex`], [`crate::HashIndex`], and
//!   [`crate::BloomIndex`].

pub mod scan;
pub mod tidbitmap;

pub use scan::{
    bitmap_index_scan_bloom_eq, bitmap_index_scan_btree_eq, bitmap_index_scan_btree_range,
    bitmap_index_scan_hash_eq, BitmapHeapScan, BitmapHeapTuple, BitmapScanError, BitmapScanStats,
};
pub use tidbitmap::{
    TBMIterateResult, TBMIterator, TIDBitmap, DEFAULT_WORK_MEM, EXACT_PAGE_BYTES,
    LOSSY_CHUNK_BYTES, MAX_OFFSETS_PER_PAGE, PAGES_PER_CHUNK, WORDS_PER_CHUNK, WORDS_PER_PAGE,
};
