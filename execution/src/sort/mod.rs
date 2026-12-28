//! PostgreSQL-style sorting subsystem (`tuplesort.c`, `sort_template.h`,
//! `logtape.c`, `hyperloglog.c`).
//!
//! - [`qsort`] — Bentley–McIlroy 3-way quicksort with Tukey's ninther pivot
//!   selection, presorted-input insertion sort fast path, and `datum1`
//!   abbreviated keys.
//! - [`hyperloglog`] — Compact `HyperLogLog` cardinality estimator used by
//!   `varstr_abbrev_abort` to abort abbreviation on colliding prefixes.
//! - [`normalize`] — Order-preserving binary key normalization for typed SQL
//!   values (`Bool`, `Int32`, `Int64`, `Float64`, `Bytes`, case-insensitive
//!   collation text, and multi-column composite keys).
//! - [`logtape`] — Logical tape set for spilling sorted runs to disk and
//!   streaming them back during external merges.
//! - [`tuplesort`] — [`Tuplesort`] engine supporting in-memory quicksort,
//!   Top-N bounded heapsort (`LIMIT k`), and `work_mem`-bounded external K-way
//!   merge sort.

pub mod hyperloglog;
pub mod logtape;
pub mod normalize;
pub mod qsort;
pub mod tuplesort;

pub use hyperloglog::{HyperLogLog, DEFAULT_HLL_BIT_WIDTH};
pub use logtape::{LogicalTapeSet, TapeReader};
pub use normalize::{normalize_composite_key, normalize_single_key, SortKeyValue};
pub use qsort::{abbreviate_key_bytes, pg_qsort, pg_qsort_by};
pub use tuplesort::{
    compare_sort_tuples, NullsOrder, SortDirection, SortMethod, SortTuple, Tuplesort,
    TuplesortStats, DEFAULT_ABBREV_CHECK_THRESHOLD,
};
