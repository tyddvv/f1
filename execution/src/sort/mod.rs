//! PostgreSQL-style sorting subsystem (`tuplesort.c`, `sort_template.h`,
//! `logtape.c`).
//!
//! - [`qsort`] — Bentley–McIlroy 3-way quicksort with Tukey's ninther pivot
//!   selection, presorted-input insertion sort fast path, and `datum1`
//!   abbreviated keys.
//! - [`logtape`] — Logical tape set for spilling sorted runs to disk and
//!   streaming them back during external merges.
//! - [`tuplesort`] — [`Tuplesort`] engine supporting in-memory quicksort,
//!   Top-N bounded heapsort (`LIMIT k`), and `work_mem`-bounded external K-way
//!   merge sort.

pub mod logtape;
pub mod qsort;
pub mod tuplesort;

pub use logtape::{LogicalTapeSet, TapeReader};
pub use qsort::{abbreviate_key_bytes, pg_qsort, pg_qsort_by};
pub use tuplesort::{
    compare_sort_tuples, NullsOrder, SortDirection, SortMethod, SortTuple, Tuplesort,
    TuplesortStats,
};
