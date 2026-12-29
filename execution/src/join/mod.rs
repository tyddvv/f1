//! PostgreSQL-style Join Executor subsystem (`nodeNestloop.c`, `nodeMemoize.c`,
//! `nodeMergejoin.c`, `nodeHashjoin.c`, `nodeHash.c`).
//!
//! Implements all three PostgreSQL physical join execution families:
//! - [`nestloop`] — **Nested Loop Join** (`NestLoopNode`: tuple-at-a-time
//!   naïve / materialized / theta joins with optional PG 14+ `Memoize` cache)
//!   and **Index Nested Loop Join** (`IndexNestLoopNode` with parameterized
//!   [`BTreeIndexProbe`], [`HashIndexProbe`], and custom [`InnerIndexProbe`]
//!   lookups).
//! - [`mergejoin`] — **Sort-Merge Join** (`MergeJoinNode`) over presorted
//!   streams or [`crate::sort::Tuplesort`] (in-memory quicksort and external
//!   K-way merge sort) using PostgreSQL's Mark/Restore state machine for
//!   many-to-many duplicate keys.
//! - [`hashjoin`] — **Hybrid Hash Join** (`HashJoinNode`) supporting
//!   single-batch in-memory joins (`Batches: 1`), dynamic multi-batch disk
//!   spilling (`ExecHashIncreaseNumBatches` with batch 0 pinned in memory and
//!   `grow_enabled` skew guard), and dedicated in-memory MCV skew buckets.

pub mod hashjoin;
pub mod mergejoin;
pub mod nestloop;

pub use hashjoin::{HashJoinNode, HashJoinNodeStats};
pub use mergejoin::{MergeJoinNode, MergeJoinStats};
pub use nestloop::{
    BTreeIndexProbe, FnIndexProbe, HashIndexProbe, IndexNestLoopNode, InnerIndexProbe,
    NestLoopNode, NestLoopStats,
};

use crate::agg::AggValue;
use crate::sort::{normalize_composite_key, NullsOrder, SortDirection, SortKeyValue};
use std::io;

/// Optional extra non-equi join filter predicate (`joinqual` in PostgreSQL).
pub type JoinFilter = Box<dyn Fn(&[AggValue], &[AggValue]) -> bool>;

/// SQL join semantics supported by PostgreSQL's join executors (`JoinType` in
/// `src/include/nodes/nodes.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinType {
    /// `INNER JOIN` — emits matching `(outer, inner)` pairs.
    Inner,
    /// `LEFT OUTER JOIN` — emits matching pairs plus unmatched outer rows
    /// padded with `NULL`s on the inner side.
    Left,
    /// `RIGHT OUTER JOIN` — emits matching pairs plus unmatched inner rows
    /// padded with `NULL`s on the outer side.
    Right,
    /// `FULL OUTER JOIN` — emits matching pairs plus unmatched rows from both
    /// sides padded with `NULL`s.
    Full,
    /// `LEFT SEMI JOIN` (`EXISTS` / `IN`) — emits each outer row at most once
    /// if at least one inner row matches (output contains outer columns only).
    Semi,
    /// `LEFT ANTI JOIN` (`NOT EXISTS`) — emits each outer row that has zero
    /// matching inner rows (output contains outer columns only).
    Anti,
}

/// Equi-join key column mapping between outer and inner input tuples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinKeySpec {
    /// Column indices on the outer (left) input row.
    pub outer_cols: Vec<usize>,
    /// Column indices on the inner (right) input row.
    pub inner_cols: Vec<usize>,
}

impl JoinKeySpec {
    /// Creates a composite equi-join key specification (`outer[i] = inner[i]`).
    pub fn new(outer_cols: Vec<usize>, inner_cols: Vec<usize>) -> Self {
        Self {
            outer_cols,
            inner_cols,
        }
    }

    /// Convenience constructor for a single-column equi-join
    /// (`outer[outer_col] = inner[inner_col]`).
    pub fn single(outer_col: usize, inner_col: usize) -> Self {
        Self {
            outer_cols: vec![outer_col],
            inner_cols: vec![inner_col],
        }
    }

    /// Validates that outer and inner key column lists have matching arity.
    pub(crate) fn validate(&self) -> io::Result<()> {
        if self.outer_cols.len() != self.inner_cols.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "join key column count mismatch: outer has {}, inner has {}",
                    self.outer_cols.len(),
                    self.inner_cols.len()
                ),
            ));
        }
        Ok(())
    }
}

/// Extracts non-`NULL` equi-join key values from `row`.
///
/// Follows SQL three-valued logic for `=`: if **any** join key column is
/// [`AggValue::Null`] (or out of bounds), returns `None` because `NULL = NULL`
/// evaluates to `UNKNOWN` and never satisfies an equi-join predicate.
pub fn extract_join_key(cols: &[usize], row: &[AggValue]) -> Option<Vec<AggValue>> {
    let mut keys = Vec::with_capacity(cols.len());
    for &idx in cols {
        let val = row.get(idx)?;
        if matches!(val, AggValue::Null) {
            return None;
        }
        keys.push(val.clone());
    }
    Some(keys)
}

/// Encodes a non-`NULL` join key tuple into canonical bytes for hash joins and
/// [`access::HashIndex`] probes.
///
/// Canonicalizes `-0.0` to `+0.0` and all `NaN` bit patterns to a single
/// canonical `NaN` so equal [`AggValue`] keys always produce identical bytes
/// and identical hash values.
pub fn encode_join_key(keys: &[AggValue]) -> Vec<u8> {
    let mut out = Vec::with_capacity(keys.len() * 10);
    for val in keys {
        match val {
            AggValue::Null => out.push(0u8),
            AggValue::Int64(v) => {
                out.push(1u8);
                out.extend_from_slice(&v.to_le_bytes());
            }
            AggValue::Float64(v) => {
                out.push(2u8);
                let bits = if v.is_nan() {
                    0x7ff8_0000_0000_0000u64
                } else if *v == 0.0 {
                    0.0f64.to_bits()
                } else {
                    v.to_bits()
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            AggValue::Text(s) => {
                let bytes = s.as_bytes();
                out.push(3u8);
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            AggValue::Bytes(b) => {
                out.push(4u8);
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
        }
    }
    out
}

/// Encodes a non-`NULL` join key tuple into order-preserving composite bytes
/// suitable for [`crate::sort::Tuplesort`] and [`access::BTreeIndex`] lookups.
///
/// Unsigned byte comparison (`Ord::cmp`) on two outputs matches [`AggValue`]'s
/// total order across all supported SQL types.
pub fn normalize_join_key(keys: &[AggValue]) -> Vec<u8> {
    let mut out = Vec::with_capacity(keys.len() * 12);
    for val in keys {
        let rank = match val {
            AggValue::Null => 0u8,
            AggValue::Int64(_) => 1,
            AggValue::Float64(_) => 2,
            AggValue::Text(_) => 3,
            AggValue::Bytes(_) => 4,
        };
        out.push(rank);
        let sort_val: SortKeyValue = val.to_sort_key_value();
        let encoded =
            normalize_composite_key(&[(&sort_val, SortDirection::Asc, NullsOrder::NullsLast)]);
        out.extend_from_slice(&encoded);
    }
    out
}

/// Concatenates `outer` and `inner` rows into a single joined output tuple.
pub(crate) fn combine_rows(outer: &[AggValue], inner: &[AggValue]) -> Vec<AggValue> {
    let mut out = Vec::with_capacity(outer.len() + inner.len());
    out.extend_from_slice(outer);
    out.extend_from_slice(inner);
    out
}

/// Emits an unmatched outer row padded with `inner_width` `NULL`s (`LEFT`/`FULL`).
pub(crate) fn combine_outer_null(outer: &[AggValue], inner_width: usize) -> Vec<AggValue> {
    let mut out = Vec::with_capacity(outer.len() + inner_width);
    out.extend_from_slice(outer);
    out.resize(outer.len() + inner_width, AggValue::Null);
    out
}

/// Emits an unmatched inner row padded with `outer_width` `NULL`s (`RIGHT`/`FULL`).
pub(crate) fn combine_null_inner(outer_width: usize, inner: &[AggValue]) -> Vec<AggValue> {
    let mut out = Vec::with_capacity(outer_width + inner.len());
    out.resize(outer_width, AggValue::Null);
    out.extend_from_slice(inner);
    out
}

/// Estimates heap + stack memory footprint of a row in bytes for `work_mem` accounting.
pub(crate) fn row_mem_bytes(row: &[AggValue]) -> usize {
    std::mem::size_of::<Vec<AggValue>>() + row.iter().map(AggValue::mem_bytes).sum::<usize>()
}
