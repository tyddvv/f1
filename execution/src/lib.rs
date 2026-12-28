//! Operator executor.
//!
//! Executes physical [`PlanNode`] trees produced by [`sql`] using the Volcano
//! (iterator) model, delegating storage reads and writes to [`access`].

pub mod agg;
pub mod sort;

use access::TableAccessMethod;
use sql::PlanNode;

pub use agg::{
    AggFunc, AggNode, AggSpec, AggState, AggStats, AggStrategy, AggValue, GroupRow,
    HASHAGG_SPILL_PARTITIONS,
};
pub use sort::{
    abbreviate_key_bytes, normalize_composite_key, normalize_single_key, pg_qsort, pg_qsort_by,
    HyperLogLog, LogicalTapeSet, NullsOrder, SortDirection, SortKeyValue, SortMethod, SortTuple,
    TapeReader, Tuplesort, TuplesortStats,
};

/// Runs a physical query plan against the storage engine.
pub struct Executor<'a> {
    #[allow(dead_code)]
    access_method: &'a TableAccessMethod<'a>,
}

impl<'a> Executor<'a> {
    /// Creates a new [`Executor`] bound to a [`TableAccessMethod`].
    pub fn new(access_method: &'a TableAccessMethod<'a>) -> Self {
        Self { access_method }
    }

    /// Returns the name of the root operator for `plan`.
    pub fn root_operator_name(plan: &PlanNode) -> &'static str {
        match plan {
            PlanNode::SeqScan { .. } => "SeqScan",
            PlanNode::Project { .. } => "Project",
        }
    }
}
