//! Query planner and optimizer (Layer 1).
//!
//! Converts parsed SQL statements into optimized physical execution plans
//! consumed by the `executor` crate. Future work: catalog lookup, logical
//! rewriting, predicate pushdown, and cost-based join ordering.

/// A physical plan node produced by the planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanNode {
    /// Sequential scan over a named base relation.
    SeqScan {
        /// Target table name.
        table: String,
    },
    /// Projection over a child plan node.
    Project {
        /// Input plan node.
        input: Box<PlanNode>,
        /// Output column names.
        columns: Vec<String>,
    },
}

/// Produces physical execution plans for incoming queries.
#[derive(Debug, Default)]
pub struct QueryPlanner;

impl QueryPlanner {
    /// Creates a new [`QueryPlanner`].
    pub fn new() -> Self {
        Self
    }

    /// Builds a simple sequential scan plan for `table`.
    pub fn plan_seq_scan(&self, table: impl Into<String>) -> PlanNode {
        PlanNode::SeqScan {
            table: table.into(),
        }
    }
}
