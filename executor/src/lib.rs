//! Operator executor (Layer 2).
//!
//! Executes physical [`PlanNode`] trees produced by [`query_planner`] using
//! the Volcano (iterator) model, delegating storage reads and writes to
//! [`access_methods`].

use access_methods::TableAccessMethod;
use query_planner::PlanNode;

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
