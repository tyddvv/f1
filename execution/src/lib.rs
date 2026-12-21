//! Operator executor.
//!
//! Executes physical [`PlanNode`] trees produced by [`sql`] using the Volcano
//! (iterator) model, delegating storage reads and writes to [`access`].

use access::TableAccessMethod;
use sql::PlanNode;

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
