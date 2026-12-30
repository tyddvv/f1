//! PostgreSQL-style SQL Frontend, Binder, Rewriter, and Cost-Based Query
//! Optimizer (Layer 1).
//!
//! Mirrors PostgreSQL's complete query compilation pipeline:
//! 1. **Parser** ([`parser`], `raw_parser` in `scan.l` / `gram.y`) — SQL text
//!    -> unbound AST ([`RawStmt`] / [`SelectStmt`]).
//! 2. **Binder / Parse Analysis** ([`analyzer`], `analyze.c`) — resolves names
//!    to internal catalog OIDs & 1-based `attnum`s -> bound [`Query`] tree.
//! 3. **Rewriter & Preprocessing** ([`rewriter`], `rewriteHandler.c` /
//!    `clauses.c`) — view expansion, constant folding, De Morgan / negation
//!    pushdown, operand canonicalization, and outer-join normalization.
//! 4. **Cost Model & Selectivity** ([`cost`], `selfuncs.c` / `costsize.c`) —
//!    MCV + equi-depth histogram selectivity, Mackert–Lohman page estimates,
//!    correlation-blended index I/O, and PostgreSQL GUC cost formulas.
//! 5. **Cost-Based Optimizer** ([`optimizer`], `planner.c` / `allpaths.c` /
//!    `joinpath.c` / `createplan.c`) — `EquivalenceClass`, `PathKey`,
//!    `add_path` pruning, System-R DP join search + GEQO fallback, upper
//!    planner (`HashAggregate` vs `GroupAggregate`, `Sort`, `Limit`), and
//!    [`PlannedStmt`] / `EXPLAIN` output.

#![allow(clippy::cast_precision_loss)]

pub mod analyzer;
pub mod cost;
pub mod optimizer;
pub mod parser;
pub mod rewriter;

pub use analyzer::{
    analyze_select, BindError, BoundExpr, Const, FromExpr, FromNode, JoinKind, Query,
    RangeTblEntry, Relids, RteIndex, SortSpec, TargetEntry, Var,
};
pub use cost::{Cost, CostConfig};
pub use optimizer::{
    create_plan, optimize_query, EquivalenceClass, EquivalenceClassSet, Path, PathKey, PathKind,
    PlanNode, PlannedStmt, RelOptInfo, RestrictInfo,
};
pub use parser::{
    parse_sql, BinaryOp, OrderByItem, ParseError, RawAggFunc, RawExpr, RawJoinType, RawLiteral,
    RawStmt, SelectItem, SelectStmt, TableRef, UnaryOp,
};
pub use rewriter::{expand_views, rewrite_query, simplify_expr};

use catalog::Catalog;
use std::fmt;

/// Unified error returned by [`QueryPlanner::plan_sql`] / [`QueryPlanner::explain_sql`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannerError {
    /// Lexical or syntactic error from Phase 1 (Parser).
    Parse(ParseError),
    /// Semantic / catalog resolution error from Phase 2 (Binder).
    Bind(BindError),
}

impl fmt::Display for PlannerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "{e}"),
            Self::Bind(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PlannerError {}

impl From<ParseError> for PlannerError {
    fn from(e: ParseError) -> Self {
        Self::Parse(e)
    }
}

impl From<BindError> for PlannerError {
    fn from(e: BindError) -> Self {
        Self::Bind(e)
    }
}

/// End-to-end PostgreSQL-style SQL Query Planner (`pg_parse_query` ->
/// `pg_analyze_and_rewrite` -> `pg_plan_query`).
#[derive(Debug, Clone, Default)]
pub struct QueryPlanner {
    /// PostgreSQL planner cost configuration (`CostConfig`).
    pub config: CostConfig,
}

impl QueryPlanner {
    /// Creates a new [`QueryPlanner`] with default PostgreSQL cost constants.
    pub fn new() -> Self {
        Self {
            config: CostConfig::default(),
        }
    }

    /// Creates a [`QueryPlanner`] with a custom [`CostConfig`].
    pub fn with_config(config: CostConfig) -> Self {
        Self { config }
    }

    /// Builds a simple sequential scan plan for `table`.
    pub fn plan_seq_scan(&self, table: impl Into<String>) -> PlanNode {
        PlanNode::SeqScan {
            table: table.into(),
            alias: None,
            output: Vec::new(),
            filter: Vec::new(),
            cost: Cost::default(),
            rows: 1.0,
            width: 8,
        }
    }

    /// Runs the complete PostgreSQL query compilation pipeline on `sql`:
    /// `Parser -> View Expansion -> Binder -> Rewriter -> Cost-Based Optimizer`.
    pub fn plan_sql(&self, sql: &str, catalog: &Catalog) -> Result<PlannedStmt, PlannerError> {
        let raw = parse_sql(sql)?;
        let select = match raw {
            RawStmt::Select(s) => s,
            RawStmt::Explain { stmt, .. } => *stmt,
        };
        let expanded = expand_views(&select, catalog);
        let bound = analyze_select(&expanded, catalog)?;
        let rewritten = rewrite_query(bound);
        Ok(optimize_query(&rewritten, catalog, &self.config))
    }

    /// Plans `sql` and formats a PostgreSQL-style `EXPLAIN` plan tree.
    pub fn explain_sql(&self, sql: &str, catalog: &Catalog) -> Result<String, PlannerError> {
        let raw = parse_sql(sql)?;
        let (show_costs, select) = match raw {
            RawStmt::Select(s) => (true, s),
            RawStmt::Explain { costs, stmt } => (costs, *stmt),
        };
        let expanded = expand_views(&select, catalog);
        let bound = analyze_select(&expanded, catalog)?;
        let rewritten = rewrite_query(bound);
        let planned = optimize_query(&rewritten, catalog, &self.config);
        Ok(planned.explain(show_costs))
    }
}
