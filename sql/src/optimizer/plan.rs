//! Physical Execution Plan (`PlanNode` / `PlannedStmt`) produced by
//! `create_plan` (`src/backend/optimizer/plan/createplan.c`) and PostgreSQL
//! `EXPLAIN` formatter (`src/backend/commands/explain.c`).

use crate::analyzer::{BoundExpr, JoinKind, Query, SortSpec, TargetEntry, Var};
use crate::cost::Cost;
use crate::optimizer::path::{Path, PathKind};
use catalog::IndexAccessMethod;
use std::fmt::Write as _;

/// Physical execution plan node produced by the PostgreSQL-style optimizer.
#[derive(Debug, Clone, PartialEq)]
pub enum PlanNode {
    /// Sequential scan over a named base relation (`Seq Scan`).
    SeqScan {
        /// Target table name.
        table: String,
        /// Optional table alias.
        alias: Option<String>,
        /// Pruned output columns emitted by this scan (`reltarget`).
        output: Vec<Var>,
        /// Residual filter predicates (`Filter`).
        filter: Vec<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Projection over a child plan node.
    Project {
        /// Input plan node.
        input: Box<PlanNode>,
        /// Output column names.
        columns: Vec<String>,
    },
    /// Index Scan fetching heap tuples (`Index Scan`).
    IndexScan {
        /// Target table name.
        table: String,
        /// Table alias.
        alias: String,
        /// Index name.
        index_name: String,
        /// Index access method (`btree` / `hash`).
        access_method: IndexAccessMethod,
        /// `true` for backward scan (`Index Scan Backward`).
        backward: bool,
        /// Pruned output columns emitted by this scan (`reltarget`).
        output: Vec<Var>,
        /// Index key predicates (`Index Cond`).
        index_conds: Vec<BoundExpr>,
        /// Residual heap filter predicates (`Filter`).
        filter: Vec<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Index-Only Scan (`Index Only Scan`).
    IndexOnlyScan {
        /// Target table name.
        table: String,
        /// Table alias.
        alias: String,
        /// Index name.
        index_name: String,
        /// `true` for backward scan.
        backward: bool,
        /// Pruned output columns emitted by this scan (`reltarget`).
        output: Vec<Var>,
        /// Index key predicates (`Index Cond`).
        index_conds: Vec<BoundExpr>,
        /// Residual filter predicates.
        filter: Vec<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Bitmap Heap Scan with child Bitmap Index Scan (`Bitmap Heap Scan`).
    BitmapHeapScan {
        /// Target table name.
        table: String,
        /// Table alias.
        alias: String,
        /// Index name used for the bitmap index scan.
        index_name: String,
        /// Pruned output columns emitted by this scan (`reltarget`).
        output: Vec<Var>,
        /// Index key predicates (`Index Cond` / `Recheck Cond`).
        index_conds: Vec<BoundExpr>,
        /// Residual heap filter predicates.
        filter: Vec<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// BRIN Block Range Index scan (`Bitmap Heap Scan` / `BRIN Scan`).
    BrinScan {
        /// Target table name.
        table: String,
        /// Table alias.
        alias: String,
        /// BRIN index name.
        index_name: String,
        /// Pruned output columns emitted by this scan (`reltarget`).
        output: Vec<Var>,
        /// Range predicates (`Index Cond`).
        index_conds: Vec<BoundExpr>,
        /// Residual filter predicates.
        filter: Vec<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Nested Loop Join (`Nested Loop`).
    NestLoop {
        /// Join type.
        join_type: JoinKind,
        /// Outer child plan.
        outer: Box<PlanNode>,
        /// Inner child plan.
        inner: Box<PlanNode>,
        /// Pruned output columns emitted by this join (`reltarget`).
        output: Vec<Var>,
        /// Join filter predicates.
        join_quals: Vec<BoundExpr>,
        /// Parameterized inner index name when using Index Nested Loop.
        inner_index_name: Option<String>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Hybrid Hash Join (`Hash Join`).
    HashJoin {
        /// Join type.
        join_type: JoinKind,
        /// Probe (outer) child plan.
        outer: Box<PlanNode>,
        /// Build (inner) child plan.
        inner: Box<PlanNode>,
        /// Pruned output columns emitted by this join (`reltarget`).
        output: Vec<Var>,
        /// Hash equijoin clauses (`Hash Cond`).
        hash_clauses: Vec<BoundExpr>,
        /// Residual join filter predicates (`Join Filter`).
        extra_quals: Vec<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Sort-Merge Join (`Merge Join`).
    MergeJoin {
        /// Join type.
        join_type: JoinKind,
        /// Sorted outer child plan.
        outer: Box<PlanNode>,
        /// Sorted inner child plan.
        inner: Box<PlanNode>,
        /// Pruned output columns emitted by this join (`reltarget`).
        output: Vec<Var>,
        /// Merge equijoin clauses (`Merge Cond`).
        merge_clauses: Vec<BoundExpr>,
        /// Residual join filter predicates (`Join Filter`).
        extra_quals: Vec<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Explicit Sort (`Sort`).
    Sort {
        /// Child plan.
        input: Box<PlanNode>,
        /// Sort key specifications (`Sort Key`).
        sort_keys: Vec<SortSpec>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Hash Aggregation (`HashAggregate`).
    HashAgg {
        /// Child plan.
        input: Box<PlanNode>,
        /// `GROUP BY` keys (`Group Key`).
        group_by: Vec<BoundExpr>,
        /// Optional `HAVING` filter (`Filter`).
        having: Option<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Sorted or Plain Group Aggregation (`GroupAggregate` / `Aggregate`).
    GroupAgg {
        /// Child plan.
        input: Box<PlanNode>,
        /// `GROUP BY` keys (`Group Key`).
        group_by: Vec<BoundExpr>,
        /// Optional `HAVING` filter (`Filter`).
        having: Option<BoundExpr>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// Streaming `Unique` deduplication (`Unique`).
    Unique {
        /// Sorted child plan.
        input: Box<PlanNode>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
    /// `LIMIT` / `OFFSET` (`Limit`).
    Limit {
        /// Child plan.
        input: Box<PlanNode>,
        /// Optional row limit.
        limit: Option<u64>,
        /// Optional row offset.
        offset: Option<u64>,
        /// Estimated cost.
        cost: Cost,
        /// Estimated output rows.
        rows: f64,
        /// Estimated tuple width in bytes.
        width: usize,
    },
}

impl PlanNode {
    /// Returns the PostgreSQL operator name for this node.
    pub fn operator_name(&self) -> &'static str {
        match self {
            Self::SeqScan { .. } => "Seq Scan",
            Self::Project { .. } => "Project",
            Self::IndexScan { backward: true, .. } => "Index Scan Backward",
            Self::IndexScan {
                backward: false, ..
            } => "Index Scan",
            Self::IndexOnlyScan { .. } => "Index Only Scan",
            Self::BitmapHeapScan { .. } => "Bitmap Heap Scan",
            Self::BrinScan { .. } => "BRIN Scan",
            Self::NestLoop { .. } => "Nested Loop",
            Self::HashJoin { .. } => "Hash Join",
            Self::MergeJoin { .. } => "Merge Join",
            Self::Sort { .. } => "Sort",
            Self::HashAgg { .. } => "HashAggregate",
            Self::GroupAgg { group_by, .. } if group_by.is_empty() => "Aggregate",
            Self::GroupAgg { .. } => "GroupAggregate",
            Self::Unique { .. } => "Unique",
            Self::Limit { .. } => "Limit",
        }
    }

    /// Returns the pruned output columns (`reltarget`) emitted by scan and join
    /// nodes (from PostgreSQL-style projection pushdown).
    pub fn output_vars(&self) -> Option<&[Var]> {
        match self {
            Self::SeqScan { output, .. }
            | Self::IndexScan { output, .. }
            | Self::IndexOnlyScan { output, .. }
            | Self::BitmapHeapScan { output, .. }
            | Self::BrinScan { output, .. }
            | Self::NestLoop { output, .. }
            | Self::HashJoin { output, .. }
            | Self::MergeJoin { output, .. } => Some(output),
            _ => None,
        }
    }

    /// Formats this plan tree in PostgreSQL `EXPLAIN` format.
    pub fn explain(&self, show_costs: bool) -> String {
        let mut out = String::new();
        self.fmt_explain(&mut out, 0, show_costs);
        out
    }

    #[allow(clippy::too_many_lines)]
    fn fmt_explain(&self, out: &mut String, indent: usize, show_costs: bool) {
        let prefix = if indent == 0 {
            String::new()
        } else {
            format!("{}->  ", " ".repeat(indent.saturating_sub(4)))
        };
        let detail_indent = " ".repeat(indent + 2);

        match self {
            Self::SeqScan {
                table,
                alias,
                filter,
                cost,
                rows,
                width,
                ..
            } => {
                let rel = fmt_rel(table, alias.as_deref());
                let _ = write!(out, "{prefix}Seq Scan on {rel}");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !filter.is_empty() {
                    let _ = writeln!(out, "{detail_indent}Filter: {}", join_exprs(filter));
                }
            }
            Self::Project { input, columns } => {
                let _ = writeln!(out, "{prefix}Project ({})", columns.join(", "));
                input.fmt_explain(out, indent + 6, show_costs);
            }
            Self::IndexScan {
                table,
                alias,
                index_name,
                backward,
                index_conds,
                filter,
                cost,
                rows,
                width,
                ..
            } => {
                let rel = fmt_rel(table, Some(alias.as_str()));
                let op = if *backward {
                    "Index Scan Backward"
                } else {
                    "Index Scan"
                };
                let _ = write!(out, "{prefix}{op} using {index_name} on {rel}");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !index_conds.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Index Cond: {}",
                        join_exprs(index_conds)
                    );
                }
                if !filter.is_empty() {
                    let _ = writeln!(out, "{detail_indent}Filter: {}", join_exprs(filter));
                }
            }
            Self::IndexOnlyScan {
                table,
                alias,
                index_name,
                backward,
                index_conds,
                filter,
                cost,
                rows,
                width,
                ..
            } => {
                let rel = fmt_rel(table, Some(alias.as_str()));
                let op = if *backward {
                    "Index Only Scan Backward"
                } else {
                    "Index Only Scan"
                };
                let _ = write!(out, "{prefix}{op} using {index_name} on {rel}");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !index_conds.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Index Cond: {}",
                        join_exprs(index_conds)
                    );
                }
                if !filter.is_empty() {
                    let _ = writeln!(out, "{detail_indent}Filter: {}", join_exprs(filter));
                }
            }
            Self::BitmapHeapScan {
                table,
                alias,
                index_name,
                index_conds,
                filter,
                cost,
                rows,
                width,
                ..
            } => {
                let rel = fmt_rel(table, Some(alias.as_str()));
                let _ = write!(out, "{prefix}Bitmap Heap Scan on {rel}");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !index_conds.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Recheck Cond: {}",
                        join_exprs(index_conds)
                    );
                }
                if !filter.is_empty() {
                    let _ = writeln!(out, "{detail_indent}Filter: {}", join_exprs(filter));
                }
                let _ = writeln!(
                    out,
                    "{}->  Bitmap Index Scan on {index_name}",
                    " ".repeat(indent + 2)
                );
                if !index_conds.is_empty() {
                    let _ = writeln!(
                        out,
                        "{}Index Cond: {}",
                        " ".repeat(indent + 8),
                        join_exprs(index_conds)
                    );
                }
            }
            Self::BrinScan {
                table,
                alias,
                index_name,
                index_conds,
                filter,
                cost,
                rows,
                width,
                ..
            } => {
                let rel = fmt_rel(table, Some(alias.as_str()));
                let _ = write!(out, "{prefix}BRIN Scan using {index_name} on {rel}");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !index_conds.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Index Cond: {}",
                        join_exprs(index_conds)
                    );
                }
                if !filter.is_empty() {
                    let _ = writeln!(out, "{detail_indent}Filter: {}", join_exprs(filter));
                }
            }
            Self::NestLoop {
                join_type,
                outer,
                inner,
                join_quals,
                inner_index_name,
                cost,
                rows,
                width,
                ..
            } => {
                let jt = fmt_join_type(*join_type);
                let _ = write!(out, "{prefix}Nested Loop{jt}");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if let Some(idx) = inner_index_name {
                    let _ = writeln!(out, "{detail_indent}Inner Index Probe: {idx}");
                }
                if !join_quals.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Join Filter: {}",
                        join_exprs(join_quals)
                    );
                }
                outer.fmt_explain(out, indent + 6, show_costs);
                inner.fmt_explain(out, indent + 6, show_costs);
            }
            Self::HashJoin {
                join_type,
                outer,
                inner,
                hash_clauses,
                extra_quals,
                cost,
                rows,
                width,
                ..
            } => {
                let jt = fmt_join_type(*join_type);
                let _ = write!(out, "{prefix}Hash{jt} Join");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !hash_clauses.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Hash Cond: {}",
                        join_exprs(hash_clauses)
                    );
                }
                if !extra_quals.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Join Filter: {}",
                        join_exprs(extra_quals)
                    );
                }
                outer.fmt_explain(out, indent + 6, show_costs);
                inner.fmt_explain(out, indent + 6, show_costs);
            }
            Self::MergeJoin {
                join_type,
                outer,
                inner,
                merge_clauses,
                extra_quals,
                cost,
                rows,
                width,
                ..
            } => {
                let jt = fmt_join_type(*join_type);
                let _ = write!(out, "{prefix}Merge{jt} Join");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !merge_clauses.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Merge Cond: {}",
                        join_exprs(merge_clauses)
                    );
                }
                if !extra_quals.is_empty() {
                    let _ = writeln!(
                        out,
                        "{detail_indent}Join Filter: {}",
                        join_exprs(extra_quals)
                    );
                }
                outer.fmt_explain(out, indent + 6, show_costs);
                inner.fmt_explain(out, indent + 6, show_costs);
            }
            Self::Sort {
                input,
                sort_keys,
                cost,
                rows,
                width,
            } => {
                let _ = write!(out, "{prefix}Sort");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                let keys: Vec<String> = sort_keys
                    .iter()
                    .map(|k| {
                        let dir = if k.asc { "" } else { " DESC" };
                        format!("{}{dir}", k.expr)
                    })
                    .collect();
                let _ = writeln!(out, "{detail_indent}Sort Key: {}", keys.join(", "));
                input.fmt_explain(out, indent + 6, show_costs);
            }
            Self::HashAgg {
                input,
                group_by,
                having,
                cost,
                rows,
                width,
            } => {
                let _ = write!(out, "{prefix}HashAggregate");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !group_by.is_empty() {
                    let keys: Vec<String> = group_by.iter().map(ToString::to_string).collect();
                    let _ = writeln!(out, "{detail_indent}Group Key: {}", keys.join(", "));
                }
                if let Some(h) = having {
                    let _ = writeln!(out, "{detail_indent}Filter: {h}");
                }
                input.fmt_explain(out, indent + 6, show_costs);
            }
            Self::GroupAgg {
                input,
                group_by,
                having,
                cost,
                rows,
                width,
            } => {
                let op = if group_by.is_empty() {
                    "Aggregate"
                } else {
                    "GroupAggregate"
                };
                let _ = write!(out, "{prefix}{op}");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if !group_by.is_empty() {
                    let keys: Vec<String> = group_by.iter().map(ToString::to_string).collect();
                    let _ = writeln!(out, "{detail_indent}Group Key: {}", keys.join(", "));
                }
                if let Some(h) = having {
                    let _ = writeln!(out, "{detail_indent}Filter: {h}");
                }
                input.fmt_explain(out, indent + 6, show_costs);
            }
            Self::Unique {
                input,
                cost,
                rows,
                width,
            } => {
                let _ = write!(out, "{prefix}Unique");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                input.fmt_explain(out, indent + 6, show_costs);
            }
            Self::Limit {
                input,
                limit,
                offset,
                cost,
                rows,
                width,
            } => {
                let _ = write!(out, "{prefix}Limit");
                fmt_cost(out, *cost, *rows, *width, show_costs);
                out.push('\n');
                if let Some(l) = limit {
                    let _ = writeln!(out, "{detail_indent}Limit: {l}");
                }
                if let Some(o) = offset {
                    let _ = writeln!(out, "{detail_indent}Offset: {o}");
                }
                input.fmt_explain(out, indent + 6, show_costs);
            }
        }
    }
}

/// Complete planned statement (`PlannedStmt` in `plannodes.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedStmt {
    /// Root physical [`PlanNode`].
    pub plan: PlanNode,
    /// Output projection columns.
    pub target_list: Vec<TargetEntry>,
    /// Total estimated plan cost.
    pub cost: Cost,
    /// Estimated output rows.
    pub rows: f64,
    /// Estimated average output tuple width in bytes.
    pub width: usize,
}

impl PlannedStmt {
    /// Renders a PostgreSQL-style `EXPLAIN` string for this planned statement.
    pub fn explain(&self, show_costs: bool) -> String {
        self.plan.explain(show_costs)
    }
}

/// Materializes the winning [`Path`] tree into a physical [`PlanNode`] tree
/// (`create_plan` in `src/backend/optimizer/plan/createplan.c`).
pub fn create_plan(path: &Path, query: &Query) -> PlannedStmt {
    let plan = create_plan_node(path);
    PlannedStmt {
        plan,
        target_list: query.target_list.clone(),
        cost: path.cost,
        rows: path.rows,
        width: path.width,
    }
}

#[allow(clippy::too_many_lines)]
fn create_plan_node(path: &Path) -> PlanNode {
    let cost = path.cost;
    let rows = path.rows;
    let width = path.width;
    let output = path.output_cols.clone();

    match &path.kind {
        PathKind::SeqScan {
            table_name,
            alias,
            filter,
            ..
        } => PlanNode::SeqScan {
            table: table_name.clone(),
            alias: Some(alias.clone()),
            output,
            filter: filter.clone(),
            cost,
            rows,
            width,
        },
        PathKind::IndexScan {
            table_name,
            alias,
            index_name,
            access_method,
            backward,
            index_conds,
            filter,
            ..
        } => PlanNode::IndexScan {
            table: table_name.clone(),
            alias: alias.clone(),
            index_name: index_name.clone(),
            access_method: *access_method,
            backward: *backward,
            output,
            index_conds: index_conds.clone(),
            filter: filter.clone(),
            cost,
            rows,
            width,
        },
        PathKind::IndexOnlyScan {
            table_name,
            alias,
            index_name,
            backward,
            index_conds,
            filter,
            ..
        } => PlanNode::IndexOnlyScan {
            table: table_name.clone(),
            alias: alias.clone(),
            index_name: index_name.clone(),
            backward: *backward,
            output,
            index_conds: index_conds.clone(),
            filter: filter.clone(),
            cost,
            rows,
            width,
        },
        PathKind::BitmapHeapScan {
            table_name,
            alias,
            index_name,
            index_conds,
            filter,
            ..
        } => PlanNode::BitmapHeapScan {
            table: table_name.clone(),
            alias: alias.clone(),
            index_name: index_name.clone(),
            output,
            index_conds: index_conds.clone(),
            filter: filter.clone(),
            cost,
            rows,
            width,
        },
        PathKind::BrinScan {
            table_name,
            alias,
            index_name,
            index_conds,
            filter,
            ..
        } => PlanNode::BrinScan {
            table: table_name.clone(),
            alias: alias.clone(),
            index_name: index_name.clone(),
            output,
            index_conds: index_conds.clone(),
            filter: filter.clone(),
            cost,
            rows,
            width,
        },
        PathKind::NestLoop {
            join_type,
            outer,
            inner,
            join_quals,
            inner_index_name,
        } => PlanNode::NestLoop {
            join_type: *join_type,
            outer: Box::new(create_plan_node(outer)),
            inner: Box::new(create_plan_node(inner)),
            output,
            join_quals: join_quals.clone(),
            inner_index_name: inner_index_name.clone(),
            cost,
            rows,
            width,
        },
        PathKind::HashJoin {
            join_type,
            outer,
            inner,
            hash_clauses,
            extra_quals,
        } => PlanNode::HashJoin {
            join_type: *join_type,
            outer: Box::new(create_plan_node(outer)),
            inner: Box::new(create_plan_node(inner)),
            output,
            hash_clauses: hash_clauses.clone(),
            extra_quals: extra_quals.clone(),
            cost,
            rows,
            width,
        },
        PathKind::MergeJoin {
            join_type,
            outer,
            inner,
            merge_clauses,
            extra_quals,
        } => PlanNode::MergeJoin {
            join_type: *join_type,
            outer: Box::new(create_plan_node(outer)),
            inner: Box::new(create_plan_node(inner)),
            output,
            merge_clauses: merge_clauses.clone(),
            extra_quals: extra_quals.clone(),
            cost,
            rows,
            width,
        },
        PathKind::Sort { input, sort_keys } => PlanNode::Sort {
            input: Box::new(create_plan_node(input)),
            sort_keys: sort_keys.clone(),
            cost,
            rows,
            width,
        },
        PathKind::HashAgg {
            input,
            group_by,
            having,
        } => PlanNode::HashAgg {
            input: Box::new(create_plan_node(input)),
            group_by: group_by.clone(),
            having: having.clone(),
            cost,
            rows,
            width,
        },
        PathKind::GroupAgg {
            input,
            group_by,
            having,
        } => PlanNode::GroupAgg {
            input: Box::new(create_plan_node(input)),
            group_by: group_by.clone(),
            having: having.clone(),
            cost,
            rows,
            width,
        },
        PathKind::Unique { input } => PlanNode::Unique {
            input: Box::new(create_plan_node(input)),
            cost,
            rows,
            width,
        },
        PathKind::Limit {
            input,
            limit,
            offset,
        } => PlanNode::Limit {
            input: Box::new(create_plan_node(input)),
            limit: *limit,
            offset: *offset,
            cost,
            rows,
            width,
        },
    }
}

#[allow(clippy::cast_sign_loss)]
fn fmt_cost(out: &mut String, cost: Cost, rows: f64, width: usize, show_costs: bool) {
    if show_costs {
        let _ = write!(
            out,
            "  (cost={:.2}..{:.2} rows={} width={width})",
            cost.startup,
            cost.total,
            rows.round().max(1.0) as u64
        );
    }
}

fn fmt_rel(table: &str, alias: Option<&str>) -> String {
    match alias {
        Some(a) if !a.eq_ignore_ascii_case(table) => format!("{table} {a}"),
        _ => table.to_string(),
    }
}

fn fmt_join_type(jt: JoinKind) -> &'static str {
    match jt {
        JoinKind::Inner => "",
        JoinKind::Left => " Left",
        JoinKind::Right => " Right",
        JoinKind::Full => " Full",
    }
}

fn join_exprs(exprs: &[BoundExpr]) -> String {
    exprs
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" AND ")
}
