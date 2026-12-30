//! Phase 5: PostgreSQL Cost-Based Optimizer (`src/backend/optimizer/plan/planner.c`,
//! `initsplan.c`, `allpaths.c`, `indxpath.c`, `createplan.c`).
//!
//! Orchestrates:
//! 1. **Deconstruct join tree & build `EquivalenceClasses`** (`deconstruct_jointree`)
//! 2. **Predicate pushdown & implied equalities** (`distribute_qual_to_rels`)
//! 3. **Base relation access paths** (`set_plain_rel_pathlist`): `SeqScan`,
//!    `IndexScan` (forward & backward), `IndexOnlyScan`, `BitmapHeapScan`, `BrinScan`
//! 4. **Join ordering** (`standard_join_search` DP / `geqo_join_search`)
//! 5. **Upper planner** (`grouping_planner`): `HashAggregate` vs `GroupAggregate`,
//!    `DISTINCT`, `ORDER BY` (avoiding redundant sorts via [`PathKey`]s), and
//!    `LIMIT` / `OFFSET` (fractional startup-cost selection)
//! 6. **Physical plan creation** (`create_plan` -> [`PlannedStmt`])

pub mod equivclass;
pub mod join_search;
pub mod path;
pub mod plan;

pub use equivclass::{pathkeys_contained_in, EquivalenceClass, EquivalenceClassSet, PathKey};
pub use join_search::{run_join_search, standard_join_search, SpecialJoinInfo};
pub use path::{Path, PathKind, RelOptInfo, RestrictInfo, STD_FUZZ_FACTOR};
pub use plan::{create_plan, PlanNode, PlannedStmt};

use crate::analyzer::{BoundExpr, FromNode, JoinKind, Query, Relids, RteIndex, SortSpec, Var};
use crate::cost::{
    clauselist_selectivity, cost_bitmap_heap_scan, cost_brin_scan, cost_groupagg, cost_hashagg,
    cost_indexonlyscan, cost_indexscan, cost_limit, cost_seqscan, cost_sort, estimate_num_groups,
    CostConfig,
};
use crate::optimizer::join_search::{make_restrict_info, JoinSearchContext};
use crate::parser::BinaryOp;
use catalog::{AttrNumber, Catalog, IndexAccessMethod, IndexMeta, TableMetadata};
use std::collections::{HashMap, HashSet};

/// Runs PostgreSQL's full cost-based query optimizer (`standard_planner` ->
/// `subquery_planner` -> `grouping_planner` -> `create_plan`).
pub fn optimize_query(query: &Query, catalog: &Catalog, cfg: &CostConfig) -> PlannedStmt {
    // 1. Deconstruct FROM/WHERE into base quals, inner join quals, outer join info, and ECs.
    let mut ecs = EquivalenceClassSet::new();
    let mut base_quals: HashMap<RteIndex, Vec<RestrictInfo>> = HashMap::new();
    let mut inner_join_quals: Vec<RestrictInfo> = Vec::new();
    let mut special_joins: Vec<SpecialJoinInfo> = Vec::new();

    for node in &query.jointree.fromlist {
        deconstruct_from_node(
            node,
            &mut ecs,
            &mut base_quals,
            &mut inner_join_quals,
            &mut special_joins,
        );
    }

    if let Some(where_qual) = &query.jointree.quals {
        for clause in where_qual.split_conjunction() {
            distribute_inner_clause(clause, &mut ecs, &mut base_quals, &mut inner_join_quals);
        }
    }

    // Push down implied `Var = Const` equalities deduced via EquivalenceClasses!
    for implied in ecs.generate_implied_const_clauses() {
        let rels = implied.referenced_relids();
        if rels.len() == 1 {
            let varno = rels.iter().next().expect("single rel");
            let entry = base_quals.entry(varno).or_default();
            if !entry.iter().any(|r| r.clause == implied) {
                entry.push(make_restrict_info(implied));
            }
        }
    }

    // Canonicalize query ORDER BY / GROUP BY pathkeys so index scans know which
    // sort orders are interesting.
    let query_pathkeys = build_query_pathkeys(query, &mut ecs);
    let group_pathkeys = build_group_pathkeys(query, &mut ecs);

    // Collect referenced columns per base relation:
    // - `needed_cols` includes WHERE/ON/SELECT/GROUP/HAVING/ORDER (for Index-Only Scan).
    // - `output_needed_cols` excludes base-only WHERE columns (which are evaluated
    //   inside the scan itself and don't need to be projected upward!).
    // - `upper_needed` tracks columns needed above the join tree (`build_joinrel_tlist`).
    let needed_cols = collect_needed_columns(query);
    let upper_needed = collect_upper_needed_vars(query);
    let base_output_needed =
        collect_base_output_columns(query, &upper_needed, &inner_join_quals, &special_joins);

    // 2. Generate base relation access paths (`set_plain_rel_pathlist`).
    let mut base_rels: HashMap<Relids, RelOptInfo> = HashMap::new();
    for rte in &query.rtable {
        let table = catalog
            .table_by_oid(rte.relid)
            .expect("RTE relid exists in catalog");
        let quals = base_quals.remove(&rte.rtindex).unwrap_or_default();
        let cols_needed = needed_cols.get(&rte.rtindex);
        let cols_projected = base_output_needed.get(&rte.rtindex);
        let rel = build_base_rel(
            rte.rtindex,
            table,
            quals,
            cols_needed,
            cols_projected,
            query,
            catalog,
            cfg,
            &mut ecs,
            &query_pathkeys,
        );
        base_rels.insert(rel.relids, rel);
    }

    // 3. Join Ordering (`standard_join_search` DP or `geqo_join_search`).
    let join_ctx = JoinSearchContext {
        query,
        catalog,
        cfg,
        ecs: &ecs,
        inner_join_quals: &inner_join_quals,
        special_joins: &special_joins,
        upper_needed: &upper_needed,
    };
    let top_join_rel = run_join_search(base_rels, &join_ctx);

    // 4. Upper Planner (`grouping_planner`): Agg / Distinct / Order By / Limit.
    let best_path = apply_upper_planner(
        &top_join_rel,
        query,
        catalog,
        cfg,
        &ecs,
        &group_pathkeys,
        &query_pathkeys,
    );

    // 5. Materialize winning Path into physical PlanNode (`create_plan`).
    create_plan(&best_path, query)
}

fn deconstruct_from_node(
    node: &FromNode,
    ecs: &mut EquivalenceClassSet,
    base_quals: &mut HashMap<RteIndex, Vec<RestrictInfo>>,
    inner_join_quals: &mut Vec<RestrictInfo>,
    special_joins: &mut Vec<SpecialJoinInfo>,
) {
    match node {
        FromNode::RangeTblRef(_) => {}
        FromNode::JoinExpr {
            join_type,
            left,
            right,
            quals,
        } => {
            deconstruct_from_node(left, ecs, base_quals, inner_join_quals, special_joins);
            deconstruct_from_node(right, ecs, base_quals, inner_join_quals, special_joins);

            let left_relids = left.relids();
            let right_relids = right.relids();

            match join_type {
                JoinKind::Inner => {
                    if let Some(q) = quals {
                        for clause in q.split_conjunction() {
                            distribute_inner_clause(clause, ecs, base_quals, inner_join_quals);
                        }
                    }
                }
                JoinKind::Left | JoinKind::Right | JoinKind::Full => {
                    let join_quals: Vec<RestrictInfo> = quals.as_ref().map_or_else(Vec::new, |q| {
                        q.split_conjunction()
                            .into_iter()
                            .map(make_restrict_info)
                            .collect()
                    });

                    // Register vars in ECs for MergeJoin pathkeys without deducing
                    // unsafe cross-outer-join constant equalities.
                    for ri in &join_quals {
                        if let (Some(lv), Some(rv)) = (&ri.left_var, &ri.right_var) {
                            ecs.add_var_equality(lv, rv);
                        }
                    }

                    special_joins.push(SpecialJoinInfo {
                        min_lefthand: left_relids,
                        min_righthand: right_relids,
                        join_type: *join_type,
                        join_quals,
                    });
                }
            }
        }
    }
}

fn distribute_inner_clause(
    clause: BoundExpr,
    ecs: &mut EquivalenceClassSet,
    base_quals: &mut HashMap<RteIndex, Vec<RestrictInfo>>,
    inner_join_quals: &mut Vec<RestrictInfo>,
) {
    // Feed equalities into EquivalenceClassSet.
    if let BoundExpr::BinaryOp {
        left,
        op: BinaryOp::Eq,
        right,
        ..
    } = &clause
    {
        match (left.as_ref(), right.as_ref()) {
            (BoundExpr::Var(lv), BoundExpr::Var(rv)) if lv.varno != rv.varno => {
                ecs.add_var_equality(lv, rv);
            }
            (BoundExpr::Var(v), BoundExpr::Const(c)) | (BoundExpr::Const(c), BoundExpr::Var(v)) => {
                ecs.add_const_equality(v, c);
            }
            _ => {}
        }
    }

    let ri = make_restrict_info(clause);
    if ri.required_relids.len() == 1 {
        let varno = ri.required_relids.iter().next().expect("single rel");
        base_quals.entry(varno).or_default().push(ri);
    } else if ri.required_relids.len() > 1 {
        inner_join_quals.push(ri);
    }
}

/// Builds a base [`RelOptInfo`] and populates all candidate access paths
/// (`SeqScan`, `IndexScan`, `IndexOnlyScan`, `BitmapHeapScan`, `BrinScan`).
#[allow(clippy::too_many_arguments)]
fn build_base_rel(
    varno: RteIndex,
    table: &TableMetadata,
    quals: Vec<RestrictInfo>,
    needed_cols: Option<&HashSet<AttrNumber>>,
    projected_cols: Option<&HashSet<AttrNumber>>,
    query: &Query,
    catalog: &Catalog,
    cfg: &CostConfig,
    ecs: &mut EquivalenceClassSet,
    query_pathkeys: &[PathKey],
) -> RelOptInfo {
    let rte = query.rte(varno);
    let all_clauses: Vec<BoundExpr> = quals.iter().map(|r| r.clause.clone()).collect();
    let total_selec = clauselist_selectivity(&all_clauses, query, catalog);
    let est_rows = (table.reltuples.max(1.0) * total_selec).max(1.0);

    // Projection pushdown (`build_base_rel_tlists`): emit only columns needed
    // above this scan and compute `width` strictly from those projected columns.
    let mut reltarget = Vec::new();
    let mut width = 0usize;
    if let Some(proj) = projected_cols {
        for col in &table.columns {
            if proj.contains(&col.attnum) {
                width += table
                    .column_stats(col.attnum)
                    .map_or_else(|| col.data_type.default_width(), |s| s.avg_width);
                reltarget.push(Var {
                    varno,
                    varattno: col.attnum,
                    vartype: col.data_type,
                    varname: format!("{}.{}", rte.alias, col.name),
                });
            }
        }
    }

    let mut rel = RelOptInfo::new(Relids::singleton(varno), est_rows, width, reltarget);
    rel.baserestrictinfo = quals;

    // 1. Always consider Sequential Scan (`create_seqscan_path`).
    let seq_cost = cost_seqscan(table, all_clauses.len(), cfg);
    rel.add_path(
        Path {
            cost: seq_cost,
            rows: est_rows,
            width,
            output_cols: rel.reltarget.clone(),
            pathkeys: Vec::new(),
            kind: PathKind::SeqScan {
                varno,
                relid: rte.relid,
                table_name: rte.relname.clone(),
                alias: rte.alias.clone(),
                filter: all_clauses.clone(),
            },
        },
        ecs,
    );

    // 2. Inspect every index on this table (`create_index_paths` in `indxpath.c`).
    for idx in &table.indexes {
        add_index_paths_for_rel(
            &mut rel,
            varno,
            table,
            idx,
            &all_clauses,
            needed_cols,
            query,
            catalog,
            cfg,
            ecs,
            query_pathkeys,
        );
    }

    rel
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn add_index_paths_for_rel(
    rel: &mut RelOptInfo,
    varno: RteIndex,
    table: &TableMetadata,
    idx: &IndexMeta,
    all_clauses: &[BoundExpr],
    needed_cols: Option<&HashSet<AttrNumber>>,
    query: &Query,
    catalog: &Catalog,
    cfg: &CostConfig,
    ecs: &mut EquivalenceClassSet,
    query_pathkeys: &[PathKey],
) {
    let rte = query.rte(varno);
    let (index_conds, filter_conds) = match_index_clauses(idx, all_clauses);

    // Compute index pathkeys for ordered indexes (B-tree).
    let fwd_pathkeys = build_index_pathkeys(varno, table, idx, true, ecs);
    let bwd_pathkeys = build_index_pathkeys(varno, table, idx, false, ecs);

    let wants_asc_order = !fwd_pathkeys.is_empty()
        && !query_pathkeys.is_empty()
        && pathkeys_contained_in(query_pathkeys, &fwd_pathkeys, ecs);
    let wants_desc_order = !bwd_pathkeys.is_empty()
        && !query_pathkeys.is_empty()
        && pathkeys_contained_in(query_pathkeys, &bwd_pathkeys, ecs);

    // Skip index if no predicates match AND it doesn't provide a useful sort order
    // (nor cover an Index-Only Scan).
    let is_covering = idx.access_method.can_return() && index_covers_cols(idx, needed_cols);
    if index_conds.is_empty() && !wants_asc_order && !wants_desc_order && !is_covering {
        return;
    }

    let index_selec = if index_conds.is_empty() {
        1.0
    } else {
        clauselist_selectivity(&index_conds, query, catalog)
    };
    let corr = idx
        .key_attnums
        .first()
        .and_then(|att| table.column_stats(*att))
        .map_or(0.0, |s| s.correlation);

    if idx.access_method == IndexAccessMethod::Brin {
        if !index_conds.is_empty() {
            let cost = cost_brin_scan(table, idx, index_selec, all_clauses.len(), corr, cfg);
            rel.add_path(
                Path {
                    cost,
                    rows: rel.rows,
                    width: rel.width,
                    output_cols: rel.reltarget.clone(),
                    pathkeys: Vec::new(),
                    kind: PathKind::BrinScan {
                        varno,
                        relid: rte.relid,
                        table_name: rte.relname.clone(),
                        alias: rte.alias.clone(),
                        index_oid: idx.oid,
                        index_name: idx.name.clone(),
                        index_conds,
                        filter: filter_conds,
                    },
                },
                ecs,
            );
        }
        return;
    }

    // Standard Index Scan (forward).
    let idx_cost = cost_indexscan(
        table,
        idx,
        index_selec,
        index_conds.len(),
        filter_conds.len(),
        corr,
        cfg,
    );
    rel.add_path(
        Path {
            cost: idx_cost,
            rows: rel.rows,
            width: rel.width,
            output_cols: rel.reltarget.clone(),
            pathkeys: fwd_pathkeys.clone(),
            kind: PathKind::IndexScan {
                varno,
                relid: rte.relid,
                table_name: rte.relname.clone(),
                alias: rte.alias.clone(),
                index_oid: idx.oid,
                index_name: idx.name.clone(),
                access_method: idx.access_method,
                backward: false,
                index_conds: index_conds.clone(),
                filter: filter_conds.clone(),
            },
        },
        ecs,
    );

    // Backward Index Scan when query wants DESC order on B-tree!
    if wants_desc_order {
        rel.add_path(
            Path {
                cost: idx_cost,
                rows: rel.rows,
                width: rel.width,
                output_cols: rel.reltarget.clone(),
                pathkeys: bwd_pathkeys.clone(),
                kind: PathKind::IndexScan {
                    varno,
                    relid: rte.relid,
                    table_name: rte.relname.clone(),
                    alias: rte.alias.clone(),
                    index_oid: idx.oid,
                    index_name: idx.name.clone(),
                    access_method: idx.access_method,
                    backward: true,
                    index_conds: index_conds.clone(),
                    filter: filter_conds.clone(),
                },
            },
            ecs,
        );
    }

    // Index-Only Scan if every referenced column of this table is in `idx.key_attnums`.
    if is_covering {
        let ios_cost = cost_indexonlyscan(
            table,
            idx,
            index_selec,
            index_conds.len(),
            filter_conds.len(),
            cfg,
        );
        rel.add_path(
            Path {
                cost: ios_cost,
                rows: rel.rows,
                width: rel.width,
                output_cols: rel.reltarget.clone(),
                pathkeys: fwd_pathkeys,
                kind: PathKind::IndexOnlyScan {
                    varno,
                    relid: rte.relid,
                    table_name: rte.relname.clone(),
                    alias: rte.alias.clone(),
                    index_oid: idx.oid,
                    index_name: idx.name.clone(),
                    backward: false,
                    index_conds: index_conds.clone(),
                    filter: filter_conds.clone(),
                },
            },
            ecs,
        );
        if wants_desc_order {
            rel.add_path(
                Path {
                    cost: ios_cost,
                    rows: rel.rows,
                    width: rel.width,
                    output_cols: rel.reltarget.clone(),
                    pathkeys: bwd_pathkeys,
                    kind: PathKind::IndexOnlyScan {
                        varno,
                        relid: rte.relid,
                        table_name: rte.relname.clone(),
                        alias: rte.alias.clone(),
                        index_oid: idx.oid,
                        index_name: idx.name.clone(),
                        backward: true,
                        index_conds: index_conds.clone(),
                        filter: filter_conds.clone(),
                    },
                },
                ecs,
            );
        }
    }

    // Bitmap Heap Scan (when we have selective index quals).
    if !index_conds.is_empty() {
        let bm_cost = cost_bitmap_heap_scan(
            table,
            idx,
            index_selec,
            index_conds.len(),
            filter_conds.len(),
            cfg,
        );
        rel.add_path(
            Path {
                cost: bm_cost,
                rows: rel.rows,
                width: rel.width,
                output_cols: rel.reltarget.clone(),
                pathkeys: Vec::new(), // Bitmap Heap Scan outputs in physical TID order, not key order.
                kind: PathKind::BitmapHeapScan {
                    varno,
                    relid: rte.relid,
                    table_name: rte.relname.clone(),
                    alias: rte.alias.clone(),
                    index_oid: idx.oid,
                    index_name: idx.name.clone(),
                    index_conds,
                    filter: filter_conds,
                },
            },
            ecs,
        );
    }
}

/// Splits base relation clauses into `(index_conds, residual_filter)` respecting
/// B-tree leading-prefix rules and Hash equality-only rules.
fn match_index_clauses(idx: &IndexMeta, clauses: &[BoundExpr]) -> (Vec<BoundExpr>, Vec<BoundExpr>) {
    let mut index_conds = Vec::new();
    let mut filter_conds = Vec::new();

    // Match clauses against prefix of `idx.key_attnums`.
    let mut usable_attnums = Vec::new();
    for &att in &idx.key_attnums {
        usable_attnums.push(att);
        // If there is an equality on `att`, we can continue matching subsequent
        // key columns in a composite B-tree index; otherwise stop after range.
        let has_eq = clauses.iter().any(|c| clause_matches_att(c, att, false));
        if !has_eq {
            break;
        }
    }

    for clause in clauses {
        let supports_range = idx.access_method.supports_range();
        let matched = usable_attnums
            .iter()
            .any(|&att| clause_matches_att(clause, att, supports_range));
        if matched {
            index_conds.push(clause.clone());
        } else {
            filter_conds.push(clause.clone());
        }
    }
    (index_conds, filter_conds)
}

fn clause_matches_att(clause: &BoundExpr, attnum: AttrNumber, allow_range: bool) -> bool {
    if let BoundExpr::BinaryOp {
        left, op, right, ..
    } = clause
    {
        if let (BoundExpr::Var(v), BoundExpr::Const(c)) = (left.as_ref(), right.as_ref()) {
            if v.varattno == attnum && c.value.is_some() {
                return match op {
                    BinaryOp::Eq => true,
                    BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => allow_range,
                    _ => false,
                };
            }
        }
    }
    false
}

fn index_covers_cols(idx: &IndexMeta, needed: Option<&HashSet<AttrNumber>>) -> bool {
    let Some(cols) = needed else {
        return true;
    };
    cols.iter().all(|att| idx.key_attnums.contains(att))
}

/// Applies PostgreSQL's Upper Planner (`grouping_planner` in `planner.c`):
/// `GROUP BY` / Aggregation -> `DISTINCT` -> `ORDER BY` -> `LIMIT` / `OFFSET`.
fn apply_upper_planner(
    join_rel: &RelOptInfo,
    query: &Query,
    catalog: &Catalog,
    cfg: &CostConfig,
    ecs: &EquivalenceClassSet,
    group_pathkeys: &[PathKey],
    query_pathkeys: &[PathKey],
) -> Path {
    let mut current_rel = join_rel.clone();

    // 1. Aggregation / GROUP BY (`create_grouping_paths`).
    if !query.group_clause.is_empty() || query.has_aggs {
        current_rel = plan_aggregation(&current_rel, query, catalog, cfg, ecs, group_pathkeys);
    }

    // 2. DISTINCT (`create_distinct_paths`).
    if query.distinct {
        current_rel = plan_distinct(&current_rel, query, catalog, cfg, ecs);
    }

    // 3. ORDER BY (`create_ordered_paths`).
    let limit_total = query
        .limit_count
        .map(|l| l.saturating_add(query.limit_offset.unwrap_or(0)) as f64);

    if !query.sort_clause.is_empty() {
        current_rel = plan_order_by(&current_rel, query, cfg, ecs, query_pathkeys, limit_total);
    }

    // 4. LIMIT / OFFSET (`apply_limit` with fractional startup-cost comparison).
    if query.limit_count.is_some() || query.limit_offset.is_some() {
        let lim = query.limit_count.unwrap_or(u64::MAX);
        let off = query.limit_offset.unwrap_or(0);
        let needed = (lim.saturating_add(off)) as f64;
        let frac = (needed / current_rel.rows.max(1.0)).clamp(0.0, 1.0);
        let best_child = current_rel
            .cheapest_fractional_path(frac)
            .expect("upper rel has paths")
            .clone();
        let lim_cost = cost_limit(best_child.cost, best_child.rows, lim, off);
        let out_rows = best_child
            .rows
            .min(query.limit_count.map_or(best_child.rows, |l| l as f64));
        return Path {
            cost: lim_cost,
            rows: out_rows.max(1.0),
            width: best_child.width,
            output_cols: best_child.output_cols.clone(),
            pathkeys: best_child.pathkeys.clone(),
            kind: PathKind::Limit {
                input: Box::new(best_child),
                limit: query.limit_count,
                offset: query.limit_offset,
            },
        };
    }

    current_rel
        .cheapest_total_path()
        .expect("upper rel has paths")
        .clone()
}

#[allow(clippy::too_many_lines)]
fn plan_aggregation(
    input_rel: &RelOptInfo,
    query: &Query,
    catalog: &Catalog,
    cfg: &CostConfig,
    ecs: &EquivalenceClassSet,
    group_pathkeys: &[PathKey],
) -> RelOptInfo {
    let num_groups = estimate_num_groups(&query.group_clause, input_rel.rows, query, catalog);
    let having_selec = query.having_qual.as_ref().map_or(1.0, |h| {
        clauselist_selectivity(&h.split_conjunction(), query, catalog)
    });
    let out_rows = (num_groups * having_selec).max(1.0);
    let out_width = (query.target_list.len() * 8).max(8);
    let num_aggs = query
        .target_list
        .iter()
        .filter(|te| te.expr.contains_agg())
        .count();

    let mut agg_rel = RelOptInfo::new(input_rel.relids, out_rows, out_width, Vec::new());
    let cheapest = input_rel.cheapest_total_path().expect("input has paths");

    // Plain aggregation (no GROUP BY): single GroupAgg / Aggregate node.
    if query.group_clause.is_empty() {
        let cost = cost_groupagg(cheapest.cost, input_rel.rows, 1.0, num_aggs, cfg);
        agg_rel.add_path(
            Path {
                cost,
                rows: out_rows,
                width: out_width,
                output_cols: Vec::new(),
                pathkeys: Vec::new(),
                kind: PathKind::GroupAgg {
                    input: Box::new(cheapest.clone()),
                    group_by: Vec::new(),
                    having: query.having_qual.clone(),
                },
            },
            ecs,
        );
        return agg_rel;
    }

    // Strategy A: HashAggregate (`AGG_HASHED`).
    let hash_cost = cost_hashagg(
        cheapest.cost,
        input_rel.rows,
        num_groups,
        out_width,
        num_aggs,
        cfg,
    );
    agg_rel.add_path(
        Path {
            cost: hash_cost,
            rows: out_rows,
            width: out_width,
            output_cols: Vec::new(),
            pathkeys: Vec::new(),
            kind: PathKind::HashAgg {
                input: Box::new(cheapest.clone()),
                group_by: query.group_clause.clone(),
                having: query.having_qual.clone(),
            },
        },
        ecs,
    );

    // Strategy B: GroupAggregate over already-sorted input (if available) or Sort + GroupAgg!
    let group_sort_specs: Vec<SortSpec> = query
        .group_clause
        .iter()
        .map(|g| SortSpec {
            expr: g.clone(),
            asc: true,
            nulls_first: false,
        })
        .collect();

    for p in &input_rel.pathlist {
        let sorted_input = if !group_pathkeys.is_empty()
            && pathkeys_contained_in(group_pathkeys, &p.pathkeys, ecs)
        {
            p.clone()
        } else {
            let sc = cost_sort(p.cost, input_rel.rows, input_rel.width, None, cfg);
            Path {
                cost: sc,
                rows: p.rows,
                width: p.width,
                output_cols: p.output_cols.clone(),
                pathkeys: group_pathkeys.to_vec(),
                kind: PathKind::Sort {
                    input: Box::new(p.clone()),
                    sort_keys: group_sort_specs.clone(),
                },
            }
        };
        let ga_cost = cost_groupagg(sorted_input.cost, input_rel.rows, num_groups, num_aggs, cfg);
        agg_rel.add_path(
            Path {
                cost: ga_cost,
                rows: out_rows,
                width: out_width,
                output_cols: Vec::new(),
                pathkeys: group_pathkeys.to_vec(),
                kind: PathKind::GroupAgg {
                    input: Box::new(sorted_input),
                    group_by: query.group_clause.clone(),
                    having: query.having_qual.clone(),
                },
            },
            ecs,
        );
    }

    agg_rel
}

fn plan_distinct(
    input_rel: &RelOptInfo,
    query: &Query,
    catalog: &Catalog,
    cfg: &CostConfig,
    ecs: &EquivalenceClassSet,
) -> RelOptInfo {
    let distinct_exprs: Vec<BoundExpr> =
        query.target_list.iter().map(|te| te.expr.clone()).collect();
    let num_distinct = estimate_num_groups(&distinct_exprs, input_rel.rows, query, catalog);
    let mut dist_rel = RelOptInfo::new(
        input_rel.relids,
        num_distinct,
        input_rel.width,
        input_rel.reltarget.clone(),
    );

    let cheapest = input_rel.cheapest_total_path().expect("input has paths");

    // Option 1: HashAggregate deduplication.
    let hash_cost = cost_hashagg(
        cheapest.cost,
        input_rel.rows,
        num_distinct,
        input_rel.width,
        0,
        cfg,
    );
    dist_rel.add_path(
        Path {
            cost: hash_cost,
            rows: num_distinct,
            width: input_rel.width,
            output_cols: input_rel.reltarget.clone(),
            pathkeys: Vec::new(),
            kind: PathKind::HashAgg {
                input: Box::new(cheapest.clone()),
                group_by: distinct_exprs.clone(),
                having: None,
            },
        },
        ecs,
    );

    // Option 2: Sort + Unique.
    let sort_specs: Vec<SortSpec> = distinct_exprs
        .iter()
        .map(|e| SortSpec {
            expr: e.clone(),
            asc: true,
            nulls_first: false,
        })
        .collect();
    let sort_cost = cost_sort(cheapest.cost, input_rel.rows, input_rel.width, None, cfg);
    let sorted = Path {
        cost: sort_cost,
        rows: input_rel.rows,
        width: input_rel.width,
        output_cols: input_rel.reltarget.clone(),
        pathkeys: Vec::new(),
        kind: PathKind::Sort {
            input: Box::new(cheapest.clone()),
            sort_keys: sort_specs,
        },
    };
    let uniq_cost = crate::cost::Cost::new(
        sorted.cost.startup,
        sorted.cost.total + input_rel.rows * cfg.cpu_operator_cost,
    );
    dist_rel.add_path(
        Path {
            cost: uniq_cost,
            rows: num_distinct,
            width: input_rel.width,
            output_cols: input_rel.reltarget.clone(),
            pathkeys: Vec::new(),
            kind: PathKind::Unique {
                input: Box::new(sorted),
            },
        },
        ecs,
    );

    dist_rel
}

fn plan_order_by(
    input_rel: &RelOptInfo,
    query: &Query,
    cfg: &CostConfig,
    ecs: &EquivalenceClassSet,
    query_pathkeys: &[PathKey],
    limit_total: Option<f64>,
) -> RelOptInfo {
    let mut ord_rel = RelOptInfo::new(
        input_rel.relids,
        input_rel.rows,
        input_rel.width,
        input_rel.reltarget.clone(),
    );

    for p in &input_rel.pathlist {
        if !query_pathkeys.is_empty() && pathkeys_contained_in(query_pathkeys, &p.pathkeys, ecs) {
            // Already ordered (e.g. from B-tree IndexScan or MergeJoin) -> skip Sort!
            ord_rel.add_path(p.clone(), ecs);
        } else {
            let sc = cost_sort(p.cost, p.rows, p.width, limit_total, cfg);
            ord_rel.add_path(
                Path {
                    cost: sc,
                    rows: p.rows,
                    width: p.width,
                    output_cols: p.output_cols.clone(),
                    pathkeys: query_pathkeys.to_vec(),
                    kind: PathKind::Sort {
                        input: Box::new(p.clone()),
                        sort_keys: query.sort_clause.clone(),
                    },
                },
                ecs,
            );
        }
    }

    ord_rel
}

fn build_query_pathkeys(query: &Query, ecs: &mut EquivalenceClassSet) -> Vec<PathKey> {
    let mut keys = Vec::new();
    for s in &query.sort_clause {
        if let BoundExpr::Var(v) = &s.expr {
            let ec_id = ecs.get_or_create_var(v);
            keys.push(PathKey {
                ec_id,
                asc: s.asc,
                nulls_first: s.nulls_first,
            });
        } else {
            // Non-Var sort expressions cannot be matched by base index pathkeys.
            keys.clear();
            break;
        }
    }
    keys
}

fn build_group_pathkeys(query: &Query, ecs: &mut EquivalenceClassSet) -> Vec<PathKey> {
    let mut keys = Vec::new();
    for g in &query.group_clause {
        if let BoundExpr::Var(v) = g {
            let ec_id = ecs.get_or_create_var(v);
            keys.push(PathKey {
                ec_id,
                asc: true,
                nulls_first: false,
            });
        } else {
            keys.clear();
            break;
        }
    }
    keys
}

fn build_index_pathkeys(
    varno: RteIndex,
    table: &TableMetadata,
    idx: &IndexMeta,
    asc: bool,
    ecs: &mut EquivalenceClassSet,
) -> Vec<PathKey> {
    if !idx.access_method.can_order() {
        return Vec::new();
    }
    let mut keys = Vec::new();
    for &att in &idx.key_attnums {
        if let Some(col) = table.column_by_attnum(att) {
            let v = Var {
                varno,
                varattno: att,
                vartype: col.data_type,
                varname: format!("{}.{}", table.name, col.name),
            };
            let ec_id = ecs.get_or_create_var(&v);
            keys.push(PathKey {
                ec_id,
                asc,
                nulls_first: !asc,
            });
        }
    }
    keys
}

/// Collects every `attnum` referenced per base relation across SELECT, WHERE,
/// JOIN ON, GROUP BY, HAVING, and ORDER BY so we know when an Index-Only Scan
/// is legal.
fn collect_needed_columns(query: &Query) -> HashMap<RteIndex, HashSet<AttrNumber>> {
    let mut map: HashMap<RteIndex, HashSet<AttrNumber>> = HashMap::new();
    let mut add_expr = |expr: &BoundExpr| {
        for v in expr.referenced_vars() {
            map.entry(v.varno).or_default().insert(v.varattno);
        }
    };

    for te in &query.target_list {
        add_expr(&te.expr);
    }
    if let Some(q) = &query.jointree.quals {
        add_expr(q);
    }
    for g in &query.group_clause {
        add_expr(g);
    }
    if let Some(h) = &query.having_qual {
        add_expr(h);
    }
    for s in &query.sort_clause {
        add_expr(&s.expr);
    }
    for node in &query.jointree.fromlist {
        collect_from_vars(node, &mut map);
    }
    map
}

fn collect_from_vars(node: &FromNode, map: &mut HashMap<RteIndex, HashSet<AttrNumber>>) {
    if let FromNode::JoinExpr {
        left, right, quals, ..
    } = node
    {
        collect_from_vars(left, map);
        collect_from_vars(right, map);
        if let Some(q) = quals {
            for v in q.referenced_vars() {
                map.entry(v.varno).or_default().insert(v.varattno);
            }
        }
    }
}

/// Collects `(varno, attnum)` referenced above the join tree (`SELECT`,
/// `GROUP BY`, `HAVING`, `ORDER BY`).
fn collect_upper_needed_vars(query: &Query) -> HashSet<(RteIndex, AttrNumber)> {
    let mut set = HashSet::new();
    let mut add_expr = |expr: &BoundExpr| {
        for v in expr.referenced_vars() {
            set.insert((v.varno, v.varattno));
        }
    };
    for te in &query.target_list {
        add_expr(&te.expr);
    }
    for g in &query.group_clause {
        add_expr(g);
    }
    if let Some(h) = &query.having_qual {
        add_expr(h);
    }
    for s in &query.sort_clause {
        add_expr(&s.expr);
    }
    set
}

/// Computes the minimal columns each base relation must project upward
/// (`build_base_rel_tlists` in PostgreSQL): columns needed by upper clauses
/// (`SELECT`, `GROUP BY`, `HAVING`, `ORDER BY`) OR by any join predicate.
/// Columns used *only* in a base-table `WHERE` filter are pruned!
fn collect_base_output_columns(
    query: &Query,
    upper_needed: &HashSet<(RteIndex, AttrNumber)>,
    inner_join_quals: &[RestrictInfo],
    special_joins: &[SpecialJoinInfo],
) -> HashMap<RteIndex, HashSet<AttrNumber>> {
    let mut map: HashMap<RteIndex, HashSet<AttrNumber>> = HashMap::new();
    for &(varno, attnum) in upper_needed {
        map.entry(varno).or_default().insert(attnum);
    }
    for ri in inner_join_quals {
        for v in ri.clause.referenced_vars() {
            map.entry(v.varno).or_default().insert(v.varattno);
        }
    }
    for sj in special_joins {
        for ri in &sj.join_quals {
            for v in ri.clause.referenced_vars() {
                map.entry(v.varno).or_default().insert(v.varattno);
            }
        }
    }
    let _ = query;
    map
}
