//! PostgreSQL Join Ordering & Join Path Generation
//! (`src/backend/optimizer/path/allpaths.c`, `joinrels.c`, `joinpath.c`,
//! `src/backend/optimizer/geqo/geqo_main.c`).
//!
//! - Uses **System-R Bottom-Up Dynamic Programming** (`standard_join_search`)
//!   when the number of relations is `< cfg.geqo_threshold` (default 12).
//! - Falls back to a **GEQO-style heuristic search** (`geqo_join_search`) when
//!   `num_rels >= cfg.geqo_threshold` to avoid exponential state explosion.
//! - Generates **Nested Loop** (including parameterized **Index Nested Loop**),
//!   **Hash Join**, and **Sort-Merge Join** (exploiting existing [`PathKey`]s or
//!   inserting explicit `Sort`s) at every join level, pruned via
//!   [`RelOptInfo::add_path`].

use crate::analyzer::{BoundExpr, JoinKind, Query, Relids, RteIndex, SortSpec, Var};
use crate::cost::{
    clauselist_selectivity, cost_hashjoin, cost_indexscan, cost_mergejoin, cost_nestloop,
    cost_sort, CostConfig,
};
use crate::optimizer::equivclass::{pathkeys_contained_in, EquivalenceClassSet, PathKey};
use crate::optimizer::path::{Path, PathKind, RelOptInfo, RestrictInfo};
use crate::parser::BinaryOp;
use catalog::{AttrNumber, Catalog, DataType, IndexAccessMethod};
use std::collections::{HashMap, HashSet};

/// Outer-join ordering constraint (`SpecialJoinInfo` in `pathnodes.h`).
///
/// Prevents illegal reordering across `LEFT OUTER` and `FULL OUTER` joins.
#[derive(Debug, Clone)]
pub struct SpecialJoinInfo {
    /// Minimum left-hand relation set required before evaluating this outer join.
    pub min_lefthand: Relids,
    /// Minimum right-hand relation set required before evaluating this outer join.
    pub min_righthand: Relids,
    /// Join kind (`Left` or `Full`).
    pub join_type: JoinKind,
    /// Clauses belonging to this outer join's `ON` condition.
    pub join_quals: Vec<RestrictInfo>,
}

/// Shared read-only planning context passed into join search.
pub struct JoinSearchContext<'a> {
    /// Bound, rewritten query.
    pub query: &'a Query,
    /// System catalog.
    pub catalog: &'a Catalog,
    /// Cost configuration.
    pub cfg: &'a CostConfig,
    /// Equivalence classes built from inner-join / `WHERE` equalities.
    pub ecs: &'a EquivalenceClassSet,
    /// Inner-join qualification clauses (`joininfo`).
    pub inner_join_quals: &'a [RestrictInfo],
    /// Outer-join ordering constraints (`SpecialJoinInfo`).
    pub special_joins: &'a [SpecialJoinInfo],
    /// Columns referenced above the join tree (`SELECT`, `GROUP BY`, `HAVING`, `ORDER BY`).
    pub upper_needed: &'a HashSet<(RteIndex, AttrNumber)>,
}

/// Runs PostgreSQL's join search (`make_rel_from_joinlist`):
/// dispatches to [`standard_join_search`] (DP) or `geqo_join_search`.
#[allow(clippy::implicit_hasher)]
pub fn run_join_search(
    base_rels: HashMap<Relids, RelOptInfo>,
    ctx: &JoinSearchContext<'_>,
) -> RelOptInfo {
    let n = base_rels.len();
    if n <= 1 {
        return base_rels.into_values().next().expect("at least 1 base rel");
    }
    if n >= ctx.cfg.geqo_threshold {
        geqo_join_search(base_rels, ctx)
    } else {
        standard_join_search(base_rels, ctx)
    }
}

/// System-R Bottom-Up Dynamic Programming (`standard_join_search` in `allpaths.c`).
///
/// Builds optimal [`RelOptInfo`]s level-by-level for join sizes `2..=N`.
#[allow(clippy::implicit_hasher)]
pub fn standard_join_search(
    base_rels: HashMap<Relids, RelOptInfo>,
    ctx: &JoinSearchContext<'_>,
) -> RelOptInfo {
    let n = base_rels.len();
    let mut levels: Vec<HashMap<Relids, RelOptInfo>> = vec![HashMap::new(); n + 1];
    levels[1] = base_rels;

    for lev in 2..=n {
        let mut next_level: HashMap<Relids, RelOptInfo> = HashMap::new();

        // Try all partitions (k, lev - k) for k = 1..=(lev / 2).
        for k in 1..=(lev / 2) {
            let other = lev - k;
            for (&r1, rel1) in &levels[k] {
                for (&r2, rel2) in &levels[other] {
                    if r1.overlaps(r2) {
                        continue;
                    }
                    // When k == other, avoid duplicate unordered pairs (r1, r2) vs (r2, r1).
                    if k == other && r1.bits() > r2.bits() {
                        continue;
                    }
                    let combined = r1.union(r2);
                    if let Some((join_type, quals)) = check_valid_join(r1, r2, ctx, false) {
                        populate_join_rel(
                            &mut next_level,
                            combined,
                            rel1,
                            rel2,
                            join_type,
                            &quals,
                            ctx,
                        );
                    }
                }
            }
        }

        // Fallback: if no connected joins were found at this level (e.g. genuine
        // CROSS JOIN), allow Cartesian joins (`make_join_rel` clauseless fallback).
        if next_level.is_empty() {
            for k in 1..=(lev / 2) {
                let other = lev - k;
                for (&r1, rel1) in &levels[k] {
                    for (&r2, rel2) in &levels[other] {
                        if r1.overlaps(r2) || (k == other && r1.bits() > r2.bits()) {
                            continue;
                        }
                        if let Some((join_type, quals)) = check_valid_join(r1, r2, ctx, true) {
                            let combined = r1.union(r2);
                            populate_join_rel(
                                &mut next_level,
                                combined,
                                rel1,
                                rel2,
                                join_type,
                                &quals,
                                ctx,
                            );
                        }
                    }
                }
            }
        }

        levels[lev] = next_level;
    }

    levels
        .pop()
        .and_then(|m| m.into_values().next())
        .expect("DP join search must produce final join rel")
}

/// Heuristic join-order search used when `num_rels >= cfg.geqo_threshold`,
/// mirroring PostgreSQL's GEQO fallback (`geqo_main.c`).
///
/// Builds a left-deep join tree greedily by picking the cheapest next join
/// partner at each step.
fn geqo_join_search(
    base_rels: HashMap<Relids, RelOptInfo>,
    ctx: &JoinSearchContext<'_>,
) -> RelOptInfo {
    let mut remaining: Vec<RelOptInfo> = base_rels.into_values().collect();
    remaining.sort_by(|a, b| a.rows.total_cmp(&b.rows));

    let mut current = remaining.remove(0);
    while !remaining.is_empty() {
        let mut best_idx = 0usize;
        let mut best_rel: Option<RelOptInfo> = None;
        let mut best_cost = f64::INFINITY;

        for (idx, candidate) in remaining.iter().enumerate() {
            let allow_cross = false;
            if let Some((jt, quals)) =
                check_valid_join(current.relids, candidate.relids, ctx, allow_cross)
            {
                let mut tmp = HashMap::new();
                let combined = current.relids.union(candidate.relids);
                populate_join_rel(&mut tmp, combined, &current, candidate, jt, &quals, ctx);
                if let Some(joined) = tmp.remove(&combined) {
                    let c = joined
                        .cheapest_total_path()
                        .map_or(f64::INFINITY, |p| p.cost.total);
                    if c < best_cost {
                        best_cost = c;
                        best_idx = idx;
                        best_rel = Some(joined);
                    }
                }
            }
        }

        if let Some(joined) = best_rel {
            remaining.remove(best_idx);
            current = joined;
        } else {
            // Cross join fallback.
            let candidate = remaining.remove(0);
            let combined = current.relids.union(candidate.relids);
            let mut tmp = HashMap::new();
            populate_join_rel(
                &mut tmp,
                combined,
                &current,
                &candidate,
                JoinKind::Inner,
                &[],
                ctx,
            );
            current = tmp.remove(&combined).expect("cross join produces rel");
        }
    }
    current
}

/// Validates whether `(r1, r2)` can legally be joined (respecting outer-join
/// constraints) and collects applicable join quals.
///
/// Returns `Some((JoinKind, quals))` where `JoinKind` is oriented for `(r1, r2)`.
/// Note: if `r2 LEFT JOIN r1` applies, we return `JoinKind::Right` so the caller
/// knows `(r2, r1)` is the `Left` orientation.
fn check_valid_join(
    r1: Relids,
    r2: Relids,
    ctx: &JoinSearchContext<'_>,
    allow_cross: bool,
) -> Option<(JoinKind, Vec<RestrictInfo>)> {
    let combined = r1.union(r2);

    // Check SpecialJoinInfo constraints (outer joins).
    let mut matched_special: Option<(JoinKind, Vec<RestrictInfo>)> = None;
    for sj in ctx.special_joins {
        let lhs_in_r1 = sj.min_lefthand.is_subset(r1);
        let rhs_in_r2 = sj.min_righthand.is_subset(r2);
        let lhs_in_r2 = sj.min_lefthand.is_subset(r2);
        let rhs_in_r1 = sj.min_righthand.is_subset(r1);

        if lhs_in_r1 && rhs_in_r2 {
            matched_special = Some((sj.join_type, sj.join_quals.clone()));
            continue;
        }
        if lhs_in_r2 && rhs_in_r1 {
            let flipped = match sj.join_type {
                JoinKind::Left => JoinKind::Right,
                other => other,
            };
            matched_special = Some((flipped, sj.join_quals.clone()));
            continue;
        }

        // Reject partial overlap that splits an outer join's required sides illegally.
        let overlaps_rhs = sj.min_righthand.overlaps(combined);
        let covers_rhs = sj.min_righthand.is_subset(combined);
        let overlaps_lhs = sj.min_lefthand.overlaps(combined);
        let covers_lhs = sj.min_lefthand.is_subset(combined);
        if overlaps_lhs && overlaps_rhs && (!covers_lhs || !covers_rhs) {
            return None;
        }
    }

    if let Some((jt, quals)) = matched_special {
        return Some((jt, quals));
    }

    // Inner join: collect inner join clauses connecting r1 and r2.
    let mut quals: Vec<RestrictInfo> = ctx
        .inner_join_quals
        .iter()
        .filter(|ri| {
            ri.required_relids.is_subset(combined)
                && ri.required_relids.overlaps(r1)
                && ri.required_relids.overlaps(r2)
        })
        .cloned()
        .collect();

    // Also include implied equijoin clauses from EquivalenceClasses!
    for implied in ctx.ecs.generate_implied_join_clauses(r1, r2) {
        if !quals.iter().any(|q| q.clause == implied) {
            if let BoundExpr::BinaryOp {
                left,
                op: BinaryOp::Eq,
                right,
                ..
            } = &implied
            {
                if let (BoundExpr::Var(lv), BoundExpr::Var(rv)) = (left.as_ref(), right.as_ref()) {
                    quals.push(RestrictInfo {
                        clause: implied.clone(),
                        required_relids: Relids::singleton(lv.varno)
                            .union(Relids::singleton(rv.varno)),
                        is_equijoin: true,
                        left_var: Some(lv.clone()),
                        right_var: Some(rv.clone()),
                    });
                }
            }
        }
    }

    if quals.is_empty() && !allow_cross {
        return None;
    }
    Some((JoinKind::Inner, quals))
}

/// Populates candidate join paths (`NestLoop`, `IndexNestLoop`, `HashJoin`,
/// `MergeJoin`) for `combined = r1 ∪ r2` in both orientations (when legal).
fn populate_join_rel(
    level: &mut HashMap<Relids, RelOptInfo>,
    combined: Relids,
    rel1: &RelOptInfo,
    rel2: &RelOptInfo,
    join_type: JoinKind,
    quals: &[RestrictInfo],
    ctx: &JoinSearchContext<'_>,
) {
    let clause_exprs: Vec<BoundExpr> = quals.iter().map(|q| q.clause.clone()).collect();
    let selec = clauselist_selectivity(&clause_exprs, ctx.query, ctx.catalog);
    let inner_est = (rel1.rows * rel2.rows * selec).max(1.0);
    let est_rows = match join_type {
        JoinKind::Inner => inner_est,
        JoinKind::Left => inner_est.max(rel1.rows),
        JoinKind::Right => inner_est.max(rel2.rows),
        JoinKind::Full => inner_est.max(rel1.rows + rel2.rows),
    };
    let (reltarget, width) = build_joinrel_target(combined, rel1, rel2, ctx);

    let join_rel = level
        .entry(combined)
        .or_insert_with(|| RelOptInfo::new(combined, est_rows, width, reltarget));

    match join_type {
        JoinKind::Inner => {
            // Inner join is symmetric: try both (rel1 as outer, rel2 as inner) and swapped.
            add_paths_for_orientation(
                join_rel,
                rel1,
                rel2,
                JoinKind::Inner,
                quals,
                est_rows,
                width,
                ctx,
            );
            add_paths_for_orientation(
                join_rel,
                rel2,
                rel1,
                JoinKind::Inner,
                quals,
                est_rows,
                width,
                ctx,
            );
        }
        JoinKind::Left => {
            add_paths_for_orientation(
                join_rel,
                rel1,
                rel2,
                JoinKind::Left,
                quals,
                est_rows,
                width,
                ctx,
            );
        }
        JoinKind::Right => {
            // Flip so outer is always the preserved side (`Left`).
            add_paths_for_orientation(
                join_rel,
                rel2,
                rel1,
                JoinKind::Left,
                quals,
                est_rows,
                width,
                ctx,
            );
        }
        JoinKind::Full => {
            add_paths_for_orientation(
                join_rel,
                rel1,
                rel2,
                JoinKind::Full,
                quals,
                est_rows,
                width,
                ctx,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_paths_for_orientation(
    join_rel: &mut RelOptInfo,
    outer_rel: &RelOptInfo,
    inner_rel: &RelOptInfo,
    join_type: JoinKind,
    quals: &[RestrictInfo],
    est_rows: f64,
    width: usize,
    ctx: &JoinSearchContext<'_>,
) {
    let (Some(outer_cheapest), Some(inner_cheapest)) = (
        outer_rel.cheapest_total_path(),
        inner_rel.cheapest_total_path(),
    ) else {
        return;
    };

    let equijoins: Vec<&RestrictInfo> = quals.iter().filter(|q| q.is_equijoin).collect();
    let extra_quals: Vec<BoundExpr> = quals
        .iter()
        .filter(|q| !q.is_equijoin)
        .map(|q| q.clause.clone())
        .collect();
    let all_quals: Vec<BoundExpr> = quals.iter().map(|q| q.clause.clone()).collect();

    // 1. Nested Loop Join (not used for FULL OUTER JOIN in PostgreSQL).
    if join_type != JoinKind::Full {
        for outer_p in &outer_rel.pathlist {
            let nl_cost = cost_nestloop(
                outer_p.cost,
                outer_rel.rows,
                inner_cheapest.cost,
                inner_rel.rows,
                all_quals.len(),
                ctx.cfg,
            );
            join_rel.add_path(
                Path {
                    cost: nl_cost,
                    rows: est_rows,
                    width,
                    output_cols: join_rel.reltarget.clone(),
                    // NestLoop preserves outer pathkeys!
                    pathkeys: outer_p.pathkeys.clone(),
                    kind: PathKind::NestLoop {
                        join_type,
                        outer: Box::new(outer_p.clone()),
                        inner: Box::new(inner_cheapest.clone()),
                        join_quals: all_quals.clone(),
                        inner_index_name: None,
                    },
                },
                ctx.ecs,
            );

            // 1b. Parameterized Index Nested Loop when inner is a single base table with an index!
            if inner_rel.relids.len() == 1 && !equijoins.is_empty() {
                try_add_index_nestloop(
                    join_rel,
                    outer_p,
                    outer_rel.rows,
                    inner_rel,
                    join_type,
                    &equijoins,
                    &extra_quals,
                    est_rows,
                    width,
                    ctx,
                );
            }
        }
    }

    // 2. Hash Join (requires at least one equijoin clause).
    if !equijoins.is_empty() {
        let hash_clauses: Vec<BoundExpr> = equijoins.iter().map(|q| q.clause.clone()).collect();
        let hj_cost = cost_hashjoin(
            outer_cheapest.cost,
            outer_rel.rows,
            outer_rel.width,
            inner_cheapest.cost,
            inner_rel.rows,
            inner_rel.width,
            hash_clauses.len(),
            ctx.cfg,
        );
        join_rel.add_path(
            Path {
                cost: hj_cost,
                rows: est_rows,
                width,
                output_cols: join_rel.reltarget.clone(),
                pathkeys: Vec::new(), // HashJoin destroys input sort order.
                kind: PathKind::HashJoin {
                    join_type,
                    outer: Box::new(outer_cheapest.clone()),
                    inner: Box::new(inner_cheapest.clone()),
                    hash_clauses,
                    extra_quals: extra_quals.clone(),
                },
            },
            ctx.ecs,
        );
    }

    // 3. Sort-Merge Join (requires at least one equijoin clause; preserves merge pathkeys!).
    if !equijoins.is_empty() {
        try_add_mergejoin(
            join_rel,
            outer_rel,
            inner_rel,
            join_type,
            &equijoins,
            &extra_quals,
            est_rows,
            width,
            ctx,
        );
    }
}

/// Attempts to build a parameterized Index Nested Loop Join (`inner` probed via
/// B-tree or Hash index for each outer row).
#[allow(clippy::too_many_arguments)]
fn try_add_index_nestloop(
    join_rel: &mut RelOptInfo,
    outer_path: &Path,
    outer_rows: f64,
    inner_rel: &RelOptInfo,
    join_type: JoinKind,
    equijoins: &[&RestrictInfo],
    extra_quals: &[BoundExpr],
    est_rows: f64,
    width: usize,
    ctx: &JoinSearchContext<'_>,
) {
    let inner_varno: RteIndex = inner_rel.relids.iter().next().expect("single rel");
    let rte = ctx.query.rte(inner_varno);
    let Some(table) = ctx.catalog.table_by_oid(rte.relid) else {
        return;
    };

    for idx in &table.indexes {
        if idx.access_method == IndexAccessMethod::Brin || idx.key_attnums.is_empty() {
            continue;
        }
        let leading_att = idx.key_attnums[0];
        let matched = equijoins.iter().find(|ri| {
            matches!(
                (&ri.left_var, &ri.right_var),
                (Some(lv), Some(rv))
                    if (lv.varno == inner_varno && lv.varattno == leading_att)
                        || (rv.varno == inner_varno && rv.varattno == leading_att)
            )
        });
        let Some(eq_ri) = matched else {
            continue;
        };

        // Selectivity per probe = 1 / ndistinct (1 row for unique index).
        let probe_selec = if idx.is_unique {
            1.0 / table.reltuples.max(1.0)
        } else {
            table.column_stats(leading_att).map_or(0.01, |st| {
                1.0 / st.effective_ndistinct(table.reltuples.max(1.0))
            })
        };
        let corr = table
            .column_stats(leading_att)
            .map_or(0.0, |s| s.correlation);
        let probe_rows = (table.reltuples.max(1.0) * probe_selec).max(1.0);
        let probe_cost = cost_indexscan(
            table,
            idx,
            probe_selec,
            1,
            inner_rel.baserestrictinfo.len(),
            corr,
            ctx.cfg,
        );

        let inner_probe_path = Path {
            cost: probe_cost,
            rows: probe_rows,
            width: inner_rel.width,
            output_cols: inner_rel.reltarget.clone(),
            pathkeys: Vec::new(),
            kind: PathKind::IndexScan {
                varno: inner_varno,
                relid: rte.relid,
                table_name: rte.relname.clone(),
                alias: rte.alias.clone(),
                index_oid: idx.oid,
                index_name: idx.name.clone(),
                access_method: idx.access_method,
                backward: false,
                index_conds: vec![eq_ri.clause.clone()],
                filter: inner_rel
                    .baserestrictinfo
                    .iter()
                    .map(|r| r.clause.clone())
                    .collect(),
            },
        };

        let nl_cost = cost_nestloop(
            outer_path.cost,
            outer_rows,
            probe_cost,
            probe_rows,
            extra_quals.len(),
            ctx.cfg,
        );

        join_rel.add_path(
            Path {
                cost: nl_cost,
                rows: est_rows,
                width,
                output_cols: join_rel.reltarget.clone(),
                pathkeys: outer_path.pathkeys.clone(),
                kind: PathKind::NestLoop {
                    join_type,
                    outer: Box::new(outer_path.clone()),
                    inner: Box::new(inner_probe_path),
                    join_quals: extra_quals.to_vec(),
                    inner_index_name: Some(idx.name.clone()),
                },
            },
            ctx.ecs,
        );
    }
}

/// Generates Sort-Merge Join paths, reusing existing [`PathKey`]s on outer/inner
/// when already sorted and only adding explicit `Sort` nodes when needed.
#[allow(clippy::too_many_arguments)]
fn try_add_mergejoin(
    join_rel: &mut RelOptInfo,
    outer_rel: &RelOptInfo,
    inner_rel: &RelOptInfo,
    join_type: JoinKind,
    equijoins: &[&RestrictInfo],
    extra_quals: &[BoundExpr],
    est_rows: f64,
    width: usize,
    ctx: &JoinSearchContext<'_>,
) {
    let mut merge_pathkeys = Vec::new();
    let mut outer_sort_specs = Vec::new();
    let mut inner_sort_specs = Vec::new();
    let mut merge_clauses = Vec::new();

    for ri in equijoins {
        let (Some(lv), Some(rv)) = (&ri.left_var, &ri.right_var) else {
            continue;
        };
        let (outer_v, inner_v) = if outer_rel.relids.contains(lv.varno) {
            (lv, rv)
        } else {
            (rv, lv)
        };
        let Some(ec_id) = ctx.ecs.find_var(outer_v) else {
            continue;
        };
        merge_pathkeys.push(PathKey {
            ec_id,
            asc: true,
            nulls_first: false,
        });
        outer_sort_specs.push(SortSpec {
            expr: BoundExpr::Var(outer_v.clone()),
            asc: true,
            nulls_first: false,
        });
        inner_sort_specs.push(SortSpec {
            expr: BoundExpr::Var(inner_v.clone()),
            asc: true,
            nulls_first: false,
        });
        merge_clauses.push(ri.clause.clone());
    }

    if merge_clauses.is_empty() {
        return;
    }

    let outer_sorted = ensure_sorted_path(outer_rel, &merge_pathkeys, &outer_sort_specs, ctx);
    let inner_sorted = ensure_sorted_path(inner_rel, &merge_pathkeys, &inner_sort_specs, ctx);

    let mj_cost = cost_mergejoin(
        outer_sorted.cost,
        outer_rel.rows,
        inner_sorted.cost,
        inner_rel.rows,
        est_rows,
        merge_clauses.len(),
        ctx.cfg,
    );

    // Output pathkeys of MergeJoin match the merge keys (unless FULL OUTER).
    let out_pathkeys = if join_type == JoinKind::Full {
        Vec::new()
    } else {
        merge_pathkeys
    };

    join_rel.add_path(
        Path {
            cost: mj_cost,
            rows: est_rows,
            width,
            output_cols: join_rel.reltarget.clone(),
            pathkeys: out_pathkeys,
            kind: PathKind::MergeJoin {
                join_type,
                outer: Box::new(outer_sorted),
                inner: Box::new(inner_sorted),
                merge_clauses,
                extra_quals: extra_quals.to_vec(),
            },
        },
        ctx.ecs,
    );
}

/// Returns the cheapest path in `rel` that satisfies `required_pathkeys` —
/// either an already-ordered path (zero sort cost!) or `Sort(cheapest_total)`.
fn ensure_sorted_path(
    rel: &RelOptInfo,
    required_pathkeys: &[PathKey],
    sort_specs: &[SortSpec],
    ctx: &JoinSearchContext<'_>,
) -> Path {
    let best_presorted = rel
        .pathlist
        .iter()
        .filter(|p| pathkeys_contained_in(required_pathkeys, &p.pathkeys, ctx.ecs))
        .min_by(|a, b| a.cost.total.total_cmp(&b.cost.total));

    let cheapest = rel.cheapest_total_path().expect("rel has at least 1 path");
    let sort_cost = cost_sort(cheapest.cost, rel.rows, rel.width, None, ctx.cfg);
    let sorted_path = Path {
        cost: sort_cost,
        rows: rel.rows,
        width: rel.width,
        output_cols: rel.reltarget.clone(),
        pathkeys: required_pathkeys.to_vec(),
        kind: PathKind::Sort {
            input: Box::new(cheapest.clone()),
            sort_keys: sort_specs.to_vec(),
        },
    };

    match best_presorted {
        Some(pre) if pre.cost.total <= sorted_path.cost.total => pre.clone(),
        _ => sorted_path,
    }
}

/// Builds the pruned `reltarget` and projected tuple width for a join relation
/// (`build_joinrel_tlist` in PostgreSQL's `relnode.c`).
fn build_joinrel_target(
    combined: Relids,
    rel1: &RelOptInfo,
    rel2: &RelOptInfo,
    ctx: &JoinSearchContext<'_>,
) -> (Vec<Var>, usize) {
    let mut still_needed: HashSet<(RteIndex, AttrNumber)> = ctx.upper_needed.clone();

    for ri in ctx.inner_join_quals {
        if !ri.required_relids.is_subset(combined) && ri.required_relids.overlaps(combined) {
            for v in ri.clause.referenced_vars() {
                if combined.contains(v.varno) {
                    still_needed.insert((v.varno, v.varattno));
                }
            }
        }
    }
    for sj in ctx.special_joins {
        for ri in &sj.join_quals {
            if !ri.required_relids.is_subset(combined) && ri.required_relids.overlaps(combined) {
                for v in ri.clause.referenced_vars() {
                    if combined.contains(v.varno) {
                        still_needed.insert((v.varno, v.varattno));
                    }
                }
            }
        }
    }

    let mut target = Vec::new();
    let mut width = 0usize;
    for v in rel1.reltarget.iter().chain(rel2.reltarget.iter()) {
        if still_needed.contains(&(v.varno, v.varattno))
            && !target
                .iter()
                .any(|existing: &Var| existing.varno == v.varno && existing.varattno == v.varattno)
        {
            width += var_width(v, ctx.query, ctx.catalog);
            target.push(v.clone());
        }
    }
    (target, width)
}

fn var_width(v: &Var, query: &Query, catalog: &Catalog) -> usize {
    let rte = query.rte(v.varno);
    catalog
        .table_by_oid(rte.relid)
        .and_then(|t| t.column_stats(v.varattno))
        .map_or_else(|| v.vartype.default_width(), |s| s.avg_width)
}

/// Helper to build a [`RestrictInfo`] from a bound clause.
pub fn make_restrict_info(clause: BoundExpr) -> RestrictInfo {
    let required_relids = clause.referenced_relids();
    let (is_equijoin, left_var, right_var) = if let BoundExpr::BinaryOp {
        left,
        op: BinaryOp::Eq,
        right,
        ..
    } = &clause
    {
        if let (BoundExpr::Var(lv), BoundExpr::Var(rv)) = (left.as_ref(), right.as_ref()) {
            if lv.varno == rv.varno {
                (false, None, None)
            } else {
                (true, Some(lv.clone()), Some(rv.clone()))
            }
        } else {
            (false, None, None)
        }
    } else {
        (false, None, None)
    };

    RestrictInfo {
        clause,
        required_relids,
        is_equijoin,
        left_var,
        right_var,
    }
}

/// Helper to construct a `Var = Var` equality expression.
#[allow(dead_code)]
fn make_var_eq(v1: Var, v2: Var) -> BoundExpr {
    BoundExpr::BinaryOp {
        left: Box::new(BoundExpr::Var(v1)),
        op: BinaryOp::Eq,
        right: Box::new(BoundExpr::Var(v2)),
        result_type: DataType::Bool,
    }
}
