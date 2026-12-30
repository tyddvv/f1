//! PostgreSQL-style selectivity estimation (`src/backend/utils/adt/selfuncs.c`
//! and `src/backend/optimizer/path/clausesel.c`).
//!
//! Uses `pg_statistic` Most Common Values (MCVs), equi-depth histograms,
//! `null_frac`, and `n_distinct` to estimate predicate and join selectivities.

use crate::analyzer::{BoundExpr, Const, Query, Var};
use crate::parser::{BinaryOp, UnaryOp};
use catalog::{Catalog, ColumnStats, StatValue, TableMetadata};
use std::cmp::Ordering;

/// Default equality selectivity when no stats are available (`DEFAULT_EQ_SEL`).
pub const DEFAULT_EQ_SEL: f64 = 0.005;

/// Default inequality selectivity (`<`, `<=`, `>`, `>=`) (`DEFAULT_INEQ_SEL`).
pub const DEFAULT_INEQ_SEL: f64 = 1.0 / 3.0;

/// Default range selectivity (`x >= a AND x <= b`) (`DEFAULT_RANGE_INEQ_SEL`).
pub const DEFAULT_RANGE_INEQ_SEL: f64 = 0.005;

/// Default join selectivity when stats are missing (`DEFAULT_EQ_SEL`).
pub const DEFAULT_JOIN_SEL: f64 = 0.005;

/// Minimum non-zero selectivity floor to prevent zero-row underflow.
const MIN_SELEC: f64 = 1e-9;

/// Estimates the combined selectivity of a list of conjunctive (`AND`-ed)
/// clauses, mirroring PostgreSQL's `clauselist_selectivity` (`clausesel.c`).
///
/// Detects range pairs on the same column (e.g. `x >= 10` and `x <= 20`) and
/// computes `selec(low) + selec(high) - 1.0` instead of naively multiplying
/// independent one-sided selectivities.
pub fn clauselist_selectivity(clauses: &[BoundExpr], query: &Query, catalog: &Catalog) -> f64 {
    if clauses.is_empty() {
        return 1.0;
    }

    let mut used = vec![false; clauses.len()];
    let mut s = 1.0_f64;

    // Detect single-column range pairs: (Var > / >= c1) AND (Var < / <= c2).
    for i in 0..clauses.len() {
        if used[i] {
            continue;
        }
        if let Some((var_i, op_i, _)) = as_var_cmp_const(&clauses[i]) {
            if matches!(op_i, BinaryOp::Gt | BinaryOp::GtEq) {
                for j in (i + 1)..clauses.len() {
                    if used[j] {
                        continue;
                    }
                    if let Some((var_j, op_j, _)) = as_var_cmp_const(&clauses[j]) {
                        if var_i.varno == var_j.varno
                            && var_i.varattno == var_j.varattno
                            && matches!(op_j, BinaryOp::Lt | BinaryOp::LtEq)
                        {
                            let s_lo = clause_selectivity(&clauses[i], query, catalog);
                            let s_hi = clause_selectivity(&clauses[j], query, catalog);
                            let range_s = (s_lo + s_hi - 1.0)
                                .clamp(DEFAULT_RANGE_INEQ_SEL.min(s_lo).min(s_hi), 1.0);
                            s *= range_s;
                            used[i] = true;
                            used[j] = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    for (idx, clause) in clauses.iter().enumerate() {
        if !used[idx] {
            s *= clause_selectivity(clause, query, catalog);
        }
    }

    s.clamp(MIN_SELEC, 1.0)
}

/// Estimates the selectivity of a single predicate expression (`clause_selectivity`).
pub fn clause_selectivity(expr: &BoundExpr, query: &Query, catalog: &Catalog) -> f64 {
    match expr {
        BoundExpr::Const(Const {
            value: Some(StatValue::Bool(true)),
            ..
        }) => 1.0,
        BoundExpr::Const(Const {
            value: Some(StatValue::Bool(false)) | None,
            ..
        }) => MIN_SELEC,
        BoundExpr::UnaryOp {
            op: UnaryOp::Not,
            expr,
            ..
        } => (1.0 - clause_selectivity(expr, query, catalog)).clamp(MIN_SELEC, 1.0),
        BoundExpr::IsNull { expr, negated } => {
            let null_frac = match expr.as_ref() {
                BoundExpr::Var(v) => {
                    lookup_var_stats(v, query, catalog).map_or(0.0, |(_, s)| s.null_frac)
                }
                _ => 0.0,
            };
            let s = if *negated { 1.0 - null_frac } else { null_frac };
            s.clamp(MIN_SELEC, 1.0)
        }
        BoundExpr::InList {
            expr,
            list,
            negated,
        } => {
            let mut s = 0.0_f64;
            for item in list {
                let eq = BoundExpr::BinaryOp {
                    left: expr.clone(),
                    op: BinaryOp::Eq,
                    right: Box::new(item.clone()),
                    result_type: catalog::DataType::Bool,
                };
                let es = clause_selectivity(&eq, query, catalog);
                s = s + es - s * es;
            }
            let out = if *negated { 1.0 - s } else { s };
            out.clamp(MIN_SELEC, 1.0)
        }
        BoundExpr::BinaryOp {
            left, op, right, ..
        } => match op {
            BinaryOp::And => {
                let s1 = clause_selectivity(left, query, catalog);
                let s2 = clause_selectivity(right, query, catalog);
                (s1 * s2).clamp(MIN_SELEC, 1.0)
            }
            BinaryOp::Or => {
                let s1 = clause_selectivity(left, query, catalog);
                let s2 = clause_selectivity(right, query, catalog);
                (s1 + s2 - s1 * s2).clamp(MIN_SELEC, 1.0)
            }
            _ if op.is_comparison() => comparison_selectivity(left, *op, right, query, catalog),
            _ => 0.5,
        },
        _ => 0.5,
    }
}

fn comparison_selectivity(
    left: &BoundExpr,
    op: BinaryOp,
    right: &BoundExpr,
    query: &Query,
    catalog: &Catalog,
) -> f64 {
    match (left, right) {
        (BoundExpr::Var(v), BoundExpr::Const(c)) => var_const_selectivity(v, op, c, query, catalog),
        (BoundExpr::Const(c), BoundExpr::Var(v)) => {
            let commuted = op.commute().unwrap_or(op);
            var_const_selectivity(v, commuted, c, query, catalog)
        }
        (BoundExpr::Var(v1), BoundExpr::Var(v2)) => {
            if op == BinaryOp::Eq {
                eqjoinsel(v1, v2, query, catalog)
            } else if op == BinaryOp::NotEq {
                (1.0 - eqjoinsel(v1, v2, query, catalog)).clamp(MIN_SELEC, 1.0)
            } else {
                DEFAULT_INEQ_SEL
            }
        }
        _ => {
            if op == BinaryOp::Eq {
                DEFAULT_EQ_SEL
            } else {
                DEFAULT_INEQ_SEL
            }
        }
    }
}

/// Estimates selectivity for `Var <op> Const` using MCVs and equi-depth
/// histograms (`var_eq_const` / `scalarineqsel` in `selfuncs.c`).
fn var_const_selectivity(
    var: &Var,
    op: BinaryOp,
    c: &Const,
    query: &Query,
    catalog: &Catalog,
) -> f64 {
    let Some(const_val) = &c.value else {
        // Strict comparison with NULL yields UNKNOWN (false in WHERE).
        return MIN_SELEC;
    };

    let Some((table, stats)) = lookup_var_stats(var, query, catalog) else {
        return match op {
            BinaryOp::Eq => DEFAULT_EQ_SEL,
            BinaryOp::NotEq => 1.0 - DEFAULT_EQ_SEL,
            _ => DEFAULT_INEQ_SEL,
        };
    };

    match op {
        BinaryOp::Eq => eqsel(const_val, table, stats),
        BinaryOp::NotEq => {
            (1.0 - eqsel(const_val, table, stats) - stats.null_frac).clamp(MIN_SELEC, 1.0)
        }
        BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
            scalarineqsel(const_val, op, stats)
        }
        _ => DEFAULT_INEQ_SEL,
    }
}

/// PostgreSQL `var_eq_const` (`selfuncs.c`):
/// 1. If `val` is in `mcv`, return its exact MCV frequency.
/// 2. Otherwise distribute the remaining non-null, non-MCV probability mass
///    uniformly across the remaining `n_distinct - mcv.len()` values.
fn eqsel(val: &StatValue, table: &TableMetadata, stats: &ColumnStats) -> f64 {
    let mut sum_mcv = 0.0_f64;
    for (mcv_val, freq) in &stats.mcv {
        sum_mcv += *freq;
        if mcv_val == val {
            return freq.clamp(MIN_SELEC, 1.0);
        }
    }

    let other_frac = (1.0 - stats.null_frac - sum_mcv).max(0.0);
    let nd = stats.effective_ndistinct(table.reltuples.max(1.0));
    let other_nd = (nd - stats.mcv.len() as f64).max(1.0);
    let mut selec = other_frac / other_nd;

    // PostgreSQL caps non-MCV selectivity at the lowest MCV frequency if MCVs exist.
    if let Some((_, min_mcv_freq)) = stats.mcv.last() {
        selec = selec.min(*min_mcv_freq);
    }
    selec.clamp(MIN_SELEC, 1.0)
}

/// PostgreSQL `scalarineqsel` (`selfuncs.c`):
/// Combines exact MCV matches with linear interpolation over the equi-depth
/// histogram (`ineq_histogram_selectivity`).
fn scalarineqsel(val: &StatValue, op: BinaryOp, stats: &ColumnStats) -> f64 {
    let is_gt = matches!(op, BinaryOp::Gt | BinaryOp::GtEq);
    let is_eq = matches!(op, BinaryOp::LtEq | BinaryOp::GtEq);

    // 1. MCV contribution (`mcv_selectivity`).
    let mut mcv_selec = 0.0_f64;
    let mut sum_mcv = 0.0_f64;
    for (mcv_val, freq) in &stats.mcv {
        sum_mcv += *freq;
        let matches = match mcv_val.partial_cmp(val) {
            Some(Ordering::Less) => !is_gt,
            Some(Ordering::Greater) => is_gt,
            Some(Ordering::Equal) => is_eq,
            None => false,
        };
        if matches {
            mcv_selec += *freq;
        }
    }

    // 2. Histogram contribution (`ineq_histogram_selectivity`).
    let hist_selec = histogram_lt_selectivity(val, &stats.histogram_bounds).map_or(
        DEFAULT_INEQ_SEL,
        |lt_frac| if is_gt { 1.0 - lt_frac } else { lt_frac },
    );

    let non_mcv_frac = (1.0 - stats.null_frac - sum_mcv).max(0.0);
    (mcv_selec + hist_selec * non_mcv_frac).clamp(MIN_SELEC, 1.0)
}

/// Estimates `P(col < val)` from equi-depth histogram bounds using linear
/// interpolation inside the matching bucket, matching PostgreSQL's
/// `ineq_histogram_selectivity`.
fn histogram_lt_selectivity(val: &StatValue, bounds: &[StatValue]) -> Option<f64> {
    if bounds.len() < 2 {
        return None;
    }
    let n_buckets = (bounds.len() - 1) as f64;

    if val <= &bounds[0] {
        return Some(0.0);
    }
    if val >= &bounds[bounds.len() - 1] {
        return Some(1.0);
    }

    for i in 0..(bounds.len() - 1) {
        let lo = &bounds[i];
        let hi = &bounds[i + 1];
        if val >= lo && val <= hi {
            let bucket_frac = match (lo.to_scalar_f64(), hi.to_scalar_f64(), val.to_scalar_f64()) {
                (Some(l), Some(h), Some(v)) if (h - l).abs() > f64::EPSILON => {
                    ((v - l) / (h - l)).clamp(0.0, 1.0)
                }
                _ => 0.5,
            };
            return Some((i as f64 + bucket_frac) / n_buckets);
        }
    }
    Some(0.5)
}

/// PostgreSQL `eqjoinsel` (`selfuncs.c`):
/// Estimates join selectivity for `v1 = v2` using MCV inner-product matching
/// plus `1 / max(nd1, nd2)` for the non-MCV domain.
pub fn eqjoinsel(v1: &Var, v2: &Var, query: &Query, catalog: &Catalog) -> f64 {
    let s1 = lookup_var_stats(v1, query, catalog);
    let s2 = lookup_var_stats(v2, query, catalog);

    let (Some((t1, st1)), Some((t2, st2))) = (s1, s2) else {
        return DEFAULT_JOIN_SEL;
    };

    let mut match_prod_freq = 0.0_f64;
    let mut sum_mcv1 = 0.0_f64;
    let mut sum_mcv2 = 0.0_f64;

    for (_, f1) in &st1.mcv {
        sum_mcv1 += *f1;
    }
    for (_, f2) in &st2.mcv {
        sum_mcv2 += *f2;
    }

    let mut matched1 = 0usize;
    let mut matched2 = 0usize;
    for (val1, f1) in &st1.mcv {
        for (val2, f2) in &st2.mcv {
            if val1 == val2 {
                match_prod_freq += f1 * f2;
                matched1 += 1;
                matched2 += 1;
                break;
            }
        }
    }

    let nd1 = st1.effective_ndistinct(t1.reltuples.max(1.0));
    let nd2 = st2.effective_ndistinct(t2.reltuples.max(1.0));

    let unmatch_frac1 = (1.0 - st1.null_frac - sum_mcv1).max(0.0);
    let unmatch_frac2 = (1.0 - st2.null_frac - sum_mcv2).max(0.0);

    let rem_nd1 = (nd1 - matched1 as f64).max(1.0);
    let rem_nd2 = (nd2 - matched2 as f64).max(1.0);

    let unmatched_selec = (unmatch_frac1 * unmatch_frac2) / rem_nd1.max(rem_nd2);
    (match_prod_freq + unmatched_selec).clamp(MIN_SELEC, 1.0)
}

/// Estimates the number of distinct groups (`estimate_num_groups` in `selfuncs.c`)
/// for `GROUP BY` / `DISTINCT` over `input_rows`.
pub fn estimate_num_groups(
    group_exprs: &[BoundExpr],
    input_rows: f64,
    query: &Query,
    catalog: &Catalog,
) -> f64 {
    if group_exprs.is_empty() {
        return 1.0;
    }
    let mut prod = 1.0_f64;
    for expr in group_exprs {
        let nd = match expr {
            BoundExpr::Var(v) => lookup_var_stats(v, query, catalog)
                .map_or((input_rows * 0.1).max(1.0), |(t, st)| {
                    st.effective_ndistinct(t.reltuples.max(1.0))
                }),
            _ => (input_rows * 0.1).max(1.0),
        };
        prod *= nd.max(1.0);
    }
    // PostgreSQL caps estimated groups at input_rows (and adjusts by 1 / (1 + ...)).
    prod.clamp(1.0, input_rows.max(1.0))
}

fn lookup_var_stats<'a>(
    var: &Var,
    query: &Query,
    catalog: &'a Catalog,
) -> Option<(&'a TableMetadata, &'a ColumnStats)> {
    let rte = query.rtable.get((var.varno - 1) as usize)?;
    let table = catalog.table_by_oid(rte.relid)?;
    let stats = table.column_stats(var.varattno)?;
    Some((table, stats))
}

fn as_var_cmp_const(expr: &BoundExpr) -> Option<(&Var, BinaryOp, &Const)> {
    if let BoundExpr::BinaryOp {
        left, op, right, ..
    } = expr
    {
        if let (BoundExpr::Var(v), BoundExpr::Const(c)) = (left.as_ref(), right.as_ref()) {
            return Some((v, *op, c));
        }
    }
    None
}
