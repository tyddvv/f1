//! Phase 3: Query Rewriter & Planner Preprocessing
//! (`src/backend/rewrite/rewriteHandler.c`, `src/backend/optimizer/util/clauses.c`,
//! `src/backend/optimizer/prep/prepqual.c`).
//!
//! Performs:
//! 1. **View expansion** (`fireRIRrules`): expands simple `SELECT` views from
//!    the catalog into the referencing query.
//! 2. **Constant folding & boolean simplification** (`eval_const_expressions`).
//! 3. **Predicate canonicalization** (`canonicalize_qual`): pushes `NOT` down
//!    via De Morgan's laws / operator negation and normalizes `Const <op> Var`
//!    to `Var <commuted_op> Const`.
//! 4. **Outer-join normalization**: converts `A RIGHT JOIN B` into `B LEFT JOIN A`.

use crate::analyzer::{BoundExpr, Const, FromNode, JoinKind, Query};
use crate::parser::{parse_sql, BinaryOp, RawExpr, RawStmt, SelectStmt, TableRef, UnaryOp};
use catalog::{Catalog, DataType, StatValue};
use std::cmp::Ordering;

/// Expands simple single-table views referenced in `FROM` (`pg_rewrite` `_RETURN`
/// rule expansion in `rewriteHandler.c`).
pub fn expand_views(stmt: &SelectStmt, catalog: &Catalog) -> SelectStmt {
    let mut out = stmt.clone();
    let mut extra_where = Vec::new();
    out.from_clause = stmt
        .from_clause
        .iter()
        .map(|tr| expand_table_ref(tr, catalog, &mut extra_where))
        .collect();

    for cond in extra_where {
        out.where_clause = Some(match out.where_clause.take() {
            None => cond,
            Some(existing) => RawExpr::BinaryOp {
                left: Box::new(existing),
                op: BinaryOp::And,
                right: Box::new(cond),
            },
        });
    }
    out
}

fn expand_table_ref(tr: &TableRef, catalog: &Catalog, extra_where: &mut Vec<RawExpr>) -> TableRef {
    match tr {
        TableRef::Relation { name, alias } => {
            if let Some(view) = catalog.view_by_name(name) {
                if let Ok(RawStmt::Select(view_stmt)) = parse_sql(&view.definition_sql) {
                    if view_stmt.from_clause.len() == 1 {
                        if let TableRef::Relation {
                            name: base_name,
                            alias: _,
                        } = &view_stmt.from_clause[0]
                        {
                            let eff_alias = alias.clone().unwrap_or_else(|| view.name.clone());
                            if let Some(view_where) = view_stmt.where_clause {
                                extra_where.push(requalify_raw_expr(view_where, &eff_alias));
                            }
                            return TableRef::Relation {
                                name: base_name.clone(),
                                alias: Some(eff_alias),
                            };
                        }
                    }
                }
            }
            tr.clone()
        }
        TableRef::Join {
            left,
            right,
            join_type,
            on,
        } => TableRef::Join {
            left: Box::new(expand_table_ref(left, catalog, extra_where)),
            right: Box::new(expand_table_ref(right, catalog, extra_where)),
            join_type: *join_type,
            on: on.clone(),
        },
    }
}

fn requalify_raw_expr(expr: RawExpr, alias: &str) -> RawExpr {
    match expr {
        RawExpr::ColumnRef { column, .. } => RawExpr::ColumnRef {
            table: Some(alias.to_string()),
            column,
        },
        RawExpr::UnaryOp { op, expr } => RawExpr::UnaryOp {
            op,
            expr: Box::new(requalify_raw_expr(*expr, alias)),
        },
        RawExpr::BinaryOp { left, op, right } => RawExpr::BinaryOp {
            left: Box::new(requalify_raw_expr(*left, alias)),
            op,
            right: Box::new(requalify_raw_expr(*right, alias)),
        },
        RawExpr::IsNull { expr, negated } => RawExpr::IsNull {
            expr: Box::new(requalify_raw_expr(*expr, alias)),
            negated,
        },
        RawExpr::InList {
            expr,
            list,
            negated,
        } => RawExpr::InList {
            expr: Box::new(requalify_raw_expr(*expr, alias)),
            list: list
                .into_iter()
                .map(|e| requalify_raw_expr(e, alias))
                .collect(),
            negated,
        },
        RawExpr::Between {
            expr,
            low,
            high,
            negated,
        } => RawExpr::Between {
            expr: Box::new(requalify_raw_expr(*expr, alias)),
            low: Box::new(requalify_raw_expr(*low, alias)),
            high: Box::new(requalify_raw_expr(*high, alias)),
            negated,
        },
        other => other,
    }
}

/// Applies PostgreSQL-style logical rewrites & expression preprocessing to a
/// bound [`Query`]:
/// - Constant folding (`eval_const_expressions`)
/// - Boolean simplification & De Morgan negation pushdown (`canonicalize_qual`)
/// - Operand canonicalization (`Const <op> Var` -> `Var <commuted_op> Const`)
/// - `RIGHT JOIN` -> commuted `LEFT JOIN` normalization
pub fn rewrite_query(mut query: Query) -> Query {
    query.jointree.fromlist = query
        .jointree
        .fromlist
        .into_iter()
        .map(rewrite_from_node)
        .collect();
    query.jointree.quals = query.jointree.quals.map(simplify_expr);
    for te in &mut query.target_list {
        te.expr = simplify_expr(te.expr.clone());
    }
    query.having_qual = query.having_qual.map(simplify_expr);
    for g in &mut query.group_clause {
        *g = simplify_expr(g.clone());
    }
    for s in &mut query.sort_clause {
        s.expr = simplify_expr(s.expr.clone());
    }
    query
}

fn rewrite_from_node(node: FromNode) -> FromNode {
    match node {
        FromNode::RangeTblRef(rt) => FromNode::RangeTblRef(rt),
        FromNode::JoinExpr {
            join_type,
            left,
            right,
            quals,
        } => {
            let l = rewrite_from_node(*left);
            let r = rewrite_from_node(*right);
            let q = quals.map(simplify_expr);
            if join_type == JoinKind::Right {
                // Normalize `A RIGHT JOIN B` -> `B LEFT JOIN A`.
                FromNode::JoinExpr {
                    join_type: JoinKind::Left,
                    left: Box::new(r),
                    right: Box::new(l),
                    quals: q,
                }
            } else {
                FromNode::JoinExpr {
                    join_type,
                    left: Box::new(l),
                    right: Box::new(r),
                    quals: q,
                }
            }
        }
    }
}

/// Simplifies, constant-folds, and canonicalizes a [`BoundExpr`].
pub fn simplify_expr(expr: BoundExpr) -> BoundExpr {
    match expr {
        BoundExpr::UnaryOp {
            op: UnaryOp::Not,
            expr,
            ..
        } => {
            let inner = simplify_expr(*expr);
            negate_expr(inner)
        }
        BoundExpr::UnaryOp {
            op: UnaryOp::Neg,
            expr,
            result_type,
        } => {
            let inner = simplify_expr(*expr);
            if let BoundExpr::Const(Const {
                value: Some(v),
                data_type,
            }) = &inner
            {
                let folded = match v {
                    StatValue::Int(i) => Some(StatValue::Int(-i)),
                    StatValue::Float(f) => Some(StatValue::Float(-f)),
                    _ => None,
                };
                if let Some(val) = folded {
                    return BoundExpr::Const(Const {
                        value: Some(val),
                        data_type: *data_type,
                    });
                }
            }
            BoundExpr::UnaryOp {
                op: UnaryOp::Neg,
                expr: Box::new(inner),
                result_type,
            }
        }
        BoundExpr::BinaryOp {
            left,
            op,
            right,
            result_type,
        } => {
            let l = simplify_expr(*left);
            let r = simplify_expr(*right);
            simplify_binary(l, op, r, result_type)
        }
        BoundExpr::IsNull { expr, negated } => {
            let inner = simplify_expr(*expr);
            if let BoundExpr::Const(c) = &inner {
                let is_null = c.value.is_none();
                return bool_const(if negated { !is_null } else { is_null });
            }
            BoundExpr::IsNull {
                expr: Box::new(inner),
                negated,
            }
        }
        BoundExpr::InList {
            expr,
            list,
            negated,
        } => {
            let lhs = simplify_expr(*expr);
            let list: Vec<BoundExpr> = list.into_iter().map(simplify_expr).collect();
            if list.len() == 1 {
                let op = if negated {
                    BinaryOp::NotEq
                } else {
                    BinaryOp::Eq
                };
                return simplify_binary(lhs, op, list.into_iter().next().unwrap(), DataType::Bool);
            }
            BoundExpr::InList {
                expr: Box::new(lhs),
                list,
                negated,
            }
        }
        BoundExpr::Aggregate {
            func,
            arg,
            distinct,
            result_type,
        } => BoundExpr::Aggregate {
            func,
            arg: arg.map(|a| Box::new(simplify_expr(*a))),
            distinct,
            result_type,
        },
        other => other,
    }
}

fn negate_expr(expr: BoundExpr) -> BoundExpr {
    match expr {
        BoundExpr::Const(Const {
            value: Some(StatValue::Bool(b)),
            ..
        }) => bool_const(!b),
        BoundExpr::UnaryOp {
            op: UnaryOp::Not,
            expr,
            ..
        } => *expr,
        BoundExpr::IsNull { expr, negated } => BoundExpr::IsNull {
            expr,
            negated: !negated,
        },
        BoundExpr::BinaryOp {
            left,
            op,
            right,
            result_type,
        } => match op {
            BinaryOp::And => BoundExpr::BinaryOp {
                left: Box::new(negate_expr(*left)),
                op: BinaryOp::Or,
                right: Box::new(negate_expr(*right)),
                result_type: DataType::Bool,
            },
            BinaryOp::Or => BoundExpr::BinaryOp {
                left: Box::new(negate_expr(*left)),
                op: BinaryOp::And,
                right: Box::new(negate_expr(*right)),
                result_type: DataType::Bool,
            },
            cmp if cmp.negate().is_some() => BoundExpr::BinaryOp {
                left,
                op: cmp.negate().unwrap(),
                right,
                result_type: DataType::Bool,
            },
            _ => BoundExpr::UnaryOp {
                op: UnaryOp::Not,
                expr: Box::new(BoundExpr::BinaryOp {
                    left,
                    op,
                    right,
                    result_type,
                }),
                result_type: DataType::Bool,
            },
        },
        other => BoundExpr::UnaryOp {
            op: UnaryOp::Not,
            expr: Box::new(other),
            result_type: DataType::Bool,
        },
    }
}

fn simplify_binary(
    left: BoundExpr,
    op: BinaryOp,
    right: BoundExpr,
    result_type: DataType,
) -> BoundExpr {
    // Boolean algebraic identities.
    if op == BinaryOp::And {
        if is_bool_const(&left, true) {
            return right;
        }
        if is_bool_const(&right, true) {
            return left;
        }
        if is_bool_const(&left, false) || is_bool_const(&right, false) {
            return bool_const(false);
        }
    } else if op == BinaryOp::Or {
        if is_bool_const(&left, false) {
            return right;
        }
        if is_bool_const(&right, false) {
            return left;
        }
        if is_bool_const(&left, true) || is_bool_const(&right, true) {
            return bool_const(true);
        }
    }

    // Constant folding for two constant operands.
    if let (BoundExpr::Const(lc), BoundExpr::Const(rc)) = (&left, &right) {
        if let Some(folded) = eval_const_binary(lc, op, rc, result_type) {
            return BoundExpr::Const(folded);
        }
    }

    // Canonicalize `Const <cmp> Var` -> `Var <commuted_cmp> Const`.
    if op.is_comparison()
        && matches!(left, BoundExpr::Const(_))
        && matches!(right, BoundExpr::Var(_))
    {
        if let Some(commuted) = op.commute() {
            return BoundExpr::BinaryOp {
                left: Box::new(right),
                op: commuted,
                right: Box::new(left),
                result_type,
            };
        }
    }

    BoundExpr::BinaryOp {
        left: Box::new(left),
        op,
        right: Box::new(right),
        result_type,
    }
}

fn eval_const_binary(lc: &Const, op: BinaryOp, rc: &Const, result_type: DataType) -> Option<Const> {
    let (Some(lv), Some(rv)) = (&lc.value, &rc.value) else {
        return None;
    };

    if op.is_comparison() {
        let ord = lv.partial_cmp(rv)?;
        let res = match op {
            BinaryOp::Eq => ord == Ordering::Equal,
            BinaryOp::NotEq => ord != Ordering::Equal,
            BinaryOp::Lt => ord == Ordering::Less,
            BinaryOp::LtEq => ord != Ordering::Greater,
            BinaryOp::Gt => ord == Ordering::Greater,
            BinaryOp::GtEq => ord != Ordering::Less,
            _ => return None,
        };
        return Some(Const {
            value: Some(StatValue::Bool(res)),
            data_type: DataType::Bool,
        });
    }

    match (lv, rv) {
        (StatValue::Int(a), StatValue::Int(b)) => {
            let v = match op {
                BinaryOp::Add => a.checked_add(*b)?,
                BinaryOp::Sub => a.checked_sub(*b)?,
                BinaryOp::Mul => a.checked_mul(*b)?,
                BinaryOp::Div => a.checked_div(*b)?,
                _ => return None,
            };
            Some(Const {
                value: Some(StatValue::Int(v)),
                data_type: result_type,
            })
        }
        (StatValue::Float(a), StatValue::Float(b)) => {
            let v = eval_float_arith(*a, op, *b)?;
            Some(Const {
                value: Some(StatValue::Float(v)),
                data_type: DataType::Float8,
            })
        }
        (StatValue::Int(a), StatValue::Float(b)) => {
            let v = eval_float_arith(*a as f64, op, *b)?;
            Some(Const {
                value: Some(StatValue::Float(v)),
                data_type: DataType::Float8,
            })
        }
        (StatValue::Float(a), StatValue::Int(b)) => {
            let v = eval_float_arith(*a, op, *b as f64)?;
            Some(Const {
                value: Some(StatValue::Float(v)),
                data_type: DataType::Float8,
            })
        }
        _ => None,
    }
}

fn eval_float_arith(a: f64, op: BinaryOp, b: f64) -> Option<f64> {
    match op {
        BinaryOp::Add => Some(a + b),
        BinaryOp::Sub => Some(a - b),
        BinaryOp::Mul => Some(a * b),
        BinaryOp::Div if b != 0.0 => Some(a / b),
        _ => None,
    }
}

fn bool_const(b: bool) -> BoundExpr {
    BoundExpr::Const(Const {
        value: Some(StatValue::Bool(b)),
        data_type: DataType::Bool,
    })
}

fn is_bool_const(expr: &BoundExpr, expected: bool) -> bool {
    matches!(
        expr,
        BoundExpr::Const(Const {
            value: Some(StatValue::Bool(b)),
            ..
        }) if *b == expected
    )
}
