//! Phase 2: Parse Analysis / Binder (`src/backend/parser/analyze.c`,
//! `parse_relation.c`, `parse_expr.c`, `parse_clause.c`).
//!
//! Resolves table and column names against the [`Catalog`] (`Name -> Internal ID`),
//! expands wildcards (`*` / `t.*`), type-checks expressions, and constructs a
//! PostgreSQL [`Query`] tree.

pub mod query;

pub use query::{
    BoundExpr, Const, FromExpr, FromNode, JoinKind, Query, RangeTblEntry, Relids, RteIndex,
    SortSpec, TargetEntry, Var,
};

use crate::parser::{
    BinaryOp, OrderByItem, RawAggFunc, RawExpr, RawJoinType, RawLiteral, SelectItem, SelectStmt,
    TableRef, UnaryOp,
};
use catalog::{Catalog, DataType, StatValue, TableMetadata};
use std::fmt;

/// Errors produced during semantic analysis / binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// Table in `FROM` clause does not exist in the catalog.
    RelationNotFound(String),
    /// Duplicate table alias in the same `FROM` clause.
    DuplicateAlias(String),
    /// Column reference could not be resolved to any table in scope.
    ColumnNotFound(String),
    /// Unqualified column name matches more than one table in scope.
    AmbiguousColumn(String),
    /// Qualifier in `table.col` or `table.*` does not match any RTE alias.
    UnknownQualifier(String),
    /// Incompatible operand types in an expression.
    TypeMismatch(String),
    /// Non-boolean expression used in `WHERE`, `ON`, or `HAVING`.
    NonBooleanPredicate(String),
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RelationNotFound(r) => write!(f, "relation \"{r}\" does not exist"),
            Self::DuplicateAlias(a) => {
                write!(f, "table name \"{a}\" specified more than once")
            }
            Self::ColumnNotFound(c) => write!(f, "column \"{c}\" does not exist"),
            Self::AmbiguousColumn(c) => write!(f, "column reference \"{c}\" is ambiguous"),
            Self::UnknownQualifier(q) => {
                write!(f, "missing FROM-clause entry for table \"{q}\"")
            }
            Self::TypeMismatch(m) => write!(f, "type mismatch: {m}"),
            Self::NonBooleanPredicate(ctx) => {
                write!(f, "argument of {ctx} must be type boolean")
            }
        }
    }
}

impl std::error::Error for BindError {}

/// Transforms a raw [`SelectStmt`] into a bound [`Query`] using [`Catalog`],
/// mirroring PostgreSQL's `parse_analyze_fixedparams` -> `transformSelectStmt`.
pub fn analyze_select(stmt: &SelectStmt, catalog: &Catalog) -> Result<Query, BindError> {
    let mut binder = Binder {
        catalog,
        rtable: Vec::new(),
        has_aggs: false,
    };

    // 1. Bind FROM clause (`transformFromClause`) -> builds Range Table + JoinTree.
    let mut fromlist = Vec::with_capacity(stmt.from_clause.len());
    for tbl_ref in &stmt.from_clause {
        fromlist.push(binder.bind_table_ref(tbl_ref)?);
    }

    // 2. Bind WHERE clause (`transformWhereClause`).
    let quals = match &stmt.where_clause {
        Some(expr) => {
            let bound = binder.bind_expr(expr, &[])?;
            ensure_boolean(&bound, "WHERE")?;
            Some(bound)
        }
        None => None,
    };

    // 3. Bind SELECT target list (`transformTargetList`), expanding `*` and `t.*`.
    let target_list = binder.bind_target_list(&stmt.target_list)?;

    // 4. Bind GROUP BY (`transformGroupClause`), allowing output aliases.
    let mut group_clause = Vec::with_capacity(stmt.group_by.len());
    for g in &stmt.group_by {
        group_clause.push(binder.bind_expr(g, &target_list)?);
    }

    // 5. Bind HAVING (`transformWhereClause` for HAVING).
    let having_qual = match &stmt.having {
        Some(expr) => {
            let bound = binder.bind_expr(expr, &target_list)?;
            ensure_boolean(&bound, "HAVING")?;
            Some(bound)
        }
        None => None,
    };

    // 6. Bind ORDER BY (`transformSortClause`), allowing output aliases.
    let mut sort_clause = Vec::with_capacity(stmt.order_by.len());
    for item in &stmt.order_by {
        sort_clause.push(binder.bind_order_by(item, &target_list)?);
    }

    Ok(Query {
        rtable: binder.rtable,
        jointree: FromExpr { fromlist, quals },
        target_list,
        group_clause,
        having_qual,
        sort_clause,
        distinct: stmt.distinct,
        has_aggs: binder.has_aggs,
        limit_count: stmt.limit,
        limit_offset: stmt.offset,
    })
}

struct Binder<'a> {
    catalog: &'a Catalog,
    rtable: Vec<RangeTblEntry>,
    has_aggs: bool,
}

impl<'a> Binder<'a> {
    fn bind_table_ref(&mut self, tbl_ref: &TableRef) -> Result<FromNode, BindError> {
        match tbl_ref {
            TableRef::Relation { name, alias } => {
                let table = self
                    .catalog
                    .table_by_name(name)
                    .ok_or_else(|| BindError::RelationNotFound(name.clone()))?;
                let eff_alias = alias.clone().unwrap_or_else(|| table.name.clone());
                if self
                    .rtable
                    .iter()
                    .any(|r| r.alias.eq_ignore_ascii_case(&eff_alias))
                {
                    return Err(BindError::DuplicateAlias(eff_alias));
                }
                let rtindex = (self.rtable.len() + 1) as RteIndex;
                self.rtable.push(RangeTblEntry {
                    rtindex,
                    relid: table.oid,
                    relname: table.name.clone(),
                    alias: eff_alias,
                });
                Ok(FromNode::RangeTblRef(rtindex))
            }
            TableRef::Join {
                left,
                right,
                join_type,
                on,
            } => {
                let left_node = self.bind_table_ref(left)?;
                let right_node = self.bind_table_ref(right)?;
                let quals = match on {
                    Some(expr) => {
                        let bound = self.bind_expr(expr, &[])?;
                        ensure_boolean(&bound, "JOIN/ON")?;
                        Some(bound)
                    }
                    None => None,
                };
                let kind = match join_type {
                    RawJoinType::Inner | RawJoinType::Cross => JoinKind::Inner,
                    RawJoinType::Left => JoinKind::Left,
                    RawJoinType::Right => JoinKind::Right,
                    RawJoinType::Full => JoinKind::Full,
                };
                Ok(FromNode::JoinExpr {
                    join_type: kind,
                    left: Box::new(left_node),
                    right: Box::new(right_node),
                    quals,
                })
            }
        }
    }

    fn bind_target_list(&mut self, items: &[SelectItem]) -> Result<Vec<TargetEntry>, BindError> {
        let mut out = Vec::new();
        for item in items {
            match item {
                SelectItem::Wildcard => {
                    for rte in &self.rtable {
                        let table = self.table_for_rte(rte);
                        for col in &table.columns {
                            let resno = (out.len() + 1) as u16;
                            out.push(TargetEntry {
                                resno,
                                expr: BoundExpr::Var(Var {
                                    varno: rte.rtindex,
                                    varattno: col.attnum,
                                    vartype: col.data_type,
                                    varname: format!("{}.{}", rte.alias, col.name),
                                }),
                                resname: col.name.clone(),
                            });
                        }
                    }
                }
                SelectItem::QualifiedWildcard(qual) => {
                    let rte = self
                        .rtable
                        .iter()
                        .find(|r| r.alias.eq_ignore_ascii_case(qual))
                        .ok_or_else(|| BindError::UnknownQualifier(qual.clone()))?;
                    let table = self.table_for_rte(rte);
                    for col in &table.columns {
                        let resno = (out.len() + 1) as u16;
                        out.push(TargetEntry {
                            resno,
                            expr: BoundExpr::Var(Var {
                                varno: rte.rtindex,
                                varattno: col.attnum,
                                vartype: col.data_type,
                                varname: format!("{}.{}", rte.alias, col.name),
                            }),
                            resname: col.name.clone(),
                        });
                    }
                }
                SelectItem::Expr { expr, alias } => {
                    let bound = self.bind_expr(expr, &[])?;
                    let resno = (out.len() + 1) as u16;
                    let resname = alias
                        .clone()
                        .unwrap_or_else(|| default_column_name(&bound, resno));
                    out.push(TargetEntry {
                        resno,
                        expr: bound,
                        resname,
                    });
                }
            }
        }
        Ok(out)
    }

    fn bind_order_by(
        &mut self,
        item: &OrderByItem,
        target_list: &[TargetEntry],
    ) -> Result<SortSpec, BindError> {
        let expr = self.bind_expr(&item.expr, target_list)?;
        // PostgreSQL default: ASC -> NULLS LAST, DESC -> NULLS FIRST.
        let nulls_first = item.nulls_first.unwrap_or(!item.asc);
        Ok(SortSpec {
            expr,
            asc: item.asc,
            nulls_first,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn bind_expr(
        &mut self,
        raw: &RawExpr,
        output_aliases: &[TargetEntry],
    ) -> Result<BoundExpr, BindError> {
        match raw {
            RawExpr::ColumnRef { table, column } => {
                self.resolve_column(table.as_deref(), column, output_aliases)
            }
            RawExpr::Literal(lit) => Ok(BoundExpr::Const(bind_literal(lit))),
            RawExpr::UnaryOp { op, expr } => {
                let inner = self.bind_expr(expr, output_aliases)?;
                let result_type = match op {
                    UnaryOp::Not => {
                        ensure_boolean(&inner, "NOT")?;
                        DataType::Bool
                    }
                    UnaryOp::Neg => {
                        if !inner.data_type().is_numeric() {
                            return Err(BindError::TypeMismatch(format!(
                                "cannot negate non-numeric type {}",
                                inner.data_type()
                            )));
                        }
                        inner.data_type()
                    }
                };
                Ok(BoundExpr::UnaryOp {
                    op: *op,
                    expr: Box::new(inner),
                    result_type,
                })
            }
            RawExpr::BinaryOp { left, op, right } => {
                let l = self.bind_expr(left, output_aliases)?;
                let r = self.bind_expr(right, output_aliases)?;
                let result_type = infer_binary_type(*op, l.data_type(), r.data_type())?;
                Ok(BoundExpr::BinaryOp {
                    left: Box::new(l),
                    op: *op,
                    right: Box::new(r),
                    result_type,
                })
            }
            RawExpr::IsNull { expr, negated } => {
                let inner = self.bind_expr(expr, output_aliases)?;
                Ok(BoundExpr::IsNull {
                    expr: Box::new(inner),
                    negated: *negated,
                })
            }
            RawExpr::InList {
                expr,
                list,
                negated,
            } => {
                let lhs = self.bind_expr(expr, output_aliases)?;
                let mut bound_list = Vec::with_capacity(list.len());
                for item in list {
                    let b = self.bind_expr(item, output_aliases)?;
                    if lhs.data_type().common_type(b.data_type()).is_none() {
                        return Err(BindError::TypeMismatch(format!(
                            "IN list element type {} incompatible with {}",
                            b.data_type(),
                            lhs.data_type()
                        )));
                    }
                    bound_list.push(b);
                }
                Ok(BoundExpr::InList {
                    expr: Box::new(lhs),
                    list: bound_list,
                    negated: *negated,
                })
            }
            RawExpr::Between {
                expr,
                low,
                high,
                negated,
            } => {
                // Desugar `x BETWEEN a AND b` -> `(x >= a) AND (x <= b)`
                // and `x NOT BETWEEN a AND b` -> `(x < a) OR (x > b)`.
                let x = self.bind_expr(expr, output_aliases)?;
                let lo = self.bind_expr(low, output_aliases)?;
                let hi = self.bind_expr(high, output_aliases)?;
                let (op1, op2, comb) = if *negated {
                    (BinaryOp::Lt, BinaryOp::Gt, BinaryOp::Or)
                } else {
                    (BinaryOp::GtEq, BinaryOp::LtEq, BinaryOp::And)
                };
                infer_binary_type(op1, x.data_type(), lo.data_type())?;
                infer_binary_type(op2, x.data_type(), hi.data_type())?;
                let c1 = BoundExpr::BinaryOp {
                    left: Box::new(x.clone()),
                    op: op1,
                    right: Box::new(lo),
                    result_type: DataType::Bool,
                };
                let c2 = BoundExpr::BinaryOp {
                    left: Box::new(x),
                    op: op2,
                    right: Box::new(hi),
                    result_type: DataType::Bool,
                };
                Ok(BoundExpr::BinaryOp {
                    left: Box::new(c1),
                    op: comb,
                    right: Box::new(c2),
                    result_type: DataType::Bool,
                })
            }
            RawExpr::Aggregate {
                func,
                arg,
                distinct,
            } => {
                self.has_aggs = true;
                let bound_arg = match arg {
                    Some(a) => Some(Box::new(self.bind_expr(a, &[])?)),
                    None => None,
                };
                let result_type = infer_agg_type(*func, bound_arg.as_deref())?;
                Ok(BoundExpr::Aggregate {
                    func: *func,
                    arg: bound_arg,
                    distinct: *distinct,
                    result_type,
                })
            }
        }
    }

    fn resolve_column(
        &self,
        qualifier: Option<&str>,
        col_name: &str,
        output_aliases: &[TargetEntry],
    ) -> Result<BoundExpr, BindError> {
        if let Some(qual) = qualifier {
            let rte = self
                .rtable
                .iter()
                .find(|r| r.alias.eq_ignore_ascii_case(qual))
                .ok_or_else(|| BindError::UnknownQualifier(qual.to_string()))?;
            let table = self.table_for_rte(rte);
            let col = table
                .column_by_name(col_name)
                .ok_or_else(|| BindError::ColumnNotFound(format!("{qual}.{col_name}")))?;
            return Ok(BoundExpr::Var(Var {
                varno: rte.rtindex,
                varattno: col.attnum,
                vartype: col.data_type,
                varname: format!("{}.{}", rte.alias, col.name),
            }));
        }

        // Unqualified lookup across all RTEs in scope.
        let mut matches = Vec::new();
        for rte in &self.rtable {
            let table = self.table_for_rte(rte);
            if let Some(col) = table.column_by_name(col_name) {
                matches.push(Var {
                    varno: rte.rtindex,
                    varattno: col.attnum,
                    vartype: col.data_type,
                    varname: format!("{}.{}", rte.alias, col.name),
                });
            }
        }

        match matches.len() {
            1 => Ok(BoundExpr::Var(matches.into_iter().next().unwrap())),
            n if n > 1 => Err(BindError::AmbiguousColumn(col_name.to_string())),
            _ => {
                // Fallback to SELECT output alias (valid in GROUP BY / ORDER BY in PostgreSQL).
                if let Some(te) = output_aliases
                    .iter()
                    .find(|te| te.resname.eq_ignore_ascii_case(col_name))
                {
                    return Ok(te.expr.clone());
                }
                Err(BindError::ColumnNotFound(col_name.to_string()))
            }
        }
    }

    fn table_for_rte(&self, rte: &RangeTblEntry) -> &'a TableMetadata {
        self.catalog
            .table_by_oid(rte.relid)
            .expect("RTE relid validated in catalog")
    }
}

fn bind_literal(lit: &RawLiteral) -> Const {
    match lit {
        RawLiteral::Null => Const {
            value: None,
            data_type: DataType::Unknown,
        },
        RawLiteral::Bool(b) => Const {
            value: Some(StatValue::Bool(*b)),
            data_type: DataType::Bool,
        },
        RawLiteral::Int(v) => Const {
            value: Some(StatValue::Int(*v)),
            data_type: if i32::try_from(*v).is_ok() {
                DataType::Int4
            } else {
                DataType::Int8
            },
        },
        RawLiteral::Float(v) => Const {
            value: Some(StatValue::Float(*v)),
            data_type: DataType::Float8,
        },
        RawLiteral::String(s) => Const {
            value: Some(StatValue::Text(s.clone())),
            data_type: DataType::Text,
        },
    }
}

fn ensure_boolean(expr: &BoundExpr, context: &str) -> Result<(), BindError> {
    if matches!(expr.data_type(), DataType::Bool | DataType::Unknown) {
        Ok(())
    } else {
        Err(BindError::NonBooleanPredicate(context.to_string()))
    }
}

fn infer_binary_type(op: BinaryOp, lhs: DataType, rhs: DataType) -> Result<DataType, BindError> {
    match op {
        BinaryOp::And | BinaryOp::Or => {
            if !matches!(lhs, DataType::Bool | DataType::Unknown)
                || !matches!(rhs, DataType::Bool | DataType::Unknown)
            {
                return Err(BindError::TypeMismatch(format!(
                    "{op} requires boolean operands, got {lhs} and {rhs}"
                )));
            }
            Ok(DataType::Bool)
        }
        op if op.is_comparison() => {
            if lhs.common_type(rhs).is_none() {
                return Err(BindError::TypeMismatch(format!(
                    "cannot compare {lhs} {op} {rhs}"
                )));
            }
            Ok(DataType::Bool)
        }
        op if op.is_arithmetic() => {
            let common = lhs.common_type(rhs).ok_or_else(|| {
                BindError::TypeMismatch(format!("cannot apply {op} to {lhs} and {rhs}"))
            })?;
            if !common.is_numeric() {
                return Err(BindError::TypeMismatch(format!(
                    "arithmetic operator {op} requires numeric types, got {common}"
                )));
            }
            Ok(common)
        }
        _ => unreachable!(),
    }
}

fn infer_agg_type(func: RawAggFunc, arg: Option<&BoundExpr>) -> Result<DataType, BindError> {
    match func {
        RawAggFunc::Count => Ok(DataType::Int8),
        RawAggFunc::Sum => {
            let dt = arg
                .ok_or_else(|| BindError::TypeMismatch("SUM requires an argument".to_string()))?
                .data_type();
            if !dt.is_numeric() {
                return Err(BindError::TypeMismatch(format!(
                    "SUM requires numeric input, got {dt}"
                )));
            }
            Ok(match dt {
                DataType::Int4 | DataType::Int8 => DataType::Int8,
                _ => DataType::Float8,
            })
        }
        RawAggFunc::Avg => {
            let dt = arg
                .ok_or_else(|| BindError::TypeMismatch("AVG requires an argument".to_string()))?
                .data_type();
            if !dt.is_numeric() {
                return Err(BindError::TypeMismatch(format!(
                    "AVG requires numeric input, got {dt}"
                )));
            }
            Ok(DataType::Float8)
        }
        RawAggFunc::Min | RawAggFunc::Max => {
            let dt = arg
                .ok_or_else(|| BindError::TypeMismatch(format!("{func} requires an argument")))?
                .data_type();
            Ok(dt)
        }
    }
}

fn default_column_name(expr: &BoundExpr, resno: u16) -> String {
    match expr {
        BoundExpr::Var(v) => v
            .varname
            .rsplit('.')
            .next()
            .unwrap_or(&v.varname)
            .to_string(),
        BoundExpr::Aggregate { func, .. } => func.to_string(),
        _ => format!("?column?{resno}"),
    }
}
