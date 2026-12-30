//! Bound Query Tree representation mirroring PostgreSQL's `Query`,
//! `RangeTblEntry`, `Var`, `TargetEntry`, and `FromExpr`
//! (`src/include/nodes/parsenodes.h`, `primnodes.h`).

use crate::parser::{BinaryOp, RawAggFunc, UnaryOp};
use catalog::{AttrNumber, DataType, Oid, StatValue};
use std::fmt;

/// 1-based index into [`Query::rtable`] (`Index` / `varno` in PostgreSQL).
pub type RteIndex = u16;

/// Compact bitset of 1-based [`RteIndex`] values, mirroring PostgreSQL's
/// `Relids` (`Bitmapset *`). Supports up to 64 relations per query block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Relids(u64);

impl Relids {
    /// Empty relation set.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Singleton relation set containing `varno` (1-based).
    pub const fn singleton(varno: RteIndex) -> Self {
        debug_assert!(varno >= 1 && varno <= 64);
        Self(1u64 << (varno - 1))
    }

    /// Returns `true` if the set is empty.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Number of relations in the set.
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Returns `true` if `varno` (1-based) is in the set.
    pub const fn contains(self, varno: RteIndex) -> bool {
        if varno == 0 || varno > 64 {
            return false;
        }
        (self.0 & (1u64 << (varno - 1))) != 0
    }

    /// Set union (`bms_union`).
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Set intersection (`bms_intersect`).
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Set difference `self \ other` (`bms_difference`).
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Returns `true` if `self` is a subset of `other` (`bms_is_subset`).
    pub const fn is_subset(self, other: Self) -> bool {
        (self.0 & !other.0) == 0
    }

    /// Returns `true` if `self` and `other` share at least one relation (`bms_overlap`).
    pub const fn overlaps(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns the raw bitmask.
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Iterates over all 1-based [`RteIndex`] members in ascending order.
    pub fn iter(self) -> impl Iterator<Item = RteIndex> {
        let mut bits = self.0;
        std::iter::from_fn(move || {
            if bits == 0 {
                None
            } else {
                let tz = bits.trailing_zeros() as u16;
                bits &= bits - 1;
                Some(tz + 1)
            }
        })
    }
}

/// Range Table Entry (`RangeTblEntry` in `parsenodes.h`).
///
/// Maps a query-local 1-based `rtindex` (`varno`) to an internal catalog
/// relation `Oid`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeTblEntry {
    /// 1-based index in [`Query::rtable`].
    pub rtindex: RteIndex,
    /// Catalog relation OID (`relid`).
    pub relid: Oid,
    /// Physical table name in `pg_class`.
    pub relname: String,
    /// Effective alias visible inside this query (defaults to `relname`).
    pub alias: String,
}

/// Bound column reference (`Var` in `primnodes.h`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Var {
    /// 1-based index into [`Query::rtable`].
    pub varno: RteIndex,
    /// 1-based attribute number (`pg_attribute.attnum`).
    pub varattno: AttrNumber,
    /// Resolved column data type.
    pub vartype: DataType,
    /// Display name (`alias.column`) for `EXPLAIN` output.
    pub varname: String,
}

impl fmt::Display for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.varname)
    }
}

/// Bound constant datum (`Const` in `primnodes.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct Const {
    /// Constant value (`None` represents SQL `NULL`).
    pub value: Option<StatValue>,
    /// Resolved SQL data type.
    pub data_type: DataType,
}

impl fmt::Display for Const {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.value {
            None => write!(f, "NULL"),
            Some(v) => write!(f, "{v}"),
        }
    }
}

/// Bound, type-checked scalar expression.
#[derive(Debug, Clone, PartialEq)]
pub enum BoundExpr {
    /// Resolved column variable (`Var`).
    Var(Var),
    /// Constant datum (`Const`).
    Const(Const),
    /// Unary operator (`NOT`, `-`).
    UnaryOp {
        /// Operator kind.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<BoundExpr>,
        /// Resolved result type.
        result_type: DataType,
    },
    /// Binary operator (`OpExpr` / `BoolExpr`).
    BinaryOp {
        /// Left operand.
        left: Box<BoundExpr>,
        /// Operator kind.
        op: BinaryOp,
        /// Right operand.
        right: Box<BoundExpr>,
        /// Resolved result type.
        result_type: DataType,
    },
    /// `expr IS [NOT] NULL` (`NullTest`).
    IsNull {
        /// Tested expression.
        expr: Box<BoundExpr>,
        /// `true` for `IS NOT NULL`.
        negated: bool,
    },
    /// `expr [NOT] IN (e1, e2, ...)` (`ScalarArrayOpExpr`).
    InList {
        /// Tested expression.
        expr: Box<BoundExpr>,
        /// Candidate expressions.
        list: Vec<BoundExpr>,
        /// `true` for `NOT IN`.
        negated: bool,
    },
    /// Aggregate call (`Aggref`).
    Aggregate {
        /// Aggregate function kind.
        func: RawAggFunc,
        /// Argument expression (`None` for `COUNT(*)`).
        arg: Option<Box<BoundExpr>>,
        /// Whether `DISTINCT` was specified.
        distinct: bool,
        /// Resolved result type.
        result_type: DataType,
    },
}

impl BoundExpr {
    /// Returns the resolved [`DataType`] of this expression.
    pub fn data_type(&self) -> DataType {
        match self {
            Self::Var(v) => v.vartype,
            Self::Const(c) => c.data_type,
            Self::UnaryOp { result_type, .. }
            | Self::BinaryOp { result_type, .. }
            | Self::Aggregate { result_type, .. } => *result_type,
            Self::IsNull { .. } | Self::InList { .. } => DataType::Bool,
        }
    }

    /// Returns the [`Relids`] set of all base relations referenced by [`Var`]s
    /// inside this expression (`pull_varnos` in `var.c`).
    pub fn referenced_relids(&self) -> Relids {
        match self {
            Self::Var(v) => Relids::singleton(v.varno),
            Self::Const(_) => Relids::empty(),
            Self::UnaryOp { expr, .. } | Self::IsNull { expr, .. } => expr.referenced_relids(),
            Self::BinaryOp { left, right, .. } => {
                left.referenced_relids().union(right.referenced_relids())
            }
            Self::InList { expr, list, .. } => {
                let mut r = expr.referenced_relids();
                for item in list {
                    r = r.union(item.referenced_relids());
                }
                r
            }
            Self::Aggregate { arg, .. } => arg
                .as_ref()
                .map_or(Relids::empty(), |a| a.referenced_relids()),
        }
    }

    /// Collects all [`Var`] nodes referenced inside this expression (`pull_var_clause`).
    pub fn referenced_vars(&self) -> Vec<Var> {
        let mut out = Vec::new();
        self.collect_vars(&mut out);
        out
    }

    fn collect_vars(&self, out: &mut Vec<Var>) {
        match self {
            Self::Var(v) => out.push(v.clone()),
            Self::Const(_) => {}
            Self::UnaryOp { expr, .. } | Self::IsNull { expr, .. } => expr.collect_vars(out),
            Self::BinaryOp { left, right, .. } => {
                left.collect_vars(out);
                right.collect_vars(out);
            }
            Self::InList { expr, list, .. } => {
                expr.collect_vars(out);
                for item in list {
                    item.collect_vars(out);
                }
            }
            Self::Aggregate { arg, .. } => {
                if let Some(a) = arg {
                    a.collect_vars(out);
                }
            }
        }
    }

    /// Returns `true` if this expression contains any [`BoundExpr::Aggregate`].
    pub fn contains_agg(&self) -> bool {
        match self {
            Self::Aggregate { .. } => true,
            Self::Var(_) | Self::Const(_) => false,
            Self::UnaryOp { expr, .. } | Self::IsNull { expr, .. } => expr.contains_agg(),
            Self::BinaryOp { left, right, .. } => left.contains_agg() || right.contains_agg(),
            Self::InList { expr, list, .. } => {
                expr.contains_agg() || list.iter().any(Self::contains_agg)
            }
        }
    }

    /// Splits a top-level `AND` conjunction into its constituent clauses.
    pub fn split_conjunction(&self) -> Vec<Self> {
        let mut clauses = Vec::new();
        self.collect_conjuncts(&mut clauses);
        clauses
    }

    fn collect_conjuncts(&self, out: &mut Vec<Self>) {
        if let Self::BinaryOp {
            left,
            op: BinaryOp::And,
            right,
            ..
        } = self
        {
            left.collect_conjuncts(out);
            right.collect_conjuncts(out);
        } else {
            out.push(self.clone());
        }
    }

    /// Combines a list of clauses with `AND` (`make_ands_explicit`).
    pub fn combine_and(clauses: Vec<Self>) -> Option<Self> {
        clauses.into_iter().reduce(|acc, c| Self::BinaryOp {
            left: Box::new(acc),
            op: BinaryOp::And,
            right: Box::new(c),
            result_type: DataType::Bool,
        })
    }
}

impl fmt::Display for BoundExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Var(v) => write!(f, "{v}"),
            Self::Const(c) => write!(f, "{c}"),
            Self::UnaryOp { op, expr, .. } => match op {
                UnaryOp::Not => write!(f, "(NOT {expr})"),
                UnaryOp::Neg => write!(f, "(-{expr})"),
            },
            Self::BinaryOp {
                left, op, right, ..
            } => write!(f, "({left} {op} {right})"),
            Self::IsNull { expr, negated } => {
                if *negated {
                    write!(f, "({expr} IS NOT NULL)")
                } else {
                    write!(f, "({expr} IS NULL)")
                }
            }
            Self::InList {
                expr,
                list,
                negated,
            } => {
                let items: Vec<String> = list.iter().map(ToString::to_string).collect();
                if *negated {
                    write!(f, "({expr} NOT IN ({}))", items.join(", "))
                } else {
                    write!(f, "({expr} IN ({}))", items.join(", "))
                }
            }
            Self::Aggregate {
                func,
                arg,
                distinct,
                ..
            } => match arg {
                None => write!(f, "{func}(*)"),
                Some(a) if *distinct => write!(f, "{func}(DISTINCT {a})"),
                Some(a) => write!(f, "{func}({a})"),
            },
        }
    }
}

/// Join semantics in the bound query tree and physical plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JoinKind {
    /// `INNER JOIN` (or cross join when no join quals).
    Inner,
    /// `LEFT OUTER JOIN`.
    Left,
    /// `RIGHT OUTER JOIN`.
    Right,
    /// `FULL OUTER JOIN`.
    Full,
}

impl fmt::Display for JoinKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inner => write!(f, "Inner"),
            Self::Left => write!(f, "Left"),
            Self::Right => write!(f, "Right"),
            Self::Full => write!(f, "Full"),
        }
    }
}

/// A node in [`FromExpr::fromlist`] (`RangeTblRef` or `JoinExpr` in `primnodes.h`).
#[derive(Debug, Clone, PartialEq)]
pub enum FromNode {
    /// Leaf reference to an RTE in [`Query::rtable`].
    RangeTblRef(RteIndex),
    /// Explicit join tree node.
    JoinExpr {
        /// Join semantics.
        join_type: JoinKind,
        /// Left input subtree.
        left: Box<FromNode>,
        /// Right input subtree.
        right: Box<FromNode>,
        /// Join `ON` qualification.
        quals: Option<BoundExpr>,
    },
}

impl FromNode {
    /// Returns all [`Relids`] contained in this `FROM` subtree.
    pub fn relids(&self) -> Relids {
        match self {
            Self::RangeTblRef(rt) => Relids::singleton(*rt),
            Self::JoinExpr { left, right, .. } => left.relids().union(right.relids()),
        }
    }
}

/// Top-level `FROM` + `WHERE` tree (`FromExpr` in `primnodes.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct FromExpr {
    /// Top-level `FROM` items (implicitly inner-joined).
    pub fromlist: Vec<FromNode>,
    /// Top-level `WHERE` qualification.
    pub quals: Option<BoundExpr>,
}

/// A single output column in [`Query::target_list`] (`TargetEntry` in `primnodes.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct TargetEntry {
    /// 1-based output column number (`resno`).
    pub resno: u16,
    /// Bound expression.
    pub expr: BoundExpr,
    /// Output column name (`resname`).
    pub resname: String,
}

/// Bound `ORDER BY` sort specification (`SortGroupClause`).
#[derive(Debug, Clone, PartialEq)]
pub struct SortSpec {
    /// Bound sort key expression.
    pub expr: BoundExpr,
    /// `true` for `ASC`, `false` for `DESC`.
    pub asc: bool,
    /// `true` for `NULLS FIRST`, `false` for `NULLS LAST`.
    /// PostgreSQL defaults: `ASC` -> `NULLS LAST`, `DESC` -> `NULLS FIRST`.
    pub nulls_first: bool,
}

/// Bound logical query tree (`Query` in `src/include/nodes/parsenodes.h`).
///
/// This is the output of Phase 2 (Binder / Parse Analysis) and Phase 3 (Query
/// Rewriter), and the input to Phase 4/5 (Cost-Based Optimizer).
#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    /// Range table mapping 1-based `varno` to catalog relation OIDs.
    pub rtable: Vec<RangeTblEntry>,
    /// `FROM` join tree and `WHERE` quals (`jointree`).
    pub jointree: FromExpr,
    /// Output projection list (`targetList`).
    pub target_list: Vec<TargetEntry>,
    /// `GROUP BY` expressions (`groupClause`).
    pub group_clause: Vec<BoundExpr>,
    /// Optional `HAVING` predicate (`havingQual`).
    pub having_qual: Option<BoundExpr>,
    /// `ORDER BY` specifications (`sortClause`).
    pub sort_clause: Vec<SortSpec>,
    /// Whether `SELECT DISTINCT` is active.
    pub distinct: bool,
    /// Whether the query contains any aggregate functions (`hasAggs`).
    pub has_aggs: bool,
    /// Optional `LIMIT` count (`limitCount`).
    pub limit_count: Option<u64>,
    /// Optional `OFFSET` count (`limitOffset`).
    pub limit_offset: Option<u64>,
}

impl Query {
    /// Looks up a [`RangeTblEntry`] by 1-based `varno`.
    pub fn rte(&self, varno: RteIndex) -> &RangeTblEntry {
        &self.rtable[(varno - 1) as usize]
    }
}
