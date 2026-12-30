//! Unbound Abstract Syntax Tree (Raw Parse Tree) produced by PostgreSQL's
//! `raw_parser` (`src/include/nodes/parsenodes.h`).
//!
//! No catalog lookups or type checking occur during parsing: table and column
//! references remain raw strings until the Binder (`analyze.c`) resolves them.

use std::fmt;

/// Top-level statement returned by [`super::parse_sql`].
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum RawStmt {
    /// A `SELECT` query (`SelectStmt`).
    Select(SelectStmt),
    /// An `EXPLAIN [COSTS]` query wrapping a `SELECT`.
    Explain {
        /// Whether to include `(cost=... rows=... width=...)` annotations.
        costs: bool,
        /// Target `SELECT` statement to plan.
        stmt: Box<SelectStmt>,
    },
}

/// Raw `SELECT` statement (`SelectStmt` in `parsenodes.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct SelectStmt {
    /// Whether `SELECT DISTINCT` was specified.
    pub distinct: bool,
    /// Target projection list (`targetList`).
    pub target_list: Vec<SelectItem>,
    /// `FROM` items (comma-separated items represent implicit inner/cross joins).
    pub from_clause: Vec<TableRef>,
    /// Optional `WHERE` predicate (`whereClause`).
    pub where_clause: Option<RawExpr>,
    /// `GROUP BY` expressions (`groupClause`).
    pub group_by: Vec<RawExpr>,
    /// Optional `HAVING` predicate (`havingClause`).
    pub having: Option<RawExpr>,
    /// `ORDER BY` items (`sortClause`).
    pub order_by: Vec<OrderByItem>,
    /// Optional `LIMIT` row count (`limitCount`).
    pub limit: Option<u64>,
    /// Optional `OFFSET` row count (`limitOffset`).
    pub offset: Option<u64>,
}

/// A single item in a `SELECT` projection list (`ResTarget`).
#[derive(Debug, Clone, PartialEq)]
pub enum SelectItem {
    /// `SELECT *`
    Wildcard,
    /// `SELECT t.*`
    QualifiedWildcard(String),
    /// `SELECT expr [AS alias]`
    Expr {
        /// Projected expression.
        expr: RawExpr,
        /// Optional output alias.
        alias: Option<String>,
    },
}

/// A table reference or explicit join in the `FROM` clause (`RangeVar` / `JoinExpr`).
#[derive(Debug, Clone, PartialEq)]
pub enum TableRef {
    /// Named relation (`RangeVar`): `table_name [AS alias]`.
    Relation {
        /// Unresolved table or view name.
        name: String,
        /// Optional table alias.
        alias: Option<String>,
    },
    /// Explicit join (`JoinExpr`): `left <type> JOIN right [ON expr]`.
    Join {
        /// Left input table/join.
        left: Box<TableRef>,
        /// Right input table/join.
        right: Box<TableRef>,
        /// Join semantics.
        join_type: RawJoinType,
        /// Join predicate (`ON ...`), `None` for `CROSS JOIN`.
        on: Option<RawExpr>,
    },
}

/// Join type parsed from SQL syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawJoinType {
    /// `INNER JOIN` (or `JOIN`).
    Inner,
    /// `LEFT [OUTER] JOIN`.
    Left,
    /// `RIGHT [OUTER] JOIN`.
    Right,
    /// `FULL [OUTER] JOIN`.
    Full,
    /// `CROSS JOIN`.
    Cross,
}

impl fmt::Display for RawJoinType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inner => write!(f, "Inner"),
            Self::Left => write!(f, "Left"),
            Self::Right => write!(f, "Right"),
            Self::Full => write!(f, "Full"),
            Self::Cross => write!(f, "Cross"),
        }
    }
}

/// A single `ORDER BY` sort specification (`SortBy`).
#[derive(Debug, Clone, PartialEq)]
pub struct OrderByItem {
    /// Sort key expression.
    pub expr: RawExpr,
    /// `true` for `ASC` (default), `false` for `DESC`.
    pub asc: bool,
    /// Optional explicit `NULLS FIRST` (`Some(true)`) or `NULLS LAST` (`Some(false)`).
    pub nulls_first: Option<bool>,
}

/// Unbound scalar expression in the raw parse tree.
#[derive(Debug, Clone, PartialEq)]
pub enum RawExpr {
    /// Column reference (`ColumnRef`): `col` or `table.col`.
    ColumnRef {
        /// Optional table or alias qualifier.
        table: Option<String>,
        /// Column name.
        column: String,
    },
    /// Constant literal (`A_Const`).
    Literal(RawLiteral),
    /// Unary operator (`NOT`, unary `-`).
    UnaryOp {
        /// Unary operator.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<RawExpr>,
    },
    /// Binary operator (`A_Expr` / `BoolExpr`).
    BinaryOp {
        /// Left operand.
        left: Box<RawExpr>,
        /// Operator.
        op: BinaryOp,
        /// Right operand.
        right: Box<RawExpr>,
    },
    /// `expr IS [NOT] NULL` (`NullTest`).
    IsNull {
        /// Tested expression.
        expr: Box<RawExpr>,
        /// `true` for `IS NOT NULL`.
        negated: bool,
    },
    /// `expr [NOT] IN (e1, e2, ...)`.
    InList {
        /// Tested expression.
        expr: Box<RawExpr>,
        /// Candidate values.
        list: Vec<RawExpr>,
        /// `true` for `NOT IN`.
        negated: bool,
    },
    /// `expr [NOT] BETWEEN low AND high`.
    Between {
        /// Tested expression.
        expr: Box<RawExpr>,
        /// Lower bound.
        low: Box<RawExpr>,
        /// Upper bound.
        high: Box<RawExpr>,
        /// `true` for `NOT BETWEEN`.
        negated: bool,
    },
    /// Aggregate function call (`COUNT(*)`, `SUM(x)`, `AVG(x)`, `MIN(x)`, `MAX(x)`).
    Aggregate {
        /// Aggregate function kind.
        func: RawAggFunc,
        /// Argument expression (`None` for `COUNT(*)`).
        arg: Option<Box<RawExpr>>,
        /// Whether `DISTINCT` was specified inside the aggregate call.
        distinct: bool,
    },
}

/// Literal constant value in the raw AST.
#[derive(Debug, Clone, PartialEq)]
pub enum RawLiteral {
    /// SQL `NULL`.
    Null,
    /// SQL `TRUE` / `FALSE`.
    Bool(bool),
    /// Integer literal.
    Int(i64),
    /// Floating-point literal.
    Float(f64),
    /// Single-quoted string literal.
    String(String),
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Logical negation (`NOT`).
    Not,
    /// Arithmetic negation (`-`).
    Neg,
}

/// Binary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    /// `=`
    Eq,
    /// `!=` or `<>`
    NotEq,
    /// `<`
    Lt,
    /// `<=`
    LtEq,
    /// `>`
    Gt,
    /// `>=`
    GtEq,
    /// `AND`
    And,
    /// `OR`
    Or,
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
}

impl BinaryOp {
    /// Returns the commuted comparison operator when operands are swapped
    /// (`a < b` <=> `b > a`).
    pub const fn commute(self) -> Option<Self> {
        match self {
            Self::Eq => Some(Self::Eq),
            Self::NotEq => Some(Self::NotEq),
            Self::Lt => Some(Self::Gt),
            Self::LtEq => Some(Self::GtEq),
            Self::Gt => Some(Self::Lt),
            Self::GtEq => Some(Self::LtEq),
            Self::Add => Some(Self::Add),
            Self::Mul => Some(Self::Mul),
            _ => None,
        }
    }

    /// Returns the logically negated comparison operator (`NOT (a < b)` <=> `a >= b`).
    pub const fn negate(self) -> Option<Self> {
        match self {
            Self::Eq => Some(Self::NotEq),
            Self::NotEq => Some(Self::Eq),
            Self::Lt => Some(Self::GtEq),
            Self::LtEq => Some(Self::Gt),
            Self::Gt => Some(Self::LtEq),
            Self::GtEq => Some(Self::Lt),
            _ => None,
        }
    }

    /// Returns `true` if this operator is a comparison operator.
    pub const fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::NotEq | Self::Lt | Self::LtEq | Self::Gt | Self::GtEq
        )
    }

    /// Returns `true` if this operator is an arithmetic operator.
    pub const fn is_arithmetic(self) -> bool {
        matches!(self, Self::Add | Self::Sub | Self::Mul | Self::Div)
    }
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Eq => "=",
            Self::NotEq => "<>",
            Self::Lt => "<",
            Self::LtEq => "<=",
            Self::Gt => ">",
            Self::GtEq => ">=",
            Self::And => "AND",
            Self::Or => "OR",
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
        };
        write!(f, "{s}")
    }
}

/// Supported SQL aggregate functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RawAggFunc {
    /// `COUNT`
    Count,
    /// `SUM`
    Sum,
    /// `AVG`
    Avg,
    /// `MIN`
    Min,
    /// `MAX`
    Max,
}

impl fmt::Display for RawAggFunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Count => write!(f, "count"),
            Self::Sum => write!(f, "sum"),
            Self::Avg => write!(f, "avg"),
            Self::Min => write!(f, "min"),
            Self::Max => write!(f, "max"),
        }
    }
}
