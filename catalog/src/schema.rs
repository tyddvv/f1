//! PostgreSQL-style system catalog schema objects (`pg_class`, `pg_attribute`,
//! `pg_index`, `pg_type`, `pg_rewrite` views).

use crate::stats::ColumnStats;
use std::collections::HashMap;
use std::fmt;

/// PostgreSQL Object Identifier (`Oid` in `src/include/postgres_ext.h`).
pub type Oid = u32;

/// 1-based attribute number within a relation (`AttrNumber` in PostgreSQL).
pub type AttrNumber = u16;

/// Built-in SQL data types mirroring PostgreSQL `pg_type` OIDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    /// `BOOL` (`BOOLOID = 16`).
    Bool,
    /// `INT4` / `INTEGER` (`INT4OID = 23`).
    Int4,
    /// `INT8` / `BIGINT` (`INT8OID = 20`).
    Int8,
    /// `FLOAT8` / `DOUBLE PRECISION` (`FLOAT8OID = 701`).
    Float8,
    /// `TEXT` / `VARCHAR` (`TEXTOID = 25`).
    Text,
    /// Untyped `NULL` literal (`UNKNOWNOID = 705`).
    Unknown,
}

impl DataType {
    /// Returns the PostgreSQL built-in `pg_type` OID for this type.
    pub const fn pg_oid(self) -> Oid {
        match self {
            Self::Bool => 16,
            Self::Int4 => 23,
            Self::Int8 => 20,
            Self::Float8 => 701,
            Self::Text => 25,
            Self::Unknown => 705,
        }
    }

    /// Default average byte width when `pg_statistic.stawidth` is unavailable.
    pub const fn default_width(self) -> usize {
        match self {
            Self::Bool => 1,
            Self::Int4 | Self::Unknown => 4,
            Self::Int8 | Self::Float8 => 8,
            Self::Text => 32,
        }
    }

    /// Returns `true` if the type is numeric (`Int4`, `Int8`, `Float8`).
    pub const fn is_numeric(self) -> bool {
        matches!(self, Self::Int4 | Self::Int8 | Self::Float8)
    }

    /// Returns the common supertype for binary comparisons or arithmetic,
    /// mirroring PostgreSQL's `select_common_type`.
    pub const fn common_type(self, other: Self) -> Option<Self> {
        match (self, other) {
            (a, Self::Unknown) => Some(a),
            (Self::Unknown, b) => Some(b),
            (Self::Bool, Self::Bool) => Some(Self::Bool),
            (Self::Text, Self::Text) => Some(Self::Text),
            (Self::Int4, Self::Int4) => Some(Self::Int4),
            (Self::Int4, Self::Int8) | (Self::Int8, Self::Int4 | Self::Int8) => Some(Self::Int8),
            (Self::Float8, Self::Int4 | Self::Int8 | Self::Float8)
            | (Self::Int4 | Self::Int8, Self::Float8) => Some(Self::Float8),
            _ => None,
        }
    }
}

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool => write!(f, "boolean"),
            Self::Int4 => write!(f, "integer"),
            Self::Int8 => write!(f, "bigint"),
            Self::Float8 => write!(f, "double precision"),
            Self::Text => write!(f, "text"),
            Self::Unknown => write!(f, "unknown"),
        }
    }
}

/// Column definition mirroring `FormData_pg_attribute`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnMeta {
    /// 1-based attribute number (`attnum`).
    pub attnum: AttrNumber,
    /// Column name (`attname`).
    pub name: String,
    /// Column data type (`atttypid`).
    pub data_type: DataType,
    /// Whether the column has a `NOT NULL` constraint (`attnotnull`).
    pub not_null: bool,
}

/// Index access method (`pg_am`), matching the indexes implemented in F1's `access` crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexAccessMethod {
    /// B-tree index (`btree`, supports `=`, `<`, `<=`, `>`, `>=` and ordered scans).
    BTree,
    /// Hash index (`hash`, supports `=` only, unordered).
    Hash,
    /// Block Range Index (`brin`, supports range/equality via bitmap scan).
    Brin,
}

impl IndexAccessMethod {
    /// Returns `true` if this access method produces tuples in key order (`amcanorder`).
    pub const fn can_order(self) -> bool {
        matches!(self, Self::BTree)
    }

    /// Returns `true` if this access method supports Index-Only Scans (`amcanreturn`).
    pub const fn can_return(self) -> bool {
        matches!(self, Self::BTree)
    }

    /// Returns `true` if this access method supports range predicates (`<`, `<=`, `>`, `>=`).
    pub const fn supports_range(self) -> bool {
        matches!(self, Self::BTree | Self::Brin)
    }
}

impl fmt::Display for IndexAccessMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BTree => write!(f, "btree"),
            Self::Hash => write!(f, "hash"),
            Self::Brin => write!(f, "brin"),
        }
    }
}

/// Index descriptor mirroring `pg_index` + index `pg_class` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMeta {
    /// Index relation OID (`indexrelid`).
    pub oid: Oid,
    /// Index name.
    pub name: String,
    /// Parent heap table OID (`indrelid`).
    pub table_oid: Oid,
    /// Index access method (`BTree`, `Hash`, `Brin`).
    pub access_method: IndexAccessMethod,
    /// 1-based attribute numbers of the indexed key columns (`indkey`), in order.
    pub key_attnums: Vec<AttrNumber>,
    /// Whether the index enforces uniqueness (`indisunique`).
    pub is_unique: bool,
    /// Whether this index backs the table's primary key (`indisprimary`).
    pub is_primary: bool,
    /// Number of 8 KiB pages occupied by the index (`relpages`).
    pub num_pages: u32,
    /// B-tree height (`tree_height` in `btcostestimate`; 0 for non-B-tree).
    pub tree_height: u32,
}

/// Relation descriptor mirroring `pg_class` joined with its `pg_attribute`,
/// `pg_index`, and `pg_statistic` entries.
#[derive(Debug, Clone, PartialEq)]
pub struct TableMetadata {
    /// Relation OID (`pg_class.oid`).
    pub oid: Oid,
    /// Table name (`pg_class.relname`).
    pub name: String,
    /// Number of 8 KiB heap pages (`pg_class.relpages`).
    pub relpages: u32,
    /// Estimated total live tuples (`pg_class.reltuples`).
    pub reltuples: f64,
    /// Number of heap pages marked all-visible in the visibility map (`pg_class.relallvisible`).
    /// Used by PostgreSQL's `cost_index` to estimate Index-Only Scan heap fetches.
    pub relallvisible: u32,
    /// Ordered column definitions (`pg_attribute`, `attnum = 1..=N`).
    pub columns: Vec<ColumnMeta>,
    /// Indexes defined on this table (`pg_index`).
    pub indexes: Vec<IndexMeta>,
    /// Per-column statistics (`pg_statistic`), keyed by 1-based `attnum`.
    pub stats: HashMap<AttrNumber, ColumnStats>,
}

impl TableMetadata {
    /// Creates a minimal table descriptor with default statistics.
    pub fn new(oid: Oid, name: impl Into<String>, columns: Vec<ColumnMeta>) -> Self {
        Self {
            oid,
            name: name.into(),
            relpages: 1,
            reltuples: 0.0,
            relallvisible: 0,
            columns,
            indexes: Vec::new(),
            stats: HashMap::new(),
        }
    }

    /// Looks up a column by case-insensitive name.
    pub fn column_by_name(&self, name: &str) -> Option<&ColumnMeta> {
        self.columns
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(name))
    }

    /// Looks up a column by 1-based `attnum`.
    pub fn column_by_attnum(&self, attnum: AttrNumber) -> Option<&ColumnMeta> {
        self.columns.iter().find(|c| c.attnum == attnum)
    }

    /// Returns statistics for `attnum` if present.
    pub fn column_stats(&self, attnum: AttrNumber) -> Option<&ColumnStats> {
        self.stats.get(&attnum)
    }

    /// Estimated average tuple width in bytes (sum of column widths).
    pub fn avg_tuple_width(&self) -> usize {
        self.columns
            .iter()
            .map(|c| {
                self.stats
                    .get(&c.attnum)
                    .map_or_else(|| c.data_type.default_width(), |s| s.avg_width)
            })
            .sum()
    }

    /// Fraction of heap pages that are all-visible (`relallvisible / relpages`).
    pub fn all_visible_frac(&self) -> f64 {
        if self.relpages == 0 {
            0.0
        } else {
            (f64::from(self.relallvisible) / f64::from(self.relpages)).clamp(0.0, 1.0)
        }
    }
}

/// View definition stored in the catalog (`pg_rewrite` `_RETURN` rule).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewMetadata {
    /// View OID.
    pub oid: Oid,
    /// View name.
    pub name: String,
    /// SQL `SELECT` definition expanded by the query rewriter.
    pub definition_sql: String,
}
