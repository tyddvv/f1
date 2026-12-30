//! PostgreSQL-style system catalogs (`pg_class`, `pg_attribute`, `pg_index`,
//! `pg_statistic`, `pg_rewrite`).
//!
//! Used by the [`sql`](../sql) Binder (`Name -> Internal ID`), Query Rewriter
//! (view expansion), and Cost-Based Optimizer (schema info, index metadata,
//! and column statistics).

pub mod registry;
pub mod schema;
pub mod stats;

pub use registry::{Catalog, CatalogError, FIRST_NORMAL_OID};
pub use schema::{
    AttrNumber, ColumnMeta, DataType, IndexAccessMethod, IndexMeta, Oid, TableMetadata,
    ViewMetadata,
};
pub use stats::{ColumnStats, StatValue, DEFAULT_STATISTICS_TARGET};
