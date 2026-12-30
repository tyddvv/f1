//! In-memory PostgreSQL system catalog (`relcache` / `syscache` facade).
//!
//! Provides name-to-OID resolution for the Binder (`analyze.c`), schema &
//! index metadata for the Optimizer (`plancat.c`), and `pg_statistic` updates
//! for `ANALYZE`.

use crate::schema::{
    AttrNumber, ColumnMeta, DataType, IndexAccessMethod, IndexMeta, Oid, TableMetadata,
    ViewMetadata,
};
use crate::stats::{ColumnStats, StatValue, DEFAULT_STATISTICS_TARGET};
use std::collections::HashMap;
use std::fmt;

/// First user-allocated OID (matching PostgreSQL's `FirstNormalObjectId = 16384`).
pub const FIRST_NORMAL_OID: Oid = 16_384;

/// Errors returned by [`Catalog`] mutations and lookups.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogError {
    /// A table or view with the given name already exists.
    RelationAlreadyExists(String),
    /// Referenced relation does not exist.
    RelationNotFound(String),
    /// Referenced relation OID does not exist.
    RelationOidNotFound(Oid),
    /// Referenced column does not exist on the given table.
    ColumnNotFound {
        /// Table name.
        table: String,
        /// Column name.
        column: String,
    },
    /// An index with the given name already exists.
    IndexAlreadyExists(String),
}

impl fmt::Display for CatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RelationAlreadyExists(name) => write!(f, "relation \"{name}\" already exists"),
            Self::RelationNotFound(name) => write!(f, "relation \"{name}\" does not exist"),
            Self::RelationOidNotFound(oid) => write!(f, "relation OID {oid} does not exist"),
            Self::ColumnNotFound { table, column } => {
                write!(
                    f,
                    "column \"{column}\" of relation \"{table}\" does not exist"
                )
            }
            Self::IndexAlreadyExists(name) => write!(f, "index \"{name}\" already exists"),
        }
    }
}

impl std::error::Error for CatalogError {}

/// In-memory system catalog storing tables, columns, indexes, views, and
/// `pg_statistic` histograms/MCVs.
#[derive(Debug, Clone)]
pub struct Catalog {
    next_oid: Oid,
    tables_by_oid: HashMap<Oid, TableMetadata>,
    table_name_to_oid: HashMap<String, Oid>,
    views_by_name: HashMap<String, ViewMetadata>,
    index_names: HashMap<String, Oid>,
}

impl Default for Catalog {
    fn default() -> Self {
        Self::new()
    }
}

impl Catalog {
    /// Creates an empty system catalog starting OIDs at [`FIRST_NORMAL_OID`].
    pub fn new() -> Self {
        Self {
            next_oid: FIRST_NORMAL_OID,
            tables_by_oid: HashMap::new(),
            table_name_to_oid: HashMap::new(),
            views_by_name: HashMap::new(),
            index_names: HashMap::new(),
        }
    }

    fn alloc_oid(&mut self) -> Oid {
        let oid = self.next_oid;
        self.next_oid += 1;
        oid
    }

    /// Registers a new base table (`CREATE TABLE`) and returns its assigned [`Oid`].
    pub fn create_table(
        &mut self,
        name: impl Into<String>,
        columns: Vec<(&str, DataType, bool)>,
    ) -> Result<Oid, CatalogError> {
        let name = name.into();
        let key = name.to_ascii_lowercase();
        if self.table_name_to_oid.contains_key(&key) || self.views_by_name.contains_key(&key) {
            return Err(CatalogError::RelationAlreadyExists(name));
        }

        let oid = self.alloc_oid();
        let col_metas = columns
            .into_iter()
            .enumerate()
            .map(|(idx, (col_name, data_type, not_null))| ColumnMeta {
                attnum: (idx + 1) as AttrNumber,
                name: col_name.to_string(),
                data_type,
                not_null,
            })
            .collect();

        let table = TableMetadata::new(oid, name, col_metas);
        self.table_name_to_oid.insert(key, oid);
        self.tables_by_oid.insert(oid, table);
        Ok(oid)
    }

    /// Registers a view (`CREATE VIEW`) whose SQL definition is expanded by the rewriter.
    pub fn create_view(
        &mut self,
        name: impl Into<String>,
        definition_sql: impl Into<String>,
    ) -> Result<Oid, CatalogError> {
        let name = name.into();
        let key = name.to_ascii_lowercase();
        if self.table_name_to_oid.contains_key(&key) || self.views_by_name.contains_key(&key) {
            return Err(CatalogError::RelationAlreadyExists(name));
        }
        let oid = self.alloc_oid();
        self.views_by_name.insert(
            key,
            ViewMetadata {
                oid,
                name,
                definition_sql: definition_sql.into(),
            },
        );
        Ok(oid)
    }

    /// Registers an index (`CREATE INDEX`) on an existing table.
    #[allow(clippy::too_many_arguments)]
    pub fn create_index(
        &mut self,
        index_name: impl Into<String>,
        table_name: &str,
        key_columns: &[&str],
        access_method: IndexAccessMethod,
        is_unique: bool,
        is_primary: bool,
        num_pages: u32,
        tree_height: u32,
    ) -> Result<Oid, CatalogError> {
        let index_name = index_name.into();
        let idx_key = index_name.to_ascii_lowercase();
        if self.index_names.contains_key(&idx_key) {
            return Err(CatalogError::IndexAlreadyExists(index_name));
        }

        let table_oid = self
            .table_oid_by_name(table_name)
            .ok_or_else(|| CatalogError::RelationNotFound(table_name.to_string()))?;

        let key_attnums = {
            let table = &self.tables_by_oid[&table_oid];
            let mut attnums = Vec::with_capacity(key_columns.len());
            for &col_name in key_columns {
                let col =
                    table
                        .column_by_name(col_name)
                        .ok_or_else(|| CatalogError::ColumnNotFound {
                            table: table.name.clone(),
                            column: col_name.to_string(),
                        })?;
                attnums.push(col.attnum);
            }
            attnums
        };

        let index_oid = self.alloc_oid();
        let meta = IndexMeta {
            oid: index_oid,
            name: index_name,
            table_oid,
            access_method,
            key_attnums,
            is_unique,
            is_primary,
            num_pages: num_pages.max(1),
            tree_height,
        };

        self.tables_by_oid
            .get_mut(&table_oid)
            .expect("table_oid validated")
            .indexes
            .push(meta);
        self.index_names.insert(idx_key, index_oid);
        Ok(index_oid)
    }

    /// Updates table-level `pg_class` physical statistics (`relpages`,
    /// `reltuples`, `relallvisible`).
    pub fn set_table_stats(
        &mut self,
        table_name: &str,
        relpages: u32,
        reltuples: f64,
        relallvisible: u32,
    ) -> Result<(), CatalogError> {
        let oid = self
            .table_oid_by_name(table_name)
            .ok_or_else(|| CatalogError::RelationNotFound(table_name.to_string()))?;
        let table = self.tables_by_oid.get_mut(&oid).expect("oid exists");
        table.relpages = relpages.max(1);
        table.reltuples = reltuples.max(0.0);
        table.relallvisible = relallvisible.min(table.relpages);
        Ok(())
    }

    /// Sets `pg_statistic` for a single column of a table.
    pub fn set_column_stats(
        &mut self,
        table_name: &str,
        column_name: &str,
        stats: ColumnStats,
    ) -> Result<(), CatalogError> {
        let oid = self
            .table_oid_by_name(table_name)
            .ok_or_else(|| CatalogError::RelationNotFound(table_name.to_string()))?;
        let table = self.tables_by_oid.get_mut(&oid).expect("oid exists");
        let attnum = table
            .column_by_name(column_name)
            .ok_or_else(|| CatalogError::ColumnNotFound {
                table: table.name.clone(),
                column: column_name.to_string(),
            })?
            .attnum;
        table.stats.insert(attnum, stats);
        Ok(())
    }

    /// Runs PostgreSQL-style `ANALYZE` over a sample of rows, populating
    /// `relpages`, `reltuples`, and per-column `pg_statistic` (MCVs,
    /// equi-depth histograms, `n_distinct`, `null_frac`, `correlation`).
    pub fn analyze_table(
        &mut self,
        table_name: &str,
        sample_rows: &[Vec<Option<StatValue>>],
        relpages: u32,
        total_tuples: f64,
        relallvisible: u32,
    ) -> Result<(), CatalogError> {
        let oid = self
            .table_oid_by_name(table_name)
            .ok_or_else(|| CatalogError::RelationNotFound(table_name.to_string()))?;
        let table = self.tables_by_oid.get_mut(&oid).expect("oid exists");
        table.relpages = relpages.max(1);
        table.reltuples = total_tuples.max(0.0);
        table.relallvisible = relallvisible.min(table.relpages);

        let num_cols = table.columns.len();
        for col_idx in 0..num_cols {
            let col_sample: Vec<Option<StatValue>> = sample_rows
                .iter()
                .map(|row| row.get(col_idx).cloned().flatten())
                .collect();
            let stats = ColumnStats::from_sample(&col_sample, DEFAULT_STATISTICS_TARGET);
            let attnum = table.columns[col_idx].attnum;
            table.stats.insert(attnum, stats);
        }
        Ok(())
    }

    /// Resolves a table name (case-insensitive) to its [`Oid`].
    pub fn table_oid_by_name(&self, name: &str) -> Option<Oid> {
        self.table_name_to_oid
            .get(&name.to_ascii_lowercase())
            .copied()
    }

    /// Fetches [`TableMetadata`] by table name.
    pub fn table_by_name(&self, name: &str) -> Option<&TableMetadata> {
        let oid = self.table_oid_by_name(name)?;
        self.tables_by_oid.get(&oid)
    }

    /// Fetches [`TableMetadata`] by relation [`Oid`].
    pub fn table_by_oid(&self, oid: Oid) -> Option<&TableMetadata> {
        self.tables_by_oid.get(&oid)
    }

    /// Fetches [`ViewMetadata`] by view name.
    pub fn view_by_name(&self, name: &str) -> Option<&ViewMetadata> {
        self.views_by_name.get(&name.to_ascii_lowercase())
    }
}
