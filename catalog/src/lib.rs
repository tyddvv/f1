//! System catalogs storing database, table, column, and index metadata.

/// Placeholder descriptor for a relation registered in the system catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableMetadata {
    /// Relation OID.
    pub oid: u32,
    /// Table name.
    pub name: String,
}
