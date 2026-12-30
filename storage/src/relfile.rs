//! PostgreSQL relation file path and locator types.
//!
//! Mirrors `RelFileLocator` (formerly `RelFileNode`), `ForkNumber`, and
//! `relpathbackend()` from PostgreSQL (`src/include/storage/relfilelocator.h`
//! and `src/common/relpath.c`).
//!
//! On-disk layout under `$PG_DATA`:
//! - Default tablespace (`1663`): `$PG_DATA/base/<db_oid>/<rel_number>[_<fork>][.<seg>]`
//! - Global tablespace (`1664`):  `$PG_DATA/global/<rel_number>[_<fork>][.<seg>]`
//! - Custom tablespace:           `$PG_DATA/pg_tblspc/<spc_oid>/PG_16_202307071/<db_oid>/<rel_number>[_<fork>][.<seg>]`
//!
//! Segment 0 omits the `.0` suffix (e.g. `base/1/6783`). Subsequent segments
//! append `.<seg>` (e.g. `base/1/6783.1`, `base/1/6783.2`).

use std::path::{Path, PathBuf};

/// PostgreSQL Object Identifier (`Oid`).
pub type Oid = u32;

/// Zero-based logical block (page) number within a relation fork.
pub type BlockNumber = u32;

/// Zero-based segment file number (`block_num / relseg_size`).
pub type SegmentNumber = u32;

/// OID of the default tablespace (`pg_default`), stored under `$PG_DATA/base/`.
pub const DEFAULT_TABLESPACE_OID: Oid = 1663;

/// OID of the global tablespace (`pg_global`), stored under `$PG_DATA/global/`.
pub const GLOBAL_TABLESPACE_OID: Oid = 1664;

/// OID of the built-in `template1` database.
pub const TEMPLATE1_DB_OID: Oid = 1;

/// PostgreSQL per-major-version tablespace subdirectory
/// (`TABLESPACE_VERSION_DIRECTORY` in `src/include/catalog/catversion.h`).
///
/// Inside every custom tablespace symlink target (`$PGDATA/pg_tblspc/<spc_oid>`),
/// PostgreSQL stores database folders under this versioned directory so multiple
/// major versions can safely share a mount point during `pg_upgrade`.
pub const TABLESPACE_VERSION_DIRECTORY: &str = "PG_16_202307071";

/// Identifies which fork of a relation a file belongs to.
///
/// Mirrors `enum ForkNumber` in PostgreSQL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ForkNumber {
    /// Main data fork (no suffix).
    Main,
    /// Free Space Map (`_fsm`).
    Fsm,
    /// Visibility Map (`_vm`).
    Vm,
    /// Initialization fork for unlogged tables (`_init`).
    Init,
}

impl ForkNumber {
    /// Returns the filename suffix used by PostgreSQL for this fork.
    pub fn suffix(self) -> &'static str {
        match self {
            ForkNumber::Main => "",
            ForkNumber::Fsm => "_fsm",
            ForkNumber::Vm => "_vm",
            ForkNumber::Init => "_init",
        }
    }
}

/// Physical identifier for a relation on disk.
///
/// Equivalent to PostgreSQL's `RelFileLocator` (`RelFileNode` in PG <= 15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RelFileLocator {
    /// Tablespace OID (`DEFAULT_TABLESPACE_OID`, `GLOBAL_TABLESPACE_OID`, or custom).
    pub spc_oid: Oid,
    /// Database OID (ignored for `GLOBAL_TABLESPACE_OID`, typically `0`).
    pub db_oid: Oid,
    /// Relation filenode number (e.g., `6783`).
    pub rel_number: Oid,
}

impl RelFileLocator {
    /// Creates a new `RelFileLocator` with explicit tablespace, database, and relation OIDs.
    pub const fn new(spc_oid: Oid, db_oid: Oid, rel_number: Oid) -> Self {
        Self {
            spc_oid,
            db_oid,
            rel_number,
        }
    }

    /// Creates a locator in `pg_default` (`$PG_DATA/base/<db_oid>/<rel_number>`).
    pub const fn default_tablespace(db_oid: Oid, rel_number: Oid) -> Self {
        Self::new(DEFAULT_TABLESPACE_OID, db_oid, rel_number)
    }

    /// Creates a locator in `pg_global` (`$PG_DATA/global/<rel_number>`).
    pub const fn global_tablespace(rel_number: Oid) -> Self {
        Self::new(GLOBAL_TABLESPACE_OID, 0, rel_number)
    }

    /// Returns the directory containing this relation's files under `pg_data`.
    pub fn parent_dir(&self, pg_data: &Path) -> PathBuf {
        match self.spc_oid {
            GLOBAL_TABLESPACE_OID => pg_data.join("global"),
            DEFAULT_TABLESPACE_OID => pg_data.join("base").join(self.db_oid.to_string()),
            custom => pg_data
                .join("pg_tblspc")
                .join(custom.to_string())
                .join(TABLESPACE_VERSION_DIRECTORY)
                .join(self.db_oid.to_string()),
        }
    }

    /// Returns the exact file name for a given fork and segment number.
    ///
    /// Example: `rel_number = 6783`, `Main`, segment `0` -> `"6783"`
    /// Example: `rel_number = 6783`, `Main`, segment `1` -> `"6783.1"`
    /// Example: `rel_number = 6783`, `Fsm`,  segment `0` -> `"6783_fsm"`
    pub fn segment_file_name(&self, fork: ForkNumber, segment: SegmentNumber) -> String {
        if segment == 0 {
            format!("{}{}", self.rel_number, fork.suffix())
        } else {
            format!("{}{}.{}", self.rel_number, fork.suffix(), segment)
        }
    }

    /// Computes the full on-disk path for a given fork and segment number.
    pub fn segment_path(
        &self,
        pg_data: &Path,
        fork: ForkNumber,
        segment: SegmentNumber,
    ) -> PathBuf {
        self.parent_dir(pg_data)
            .join(self.segment_file_name(fork, segment))
    }
}
