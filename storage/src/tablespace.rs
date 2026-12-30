//! PostgreSQL-style Tablespace management (`src/backend/commands/tablespace.c`
//! and `pg_tablespace` system catalog).
//!
//! Tablespaces let a single database cluster place different databases, tables,
//! or indexes on **separate physical storage devices / mount points** for I/O
//! parallelism (e.g., hot indexes on `NVMe` SSDs, cold archive tables on HDDs):
//!
//! ```text
//! $PGDATA/
//! ├── base/                       # pg_default (OID 1663)
//! ├── global/
//! │   └── pg_tablespace           # Cluster-wide tablespace catalog
//! └── pg_tblspc/
//!     └── 16384 -> /mnt/nvme/ts   # OS symlink created by CREATE TABLESPACE
//!         └── PG_16_202307071/    # TABLESPACE_VERSION_DIRECTORY
//!             └── <db_oid>/
//!                 └── <rel_oid>
//! ```
//!
//! Supports:
//! - Built-in system tablespaces `pg_default` (`1663`) and `pg_global` (`1664`).
//! - `CREATE TABLESPACE <name> LOCATION '<dir>'` with real POSIX symlinks and
//!   `TABLESPACE_VERSION_DIRECTORY` creation.
//! - `DROP TABLESPACE <name>` with PostgreSQL's non-empty check and symlink cleanup.
//! - `ALTER TABLESPACE <name> RENAME TO <new_name>`.
//! - `ALTER TABLESPACE <name> SET (<option> = <value>)` (`seq_page_cost`,
//!   `random_page_cost`, `effective_io_concurrency`, `maintenance_io_concurrency`).
//! - `ALTER TABLE ... SET TABLESPACE <new_ts>` (`move_relation_tablespace`),
//!   copying all forks (`Main`, `Fsm`, `Vm`, `Init`) and 1 GiB segments across
//!   disks, fsyncing, and unlinking the old files.

use crate::disk_manager::DiskManager;
use crate::relfile::{
    ForkNumber, Oid, RelFileLocator, DEFAULT_TABLESPACE_OID, GLOBAL_TABLESPACE_OID,
    TABLESPACE_VERSION_DIRECTORY,
};
use std::fmt::{self, Write as _};
use std::fs;
use std::io;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

/// First OID allocated to user-created tablespaces (`FirstNormalObjectId` in PostgreSQL).
pub const FIRST_USER_TABLESPACE_OID: Oid = 16_384;

/// Built-in default tablespace name (`pg_default`).
pub const DEFAULT_TABLESPACE_NAME: &str = "pg_default";

/// Built-in global tablespace name (`pg_global`).
pub const GLOBAL_TABLESPACE_NAME: &str = "pg_global";

/// Per-tablespace I/O cost and concurrency options (`spcoptions` in `pg_tablespace`).
///
/// Mirrors PostgreSQL's `ALTER TABLESPACE ... SET (...)` parameters used by the
/// query planner and prefetch engine to tune I/O for SSD vs HDD mount points.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TablespaceOptions {
    /// Cost of a sequential page fetch (`seq_page_cost`, default `1.0`).
    pub seq_page_cost: Option<f64>,
    /// Cost of a non-sequential page fetch (`random_page_cost`, default `4.0`, SSD ~`1.1`).
    pub random_page_cost: Option<f64>,
    /// Concurrent prefetch depth for normal queries (`effective_io_concurrency`).
    pub effective_io_concurrency: Option<u32>,
    /// Concurrent prefetch depth for maintenance (`maintenance_io_concurrency`).
    pub maintenance_io_concurrency: Option<u32>,
}

impl TablespaceOptions {
    /// Parses and applies a single `key=value` option pair.
    pub fn set_kv(&mut self, key: &str, value: &str) -> Result<(), TablespaceError> {
        match key.to_ascii_lowercase().as_str() {
            "seq_page_cost" => {
                let v = value
                    .parse::<f64>()
                    .map_err(|_| TablespaceError::InvalidOption(format!("{key}={value}")))?;
                if !v.is_finite() || v < 0.0 {
                    return Err(TablespaceError::InvalidOption(format!("{key}={value}")));
                }
                self.seq_page_cost = Some(v);
            }
            "random_page_cost" => {
                let v = value
                    .parse::<f64>()
                    .map_err(|_| TablespaceError::InvalidOption(format!("{key}={value}")))?;
                if !v.is_finite() || v < 0.0 {
                    return Err(TablespaceError::InvalidOption(format!("{key}={value}")));
                }
                self.random_page_cost = Some(v);
            }
            "effective_io_concurrency" => {
                let v = value
                    .parse::<u32>()
                    .map_err(|_| TablespaceError::InvalidOption(format!("{key}={value}")))?;
                self.effective_io_concurrency = Some(v);
            }
            "maintenance_io_concurrency" => {
                let v = value
                    .parse::<u32>()
                    .map_err(|_| TablespaceError::InvalidOption(format!("{key}={value}")))?;
                self.maintenance_io_concurrency = Some(v);
            }
            _ => {
                return Err(TablespaceError::InvalidOption(format!(
                    "unrecognized tablespace option: {key}"
                )));
            }
        }
        Ok(())
    }

    /// Formats set options in PostgreSQL `spcoptions` style (e.g., `random_page_cost=1.1,effective_io_concurrency=200`).
    pub fn format_compact(&self) -> String {
        let mut parts = Vec::new();
        if let Some(v) = self.seq_page_cost {
            parts.push(format!("seq_page_cost={v}"));
        }
        if let Some(v) = self.random_page_cost {
            parts.push(format!("random_page_cost={v}"));
        }
        if let Some(v) = self.effective_io_concurrency {
            parts.push(format!("effective_io_concurrency={v}"));
        }
        if let Some(v) = self.maintenance_io_concurrency {
            parts.push(format!("maintenance_io_concurrency={v}"));
        }
        parts.join(",")
    }
}

/// One row in PostgreSQL's cluster-wide `pg_tablespace` system catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct TablespaceEntry {
    /// Unique tablespace OID (`1663`, `1664`, or `>= 16384`).
    pub oid: Oid,
    /// Tablespace name (e.g. `pg_default`, `pg_global`, `fast_ssd`).
    pub name: String,
    /// Target filesystem path on disk (`None` for built-in `pg_default`/`pg_global`).
    pub location: Option<PathBuf>,
    /// Per-tablespace I/O tuning options (`spcoptions`).
    pub options: TablespaceOptions,
}

/// Errors produced by [`TablespaceManager`] operations.
#[derive(Debug)]
pub enum TablespaceError {
    /// A tablespace with this name already exists.
    AlreadyExists(String),
    /// Requested tablespace name or OID does not exist.
    NotFound(String),
    /// User attempted to create or rename a tablespace with reserved prefix `pg_`.
    ReservedName(String),
    /// User attempted to drop or rename a built-in system tablespace (`pg_default` / `pg_global`).
    SystemTablespace(String),
    /// `DROP TABLESPACE` refused because relation files still exist inside it.
    NotEmpty(String),
    /// Location path is not absolute, does not exist, or is not a directory.
    InvalidLocation(String),
    /// Invalid `ALTER TABLESPACE ... SET (...)` option or value.
    InvalidOption(String),
    /// Underlying filesystem error.
    Io(io::Error),
}

impl fmt::Display for TablespaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyExists(n) => write!(f, "tablespace \"{n}\" already exists"),
            Self::NotFound(n) => write!(f, "tablespace \"{n}\" does not exist"),
            Self::ReservedName(n) => {
                write!(
                    f,
                    "unacceptable tablespace name \"{n}\": names starting with \"pg_\" are reserved"
                )
            }
            Self::SystemTablespace(n) => {
                write!(f, "cannot drop or rename system tablespace \"{n}\"")
            }
            Self::NotEmpty(n) => write!(f, "tablespace \"{n}\" is not empty"),
            Self::InvalidLocation(msg) => write!(f, "invalid tablespace location: {msg}"),
            Self::InvalidOption(msg) => write!(f, "invalid tablespace option: {msg}"),
            Self::Io(err) => write!(f, "tablespace I/O error: {err}"),
        }
    }
}

impl std::error::Error for TablespaceError {}

impl From<io::Error> for TablespaceError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Manages PostgreSQL tablespaces, `$PGDATA/pg_tblspc/<oid>` OS symlinks, and
/// `$PGDATA/global/pg_tablespace` cluster-wide catalog persistence.
pub struct TablespaceManager {
    pg_data: PathBuf,
}

impl TablespaceManager {
    /// Creates a [`TablespaceManager`] rooted at `pg_data`.
    pub fn new(pg_data: impl Into<PathBuf>) -> Self {
        Self {
            pg_data: pg_data.into(),
        }
    }

    /// Returns the path to the cluster-wide `pg_tablespace` catalog file
    /// (`$PGDATA/global/pg_tablespace`).
    pub fn catalog_path(&self) -> PathBuf {
        self.pg_data.join("global").join("pg_tablespace")
    }

    /// Returns the symlink path `$PGDATA/pg_tblspc/<spc_oid>`.
    pub fn symlink_path(&self, spc_oid: Oid) -> PathBuf {
        self.pg_data.join("pg_tblspc").join(spc_oid.to_string())
    }

    /// Lists all tablespaces (`pg_default`, `pg_global`, and every user-created
    /// tablespace persisted in `$PGDATA/global/pg_tablespace`).
    pub fn list(&self) -> Result<Vec<TablespaceEntry>, TablespaceError> {
        let mut entries = vec![
            TablespaceEntry {
                oid: DEFAULT_TABLESPACE_OID,
                name: DEFAULT_TABLESPACE_NAME.to_string(),
                location: None,
                options: TablespaceOptions::default(),
            },
            TablespaceEntry {
                oid: GLOBAL_TABLESPACE_OID,
                name: GLOBAL_TABLESPACE_NAME.to_string(),
                location: None,
                options: TablespaceOptions::default(),
            },
        ];
        entries.extend(self.load_user_entries()?);
        Ok(entries)
    }

    /// Looks up a tablespace by name (`pg_default`, `pg_global`, or user name).
    pub fn get_by_name(&self, name: &str) -> Result<Option<TablespaceEntry>, TablespaceError> {
        Ok(self.list()?.into_iter().find(|e| e.name == name))
    }

    /// Looks up a tablespace by OID.
    pub fn get_by_oid(&self, oid: Oid) -> Result<Option<TablespaceEntry>, TablespaceError> {
        Ok(self.list()?.into_iter().find(|e| e.oid == oid))
    }

    /// Creates a new user tablespace (`CREATE TABLESPACE <name> LOCATION '<dir>'`).
    ///
    /// Mirrors PostgreSQL's `CreateTableSpace()` in `tablespace.c`:
    /// 1. Validates name (non-empty, not starting with `pg_`, unique).
    /// 2. Validates `location` is an existing absolute directory.
    /// 3. Allocates a fresh OID (`>= 16384`).
    /// 4. Creates `<location>/PG_16_202307071` (`TABLESPACE_VERSION_DIRECTORY`).
    /// 5. Creates OS symlink `$PGDATA/pg_tblspc/<oid> -> <location>`.
    /// 6. Persists the entry to `$PGDATA/global/pg_tablespace`.
    pub fn create_tablespace(
        &self,
        name: &str,
        location: impl AsRef<Path>,
    ) -> Result<TablespaceEntry, TablespaceError> {
        validate_user_tablespace_name(name)?;

        let loc = location.as_ref();
        if !loc.is_absolute() {
            return Err(TablespaceError::InvalidLocation(format!(
                "tablespace location must be an absolute path: {}",
                loc.display()
            )));
        }
        if !loc.exists() || !loc.is_dir() {
            return Err(TablespaceError::InvalidLocation(format!(
                "directory \"{}\" does not exist",
                loc.display()
            )));
        }

        let mut user_entries = self.load_user_entries()?;
        if user_entries.iter().any(|e| e.name == name) {
            return Err(TablespaceError::AlreadyExists(name.to_string()));
        }

        let version_dir = loc.join(TABLESPACE_VERSION_DIRECTORY);
        if version_dir.exists() {
            return Err(TablespaceError::InvalidLocation(format!(
                "directory \"{}\" already in use as a tablespace",
                version_dir.display()
            )));
        }

        let next_oid = user_entries
            .iter()
            .map(|e| e.oid)
            .max()
            .map_or(FIRST_USER_TABLESPACE_OID, |m| m + 1);

        fs::create_dir_all(self.pg_data.join("global"))?;
        fs::create_dir_all(self.pg_data.join("pg_tblspc"))?;
        fs::create_dir(&version_dir)?;

        let link_path = self.symlink_path(next_oid);
        if let Err(err) = symlink(loc, &link_path) {
            let _ = fs::remove_dir(&version_dir);
            return Err(TablespaceError::Io(err));
        }

        let entry = TablespaceEntry {
            oid: next_oid,
            name: name.to_string(),
            location: Some(loc.to_path_buf()),
            options: TablespaceOptions::default(),
        };
        user_entries.push(entry.clone());
        self.save_user_entries(&user_entries)?;
        Ok(entry)
    }

    /// Drops an empty user tablespace (`DROP TABLESPACE <name>`).
    ///
    /// Mirrors PostgreSQL's `DropTableSpace()` in `tablespace.c`:
    /// - Rejects `pg_default` and `pg_global`.
    /// - Refuses to drop if any relation files remain under
    ///   `<location>/PG_16_202307071/`.
    /// - Removes the version directory, deletes the `$PGDATA/pg_tblspc/<oid>`
    ///   symlink, and updates `$PGDATA/global/pg_tablespace`.
    pub fn drop_tablespace(&self, name: &str) -> Result<Oid, TablespaceError> {
        if name == DEFAULT_TABLESPACE_NAME || name == GLOBAL_TABLESPACE_NAME {
            return Err(TablespaceError::SystemTablespace(name.to_string()));
        }

        let mut user_entries = self.load_user_entries()?;
        let Some(pos) = user_entries.iter().position(|e| e.name == name) else {
            return Err(TablespaceError::NotFound(name.to_string()));
        };

        let entry = &user_entries[pos];
        if let Some(loc) = &entry.location {
            let version_dir = loc.join(TABLESPACE_VERSION_DIRECTORY);
            if version_dir.exists() && dir_contains_files(&version_dir)? {
                return Err(TablespaceError::NotEmpty(name.to_string()));
            }
            if version_dir.exists() {
                fs::remove_dir_all(&version_dir)?;
            }
        }

        let oid = entry.oid;
        let link_path = self.symlink_path(oid);
        if fs::symlink_metadata(&link_path).is_ok() {
            fs::remove_file(&link_path)?;
        }

        user_entries.remove(pos);
        self.save_user_entries(&user_entries)?;
        Ok(oid)
    }

    /// Renames a user tablespace (`ALTER TABLESPACE <old> RENAME TO <new>`).
    pub fn rename_tablespace(
        &self,
        old_name: &str,
        new_name: &str,
    ) -> Result<TablespaceEntry, TablespaceError> {
        if old_name == DEFAULT_TABLESPACE_NAME || old_name == GLOBAL_TABLESPACE_NAME {
            return Err(TablespaceError::SystemTablespace(old_name.to_string()));
        }
        validate_user_tablespace_name(new_name)?;

        let mut user_entries = self.load_user_entries()?;
        if user_entries.iter().any(|e| e.name == new_name) {
            return Err(TablespaceError::AlreadyExists(new_name.to_string()));
        }
        let Some(entry) = user_entries.iter_mut().find(|e| e.name == old_name) else {
            return Err(TablespaceError::NotFound(old_name.to_string()));
        };
        entry.name = new_name.to_string();
        let updated = entry.clone();
        self.save_user_entries(&user_entries)?;
        Ok(updated)
    }

    /// Updates a per-tablespace option (`ALTER TABLESPACE <name> SET (<k>=<v>)`).
    pub fn set_option(
        &self,
        name: &str,
        key: &str,
        value: &str,
    ) -> Result<TablespaceEntry, TablespaceError> {
        if name == DEFAULT_TABLESPACE_NAME || name == GLOBAL_TABLESPACE_NAME {
            return Err(TablespaceError::SystemTablespace(name.to_string()));
        }

        let mut user_entries = self.load_user_entries()?;
        let Some(entry) = user_entries.iter_mut().find(|e| e.name == name) else {
            return Err(TablespaceError::NotFound(name.to_string()));
        };
        entry.options.set_kv(key, value)?;
        let updated = entry.clone();
        self.save_user_entries(&user_entries)?;
        Ok(updated)
    }

    /// Computes total on-disk bytes stored inside tablespace `spc_oid`
    /// (`pg_tablespace_size(oid)`).
    pub fn tablespace_size_bytes(&self, spc_oid: Oid) -> Result<u64, TablespaceError> {
        let root = match spc_oid {
            DEFAULT_TABLESPACE_OID => self.pg_data.join("base"),
            GLOBAL_TABLESPACE_OID => self.pg_data.join("global"),
            custom => {
                if self.get_by_oid(custom)?.is_none() {
                    return Err(TablespaceError::NotFound(custom.to_string()));
                }
                self.symlink_path(custom).join(TABLESPACE_VERSION_DIRECTORY)
            }
        };
        if !root.exists() {
            return Ok(0);
        }
        dir_total_bytes(&root).map_err(TablespaceError::Io)
    }

    /// Resolves which tablespace currently holds `(db_oid, rel_number)`,
    /// checking `pg_default` first and then every registered user tablespace.
    pub fn locate_relation(
        &self,
        db_oid: Oid,
        rel_number: Oid,
    ) -> Result<Option<RelFileLocator>, TablespaceError> {
        let default_loc = RelFileLocator::default_tablespace(db_oid, rel_number);
        if default_loc
            .segment_path(&self.pg_data, ForkNumber::Main, 0)
            .exists()
        {
            return Ok(Some(default_loc));
        }

        for entry in self.load_user_entries()? {
            let candidate = RelFileLocator::new(entry.oid, db_oid, rel_number);
            if candidate
                .segment_path(&self.pg_data, ForkNumber::Main, 0)
                .exists()
            {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }

    /// Moves an existing relation across tablespaces (`ALTER TABLE ... SET TABLESPACE`),
    /// copying all forks (`Main`, `Fsm`, `Vm`, `Init`) and 1 GiB segments to
    /// `dst_spc_oid`'s disk, fsyncing, and unlinking the source files.
    pub fn move_relation_tablespace(
        &self,
        disk: &DiskManager,
        src: RelFileLocator,
        dst_spc_oid: Oid,
    ) -> Result<RelFileLocator, TablespaceError> {
        if self.get_by_oid(dst_spc_oid)?.is_none() {
            return Err(TablespaceError::NotFound(dst_spc_oid.to_string()));
        }
        if src.spc_oid == dst_spc_oid {
            return Ok(src);
        }

        let dst = RelFileLocator::new(dst_spc_oid, src.db_oid, src.rel_number);
        let forks = [
            ForkNumber::Main,
            ForkNumber::Fsm,
            ForkNumber::Vm,
            ForkNumber::Init,
        ];

        fs::create_dir_all(dst.parent_dir(&self.pg_data))?;

        for fork in forks {
            if !disk.exists(src, fork) {
                continue;
            }
            let src_paths = disk.segment_paths(src, fork)?;
            for (seg_idx, src_path) in src_paths.iter().enumerate() {
                let seg = u32::try_from(seg_idx).expect("segment index fits in u32");
                let dst_path = dst.segment_path(&self.pg_data, fork, seg);
                fs::copy(src_path, &dst_path)?;
            }
            disk.sync(dst, fork)?;
            disk.unlink(src, fork)?;
        }

        Ok(dst)
    }

    fn load_user_entries(&self) -> Result<Vec<TablespaceEntry>, TablespaceError> {
        let path = self.catalog_path();
        if !path.exists() {
            return Ok(Vec::new());
        }
        let text = fs::read_to_string(path)?;
        let mut entries = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = trimmed.split('\t').collect();
            if parts.len() < 3 {
                continue;
            }
            let Ok(oid) = parts[0].parse::<Oid>() else {
                continue;
            };
            let name = parts[1].to_string();
            let location = PathBuf::from(parts[2]);
            let mut options = TablespaceOptions::default();
            if let Some(opt_str) = parts.get(3) {
                for kv in opt_str.split(',').filter(|s| !s.is_empty()) {
                    if let Some((k, v)) = kv.split_once('=') {
                        let _ = options.set_kv(k, v);
                    }
                }
            }
            entries.push(TablespaceEntry {
                oid,
                name,
                location: Some(location),
                options,
            });
        }
        Ok(entries)
    }

    fn save_user_entries(&self, entries: &[TablespaceEntry]) -> Result<(), TablespaceError> {
        fs::create_dir_all(self.pg_data.join("global"))?;
        let mut out = String::from("# oid\tname\tlocation\toptions\n");
        for e in entries {
            let loc = e
                .location
                .as_ref()
                .map_or_else(String::new, |p| p.display().to_string());
            let opts = e.options.format_compact();
            let _ = writeln!(out, "{}\t{}\t{}\t{}", e.oid, e.name, loc, opts);
        }
        let tmp_path = self.pg_data.join("global").join("pg_tablespace.tmp");
        fs::write(&tmp_path, out)?;
        fs::rename(&tmp_path, self.catalog_path())?;
        Ok(())
    }
}

fn validate_user_tablespace_name(name: &str) -> Result<(), TablespaceError> {
    if name.is_empty() || name.chars().any(char::is_whitespace) {
        return Err(TablespaceError::ReservedName(name.to_string()));
    }
    if name.starts_with("pg_") {
        return Err(TablespaceError::ReservedName(name.to_string()));
    }
    Ok(())
}

fn dir_contains_files(dir: &Path) -> io::Result<bool> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            return Ok(true);
        }
        if path.is_dir() && dir_contains_files(&path)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn dir_total_bytes(dir: &Path) -> io::Result<u64> {
    let mut total = 0u64;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::metadata(&path)?;
        if meta.is_file() {
            total += meta.len();
        } else if meta.is_dir() {
            total += dir_total_bytes(&path)?;
        }
    }
    Ok(total)
}
