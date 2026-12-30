//! Integration tests for PostgreSQL-style Tablespaces
//! (`pg_tablespace` catalog, `$PGDATA/pg_tblspc/<oid>` POSIX symlinks,
//! `TABLESPACE_VERSION_DIRECTORY`, `CREATE`/`DROP`/`ALTER TABLESPACE`,
//! and `ALTER TABLE ... SET TABLESPACE` cross-disk file migration).

use disk_manager::{
    DiskManager, ForkNumber, RelFileLocator, TablespaceError, TablespaceManager,
    DEFAULT_TABLESPACE_OID, FIRST_USER_TABLESPACE_OID, GLOBAL_TABLESPACE_OID,
    TABLESPACE_VERSION_DIRECTORY, TEMPLATE1_DB_OID,
};
use std::fs;
use std::path::PathBuf;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("f1_tblspc_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn create_symlink_store_relation_move_across_disks_and_drop() {
    let root = temp_dir("lifecycle");
    let pgdata = root.join("pg_data");
    let ssd_mount = root.join("mnt_nvme_ssd");
    let hdd_mount = root.join("mnt_cold_hdd");
    fs::create_dir_all(&ssd_mount).expect("create ssd mount");
    fs::create_dir_all(&hdd_mount).expect("create hdd mount");

    let disk = DiskManager::new(&pgdata);
    disk.init_layout().expect("init layout");
    let ts_mgr = TablespaceManager::new(&pgdata);

    // Built-in system tablespaces always exist (`pg_default = 1663`, `pg_global = 1664`).
    let initial = ts_mgr.list().expect("list initial");
    assert_eq!(initial.len(), 2);
    assert_eq!(initial[0].oid, DEFAULT_TABLESPACE_OID);
    assert_eq!(initial[1].oid, GLOBAL_TABLESPACE_OID);

    // Reserved `pg_` prefix is rejected.
    assert!(matches!(
        ts_mgr.create_tablespace("pg_custom", &ssd_mount),
        Err(TablespaceError::ReservedName(_))
    ));

    // Create two custom tablespaces backed by separate external mount directories.
    let ssd_ts = ts_mgr
        .create_tablespace("fast_ssd", &ssd_mount)
        .expect("create fast_ssd");
    let hdd_ts = ts_mgr
        .create_tablespace("cold_hdd", &hdd_mount)
        .expect("create cold_hdd");
    assert_eq!(ssd_ts.oid, FIRST_USER_TABLESPACE_OID);
    assert_eq!(hdd_ts.oid, FIRST_USER_TABLESPACE_OID + 1);

    // Verify real POSIX symlink `$PGDATA/pg_tblspc/<oid> -> <mount>` and version dir.
    let ssd_link = ts_mgr.symlink_path(ssd_ts.oid);
    assert!(fs::symlink_metadata(&ssd_link)
        .expect("symlink meta")
        .file_type()
        .is_symlink());
    assert_eq!(fs::read_link(&ssd_link).expect("read_link"), ssd_mount);
    assert!(ssd_mount.join(TABLESPACE_VERSION_DIRECTORY).is_dir());

    // Tune per-tablespace I/O options (`ALTER TABLESPACE fast_ssd SET (...)`).
    let tuned = ts_mgr
        .set_option("fast_ssd", "random_page_cost", "1.1")
        .expect("set random_page_cost");
    assert_eq!(tuned.options.random_page_cost, Some(1.1));
    let tuned = ts_mgr
        .set_option("fast_ssd", "effective_io_concurrency", "200")
        .expect("set effective_io_concurrency");
    assert_eq!(tuned.options.effective_io_concurrency, Some(200));

    // Create a relation directly on `fast_ssd` and insert tuples via `DiskManager`.
    let rel_on_ssd = RelFileLocator::new(ssd_ts.oid, TEMPLATE1_DB_OID, 50001);
    let ctid = disk
        .insert_tuple(rel_on_ssd, ForkNumber::Main, b"hot_ssd_tuple")
        .expect("insert on ssd");

    // Verify physical file actually landed on `ssd_mount/PG_16_202307071/1/50001`!
    let physical_file = ssd_mount
        .join(TABLESPACE_VERSION_DIRECTORY)
        .join("1")
        .join("50001");
    assert!(
        physical_file.is_file(),
        "expected file at {}",
        physical_file.display()
    );
    assert!(ts_mgr.tablespace_size_bytes(ssd_ts.oid).expect("size") >= 8192);

    // `DROP TABLESPACE fast_ssd` MUST fail while relation 50001 still lives there!
    assert!(matches!(
        ts_mgr.drop_tablespace("fast_ssd"),
        Err(TablespaceError::NotEmpty(_))
    ));

    // `ALTER TABLE 50001 SET TABLESPACE cold_hdd` moves all forks & segments across disks!
    let rel_on_hdd = ts_mgr
        .move_relation_tablespace(&disk, rel_on_ssd, hdd_ts.oid)
        .expect("move relation to cold_hdd");
    assert_eq!(rel_on_hdd.spc_oid, hdd_ts.oid);
    assert!(
        !physical_file.exists(),
        "source file must be unlinked after move"
    );
    assert!(hdd_mount
        .join(TABLESPACE_VERSION_DIRECTORY)
        .join("1")
        .join("50001")
        .is_file());

    // Data is intact on `cold_hdd` and `locate_relation` finds it automatically.
    assert_eq!(
        ts_mgr
            .locate_relation(TEMPLATE1_DB_OID, 50001)
            .expect("locate"),
        Some(rel_on_hdd)
    );
    let read_back = disk
        .read_tuple(rel_on_hdd, ForkNumber::Main, ctid)
        .expect("read back")
        .expect("tuple exists");
    assert_eq!(read_back, b"hot_ssd_tuple");

    // Rename `fast_ssd` -> `nvme_pool` and then drop it now that it is empty!
    let renamed = ts_mgr
        .rename_tablespace("fast_ssd", "nvme_pool")
        .expect("rename");
    assert_eq!(renamed.name, "nvme_pool");
    assert_eq!(
        ts_mgr.drop_tablespace("nvme_pool").expect("drop"),
        ssd_ts.oid
    );
    assert!(fs::symlink_metadata(&ssd_link).is_err());

    // System tablespaces cannot be dropped.
    assert!(matches!(
        ts_mgr.drop_tablespace("pg_default"),
        Err(TablespaceError::SystemTablespace(_))
    ));

    let _ = fs::remove_dir_all(&root);
}
