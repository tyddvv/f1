//! Integration tests for `disk_manager`, relfile paths, and 8 KiB slotted pages.

use disk_manager::{
    DiskManager, ForkNumber, ItemFlags, ItemId, ItemPointer, Page, PageError, RelFileLocator,
    BLCKSZ, ITEM_ID_SIZE, PAGE_HEADER_SIZE, TEMPLATE1_DB_OID,
};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_pg_data(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("pg_dm_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn relfile_paths_match_postgres_layout() {
    let pg_data = PathBuf::from("/pgdata");
    let main_rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 6783);
    assert_eq!(
        main_rel.segment_path(&pg_data, ForkNumber::Main, 0),
        PathBuf::from("/pgdata/base/1/6783")
    );
    assert_eq!(
        main_rel.segment_path(&pg_data, ForkNumber::Main, 1),
        PathBuf::from("/pgdata/base/1/6783.1")
    );
    assert_eq!(
        main_rel.segment_path(&pg_data, ForkNumber::Fsm, 0),
        PathBuf::from("/pgdata/base/1/6783_fsm")
    );
    assert_eq!(
        main_rel.segment_path(&pg_data, ForkNumber::Vm, 2),
        PathBuf::from("/pgdata/base/1/6783_vm.2")
    );

    let global_rel = RelFileLocator::global_tablespace(1262);
    assert_eq!(
        global_rel.segment_path(&pg_data, ForkNumber::Main, 0),
        PathBuf::from("/pgdata/global/1262")
    );

    let custom_rel = RelFileLocator::new(20000, 16384, 5555);
    assert_eq!(
        custom_rel.segment_path(&pg_data, ForkNumber::Main, 0),
        PathBuf::from("/pgdata/pg_tblspc/20000/PG_16_202307071/16384/5555")
    );
}

#[test]
fn slotted_page_roundtrip_and_checksum() {
    let mut page = Page::new();
    let hdr = page.header();
    assert_eq!(hdr.pd_lower as usize, PAGE_HEADER_SIZE);
    assert_eq!(hdr.pd_upper as usize, BLCKSZ);
    assert_eq!(page.free_space(), BLCKSZ - PAGE_HEADER_SIZE);

    let o1 = page.add_item(b"hello").unwrap();
    let o2 = page.add_item(b"postgres").unwrap();
    assert_eq!(o1, 1);
    assert_eq!(o2, 2);
    assert_eq!(page.item_count(), 2);
    assert_eq!(
        page.header().pd_lower as usize,
        PAGE_HEADER_SIZE + 2 * ITEM_ID_SIZE
    );
    assert_eq!(page.get_item(o1), Some(b"hello".as_slice()));
    assert_eq!(page.get_item(o2), Some(b"postgres".as_slice()));

    page.set_checksum();
    assert!(page.verify_checksum());

    page.delete_item(o1).unwrap();
    assert_eq!(page.get_item(o1), None);
    assert_eq!(page.item_id(o1).unwrap().lp_flags, ItemFlags::Dead);
    assert!(!page.verify_checksum());
}

#[test]
fn item_id_bit_packing() {
    let id = ItemId {
        lp_off: 8120,
        lp_flags: ItemFlags::Normal,
        lp_len: 72,
    };
    assert_eq!(ItemId::unpack(id.pack()), id);
}

#[test]
fn page_reports_full_error() {
    let mut page = Page::new();
    let big = vec![1u8; 5000];
    page.add_item(&big).unwrap();
    let err = page.add_item(&big).unwrap_err();
    assert!(matches!(err, PageError::NotEnoughSpace { .. }));
}

#[test]
fn disk_manager_multi_segment_and_tuples() {
    let pg_data = temp_pg_data("multi_seg");
    let dm = DiskManager::with_relseg_size(&pg_data, 2);
    dm.init_layout().unwrap();

    let rel = RelFileLocator::default_tablespace(1, 6783);
    dm.create_relation(rel, ForkNumber::Main).unwrap();
    assert!(dm.exists(rel, ForkNumber::Main));
    assert_eq!(dm.nblocks(rel, ForkNumber::Main).unwrap(), 0);

    // Insert 3 large tuples (5 KiB each): each requires its own 8 KiB page,
    // so with relseg_size=2 we get segment 0 (2 blocks) and segment 1 (1 block).
    let mut expected = Vec::new();
    for i in 0..3u8 {
        let payload = vec![i + 1; 5000];
        let ctid = dm.insert_tuple(rel, ForkNumber::Main, &payload).unwrap();
        assert_eq!(
            ctid,
            ItemPointer {
                block: i as u32,
                offset: 1
            }
        );
        expected.push((ctid, payload));
    }

    assert_eq!(dm.nblocks(rel, ForkNumber::Main).unwrap(), 3);
    let paths = dm.segment_paths(rel, ForkNumber::Main).unwrap();
    assert_eq!(paths.len(), 2);
    assert!(paths[0].ends_with("base/1/6783"));
    assert!(paths[1].ends_with("base/1/6783.1"));

    // Read back through a fresh DiskManager instance (cold fd cache).
    let reader = DiskManager::with_relseg_size(&pg_data, 2);
    for (ctid, payload) in expected {
        let got = reader
            .read_tuple(rel, ForkNumber::Main, ctid)
            .unwrap()
            .unwrap();
        assert_eq!(got, payload);
    }

    reader.unlink(rel, ForkNumber::Main).unwrap();
    assert!(!reader.exists(rel, ForkNumber::Main));
    assert_eq!(reader.open_fd_count(), 0);

    fs::remove_dir_all(&pg_data).unwrap();
}
