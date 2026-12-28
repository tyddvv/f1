//! Integration tests for the PostgreSQL-style Free Space Map (`_fsm` fork).

use disk_manager::{
    fsm_cat_to_avail, fsm_space_avail_to_cat, fsm_space_needed_to_cat, get_page_with_free_space,
    get_recorded_free_space, heap_block_to_fsm_location, rebuild_fsm, record_page_with_free_space,
    DiskManager, ForkNumber, FsmPage, ItemPointer, Page, RelFileLocator, BLCKSZ, FSM_CAT_STEP,
    FSM_LEAF_NODES_PER_PAGE, MAX_TUPLE_SIZE,
};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_pg_data(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("pg_fsm_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn fsm_category_quantization_is_conservative() {
    assert_eq!(FSM_CAT_STEP, 32);

    // Available space rounds DOWN so FSM never overestimates.
    assert_eq!(fsm_space_avail_to_cat(0), 0);
    assert_eq!(fsm_space_avail_to_cat(31), 0);
    assert_eq!(fsm_space_avail_to_cat(32), 1);
    assert_eq!(fsm_space_avail_to_cat(63), 1);
    assert_eq!(fsm_space_avail_to_cat(64), 2);
    assert_eq!(fsm_space_avail_to_cat(BLCKSZ), 255);

    // Needed space rounds UP so any page with avail_cat >= needed_cat fits.
    assert_eq!(fsm_space_needed_to_cat(0), 1);
    assert_eq!(fsm_space_needed_to_cat(1), 1);
    assert_eq!(fsm_space_needed_to_cat(32), 1);
    assert_eq!(fsm_space_needed_to_cat(33), 2);
    assert_eq!(fsm_space_needed_to_cat(64), 2);
    assert_eq!(fsm_space_needed_to_cat(8160), 255);
    assert_eq!(fsm_space_needed_to_cat(8168), 255);

    // Lower-bound conversion matches step size.
    assert_eq!(fsm_cat_to_avail(0), 0);
    assert_eq!(fsm_cat_to_avail(10), 320);
    assert_eq!(fsm_cat_to_avail(255), 8160);
}

#[test]
fn fsm_page_binary_max_tree_search_and_update() {
    let mut fsm = FsmPage::new();
    assert_eq!(fsm.root_avail(), 0);
    assert_eq!(fsm.search_avail(1), None);

    let last_slot = FSM_LEAF_NODES_PER_PAGE - 1;
    assert!(fsm.set_avail(100, 40));
    assert!(!fsm.set_avail(100, 40)); // idempotent write returns false
    assert!(fsm.set_avail(last_slot, 120));
    assert!(fsm.set_avail(5, 80));

    assert_eq!(fsm.root_avail(), 120);
    assert_eq!(fsm.get_avail(5), 80);
    assert_eq!(fsm.get_avail(100), 40);
    assert_eq!(fsm.get_avail(last_slot), 120);

    // Search returns lowest-numbered slot satisfying min_cat.
    assert_eq!(fsm.search_avail(30), Some(5));
    assert_eq!(fsm.search_avail(80), Some(5));
    assert_eq!(fsm.search_avail(81), Some(last_slot as u16));
    assert_eq!(fsm.search_avail(121), None);

    // Lowering the max leaf propagates the new max (80) to the root.
    assert!(fsm.set_avail(last_slot, 10));
    assert_eq!(fsm.root_avail(), 80);
    assert_eq!(fsm.search_avail(81), None);
    assert_eq!(fsm.search_avail(80), Some(5));
}

#[test]
fn insert_tuple_reuses_earlier_page_via_fsm() {
    let pg_data = temp_pg_data("reuse_earlier");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();

    let rel = RelFileLocator::default_tablespace(1, 7001);

    // 1. Insert 5000 B -> lands on page 0 (leaves ~3164 B free).
    let ctid0 = dm
        .insert_tuple(rel, ForkNumber::Main, &vec![b'A'; 5000])
        .unwrap();
    assert_eq!(
        ctid0,
        ItemPointer {
            block: 0,
            offset: 1
        }
    );

    // 2. Insert 5000 B -> won't fit on page 0 -> extends to page 1 (leaves ~3164 B free).
    let ctid1 = dm
        .insert_tuple(rel, ForkNumber::Main, &vec![b'B'; 5000])
        .unwrap();
    assert_eq!(
        ctid1,
        ItemPointer {
            block: 1,
            offset: 1
        }
    );
    assert_eq!(dm.nblocks(rel, ForkNumber::Main).unwrap(), 2);

    // 3. Insert 1000 B -> FSM should route it back to page 0 instead of page 1!
    let ctid2 = dm
        .insert_tuple(rel, ForkNumber::Main, &vec![b'C'; 1000])
        .unwrap();
    assert_eq!(
        ctid2,
        ItemPointer {
            block: 0,
            offset: 2
        }
    );
    assert_eq!(dm.nblocks(rel, ForkNumber::Main).unwrap(), 2);

    // 4. Verify _fsm fork exists on disk, checksum is valid, and recorded free space matches.
    assert!(dm.exists(rel, ForkNumber::Fsm));
    let fsm_raw = dm.read_page(rel, ForkNumber::Fsm, 0).unwrap();
    assert!(fsm_raw.verify_checksum());

    let page0 = dm.read_page(rel, ForkNumber::Main, 0).unwrap();
    let expected_cat_bytes = fsm_cat_to_avail(fsm_space_avail_to_cat(page0.free_space()));
    assert_eq!(
        get_recorded_free_space(&dm, rel, 0).unwrap(),
        expected_cat_bytes
    );

    // 5. Insert 2500 B -> page 0 now only has ~2160 B free, so FSM routes it to page 1!
    let ctid3 = dm
        .insert_tuple(rel, ForkNumber::Main, &vec![b'D'; 2500])
        .unwrap();
    assert_eq!(
        ctid3,
        ItemPointer {
            block: 1,
            offset: 2
        }
    );
    assert_eq!(dm.nblocks(rel, ForkNumber::Main).unwrap(), 2);

    fs::remove_dir_all(&pg_data).unwrap();
}

#[test]
fn insert_tuple_heals_stale_fsm_entry() {
    let pg_data = temp_pg_data("stale_fsm");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();

    let rel = RelFileLocator::default_tablespace(1, 7002);

    // Insert a small tuple on page 0 (FSM records ~8000 B free).
    dm.insert_tuple(rel, ForkNumber::Main, b"initial").unwrap();

    // Bypass insert_tuple and fill page 0 directly without updating `_fsm`.
    let mut page0 = dm.read_page(rel, ForkNumber::Main, 0).unwrap();
    page0.add_item(&vec![b'Z'; 7500]).unwrap();
    page0.set_checksum();
    dm.write_page(rel, ForkNumber::Main, 0, &page0).unwrap();

    // FSM still thinks page 0 has ~8000 B free, so it suggests block 0 first.
    assert_eq!(get_page_with_free_space(&dm, rel, 2000).unwrap(), Some(0));

    // insert_tuple should detect NotEnoughSpace on block 0, heal `_fsm`, and extend to block 1.
    let ctid = dm
        .insert_tuple(rel, ForkNumber::Main, &vec![b'Q'; 2000])
        .unwrap();
    assert_eq!(
        ctid,
        ItemPointer {
            block: 1,
            offset: 1
        }
    );

    // FSM now reflects page 0's real low free space and no longer suggests it for 2000 B.
    let healed_free = get_recorded_free_space(&dm, rel, 0).unwrap();
    assert!(healed_free < 1000);
    assert_eq!(get_page_with_free_space(&dm, rel, 2000).unwrap(), Some(1));

    fs::remove_dir_all(&pg_data).unwrap();
}

#[test]
fn rebuild_fsm_and_multi_page_fsm_addressing() {
    let pg_data = temp_pg_data("rebuild_and_multi");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();

    let rel = RelFileLocator::default_tablespace(1, 7003);
    dm.create_relation(rel, ForkNumber::Main).unwrap();

    // Write two pages directly without creating `_fsm`.
    let mut p0 = Page::new();
    p0.add_item(&vec![1u8; 7000]).unwrap();
    p0.set_checksum();
    dm.extend_page(rel, ForkNumber::Main, 0, &p0).unwrap();

    let mut p1 = Page::new();
    p1.add_item(&vec![2u8; 1000]).unwrap();
    p1.set_checksum();
    dm.extend_page(rel, ForkNumber::Main, 1, &p1).unwrap();

    assert!(!dm.exists(rel, ForkNumber::Fsm));
    rebuild_fsm(&dm, rel).unwrap();
    assert!(dm.exists(rel, ForkNumber::Fsm));

    // Searching for 3000 B should skip page 0 (~1164 B free) and return page 1 (~7164 B free).
    assert_eq!(get_page_with_free_space(&dm, rel, 3000).unwrap(), Some(1));

    // Verify multi-FSM-page rollover: heap block 4070 maps to FSM page 1, slot 1.
    let rel2 = RelFileLocator::default_tablespace(1, 7004);
    let far_block = FSM_LEAF_NODES_PER_PAGE as u32 + 1;
    assert_eq!(heap_block_to_fsm_location(far_block), (1, 1));

    record_page_with_free_space(&dm, rel2, far_block, 4096).unwrap();
    assert_eq!(dm.nblocks(rel2, ForkNumber::Fsm).unwrap(), 2);
    assert_eq!(
        get_page_with_free_space(&dm, rel2, 4000).unwrap(),
        Some(far_block)
    );
    assert_eq!(get_recorded_free_space(&dm, rel2, far_block).unwrap(), 4096);

    // Reject oversized tuple cleanly without mutating anything.
    let err = dm
        .insert_tuple(rel, ForkNumber::Main, &vec![0u8; MAX_TUPLE_SIZE + 1])
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    fs::remove_dir_all(&pg_data).unwrap();
}
