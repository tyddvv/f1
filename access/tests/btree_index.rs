//! Integration tests for PostgreSQL-style Lehman-Yao B-link tree (`access::btree`).

use access::btree::{
    BTreeError, BTreeIndex, BTREE_VERSION, INVALID_BLOCK, MAX_KEY_SIZE,
};
use access::btree::page::{decode_leaf_page, read_opaque};
use buffer::{BufferPoolManager, BufferTag};
use disk_manager::{DiskManager, ForkNumber, ItemPointer, RelFileLocator};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("f1_access_btree_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn btree_basic_insert_search_delete_and_duplicates() {
    let pg_data = temp_dir("basic");
    let locator = RelFileLocator::default_tablespace(1, 5001);

    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();
    let bpm = BufferPoolManager::new(dm, 32);
    let tree = BTreeIndex::create(&bpm, locator).unwrap();

    let meta = tree.read_meta().unwrap();
    assert_eq!(meta.version, BTREE_VERSION);
    assert_eq!(meta.level, 0);
    assert_eq!(meta.num_tuples, 0);

    let c1 = ItemPointer { block: 1, offset: 1 };
    let c2 = ItemPointer { block: 1, offset: 2 };
    let c3 = ItemPointer { block: 2, offset: 5 };

    tree.insert(b"banana", c1).unwrap();
    tree.insert(b"apple", c2).unwrap();
    tree.insert(b"banana", c3).unwrap();
    // Duplicate exact (key, ctid) is a no-op.
    tree.insert(b"banana", c1).unwrap();

    assert_eq!(tree.read_meta().unwrap().num_tuples, 3);
    assert_eq!(tree.search(b"apple").unwrap(), vec![c2]);
    assert_eq!(tree.search(b"banana").unwrap(), vec![c1, c3]);
    assert_eq!(tree.search(b"cherry").unwrap(), Vec::<ItemPointer>::new());

    // Reject oversized keys cleanly.
    let huge = vec![b'x'; MAX_KEY_SIZE + 1];
    assert!(matches!(
        tree.insert(&huge, c1),
        Err(BTreeError::KeyTooLarge { .. })
    ));

    // Delete one of the duplicate entries.
    assert!(tree.delete(b"banana", c1).unwrap());
    assert!(!tree.delete(b"banana", c1).unwrap());
    assert_eq!(tree.search(b"banana").unwrap(), vec![c3]);
    assert_eq!(tree.read_meta().unwrap().num_tuples, 2);

    tree.verify_invariants().unwrap();
    fs::remove_dir_all(&pg_data).unwrap();
}

#[test]
fn btree_multi_level_splits_range_scans_and_persistence() {
    let pg_data = temp_dir("multilevel");
    let locator = RelFileLocator::default_tablespace(1, 5002);

    // Use 400-byte keys so ~18 entries fit per leaf and ~18 separators per internal
    // page -> 500 entries guarantees >= 25 leaves and a height-3 tree (level >= 2).
    let count = 500u32;
    let make_key = |i: u32| -> Vec<u8> {
        let mut k = format!("k-{i:06}-").into_bytes();
        k.resize(400, b'a');
        k
    };

    {
        let dm = DiskManager::new(&pg_data);
        dm.init_layout().unwrap();
        let bpm = BufferPoolManager::new(dm, 128);
        let tree = BTreeIndex::create(&bpm, locator).unwrap();

        // Insert in scrambled order to exercise both left, middle, and right splits.
        for step in 0..count {
            let i = (step * 173 + 29) % count;
            let key = make_key(i);
            let ctid = ItemPointer {
                block: i / 10,
                offset: (i % 10 + 1) as u16,
            };
            tree.insert(&key, ctid).unwrap();
        }

        let meta = tree.read_meta().unwrap();
        assert_eq!(meta.num_tuples, u64::from(count));
        assert!(
            meta.level >= 2,
            "expected multi-level internal splits (level >= 2), got level {}",
            meta.level
        );

        tree.verify_invariants().unwrap();

        // Forward and reverse range scan over [100, 250].
        let start = make_key(100);
        let end = make_key(250);
        let forward = tree.range_scan(Some(&start), Some(&end)).unwrap();
        assert_eq!(forward.len(), 151);
        for (idx, (k, ctid)) in forward.iter().enumerate() {
            let expected_i = 100 + idx as u32;
            assert_eq!(k, &make_key(expected_i));
            assert_eq!(
                *ctid,
                ItemPointer {
                    block: expected_i / 10,
                    offset: (expected_i % 10 + 1) as u16,
                }
            );
        }

        let reverse = tree.reverse_range_scan(Some(&start), Some(&end)).unwrap();
        let mut forward_reversed = forward.clone();
        forward_reversed.reverse();
        assert_eq!(reverse, forward_reversed);

        // Full unbounded forward & reverse scans.
        let full_fwd = tree.range_scan(None, None).unwrap();
        let full_rev = tree.reverse_range_scan(None, None).unwrap();
        assert_eq!(full_fwd.len(), count as usize);
        let mut expected_rev = full_fwd;
        expected_rev.reverse();
        assert_eq!(full_rev, expected_rev);

        // Delete every 3rd key and re-verify invariants.
        for i in (0..count).step_by(3) {
            let ctid = ItemPointer {
                block: i / 10,
                offset: (i % 10 + 1) as u16,
            };
            assert!(tree.delete(&make_key(i), ctid).unwrap());
        }
        tree.verify_invariants().unwrap();

        bpm.flush_all().unwrap();
    }

    // Re-open from disk with a tiny buffer pool (forces eviction/re-reading).
    {
        let dm = DiskManager::new(&pg_data);
        let bpm = BufferPoolManager::new(dm, 16);
        let tree = BTreeIndex::open(&bpm, locator).unwrap();
        tree.verify_invariants().unwrap();

        for i in 0..count {
            let found = tree.search(&make_key(i)).unwrap();
            if i % 3 == 0 {
                assert!(found.is_empty(), "deleted key {i} should not be found");
            } else {
                let expected = ItemPointer {
                    block: i / 10,
                    offset: (i % 10 + 1) as u16,
                };
                assert_eq!(found, vec![expected]);
            }
        }
    }

    fs::remove_dir_all(&pg_data).unwrap();
}

#[test]
fn btree_duplicate_keys_spanning_multiple_leaf_pages() {
    let pg_data = temp_dir("dup_span");
    let locator = RelFileLocator::default_tablespace(1, 5003);

    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();
    let bpm = BufferPoolManager::new(dm, 64);
    let tree = BTreeIndex::create(&bpm, locator).unwrap();

    // Insert 120 identical 200-byte keys with distinct ctids -> spans multiple leaves.
    let dup_key = vec![b'D'; 200];
    for i in 0..120u32 {
        let ctid = ItemPointer {
            block: i,
            offset: 1,
        };
        tree.insert(&dup_key, ctid).unwrap();
    }
    // Surround with smaller and larger keys.
    tree.insert(&[b'A'; 200], ItemPointer { block: 999, offset: 1 })
        .unwrap();
    tree.insert(&[b'Z'; 200], ItemPointer { block: 999, offset: 2 })
        .unwrap();

    assert!(tree.read_meta().unwrap().level >= 1);
    tree.verify_invariants().unwrap();

    let results = tree.search(&dup_key).unwrap();
    assert_eq!(results.len(), 120);
    for (i, ctid) in results.iter().enumerate() {
        assert_eq!(
            *ctid,
            ItemPointer {
                block: i as u32,
                offset: 1,
            }
        );
    }

    fs::remove_dir_all(&pg_data).unwrap();
}

#[test]
fn btree_lehman_yao_high_keys_and_sibling_links() {
    let pg_data = temp_dir("blink_links");
    let locator = RelFileLocator::default_tablespace(1, 5004);

    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();
    let bpm = BufferPoolManager::new(dm, 128);
    let tree = BTreeIndex::create(&bpm, locator).unwrap();

    // Insert enough 250-byte keys to create multiple leaf pages and an internal root.
    let count = 150u32;
    for i in 0..count {
        let mut key = format!("key-{i:05}-").into_bytes();
        key.resize(250, b'z');
        let ctid = ItemPointer {
            block: i,
            offset: 1,
        };
        tree.insert(&key, ctid).unwrap();
    }

    let meta = tree.read_meta().unwrap();
    assert!(meta.level >= 1, "expected root split");
    tree.verify_invariants().unwrap();

    // Walk the leaf level directly via `btpo_next` starting from block 1 (original root leaf,
    // now the leftmost leaf) and verify Lehman-Yao high keys and bidirectional links.
    let mut cur_blk = 1u32;
    let mut prev_blk = INVALID_BLOCK;
    let mut visited_leaves = 0usize;
    let mut total_entries = 0usize;

    while cur_blk != INVALID_BLOCK {
        let tag = BufferTag::new(locator, ForkNumber::Main, cur_blk);
        let buf_id = bpm.read_buffer(tag).unwrap();
        let next_blk = {
            let guard = bpm.blocks().read(buf_id);
            let opaque = read_opaque(&guard);
            assert!(opaque.is_leaf());
            assert_eq!(opaque.btpo_prev, prev_blk);

            let leaf = decode_leaf_page(&guard).unwrap();
            total_entries += leaf.entries.len();

            if opaque.is_rightmost() {
                assert!(leaf.high_key.is_none());
            } else {
                let hk = leaf.high_key.as_ref().expect("non-rightmost leaf must have high key");
                assert!(
                    leaf.entries.last().unwrap() < hk,
                    "all leaf entries must be strictly < high_key"
                );
            }
            opaque.btpo_next
        };
        bpm.unpin_buffer(buf_id, false).unwrap();

        visited_leaves += 1;
        prev_blk = cur_blk;
        cur_blk = next_blk;
    }

    assert!(visited_leaves >= 4);
    assert_eq!(total_entries, count as usize);

    fs::remove_dir_all(&pg_data).unwrap();
}
