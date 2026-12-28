//! Concurrency and latch-telemetry tests verifying PostgreSQL `LWLock` usage
//! across `BufTable`, `BufferBlocks`, `DsHash`, `HashIndex`, and `BTreeIndex`.

use access::btree::BTreeIndex;
use access::hash::{DsHash, HashIndex, DSHASH_NUM_PARTITIONS};
use buffer::BufferPoolManager;
use disk_manager::{DiskManager, ItemPointer, RelFileLocator};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("f1_access_latch_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn dshash_exercises_partition_lwlocks_under_concurrent_rw() {
    let table = Arc::new(DsHash::<u64, u64>::new());
    let threads = 8u64;
    let per_thread = 500u64;
    let barrier = Arc::new(Barrier::new(threads as usize));

    let mut handles = Vec::new();
    for tid in 0..threads {
        let table = Arc::clone(&table);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            let base = tid * per_thread;
            for k in base..base + per_thread {
                table.insert(k, k * 3);
                assert_eq!(table.get_cloned(&k), Some(k * 3));
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(table.len(), (threads * per_thread) as usize);
    let total_fast: u64 = (0..DSHASH_NUM_PARTITIONS)
        .map(|p| table.partition_latch(p).stats().fast_acquires)
        .sum();
    assert!(
        total_fast > 0,
        "expected DsHash partition LWLocks to record fast-path acquires"
    );
}

#[test]
fn hash_index_concurrent_splits_and_readers_with_lwlocks() {
    let dir = temp_dir("hash_concurrent");
    let bpm = BufferPoolManager::new(DiskManager::new(&dir), 128);
    let locator = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 7001,
    };

    // Low fill_factor (16) forces frequent Linear Hash splits during writes.
    let index = HashIndex::create(&bpm, locator, 16).unwrap();

    // Pre-populate 100 keys that readers continuously verify during concurrent splits.
    for i in 0..100u32 {
        let key = format!("stable_{i:04}");
        let ctid = ItemPointer {
            block: 0,
            offset: (i + 1) as u16,
        };
        index.insert(key.as_bytes(), ctid).unwrap();
    }

    let barrier = Barrier::new(6);
    thread::scope(|s| {
        // 2 writer threads inserting 150 keys each (triggering splits + overflow chains).
        for w in 0..2u32 {
            let idx = &index;
            let b = &barrier;
            s.spawn(move || {
                b.wait();
                for i in 0..150u32 {
                    let key = format!("writer_{w}_{i:04}");
                    let ctid = ItemPointer {
                        block: w + 1,
                        offset: (i + 1) as u16,
                    };
                    idx.insert(key.as_bytes(), ctid).unwrap();
                }
            });
        }

        // 4 reader threads concurrently searching stable keys while splits occur.
        for _ in 0..4 {
            let idx = &index;
            let b = &barrier;
            s.spawn(move || {
                b.wait();
                for i in 0..100u32 {
                    let key = format!("stable_{i:04}");
                    let expected = ItemPointer {
                        block: 0,
                        offset: (i + 1) as u16,
                    };
                    let hits = idx.search(key.as_bytes()).unwrap();
                    assert!(
                        hits.contains(&expected),
                        "concurrent reader missed {key} during split"
                    );
                }
            });
        }
    });

    let meta = index.read_meta().unwrap();
    assert_eq!(meta.num_tuples, 400);
    assert!(meta.max_bucket > 1, "expected linear hash splits to occur");
    assert!(index.meta_latch().stats().fast_acquires > 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nbtree_concurrent_inserts_splits_and_range_scans_with_lwlocks() {
    let dir = temp_dir("nbtree_concurrent");
    let bpm = BufferPoolManager::new(DiskManager::new(&dir), 256);
    let locator = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 8001,
    };

    let btree = BTreeIndex::create(&bpm, locator).unwrap();

    // Pre-insert 120 seed keys so tree starts with populated leaves.
    for i in 0..120u32 {
        let key = format!("seed_{i:05}");
        let ctid = ItemPointer {
            block: 0,
            offset: (i + 1) as u16,
        };
        btree.insert(key.as_bytes(), ctid).unwrap();
    }

    let barrier = Barrier::new(5);
    thread::scope(|s| {
        // 2 concurrent writer threads inserting keys that trigger leaf & internal splits.
        for w in 0..2u32 {
            let tree = &btree;
            let b = &barrier;
            s.spawn(move || {
                b.wait();
                for i in 0..200u32 {
                    let key = format!("k_{w}_{i:05}_padding_for_splits");
                    let ctid = ItemPointer {
                        block: w + 1,
                        offset: (i + 1) as u16,
                    };
                    tree.insert(key.as_bytes(), ctid).unwrap();
                }
            });
        }

        // 3 concurrent reader threads performing point lookups and range scans with
        // Lehman-Yao BufferContent LWLock coupling.
        for _ in 0..3 {
            let tree = &btree;
            let b = &barrier;
            s.spawn(move || {
                b.wait();
                for i in 0..120u32 {
                    let key = format!("seed_{i:05}");
                    let expected = ItemPointer {
                        block: 0,
                        offset: (i + 1) as u16,
                    };
                    let hits = tree.search(key.as_bytes()).unwrap();
                    assert!(hits.contains(&expected));
                }
                let range = tree
                    .range_scan(Some(b"seed_00010"), Some(b"seed_00050"))
                    .unwrap();
                assert_eq!(range.len(), 41);
            });
        }
    });

    // Verify all 520 keys are present in strict sorted order.
    let all = btree.range_scan(None, None).unwrap();
    assert_eq!(all.len(), 520);
    for pair in all.windows(2) {
        assert!(pair[0].0 <= pair[1].0);
    }

    // Verify BufferBlocks content LWLocks and BTree extension LWLock were exercised.
    let content_fast: u64 = (0..bpm.blocks().len())
        .map(|id| bpm.blocks().latch(id).stats().fast_acquires)
        .sum();
    assert!(content_fast > 0);
    assert!(btree.extension_latch().stats().fast_acquires > 0);

    let _ = fs::remove_dir_all(&dir);
}
