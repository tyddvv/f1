//! Integration tests verifying all five PostgreSQL-style hash table
//! implementations in `access::hash`.

use access::hash::{
    DsHash, DynaHash, HashIndex, HybridHashJoin, SimpleHash, DSHASH_NUM_PARTITIONS,
};
use buffer::BufferPoolManager;
use disk_manager::{DiskManager, ItemPointer, RelFileLocator};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("f1_access_hash_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn dynahash_incremental_splits_across_multiple_segments() {
    // Small segment size (4 buckets/segment) to force multi-segment allocation.
    let mut map = DynaHash::with_params(4, 1);
    assert_eq!(map.bucket_count(), 2);
    assert_eq!(map.segment_count(), 1);

    for i in 0..100u32 {
        assert_eq!(map.insert(i, i * 10), None);
    }

    assert_eq!(map.len(), 100);
    assert!(map.bucket_count() >= 50);
    assert!(map.segment_count() > 1);

    // Overwrite existing key returns previous value.
    assert_eq!(map.insert(42, 9999), Some(420));
    assert_eq!(map.get(&42), Some(&9999));

    // Verify every single key survives incremental bucket splits.
    for i in 0..100u32 {
        let expected = if i == 42 { 9999 } else { i * 10 };
        assert_eq!(map.get(&i), Some(&expected));
    }

    // Remove half the keys and verify remaining keys.
    for i in (0..100u32).step_by(2) {
        let expected = if i == 42 { 9999 } else { i * 10 };
        assert_eq!(map.remove(&i), Some(expected));
        assert_eq!(map.get(&i), None);
    }
    assert_eq!(map.len(), 50);
    for i in (1..100u32).step_by(2) {
        assert_eq!(map.get(&i), Some(&(i * 10)));
    }
}

#[test]
fn simplehash_robin_hood_and_backward_shift_deletion() {
    let mut map = SimpleHash::new();

    for i in 0..500u32 {
        assert_eq!(map.insert(i, format!("val-{i}")), None);
    }
    assert_eq!(map.len(), 500);

    // Robin Hood keeps max probe distance very small even near 90% load.
    assert!(map.max_probe_distance() < 16);

    // Heavy delete/re-insert churn verifies backward-shift deletion never breaks lookups.
    for i in 0..350u32 {
        assert_eq!(map.remove(&i), Some(format!("val-{i}")));
        assert_eq!(map.get(&i), None);
    }
    assert_eq!(map.len(), 150);

    for i in 350..500u32 {
        assert_eq!(
            map.get(&i).map(String::as_str),
            Some(format!("val-{i}").as_str())
        );
    }

    // Re-insert deleted keys with new values.
    for i in 0..350u32 {
        assert_eq!(map.insert(i, format!("new-{i}")), None);
    }
    assert_eq!(map.len(), 500);
    for i in 0..350u32 {
        assert_eq!(
            map.get(&i).map(String::as_str),
            Some(format!("new-{i}").as_str())
        );
    }
}

#[test]
fn dshash_concurrent_reads_writes_and_dynamic_growth() {
    let table = Arc::new(DsHash::<u64, u64>::new());
    assert_eq!(table.num_partitions(), DSHASH_NUM_PARTITIONS);
    let initial_buckets = table.total_buckets();

    let mut handles = Vec::new();
    for t in 0..8u64 {
        let tbl = Arc::clone(&table);
        handles.push(thread::spawn(move || {
            let base = t * 500;
            for k in base..base + 500 {
                tbl.insert(k, k * 3);
            }
            for k in base..base + 500 {
                assert_eq!(tbl.get_cloned(&k), Some(k * 3));
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(table.len(), 4000);
    // Partitions should have dynamically grown their bucket arrays.
    assert!(table.total_buckets() > initial_buckets);

    for k in 0..4000u64 {
        assert_eq!(table.with_value(&k, |v| *v), Some(k * 3));
    }
    assert_eq!(table.remove(&1234), Some(1234 * 3));
    assert_eq!(table.get_cloned(&1234), None);
    assert_eq!(table.len(), 3999);
}

#[test]
fn hybrid_hash_join_spills_to_disk_and_keeps_skew_keys_in_memory() {
    let spill_dir = temp_dir("hashjoin_spill");

    let mut skew_keys = HashSet::new();
    skew_keys.insert(b"hot_key".to_vec());

    // Tiny work_mem (256 bytes) forces multi-batch disk spilling!
    let mut join = HybridHashJoin::new(256, &spill_dir, skew_keys).unwrap();

    // Build side: 10 duplicate "hot_key" rows + 150 distinct keys.
    let mut expected_build: HashMap<Vec<u8>, Vec<Vec<u8>>> = HashMap::new();
    for i in 0..10u32 {
        let k = b"hot_key".to_vec();
        let p = format!("hot-build-{i}").into_bytes();
        join.build_row(k.clone(), p.clone()).unwrap();
        expected_build.entry(k).or_default().push(p);
    }
    for i in 0..150u32 {
        let k = format!("key-{i:04}").into_bytes();
        let p = format!("build-payload-{i:04}").into_bytes();
        join.build_row(k.clone(), p.clone()).unwrap();
        expected_build.entry(k).or_default().push(p);
    }

    // Probe side: 2 "hot_key" probes + every even key + 20 non-matching keys.
    let mut probe_rows = Vec::new();
    for i in 0..2u32 {
        probe_rows.push((b"hot_key".to_vec(), format!("hot-probe-{i}").into_bytes()));
    }
    for i in (0..150u32).step_by(2) {
        probe_rows.push((
            format!("key-{i:04}").into_bytes(),
            format!("probe-payload-{i:04}").into_bytes(),
        ));
    }
    for i in 1000..1020u32 {
        probe_rows.push((format!("miss-{i}").into_bytes(), b"nope".to_vec()));
    }

    let matches = join.probe(probe_rows.clone()).unwrap();
    let stats = join.stats();

    assert!(stats.num_batches > 1, "expected spilling into >1 batches");
    assert_eq!(stats.skew_rows, 10, "hot_key rows must stay in skew table");
    assert!(stats.spilled_build_rows > 0);
    assert!(stats.spilled_probe_rows > 0);

    // Compare against exact reference nested-loop join.
    let mut expected_pairs = Vec::new();
    for (pk, pp) in &probe_rows {
        if let Some(build_payloads) = expected_build.get(pk) {
            for bp in build_payloads {
                expected_pairs.push((pk.clone(), bp.clone(), pp.clone()));
            }
        }
    }
    expected_pairs.sort();

    let mut actual_pairs: Vec<_> = matches
        .into_iter()
        .map(|m| (m.key, m.build_payload, m.probe_payload))
        .collect();
    actual_pairs.sort();

    assert_eq!(actual_pairs, expected_pairs);
}

#[test]
fn on_disk_hash_index_splits_overflows_deletes_and_persists() {
    let pg_data = temp_dir("hash_index");
    let locator = RelFileLocator::default_tablespace(1, 9001);

    // 1. Create index with low fill_factor (20) to exercise Linear Hashing splits.
    {
        let dm = DiskManager::new(&pg_data);
        dm.init_layout().unwrap();
        let bpm = BufferPoolManager::new(dm, 64);
        let index = HashIndex::create(&bpm, locator, 20).unwrap();

        for i in 0..250u32 {
            let key = format!("student-{i:04}");
            let ctid = ItemPointer {
                block: i / 10,
                offset: (i % 10 + 1) as u16,
            };
            index.insert(key.as_bytes(), ctid).unwrap();
        }

        // Insert a duplicate key (same key, different ctid) as well.
        let dup_ctid = ItemPointer {
            block: 99,
            offset: 7,
        };
        index.insert(b"student-0005", dup_ctid).unwrap();

        let meta = index.read_meta().unwrap();
        assert_eq!(meta.num_tuples, 251);
        assert!(meta.max_bucket > 1, "expected linear hash bucket splits");

        // Verify delete works.
        assert!(index.delete(b"student-0005", dup_ctid).unwrap());
        assert!(!index.delete(b"student-0005", dup_ctid).unwrap());
        assert_eq!(index.read_meta().unwrap().num_tuples, 250);

        bpm.flush_all().unwrap();
    }

    // 2. Re-open from disk with a brand-new BufferPoolManager and verify every key.
    {
        let dm = DiskManager::new(&pg_data);
        let bpm = BufferPoolManager::new(dm, 16);
        let index = HashIndex::open(&bpm, locator).unwrap();

        for i in 0..250u32 {
            let key = format!("student-{i:04}");
            let expected = ItemPointer {
                block: i / 10,
                offset: (i % 10 + 1) as u16,
            };
            let candidates = index.search(key.as_bytes()).unwrap();
            assert!(
                candidates.contains(&expected),
                "missing ctid {expected} for key {key}"
            );
        }
    }

    // 3. Also test overflow-page chaining by inserting 700 entries with a very high
    //    fill_factor (so a single bucket overflows an 8 KiB page without splitting).
    let ovfl_locator = RelFileLocator::default_tablespace(1, 9002);
    {
        let dm = DiskManager::new(&pg_data);
        let bpm = BufferPoolManager::new(dm, 16);
        let index = HashIndex::create(&bpm, ovfl_locator, 10_000).unwrap();

        for i in 0..700u32 {
            let key = format!("ovfl-key-{i}");
            let ctid = ItemPointer {
                block: i,
                offset: 1,
            };
            index.insert(key.as_bytes(), ctid).unwrap();
        }

        // 700 entries across 2 buckets -> ~350/bucket; add 600 more to guarantee overflow (>580/page).
        for i in 700..1300u32 {
            let key = format!("ovfl-key-{i}");
            let ctid = ItemPointer {
                block: i,
                offset: 1,
            };
            index.insert(key.as_bytes(), ctid).unwrap();
        }

        // Must have allocated at least one overflow page beyond block 0 (meta) + blocks 1,2 (buckets).
        assert!(
            bpm.disk_manager()
                .nblocks(ovfl_locator, disk_manager::ForkNumber::Main)
                .unwrap()
                > 3
        );

        for i in 0..1300u32 {
            let key = format!("ovfl-key-{i}");
            let expected = ItemPointer {
                block: i,
                offset: 1,
            };
            let candidates = index.search(key.as_bytes()).unwrap();
            assert!(candidates.contains(&expected));
        }

        bpm.flush_all().unwrap();
    }

    fs::remove_dir_all(&pg_data).unwrap();
}
