//! Integration tests for PostgreSQL's Bloom filter (`bloomfilter.c`) and
//! on-disk Bloom index access method (`contrib/bloom`) in `access::bloom`.

use access::bloom::{
    hash_bytes_extended, optimal_k_hash_funcs, BloomFilter, BloomFilterError, BloomIndex,
    BloomIndexError, BloomOptions, BloomPageError, MAX_HASH_FUNCS,
};
use access::{
    bitmap_index_scan_bloom_eq, HeapRelation, TIDBitmap, TableAccessMethod, DEFAULT_WORK_MEM,
};
use buffer::BufferPoolManager;
use disk_manager::{DiskManager, ForkNumber, ItemPointer, Page, RelFileLocator};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("f1_access_bloom_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn hash_bytes_extended_is_deterministic_and_seed_sensitive() {
    let inputs: &[&[u8]] = &[
        b"",
        b"a",
        b"hello",
        b"0123456789ab",
        b"0123456789abcdef_long_payload_for_jenkins_lookup3_loop",
    ];

    for &input in inputs {
        let h0_a = hash_bytes_extended(input, 0);
        let h0_b = hash_bytes_extended(input, 0);
        let h1 = hash_bytes_extended(input, 42);
        let h2 = hash_bytes_extended(input, 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(h0_a, h0_b);
        assert_ne!(h0_a, h1);
        assert_ne!(h1, h2);
    }
}

#[test]
fn bloom_filter_zero_false_negatives_and_low_fp_rate() {
    let n = 5_000u64;
    let mut filter = BloomFilter::create(n, 64, 0x1234_5678_9ABC_DEF0);

    // 5000 * 2 = 10_000 bytes (16 bits/elem) < 64 KiB work_mem cap.
    assert_eq!(filter.bitset_bytes(), 10_000);
    assert_eq!(filter.bitset_bits(), 80_000);
    assert_eq!(filter.k_hash_funcs(), MAX_HASH_FUNCS);
    assert_eq!(filter.bits_set(), 0);
    assert!((filter.prop_bits_set() - 0.0).abs() < f64::EPSILON);

    for i in 0..n {
        let key = format!("inserted-key-{i}");
        filter.add_element(key.as_bytes());
    }

    // Zero false negatives guaranteed.
    for i in 0..n {
        let key = format!("inserted-key-{i}");
        assert!(!filter.lacks_element(key.as_bytes()));
        assert!(filter.may_contain(key.as_bytes()));
    }

    // Check proportion of bits set is reasonable (~0.46 for m/n = 16, k = 10).
    let prop = filter.prop_bits_set();
    assert!(prop > 0.35 && prop < 0.60, "unexpected fill prop: {prop}");

    // Measure empirical false positive rate on 20,000 unseen keys.
    let probes = 20_000u32;
    let mut false_positives = 0u32;
    for i in 0..probes {
        let key = format!("absent-key-{i}");
        if !filter.lacks_element(key.as_bytes()) {
            false_positives += 1;
        }
    }
    let empirical_fp = f64::from(false_positives) / f64::from(probes);
    let theoretical_fp = filter.estimated_fp_rate(n);
    assert!(
        empirical_fp < 0.01,
        "empirical FP rate too high: {empirical_fp} (theoretical {theoretical_fp})"
    );
}

#[test]
fn bloom_filter_sizing_and_union_and_clear() {
    // Work-mem cap takes precedence over total_elems * 2.
    let capped = BloomFilter::create(100_000, 4, 7);
    assert_eq!(capped.bitset_bytes(), 4096);
    assert_eq!(optimal_k_hash_funcs(100_000, 4096 * 8), 1);

    // Target FP rate constructor.
    let mut a = BloomFilter::with_false_positive_rate(1_000, 0.01, 99);
    let mut b = BloomFilter::with_false_positive_rate(1_000, 0.01, 99);
    for i in 0..500u32 {
        a.add_element(&i.to_le_bytes());
    }
    for i in 500..1000u32 {
        b.add_element(&i.to_le_bytes());
    }

    a.union_with(&b).unwrap();
    for i in 0..1000u32 {
        assert!(!a.lacks_element(&i.to_le_bytes()));
    }

    // Incompatible union returns error.
    let different_seed = BloomFilter::with_size(a.bitset_bytes(), a.k_hash_funcs(), 100);
    let err = a.union_with(&different_seed).unwrap_err();
    assert!(matches!(err, BloomFilterError::IncompatibleFilters { .. }));

    a.clear();
    assert_eq!(a.bits_set(), 0);
    assert!(a.lacks_element(&0u32.to_le_bytes()));
}

#[test]
fn bloom_options_validation() {
    assert!(BloomOptions::with_defaults(0).is_err());
    assert!(BloomOptions::with_defaults(33).is_err());
    assert!(BloomOptions::new(0, &[2]).is_err());
    assert!(BloomOptions::new(80, &[0]).is_err());
    assert!(BloomOptions::new(16, &[17]).is_err());

    let opts = BloomOptions::with_defaults(6).unwrap();
    assert_eq!(opts.signature_bits(), 80);
    assert_eq!(opts.tuple_size(), 16); // 6-byte TID + 10-byte signature
    assert_eq!(opts.max_tuples_per_page(), 510);
}

#[test]
fn bloom_index_multicolumn_queries_persistence_and_vacuum() {
    let dir = temp_dir("index_full");
    let bpm = BufferPoolManager::new(DiskManager::new(&dir), 32);
    let locator = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 5001,
    };

    // 6-column Bloom index with 128-bit signatures and 3 bits per column.
    let opts = BloomOptions::new(128, &[3, 3, 3, 3, 3, 3]).unwrap();
    let idx = BloomIndex::create(&bpm, locator, opts.clone()).unwrap();

    // Insert 1,200 rows spanning multiple 8 KiB pages (128-bit sig => 22 B/tuple => 370/page => 4 pages).
    let total_rows = 1_200u32;
    for r in 0..total_rows {
        let c0 = format!("dept_{}", r % 10);
        let c1 = format!("region_{}", r % 7);
        let c2 = format!("tier_{}", r % 5);
        let c3 = format!("status_{}", r % 4);
        let c4 = format!("owner_{}", r % 20);
        let c5 = format!("tag_{r}");
        let vals: [Option<&[u8]>; 6] = [
            Some(c0.as_bytes()),
            Some(c1.as_bytes()),
            Some(c2.as_bytes()),
            Some(c3.as_bytes()),
            if r % 15 == 0 {
                None // SQL NULL on col 4
            } else {
                Some(c4.as_bytes())
            },
            Some(c5.as_bytes()),
        ];
        let ctid = ItemPointer {
            block: r / 50,
            offset: (r % 50 + 1) as u16,
        };
        idx.insert(&vals, ctid).unwrap();
    }

    let meta = idx.read_meta().unwrap();
    assert_eq!(meta.num_tuples, u64::from(total_rows));
    assert!(
        meta.total_pages >= 4,
        "expected >= 4 data pages, got {}",
        meta.total_pages
    );
    assert_eq!(meta.opts, opts);

    // Flush and reopen from disk via a fresh BufferPoolManager.
    bpm.flush_all().unwrap();
    let bpm2 = BufferPoolManager::new(DiskManager::new(&dir), 16);
    let idx2 = BloomIndex::open(&bpm2, locator).unwrap();

    // Query on non-leading column subsets (col 5 alone, and col 1 + col 3 + col 5).
    for target in [0u32, 15, 42, 517, 1199] {
        let expected_ctid = ItemPointer {
            block: target / 50,
            offset: (target % 50 + 1) as u16,
        };
        let c1 = format!("region_{}", target % 7);
        let c3 = format!("status_{}", target % 4);
        let c5 = format!("tag_{target}");

        let hits_single = idx2.search(&[(5, c5.as_bytes())]).unwrap();
        assert!(
            hits_single.contains(&expected_ctid),
            "missing target {target} in single-col query"
        );

        let hits_multi = idx2
            .search(&[(1, c1.as_bytes()), (3, c3.as_bytes()), (5, c5.as_bytes())])
            .unwrap();
        assert!(
            hits_multi.contains(&expected_ctid),
            "missing target {target} in multi-col query"
        );
        // Combined 3-column signature should be very selective.
        assert!(
            hits_multi.len() <= 10,
            "too many false positives for 3-col query: {}",
            hits_multi.len()
        );
    }

    // Column validation errors.
    assert!(matches!(
        idx2.search(&[(6, b"oops")]),
        Err(BloomIndexError::Page(BloomPageError::ColumnOutOfRange {
            col: 6,
            num_cols: 6
        }))
    ));
    assert!(matches!(
        idx2.insert(
            &[Some(b"only_one")],
            ItemPointer {
                block: 0,
                offset: 1
            }
        ),
        Err(BloomIndexError::Page(BloomPageError::ColumnCountMismatch {
            expected: 6,
            actual: 1
        }))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bloom_index_bulk_vacuum_and_page_recycling() {
    let dir = temp_dir("index_vacuum");
    let bpm = BufferPoolManager::new(DiskManager::new(&dir), 32);
    let locator = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 5002,
    };

    let opts = BloomOptions::new(128, &[3, 3, 3, 3, 3, 3]).unwrap();
    let idx = BloomIndex::create(&bpm, locator, opts).unwrap();

    for r in 0..1_200u32 {
        let c0 = format!("dept_{}", r % 10);
        let c5 = format!("tag_{r}");
        let vals: [Option<&[u8]>; 6] = [
            Some(c0.as_bytes()),
            Some(b"region_0"),
            Some(b"tier_0"),
            Some(b"status_0"),
            Some(b"owner_0"),
            Some(c5.as_bytes()),
        ];
        idx.insert(
            &vals,
            ItemPointer {
                block: r / 50,
                offset: (r % 50 + 1) as u16,
            },
        )
        .unwrap();
    }

    // Bulk vacuum: delete the entire first page's worth of tuples (first 400 rows).
    let dead: HashSet<ItemPointer> = (0..400u32)
        .map(|r| ItemPointer {
            block: r / 50,
            offset: (r % 50 + 1) as u16,
        })
        .collect();
    let stats = idx.delete_tids(&dead).unwrap();
    assert_eq!(stats.tuples_removed, 400);
    assert_eq!(stats.tuples_remaining, 800);
    assert!(
        stats.pages_deleted >= 1,
        "expected at least 1 emptied page to be marked BLOOM_DELETED"
    );

    let meta_after_vac = idx.read_meta().unwrap();
    let pages_before_reinsert = meta_after_vac.total_pages;
    assert_eq!(meta_after_vac.num_tuples, 800);
    assert!(!meta_after_vac.not_full_pages.is_empty());

    // Reinserting 100 tuples must reuse recycled pages instead of allocating new blocks.
    for r in 0..100u32 {
        let tag = format!("reborn_{r}");
        let vals: [Option<&[u8]>; 6] = [
            Some(b"dept_9"),
            Some(b"region_0"),
            Some(b"tier_0"),
            Some(b"status_0"),
            Some(b"owner_0"),
            Some(tag.as_bytes()),
        ];
        idx.insert(
            &vals,
            ItemPointer {
                block: 99,
                offset: (r + 1) as u16,
            },
        )
        .unwrap();
    }
    let meta_after_reinsert = idx.read_meta().unwrap();
    assert_eq!(meta_after_reinsert.total_pages, pages_before_reinsert);
    assert_eq!(meta_after_reinsert.num_tuples, 900);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bloom_index_bitmap_heap_scan_end_to_end_with_recheck() {
    let dir = temp_dir("bitmap_scan");
    let bpm = BufferPoolManager::new(DiskManager::new(&dir), 32);

    let heap_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 6001,
    };
    let idx_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 6002,
    };

    bpm.disk_manager()
        .create_relation(heap_loc, ForkNumber::Main)
        .unwrap();
    let opts = BloomOptions::new(64, &[2, 2, 2]).unwrap();
    let bloom_idx = BloomIndex::create(&bpm, idx_loc, opts).unwrap();

    // Populate 3 heap pages with encoded tuples "c0|c1|c2" and index them.
    let mut expected_matches = Vec::new();
    for blk in 0..3u32 {
        let mut page = Page::new();
        for row in 0..40u32 {
            let id = blk * 40 + row;
            let c0 = format!("k{}", id % 6);
            let c1 = format!("v{}", id % 5);
            let c2 = format!("g{}", id % 4);
            let payload = format!("{c0}|{c1}|{c2}");
            let offset = page.add_item(payload.as_bytes()).unwrap();
            let ctid = ItemPointer { block: blk, offset };

            bloom_idx
                .insert(
                    &[
                        Some(c0.as_bytes()),
                        Some(c1.as_bytes()),
                        Some(c2.as_bytes()),
                    ],
                    ctid,
                )
                .unwrap();

            if c0 == "k2" && c2 == "g2" {
                expected_matches.push((ctid, payload));
            }
        }
        let (_, buf_id) = bpm
            .extend_relation(heap_loc, ForkNumber::Main, page, None)
            .unwrap();
        bpm.unpin_buffer(buf_id, true).unwrap();
    }

    // Phase 1: Bitmap Index Scan via BloomIndex (always marks recheck = true).
    let mut bitmap = TIDBitmap::new(DEFAULT_WORK_MEM);
    let candidate_count =
        bitmap_index_scan_bloom_eq(&bloom_idx, &[(0, b"k2"), (2, b"g2")], &mut bitmap).unwrap();
    assert!(candidate_count >= expected_matches.len());

    // Phase 2: Bitmap Heap Scan with predicate recheck removes any Bloom false positives.
    let tam = TableAccessMethod::new(&bpm);
    let mut scan = tam.bitmap_heap_scan(HeapRelation { locator: heap_loc }, &bitmap);

    let mut actual = Vec::new();
    while let Some(tup) = scan
        .next_tuple_filtered(|_ctid, data| {
            let s = std::str::from_utf8(data).unwrap();
            let parts: Vec<&str> = s.split('|').collect();
            parts[0] == "k2" && parts[2] == "g2"
        })
        .unwrap()
    {
        assert!(tup.recheck, "Bloom-derived tuples must have recheck = true");
        actual.push((tup.ctid, String::from_utf8(tup.data).unwrap()));
    }

    assert_eq!(actual, expected_matches);
    assert!(scan.stats().tuples_rechecked >= expected_matches.len());

    let _ = fs::remove_dir_all(&dir);
}
