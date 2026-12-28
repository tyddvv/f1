//! Integration tests for PostgreSQL-style `TIDBitmap`, Bitmap Index Scans,
//! `BitmapAnd`/`BitmapOr`, and `BitmapHeapScan` (including `ReadStream`
//! lookahead prefetching and `work_mem`-bounded lossy degradation).

use access::{
    bitmap_index_scan_btree_eq, bitmap_index_scan_btree_range, bitmap_index_scan_hash_eq,
    BTreeIndex, HashIndex, HeapRelation, TBMIterateResult, TIDBitmap, TableAccessMethod,
    DEFAULT_WORK_MEM, EXACT_PAGE_BYTES,
};
use buffer::{
    AsyncIoEngine, BufferAccessStrategy, BufferAccessStrategyType, BufferPoolManager, BufferTag,
    IoMethod,
};
use disk_manager::{
    BlockNumber, DiskManager, ForkNumber, ItemPointer, Page, RelFileLocator, DEFAULT_RELSEG_SIZE,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("f1_access_bitmap_{name}_{nanos}_{seq}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Helper: populates a heap relation with `num_pages` pages, each holding
/// `tuples_per_page` serialized tuples built by `make_tuple(block, slot_idx)`.
/// Returns `(HeapRelation, Vec<(ItemPointer, Vec<u8>)>)`.
fn populate_heap(
    bpm: &BufferPoolManager,
    locator: RelFileLocator,
    num_pages: BlockNumber,
    tuples_per_page: usize,
    mut make_tuple: impl FnMut(BlockNumber, usize) -> Vec<u8>,
) -> (HeapRelation, Vec<(ItemPointer, Vec<u8>)>) {
    let dm = bpm.disk_manager();
    dm.create_relation(locator, ForkNumber::Main).unwrap();

    let mut all_tuples = Vec::new();
    for blk in 0..num_pages {
        let mut page = Page::new();
        for slot in 0..tuples_per_page {
            let bytes = make_tuple(blk, slot);
            let offset = page.add_item(&bytes).unwrap();
            all_tuples.push((ItemPointer { block: blk, offset }, bytes));
        }
        let (tag, buf_id) = bpm
            .extend_relation(locator, ForkNumber::Main, page, None)
            .unwrap();
        assert_eq!(tag.block_num, blk);
        bpm.unpin_buffer(buf_id, true).unwrap();
    }
    bpm.flush_all().unwrap();

    (HeapRelation { locator }, all_tuples)
}

fn assert_all_buffers_unpinned(bpm: &BufferPoolManager) {
    for (idx, desc) in bpm.descs().iter().enumerate() {
        assert_eq!(
            desc.refcount(),
            0,
            "buffer frame {idx} leaked a pin (refcount = {})",
            desc.refcount()
        );
    }
}

#[test]
fn tidbitmap_exact_ordering_and_deduplication() {
    let mut tbm = TIDBitmap::new(DEFAULT_WORK_MEM);
    assert!(tbm.is_empty());

    // Insert TIDs out of physical block & offset order, with duplicates.
    tbm.add_tuples(
        &[
            ItemPointer {
                block: 10,
                offset: 5,
            },
            ItemPointer {
                block: 2,
                offset: 9,
            },
            ItemPointer {
                block: 10,
                offset: 1,
            },
            ItemPointer {
                block: 2,
                offset: 3,
            },
            ItemPointer {
                block: 10,
                offset: 5,
            }, // duplicate
            ItemPointer {
                block: 0,
                offset: 1,
            },
        ],
        false,
    );

    // Mark block 2 as needing recheck on a subsequent insert.
    tbm.add_tuple(
        ItemPointer {
            block: 2,
            offset: 7,
        },
        true,
    );

    assert_eq!(tbm.exact_page_count(), 3);
    assert_eq!(tbm.lossy_page_count(), 0);
    assert_eq!(tbm.total_page_count(), 3);

    let results: Vec<TBMIterateResult> = tbm.begin_iterate().collect();
    assert_eq!(
        results,
        vec![
            TBMIterateResult::Exact {
                blockno: 0,
                recheck: false,
                offsets: vec![1],
            },
            TBMIterateResult::Exact {
                blockno: 2,
                recheck: true,
                offsets: vec![3, 7, 9],
            },
            TBMIterateResult::Exact {
                blockno: 10,
                recheck: false,
                offsets: vec![1, 5],
            },
        ]
    );
}

#[test]
fn tidbitmap_lossifies_when_exceeding_work_mem() {
    // Allow at most 4 exact pages before triggering lossify.
    let budget = EXACT_PAGE_BYTES * 4;
    let mut tbm = TIDBitmap::new(budget);

    for blk in 0..20u32 {
        tbm.add_tuple(
            ItemPointer {
                block: blk,
                offset: 1,
            },
            false,
        );
    }

    assert!(
        tbm.lossy_page_count() > 0,
        "expected some pages to degrade to lossy"
    );
    assert_eq!(tbm.total_page_count(), 20);
    assert_eq!(
        tbm.exact_page_count() + tbm.lossy_page_count(),
        tbm.total_page_count()
    );
    assert!(
        tbm.memory_usage() <= budget,
        "memory usage {} exceeded budget {}",
        tbm.memory_usage(),
        budget
    );

    // Iteration must still yield all 20 blocks in strictly ascending order with no duplicates.
    let blocks: Vec<BlockNumber> = tbm.begin_iterate().map(|r| r.blockno()).collect();
    assert_eq!(blocks, (0..20u32).collect::<Vec<_>>());
}

#[test]
fn tidbitmap_union_and_intersect_exact_and_lossy() {
    // Bitmap A: block 1 (exact: 1, 2), block 2 (exact: 3), block 3 (lossy), block 4 (lossy)
    let mut a = TIDBitmap::new(DEFAULT_WORK_MEM);
    a.add_tuples(
        &[
            ItemPointer {
                block: 1,
                offset: 1,
            },
            ItemPointer {
                block: 1,
                offset: 2,
            },
            ItemPointer {
                block: 2,
                offset: 3,
            },
        ],
        false,
    );
    a.add_page_lossy(3);
    a.add_page_lossy(4);

    // Bitmap B: block 1 (exact: 2, 4), block 2 (lossy), block 3 (exact: 5), block 4 (lossy), block 5 (exact: 1)
    let mut b = TIDBitmap::new(DEFAULT_WORK_MEM);
    b.add_tuples(
        &[
            ItemPointer {
                block: 1,
                offset: 2,
            },
            ItemPointer {
                block: 1,
                offset: 4,
            },
            ItemPointer {
                block: 3,
                offset: 5,
            },
            ItemPointer {
                block: 5,
                offset: 1,
            },
        ],
        false,
    );
    b.add_page_lossy(2);
    b.add_page_lossy(4);

    // Test BitmapOr (union):
    let mut or_res = a.clone();
    or_res.union(&b);
    let or_pages: Vec<TBMIterateResult> = or_res.begin_iterate().collect();
    assert_eq!(
        or_pages,
        vec![
            TBMIterateResult::Exact {
                blockno: 1,
                recheck: false,
                offsets: vec![1, 2, 4],
            },
            TBMIterateResult::Lossy { blockno: 2 },
            TBMIterateResult::Lossy { blockno: 3 },
            TBMIterateResult::Lossy { blockno: 4 },
            TBMIterateResult::Exact {
                blockno: 5,
                recheck: false,
                offsets: vec![1],
            },
        ]
    );

    // Test BitmapAnd (intersect):
    let mut and_res = a.clone();
    and_res.intersect(&b);
    let and_pages: Vec<TBMIterateResult> = and_res.begin_iterate().collect();
    assert_eq!(
        and_pages,
        vec![
            // Exact & Exact -> Exact (offset 2 only)
            TBMIterateResult::Exact {
                blockno: 1,
                recheck: false,
                offsets: vec![2],
            },
            // Exact & Lossy -> Exact with recheck = true
            TBMIterateResult::Exact {
                blockno: 2,
                recheck: true,
                offsets: vec![3],
            },
            // Lossy & Exact -> promoted to Exact with recheck = true
            TBMIterateResult::Exact {
                blockno: 3,
                recheck: true,
                offsets: vec![5],
            },
            // Lossy & Lossy -> Lossy
            TBMIterateResult::Lossy { blockno: 4 },
            // Block 5 only in B -> dropped
        ]
    );
}

#[test]
fn bitmap_heap_scan_with_btree_exact_and_dead_tuples() {
    let pg_data = temp_dir("btree_exact");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();
    let bpm = BufferPoolManager::new(dm, 32);

    let heap_loc = RelFileLocator::default_tablespace(1, 7001);
    let idx_loc = RelFileLocator::default_tablespace(1, 7002);

    // 10 heap pages, 4 tuples per page. Tuple format: "k{:03}_b{:02}_s{:02}".
    // Keys are intentionally assigned in reverse block order so the B-tree range
    // returns TIDs in non-sequential heap block order, proving BitmapHeapScan
    // re-sorts them into ascending physical block order.
    let (heap_rel, all_tuples) = populate_heap(&bpm, heap_loc, 10, 4, |blk, slot| {
        let key_num = (9 - blk) * 10 + (slot as u32);
        format!("k{key_num:03}_b{blk:02}_s{slot:02}").into_bytes()
    });

    let btree = BTreeIndex::create(&bpm, idx_loc).unwrap();
    for (ctid, bytes) in &all_tuples {
        btree.insert(&bytes[0..4], *ctid).unwrap();
    }

    // Mark one matching tuple as Dead on the heap page (simulating uncommitted/unvacuumed delete).
    let dead_ctid = all_tuples
        .iter()
        .find(|(_, b)| &b[0..4] == b"k031")
        .unwrap()
        .0;
    {
        let tag = BufferTag::new(heap_loc, ForkNumber::Main, dead_ctid.block);
        let buf_id = bpm.read_buffer(tag).unwrap();
        {
            let mut guard = bpm.blocks().write(buf_id);
            guard.delete_item(dead_ctid.offset).unwrap();
        }
        bpm.unpin_buffer(buf_id, true).unwrap();
    }

    // Bitmap Index Scan over key range ["k020", "k043"].
    let mut bitmap = TIDBitmap::new(DEFAULT_WORK_MEM);
    let indexed_count =
        bitmap_index_scan_btree_range(&btree, Some(b"k020"), Some(b"k043"), &mut bitmap).unwrap();
    assert_eq!(indexed_count, 12); // 3 blocks * 4 tuples

    let tam = TableAccessMethod::new(&bpm);
    let mut scan = tam.bitmap_heap_scan(heap_rel, &bitmap);

    let mut recheck_calls = 0usize;
    let rows = scan
        .collect_filtered(|_, _| {
            recheck_calls += 1;
            true
        })
        .unwrap();

    // Exact B-tree bitmap scan must NOT invoke recheck predicate.
    assert_eq!(recheck_calls, 0);
    // 12 indexed tuples minus 1 dead tuple = 11 live tuples.
    assert_eq!(rows.len(), 11);
    assert!(rows.iter().all(|t| !t.recheck));
    assert!(rows.iter().all(|t| t.ctid != dead_ctid));

    // Verify strictly ascending physical (block, offset) order.
    for pair in rows.windows(2) {
        let a = (pair[0].ctid.block, pair[0].ctid.offset);
        let b = (pair[1].ctid.block, pair[1].ctid.offset);
        assert!(a < b, "expected physical order, got {a:?} before {b:?}");
    }

    let stats = scan.stats();
    assert_eq!(stats.exact_blocks_visited, 3);
    assert_eq!(stats.lossy_blocks_visited, 0);
    assert_eq!(stats.tuples_returned, 11);
    assert_eq!(stats.tuples_rechecked, 0);
    assert_all_buffers_unpinned(&bpm);

    let _ = fs::remove_dir_all(&pg_data);
}

#[test]
fn bitmap_heap_scan_lossy_mode_rechecks_and_matches_exact() {
    let pg_data = temp_dir("lossy_recheck");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();
    let bpm = BufferPoolManager::new(dm, 16);

    let heap_loc = RelFileLocator::default_tablespace(1, 7101);
    let idx_loc = RelFileLocator::default_tablespace(1, 7102);

    // 8 pages * 5 tuples = 40 tuples. Only slot == 2 on each page has tag "MATCH".
    let (heap_rel, all_tuples) = populate_heap(&bpm, heap_loc, 8, 5, |blk, slot| {
        let tag = if slot == 2 { "MATCH" } else { "OTHER" };
        format!("{tag}_b{blk:02}_s{slot:02}").into_bytes()
    });

    let btree = BTreeIndex::create(&bpm, idx_loc).unwrap();
    for (ctid, bytes) in &all_tuples {
        btree.insert(&bytes[0..5], *ctid).unwrap();
    }

    // Force pure lossy mode by setting work_mem = 0.
    let mut lossy_bitmap = TIDBitmap::new(0);
    bitmap_index_scan_btree_eq(&btree, b"MATCH", &mut lossy_bitmap).unwrap();
    assert_eq!(lossy_bitmap.exact_page_count(), 0);
    assert_eq!(lossy_bitmap.lossy_page_count(), 8);

    let tam = TableAccessMethod::new(&bpm);
    let mut scan = tam.bitmap_heap_scan(heap_rel, &lossy_bitmap);
    let rows = scan
        .collect_filtered(|_, data| data.starts_with(b"MATCH"))
        .unwrap();

    assert_eq!(rows.len(), 8);
    assert!(rows
        .iter()
        .all(|t| t.recheck && t.data.starts_with(b"MATCH")));

    let stats = scan.stats();
    assert_eq!(stats.exact_blocks_visited, 0);
    assert_eq!(stats.lossy_blocks_visited, 8);
    assert_eq!(stats.tuples_rechecked, 40); // all 5 tuples on all 8 lossy pages
    assert_eq!(stats.tuples_filtered_by_recheck, 32);
    assert_eq!(stats.tuples_returned, 8);
    assert_all_buffers_unpinned(&bpm);

    let _ = fs::remove_dir_all(&pg_data);
}

#[test]
fn bitmap_heap_scan_with_hash_index_sets_recheck() {
    let pg_data = temp_dir("hash_recheck");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();
    let bpm = BufferPoolManager::new(dm, 16);

    let heap_loc = RelFileLocator::default_tablespace(1, 7201);
    let hash_loc = RelFileLocator::default_tablespace(1, 7202);

    let (heap_rel, all_tuples) = populate_heap(&bpm, heap_loc, 4, 4, |blk, slot| {
        let dept = if (blk + slot as u32).is_multiple_of(3) {
            "eng"
        } else {
            "ops"
        };
        format!("{dept}:b{blk}:s{slot}").into_bytes()
    });

    let hash_idx = HashIndex::create(&bpm, hash_loc, 8).unwrap();
    for (ctid, bytes) in &all_tuples {
        hash_idx.insert(&bytes[0..3], *ctid).unwrap();
    }

    let mut bitmap = TIDBitmap::new(DEFAULT_WORK_MEM);
    bitmap_index_scan_hash_eq(&hash_idx, b"eng", &mut bitmap).unwrap();

    let tam = TableAccessMethod::new(&bpm);
    let mut scan = tam.bitmap_heap_scan(heap_rel, &bitmap);
    let rows = scan
        .collect_filtered(|_, data| data.starts_with(b"eng:"))
        .unwrap();

    let expected_count = all_tuples
        .iter()
        .filter(|(_, b)| b.starts_with(b"eng:"))
        .count();
    assert_eq!(rows.len(), expected_count);
    assert!(rows.iter().all(|t| t.recheck));
    assert_eq!(scan.stats().tuples_rechecked, expected_count);
    assert_all_buffers_unpinned(&bpm);

    let _ = fs::remove_dir_all(&pg_data);
}

#[test]
fn multi_index_bitmap_and_and_or_query() {
    let pg_data = temp_dir("multi_index");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();
    let bpm = BufferPoolManager::new(dm, 32);

    let heap_loc = RelFileLocator::default_tablespace(1, 7301);
    let dept_idx_loc = RelFileLocator::default_tablespace(1, 7302);
    let tier_idx_loc = RelFileLocator::default_tablespace(1, 7303);

    // Tuple format: "<dept>:<tier>:b<blk>:s<slot>"
    let (heap_rel, all_tuples) = populate_heap(&bpm, heap_loc, 6, 4, |blk, slot| {
        let id = blk * 4 + slot as u32;
        let dept = match id % 3 {
            0 => "eng",
            1 => "fin",
            _ => "ops",
        };
        let tier = if id.is_multiple_of(2) { "sr" } else { "jr" };
        format!("{dept}:{tier}:b{blk}:s{slot}").into_bytes()
    });

    let dept_idx = BTreeIndex::create(&bpm, dept_idx_loc).unwrap();
    let tier_idx = BTreeIndex::create(&bpm, tier_idx_loc).unwrap();
    for (ctid, bytes) in &all_tuples {
        dept_idx.insert(&bytes[0..3], *ctid).unwrap();
        tier_idx.insert(&bytes[4..6], *ctid).unwrap();
    }

    // Query 1 (BitmapAnd): dept = 'eng' AND tier = 'sr'
    let mut b_eng = TIDBitmap::new(DEFAULT_WORK_MEM);
    bitmap_index_scan_btree_eq(&dept_idx, b"eng", &mut b_eng).unwrap();
    let mut b_sr = TIDBitmap::new(DEFAULT_WORK_MEM);
    bitmap_index_scan_btree_eq(&tier_idx, b"sr", &mut b_sr).unwrap();

    let mut b_and = b_eng.clone();
    b_and.intersect(&b_sr);

    let tam = TableAccessMethod::new(&bpm);
    let and_rows = tam
        .bitmap_heap_scan(heap_rel, &b_and)
        .collect_all()
        .unwrap();
    let expected_and: Vec<ItemPointer> = all_tuples
        .iter()
        .filter(|(_, b)| b.starts_with(b"eng:sr:"))
        .map(|(ctid, _)| *ctid)
        .collect();
    assert_eq!(
        and_rows.iter().map(|t| t.ctid).collect::<Vec<_>>(),
        expected_and
    );

    // Query 2 (BitmapOr): dept = 'eng' OR dept = 'fin'
    let mut b_fin = TIDBitmap::new(DEFAULT_WORK_MEM);
    bitmap_index_scan_btree_eq(&dept_idx, b"fin", &mut b_fin).unwrap();
    let mut union_bitmap = b_eng;
    union_bitmap.union(&b_fin);

    let or_rows = tam
        .bitmap_heap_scan(heap_rel, &union_bitmap)
        .collect_all()
        .unwrap();
    let expected_or: Vec<ItemPointer> = all_tuples
        .iter()
        .filter(|(_, b)| b.starts_with(b"eng:") || b.starts_with(b"fin:"))
        .map(|(ctid, _)| *ctid)
        .collect();
    assert_eq!(
        or_rows.iter().map(|t| t.ctid).collect::<Vec<_>>(),
        expected_or
    );
    assert_all_buffers_unpinned(&bpm);

    let _ = fs::remove_dir_all(&pg_data);
}

#[test]
fn bitmap_heap_scan_with_read_stream_prefetch_and_bulk_read_strategy() {
    let pg_data = temp_dir("prefetch");
    let heap_loc = RelFileLocator::default_tablespace(1, 7401);

    // Populate 24 heap pages on disk, then reopen with a fresh cold buffer pool
    // so ReadStream actually performs asynchronous prefetches on cache misses.
    let expected_tuples: Vec<(ItemPointer, Vec<u8>)> = {
        let dm = DiskManager::new(&pg_data);
        dm.init_layout().unwrap();
        let bpm = BufferPoolManager::new(dm, 32);
        let (_, tuples) = populate_heap(&bpm, heap_loc, 24, 3, |blk, slot| {
            format!("row_b{blk:02}_s{slot:02}").into_bytes()
        });
        tuples
    };

    // Cold buffer pool with only 8 frames (smaller than the scanned relation).
    let dm = DiskManager::new(&pg_data);
    let bpm = BufferPoolManager::new(dm, 8);
    let engine = AsyncIoEngine::new(&pg_data, DEFAULT_RELSEG_SIZE, IoMethod::Worker, 2);

    // Build a scattered bitmap selecting every even block's slot 1 and slot 3.
    let mut bitmap = TIDBitmap::new(DEFAULT_WORK_MEM);
    let mut expected = Vec::new();
    for (ctid, bytes) in &expected_tuples {
        if ctid.block.is_multiple_of(2) && (ctid.offset == 1 || ctid.offset == 3) {
            bitmap.add_tuple(*ctid, false);
            expected.push((*ctid, bytes.clone()));
        }
    }

    let heap_rel = HeapRelation { locator: heap_loc };
    let tam = TableAccessMethod::new(&bpm);
    let mut scan = tam
        .bitmap_heap_scan_with_prefetch(heap_rel, &bitmap, &engine, 4)
        .with_strategy(
            BufferAccessStrategy::new(BufferAccessStrategyType::BulkRead, bpm.capacity()).unwrap(),
        );

    let rows = scan.collect_all().unwrap();
    assert_eq!(rows.len(), expected.len());
    for (got, (exp_ctid, exp_bytes)) in rows.iter().zip(expected.iter()) {
        assert_eq!(got.ctid, *exp_ctid);
        assert_eq!(got.data, *exp_bytes);
        assert!(!got.recheck);
    }

    let stats = scan.stats();
    assert_eq!(stats.exact_blocks_visited, 12);
    assert_eq!(stats.lossy_blocks_visited, 0);
    assert_eq!(stats.prefetched_blocks, 12);
    assert_all_buffers_unpinned(&bpm);

    let _ = fs::remove_dir_all(&pg_data);
}
