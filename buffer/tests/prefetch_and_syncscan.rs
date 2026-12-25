//! Integration tests for synchronized sequential scans (`syncscan`) and
//! asynchronous lookahead prefetching (`prefetch`).

use buffer::{
    AsyncIoEngine, BufferAccessStrategy, BufferAccessStrategyType, BufferPoolManager, BufferTag,
    IoMethod, ReadStream, SyncScanTable, SyncSeqScan, DEFAULT_IO_WORKERS,
};
use disk_manager::{DiskManager, ForkNumber, Page, RelFileLocator, TEMPLATE1_DB_OID};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

fn temp_pg_data(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("f1_ps_{prefix}_{}_{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn setup_relation(pg_data: &PathBuf, num_blocks: u32) -> (DiskManager, RelFileLocator) {
    let dm = DiskManager::new(pg_data);
    dm.init_layout().unwrap();
    let rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 24576);
    dm.create_relation(rel, ForkNumber::Main).unwrap();
    for blk in 0..num_blocks {
        let mut page = Page::new();
        page.add_item(format!("page-{blk}").as_bytes()).unwrap();
        page.set_checksum();
        dm.extend_page(rel, ForkNumber::Main, blk, &page).unwrap();
    }
    (dm, rel)
}

#[test]
fn sync_scan_late_joiner_starts_at_leader_and_wraps_around() {
    let table = SyncScanTable::new();
    let rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 100);
    let nblocks = 10u32;

    // Leader starts at block 0 and advances through blocks 0..5 (reporting every block).
    let mut leader =
        SyncSeqScan::new(&table, rel, ForkNumber::Main, nblocks).with_report_interval(1);
    assert_eq!(leader.start_block(), 0);
    let leader_first_half: Vec<u32> = (&mut leader).take(5).collect();
    assert_eq!(leader_first_half, vec![0, 1, 2, 3, 4]);

    // Late joiner starts where leader last reported (block 4), scans 4..10 then wraps 0..4.
    let joiner = SyncSeqScan::new(&table, rel, ForkNumber::Main, nblocks).with_report_interval(1);
    assert_eq!(joiner.start_block(), 4);
    let joiner_blocks: Vec<u32> = joiner.collect();
    assert_eq!(joiner_blocks, vec![4, 5, 6, 7, 8, 9, 0, 1, 2, 3]);

    // Every block in 0..10 was visited exactly once.
    let unique: HashSet<u32> = joiner_blocks.into_iter().collect();
    assert_eq!(unique.len(), nblocks as usize);
}

#[test]
fn sync_scan_table_evicts_lru_entry_beyond_capacity() {
    let table = SyncScanTable::with_capacity(2);
    let rel1 = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 1);
    let rel2 = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 2);
    let rel3 = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 3);

    table.report_location(rel1, ForkNumber::Main, 10);
    table.report_location(rel2, ForkNumber::Main, 20);
    assert_eq!(table.len(), 2);

    // Touch rel1 so rel2 becomes the LRU entry.
    assert_eq!(table.get_location(rel1, ForkNumber::Main, 50), 10);

    // Adding rel3 evicts rel2 while preserving rel1.
    table.report_location(rel3, ForkNumber::Main, 30);
    assert_eq!(table.len(), 2);
    assert_eq!(table.get_location(rel1, ForkNumber::Main, 50), 10);
    assert_eq!(table.get_location(rel2, ForkNumber::Main, 50), 0);
    assert_eq!(table.get_location(rel3, ForkNumber::Main, 50), 30);
}

#[test]
fn async_io_engine_prefetches_pages_in_background() {
    let dir = temp_pg_data("aio");
    let (dm, rel) = setup_relation(&dir, 6);
    let bpm = BufferPoolManager::new(dm, 8);

    // Worker mode spawns background threads and reads pages asynchronously.
    let worker_engine = AsyncIoEngine::for_pool(&bpm, IoMethod::Worker, DEFAULT_IO_WORKERS);
    assert_eq!(worker_engine.method(), IoMethod::Worker);
    assert_eq!(worker_engine.worker_count(), DEFAULT_IO_WORKERS);

    let handles: Vec<_> = (0..6u32)
        .map(|blk| worker_engine.submit_read(BufferTag::new(rel, ForkNumber::Main, blk)))
        .collect();

    for (blk, handle) in handles.into_iter().enumerate() {
        let page = handle.wait().unwrap();
        assert_eq!(page.get_item(1), Some(format!("page-{blk}").as_bytes()));
        assert!(page.verify_checksum());
    }

    // IoUring mode resolves cleanly to Worker on non-io_uring builds.
    let uring_engine = AsyncIoEngine::for_pool(&bpm, IoMethod::IoUring, 2);
    assert_eq!(uring_engine.method(), IoMethod::IoUring);
    assert_eq!(uring_engine.method().effective(), IoMethod::Worker);
    assert_eq!(uring_engine.worker_count(), 2);
    let p0 = uring_engine
        .submit_read(BufferTag::new(rel, ForkNumber::Main, 0))
        .wait()
        .unwrap();
    assert_eq!(p0.get_item(1), Some(b"page-0".as_slice()));

    // Sync mode spawns 0 worker threads and completes immediately.
    let sync_engine = AsyncIoEngine::for_pool(&bpm, IoMethod::Sync, 4);
    assert_eq!(sync_engine.worker_count(), 0);
    let h = sync_engine.submit_read(BufferTag::new(rel, ForkNumber::Main, 3));
    assert!(h.is_ready());
    assert_eq!(h.wait().unwrap().get_item(1), Some(b"page-3".as_slice()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn read_stream_prefetches_with_sync_scan_and_ring_buffer() {
    let dir = temp_pg_data("stream_ring");
    let (dm, rel) = setup_relation(&dir, 16);
    let bpm = BufferPoolManager::new(dm, 6);
    let engine = AsyncIoEngine::for_pool(&bpm, IoMethod::Worker, 2);

    // Warm up two hot pages (blocks 0 and 1) with usage_count == 3.
    let hot0 = BufferTag::new(rel, ForkNumber::Main, 0);
    let hot1 = BufferTag::new(rel, ForkNumber::Main, 1);
    for _ in 0..3 {
        let b0 = bpm.read_buffer(hot0).unwrap();
        let b1 = bpm.read_buffer(hot1).unwrap();
        bpm.unpin_buffer(b0, false).unwrap();
        bpm.unpin_buffer(b1, false).unwrap();
    }
    let hot0_frame = bpm.buf_table().lookup_tag(&hot0).unwrap();
    let hot1_frame = bpm.buf_table().lookup_tag(&hot1).unwrap();

    // Leader starts a synchronized scan + ReadStream with 4-block prefetch lookahead
    // and a 2-slot BulkRead ring buffer.
    let leader_scan = bpm
        .start_sync_scan(rel, ForkNumber::Main)
        .unwrap()
        .with_report_interval(1);
    let mut ring = BufferAccessStrategy::with_size(BufferAccessStrategyType::BulkRead, 2).unwrap();
    let mut stream = ReadStream::new(rel, ForkNumber::Main, leader_scan, &engine, 4);

    let mut visited = Vec::new();
    while let Some((tag, buf_id)) = stream.next_buffer(&bpm, Some(&mut ring)).unwrap() {
        assert_eq!(
            bpm.blocks().read(buf_id).get_item(1),
            Some(format!("page-{}", tag.block_num).as_bytes())
        );
        visited.push(tag.block_num);
        bpm.unpin_buffer(buf_id, false).unwrap();
    }

    assert_eq!(visited.len(), 16);
    assert!(stream.cache_hit_count() >= 2); // hot0 & hot1 were already cached
    assert!(stream.prefetched_count() >= 12);

    // Hot pages stayed cached (3 from warmup + 1 from the scan's cache hit = 4)
    // and were never evicted despite scanning all 16 blocks!
    assert_eq!(bpm.buf_table().lookup_tag(&hot0), Some(hot0_frame));
    assert_eq!(bpm.buf_table().lookup_tag(&hot1), Some(hot1_frame));
    assert_eq!(bpm.descs()[hot0_frame].usage_count(), 4);
    assert_eq!(bpm.descs()[hot1_frame].usage_count(), 4);

    // A follow-up scan sees the reported sync-scan location (> 0).
    let second_scan = bpm.start_sync_scan(rel, ForkNumber::Main).unwrap();
    assert!(second_scan.start_block() > 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn read_stream_supports_scattered_bitmap_scan_blocks() {
    let dir = temp_pg_data("bitmap");
    let (dm, rel) = setup_relation(&dir, 12);
    let bpm = BufferPoolManager::new(dm, 8);
    let engine = AsyncIoEngine::for_pool(&bpm, IoMethod::Worker, 2);

    // Non-sequential block list like a Bitmap Heap Scan.
    let target_blocks = vec![11u32, 2, 9, 0, 7, 4];
    let mut stream = ReadStream::new(
        rel,
        ForkNumber::Main,
        target_blocks.iter().copied(),
        &engine,
        3,
    );

    let mut read_order = Vec::new();
    while let Some((tag, buf_id)) = stream.next_buffer(&bpm, None).unwrap() {
        assert_eq!(
            bpm.blocks().read(buf_id).get_item(1),
            Some(format!("page-{}", tag.block_num).as_bytes())
        );
        read_order.push(tag.block_num);
        bpm.unpin_buffer(buf_id, false).unwrap();
    }

    assert_eq!(read_order, target_blocks);
    assert_eq!(stream.prefetched_count(), target_blocks.len());
    assert_eq!(stream.cache_hit_count(), 0);

    let _ = fs::remove_dir_all(&dir);
}
