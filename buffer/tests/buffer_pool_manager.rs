//! End-to-end integration tests for `BufferPoolManager` backed by `DiskManager`.

use buffer::{
    BufferAccessStrategy, BufferAccessStrategyType, BufferError, BufferPoolManager, BufferTag,
};
use disk_manager::{DiskManager, ForkNumber, Page, RelFileLocator, TEMPLATE1_DB_OID};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

fn temp_pg_data(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("f1_bpm_{prefix}_{}_{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn setup_relation(pg_data: &PathBuf, num_blocks: u32) -> (DiskManager, RelFileLocator) {
    let dm = DiskManager::new(pg_data);
    dm.init_layout().unwrap();
    let rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 16384);
    dm.create_relation(rel, ForkNumber::Main).unwrap();
    for blk in 0..num_blocks {
        let mut page = Page::new();
        page.add_item(format!("blk-{blk}").as_bytes()).unwrap();
        page.set_checksum();
        dm.extend_page(rel, ForkNumber::Main, blk, &page).unwrap();
    }
    (dm, rel)
}

#[test]
fn read_extend_modify_flush_and_cache_hit() {
    let dir = temp_pg_data("hit");
    let (dm, rel) = setup_relation(&dir, 1);
    let bpm = BufferPoolManager::new(dm, 4);

    let t0 = BufferTag::new(rel, ForkNumber::Main, 0);
    let b0 = bpm.read_buffer(t0).unwrap();
    assert_eq!(bpm.descs()[b0].refcount(), 1);
    assert_eq!(bpm.descs()[b0].usage_count(), 1);
    assert_eq!(bpm.blocks().read(b0).get_item(1), Some(b"blk-0".as_slice()));

    // Second read hits cache without touching disk.
    let b0_again = bpm.read_buffer(t0).unwrap();
    assert_eq!(b0, b0_again);
    assert_eq!(bpm.descs()[b0].refcount(), 2);
    assert_eq!(bpm.descs()[b0].usage_count(), 2);
    bpm.unpin_buffer(b0_again, false).unwrap();

    // Mutate frame and unpin dirty.
    {
        let mut guard = bpm.blocks().write(b0);
        guard.add_item(b"updated").unwrap();
        guard.set_checksum();
    }
    bpm.unpin_buffer(b0, true).unwrap();
    assert!(bpm.descs()[b0].is_dirty());

    // Extend a brand-new block through BufferPoolManager.
    let mut p1 = Page::new();
    p1.add_item(b"extended-1").unwrap();
    p1.set_checksum();
    let (t1, b1) = bpm
        .extend_relation(rel, ForkNumber::Main, p1, None)
        .unwrap();
    assert_eq!(t1.block_num, 1);
    bpm.unpin_buffer(b1, false).unwrap();

    // Flush all writes dirty block 0 to disk and clears BM_DIRTY.
    bpm.flush_all().unwrap();
    assert!(!bpm.descs()[b0].is_dirty());

    let disk_p0 = bpm
        .disk_manager()
        .read_page(rel, ForkNumber::Main, 0)
        .unwrap();
    assert_eq!(disk_p0.get_item(2), Some(b"updated".as_slice()));
    assert!(disk_p0.verify_checksum());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dirty_page_written_back_on_eviction() {
    let dir = temp_pg_data("evict");
    let (dm, rel) = setup_relation(&dir, 3);
    let bpm = BufferPoolManager::new(dm, 2);

    let t0 = BufferTag::new(rel, ForkNumber::Main, 0);
    let t1 = BufferTag::new(rel, ForkNumber::Main, 1);
    let t2 = BufferTag::new(rel, ForkNumber::Main, 2);

    // Load blk 0 and dirty it.
    let b0 = bpm.read_buffer(t0).unwrap();
    {
        let mut guard = bpm.blocks().write(b0);
        guard.add_item(b"dirty-0").unwrap();
        guard.set_checksum();
    }
    bpm.unpin_buffer(b0, true).unwrap();

    // Load blk 1 (fills the 2-frame pool).
    let b1 = bpm.read_buffer(t1).unwrap();
    bpm.unpin_buffer(b1, false).unwrap();

    // Loading blk 2 must evict a frame and flush blk 0 if it was selected.
    let b2 = bpm.read_buffer(t2).unwrap();
    bpm.unpin_buffer(b2, false).unwrap();

    // Force-evict or read blk 0 back and confirm our dirty tuple survived.
    let b0_reloaded = bpm.read_buffer(t0).unwrap();
    assert_eq!(
        bpm.blocks().read(b0_reloaded).get_item(2),
        Some(b"dirty-0".as_slice())
    );
    bpm.unpin_buffer(b0_reloaded, false).unwrap();

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn no_free_buffers_when_all_frames_pinned() {
    let dir = temp_pg_data("pinned");
    let (dm, rel) = setup_relation(&dir, 3);
    let bpm = BufferPoolManager::new(dm, 2);

    let b0 = bpm
        .read_buffer(BufferTag::new(rel, ForkNumber::Main, 0))
        .unwrap();
    let b1 = bpm
        .read_buffer(BufferTag::new(rel, ForkNumber::Main, 1))
        .unwrap();

    let err = bpm
        .read_buffer(BufferTag::new(rel, ForkNumber::Main, 2))
        .unwrap_err();
    assert!(matches!(err, BufferError::NoFreeBuffers));

    bpm.unpin_buffer(b0, false).unwrap();
    bpm.unpin_buffer(b1, false).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bulk_read_ring_protects_hot_pages_on_disk_scan() {
    let dir = temp_pg_data("seqscan");
    let (dm, rel) = setup_relation(&dir, 14);
    let bpm = BufferPoolManager::new(dm, 6);

    // Pin blocks 0 and 1 repeatedly so they become hot (usage_count == 3).
    let hot0 = BufferTag::new(rel, ForkNumber::Main, 0);
    let hot1 = BufferTag::new(rel, ForkNumber::Main, 1);
    for _ in 0..3 {
        let id0 = bpm.read_buffer(hot0).unwrap();
        let id1 = bpm.read_buffer(hot1).unwrap();
        bpm.unpin_buffer(id0, false).unwrap();
        bpm.unpin_buffer(id1, false).unwrap();
    }
    let hot0_frame = bpm.buf_table().lookup_tag(&hot0).unwrap();
    let hot1_frame = bpm.buf_table().lookup_tag(&hot1).unwrap();
    assert_eq!(bpm.descs()[hot0_frame].usage_count(), 3);
    assert_eq!(bpm.descs()[hot1_frame].usage_count(), 3);

    // Run a sequential scan over blocks 2..14 using a 2-slot BulkRead ring.
    let mut ring = BufferAccessStrategy::with_size(BufferAccessStrategyType::BulkRead, 2).unwrap();
    for blk in 2..14u32 {
        let tag = BufferTag::new(rel, ForkNumber::Main, blk);
        let buf_id = bpm.read_buffer_with_strategy(tag, Some(&mut ring)).unwrap();
        assert_eq!(
            bpm.blocks().read(buf_id).get_item(1),
            Some(format!("blk-{blk}").as_bytes())
        );
        bpm.unpin_buffer(buf_id, false).unwrap();
    }

    // Both hot pages are still cached with untouched usage_count == 3!
    assert_eq!(bpm.buf_table().lookup_tag(&hot0), Some(hot0_frame));
    assert_eq!(bpm.buf_table().lookup_tag(&hot1), Some(hot1_frame));
    assert_eq!(bpm.descs()[hot0_frame].usage_count(), 3);
    assert_eq!(bpm.descs()[hot1_frame].usage_count(), 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bulk_read_rejects_dirty_ring_frame_without_flushing() {
    let dir = temp_pg_data("reject_dirty");
    let (dm, rel) = setup_relation(&dir, 4);
    let bpm = BufferPoolManager::new(dm, 4);
    let mut ring = BufferAccessStrategy::with_size(BufferAccessStrategyType::BulkRead, 2).unwrap();

    // Load blocks 0 and 1 into the 2-slot BulkRead ring.
    let t0 = BufferTag::new(rel, ForkNumber::Main, 0);
    let b0 = bpm.read_buffer_with_strategy(t0, Some(&mut ring)).unwrap();
    // Simulate another query dirtying block 0 while it sits in the ring.
    bpm.blocks().write(b0).add_item(b"not-flushed").unwrap();
    bpm.unpin_buffer(b0, true).unwrap();

    let t1 = BufferTag::new(rel, ForkNumber::Main, 1);
    let b1 = bpm.read_buffer_with_strategy(t1, Some(&mut ring)).unwrap();
    bpm.unpin_buffer(b1, false).unwrap();

    // Reading block 2 wraps to slot 0 (which holds dirty block 0).
    // BulkRead must reject it and leave it dirty/unflushed in RAM.
    let t2 = BufferTag::new(rel, ForkNumber::Main, 2);
    let b2 = bpm.read_buffer_with_strategy(t2, Some(&mut ring)).unwrap();
    assert_ne!(b2, b0);
    bpm.unpin_buffer(b2, false).unwrap();

    // Block 0 is still dirty in memory and was NOT synchronously flushed to disk.
    assert!(bpm.descs()[b0].is_dirty());
    assert_eq!(bpm.buf_table().lookup_tag(&t0), Some(b0));
    let disk_p0 = bpm
        .disk_manager()
        .read_page(rel, ForkNumber::Main, 0)
        .unwrap();
    assert_eq!(disk_p0.item_count(), 1);

    let _ = fs::remove_dir_all(&dir);
}
