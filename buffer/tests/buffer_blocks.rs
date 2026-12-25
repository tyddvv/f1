//! Integration tests for PostgreSQL-style `BufferBlocks` frame storage.

use buffer::{BufTable, BufferBlocks, BufferTag};
use disk_manager::{ForkNumber, Page, RelFileLocator, BLCKSZ, TEMPLATE1_DB_OID};
use std::sync::Arc;
use std::thread;

#[test]
fn buffer_blocks_allocates_fixed_size_frames() {
    let blocks = BufferBlocks::new(16);
    assert_eq!(blocks.len(), 16);
    assert!(!blocks.is_empty());
    assert_eq!(blocks.total_bytes(), 16 * BLCKSZ);
}

#[test]
fn load_modify_copy_and_clear_frame() {
    let blocks = BufferBlocks::new(4);

    let mut page = Page::new();
    let off = page.add_item(b"hello-frame").unwrap();
    page.set_checksum();
    blocks.load_page(2, page);

    // Read directly through guard.
    {
        let guard = blocks.read(2);
        assert_eq!(guard.get_item(off), Some(b"hello-frame".as_slice()));
        assert!(guard.verify_checksum());
    }

    // Mutate in place via write guard.
    {
        let mut guard = blocks.write(2);
        let off2 = guard.add_item(b"second-tuple").unwrap();
        assert_eq!(off2, 2);
        guard.set_checksum();
    }

    // Copy out and verify both tuples persisted in frame 2.
    let copied = blocks.copy_page_out(2);
    assert_eq!(copied.get_item(1), Some(b"hello-frame".as_slice()));
    assert_eq!(copied.get_item(2), Some(b"second-tuple".as_slice()));
    assert!(copied.verify_checksum());

    // Clearing resets the frame to an empty page.
    blocks.clear_frame(2);
    assert_eq!(blocks.read(2).item_count(), 0);
}

#[test]
fn concurrent_writes_to_distinct_frames_do_not_interfere() {
    let blocks = Arc::new(BufferBlocks::new(8));
    let table = Arc::new(BufTable::new(8));
    let rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 6783);

    let mut handles = Vec::new();
    for buf_id in 0..8usize {
        let blocks = Arc::clone(&blocks);
        let table = Arc::clone(&table);
        handles.push(thread::spawn(move || {
            let tag = BufferTag::new(rel, ForkNumber::Main, buf_id as u32);
            let mut p = Page::new();
            p.add_item(format!("frame-{buf_id}").as_bytes()).unwrap();
            p.set_checksum();
            blocks.load_page(buf_id, p);
            assert_eq!(table.insert_tag(tag, buf_id), None);
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    for buf_id in 0..8usize {
        let tag = BufferTag::new(rel, ForkNumber::Main, buf_id as u32);
        let looked_up = table.lookup_tag(&tag).unwrap();
        assert_eq!(looked_up, buf_id);
        let guard = blocks.read(looked_up);
        assert_eq!(
            guard.get_item(1),
            Some(format!("frame-{buf_id}").as_bytes())
        );
        assert!(guard.verify_checksum());
    }
}
