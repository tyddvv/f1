//! Integration tests for PostgreSQL-style `BufferTag` and partitioned `BufTable`.

use buffer::{BufTable, BufferTag, NUM_BUFFER_PARTITIONS};
use disk_manager::{ForkNumber, RelFileLocator, TEMPLATE1_DB_OID};
use std::sync::Arc;
use std::thread;

#[test]
fn buffer_tag_hash_and_partition_are_deterministic() {
    let rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 6783);
    let t1 = BufferTag::new(rel, ForkNumber::Main, 0);
    let t2 = BufferTag::new(rel, ForkNumber::Main, 0);
    let t3 = BufferTag::new(rel, ForkNumber::Fsm, 0);

    assert_eq!(t1.hash_code(), t2.hash_code());
    assert_eq!(t1.partition(), t2.partition());
    assert!(t1.partition() < NUM_BUFFER_PARTITIONS);
    assert_ne!(t1.hash_code(), t3.hash_code());
}

#[test]
fn buf_table_insert_lookup_delete_and_collision() {
    let table = BufTable::new(256);
    assert_eq!(table.num_partitions(), NUM_BUFFER_PARTITIONS);
    assert_eq!(table.len(), 0);

    let rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 6783);
    let tag = BufferTag::new(rel, ForkNumber::Main, 42);
    let hash = tag.hash_code();

    // First insert succeeds and returns None.
    assert_eq!(table.insert(tag, hash, 7), None);
    assert_eq!(table.len(), 1);
    assert_eq!(table.lookup(&tag, hash), Some(7));

    // Duplicate insert returns existing BufferId without overwriting (Postgres HASH_ENTER).
    assert_eq!(table.insert(tag, hash, 99), Some(7));
    assert_eq!(table.lookup(&tag, hash), Some(7));
    assert_eq!(table.len(), 1);

    // Delete removes and returns the previous BufferId.
    assert_eq!(table.delete(&tag, hash), Some(7));
    assert_eq!(table.lookup(&tag, hash), None);
    assert_eq!(table.delete(&tag, hash), None);
    assert_eq!(table.len(), 0);
}

#[test]
fn buf_table_supports_concurrent_partitioned_access() {
    let table = Arc::new(BufTable::new(1024));
    let rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 16389);

    let mut handles = Vec::new();
    for worker in 0..8usize {
        let tbl = Arc::clone(&table);
        handles.push(thread::spawn(move || {
            for i in 0..64u32 {
                let block = (worker as u32) * 64 + i;
                let tag = BufferTag::new(rel, ForkNumber::Main, block);
                assert_eq!(tbl.insert_tag(tag, block as usize), None);
                assert_eq!(tbl.lookup_tag(&tag), Some(block as usize));
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(table.len(), 8 * 64);
    for block in 0..(8 * 64u32) {
        let tag = BufferTag::new(rel, ForkNumber::Main, block);
        assert_eq!(table.lookup_tag(&tag), Some(block as usize));
    }
}
