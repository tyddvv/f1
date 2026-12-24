//! Integration tests for PostgreSQL-style TOAST out-of-line chunking and compression.

use disk_manager::{
    should_toast, AttrType, ColumnDef, Datum, DiskManager, ForkNumber, HeapTuple, ItemPointer,
    Page, RelFileLocator, ToastCompression, ToastError, ToastPointer, ToastTable, HEAP_HASEXTERNAL,
    TEMPLATE1_DB_OID, TOAST_POINTER_SIZE,
};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_pg_data(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("pg_toast_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn large_text_exceeding_page_is_toasted_and_detoasted_exactly() {
    let pg_data = temp_pg_data("large_text");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();

    // Dedicated TOAST relation (like pg_toast.pg_toast_16389).
    let toast_rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 9001);
    let mut toast = ToastTable::new(&dm, toast_rel);

    // Build a 12 KiB non-repetitive payload (exceeds 8 KiB BLCKSZ!).
    let original: Vec<u8> = (0usize..12_288).map(|i| (i % 251) as u8).collect();
    assert!(should_toast(original.len()));

    let ptr = toast.toast_value(&original, false).unwrap();
    assert_eq!(ptr.compression, ToastCompression::None);
    assert_eq!(ptr.raw_size as usize, original.len());
    assert_eq!(ptr.ext_size as usize, original.len());
    assert_eq!(ptr.toast_rel_id, 9001);

    // Store the 18-byte ToastPointer inside a normal HeapTuple on an 8 KiB page!
    let encoded_ptr = ptr.encode();
    assert_eq!(encoded_ptr.len(), TOAST_POINTER_SIZE);

    let schema = vec![
        ColumnDef::new("id", AttrType::Int4, true),
        ColumnDef::new("data", AttrType::Int4, false),
        ColumnDef::new("contents", AttrType::Bytea, false),
    ];
    let ctid = ItemPointer {
        block: 0,
        offset: 1,
    };
    let mut tuple = HeapTuple::form(
        10,
        0,
        ctid,
        &schema,
        &[
            Datum::Int4(1),
            Datum::Int4(99),
            Datum::Bytea(encoded_ptr.to_vec()),
        ],
    )
    .unwrap();
    tuple.header.t_infomask |= HEAP_HASEXTERNAL;
    tuple.data[20..22].copy_from_slice(&tuple.header.t_infomask.to_le_bytes());

    let mut page = Page::new();
    let off = page.add_item(tuple.as_bytes()).unwrap();
    let raw = page.get_item(off).unwrap();
    let (hdr, vals) = HeapTuple::deform(raw, &schema).unwrap();
    assert_eq!(hdr.t_infomask & HEAP_HASEXTERNAL, HEAP_HASEXTERNAL);

    let Datum::Bytea(ptr_bytes) = &vals[2] else {
        panic!("expected Bytea TOAST pointer");
    };
    let decoded_ptr = ToastPointer::decode(ptr_bytes).unwrap();
    assert_eq!(decoded_ptr, ptr);

    // Detoast spans multiple pages in the TOAST relation and returns exact original bytes.
    assert!(dm.nblocks(toast_rel, ForkNumber::Main).unwrap() >= 2);
    let restored = toast.detoast_value(&decoded_ptr).unwrap();
    assert_eq!(restored, original);

    fs::remove_dir_all(&pg_data).unwrap();
}

#[test]
fn repetitive_value_uses_compression_and_roundtrips() {
    let pg_data = temp_pg_data("compress");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();

    let toast_rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 9002);
    let mut toast = ToastTable::new(&dm, toast_rel);

    let original = vec![b'A'; 10_000];
    let ptr = toast.toast_value(&original, true).unwrap();
    assert_eq!(ptr.compression, ToastCompression::Rle);
    assert!(ptr.ext_size < ptr.raw_size);

    let restored = toast.detoast_value(&ptr).unwrap();
    assert_eq!(restored, original);

    fs::remove_dir_all(&pg_data).unwrap();
}

#[test]
fn multiple_values_coexist_in_same_toast_table() {
    let pg_data = temp_pg_data("multi");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();

    let toast_rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 9003);
    let mut toast = ToastTable::new(&dm, toast_rel);

    let v1 = vec![b'X'; 5_000];
    let v2 = (0usize..6_000).map(|i| (i % 127) as u8).collect::<Vec<_>>();
    let p1 = toast.toast_value(&v1, true).unwrap();
    let p2 = toast.toast_value(&v2, false).unwrap();

    assert_ne!(p1.value_id, p2.value_id);
    assert_eq!(toast.detoast_value(&p2).unwrap(), v2);
    assert_eq!(toast.detoast_value(&p1).unwrap(), v1);

    fs::remove_dir_all(&pg_data).unwrap();
}

#[test]
fn toast_pointer_rejects_bad_tag_and_short_bytes() {
    assert_eq!(
        ToastPointer::decode(&[0u8; 5]).unwrap_err(),
        ToastError::Truncated {
            expected: TOAST_POINTER_SIZE,
            actual: 5,
        }
    );
    assert_eq!(
        ToastPointer::decode(&[0xFFu8; TOAST_POINTER_SIZE]).unwrap_err(),
        ToastError::InvalidPointerTag
    );
}
