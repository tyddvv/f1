//! Integration tests for PostgreSQL-style `HeapTupleHeaderData` and tuple data layout.

use disk_manager::{
    AttrType, ColumnDef, Datum, HeapTuple, HeapTupleHeader, ItemPointer, Page, TupleError,
    HEAP_HASNULL, HEAP_HASVARWIDTH, HEAP_TUPLE_HEADER_FIXED_SIZE,
};

/// Schema matching the slide example:
/// ```sql
/// CREATE TABLE foo (
///     a INT PRIMARY KEY,
///     b INT NOT NULL,
///     c INT,
///     d DOUBLE,
///     e FLOAT
/// );
/// ```
fn foo_schema() -> Vec<ColumnDef> {
    vec![
        ColumnDef::new("a", AttrType::Int4, true),
        ColumnDef::new("b", AttrType::Int4, true),
        ColumnDef::new("c", AttrType::Int4, false),
        ColumnDef::new("d", AttrType::Float8, false),
        ColumnDef::new("e", AttrType::Float4, false),
    ]
}

#[test]
fn foo_table_no_nulls_exact_alignment_and_roundtrip() {
    let schema = foo_schema();
    let ctid = ItemPointer {
        block: 0,
        offset: 1,
    };
    let values = vec![
        Datum::Int4(10),
        Datum::Int4(20),
        Datum::Int4(30),
        Datum::Float8(3.5),
        Datum::Float4(1.25),
    ];

    let tuple = HeapTuple::form(100, 0, ctid, &schema, &values).unwrap();
    assert_eq!(tuple.header.t_xmin, 100);
    assert_eq!(tuple.header.t_xmax, 0);
    assert_eq!(tuple.header.t_cid, 0);
    assert_eq!(tuple.header.t_ctid, ctid);
    assert_eq!(tuple.header.natts(), 5);
    assert!(!tuple.header.has_nulls());
    assert!(!tuple.header.has_varwidth());
    assert_eq!(tuple.header.t_hoff, 24);
    assert_eq!(tuple.header.t_bits, Vec::<u8>::new());

    // Header (24) + a(4) + b(4) + c(4) + pad(4 for Float8 align 8) + d(8) + e(4) = 52 bytes
    assert_eq!(tuple.len(), 52);

    // Store inside an 8 KiB slotted page and read back.
    let mut page = Page::new();
    let off = page.add_item(tuple.as_bytes()).unwrap();
    let raw = page.get_item(off).unwrap();
    let (decoded_hdr, decoded_vals) = HeapTuple::deform(raw, &schema).unwrap();

    assert_eq!(decoded_hdr, tuple.header);
    assert_eq!(decoded_vals, values);
}

#[test]
fn foo_table_with_null_uses_bitmap_and_skips_data_bytes() {
    let schema = foo_schema();
    let ctid = ItemPointer {
        block: 0,
        offset: 2,
    };
    let values = vec![
        Datum::Int4(1),
        Datum::Int4(2),
        Datum::Null, // c is NULL -> bit 2 cleared, 0 bytes in data area
        Datum::Float8(4.5),
        Datum::Float4(2.5),
    ];

    let tuple = HeapTuple::form(101, 1, ctid, &schema, &values).unwrap();
    assert!(tuple.header.has_nulls());
    assert_eq!(tuple.header.t_infomask & HEAP_HASNULL, HEAP_HASNULL);
    // 1-byte null bitmap fits inside byte 23 (padding byte of 24-byte MAXALIGNed header).
    assert_eq!(tuple.header.t_hoff, 24);
    assert_eq!(tuple.header.t_bits.len(), 1);
    assert!(!tuple.header.is_null(0));
    assert!(!tuple.header.is_null(1));
    assert!(tuple.header.is_null(2));
    assert!(!tuple.header.is_null(3));
    assert!(!tuple.header.is_null(4));

    // Header (24) + a(4) + b(4) + d(8, already 8-byte aligned!) + e(4) = 44 bytes
    assert_eq!(tuple.len(), 44);

    let (decoded_hdr, decoded_vals) = HeapTuple::deform(tuple.as_bytes(), &schema).unwrap();
    assert_eq!(decoded_hdr, tuple.header);
    assert_eq!(decoded_vals, values);
}

#[test]
fn varwidth_text_and_bytea_roundtrip() {
    let schema = vec![
        ColumnDef::new("id", AttrType::Int8, true),
        ColumnDef::new("name", AttrType::Text, false),
        ColumnDef::new("payload", AttrType::Bytea, false),
    ];
    let ctid = ItemPointer {
        block: 3,
        offset: 7,
    };
    let values = vec![
        Datum::Int8(42),
        Datum::Text("postgres".to_string()),
        Datum::Bytea(vec![0xDE, 0xAD, 0xBE, 0xEF]),
    ];

    let tuple = HeapTuple::form(200, 2, ctid, &schema, &values).unwrap();
    assert!(tuple.header.has_varwidth());
    assert_eq!(tuple.header.t_infomask & HEAP_HASVARWIDTH, HEAP_HASVARWIDTH);
    assert!(!tuple.header.has_nulls());

    let (decoded_hdr, decoded_vals) = HeapTuple::deform(tuple.as_bytes(), &schema).unwrap();
    assert_eq!(decoded_hdr, tuple.header);
    assert_eq!(decoded_vals, values);
}

#[test]
fn rejects_null_in_not_null_column_and_type_mismatch() {
    let schema = foo_schema();
    let ctid = ItemPointer {
        block: 0,
        offset: 1,
    };

    let err_null = HeapTuple::form(
        1,
        0,
        ctid,
        &schema,
        &[
            Datum::Int4(1),
            Datum::Null, // b is NOT NULL
            Datum::Null,
            Datum::Float8(1.0),
            Datum::Float4(1.0),
        ],
    )
    .unwrap_err();
    assert_eq!(err_null, TupleError::NullNotAllowed { column: 1 });

    let err_type = HeapTuple::form(
        1,
        0,
        ctid,
        &schema,
        &[
            Datum::Int4(1),
            Datum::Int4(2),
            Datum::Text("wrong".to_string()),
            Datum::Float8(1.0),
            Datum::Float4(1.0),
        ],
    )
    .unwrap_err();
    assert_eq!(
        err_type,
        TupleError::TypeMismatch {
            column: 2,
            expected: "INT4",
            actual: "TEXT",
        }
    );
}

#[test]
fn header_rejects_truncated_bytes() {
    let short = vec![0u8; HEAP_TUPLE_HEADER_FIXED_SIZE - 1];
    let err = HeapTupleHeader::decode(&short).unwrap_err();
    assert_eq!(
        err,
        TupleError::Truncated {
            expected: HEAP_TUPLE_HEADER_FIXED_SIZE,
            actual: HEAP_TUPLE_HEADER_FIXED_SIZE - 1,
        }
    );
}
