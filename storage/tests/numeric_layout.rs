//! Integration tests for PostgreSQL-style base-10000 `Numeric` values and tuple encoding.

use disk_manager::{
    AttrType, ColumnDef, Datum, HeapTuple, ItemPointer, Numeric, NumericError, Page,
    HEAP_HASVARWIDTH,
};

#[test]
fn exact_decimal_addition_avoids_float_rounding_error() {
    let a = Numeric::parse("0.1").unwrap();
    let b = Numeric::parse("0.2").unwrap();
    let sum = a.add(&b).unwrap();
    assert_eq!(sum.to_string(), "0.3");
    assert_eq!(sum, Numeric::parse("0.3").unwrap());
}

#[test]
fn preserves_display_scale_and_large_precision() {
    let price = Numeric::parse("123456789012345678901234567890.1200").unwrap();
    assert_eq!(price.dscale, 4);
    assert_eq!(price.to_string(), "123456789012345678901234567890.1200");

    let one_cent = Numeric::parse("0.01").unwrap();
    let total = price.add(&one_cent).unwrap();
    assert_eq!(total.to_string(), "123456789012345678901234567890.1300");

    let zero_two = Numeric::parse("0.00").unwrap();
    assert!(zero_two.is_zero());
    assert_eq!(zero_two.to_string(), "0.00");
}

#[test]
fn negative_and_special_values_roundtrip() {
    for literal in ["-42.75", "-0.0001", "NaN", "Infinity", "-Infinity"] {
        let n = Numeric::parse(literal).unwrap();
        let decoded = Numeric::decode(&n.encode()).unwrap();
        assert_eq!(decoded, n);
        assert_eq!(decoded.to_string(), literal);
    }

    let err = Numeric::pos_inf().add(&Numeric::neg_inf()).unwrap_err();
    assert_eq!(err, NumericError::UndefinedOperation);
}

#[test]
fn numeric_roundtrips_inside_heap_tuple_and_page() {
    let schema = vec![
        ColumnDef::new("id", AttrType::Int4, true),
        ColumnDef::new("balance", AttrType::Numeric, true),
        ColumnDef::new("discount", AttrType::Numeric, false),
    ];
    let ctid = ItemPointer {
        block: 0,
        offset: 1,
    };
    let values = vec![
        Datum::Int4(7),
        Datum::Numeric(Numeric::parse("99999999999999999.99").unwrap()),
        Datum::Numeric(Numeric::parse("-12.50").unwrap()),
    ];

    let tuple = HeapTuple::form(300, 0, ctid, &schema, &values).unwrap();
    assert!(tuple.header.has_varwidth());
    assert_eq!(tuple.header.t_infomask & HEAP_HASVARWIDTH, HEAP_HASVARWIDTH);
    assert!(!tuple.header.has_nulls());

    let mut page = Page::new();
    let off = page.add_item(tuple.as_bytes()).unwrap();
    let raw = page.get_item(off).unwrap();
    let (decoded_hdr, decoded_vals) = HeapTuple::deform(raw, &schema).unwrap();

    assert_eq!(decoded_hdr, tuple.header);
    assert_eq!(decoded_vals, values);
}
