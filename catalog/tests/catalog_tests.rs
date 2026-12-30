//! Integration tests for PostgreSQL-style system catalog and `ANALYZE` statistics.

use catalog::{Catalog, CatalogError, ColumnStats, DataType, IndexAccessMethod, StatValue};

#[test]
fn catalog_registers_tables_indexes_and_resolves_oids() {
    let mut cat = Catalog::new();
    let emp_oid = cat
        .create_table(
            "employees",
            vec![
                ("id", DataType::Int4, true),
                ("dept_id", DataType::Int4, true),
                ("salary", DataType::Int8, false),
            ],
        )
        .unwrap();

    assert_eq!(cat.table_oid_by_name("EMPLOYEES"), Some(emp_oid));
    let tbl = cat.table_by_oid(emp_oid).unwrap();
    assert_eq!(tbl.columns.len(), 3);
    assert_eq!(tbl.column_by_name("salary").unwrap().attnum, 3);

    // Duplicate table rejected.
    assert_eq!(
        cat.create_table("employees", vec![("x", DataType::Int4, false)]),
        Err(CatalogError::RelationAlreadyExists("employees".to_string()))
    );

    // Register B-tree primary key index.
    let idx_oid = cat
        .create_index(
            "employees_pkey",
            "employees",
            &["id"],
            IndexAccessMethod::BTree,
            true,
            true,
            10,
            2,
        )
        .unwrap();
    let tbl = cat.table_by_oid(emp_oid).unwrap();
    assert_eq!(tbl.indexes.len(), 1);
    assert_eq!(tbl.indexes[0].oid, idx_oid);
    assert!(tbl.indexes[0].is_primary);
}

#[test]
fn analyze_table_computes_mcv_histogram_null_frac_and_correlation() {
    let mut cat = Catalog::new();
    cat.create_table(
        "events",
        vec![
            ("seq_id", DataType::Int4, true),
            ("status", DataType::Text, false),
        ],
    )
    .unwrap();

    // 100 rows: seq_id strictly increasing (correlation == 1.0);
    // status = 'ok' 60% of the time (MCV), NULL 10%, other values 30%.
    let mut rows = Vec::new();
    for i in 0..100_i64 {
        let status = if i < 60 {
            Some(StatValue::Text("ok".to_string()))
        } else if i < 70 {
            None
        } else {
            Some(StatValue::Text(format!("err_{i}")))
        };
        rows.push(vec![Some(StatValue::Int(i)), status]);
    }

    cat.analyze_table("events", &rows, 50, 10_000.0, 45)
        .unwrap();
    let tbl = cat.table_by_name("events").unwrap();

    let id_stats = tbl.column_stats(1).unwrap();
    assert!((id_stats.correlation - 1.0).abs() < 1e-6);
    assert!(id_stats.n_distinct < 0.0); // Unique in sample -> negative fraction.
    assert!(id_stats.histogram_bounds.len() >= 2);

    let status_stats = tbl.column_stats(2).unwrap();
    assert!((status_stats.null_frac - 0.10).abs() < 1e-6);
    assert_eq!(status_stats.mcv[0].0, StatValue::Text("ok".to_string()));
    assert!((status_stats.mcv[0].1 - 0.60).abs() < 1e-6);

    // Manual stats override works too.
    cat.set_column_stats("events", "seq_id", ColumnStats::default())
        .unwrap();
    assert_eq!(
        cat.table_by_name("events")
            .unwrap()
            .column_stats(1)
            .unwrap()
            .correlation,
        0.0
    );
}
