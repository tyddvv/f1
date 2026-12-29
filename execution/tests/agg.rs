//! Integration tests for PostgreSQL's `nodeAgg` aggregation executor in
//! `execution::agg` (`AGG_PLAIN`, `AGG_SORTED`, `AGG_HASHED` + PG 13+ disk
//! spilling, and `AGG_MIXED` / `GROUPING SETS`).

use execution::agg::{AggFunc, AggNode, AggSpec, AggStrategy, AggValue, GroupRow};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("f1_exec_agg_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn agg_plain_handles_empty_input_and_all_aggregate_functions() {
    let aggs = vec![
        AggSpec::count_star(),
        AggSpec::new(AggFunc::Count, 0),
        AggSpec::new(AggFunc::CountDistinct, 0),
        AggSpec::new(AggFunc::Sum, 0),
        AggSpec::new(AggFunc::Avg, 0),
        AggSpec::new(AggFunc::Min, 0),
        AggSpec::new(AggFunc::Max, 0),
    ];

    let mut plain = AggNode::new_plain(aggs.clone());

    // Empty table: SQL requires 1 output row with COUNT=0 and SUM/AVG/MIN/MAX=NULL.
    let empty_out = plain.execute(Vec::<Vec<AggValue>>::new()).unwrap();
    assert_eq!(empty_out.len(), 1);
    assert_eq!(empty_out[0].group_keys.len(), 0);
    assert_eq!(
        empty_out[0].values,
        vec![
            AggValue::Int64(0),
            AggValue::Int64(0),
            AggValue::Int64(0),
            AggValue::Null,
            AggValue::Null,
            AggValue::Null,
            AggValue::Null,
        ]
    );

    // Non-empty with NULLs and duplicates.
    let rows = vec![
        vec![AggValue::Int64(10)],
        vec![AggValue::Null],
        vec![AggValue::Int64(20)],
        vec![AggValue::Int64(10)],
        vec![AggValue::Int64(40)],
    ];
    let out = plain.execute(rows).unwrap();
    assert_eq!(plain.stats().strategy, AggStrategy::Plain);
    assert_eq!(plain.stats().tuples_input, 5);
    assert_eq!(out.len(), 1);
    assert_eq!(
        out[0].values,
        vec![
            AggValue::Int64(5),      // COUNT(*)
            AggValue::Int64(4),      // COUNT(col)
            AggValue::Int64(3),      // COUNT(DISTINCT col) -> {10, 20, 40}
            AggValue::Int64(80),     // SUM
            AggValue::Float64(20.0), // AVG
            AggValue::Int64(10),     // MIN
            AggValue::Int64(40),     // MAX
        ]
    );
}

#[test]
fn agg_sorted_streams_presorted_input_and_spills_external_sort_when_unsorted() {
    let dir = temp_dir("sorted");
    let aggs = vec![
        AggSpec::count_star(),
        AggSpec::new(AggFunc::Sum, 1),
        AggSpec::new(AggFunc::Max, 1),
    ];

    // 1. Presorted stream: O(1) memory, no sorting needed.
    let presorted_rows = vec![
        vec![AggValue::Text("a".into()), AggValue::Int64(5)],
        vec![AggValue::Text("a".into()), AggValue::Int64(15)],
        vec![AggValue::Text("b".into()), AggValue::Int64(7)],
        vec![AggValue::Null, AggValue::Int64(99)],
    ];
    let mut node_pre = AggNode::new_sorted(vec![0], aggs.clone(), 64 * 1024, true, dir.clone());
    let pre_out = node_pre.execute(presorted_rows).unwrap();
    assert_eq!(node_pre.stats().strategy, AggStrategy::Sorted);
    assert!(!node_pre.stats().used_external_sort);
    assert_eq!(node_pre.stats().disk_bytes_written, 0);
    assert_eq!(
        pre_out,
        vec![
            GroupRow {
                group_keys: vec![AggValue::Text("a".into())],
                values: vec![AggValue::Int64(2), AggValue::Int64(20), AggValue::Int64(15),],
            },
            GroupRow {
                group_keys: vec![AggValue::Text("b".into())],
                values: vec![AggValue::Int64(1), AggValue::Int64(7), AggValue::Int64(7)],
            },
            GroupRow {
                group_keys: vec![AggValue::Null],
                values: vec![AggValue::Int64(1), AggValue::Int64(99), AggValue::Int64(99),],
            },
        ]
    );

    // 2. Unsorted large input with tiny 4 KiB work_mem -> Tuplesort spills to ExternalMerge.
    let mut unsorted = Vec::with_capacity(1_500);
    for i in 0..1_500i64 {
        let g = (i * 37) % 50;
        unsorted.push(vec![AggValue::Int64(g), AggValue::Int64(i)]);
    }
    let mut node_ext = AggNode::new_sorted(vec![0], aggs, 4 * 1024, false, dir.clone());
    let ext_out = node_ext.execute(unsorted).unwrap();
    assert!(node_ext.stats().used_external_sort);
    assert!(node_ext.stats().disk_bytes_written > 0);
    assert_eq!(ext_out.len(), 50);
    // Output must be sorted by group key 0..50 and each group has 30 rows.
    for (idx, row) in ext_out.iter().enumerate() {
        assert_eq!(
            row.group_keys,
            vec![AggValue::Int64(i64::try_from(idx).unwrap())]
        );
        assert_eq!(row.values[0], AggValue::Int64(30));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn agg_hashed_matches_group_aggregate_with_pg13_disk_spilling() {
    let dir = temp_dir("hashed_spill");
    let aggs = vec![
        AggSpec::count_star(),
        AggSpec::new(AggFunc::Sum, 1),
        AggSpec::new(AggFunc::Min, 1),
        AggSpec::new(AggFunc::Max, 1),
        AggSpec::new(AggFunc::CountDistinct, 2),
    ];

    // 3,000 rows across 300 distinct groups (10 rows per group).
    let mut rows = Vec::with_capacity(3_000);
    for i in 0..3_000i64 {
        let group = (i * 73) % 300;
        let tag = i % 4;
        rows.push(vec![
            AggValue::Text(format!("group_{group:04}")),
            AggValue::Int64(i),
            AggValue::Int64(tag),
        ]);
    }

    // Reference result via GroupAggregate.
    let mut ref_node = AggNode::new_sorted(vec![0], aggs.clone(), 1024 * 1024, false, dir.clone());
    let mut expected = ref_node.execute(rows.clone()).unwrap();
    expected.sort_by(|a, b| a.group_keys.cmp(&b.group_keys));

    // HashAggregate with tiny 4 KiB work_mem -> forces PG 13+ hash-partition spilling!
    let mut hash_node = AggNode::new_hashed(vec![0], aggs, 4 * 1024, dir.clone());
    let mut actual = hash_node.execute(rows).unwrap();
    actual.sort_by(|a, b| a.group_keys.cmp(&b.group_keys));

    let stats = hash_node.stats();
    assert_eq!(stats.strategy, AggStrategy::Hashed);
    assert_eq!(stats.tuples_input, 3_000);
    assert_eq!(stats.groups_emitted, 300);
    assert!(
        stats.partitions_spilled > 0,
        "expected HashAggregate to spill partitions under 4 KiB work_mem"
    );
    assert!(stats.disk_bytes_written > 0);
    assert_eq!(actual, expected);

    // Verify all temporary `.spill` files were removed automatically.
    let leftovers: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(Result::ok).collect();
    assert_eq!(
        leftovers.len(),
        0,
        "expected all spill files cleaned up, found {leftovers:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn agg_mixed_grouping_sets_rollup_emits_detail_subtotals_and_grand_total() {
    let dir = temp_dir("mixed_rollup");
    // Input columns: (dept: 0, region: 1, sales: 2)
    // ROLLUP(dept, region) == GROUPING SETS ((0, 1), (0), ())
    let rows = vec![
        vec![
            AggValue::Text("eng".into()),
            AggValue::Text("us".into()),
            AggValue::Int64(100),
        ],
        vec![
            AggValue::Text("eng".into()),
            AggValue::Text("us".into()),
            AggValue::Int64(50),
        ],
        vec![
            AggValue::Text("eng".into()),
            AggValue::Text("eu".into()),
            AggValue::Int64(200),
        ],
        vec![
            AggValue::Text("art".into()),
            AggValue::Text("us".into()),
            AggValue::Int64(75),
        ],
    ];

    let mut mixed = AggNode::new_mixed(
        vec![0, 1],
        vec![vec![0, 1], vec![0], vec![]],
        vec![AggSpec::count_star(), AggSpec::new(AggFunc::Sum, 2)],
        64 * 1024,
        dir.clone(),
    );

    let mut out = mixed.execute(rows).unwrap();
    out.sort_by(|a, b| a.group_keys.cmp(&b.group_keys));

    assert_eq!(mixed.stats().strategy, AggStrategy::Mixed);
    assert_eq!(out.len(), 6); // 3 detail + 2 dept subtotals + 1 grand total

    let expected = vec![
        // Grand total: (NULL, NULL) -> count=4, sum=425
        GroupRow {
            group_keys: vec![AggValue::Null, AggValue::Null],
            values: vec![AggValue::Int64(4), AggValue::Int64(425)],
        },
        // Dept subtotal: (art, NULL) -> count=1, sum=75
        GroupRow {
            group_keys: vec![AggValue::Text("art".into()), AggValue::Null],
            values: vec![AggValue::Int64(1), AggValue::Int64(75)],
        },
        // Detail: (art, us) -> count=1, sum=75
        GroupRow {
            group_keys: vec![AggValue::Text("art".into()), AggValue::Text("us".into())],
            values: vec![AggValue::Int64(1), AggValue::Int64(75)],
        },
        // Dept subtotal: (eng, NULL) -> count=3, sum=350
        GroupRow {
            group_keys: vec![AggValue::Text("eng".into()), AggValue::Null],
            values: vec![AggValue::Int64(3), AggValue::Int64(350)],
        },
        // Detail: (eng, eu) -> count=1, sum=200
        GroupRow {
            group_keys: vec![AggValue::Text("eng".into()), AggValue::Text("eu".into())],
            values: vec![AggValue::Int64(1), AggValue::Int64(200)],
        },
        // Detail: (eng, us) -> count=2, sum=150
        GroupRow {
            group_keys: vec![AggValue::Text("eng".into()), AggValue::Text("us".into())],
            values: vec![AggValue::Int64(2), AggValue::Int64(150)],
        },
    ];
    assert_eq!(out, expected);

    let _ = fs::remove_dir_all(&dir);
}
