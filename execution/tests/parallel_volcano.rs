//! Integration tests for PostgreSQL-style Intra-Query Parallel Volcano
//! operators: [`GatherMergeOperator`], [`ParallelAggOperator`], and
//! [`ParallelHashJoinOperator`].

use execution::{
    execute_plan, AggFunc, AggSpec, AggValue, GatherMergeOperator, NullsOrder, ParallelAggOperator,
    ParallelHashJoinOperator, SortDirection, SortKeySpec, Tuple,
};

#[test]
fn gather_merge_merges_sorted_worker_streams_in_global_order() {
    let s0 = vec![
        vec![AggValue::Int64(1), AggValue::Text("a".into())],
        vec![AggValue::Int64(5), AggValue::Text("e".into())],
        vec![AggValue::Int64(9), AggValue::Text("i".into())],
    ];
    let s1 = vec![
        vec![AggValue::Int64(2), AggValue::Text("b".into())],
        vec![AggValue::Int64(4), AggValue::Text("d".into())],
        vec![AggValue::Int64(8), AggValue::Text("h".into())],
    ];
    let s2 = vec![
        vec![AggValue::Int64(3), AggValue::Text("c".into())],
        vec![AggValue::Int64(6), AggValue::Text("f".into())],
        vec![AggValue::Int64(7), AggValue::Text("g".into())],
    ];

    let mut gm = GatherMergeOperator::new(
        vec![s0, s1, s2],
        vec![SortKeySpec {
            col_idx: 0,
            direction: SortDirection::Asc,
            nulls: NullsOrder::NullsLast,
        }],
    );

    let out = execute_plan(&mut gm).expect("execute GatherMerge");
    let keys: Vec<i64> = out
        .iter()
        .map(|row| match row[0] {
            AggValue::Int64(v) => v,
            _ => panic!("expected Int64"),
        })
        .collect();
    assert_eq!(keys, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn parallel_agg_two_phase_partial_and_finalize_matches_exact_results() {
    let mut rows: Vec<Tuple> = Vec::new();
    for i in 1..=200i64 {
        let dept = match i % 3 {
            0 => "eng",
            1 => "sales",
            _ => "ops",
        };
        rows.push(vec![
            AggValue::Text(dept.into()),
            AggValue::Int64(i),
            AggValue::Int64(i % 10),
        ]);
    }

    let specs = vec![
        AggSpec::count_star(),
        AggSpec::new(AggFunc::Sum, 1),
        AggSpec::new(AggFunc::Avg, 1),
        AggSpec::new(AggFunc::Min, 1),
        AggSpec::new(AggFunc::Max, 1),
        AggSpec::new(AggFunc::CountDistinct, 2),
    ];

    let mut pagg = ParallelAggOperator::new(rows, vec![0], specs, 4);
    let out = execute_plan(&mut pagg).expect("execute ParallelAggOperator");
    assert_eq!(out.len(), 3);
    assert_eq!(pagg.stats().workers_used, 4);
    assert_eq!(pagg.stats().input_rows, 200);
    assert!(pagg.stats().partial_groups_merged >= 3);

    // Groups are sorted: "eng", "ops", "sales".
    // eng: multiples of 3 in 1..=200 -> 66 items: 3, 6, ..., 198
    assert_eq!(out[0][0], AggValue::Text("eng".into()));
    assert_eq!(out[0][1], AggValue::Int64(66));
    assert_eq!(out[0][2], AggValue::Int64(66 * (3 + 198) / 2));
    assert_eq!(out[0][4], AggValue::Int64(3));
    assert_eq!(out[0][5], AggValue::Int64(198));
    assert_eq!(out[0][6], AggValue::Int64(10));
}

#[test]
fn parallel_hash_join_barrier_build_and_probe_matches_exact_equijoin() {
    let mut inner: Vec<Tuple> = Vec::new();
    for k in 0..100i64 {
        inner.push(vec![
            AggValue::Int64(k),
            AggValue::Text(format!("inner_{k}")),
        ]);
    }
    // Add duplicate key on k=42 to verify multi-match chains.
    inner.push(vec![
        AggValue::Int64(42),
        AggValue::Text("inner_42_dup".into()),
    ]);
    // NULL keys must never match in equijoin.
    inner.push(vec![AggValue::Null, AggValue::Text("inner_null".into())]);

    let mut outer: Vec<Tuple> = Vec::new();
    for k in 50..150i64 {
        outer.push(vec![
            AggValue::Int64(k),
            AggValue::Text(format!("outer_{k}")),
        ]);
    }
    outer.push(vec![AggValue::Int64(42), AggValue::Text("outer_42".into())]);
    outer.push(vec![AggValue::Null, AggValue::Text("outer_null".into())]);

    let mut phj = ParallelHashJoinOperator::new(outer, inner, 0, 0, 4);
    let out = execute_plan(&mut phj).expect("execute ParallelHashJoinOperator");

    // 50..100 (50 rows) + 2 matches for key 42 = 52 total joined rows.
    assert_eq!(out.len(), 52);
    assert_eq!(phj.stats().workers_used, 4);
    assert_eq!(phj.stats().output_rows, 52);

    let matches_42: Vec<_> = out.iter().filter(|r| r[0] == AggValue::Int64(42)).collect();
    assert_eq!(matches_42.len(), 2);
}
