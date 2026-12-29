//! Integration tests for PostgreSQL-style Join Executors in `execution::join`:
//! - Nested Loop Join (`NestLoopNode`: naïve rescan, materialized, theta joins,
//!   and PG 14+ `Memoize` cache)
//! - Index Nested Loop Join (`IndexNestLoopNode` over on-disk `BTreeIndex`,
//!   `HashIndex`, and custom `FnIndexProbe` + `Memoize`)
//! - Sort-Merge Join (`MergeJoinNode`: presorted streaming, Mark/Restore
//!   duplicate-key groups, and `Tuplesort` external K-way merge spilling)
//! - Hybrid Hash Join (`HashJoinNode`: single-batch in-memory, dynamic
//!   multi-batch spilling, MCV skew buckets, and `grow_enabled` skew guard)

use access::{BTreeIndex, HashIndex, HeapRelation, TableAccessMethod};
use buffer::BufferPoolManager;
use disk_manager::{DiskManager, ForkNumber, ItemPointer, Page, RelFileLocator};
use execution::agg::{encode_row, AggFunc, AggNode, AggSpec, AggValue, GroupRow};
use execution::join::{
    encode_join_key, normalize_join_key, BTreeIndexProbe, FnIndexProbe, HashIndexProbe,
    HashJoinNode, IndexNestLoopNode, JoinKeySpec, JoinType, MergeJoinNode, NestLoopNode,
};
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("f1_exec_join_{name}_{nanos}_{seq}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sorted_rows(mut rows: Vec<Vec<AggValue>>) -> Vec<Vec<AggValue>> {
    rows.sort();
    rows
}

fn cross_algo_fixtures() -> (Vec<Vec<AggValue>>, Vec<Vec<AggValue>>) {
    // Outer: (k1, k2, tag, score)
    let outer = vec![
        vec![
            AggValue::Int64(1),
            AggValue::Float64(-0.0),
            AggValue::Text("o1a".into()),
            AggValue::Int64(10),
        ],
        vec![
            AggValue::Int64(1),
            AggValue::Float64(0.0),
            AggValue::Text("o1b".into()),
            AggValue::Int64(30),
        ],
        vec![
            AggValue::Int64(2),
            AggValue::Float64(1.5),
            AggValue::Text("o2_unmatched".into()),
            AggValue::Int64(5),
        ],
        vec![
            AggValue::Null,
            AggValue::Float64(0.0),
            AggValue::Text("o_null_k1".into()),
            AggValue::Int64(99),
        ],
        vec![
            AggValue::Int64(3),
            AggValue::Float64(2.5),
            AggValue::Text("o3_filtered_out".into()),
            AggValue::Int64(1),
        ],
    ];

    // Inner: (k1, k2, label, threshold)
    let inner = vec![
        vec![
            AggValue::Int64(1),
            AggValue::Float64(0.0),
            AggValue::Text("i1a".into()),
            AggValue::Int64(5),
        ],
        vec![
            AggValue::Int64(1),
            AggValue::Float64(-0.0),
            AggValue::Text("i1b".into()),
            AggValue::Int64(20),
        ],
        vec![
            AggValue::Int64(3),
            AggValue::Float64(2.5),
            AggValue::Text("i3_high_thresh".into()),
            AggValue::Int64(50),
        ],
        vec![
            AggValue::Int64(4),
            AggValue::Float64(9.0),
            AggValue::Text("i4_unmatched".into()),
            AggValue::Int64(0),
        ],
        vec![
            AggValue::Null,
            AggValue::Float64(0.0),
            AggValue::Text("i_null_k1".into()),
            AggValue::Int64(0),
        ],
    ];

    (outer, inner)
}

#[test]
fn all_join_algorithms_agree_across_join_types_nulls_duplicates_and_filters() {
    let dir = temp_dir("cross_algo");
    let (outer, inner) = cross_algo_fixtures();

    let mut index_map: HashMap<Vec<AggValue>, Vec<Vec<AggValue>>> = HashMap::new();
    for row in &inner {
        if !matches!(row[0], AggValue::Null) && !matches!(row[1], AggValue::Null) {
            index_map
                .entry(vec![row[0].clone(), row[1].clone()])
                .or_default()
                .push(row.clone());
        }
    }

    let keys = JoinKeySpec::new(vec![0, 1], vec![0, 1]);
    let make_filter = || {
        |o: &[AggValue], i: &[AggValue]| match (&o[3], &i[3]) {
            (AggValue::Int64(score), AggValue::Int64(thresh)) => score > thresh,
            _ => false,
        }
    };

    for join_type in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::Semi,
        JoinType::Anti,
    ] {
        let mut mj = MergeJoinNode::new(
            join_type,
            keys.clone(),
            64 * 1024,
            false,
            false,
            dir.clone(),
        )
        .with_filter(make_filter());
        let mj_out = sorted_rows(mj.execute(outer.clone(), inner.clone()).unwrap());

        let mut hj_mem = HashJoinNode::new(join_type, keys.clone(), 1024 * 1024, dir.clone())
            .with_filter(make_filter());
        let hj_mem_out = sorted_rows(hj_mem.execute(outer.clone(), inner.clone()).unwrap());
        assert_eq!(hj_mem.stats().num_batches, 1);
        assert_eq!(
            hj_mem_out, mj_out,
            "in-mem HashJoin mismatch for {join_type:?}"
        );

        let mut hj_spill =
            HashJoinNode::new(join_type, keys.clone(), 256, dir.clone()).with_filter(make_filter());
        let hj_spill_out = sorted_rows(hj_spill.execute(outer.clone(), inner.clone()).unwrap());
        assert!(hj_spill.stats().num_batches > 1);
        assert_eq!(
            hj_spill_out, mj_out,
            "spilled HashJoin mismatch for {join_type:?}"
        );

        if matches!(
            join_type,
            JoinType::Inner | JoinType::Left | JoinType::Semi | JoinType::Anti
        ) {
            let mut nl = NestLoopNode::new(join_type, keys.clone()).with_filter(make_filter());
            assert_eq!(
                sorted_rows(nl.execute(outer.clone(), inner.clone()).unwrap()),
                mj_out
            );

            let mut nl_mem = NestLoopNode::new(join_type, keys.clone())
                .with_filter(make_filter())
                .with_memoize(64 * 1024);
            assert_eq!(
                sorted_rows(nl_mem.execute(outer.clone(), inner.clone()).unwrap()),
                mj_out
            );

            let mut probe = FnIndexProbe::new(|k: &[AggValue]| {
                Ok(index_map.get(k).cloned().unwrap_or_default())
            });
            let mut inl = IndexNestLoopNode::new(join_type, vec![0, 1])
                .with_inner_width(4)
                .with_filter(make_filter())
                .with_memoize(64 * 1024);
            assert_eq!(
                sorted_rows(inl.execute(outer.clone(), &mut probe).unwrap()),
                mj_out
            );
        }
    }

    let mut check_inner = HashJoinNode::new(JoinType::Inner, keys, 1024 * 1024, dir.clone())
        .with_filter(make_filter());
    let inner_out = check_inner.execute(outer, inner).unwrap();
    assert_eq!(inner_out.len(), 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nestloop_supports_theta_joins_rescan_memoize_and_rejects_right_full() {
    // 1. Theta range join: event.ts >= window.start AND event.ts < window.end
    let events = vec![
        vec![AggValue::Text("e1".into()), AggValue::Int64(5)],
        vec![AggValue::Text("e2".into()), AggValue::Int64(15)],
        vec![AggValue::Text("e3".into()), AggValue::Int64(50)],
    ];
    let windows = vec![
        vec![AggValue::Int64(0), AggValue::Int64(10)],
        vec![AggValue::Int64(10), AggValue::Int64(20)],
    ];

    let mut theta = NestLoopNode::new_theta(JoinType::Left, |o, i| {
        matches!(
            (&o[1], &i[0], &i[1]),
            (AggValue::Int64(ts), AggValue::Int64(s), AggValue::Int64(e)) if ts >= s && ts < e
        )
    });
    let theta_out = theta.execute(events, windows).unwrap();
    assert_eq!(theta_out.len(), 3);
    assert_eq!(theta_out[0][0], AggValue::Text("e1".into()));
    assert_eq!(theta_out[0][2], AggValue::Int64(0));
    assert_eq!(theta_out[1][0], AggValue::Text("e2".into()));
    assert_eq!(theta_out[1][2], AggValue::Int64(10));
    assert_eq!(theta_out[2][0], AggValue::Text("e3".into()));
    assert_eq!(theta_out[2][2], AggValue::Null);
    assert_eq!(theta_out[2][3], AggValue::Null);

    // 2. Unmaterialized rescan with PG 14+ Memoize slashes inner_scans on repeated keys.
    let outer: Vec<Vec<AggValue>> = (0..100i64)
        .map(|i| vec![AggValue::Int64(i % 5), AggValue::Int64(i)])
        .collect();
    let inner: Vec<Vec<AggValue>> = (0..10i64)
        .map(|i| vec![AggValue::Int64(i), AggValue::Text(format!("val_{i}"))])
        .collect();

    let mut plain_nl = NestLoopNode::new(JoinType::Inner, JoinKeySpec::single(0, 0));
    let expected = plain_nl
        .execute_rescan(outer.clone(), || Ok(inner.clone()))
        .unwrap();
    assert_eq!(plain_nl.stats().inner_scans, 100);

    let mut memo_nl =
        NestLoopNode::new(JoinType::Inner, JoinKeySpec::single(0, 0)).with_memoize(64 * 1024);
    let actual = memo_nl
        .execute_rescan(outer.clone(), || Ok(inner.clone()))
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(memo_nl.stats().memoize_misses, 5);
    assert_eq!(memo_nl.stats().memoize_hits, 95);
    assert_eq!(memo_nl.stats().inner_scans, 5);

    // 3. Tight Memoize work_mem forces bounded evictions.
    let mut tiny_memo =
        NestLoopNode::new(JoinType::Inner, JoinKeySpec::single(0, 0)).with_memoize(350);
    let actual_tiny = tiny_memo
        .execute_rescan(outer, || Ok(inner.clone()))
        .unwrap();
    assert_eq!(actual_tiny, expected);
    assert!(
        tiny_memo.stats().memoize_evictions > 0,
        "expected Memoize evictions under tiny work_mem"
    );

    // 4. NestLoop rejects RIGHT and FULL outer joins (like PG nodeNestloop.c).
    for unsupported in [JoinType::Right, JoinType::Full] {
        let mut nl = NestLoopNode::new(unsupported, JoinKeySpec::single(0, 0));
        let err = nl
            .execute(Vec::<Vec<AggValue>>::new(), Vec::<Vec<AggValue>>::new())
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }
}

#[test]
fn index_nestloop_executes_against_on_disk_btree_and_hash_indexes() {
    let pg_data = temp_dir("on_disk_index_nl");
    let dm = DiskManager::new(&pg_data);
    dm.init_layout().unwrap();
    let bpm = BufferPoolManager::new(dm, 64);

    let heap_loc = RelFileLocator::default_tablespace(1, 5001);
    let btree_loc = RelFileLocator::default_tablespace(1, 5002);
    let hash_loc = RelFileLocator::default_tablespace(1, 5003);

    bpm.disk_manager()
        .create_relation(heap_loc, ForkNumber::Main)
        .unwrap();
    let btree = BTreeIndex::create(&bpm, btree_loc).unwrap();
    let hash_idx = HashIndex::create(&bpm, hash_loc, 40).unwrap();

    // Inner table (departments): (dept_id, dept_name) — includes duplicate dept_id=2
    let inner_rows = vec![
        vec![AggValue::Int64(1), AggValue::Text("Engineering".into())],
        vec![AggValue::Int64(2), AggValue::Text("Research-A".into())],
        vec![AggValue::Int64(2), AggValue::Text("Research-B".into())],
        vec![AggValue::Int64(3), AggValue::Text("Operations".into())],
        vec![AggValue::Int64(4), AggValue::Text("Design".into())],
    ];

    let mut page = Page::new();
    for row in &inner_rows {
        let raw = encode_row(row);
        let offset = page.add_item(&raw).unwrap();
        let ctid = ItemPointer { block: 0, offset };
        let key_vals = vec![row[0].clone()];
        btree.insert(&normalize_join_key(&key_vals), ctid).unwrap();
        hash_idx.insert(&encode_join_key(&key_vals), ctid).unwrap();
    }
    let (_, buf_id) = bpm
        .extend_relation(heap_loc, ForkNumber::Main, page, None)
        .unwrap();
    bpm.unpin_buffer(buf_id, true).unwrap();
    bpm.flush_all().unwrap();

    let relation = HeapRelation { locator: heap_loc };
    let access_method = TableAccessMethod::new(&bpm);

    // Outer table (employees): repeated dept_ids + unmatched dept_id=99 + NULL dept_id
    let outer_rows = vec![
        vec![AggValue::Text("alice".into()), AggValue::Int64(1)],
        vec![AggValue::Text("bob".into()), AggValue::Int64(2)],
        vec![AggValue::Text("carol".into()), AggValue::Int64(1)],
        vec![AggValue::Text("dave".into()), AggValue::Int64(99)],
        vec![AggValue::Text("eve".into()), AggValue::Null],
        vec![AggValue::Text("frank".into()), AggValue::Int64(2)],
    ];

    // 1. BTreeIndexProbe with Memoize (LEFT JOIN)
    let mut btree_probe = BTreeIndexProbe::new(&access_method, &btree, relation);
    let mut btree_join = IndexNestLoopNode::new(JoinType::Left, vec![1])
        .with_inner_width(2)
        .with_memoize(64 * 1024);
    let btree_out = btree_join
        .execute(outer_rows.clone(), &mut btree_probe)
        .unwrap();

    // alice->1, bob->2(x2), carol->1(cached), dave->NULL, eve->NULL(no probe), frank->2(cached, x2)
    assert_eq!(btree_out.len(), 8);
    let bstats = btree_join.stats();
    assert_eq!(bstats.outer_tuples, 6);
    assert_eq!(bstats.index_probes, 3); // distinct non-null keys: 1, 2, 99
    assert_eq!(bstats.memoize_hits, 2); // carol(1), frank(2)
    assert_eq!(bstats.memoize_misses, 3);

    // 2. HashIndexProbe (LEFT JOIN) must produce the exact same rows as BTreeIndexProbe.
    let mut hash_probe = HashIndexProbe::new(&access_method, &hash_idx, relation, vec![0]);
    let mut hash_join = IndexNestLoopNode::new(JoinType::Left, vec![1]).with_inner_width(2);
    let hash_out = hash_join.execute(outer_rows, &mut hash_probe).unwrap();
    assert_eq!(sorted_rows(hash_out), sorted_rows(btree_out));
    assert_eq!(hash_join.stats().index_probes, 5); // all 5 non-NULL outer rows probed

    // Verify zero buffer pin leaks across all frames.
    for (idx, desc) in bpm.descs().iter().enumerate() {
        assert_eq!(desc.refcount(), 0, "buffer frame {idx} leaked pin");
    }

    let _ = fs::remove_dir_all(&pg_data);
}

#[test]
fn merge_join_presorted_mark_restore_and_external_sort_spill() {
    let dir = temp_dir("merge_join");

    // 1. Presorted inputs with many-to-many duplicate keys -> Mark/Restore, zero disk I/O.
    let presorted_outer = vec![
        vec![AggValue::Int64(1), AggValue::Text("o1_a".into())],
        vec![AggValue::Int64(2), AggValue::Text("o2_a".into())],
        vec![AggValue::Int64(2), AggValue::Text("o2_b".into())],
        vec![AggValue::Int64(2), AggValue::Text("o2_c".into())],
        vec![AggValue::Int64(5), AggValue::Text("o5_only".into())],
        vec![AggValue::Null, AggValue::Text("o_null".into())],
    ];
    let presorted_inner = vec![
        vec![AggValue::Int64(2), AggValue::Text("i2_x".into())],
        vec![AggValue::Int64(2), AggValue::Text("i2_y".into())],
        vec![AggValue::Int64(4), AggValue::Text("i4_only".into())],
        vec![AggValue::Null, AggValue::Text("i_null".into())],
    ];

    let mut mj_pre = MergeJoinNode::new(
        JoinType::Full,
        JoinKeySpec::single(0, 0),
        64 * 1024,
        true,
        true,
        dir.clone(),
    );
    let pre_out = mj_pre.execute(presorted_outer, presorted_inner).unwrap();
    let pre_stats = mj_pre.stats();
    assert!(!pre_stats.outer_used_external_sort);
    assert!(!pre_stats.inner_used_external_sort);
    assert_eq!(pre_stats.disk_bytes_written, 0);
    // 3 outer rows with key=2 -> 2 restores back to inner's key=2 mark!
    assert_eq!(pre_stats.mark_restore_count, 2);
    // 3*2 matched + 1(o1) + 1(o5) + 1(o_null) + 1(i4) + 1(i_null) = 11 rows
    assert_eq!(pre_out.len(), 11);

    // 2. Large unsorted inputs under tiny 4 KiB work_mem -> both sides spill to ExternalMerge!
    let mut big_outer = Vec::with_capacity(800);
    for i in 0..800i64 {
        let key = (i * 37) % 200;
        big_outer.push(vec![
            AggValue::Int64(key),
            AggValue::Text(format!("outer_payload_{i:04}")),
        ]);
    }
    let mut big_inner = Vec::with_capacity(600);
    for i in 0..600i64 {
        let key = ((i * 53) % 200) + 50; // overlap on 50..200, inner-only on 200..250
        big_inner.push(vec![
            AggValue::Int64(key),
            AggValue::Text(format!("inner_payload_{i:04}")),
        ]);
    }

    let mut mj_ext = MergeJoinNode::new(
        JoinType::Full,
        JoinKeySpec::single(0, 0),
        4 * 1024,
        false,
        false,
        dir.clone(),
    );
    let ext_out = sorted_rows(
        mj_ext
            .execute(big_outer.clone(), big_inner.clone())
            .unwrap(),
    );
    let ext_stats = mj_ext.stats();
    assert!(ext_stats.outer_used_external_sort);
    assert!(ext_stats.inner_used_external_sort);
    assert!(ext_stats.disk_bytes_written > 0);
    assert!(ext_stats.mark_restore_count > 0);

    // Cross-check exact output against in-memory HashJoin.
    let mut ref_hj = HashJoinNode::new(
        JoinType::Full,
        JoinKeySpec::single(0, 0),
        16 * 1024 * 1024,
        dir.clone(),
    );
    let expected = sorted_rows(ref_hj.execute(big_outer, big_inner).unwrap());
    assert_eq!(ext_out, expected);

    // Verify all temporary sort subdirectories were cleaned up.
    let leftovers: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(Result::ok).collect();
    assert_eq!(
        leftovers.len(),
        0,
        "expected temp dir cleaned up, found {leftovers:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hash_join_hybrid_spilling_skew_buckets_grow_guard_and_empty_sides() {
    let dir = temp_dir("hash_join");

    // 1. Hybrid spilling + MCV skew keys across FULL outer join.
    let mut inner = Vec::new();
    for i in 0..20i64 {
        inner.push(vec![AggValue::Text("hot_mcv".into()), AggValue::Int64(i)]);
    }
    for i in 0..300i64 {
        inner.push(vec![
            AggValue::Text(format!("k_{i:04}")),
            AggValue::Int64(i),
        ]);
    }
    let mut outer = Vec::new();
    for i in 0..3i64 {
        outer.push(vec![
            AggValue::Text("hot_mcv".into()),
            AggValue::Int64(1000 + i),
        ]);
    }
    // Probe even keys + 50 outer-only keys that spill to batches with/without build rows.
    for i in (0..300i64).step_by(2) {
        outer.push(vec![
            AggValue::Text(format!("k_{i:04}")),
            AggValue::Int64(i * 10),
        ]);
    }
    for i in 500..550i64 {
        outer.push(vec![
            AggValue::Text(format!("outer_only_{i:04}")),
            AggValue::Int64(i),
        ]);
    }

    let mut hj = HashJoinNode::new(
        JoinType::Full,
        JoinKeySpec::single(0, 0),
        2 * 1024,
        dir.clone(),
    )
    .with_skew_keys(vec![vec![AggValue::Text("hot_mcv".into())]]);
    let hj_out = sorted_rows(hj.execute(outer.clone(), inner.clone()).unwrap());

    let stats = hj.stats();
    assert!(stats.num_batches > 1, "expected multi-batch spill");
    assert_eq!(
        stats.skew_rows, 20,
        "hot_mcv rows must remain pinned in skew table"
    );
    assert!(stats.spilled_build_rows > 0);
    assert!(stats.spilled_probe_rows > 0);
    assert!(stats.disk_bytes_written > 0);

    let mut ref_mj = MergeJoinNode::new(
        JoinType::Full,
        JoinKeySpec::single(0, 0),
        1024 * 1024,
        false,
        false,
        dir.clone(),
    );
    let expected = sorted_rows(ref_mj.execute(outer, inner).unwrap());
    assert_eq!(hj_out, expected);

    // Verify zero temporary spill files left behind.
    let leftovers: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(Result::ok).collect();
    assert_eq!(
        leftovers.len(),
        0,
        "expected spill files cleaned up, found {leftovers:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hash_join_grow_guard_and_empty_side_padding() {
    let dir = temp_dir("hash_join_edge");

    // Extreme un-hinted skew (all 100 build rows share the exact same key)
    // must trigger PG's `grow_enabled = false` guard instead of doubling to MAX_BATCHES.
    let skew_inner: Vec<Vec<AggValue>> = (0..100i64)
        .map(|i| vec![AggValue::Int64(42), AggValue::Int64(i)])
        .collect();
    let skew_outer = vec![vec![AggValue::Int64(42), AggValue::Text("probe".into())]];
    let mut skew_hj =
        HashJoinNode::new(JoinType::Inner, JoinKeySpec::single(0, 0), 256, dir.clone());
    let skew_out = skew_hj.execute(skew_outer, skew_inner).unwrap();
    assert_eq!(skew_out.len(), 100);
    assert_eq!(
        skew_hj.stats().num_batches,
        1,
        "grow_enabled guard must prevent pointless batch doubling on identical hashes"
    );
    assert!(
        skew_hj.stats().bnl_chunks > 0,
        "oversized single key must spill into chunked BNL passes"
    );
    assert!(
        skew_hj.stats().peak_mem_bytes <= 512,
        "BNL chunking must keep peak memory bounded near work_mem, got {}",
        skew_hj.stats().peak_mem_bytes
    );

    // Empty outer / empty inner edge cases with explicit column widths.
    let non_empty = vec![vec![AggValue::Int64(1), AggValue::Text("x".into())]];
    let empty: Vec<Vec<AggValue>> = Vec::new();

    let mut left_empty_inner =
        HashJoinNode::new(JoinType::Left, JoinKeySpec::single(0, 0), 4096, dir.clone())
            .with_column_widths(2, 3);
    assert_eq!(
        left_empty_inner
            .execute(non_empty.clone(), empty.clone())
            .unwrap(),
        vec![vec![
            AggValue::Int64(1),
            AggValue::Text("x".into()),
            AggValue::Null,
            AggValue::Null,
            AggValue::Null,
        ]]
    );

    let mut right_empty_outer = HashJoinNode::new(
        JoinType::Right,
        JoinKeySpec::single(0, 0),
        4096,
        dir.clone(),
    )
    .with_column_widths(3, 2);
    assert_eq!(
        right_empty_outer.execute(empty, non_empty).unwrap(),
        vec![vec![
            AggValue::Null,
            AggValue::Null,
            AggValue::Null,
            AggValue::Int64(1),
            AggValue::Text("x".into()),
        ]]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn join_output_pipelines_directly_into_agg_node() {
    let dir = temp_dir("join_agg_pipeline");

    // SELECT d.name, COUNT(*), SUM(e.salary)
    // FROM emp e JOIN dept d ON e.dept_id = d.id
    // GROUP BY d.name
    let emp = vec![
        vec![AggValue::Int64(1), AggValue::Int64(100)],
        vec![AggValue::Int64(1), AggValue::Int64(150)],
        vec![AggValue::Int64(2), AggValue::Int64(200)],
    ];
    let dept = vec![
        vec![AggValue::Int64(1), AggValue::Text("eng".into())],
        vec![AggValue::Int64(2), AggValue::Text("ops".into())],
    ];

    let mut join = HashJoinNode::new(
        JoinType::Inner,
        JoinKeySpec::single(0, 0),
        64 * 1024,
        dir.clone(),
    );
    // Output columns: [emp.dept_id (0), emp.salary (1), dept.id (2), dept.name (3)]
    let joined = join.execute(emp, dept).unwrap();

    let mut agg = AggNode::new_hashed(
        vec![3],
        vec![AggSpec::count_star(), AggSpec::new(AggFunc::Sum, 1)],
        64 * 1024,
        dir.clone(),
    );
    let mut grouped = agg.execute(joined).unwrap();
    grouped.sort_by(|a, b| a.group_keys.cmp(&b.group_keys));

    assert_eq!(
        grouped,
        vec![
            GroupRow {
                group_keys: vec![AggValue::Text("eng".into())],
                values: vec![AggValue::Int64(2), AggValue::Int64(250)],
            },
            GroupRow {
                group_keys: vec![AggValue::Text("ops".into())],
                values: vec![AggValue::Int64(1), AggValue::Int64(200)],
            },
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hash_join_resplits_oversized_spilled_batches_in_phase3() {
    let dir = temp_dir("hj_phase3_resplit");

    // 500 distinct keys with tight 512 B work_mem guarantees spilled batches
    // `b >= 1` still exceed work_mem when reloaded in Phase 3 and must re-split.
    let inner: Vec<Vec<AggValue>> = (0..500i64)
        .map(|i| vec![AggValue::Int64(i), AggValue::Text(format!("in_{i:04}"))])
        .collect();
    let outer: Vec<Vec<AggValue>> = (0..600i64)
        .map(|i| {
            vec![
                AggValue::Int64((i * 3) % 550),
                AggValue::Text(format!("out_{i:04}")),
            ]
        })
        .collect();

    let keys = JoinKeySpec::single(0, 0);
    for join_type in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::Semi,
        JoinType::Anti,
    ] {
        let mut hj = HashJoinNode::new(join_type, keys.clone(), 512, dir.clone());
        let actual = sorted_rows(hj.execute(outer.clone(), inner.clone()).unwrap());
        let stats = hj.stats();
        assert!(
            stats.batch_resplits > 0,
            "expected Phase-3 spilled-batch re-splits for {join_type:?}, got {stats:?}"
        );

        let mut ref_mj = MergeJoinNode::new(
            join_type,
            keys.clone(),
            1024 * 1024,
            false,
            false,
            dir.clone(),
        );
        let expected = sorted_rows(ref_mj.execute(outer.clone(), inner.clone()).unwrap());
        assert_eq!(
            actual, expected,
            "Phase-3 re-split mismatch for {join_type:?}"
        );
    }

    let leftovers: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(Result::ok).collect();
    assert_eq!(leftovers.len(), 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hash_join_oversized_single_key_uses_chunked_bnl_across_all_join_types() {
    let dir = temp_dir("hj_single_key_bnl");

    // 80 inner rows sharing the exact same key (42) + 20 distinct keys.
    let mut inner: Vec<Vec<AggValue>> = (0..80i64)
        .map(|i| vec![AggValue::Int64(42), AggValue::Int64(i)])
        .collect();
    for i in 100..120i64 {
        inner.push(vec![AggValue::Int64(i), AggValue::Int64(i)]);
    }

    // Outer rows testing early-chunk match, late-chunk-only match, filter-miss on all
    // chunks, distinct-key match, and unmatched keys.
    let outer = vec![
        vec![AggValue::Int64(42), AggValue::Int64(0)], // matches inner.val >= 0 (all chunks)
        vec![AggValue::Int64(42), AggValue::Int64(70)], // matches only late chunk (70..80)
        vec![AggValue::Int64(42), AggValue::Int64(999)], // fails filter on every chunk
        vec![AggValue::Int64(105), AggValue::Int64(100)],
        vec![AggValue::Int64(110), AggValue::Int64(200)],
        vec![AggValue::Int64(200), AggValue::Int64(0)],
        vec![AggValue::Null, AggValue::Int64(0)],
    ];

    let keys = JoinKeySpec::single(0, 0);
    // Filter: inner.val >= outer.min_val
    let make_filter = || {
        |o: &[AggValue], i: &[AggValue]| match (&o[1], &i[1]) {
            (AggValue::Int64(min_v), AggValue::Int64(v)) => v >= min_v,
            _ => false,
        }
    };

    for join_type in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::Semi,
        JoinType::Anti,
    ] {
        let mut hj =
            HashJoinNode::new(join_type, keys.clone(), 512, dir.clone()).with_filter(make_filter());
        let actual = sorted_rows(hj.execute(outer.clone(), inner.clone()).unwrap());
        let stats = hj.stats();
        assert!(
            stats.bnl_chunks > 0,
            "expected chunked BNL fallback for oversized key 42 ({join_type:?})"
        );
        assert!(
            stats.peak_mem_bytes <= 1024,
            "expected peak_mem_bytes bounded near work_mem, got {}",
            stats.peak_mem_bytes
        );

        let mut ref_mj = MergeJoinNode::new(
            join_type,
            keys.clone(),
            1024 * 1024,
            false,
            false,
            dir.clone(),
        )
        .with_filter(make_filter());
        let expected = sorted_rows(ref_mj.execute(outer.clone(), inner.clone()).unwrap());
        assert_eq!(actual, expected, "BNL fallback mismatch for {join_type:?}");
    }

    let leftovers: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(Result::ok).collect();
    assert_eq!(leftovers.len(), 0);
    let _ = fs::remove_dir_all(&dir);
}
