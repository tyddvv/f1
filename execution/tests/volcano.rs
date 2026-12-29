//! Integration tests for the PostgreSQL-style Volcano / Iterator execution
//! model (`open` / `next` / `close` / `rescan`).

use access::{
    BTreeIndex, BloomIndex, BloomOptions, BrinIndex, BrinPredicate, HashIndex, HeapRelation,
    TIDBitmap, TableAccessMethod,
};
use buffer::BufferPoolManager;
use disk_manager::{DiskManager, ForkNumber, ItemPointer, Page, RelFileLocator};
use execution::agg::{decode_row, encode_row};
use execution::{
    encode_join_key, execute_plan, execute_plan_limit, normalize_join_key, AggFunc, AggNode,
    AggOperator, AggSpec, AggValue, BitmapHeapScanOperator, BrinScanOperator, Executor, Filter,
    FnIndexProbe, HashJoinNode, HashJoinOperator, IndexNestLoopOperator, IndexOnlyScanOperator,
    IndexScanOperator, JoinKeySpec, JoinType, Limit, Materialize, MergeJoinNode, MergeJoinOperator,
    NestLoopOperator, NullsOrder, Operator, ParallelSeqScanOperator, Project, SeqScanOperator,
    SortDirection, SortKeySpec, SortOperator, Tuple, ValuesScan,
};
use std::cell::Cell;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("f1_volcano_{prefix}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Counting spy operator used to verify pull-based lazy evaluation, `open()`,
/// `close()`, and `rescan()` invocations.
struct CountingScan {
    rows: Vec<Tuple>,
    pos: usize,
    is_open: bool,
    opens: Rc<Cell<usize>>,
    pulls: Rc<Cell<usize>>,
    closes: Rc<Cell<usize>>,
    fail_at_pull: Option<usize>,
}

impl CountingScan {
    fn new(
        rows: Vec<Tuple>,
        opens: Rc<Cell<usize>>,
        pulls: Rc<Cell<usize>>,
        closes: Rc<Cell<usize>>,
    ) -> Self {
        Self {
            rows,
            pos: 0,
            is_open: false,
            opens,
            pulls,
            closes,
            fail_at_pull: None,
        }
    }

    fn with_fail_at(mut self, pull_idx: usize) -> Self {
        self.fail_at_pull = Some(pull_idx);
        self
    }
}

impl Operator for CountingScan {
    fn open(&mut self) -> io::Result<()> {
        self.opens.set(self.opens.get() + 1);
        self.pos = 0;
        self.is_open = true;
        Ok(())
    }

    fn next(&mut self) -> io::Result<Option<Tuple>> {
        if !self.is_open {
            return Err(io::Error::other("CountingScan::next called before open"));
        }
        let pull_num = self.pulls.get() + 1;
        self.pulls.set(pull_num);
        if self.fail_at_pull == Some(pull_num) {
            return Err(io::Error::other("injected scan error"));
        }
        if self.pos >= self.rows.len() {
            return Ok(None);
        }
        let row = self.rows[self.pos].clone();
        self.pos += 1;
        Ok(Some(row))
    }

    fn close(&mut self) -> io::Result<()> {
        self.closes.set(self.closes.get() + 1);
        self.is_open = false;
        self.pos = 0;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "CountingScan"
    }
}

#[test]
fn volcano_lifecycle_enforces_open_close_and_error_cleanup() {
    let mut scan = ValuesScan::new(vec![vec![AggValue::Int64(1)]]);
    assert!(
        scan.next().is_err(),
        "calling next() before open() must fail"
    );

    // Inject an error mid-stream and verify execute_plan still calls close().
    let opens = Rc::new(Cell::new(0));
    let pulls = Rc::new(Cell::new(0));
    let closes = Rc::new(Cell::new(0));
    let rows = vec![
        vec![AggValue::Int64(1)],
        vec![AggValue::Int64(2)],
        vec![AggValue::Int64(3)],
    ];
    let mut failing = CountingScan::new(
        rows,
        Rc::clone(&opens),
        Rc::clone(&pulls),
        Rc::clone(&closes),
    )
    .with_fail_at(2);

    let err = execute_plan(&mut failing).unwrap_err();
    assert!(err.to_string().contains("injected scan error"));
    assert_eq!(opens.get(), 1);
    assert_eq!(pulls.get(), 2);
    assert_eq!(closes.get(), 1, "close() must be called even on error");
}

#[test]
fn volcano_pull_pipelining_stops_early_under_limit() {
    let opens = Rc::new(Cell::new(0));
    let pulls = Rc::new(Cell::new(0));
    let closes = Rc::new(Cell::new(0));

    // 10,000 rows: Filter(even) -> Project(col 0 * 10) -> Limit(3, offset 1)
    let rows: Vec<Tuple> = (0..10_000i64).map(|i| vec![AggValue::Int64(i)]).collect();
    let scan = CountingScan::new(
        rows,
        Rc::clone(&opens),
        Rc::clone(&pulls),
        Rc::clone(&closes),
    );
    let filtered = Filter::new(
        Box::new(scan),
        |row| matches!(row.first(), Some(AggValue::Int64(v)) if v % 2 == 0),
    );
    let projected = Project::new(Box::new(filtered), |row| match row.first() {
        Some(AggValue::Int64(v)) => vec![AggValue::Int64(v * 10)],
        _ => vec![AggValue::Null],
    });
    let mut limited = Limit::new(Box::new(projected), Some(3), 1);

    let result = execute_plan(&mut limited).unwrap();
    assert_eq!(
        result,
        vec![
            vec![AggValue::Int64(20)],
            vec![AggValue::Int64(40)],
            vec![AggValue::Int64(60)],
        ]
    );
    // Rows 0 (skip), 1 (odd), 2 (emit 1), 3 (odd), 4 (emit 2), 5 (odd), 6 (emit 3) -> only 7 pulls!
    assert_eq!(
        pulls.get(),
        7,
        "Limit must stop pulling from upstream early"
    );
    assert_eq!(opens.get(), 1);
    assert_eq!(closes.get(), 1);

    // Also verify execute_plan_limit stops early directly at the root.
    let pulls2 = Rc::new(Cell::new(0));
    let mut scan2 = CountingScan::new(
        (0..1000i64).map(|i| vec![AggValue::Int64(i)]).collect(),
        Rc::new(Cell::new(0)),
        Rc::clone(&pulls2),
        Rc::new(Cell::new(0)),
    );
    let top2 = execute_plan_limit(&mut scan2, 2).unwrap();
    assert_eq!(top2.len(), 2);
    assert_eq!(pulls2.get(), 2);
}

#[test]
fn nestloop_with_materialize_and_memoize_streams_lazily() {
    let inner_opens = Rc::new(Cell::new(0));
    let inner_pulls = Rc::new(Cell::new(0));
    let inner_closes = Rc::new(Cell::new(0));

    let outer_rows = vec![
        vec![AggValue::Int64(1), AggValue::Text("a".into())],
        vec![AggValue::Int64(2), AggValue::Text("b".into())],
        vec![AggValue::Int64(1), AggValue::Text("c".into())],
        vec![AggValue::Int64(3), AggValue::Text("d".into())],
    ];
    let inner_rows = vec![
        vec![AggValue::Int64(1), AggValue::Text("x".into())],
        vec![AggValue::Int64(2), AggValue::Text("y".into())],
    ];

    let inner_scan = CountingScan::new(
        inner_rows.clone(),
        Rc::clone(&inner_opens),
        Rc::clone(&inner_pulls),
        Rc::clone(&inner_closes),
    );
    let materialized_inner = Materialize::new(Box::new(inner_scan));
    let mut nl = NestLoopOperator::new(
        Box::new(ValuesScan::new(outer_rows.clone())),
        Box::new(materialized_inner),
        JoinType::Left,
        JoinKeySpec::single(0, 0),
    );

    let out = execute_plan(&mut nl).unwrap();
    assert_eq!(
        out,
        vec![
            vec![
                AggValue::Int64(1),
                AggValue::Text("a".into()),
                AggValue::Int64(1),
                AggValue::Text("x".into()),
            ],
            vec![
                AggValue::Int64(2),
                AggValue::Text("b".into()),
                AggValue::Int64(2),
                AggValue::Text("y".into()),
            ],
            vec![
                AggValue::Int64(1),
                AggValue::Text("c".into()),
                AggValue::Int64(1),
                AggValue::Text("x".into()),
            ],
            vec![
                AggValue::Int64(3),
                AggValue::Text("d".into()),
                AggValue::Null,
                AggValue::Null,
            ],
        ]
    );
    // Inner scan was opened once and pulled 3 times (2 rows + 1 EOF); rescans hit Materialize!
    assert_eq!(inner_opens.get(), 1);
    assert_eq!(inner_pulls.get(), 3);
    assert_eq!(inner_closes.get(), 1);

    // Memoize avoids rescanning inner on duplicate outer key (key=1 appears twice).
    let mut nl_memo = NestLoopOperator::new(
        Box::new(ValuesScan::new(outer_rows)),
        Box::new(ValuesScan::new(inner_rows)),
        JoinType::Inner,
        JoinKeySpec::single(0, 0),
    )
    .with_memoize(16 * 1024);

    let memo_out = execute_plan(&mut nl_memo).unwrap();
    assert_eq!(memo_out.len(), 3);
    assert_eq!(nl_memo.stats().memoize_hits, 1);
    assert_eq!(nl_memo.stats().memoize_misses, 3);
}

#[test]
fn index_nestloop_operator_probes_lazily_with_memoize() {
    let outer_rows = vec![
        vec![AggValue::Int64(10)],
        vec![AggValue::Int64(20)],
        vec![AggValue::Int64(10)],
        vec![AggValue::Null],
    ];
    let probe = FnIndexProbe::new(|key: &[AggValue]| match key.first() {
        Some(AggValue::Int64(10)) => Ok(vec![vec![
            AggValue::Int64(10),
            AggValue::Text("ten".into()),
        ]]),
        _ => Ok(Vec::new()),
    });

    let mut op = IndexNestLoopOperator::new(
        Box::new(ValuesScan::new(outer_rows)),
        probe,
        JoinType::Left,
        vec![0],
    )
    .with_inner_width(2)
    .with_memoize(4096);

    let out = execute_plan(&mut op).unwrap();
    assert_eq!(
        out,
        vec![
            vec![
                AggValue::Int64(10),
                AggValue::Int64(10),
                AggValue::Text("ten".into()),
            ],
            vec![AggValue::Int64(20), AggValue::Null, AggValue::Null],
            vec![
                AggValue::Int64(10),
                AggValue::Int64(10),
                AggValue::Text("ten".into()),
            ],
            vec![AggValue::Null, AggValue::Null, AggValue::Null],
        ]
    );
    assert_eq!(op.stats().index_probes, 2);
    assert_eq!(op.stats().memoize_hits, 1);
}

#[test]
fn full_sql_pipeline_join_filter_agg_sort_limit() {
    let dir = temp_dir("full_pipeline");

    // Simulated query:
    //   SELECT d.dept_name, SUM(e.salary), COUNT(*)
    //   FROM employees e
    //   JOIN departments d ON e.dept_id = d.id
    //   WHERE e.salary >= 50
    //   GROUP BY d.dept_name
    //   ORDER BY SUM(e.salary) DESC
    //   LIMIT 2
    let employees = vec![
        vec![AggValue::Int64(1), AggValue::Int64(100)], // eng
        vec![AggValue::Int64(1), AggValue::Int64(150)], // eng
        vec![AggValue::Int64(2), AggValue::Int64(80)],  // sales
        vec![AggValue::Int64(2), AggValue::Int64(20)],  // sales (filtered out)
        vec![AggValue::Int64(3), AggValue::Int64(200)], // research
        vec![AggValue::Int64(3), AggValue::Int64(120)], // research
    ];
    let departments = vec![
        vec![AggValue::Int64(1), AggValue::Text("eng".into())],
        vec![AggValue::Int64(2), AggValue::Text("sales".into())],
        vec![AggValue::Int64(3), AggValue::Text("research".into())],
    ];

    let expected = vec![
        vec![
            AggValue::Text("research".into()),
            AggValue::Int64(320),
            AggValue::Int64(2),
        ],
        vec![
            AggValue::Text("eng".into()),
            AggValue::Int64(250),
            AggValue::Int64(2),
        ],
    ];

    // Run the exact same query plan with HashJoin, MergeJoin, and NestLoop.
    for join_kind in ["hash", "merge", "nestloop"] {
        let emp_scan = Box::new(ValuesScan::new(employees.clone()));
        let dept_scan = Box::new(ValuesScan::new(departments.clone()));

        let join_op: Box<dyn Operator> = match join_kind {
            "hash" => Box::new(HashJoinOperator::new(
                emp_scan,
                dept_scan,
                HashJoinNode::new(
                    JoinType::Inner,
                    JoinKeySpec::single(0, 0),
                    64 * 1024,
                    dir.join("hj"),
                ),
            )),
            "merge" => Box::new(MergeJoinOperator::new(
                emp_scan,
                dept_scan,
                MergeJoinNode::new(
                    JoinType::Inner,
                    JoinKeySpec::single(0, 0),
                    64 * 1024,
                    false,
                    false,
                    dir.join("mj"),
                ),
            )),
            _ => Box::new(NestLoopOperator::new(
                emp_scan,
                Box::new(Materialize::new(dept_scan)),
                JoinType::Inner,
                JoinKeySpec::single(0, 0),
            )),
        };

        // Joined row layout: [emp.dept_id (0), emp.salary (1), dept.id (2), dept.name (3)]
        let filtered = Filter::new(
            join_op,
            |row| matches!(row.get(1), Some(AggValue::Int64(sal)) if *sal >= 50),
        );
        // Project [dept.name (3), emp.salary (1)] -> [0: dept_name, 1: salary]
        let projected = Project::columns(Box::new(filtered), vec![3, 1]);

        let agg = AggOperator::new(
            Box::new(projected),
            AggNode::new_hashed(
                vec![0],
                vec![AggSpec::new(AggFunc::Sum, 1), AggSpec::count_star()],
                64 * 1024,
                dir.join("agg"),
            ),
        );

        // Sort by SUM(salary) DESC (col 1), tie-break by dept_name ASC (col 0).
        let sorted = SortOperator::new(
            Box::new(agg),
            vec![
                SortKeySpec::new(1, SortDirection::Desc, NullsOrder::NullsLast),
                SortKeySpec::asc(0),
            ],
            64 * 1024,
            dir.join("sort"),
        )
        .with_bound(2);

        let mut root = Limit::new(Box::new(sorted), Some(2), 0);
        let actual = execute_plan(&mut root).unwrap();
        assert_eq!(actual, expected, "mismatch for join_kind={join_kind}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sort_operator_external_spill_cleans_up_on_close() {
    let dir = temp_dir("sort_spill");
    let rows: Vec<Tuple> = (0..300i64)
        .rev()
        .map(|i| {
            vec![
                AggValue::Int64(i),
                AggValue::Text(format!("payload_{i:04}")),
            ]
        })
        .collect();

    let mut sort = SortOperator::new(
        Box::new(ValuesScan::new(rows)),
        vec![SortKeySpec::asc(0)],
        1024, // Tiny work_mem to force external K-way merge sort.
        dir.clone(),
    );

    let sorted = execute_plan(&mut sort).unwrap();
    assert_eq!(sorted.len(), 300);
    for (idx, row) in sorted.iter().enumerate() {
        assert_eq!(row[0], AggValue::Int64(i64::try_from(idx).unwrap()));
    }

    let stats = sort.stats().expect("sort stats recorded");
    assert_eq!(stats.tuples_input, 300);
    assert!(stats.runs_created > 0, "expected external sort spill");

    let leftovers: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(Result::ok).collect();
    assert!(
        leftovers.is_empty(),
        "expected sort temp files cleaned up after close, found {leftovers:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bitmap_heap_scan_operator_executes_through_executor() {
    let dir = temp_dir("bitmap_scan");
    let dm = DiskManager::new(&dir);
    let bpm = BufferPoolManager::new(dm, 16);
    let locator = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 42,
    };
    bpm.disk_manager()
        .create_relation(locator, ForkNumber::Main)
        .unwrap();
    let relation = HeapRelation { locator };

    // Populate a slotted heap page with 3 encoded Tuple rows.
    let mut page = Page::new();
    let mut tids = Vec::new();
    for (id, label) in [(1i64, "alpha"), (2, "beta"), (3, "gamma")] {
        let bytes = encode_row(&[AggValue::Int64(id), AggValue::Text(label.into())]);
        let offset = page.add_item(&bytes).unwrap();
        tids.push(ItemPointer { block: 0, offset });
    }

    let (_, buf_id) = bpm
        .extend_relation(locator, ForkNumber::Main, page, None)
        .unwrap();
    bpm.unpin_buffer(buf_id, true).unwrap();
    bpm.flush_all().unwrap();

    // Build a TIDBitmap selecting rows 1 and 3.
    let mut tbm = TIDBitmap::new(64 * 1024);
    tbm.add_tuples(&[tids[0], tids[2]], false);

    let access = TableAccessMethod::new(&bpm);
    let executor = Executor::new(&access);

    let scan = BitmapHeapScanOperator::new(&access, relation, &tbm);
    let mut projected = Project::columns(Box::new(scan), vec![1]);
    let rows = executor.execute(&mut projected).unwrap();

    assert_eq!(
        rows,
        vec![
            vec![AggValue::Text("alpha".into())],
            vec![AggValue::Text("gamma".into())],
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn seq_scan_operator_reads_pages_lazily_with_bulkread_and_syncscan() {
    let dir = temp_dir("seq_scan");
    let dm = DiskManager::new(&dir);
    let bpm = BufferPoolManager::new(dm, 16);
    let locator = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 100,
    };
    bpm.disk_manager()
        .create_relation(locator, ForkNumber::Main)
        .unwrap();
    let relation = HeapRelation { locator };

    // Write 4 heap pages with 3 tuples each (12 tuples total).
    let mut id = 0i64;
    for _blk in 0..4 {
        let mut page = Page::new();
        for _slot in 0..3 {
            let bytes = encode_row(&[AggValue::Int64(id), AggValue::Text(format!("row_{id}"))]);
            page.add_item(&bytes).unwrap();
            id += 1;
        }
        let (_, buf_id) = bpm
            .extend_relation(locator, ForkNumber::Main, page, None)
            .unwrap();
        bpm.unpin_buffer(buf_id, true).unwrap();
    }
    bpm.flush_all().unwrap();

    let access = TableAccessMethod::new(&bpm);
    let executor = Executor::new(&access);

    // 1. Full sequential scan with BAS_BULKREAD ring buffer.
    let mut full_scan = SeqScanOperator::new(&access, relation).with_bulkread_strategy();
    let all_rows = executor.execute(&mut full_scan).unwrap();
    assert_eq!(all_rows.len(), 12);
    assert_eq!(full_scan.stats().blocks_visited, 4);
    assert_eq!(full_scan.stats().tuples_returned, 12);
    assert_eq!(all_rows[0][0], AggValue::Int64(0));
    assert_eq!(all_rows[11][0], AggValue::Int64(11));

    // 2. Early termination under Limit only reads the first page!
    let mut early_scan = SeqScanOperator::new(&access, relation);
    let first_two = executor.execute_limit(&mut early_scan, 2).unwrap();
    assert_eq!(first_two.len(), 2);
    assert_eq!(
        early_scan.stats().blocks_visited,
        1,
        "SeqScan under Limit(2) must not read subsequent heap pages"
    );

    // 3. Synchronized sequential scan visits all 12 tuples starting from reported block.
    bpm.sync_scan()
        .report_location(locator, ForkNumber::Main, 2);
    let mut sync_scan = SeqScanOperator::new(&access, relation).with_sync_scan(true);
    let sync_rows = executor.execute(&mut sync_scan).unwrap();
    assert_eq!(sync_rows.len(), 12);
    assert_eq!(sync_scan.stats().start_block, 2);
    assert_eq!(sync_rows[0][0], AggValue::Int64(6));

    // Verify zero leaked buffer pins.
    for desc in bpm.descs() {
        assert_eq!(desc.refcount(), 0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn index_scan_and_index_only_scan_operators_work_over_btree_hash_and_bloom() {
    let dir = temp_dir("index_scans");
    let dm = DiskManager::new(&dir);
    let bpm = BufferPoolManager::new(dm, 64);

    let heap_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 200,
    };
    let btree_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 201,
    };
    let hash_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 202,
    };
    let bloom_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 203,
    };

    bpm.disk_manager()
        .create_relation(heap_loc, ForkNumber::Main)
        .unwrap();
    let relation = HeapRelation { locator: heap_loc };

    let btree = BTreeIndex::create(&bpm, btree_loc).unwrap();
    let hash_idx = HashIndex::create(&bpm, hash_loc, 4).unwrap();
    let bloom_idx =
        BloomIndex::create(&bpm, bloom_loc, BloomOptions::with_defaults(2).unwrap()).unwrap();

    // Populate 10 rows: [id: Int64(0..10), category: Text("even"|"odd")]
    let mut page = Page::new();
    let mut tids = Vec::new();
    for i in 0..10i64 {
        let cat = if i % 2 == 0 { "even" } else { "odd" };
        let row = vec![AggValue::Int64(i), AggValue::Text(cat.into())];
        let bytes = encode_row(&row);
        let offset = page.add_item(&bytes).unwrap();
        let ctid = ItemPointer { block: 0, offset };
        tids.push((i, cat, ctid));
    }
    let (_, buf_id) = bpm
        .extend_relation(heap_loc, ForkNumber::Main, page, None)
        .unwrap();
    bpm.unpin_buffer(buf_id, true).unwrap();

    for (i, cat, ctid) in &tids {
        let btree_key = normalize_join_key(&[AggValue::Int64(*i)]);
        btree.insert(&btree_key, *ctid).unwrap();

        let hash_key = encode_join_key(&[AggValue::Text((*cat).into())]);
        hash_idx.insert(&hash_key, *ctid).unwrap();

        let id_bytes = i.to_be_bytes();
        bloom_idx
            .insert(&[Some(id_bytes.as_slice()), Some(cat.as_bytes())], *ctid)
            .unwrap();
    }
    bpm.flush_all().unwrap();

    let access = TableAccessMethod::new(&bpm);
    let executor = Executor::new(&access);

    // 1. B-Tree exact match.
    let key_5 = normalize_join_key(&[AggValue::Int64(5)]);
    let mut eq_scan = IndexScanOperator::btree_eq(&access, relation, &btree, key_5);
    let eq_rows = executor.execute(&mut eq_scan).unwrap();
    assert_eq!(
        eq_rows,
        vec![vec![AggValue::Int64(5), AggValue::Text("odd".into())]]
    );
    assert_eq!(eq_scan.stats().heap_fetches, 1);

    // 2. B-Tree reverse range scan [3, 7] -> descending order without Sort!
    let k3 = normalize_join_key(&[AggValue::Int64(3)]);
    let k7 = normalize_join_key(&[AggValue::Int64(7)]);
    let mut rev_scan =
        IndexScanOperator::btree_reverse_range(&access, relation, &btree, Some(k3), Some(k7));
    let rev_rows = executor.execute(&mut rev_scan).unwrap();
    let rev_ids: Vec<i64> = rev_rows
        .iter()
        .map(|r| match r[0] {
            AggValue::Int64(v) => v,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(rev_ids, vec![7, 6, 5, 4, 3]);

    // 3. Lazy heap fetching under Limit(2) over full B-Tree range scan.
    let mut lazy_idx = IndexScanOperator::btree_range(&access, relation, &btree, None, None);
    let top2 = executor.execute_limit(&mut lazy_idx, 2).unwrap();
    assert_eq!(top2.len(), 2);
    assert_eq!(lazy_idx.stats().tids_matched, 10);
    assert_eq!(
        lazy_idx.stats().heap_fetches,
        2,
        "IndexScan under Limit(2) must only fetch 2 heap tuples"
    );

    // 4. Hash index scan with recheck filter.
    let even_key = encode_join_key(&[AggValue::Text("even".into())]);
    let mut hash_scan = IndexScanOperator::hash_eq(&access, relation, &hash_idx, even_key)
        .with_recheck_filter(|row| row.get(1) == Some(&AggValue::Text("even".into())));
    let hash_rows = executor.execute(&mut hash_scan).unwrap();
    assert_eq!(hash_rows.len(), 5);
    assert!(hash_rows
        .iter()
        .all(|r| r[1] == AggValue::Text("even".into())));

    // 5. Bloom index scan with recheck filter for (id=4, category="even").
    let mut bloom_scan = IndexScanOperator::bloom_search(
        &access,
        relation,
        &bloom_idx,
        vec![(0, 4i64.to_be_bytes().to_vec()), (1, b"even".to_vec())],
    )
    .with_recheck_filter(|row| {
        row.first() == Some(&AggValue::Int64(4))
            && row.get(1) == Some(&AggValue::Text("even".into()))
    });
    let bloom_rows = executor.execute(&mut bloom_scan).unwrap();
    assert_eq!(
        bloom_rows,
        vec![vec![AggValue::Int64(4), AggValue::Text("even".into())]]
    );

    // 6. Index-Only Scan over B-Tree with zero heap fetches.
    let k2 = normalize_join_key(&[AggValue::Int64(2)]);
    let k4 = normalize_join_key(&[AggValue::Int64(4)]);
    let mut idx_only =
        IndexOnlyScanOperator::btree_range(&btree, Some(k2), Some(k4), |key_bytes| {
            // Decode raw normalized key as Bytes for index-only verification.
            Ok(vec![AggValue::Bytes(key_bytes.to_vec())])
        });
    let only_rows = executor.execute(&mut idx_only).unwrap();
    assert_eq!(only_rows.len(), 3);
    assert_eq!(idx_only.stats().heap_fetches, 0);
    assert_eq!(idx_only.stats().tuples_returned, 3);

    // Verify zero leaked buffer pins.
    for desc in bpm.descs() {
        assert_eq!(desc.refcount(), 0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn brin_data_skipping_skips_non_matching_block_ranges() {
    let dir = temp_dir("brin_skip");
    let dm = DiskManager::new(&dir);
    let bpm = BufferPoolManager::new(dm, 64);

    let locator = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 300,
    };
    bpm.disk_manager()
        .create_relation(locator, ForkNumber::Main)
        .unwrap();
    let relation = HeapRelation { locator };

    // 20 pages x 10 monotonically increasing timestamps = 200 rows (0..200).
    for blk in 0..20i64 {
        let mut page = Page::new();
        for slot in 0..10i64 {
            let ts = blk * 10 + slot;
            let bytes = encode_row(&[AggValue::Int64(ts), AggValue::Text(format!("ev_{ts}"))]);
            page.add_item(&bytes).unwrap();
        }
        let (_, buf_id) = bpm
            .extend_relation(locator, ForkNumber::Main, page, None)
            .unwrap();
        bpm.unpin_buffer(buf_id, true).unwrap();
    }
    bpm.flush_all().unwrap();

    let access = TableAccessMethod::new(&bpm);
    let executor = Executor::new(&access);

    // Build BRIN index with pages_per_range = 2 -> 10 ranges of 20 rows each.
    let brin = BrinIndex::build_from_heap(&access, relation, 2, |raw| {
        let row = decode_row(raw).ok()?;
        match row.first()? {
            AggValue::Null => None,
            v => Some(normalize_join_key(std::slice::from_ref(v))),
        }
    })
    .unwrap();
    assert_eq!(brin.ranges().len(), 10);

    // Query ts BETWEEN 85 AND 94 -> falls strictly inside range 4 (blocks 8..10, ts 80..99).
    let low = normalize_join_key(&[AggValue::Int64(85)]);
    let high = normalize_join_key(&[AggValue::Int64(94)]);
    let mut brin_scan = BrinScanOperator::new(
        &access,
        relation,
        &brin,
        BrinPredicate::Between {
            low: &low,
            high: &high,
        },
    )
    .with_recheck_filter(
        |row| matches!(row.first(), Some(AggValue::Int64(v)) if (85..=94).contains(v)),
    );

    let rows = executor.execute(&mut brin_scan).unwrap();
    assert_eq!(rows.len(), 10);
    assert_eq!(brin_scan.brin_stats().ranges_total, 10);
    assert_eq!(brin_scan.brin_stats().ranges_matched, 1);
    assert_eq!(brin_scan.brin_stats().ranges_skipped, 9);
    assert_eq!(brin_scan.brin_stats().blocks_matched, 2);
    assert_eq!(brin_scan.brin_stats().blocks_skipped, 18);

    // Verify zero leaked buffer pins.
    for desc in bpm.descs() {
        assert_eq!(desc.refcount(), 0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cluster_by_btree_physically_reorders_heap_and_enables_brin_skipping() {
    let dir = temp_dir("cluster_brin");
    let dm = DiskManager::new(&dir);
    let bpm = BufferPoolManager::new(dm, 64);

    let unclustered_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 400,
    };
    let btree_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 401,
    };
    let clustered_loc = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 402,
    };

    bpm.disk_manager()
        .create_relation(unclustered_loc, ForkNumber::Main)
        .unwrap();
    let unclustered = HeapRelation {
        locator: unclustered_loc,
    };
    let btree = BTreeIndex::create(&bpm, btree_loc).unwrap();

    // Insert 120 rows with scrambled keys across 12 pages (every page has both low & high keys!).
    // Use ~600-byte padding so ~10 rows fill a heap page during CLUSTER as well.
    let pad = "p".repeat(600);
    for blk in 0..12i64 {
        let mut page = Page::new();
        for slot in 0..10i64 {
            let key = slot * 12 + blk; // Interleaved across all 12 pages!
            let bytes = encode_row(&[AggValue::Int64(key), AggValue::Text(pad.clone())]);
            let offset = page.add_item(&bytes).unwrap();
            let ctid = ItemPointer {
                block: u32::try_from(blk).unwrap(),
                offset,
            };
            btree
                .insert(&normalize_join_key(&[AggValue::Int64(key)]), ctid)
                .unwrap();
        }
        let (_, buf_id) = bpm
            .extend_relation(unclustered_loc, ForkNumber::Main, page, None)
            .unwrap();
        bpm.unpin_buffer(buf_id, true).unwrap();
    }
    bpm.flush_all().unwrap();

    let access = TableAccessMethod::new(&bpm);
    let executor = Executor::new(&access);

    let key_50 = normalize_join_key(&[AggValue::Int64(50)]);

    // Before CLUSTER: every page spans ~0..119, so BRIN cannot skip ANY range.
    let brin_before = BrinIndex::build_from_heap(&access, unclustered, 1, |raw| {
        let row = decode_row(raw).ok()?;
        Some(normalize_join_key(&[row[0].clone()]))
    })
    .unwrap();
    let (_, stats_before) = brin_before.bitmap_scan(&BrinPredicate::Eq(&key_50), 64 * 1024);
    assert_eq!(stats_before.ranges_skipped, 0);

    // Run CLUSTER table USING btree_index.
    let (clustered, cluster_stats) = access
        .cluster_by_btree(unclustered, &btree, clustered_loc)
        .unwrap();
    assert_eq!(cluster_stats.tuples_copied, 120);
    assert!(cluster_stats.pages_written >= 8);

    // After CLUSTER: BRIN skips almost every single page!
    let brin_after = BrinIndex::build_from_heap(&access, clustered, 1, |raw| {
        let row = decode_row(raw).ok()?;
        Some(normalize_join_key(&[row[0].clone()]))
    })
    .unwrap();
    let mut brin_scan =
        BrinScanOperator::new(&access, clustered, &brin_after, BrinPredicate::Eq(&key_50))
            .with_recheck_filter(|row| row.first() == Some(&AggValue::Int64(50)));
    let found = executor.execute(&mut brin_scan).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0][0], AggValue::Int64(50));
    assert!(
        brin_scan.brin_stats().ranges_skipped >= 7,
        "expected CLUSTER to allow BRIN to skip almost all pages, got {:?}",
        brin_scan.brin_stats()
    );

    for desc in bpm.descs() {
        assert_eq!(desc.refcount(), 0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parallel_seq_scan_operator_scans_and_filters_across_worker_threads() {
    let dir = temp_dir("parallel_seq_scan");
    let dm = DiskManager::new(&dir);
    let bpm = BufferPoolManager::new(dm, 64);

    let locator = RelFileLocator {
        spc_oid: 1663,
        db_oid: 1,
        rel_number: 500,
    };
    bpm.disk_manager()
        .create_relation(locator, ForkNumber::Main)
        .unwrap();
    let relation = HeapRelation { locator };

    // Populate 16 pages x 10 tuples = 160 rows (0..160).
    for blk in 0..16i64 {
        let mut page = Page::new();
        for slot in 0..10i64 {
            let id = blk * 10 + slot;
            let bytes = encode_row(&[AggValue::Int64(id), AggValue::Text(format!("p_{id}"))]);
            page.add_item(&bytes).unwrap();
        }
        let (_, buf_id) = bpm
            .extend_relation(locator, ForkNumber::Main, page, None)
            .unwrap();
        bpm.unpin_buffer(buf_id, true).unwrap();
    }
    bpm.flush_all().unwrap();

    let access = TableAccessMethod::new(&bpm);
    let executor = Executor::new(&access);

    // Parallel Seq Scan with 4 workers, chunk_size = 2, and pushed-down filter (id % 5 == 0).
    let mut par_scan = ParallelSeqScanOperator::new(&access, relation, 4)
        .with_chunk_size(2)
        .with_filter(|row| matches!(row.first(), Some(AggValue::Int64(v)) if v % 5 == 0));
    let mut rows = executor.execute(&mut par_scan).unwrap();

    let stats = par_scan.stats();
    assert_eq!(stats.workers_used, 4);
    assert_eq!(stats.total_blocks, 16);
    assert_eq!(stats.blocks_visited, 16);
    assert_eq!(stats.tuples_scanned, 160);
    assert_eq!(stats.tuples_returned, 32);

    // Sort gathered output and verify exact match with expected IDs.
    rows.sort_by(|a, b| a[0].cmp(&b[0]));
    let ids: Vec<i64> = rows
        .iter()
        .map(|r| match r[0] {
            AggValue::Int64(v) => v,
            _ => unreachable!(),
        })
        .collect();
    let expected: Vec<i64> = (0..160).filter(|v| v % 5 == 0).collect();
    assert_eq!(ids, expected);

    for desc in bpm.descs() {
        assert_eq!(desc.refcount(), 0);
    }

    let _ = fs::remove_dir_all(&dir);
}
