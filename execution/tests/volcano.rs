//! Integration tests for the PostgreSQL-style Volcano / Iterator execution
//! model (`open` / `next` / `close` / `rescan`).

use access::{HeapRelation, TIDBitmap, TableAccessMethod};
use buffer::BufferPoolManager;
use disk_manager::{DiskManager, ForkNumber, ItemPointer, Page, RelFileLocator};
use execution::agg::encode_row;
use execution::{
    execute_plan, execute_plan_limit, AggFunc, AggNode, AggOperator, AggSpec, AggValue,
    BitmapHeapScanOperator, Executor, Filter, FnIndexProbe, HashJoinNode, HashJoinOperator,
    IndexNestLoopOperator, JoinKeySpec, JoinType, Limit, Materialize, MergeJoinNode,
    MergeJoinOperator, NestLoopOperator, NullsOrder, Operator, Project, SortDirection, SortKeySpec,
    SortOperator, Tuple, ValuesScan,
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
