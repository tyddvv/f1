//! End-to-end integration tests for F1's PostgreSQL-style SQL Parser, Binder,
//! Query Rewriter, Selectivity Estimator, Cost Model, and Cost-Based Optimizer.

use catalog::{Catalog, ColumnStats, DataType, IndexAccessMethod, StatValue};
use sql::{
    analyze_select, parse_sql, rewrite_query, BinaryOp, BindError, BoundExpr, CostConfig, JoinKind,
    PlanNode, QueryPlanner, RawStmt,
};

/// Builds a realistic multi-table HR + Sales schema with PostgreSQL-like
/// `pg_class`, `pg_index`, and `pg_statistic` metadata.
#[allow(clippy::too_many_lines)]
fn build_hr_catalog() -> Catalog {
    let mut cat = Catalog::new();

    // Large table: employees (100,000 rows, 1,000 pages)
    cat.create_table(
        "employees",
        vec![
            ("id", DataType::Int4, true),
            ("dept_id", DataType::Int4, true),
            ("salary", DataType::Int8, false),
            ("status", DataType::Text, false),
        ],
    )
    .unwrap();
    cat.set_table_stats("employees", 1_000, 100_000.0, 950)
        .unwrap();
    cat.create_index(
        "idx_emp_id",
        "employees",
        &["id"],
        IndexAccessMethod::BTree,
        true,
        true,
        280,
        3,
    )
    .unwrap();
    cat.create_index(
        "idx_emp_dept_salary",
        "employees",
        &["dept_id", "salary"],
        IndexAccessMethod::BTree,
        false,
        false,
        350,
        3,
    )
    .unwrap();
    cat.set_column_stats(
        "employees",
        "id",
        ColumnStats {
            null_frac: 0.0,
            avg_width: 4,
            n_distinct: -1.0, // Unique
            mcv: vec![],
            histogram_bounds: (0..=10).map(|i| StatValue::Int(i * 10_000)).collect(),
            correlation: 1.0,
        },
    )
    .unwrap();
    cat.set_column_stats(
        "employees",
        "dept_id",
        ColumnStats {
            null_frac: 0.0,
            avg_width: 4,
            n_distinct: 50.0,
            mcv: vec![
                (StatValue::Int(1), 0.40), // Hot department (40% of employees)
                (StatValue::Int(2), 0.15),
            ],
            histogram_bounds: (3..=50).step_by(5).map(StatValue::Int).collect(),
            correlation: 0.1,
        },
    )
    .unwrap();
    cat.set_column_stats(
        "employees",
        "salary",
        ColumnStats {
            null_frac: 0.02,
            avg_width: 8,
            n_distinct: 5_000.0,
            mcv: vec![],
            histogram_bounds: vec![
                StatValue::Int(30_000),
                StatValue::Int(50_000),
                StatValue::Int(70_000),
                StatValue::Int(90_000),
                StatValue::Int(110_000),
                StatValue::Int(150_000),
                StatValue::Int(250_000),
            ],
            correlation: 0.05,
        },
    )
    .unwrap();
    cat.set_column_stats(
        "employees",
        "status",
        ColumnStats {
            null_frac: 0.0,
            avg_width: 8,
            n_distinct: 3.0,
            mcv: vec![
                (StatValue::Text("active".to_string()), 0.85),
                (StatValue::Text("leave".to_string()), 0.10),
                (StatValue::Text("terminated".to_string()), 0.05),
            ],
            histogram_bounds: vec![],
            correlation: 0.0,
        },
    )
    .unwrap();

    // Small dimension table: departments (50 rows, 1 page)
    cat.create_table(
        "departments",
        vec![
            ("id", DataType::Int4, true),
            ("name", DataType::Text, true),
            ("region_id", DataType::Int4, true),
        ],
    )
    .unwrap();
    cat.set_table_stats("departments", 1, 50.0, 1).unwrap();
    cat.create_index(
        "idx_dept_id",
        "departments",
        &["id"],
        IndexAccessMethod::BTree,
        true,
        true,
        1,
        1,
    )
    .unwrap();
    cat.set_column_stats(
        "departments",
        "id",
        ColumnStats {
            null_frac: 0.0,
            avg_width: 4,
            n_distinct: -1.0,
            mcv: vec![],
            histogram_bounds: vec![StatValue::Int(1), StatValue::Int(50)],
            correlation: 1.0,
        },
    )
    .unwrap();
    cat.set_column_stats(
        "departments",
        "region_id",
        ColumnStats {
            null_frac: 0.0,
            avg_width: 4,
            n_distinct: 5.0,
            mcv: vec![],
            histogram_bounds: vec![StatValue::Int(1), StatValue::Int(5)],
            correlation: 0.5,
        },
    )
    .unwrap();

    // Tiny table: regions (5 rows, 1 page)
    cat.create_table(
        "regions",
        vec![
            ("id", DataType::Int4, true),
            ("region_name", DataType::Text, true),
        ],
    )
    .unwrap();
    cat.set_table_stats("regions", 1, 5.0, 1).unwrap();
    cat.set_column_stats(
        "regions",
        "id",
        ColumnStats {
            null_frac: 0.0,
            avg_width: 4,
            n_distinct: -1.0,
            mcv: vec![],
            histogram_bounds: vec![StatValue::Int(1), StatValue::Int(5)],
            correlation: 1.0,
        },
    )
    .unwrap();

    // View for rewriter tests.
    cat.create_view(
        "active_employees",
        "SELECT id, dept_id, salary FROM employees WHERE status = 'active'",
    )
    .unwrap();

    cat
}

#[test]
fn binder_resolves_names_to_oids_and_detects_errors() {
    let cat = build_hr_catalog();

    // Valid query resolves table -> OID and column -> (varno, varattno).
    let raw = parse_sql("SELECT e.id, salary FROM employees AS e WHERE e.dept_id = 5").unwrap();
    let RawStmt::Select(sel) = raw else {
        panic!("expected Select");
    };
    let q = analyze_select(&sel, &cat).unwrap();
    assert_eq!(q.rtable.len(), 1);
    assert_eq!(
        q.rtable[0].relid,
        cat.table_oid_by_name("employees").unwrap()
    );
    assert_eq!(q.target_list.len(), 2);
    assert!(matches!(
        &q.target_list[0].expr,
        BoundExpr::Var(v) if v.varno == 1 && v.varattno == 1
    ));

    // Unknown table fails cleanly.
    let RawStmt::Select(bad_tbl) = parse_sql("SELECT * FROM nonexistent").unwrap() else {
        unreachable!();
    };
    assert!(matches!(
        analyze_select(&bad_tbl, &cat),
        Err(BindError::RelationNotFound(_))
    ));

    // Ambiguous unqualified `id` across employees & departments fails cleanly.
    let RawStmt::Select(ambig) = parse_sql(
        "SELECT id FROM employees JOIN departments ON employees.dept_id = departments.id",
    )
    .unwrap() else {
        unreachable!();
    };
    assert!(matches!(
        analyze_select(&ambig, &cat),
        Err(BindError::AmbiguousColumn(_))
    ));

    // Type mismatch in WHERE fails cleanly.
    let RawStmt::Select(bad_type) = parse_sql("SELECT id FROM employees WHERE salary").unwrap()
    else {
        unreachable!();
    };
    assert!(matches!(
        analyze_select(&bad_type, &cat),
        Err(BindError::NonBooleanPredicate(_))
    ));
}

#[test]
fn rewriter_folds_constants_pushes_not_and_canonicalizes_operands() {
    let cat = build_hr_catalog();
    let RawStmt::Select(sel) =
        parse_sql("SELECT id FROM employees WHERE NOT (100000 + 20000 >= salary) AND (1 = 1)")
            .unwrap()
    else {
        unreachable!();
    };
    let bound = analyze_select(&sel, &cat).unwrap();
    let rewritten = rewrite_query(bound);

    // `NOT (120000 >= salary)` -> `120000 < salary` -> `salary > 120000`
    // and `AND (1 = 1)` folds away completely!
    let qual = rewritten.jointree.quals.unwrap();
    match qual {
        BoundExpr::BinaryOp {
            left, op, right, ..
        } => {
            assert_eq!(op, BinaryOp::Gt);
            assert!(matches!(left.as_ref(), BoundExpr::Var(v) if v.varattno == 3));
            assert!(matches!(
                right.as_ref(),
                BoundExpr::Const(c) if c.value == Some(StatValue::Int(120_000))
            ));
        }
        other => panic!("expected canonicalized salary > 120000, got {other}"),
    }
}

#[test]
fn optimizer_picks_index_scan_for_selective_lookup_and_seq_scan_for_hot_mcv() {
    let cat = build_hr_catalog();
    let planner = QueryPlanner::new();

    // Point lookup on unique PK `id = 42` -> Index Scan (or Index Only Scan).
    let pk_plan = planner
        .plan_sql(
            "SELECT id, salary, status FROM employees WHERE id = 42",
            &cat,
        )
        .unwrap();
    assert!(
        matches!(pk_plan.plan, PlanNode::IndexScan { ref index_name, .. } if index_name == "idx_emp_id"),
        "expected IndexScan on idx_emp_id, got:\n{}",
        pk_plan.explain(true)
    );
    assert!(pk_plan.rows <= 2.0);

    // Covering query on `(dept_id, salary)` -> Index Only Scan!
    let ios_plan = planner
        .plan_sql(
            "SELECT dept_id, salary FROM employees WHERE dept_id = 12 AND salary > 150000",
            &cat,
        )
        .unwrap();
    assert!(
        matches!(ios_plan.plan, PlanNode::IndexOnlyScan { ref index_name, .. } if index_name == "idx_emp_dept_salary"),
        "expected IndexOnlyScan on idx_emp_dept_salary, got:\n{}",
        ios_plan.explain(true)
    );

    // Hot MCV `dept_id = 1` matches 40% of rows (40,000 rows) -> Seq Scan beats Index Scan!
    let hot_plan = planner
        .plan_sql("SELECT * FROM employees WHERE dept_id = 1", &cat)
        .unwrap();
    assert!(
        matches!(hot_plan.plan, PlanNode::SeqScan { .. }),
        "expected SeqScan for 40% MCV, got:\n{}",
        hot_plan.explain(true)
    );
    assert!((hot_plan.rows - 40_000.0).abs() < 500.0);
}

#[test]
fn optimizer_avoids_sort_using_btree_pathkeys_and_supports_backward_scan() {
    let cat = build_hr_catalog();
    let planner = QueryPlanner::new();

    // ORDER BY id DESC LIMIT 5 -> Limit over Index Scan Backward (no Sort node!).
    let plan = planner
        .plan_sql(
            "SELECT id, salary FROM employees ORDER BY id DESC LIMIT 5",
            &cat,
        )
        .unwrap();
    let explain = plan.explain(true);
    assert!(
        !explain.contains("Sort"),
        "expected B-tree backward scan to eliminate Sort:\n{explain}"
    );
    assert!(
        explain.contains("Index Scan Backward"),
        "expected Index Scan Backward:\n{explain}"
    );
}

#[test]
fn optimizer_chooses_optimal_join_algorithm_and_propagates_equivalence_classes() {
    let cat = build_hr_catalog();
    let planner = QueryPlanner::new();

    // 3-way join: employees (100k) JOIN departments (50) JOIN regions (5).
    // DP join search should join small tables / build small hash tables.
    let join_plan = planner
        .plan_sql(
            "SELECT e.id, d.name, r.region_name \
             FROM employees e \
             JOIN departments d ON e.dept_id = d.id \
             JOIN regions r ON d.region_id = r.id",
            &cat,
        )
        .unwrap();
    let explain = join_plan.explain(true);
    assert!(
        explain.contains("Hash Join")
            || explain.contains("Merge Join")
            || explain.contains("Nested Loop"),
        "expected valid 3-way join plan:\n{explain}"
    );

    // EquivalenceClass transitive pushdown: `e.dept_id = d.id AND e.dept_id = 7`
    // should deduce `d.id = 7` and push it down onto `departments`!
    let ec_plan = planner
        .plan_sql(
            "SELECT e.id, d.name \
             FROM employees e \
             JOIN departments d ON e.dept_id = d.id \
             WHERE e.dept_id = 7",
            &cat,
        )
        .unwrap();
    let ec_explain = ec_plan.explain(true);
    assert!(
        ec_explain.contains("d.id = 7"),
        "expected EquivalenceClass to deduce d.id = 7:\n{ec_explain}"
    );
}

#[test]
fn optimizer_respects_outer_join_semantics_and_cost_guc_flags() {
    let cat = build_hr_catalog();

    // LEFT JOIN preserves outer-join type.
    let planner = QueryPlanner::new();
    let left_plan = planner
        .plan_sql(
            "SELECT d.name, e.id FROM departments d LEFT JOIN employees e ON d.id = e.dept_id",
            &cat,
        )
        .unwrap();
    let explain = left_plan.explain(true);
    assert!(
        explain.contains("Left"),
        "expected Left join in EXPLAIN:\n{explain}"
    );

    // Disabling HashJoin + NestLoop forces MergeJoin via DISABLE_COST!
    let cfg = CostConfig {
        enable_hashjoin: false,
        enable_nestloop: false,
        ..CostConfig::default()
    };
    let merge_planner = QueryPlanner::with_config(cfg);
    let mj_plan = merge_planner
        .plan_sql(
            "SELECT e.id, d.name FROM employees e JOIN departments d ON e.dept_id = d.id",
            &cat,
        )
        .unwrap();
    assert!(
        matches!(
            mj_plan.plan,
            PlanNode::MergeJoin {
                join_type: JoinKind::Inner,
                ..
            }
        ),
        "expected MergeJoin when hashjoin & nestloop disabled:\n{}",
        mj_plan.explain(true)
    );
}

#[test]
fn optimizer_plans_aggregation_view_expansion_and_explain_sql() {
    let cat = build_hr_catalog();
    let planner = QueryPlanner::new();

    // GROUP BY + HAVING + ORDER BY + LIMIT over a VIEW (`active_employees`).
    let explain = planner
        .explain_sql(
            "EXPLAIN SELECT dept_id, COUNT(*) AS cnt, AVG(salary) \
             FROM active_employees \
             WHERE salary BETWEEN 50000 AND 150000 \
             GROUP BY dept_id \
             HAVING COUNT(*) > 10 \
             ORDER BY dept_id \
             LIMIT 10",
            &cat,
        )
        .unwrap();

    assert!(explain.contains("Limit"), "missing Limit:\n{explain}");
    assert!(
        explain.contains("HashAggregate") || explain.contains("GroupAggregate"),
        "missing Aggregate:\n{explain}"
    );
    // View `active_employees` expanded to base table `employees` with `status = 'active'`!
    assert!(
        explain.contains("employees") && explain.contains("'active'"),
        "expected view expansion to base table employees with status = 'active':\n{explain}"
    );
}

#[test]
fn transformations_projection_pushdown_and_cartesian_to_join() {
    let cat = build_hr_catalog();
    let planner = QueryPlanner::new();

    // 1. Base projection pushdown: `SELECT id FROM employees WHERE status = 'active'`
    //    `status` is only used in the scan filter -> pruned from output!
    //    Only `employees.id` (width = 4) is projected, not all 4 columns (width = 24).
    let single = planner
        .plan_sql("SELECT id FROM employees WHERE status = 'active'", &cat)
        .unwrap();
    let out = single.plan.output_vars().expect("scan has output_vars");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].varname, "employees.id");
    assert_eq!(single.width, 4);

    // 2. Replace Cartesian Product with Join + Join Projection Pushdown:
    //    Comma-separated `FROM employees e, departments d WHERE e.dept_id = d.id`
    //    must become a real equijoin (not a cross join), and join-only keys
    //    (`e.dept_id`, `d.id`) are pruned immediately from the join output!
    let join_plan = planner
        .plan_sql(
            "SELECT e.id, d.name FROM employees e, departments d WHERE e.dept_id = d.id",
            &cat,
        )
        .unwrap();
    let explain = join_plan.explain(true);
    assert!(
        explain.contains("Hash Join")
            || explain.contains("Merge Join")
            || explain.contains("Nested Loop"),
        "expected Cartesian product to be replaced by a Join:\n{explain}"
    );
    assert!(
        explain.contains("e.dept_id = d.id") || explain.contains("d.id = e.dept_id"),
        "expected join predicate attached to join node:\n{explain}"
    );

    let join_out: Vec<&str> = join_plan
        .plan
        .output_vars()
        .expect("join has output_vars")
        .iter()
        .map(|v| v.varname.as_str())
        .collect();
    assert_eq!(join_out, vec!["e.id", "d.name"]);
}
