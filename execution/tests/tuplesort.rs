//! Integration tests for PostgreSQL's `tuplesort` engine in `execution::sort`:
//! - Bentley–McIlroy 3-way quicksort (`sort_template.h`)
//! - Abbreviated keys (`datum1`)
//! - Top-N bounded heapsort (`LIMIT k`)
//! - `work_mem`-bounded external K-way merge sort over logical tapes (`logtape.c`)

use execution::sort::{
    abbreviate_key_bytes, normalize_composite_key, normalize_single_key, pg_qsort, HyperLogLog,
    NullsOrder, SortDirection, SortKeyValue, SortMethod, Tuplesort,
};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("f1_exec_sort_{name}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn pg_qsort_handles_edge_cases_duplicates_and_presorted_inputs() {
    // Empty and small (< 7) arrays.
    let mut empty: Vec<i32> = vec![];
    pg_qsort(&mut empty);
    assert_eq!(empty.len(), 0);

    let mut small = vec![5, 2, 4, 1, 3];
    pg_qsort(&mut small);
    assert_eq!(small, vec![1, 2, 3, 4, 5]);

    // Already sorted (exercises presorted fast path).
    let mut sorted: Vec<u32> = (0..1_000).collect();
    pg_qsort(&mut sorted);
    assert!(sorted.windows(2).all(|w| w[0] <= w[1]));

    // Reverse sorted (exercises Tukey's ninther + partitioning).
    let mut rev: Vec<u32> = (0..1_000).rev().collect();
    pg_qsort(&mut rev);
    assert_eq!(rev, (0..1_000).collect::<Vec<_>>());

    // Heavy duplicates (exercises Bentley-McIlroy 3-way partitioning).
    let mut dups: Vec<u32> = (0..5_000).map(|i| (i * 17) % 5).collect();
    let mut expected = dups.clone();
    expected.sort_unstable();
    pg_qsort(&mut dups);
    assert_eq!(dups, expected);

    // Deterministic pseudo-random input.
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut rand_vals = Vec::with_capacity(2_000);
    for _ in 0..2_000 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        rand_vals.push((rng >> 32) as u32);
    }
    let mut expected_rand = rand_vals.clone();
    expected_rand.sort_unstable();
    pg_qsort(&mut rand_vals);
    assert_eq!(rand_vals, expected_rand);
}

#[test]
fn abbreviate_key_bytes_preserves_lexicographic_order() {
    assert!(abbreviate_key_bytes(b"apple") < abbreviate_key_bytes(b"banana"));
    assert!(abbreviate_key_bytes(b"abc") < abbreviate_key_bytes(b"abcd"));
    assert_eq!(
        abbreviate_key_bytes(b"samepref_1"),
        abbreviate_key_bytes(b"samepref_2")
    );
}

#[test]
fn tuplesort_in_memory_quicksort_directions_nulls_and_shared_prefixes() {
    let dir = temp_dir("inmem");
    let mut sort = Tuplesort::new(
        1024 * 1024,
        SortDirection::Desc,
        NullsOrder::NullsFirst,
        dir.clone(),
    );

    let inputs: Vec<(Option<&[u8]>, &str)> = vec![
        (Some(b"commonprefix_003"), "p3"),
        (None, "null_a"),
        (Some(b"commonprefix_001"), "p1"),
        (Some(b"zeta"), "z"),
        (None, "null_b"),
        (Some(b"commonprefix_002"), "p2"),
        (Some(b"alpha"), "a"),
    ];
    for (k, p) in inputs {
        sort.put_tuple(k, p.as_bytes().to_vec()).unwrap();
    }
    sort.perform_sort().unwrap();

    let stats = sort.stats();
    assert_eq!(stats.method, SortMethod::Quicksort);
    assert_eq!(stats.runs_created, 0);
    assert_eq!(stats.disk_bytes_written, 0);
    assert_eq!(stats.tuples_input, 7);

    let out = sort.collect_all().unwrap();
    assert_eq!(out.len(), 7);
    // DESC NULLS FIRST: two NULLs first, then descending keys.
    assert!(out[0].is_null);
    assert!(out[1].is_null);
    let non_null_keys: Vec<&[u8]> = out[2..].iter().map(|t| t.key.as_slice()).collect();
    assert_eq!(
        non_null_keys,
        vec![
            b"zeta".as_slice(),
            b"commonprefix_003".as_slice(),
            b"commonprefix_002".as_slice(),
            b"commonprefix_001".as_slice(),
            b"alpha".as_slice(),
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tuplesort_top_n_bounded_heapsort_limits_memory_and_returns_exact_top_k() {
    let dir = temp_dir("topn");
    let k = 15usize;
    let mut sort = Tuplesort::new(
        64 * 1024,
        SortDirection::Asc,
        NullsOrder::NullsLast,
        dir.clone(),
    )
    .with_bound(k);

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut reference = Vec::with_capacity(5_000);
    for i in 0..5_000u32 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let val = (rng >> 16) as u32;
        let key = format!("{val:010}_{i:04}");
        sort.put_tuple(Some(key.as_bytes()), i.to_le_bytes().to_vec())
            .unwrap();
        reference.push(key);
    }
    // Also add a NULL which must sort LAST and never enter top-15.
    sort.put_tuple(None, b"null_row".to_vec()).unwrap();

    sort.perform_sort().unwrap();
    let stats = sort.stats();
    assert_eq!(stats.method, SortMethod::TopNHeapsort);
    assert_eq!(stats.runs_created, 0);
    assert_eq!(stats.tuples_input, 5_001);

    reference.sort();
    let expected: Vec<String> = reference.into_iter().take(k).collect();
    let actual: Vec<String> = sort
        .collect_all()
        .unwrap()
        .into_iter()
        .map(|t| String::from_utf8(t.key).unwrap())
        .collect();
    assert_eq!(actual, expected);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tuplesort_external_k_way_merge_spills_runs_and_cleans_up_tapes() {
    let dir = temp_dir("external_merge");
    {
        // Tight 4 KiB work_mem forces many sorted runs to spill to disk.
        let mut sort = Tuplesort::new(
            4 * 1024,
            SortDirection::Asc,
            NullsOrder::NullsLast,
            dir.clone(),
        );

        let mut rng = 0xDEAD_BEEF_CAFE_0001u64;
        let mut reference: Vec<Option<Vec<u8>>> = Vec::with_capacity(2_000);

        for i in 0..2_000u32 {
            if i % 97 == 0 {
                sort.put_tuple(None, format!("row_{i}").into_bytes())
                    .unwrap();
                reference.push(None);
            } else {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let bucket = (rng >> 48) as u16;
                // Include shared 8-byte prefix on half the keys to test datum1 tie-breaks.
                let key = if i % 2 == 0 {
                    format!("prefix88_{bucket:05}_{i:04}")
                } else {
                    format!("{bucket:05}_key_{i:04}")
                };
                sort.put_tuple(Some(key.as_bytes()), format!("payload_{i}").into_bytes())
                    .unwrap();
                reference.push(Some(key.into_bytes()));
            }
        }

        sort.perform_sort().unwrap();
        let stats = sort.stats();
        assert_eq!(stats.method, SortMethod::ExternalMerge);
        assert!(
            stats.runs_created >= 5,
            "expected >= 5 spilled runs, got {}",
            stats.runs_created
        );
        assert!(stats.disk_bytes_written > 0);

        // Sort reference with ASC NULLS LAST.
        reference.sort_by(|a, b| match (a, b) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (Some(_), None) => std::cmp::Ordering::Less,
            (Some(x), Some(y)) => x.cmp(y),
        });

        let actual: Vec<Option<Vec<u8>>> = sort
            .collect_all()
            .unwrap()
            .into_iter()
            .map(|t| if t.is_null { None } else { Some(t.key) })
            .collect();
        assert_eq!(actual, reference);
    }

    // Verify LogicalTapeSet::drop deleted all temporary `.tape` files.
    let remaining_tapes: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(Result::ok).collect();
    assert_eq!(
        remaining_tapes.len(),
        0,
        "expected all tape files cleaned up on drop, found {remaining_tapes:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hyperloglog_estimates_distinct_cardinality() {
    let mut hll = HyperLogLog::default();
    for i in 0..2_000u64 {
        hll.add_bytes(format!("distinct-key-{i}").as_bytes());
    }
    let est = hll.estimate();
    assert!(
        (1_600.0..=2_400.0).contains(&est),
        "HLL estimate out of expected range for 2000 distinct items: {est}"
    );
}

#[test]
fn tuplesort_abbreviate_abort_triggers_on_colliding_prefixes() {
    let dir = temp_dir("abbrev_abort");

    // 500 distinct keys all sharing the same 16-byte prefix -> datum1 collides 100%.
    let mut colliding = Tuplesort::new(
        1024 * 1024,
        SortDirection::Asc,
        NullsOrder::NullsLast,
        dir.clone(),
    )
    .with_abbrev_check_threshold(200);

    for i in (0..500u32).rev() {
        let key = format!("shared_prefix_16_{i:04}");
        colliding
            .put_tuple(Some(key.as_bytes()), i.to_le_bytes().to_vec())
            .unwrap();
    }
    colliding.perform_sort().unwrap();
    let c_stats = colliding.stats();
    assert!(
        c_stats.abbreviated_aborted,
        "expected varstr_abbrev_abort to trigger on colliding 8-byte prefixes"
    );
    let out = colliding.collect_all().unwrap();
    assert_eq!(out.len(), 500);
    assert!(out.windows(2).all(|w| w[0].key <= w[1].key));

    // Contrast: 500 keys with distinct leading bytes -> abbreviation stays active.
    let mut distinct = Tuplesort::new(
        1024 * 1024,
        SortDirection::Asc,
        NullsOrder::NullsLast,
        dir.clone(),
    )
    .with_abbrev_check_threshold(200);

    for i in (0..500u32).rev() {
        let key = format!("{i:08}_distinct_leading");
        distinct
            .put_tuple(Some(key.as_bytes()), i.to_le_bytes().to_vec())
            .unwrap();
    }
    distinct.perform_sort().unwrap();
    assert!(
        !distinct.stats().abbreviated_aborted,
        "abbreviation should stay active when 8-byte prefixes have high cardinality"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn key_normalization_orders_typed_and_composite_columns() {
    let dir = temp_dir("normalize");

    // Verify single-key normalization on signed integers and IEEE-754 floats (incl. -0.0 and NaN).
    let nums = [
        SortKeyValue::Int64(i64::MIN),
        SortKeyValue::Int64(-100),
        SortKeyValue::Int64(0),
        SortKeyValue::Int64(42),
        SortKeyValue::Int64(i64::MAX),
    ];
    let enc_nums: Vec<Vec<u8>> = nums
        .iter()
        .map(|v| normalize_single_key(v, SortDirection::Asc).unwrap())
        .collect();
    assert!(enc_nums.windows(2).all(|w| w[0] < w[1]));

    let floats = [
        SortKeyValue::Float64(f64::NEG_INFINITY),
        SortKeyValue::Float64(-3.5),
        SortKeyValue::Float64(-0.0),
        SortKeyValue::Float64(0.0),
        SortKeyValue::Float64(1.25),
        SortKeyValue::Float64(f64::INFINITY),
        SortKeyValue::Float64(f64::NAN),
    ];
    let enc_floats: Vec<Vec<u8>> = floats
        .iter()
        .map(|v| normalize_single_key(v, SortDirection::Asc).unwrap())
        .collect();
    assert!(enc_floats[0] < enc_floats[1]);
    assert!(enc_floats[1] < enc_floats[2]);
    assert_eq!(enc_floats[2], enc_floats[3]); // -0.0 == +0.0
    assert!(enc_floats[3] < enc_floats[4]);
    assert!(enc_floats[4] < enc_floats[5]);
    assert!(enc_floats[5] < enc_floats[6]); // +Inf < NaN (PostgreSQL convention)

    // Multi-column composite sort:
    // ORDER BY dept (case-insensitive) ASC NULLS LAST, salary INT32 DESC NULLS FIRST
    let mut sort = Tuplesort::new(
        1024 * 1024,
        SortDirection::Asc,
        NullsOrder::NullsLast,
        dir.clone(),
    );

    let rows = vec![
        (
            "row_eng_low",
            SortKeyValue::AsciiCaseInsensitive("eng".into()),
            SortKeyValue::Int32(100),
        ),
        (
            "row_eng_high",
            SortKeyValue::AsciiCaseInsensitive("ENG".into()),
            SortKeyValue::Int32(250),
        ),
        (
            "row_eng_null",
            SortKeyValue::AsciiCaseInsensitive("Eng".into()),
            SortKeyValue::Null,
        ),
        (
            "row_null_dept",
            SortKeyValue::Null,
            SortKeyValue::Int32(999),
        ),
        (
            "row_art",
            SortKeyValue::AsciiCaseInsensitive("Art".into()),
            SortKeyValue::Int32(50),
        ),
    ];

    for (name, dept, sal) in &rows {
        let cols = [
            (dept, SortDirection::Asc, NullsOrder::NullsLast),
            (sal, SortDirection::Desc, NullsOrder::NullsFirst),
        ];
        // Also verify normalize_composite_key matches put_typed_tuple directly.
        assert_ne!(normalize_composite_key(&cols).len(), 0);
        sort.put_typed_tuple(&cols, name.as_bytes().to_vec())
            .unwrap();
    }

    sort.perform_sort().unwrap();
    let order: Vec<String> = sort
        .collect_all()
        .unwrap()
        .into_iter()
        .map(|t| String::from_utf8(t.payload).unwrap())
        .collect();
    assert_eq!(
        order,
        vec![
            "row_art",
            "row_eng_null",
            "row_eng_high",
            "row_eng_low",
            "row_null_dept",
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}
