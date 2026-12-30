//! PostgreSQL-style physical operator cost model (`src/backend/optimizer/path/costsize.c`).
//!
//! Computes two-component costs `(startup_cost, total_cost)` in arbitrary page-I/O
//! units (where `seq_page_cost = 1.0`) using PostgreSQL's exact GUC cost parameters.

use catalog::{IndexAccessMethod, IndexMeta, TableMetadata};

/// Penalty added to disabled plan nodes (`disable_cost` in `costsize.c`).
pub const DISABLE_COST: f64 = 1.0e10;

/// Page size in bytes (PostgreSQL `BLCKSZ = 8192`).
pub const BLCKSZ: f64 = 8192.0;

/// PostgreSQL planner cost GUC parameters (`src/backend/optimizer/path/costsize.c`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct CostConfig {
    /// Cost of a sequential 8 KiB page fetch (`seq_page_cost`, default `1.0`).
    pub seq_page_cost: f64,
    /// Cost of a non-sequential (random) 8 KiB page fetch (`random_page_cost`, default `4.0`).
    pub random_page_cost: f64,
    /// CPU cost to process one heap tuple (`cpu_tuple_cost`, default `0.01`).
    pub cpu_tuple_cost: f64,
    /// CPU cost to process one index entry (`cpu_index_tuple_cost`, default `0.005`).
    pub cpu_index_tuple_cost: f64,
    /// CPU cost per operator/function evaluation (`cpu_operator_cost`, default `0.0025`).
    pub cpu_operator_cost: f64,
    /// Working memory per sort/hash node in KiB (`work_mem`, default `4096` = 4 MiB).
    pub work_mem_kb: usize,
    /// Estimated OS + shared buffer cache size in 8 KiB pages (`effective_cache_size`, default 4 GiB).
    pub effective_cache_size_pages: f64,
    /// Number of relations above which the optimizer switches from DP to GEQO (`geqo_threshold`, default `12`).
    pub geqo_threshold: usize,
    /// Enable sequential scans (`enable_seqscan`).
    pub enable_seqscan: bool,
    /// Enable index scans (`enable_indexscan`).
    pub enable_indexscan: bool,
    /// Enable index-only scans (`enable_indexonlyscan`).
    pub enable_indexonlyscan: bool,
    /// Enable bitmap heap scans (`enable_bitmapscan`).
    pub enable_bitmapscan: bool,
    /// Enable nested loop joins (`enable_nestloop`).
    pub enable_nestloop: bool,
    /// Enable hash joins (`enable_hashjoin`).
    pub enable_hashjoin: bool,
    /// Enable sort-merge joins (`enable_mergejoin`).
    pub enable_mergejoin: bool,
    /// Enable explicit sorts (`enable_sort`).
    pub enable_sort: bool,
    /// Enable hash aggregation (`enable_hashagg`).
    pub enable_hashagg: bool,
}

impl Default for CostConfig {
    fn default() -> Self {
        Self {
            seq_page_cost: 1.0,
            random_page_cost: 4.0,
            cpu_tuple_cost: 0.01,
            cpu_index_tuple_cost: 0.005,
            cpu_operator_cost: 0.0025,
            work_mem_kb: 4096,
            effective_cache_size_pages: 524_288.0, // 4 GiB / 8 KiB
            geqo_threshold: 12,
            enable_seqscan: true,
            enable_indexscan: true,
            enable_indexonlyscan: true,
            enable_bitmapscan: true,
            enable_nestloop: true,
            enable_hashjoin: true,
            enable_mergejoin: true,
            enable_sort: true,
            enable_hashagg: true,
        }
    }
}

impl CostConfig {
    /// Returns `work_mem` in bytes.
    pub fn work_mem_bytes(&self) -> f64 {
        (self.work_mem_kb as f64) * 1024.0
    }
}

/// Two-component PostgreSQL plan cost (`startup_cost..total_cost`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cost {
    /// Cost incurred before the first output tuple can be returned.
    pub startup: f64,
    /// Total cost to return all output tuples.
    pub total: f64,
}

impl Cost {
    /// Creates a new [`Cost`], ensuring `total >= startup`.
    pub fn new(startup: f64, total: f64) -> Self {
        Self {
            startup,
            total: total.max(startup),
        }
    }

    /// Computes fractional cost for retrieving `fraction` (`0.0..=1.0`) of rows,
    /// matching PostgreSQL's `compare_fractional_path_costs`.
    pub fn fractional(self, fraction: f64) -> f64 {
        let f = fraction.clamp(0.0, 1.0);
        self.startup + (self.total - self.startup) * f
    }
}

/// Cost of a Sequential Scan (`cost_seqscan` in `costsize.c`).
pub fn cost_seqscan(table: &TableMetadata, num_quals: usize, cfg: &CostConfig) -> Cost {
    let startup = if cfg.enable_seqscan {
        0.0
    } else {
        DISABLE_COST
    };
    let pages = f64::from(table.relpages.max(1));
    let tuples = table.reltuples.max(1.0);
    let disk_cost = cfg.seq_page_cost * pages;
    let cpu_per_tuple = cfg.cpu_tuple_cost + (num_quals as f64) * cfg.cpu_operator_cost;
    let run_cost = disk_cost + cpu_per_tuple * tuples;
    Cost::new(startup, startup + run_cost)
}

/// Cost of an Index Scan (`cost_index` + `btcostestimate` in `costsize.c` / `selfuncs.c`).
///
/// Blends sequential heap I/O and random heap I/O via `correlation^2`, matching
/// PostgreSQL's `indexCorrelation` model.
pub fn cost_indexscan(
    table: &TableMetadata,
    index: &IndexMeta,
    index_selec: f64,
    num_index_quals: usize,
    num_filter_quals: usize,
    correlation: f64,
    cfg: &CostConfig,
) -> Cost {
    let mut startup = if cfg.enable_indexscan {
        0.0
    } else {
        DISABLE_COST
    };

    let (idx_startup, idx_run) = index_access_cost(table, index, index_selec, num_index_quals, cfg);
    startup += idx_startup;

    let tuples_fetched = (index_selec * table.reltuples.max(1.0)).max(1.0);
    let heap_pages = f64::from(table.relpages.max(1));

    // Sequential lower bound (`min_IO_cost`) vs random upper bound (`max_IO_cost`).
    let min_io_pages = (index_selec * heap_pages).ceil().max(1.0);
    let min_io_cost = min_io_pages * cfg.seq_page_cost;

    let max_io_pages =
        mackert_lohman_pages(tuples_fetched, heap_pages, cfg.effective_cache_size_pages);
    let max_io_cost = max_io_pages * cfg.random_page_cost;

    // PostgreSQL squares correlation to interpolate between random and sequential I/O.
    let csquared = correlation.clamp(-1.0, 1.0).powi(2);
    let heap_io_cost = max_io_cost + csquared * (min_io_cost - max_io_cost);

    let cpu_cost =
        tuples_fetched * (cfg.cpu_tuple_cost + (num_filter_quals as f64) * cfg.cpu_operator_cost);

    Cost::new(startup, startup + idx_run + heap_io_cost + cpu_cost)
}

/// Cost of an Index-Only Scan (`cost_index` with `indexonly = true` in `costsize.c`).
///
/// Scales heap fetches by `1.0 - relallvisible / relpages` using the visibility map.
pub fn cost_indexonlyscan(
    table: &TableMetadata,
    index: &IndexMeta,
    index_selec: f64,
    num_index_quals: usize,
    num_filter_quals: usize,
    cfg: &CostConfig,
) -> Cost {
    let mut startup = if cfg.enable_indexonlyscan {
        0.0
    } else {
        DISABLE_COST
    };

    let (idx_startup, idx_run) = index_access_cost(table, index, index_selec, num_index_quals, cfg);
    startup += idx_startup;

    let tuples_fetched = (index_selec * table.reltuples.max(1.0)).max(1.0);
    let heap_pages = f64::from(table.relpages.max(1));
    let not_all_visible = 1.0 - table.all_visible_frac();

    let heap_fetches = tuples_fetched * not_all_visible;
    let heap_io_cost = if heap_fetches > 0.0 {
        mackert_lohman_pages(heap_fetches, heap_pages, cfg.effective_cache_size_pages)
            * cfg.random_page_cost
    } else {
        0.0
    };

    let cpu_cost = tuples_fetched
        * (cfg.cpu_index_tuple_cost + (num_filter_quals as f64) * cfg.cpu_operator_cost);

    Cost::new(startup, startup + idx_run + heap_io_cost + cpu_cost)
}

/// Cost of a Bitmap Heap Scan (`cost_bitmap_heap_scan` in `costsize.c`).
///
/// Builds a TID bitmap from the index (startup cost) and fetches matching heap
/// pages in physical block order, avoiding duplicate page visits.
pub fn cost_bitmap_heap_scan(
    table: &TableMetadata,
    index: &IndexMeta,
    index_selec: f64,
    num_index_quals: usize,
    num_filter_quals: usize,
    cfg: &CostConfig,
) -> Cost {
    let mut startup = if cfg.enable_bitmapscan {
        0.0
    } else {
        DISABLE_COST
    };

    let (idx_startup, idx_run) = index_access_cost(table, index, index_selec, num_index_quals, cfg);
    // Entire bitmap index scan finishes during startup.
    startup += idx_startup + idx_run;

    let tuples_fetched = (index_selec * table.reltuples.max(1.0)).max(1.0);
    let heap_pages = f64::from(table.relpages.max(1));

    // Yao/Mackert-Lohman distinct heap pages touched (in physical block order!).
    let pages_fetched =
        mackert_lohman_pages(tuples_fetched, heap_pages, cfg.effective_cache_size_pages)
            .min(heap_pages);

    // PostgreSQL interpolates cost_per_page between random_page_cost and seq_page_cost
    // as pages_fetched approaches heap_pages.
    let cost_per_page = if pages_fetched >= 2.0 {
        let ratio = (pages_fetched / heap_pages).clamp(0.0, 1.0);
        cfg.random_page_cost - ratio * (cfg.random_page_cost - cfg.seq_page_cost)
    } else {
        cfg.random_page_cost
    };

    let heap_io_cost = pages_fetched * cost_per_page;
    let cpu_cost = tuples_fetched
        * (cfg.cpu_tuple_cost
            + ((num_index_quals + num_filter_quals) as f64) * cfg.cpu_operator_cost);

    Cost::new(startup, startup + heap_io_cost + cpu_cost)
}

/// Cost of a BRIN scan (`brincostestimate` + sequential scan of matching ranges).
pub fn cost_brin_scan(
    table: &TableMetadata,
    index: &IndexMeta,
    index_selec: f64,
    num_quals: usize,
    correlation: f64,
    cfg: &CostConfig,
) -> Cost {
    let startup = if cfg.enable_bitmapscan {
        f64::from(index.num_pages.max(1)) * cfg.seq_page_cost
    } else {
        DISABLE_COST
    };

    // BRIN skips blocks only when the column is correlated with physical order.
    let effective_range_frac = if correlation.abs() > 0.5 {
        (index_selec + (1.0 - correlation.abs()) * 0.25).clamp(index_selec, 1.0)
    } else {
        1.0
    };
    let pages_scanned = (f64::from(table.relpages.max(1)) * effective_range_frac).max(1.0);
    let tuples_scanned = (table.reltuples.max(1.0) * effective_range_frac).max(1.0);
    let run_cost = pages_scanned * cfg.seq_page_cost
        + tuples_scanned * (cfg.cpu_tuple_cost + (num_quals as f64) * cfg.cpu_operator_cost);
    Cost::new(startup, startup + run_cost)
}

/// Cost of an explicit Sort (`cost_sort` in `costsize.c`).
///
/// Accounts for in-memory quicksort (`N log2 N`), external K-way merge sort
/// when `tuples * width > work_mem`, and bounded Top-N heapsort when `limit`
/// is present.
pub fn cost_sort(
    input_cost: Cost,
    tuples: f64,
    width: usize,
    limit: Option<f64>,
    cfg: &CostConfig,
) -> Cost {
    let mut startup = input_cost.total + if cfg.enable_sort { 0.0 } else { DISABLE_COST };
    let n = tuples.max(2.0);
    let comparison_cost = 2.0 * cfg.cpu_operator_cost;

    let sort_bytes = n * (width.max(8) as f64 + 24.0);
    let work_mem = cfg.work_mem_bytes();

    if let Some(lim) = limit {
        let k = lim.clamp(1.0, n);
        if k * (width.max(8) as f64 + 24.0) <= work_mem && k < n * 0.5 {
            // Top-N bounded heapsort: O(N log2 K)
            startup += comparison_cost * n * (k.max(2.0)).log2();
            let run = cfg.cpu_operator_cost * k;
            return Cost::new(startup, startup + run);
        }
    }

    if sort_bytes <= work_mem {
        // In-memory quicksort: O(N log2 N)
        startup += comparison_cost * n * n.log2();
    } else {
        // External merge sort (`cost_sort` disk spill formula)
        let npages = (sort_bytes / BLCKSZ).ceil().max(1.0);
        let run_pages = (work_mem / BLCKSZ).max(1.0);
        let merge_order = (run_pages / 2.0).max(2.0);
        let n_runs = (npages / run_pages).max(2.0);
        let log_runs = (n_runs.ln() / merge_order.ln()).ceil().max(1.0);
        let disk_cost =
            2.0 * npages * log_runs * (cfg.seq_page_cost * 0.75 + cfg.random_page_cost * 0.25);
        startup += comparison_cost * n * n.log2() + disk_cost;
    }

    let run = cfg.cpu_operator_cost * n;
    Cost::new(startup, startup + run)
}

/// Cost of a Nested Loop Join (`initial_cost_nestloop` + `final_cost_nestloop`).
pub fn cost_nestloop(
    outer_cost: Cost,
    outer_rows: f64,
    inner_cost: Cost,
    inner_rows: f64,
    num_join_quals: usize,
    cfg: &CostConfig,
) -> Cost {
    let startup = outer_cost.startup
        + inner_cost.startup
        + if cfg.enable_nestloop {
            0.0
        } else {
            DISABLE_COST
        };

    let outer_n = outer_rows.max(1.0);
    let rescan_cost = inner_cost.total;
    let total_inner = outer_n * rescan_cost;
    let cpu_cost = outer_n
        * inner_rows.max(1.0)
        * (cfg.cpu_tuple_cost + (num_join_quals as f64) * cfg.cpu_operator_cost);

    Cost::new(startup, outer_cost.total + total_inner + cpu_cost)
}

/// Cost of a Hash Join (`initial_cost_hashjoin` + `final_cost_hashjoin`).
///
/// Accounts for building the inner hash table during startup, probing with the
/// outer relation, and multi-batch disk spilling when the inner hash table
/// exceeds `work_mem`.
pub fn cost_hashjoin(
    outer_cost: Cost,
    outer_rows: f64,
    outer_width: usize,
    inner_cost: Cost,
    inner_rows: f64,
    inner_width: usize,
    num_hash_clauses: usize,
    cfg: &CostConfig,
) -> Cost {
    let inner_n = inner_rows.max(1.0);
    let outer_n = outer_rows.max(1.0);

    let hash_build_cpu =
        (cfg.cpu_operator_cost * (num_hash_clauses.max(1) as f64) + cfg.cpu_tuple_cost) * inner_n;

    // Check if inner hash table spills to multiple batches (> work_mem).
    let inner_bytes = inner_n * (inner_width.max(8) as f64 + 32.0);
    let work_mem = cfg.work_mem_bytes();
    let (spill_startup, spill_run) = if inner_bytes > work_mem {
        let inner_pages = (inner_bytes / BLCKSZ).ceil();
        let outer_pages = (outer_n * (outer_width.max(8) as f64 + 24.0) / BLCKSZ).ceil();
        // Write + read temp batch files for both sides.
        let batch_io = 2.0 * (inner_pages + outer_pages) * cfg.seq_page_cost;
        (inner_pages * cfg.seq_page_cost, batch_io)
    } else {
        (0.0, 0.0)
    };

    let startup = outer_cost.startup
        + inner_cost.total
        + hash_build_cpu
        + spill_startup
        + if cfg.enable_hashjoin {
            0.0
        } else {
            DISABLE_COST
        };

    let probe_cpu =
        (cfg.cpu_operator_cost * (num_hash_clauses.max(1) as f64) + cfg.cpu_tuple_cost) * outer_n;
    let run = (outer_cost.total - outer_cost.startup) + probe_cpu + spill_run;

    Cost::new(startup, startup + run)
}

/// Cost of a Merge Join (`initial_cost_mergejoin` + `final_cost_mergejoin`),
/// given already-sorted outer and inner costs.
pub fn cost_mergejoin(
    outer_cost: Cost,
    outer_rows: f64,
    inner_cost: Cost,
    inner_rows: f64,
    output_rows: f64,
    num_merge_clauses: usize,
    cfg: &CostConfig,
) -> Cost {
    let startup = outer_cost.startup
        + inner_cost.startup
        + if cfg.enable_mergejoin {
            0.0
        } else {
            DISABLE_COST
        };

    let merge_cpu =
        cfg.cpu_operator_cost * (num_merge_clauses.max(1) as f64) * (outer_rows + inner_rows)
            + cfg.cpu_tuple_cost * output_rows.max(1.0);

    let run = (outer_cost.total - outer_cost.startup)
        + (inner_cost.total - inner_cost.startup)
        + merge_cpu;

    Cost::new(startup, startup + run)
}

/// Cost of a `HashAggregate` (`cost_agg` with `AGG_HASHED` in `costsize.c`).
pub fn cost_hashagg(
    input_cost: Cost,
    input_rows: f64,
    num_groups: f64,
    group_width: usize,
    num_aggs: usize,
    cfg: &CostConfig,
) -> Cost {
    let mut startup = input_cost.total
        + if cfg.enable_hashagg {
            0.0
        } else {
            DISABLE_COST
        };
    let n = input_rows.max(1.0);
    let g = num_groups.max(1.0);

    // Hash + transition function per input tuple.
    startup += n * (cfg.cpu_operator_cost * (1 + num_aggs) as f64);

    // PG 13+ HashAgg disk spill penalty when hash table exceeds work_mem.
    let hash_bytes = g * (group_width.max(8) as f64 + 64.0);
    if hash_bytes > cfg.work_mem_bytes() {
        let spill_pages = (hash_bytes / BLCKSZ).ceil();
        startup += 2.0 * spill_pages * cfg.seq_page_cost;
    }

    let run = g * cfg.cpu_tuple_cost;
    Cost::new(startup, startup + run)
}

/// Cost of a `GroupAggregate` / Plain Aggregate (`cost_agg` with `AGG_SORTED` / `AGG_PLAIN`).
pub fn cost_groupagg(
    input_cost: Cost,
    input_rows: f64,
    num_groups: f64,
    num_aggs: usize,
    cfg: &CostConfig,
) -> Cost {
    let startup = input_cost.startup;
    let n = input_rows.max(1.0);
    let g = num_groups.max(1.0);
    let run = (input_cost.total - input_cost.startup)
        + n * cfg.cpu_operator_cost * (1 + num_aggs) as f64
        + g * cfg.cpu_tuple_cost;
    Cost::new(startup, startup + run)
}

/// Cost of a `LIMIT` / `OFFSET` node (`cost_limit` in `costsize.c`).
pub fn cost_limit(input_cost: Cost, input_rows: f64, limit: u64, offset: u64) -> Cost {
    let needed = (limit.saturating_add(offset)) as f64;
    if input_rows <= 0.0 || needed >= input_rows {
        return input_cost;
    }
    let frac = (needed / input_rows).clamp(0.0, 1.0);
    let total = input_cost.fractional(frac);
    Cost::new(input_cost.startup, total)
}

/// Index access cost (tree descent + leaf pages + index tuple CPU) mirroring
/// PostgreSQL's `btcostestimate` / `hashcostestimate`.
fn index_access_cost(
    table: &TableMetadata,
    index: &IndexMeta,
    index_selec: f64,
    num_index_quals: usize,
    cfg: &CostConfig,
) -> (f64, f64) {
    let index_tuples = table.reltuples.max(1.0);
    let index_pages = f64::from(index.num_pages.max(1));

    match index.access_method {
        IndexAccessMethod::BTree => {
            // Tree descent cost: height * random_page_cost + log2(N) * cpu_operator_cost.
            let descent_cpu = index_tuples.max(2.0).log2() * cfg.cpu_operator_cost;
            let descent_io = f64::from(index.tree_height.min(1)) * cfg.random_page_cost * 0.1;
            let startup = descent_cpu + descent_io;

            let leaf_pages = (index_selec * index_pages).ceil().max(1.0);
            let matched_entries = (index_selec * index_tuples).max(1.0);
            let run = leaf_pages * cfg.random_page_cost
                + matched_entries
                    * (cfg.cpu_index_tuple_cost + (num_index_quals as f64) * cfg.cpu_operator_cost);
            (startup, run)
        }
        IndexAccessMethod::Hash => {
            // Hash bucket lookup: ~1 page probe + matching entries.
            let startup = cfg.cpu_operator_cost;
            let bucket_pages = (index_selec * index_pages).ceil().max(1.0);
            let matched_entries = (index_selec * index_tuples).max(1.0);
            let run =
                bucket_pages * cfg.random_page_cost + matched_entries * cfg.cpu_index_tuple_cost;
            (startup, run)
        }
        IndexAccessMethod::Brin => {
            let startup = index_pages * cfg.seq_page_cost;
            (startup, 0.0)
        }
    }
}

/// Mackert–Lohman / Yao approximation for distinct heap pages fetched when
/// randomly accessing `tuples_fetched` rows out of `total_pages` pages,
/// mirroring PostgreSQL's `index_pages_fetched` (`costsize.c`).
pub fn mackert_lohman_pages(
    tuples_fetched: f64,
    total_pages: f64,
    effective_cache_pages: f64,
) -> f64 {
    if total_pages <= 1.0 || tuples_fetched <= 1.0 {
        return tuples_fetched.clamp(1.0, total_pages.max(1.0));
    }
    // Classic Mackert & Lohman formula used in PostgreSQL `index_pages_fetched`:
    //   pages = (2 * T * B) / (2 * T + B) when cache >= B, else adjusted for B/cache.
    let b = effective_cache_pages.max(1.0);
    let pages = if total_pages <= b {
        (2.0 * total_pages * tuples_fetched) / (2.0 * total_pages + tuples_fetched)
    } else {
        let ratio = total_pages / b;
        ((2.0 * total_pages * tuples_fetched) / (2.0 * total_pages + tuples_fetched))
            * ratio.min(2.0)
    };
    pages.clamp(1.0, tuples_fetched.min(total_pages))
}
