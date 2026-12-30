//! Phase 4: PostgreSQL Cost Model & Selectivity Estimation
//! (`src/backend/optimizer/path/costsize.c`, `src/backend/utils/adt/selfuncs.c`).

pub mod model;
pub mod selectivity;

pub use model::{
    cost_bitmap_heap_scan, cost_brin_scan, cost_groupagg, cost_hashagg, cost_hashjoin,
    cost_indexonlyscan, cost_indexscan, cost_limit, cost_mergejoin, cost_nestloop, cost_seqscan,
    cost_sort, mackert_lohman_pages, Cost, CostConfig, BLCKSZ, DISABLE_COST,
};
pub use selectivity::{
    clause_selectivity, clauselist_selectivity, eqjoinsel, estimate_num_groups, DEFAULT_EQ_SEL,
    DEFAULT_INEQ_SEL, DEFAULT_JOIN_SEL, DEFAULT_RANGE_INEQ_SEL,
};
