//! PostgreSQL `Path`, `RestrictInfo`, and `RelOptInfo` structures
//! (`src/include/nodes/pathnodes.h`, `src/backend/optimizer/util/pathnode.c`).

use crate::analyzer::{BoundExpr, JoinKind, Relids, RteIndex, SortSpec, Var};
use crate::cost::Cost;
use crate::optimizer::equivclass::{pathkeys_contained_in, EquivalenceClassSet, PathKey};
use catalog::{IndexAccessMethod, Oid};

/// PostgreSQL's 1% cost fuzziness factor (`STD_FUZZ_FACTOR = 1.01` in `pathnode.c`).
pub const STD_FUZZ_FACTOR: f64 = 1.01;

/// A single conjunctive predicate wrapped with planner metadata
/// (`RestrictInfo` in `pathnodes.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct RestrictInfo {
    /// The underlying boolean predicate expression.
    pub clause: BoundExpr,
    /// Base relations referenced by this clause.
    pub required_relids: Relids,
    /// `true` if this is a `Var1 = Var2` equijoin predicate across two relations.
    pub is_equijoin: bool,
    /// Left `Var` when `is_equijoin` is `true`.
    pub left_var: Option<Var>,
    /// Right `Var` when `is_equijoin` is `true`.
    pub right_var: Option<Var>,
}

/// Candidate physical execution path evaluated during cost-based optimization
/// (`Path` in `pathnodes.h`).
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    /// Estimated `(startup_cost, total_cost)`.
    pub cost: Cost,
    /// Estimated output row count (`rows`).
    pub rows: f64,
    /// Estimated average output tuple width in bytes (`width`).
    pub width: usize,
    /// Pruned columns emitted by this path (`pathtarget` / projection pushdown).
    pub output_cols: Vec<Var>,
    /// Canonical sort order produced by this path (`pathkeys`).
    pub pathkeys: Vec<PathKey>,
    /// Concrete operator variant and children.
    pub kind: PathKind,
}

/// Concrete physical path variants mirroring PostgreSQL's `Path` subclasses.
#[derive(Debug, Clone, PartialEq)]
pub enum PathKind {
    /// Sequential heap scan (`SeqScan`).
    SeqScan {
        /// 1-based RTE index.
        varno: RteIndex,
        /// Relation OID.
        relid: Oid,
        /// Table name.
        table_name: String,
        /// Query alias.
        alias: String,
        /// Filter predicates evaluated per tuple.
        filter: Vec<BoundExpr>,
    },
    /// Index scan fetching heap tuples (`IndexPath`).
    IndexScan {
        /// 1-based RTE index.
        varno: RteIndex,
        /// Relation OID.
        relid: Oid,
        /// Table name.
        table_name: String,
        /// Query alias.
        alias: String,
        /// Index OID.
        index_oid: Oid,
        /// Index name.
        index_name: String,
        /// Index access method.
        access_method: IndexAccessMethod,
        /// Scan direction (`true` for backward B-tree scan satisfying `DESC`).
        backward: bool,
        /// Predicates matched against the index key.
        index_conds: Vec<BoundExpr>,
        /// Residual heap filter predicates.
        filter: Vec<BoundExpr>,
    },
    /// Index-Only Scan avoiding heap fetches on all-visible pages (`IndexOnlyScan`).
    IndexOnlyScan {
        /// 1-based RTE index.
        varno: RteIndex,
        /// Relation OID.
        relid: Oid,
        /// Table name.
        table_name: String,
        /// Query alias.
        alias: String,
        /// Index OID.
        index_oid: Oid,
        /// Index name.
        index_name: String,
        /// Scan direction (`true` for backward B-tree scan).
        backward: bool,
        /// Index key predicates.
        index_conds: Vec<BoundExpr>,
        /// Residual filter predicates (only referencing indexed columns).
        filter: Vec<BoundExpr>,
    },
    /// Bitmap Heap Scan + Bitmap Index Scan (`BitmapHeapPath`).
    BitmapHeapScan {
        /// 1-based RTE index.
        varno: RteIndex,
        /// Relation OID.
        relid: Oid,
        /// Table name.
        table_name: String,
        /// Query alias.
        alias: String,
        /// Index OID.
        index_oid: Oid,
        /// Index name.
        index_name: String,
        /// Index key predicates.
        index_conds: Vec<BoundExpr>,
        /// Residual heap filter predicates.
        filter: Vec<BoundExpr>,
    },
    /// BRIN Block Range Index scan (`BrinScan`).
    BrinScan {
        /// 1-based RTE index.
        varno: RteIndex,
        /// Relation OID.
        relid: Oid,
        /// Table name.
        table_name: String,
        /// Query alias.
        alias: String,
        /// Index OID.
        index_oid: Oid,
        /// Index name.
        index_name: String,
        /// Index key predicates.
        index_conds: Vec<BoundExpr>,
        /// Residual filter predicates.
        filter: Vec<BoundExpr>,
    },
    /// Nested Loop Join (`NestPath`), optionally parameterized over an inner index.
    NestLoop {
        /// Join type.
        join_type: JoinKind,
        /// Outer (left) child path.
        outer: Box<Path>,
        /// Inner (right) child path.
        inner: Box<Path>,
        /// Join filter predicates.
        join_quals: Vec<BoundExpr>,
        /// If `Some(index_name)`, inner is probed via Index Nested Loop.
        inner_index_name: Option<String>,
    },
    /// Hybrid Hash Join (`HashPath`).
    HashJoin {
        /// Join type.
        join_type: JoinKind,
        /// Probe (outer) child path.
        outer: Box<Path>,
        /// Build (inner) child path.
        inner: Box<Path>,
        /// Hash equijoin clauses (`Hash Cond`).
        hash_clauses: Vec<BoundExpr>,
        /// Non-equi join filter predicates.
        extra_quals: Vec<BoundExpr>,
    },
    /// Sort-Merge Join (`MergePath`).
    MergeJoin {
        /// Join type.
        join_type: JoinKind,
        /// Sorted outer child path.
        outer: Box<Path>,
        /// Sorted inner child path.
        inner: Box<Path>,
        /// Merge equijoin clauses (`Merge Cond`).
        merge_clauses: Vec<BoundExpr>,
        /// Non-equi join filter predicates.
        extra_quals: Vec<BoundExpr>,
    },
    /// Explicit Sort (`SortPath`).
    Sort {
        /// Input path.
        input: Box<Path>,
        /// Sort key specifications.
        sort_keys: Vec<SortSpec>,
    },
    /// Hash Aggregation (`AggPath` with `AGG_HASHED`).
    HashAgg {
        /// Input path.
        input: Box<Path>,
        /// `GROUP BY` keys.
        group_by: Vec<BoundExpr>,
        /// Optional `HAVING` filter.
        having: Option<BoundExpr>,
    },
    /// Sorted / Plain Group Aggregation (`AggPath` with `AGG_SORTED` / `AGG_PLAIN`).
    GroupAgg {
        /// Input path (already sorted by `group_by`, or arbitrary for plain agg).
        input: Box<Path>,
        /// `GROUP BY` keys.
        group_by: Vec<BoundExpr>,
        /// Optional `HAVING` filter.
        having: Option<BoundExpr>,
    },
    /// Streaming `Unique` deduplication over sorted input (`UniquePath`).
    Unique {
        /// Sorted input path.
        input: Box<Path>,
    },
    /// `LIMIT` / `OFFSET` (`LimitPath`).
    Limit {
        /// Input path.
        input: Box<Path>,
        /// Optional row limit.
        limit: Option<u64>,
        /// Optional row offset.
        offset: Option<u64>,
    },
}

/// Optimization state for a single base relation or join relation subset
/// (`RelOptInfo` in `pathnodes.h`).
#[derive(Debug, Clone)]
pub struct RelOptInfo {
    /// Bitset of base relations covered by this `RelOptInfo`.
    pub relids: Relids,
    /// Estimated output row count.
    pub rows: f64,
    /// Estimated average output tuple width in bytes (sum of `reltarget` widths).
    pub width: usize,
    /// Minimal projected columns needed from this relation (`reltarget` in PostgreSQL).
    pub reltarget: Vec<Var>,
    /// Single-relation restriction clauses (`baserestrictinfo`).
    pub baserestrictinfo: Vec<RestrictInfo>,
    /// Non-dominated candidate physical [`Path`]s retained by [`Self::add_path`].
    pub pathlist: Vec<Path>,
}

impl RelOptInfo {
    /// Creates a new [`RelOptInfo`] with an empty `pathlist`.
    pub fn new(relids: Relids, rows: f64, width: usize, reltarget: Vec<Var>) -> Self {
        Self {
            relids,
            rows: rows.max(1.0),
            width,
            reltarget,
            baserestrictinfo: Vec::new(),
            pathlist: Vec::new(),
        }
    }

    /// Inserts `new_path` into `self.pathlist` while pruning dominated paths,
    /// mirroring PostgreSQL's `add_path` (`src/backend/optimizer/util/pathnode.c`).
    ///
    /// A path `a` dominates path `b` iff:
    /// - `a.cost.total <= b.cost.total * STD_FUZZ_FACTOR`
    /// - `a.cost.startup <= b.cost.startup * STD_FUZZ_FACTOR`
    /// - `a.pathkeys` satisfies `b.pathkeys` (`pathkeys_contained_in`)
    pub fn add_path(&mut self, new_path: Path, ecs: &EquivalenceClassSet) {
        // Check if any existing path already dominates `new_path`.
        for existing in &self.pathlist {
            if dominates(existing, &new_path, ecs) {
                return;
            }
        }
        // Remove existing paths dominated by `new_path`.
        self.pathlist
            .retain(|existing| !dominates(&new_path, existing, ecs));
        self.pathlist.push(new_path);
    }

    /// Returns the path with the lowest `total_cost` (`cheapest_total_path`).
    pub fn cheapest_total_path(&self) -> Option<&Path> {
        self.pathlist
            .iter()
            .min_by(|a, b| a.cost.total.total_cmp(&b.cost.total))
    }

    /// Returns the path with the lowest `startup_cost` (`cheapest_startup_path`).
    pub fn cheapest_startup_path(&self) -> Option<&Path> {
        self.pathlist
            .iter()
            .min_by(|a, b| a.cost.startup.total_cmp(&b.cost.startup))
    }

    /// Returns the path with the lowest fractional cost for retrieving
    /// `fraction` (`0.0..=1.0`) of rows (`get_cheapest_fractional_path`).
    pub fn cheapest_fractional_path(&self, fraction: f64) -> Option<&Path> {
        self.pathlist.iter().min_by(|a, b| {
            a.cost
                .fractional(fraction)
                .total_cmp(&b.cost.fractional(fraction))
        })
    }
}

/// Returns `true` if `a` dominates `b` on total cost, startup cost, and pathkeys.
fn dominates(a: &Path, b: &Path, ecs: &EquivalenceClassSet) -> bool {
    let total_ok = a.cost.total <= b.cost.total * STD_FUZZ_FACTOR;
    let startup_ok = a.cost.startup <= b.cost.startup * STD_FUZZ_FACTOR;
    if !total_ok || !startup_ok {
        return false;
    }
    let keys_ok = pathkeys_contained_in(&b.pathkeys, &a.pathkeys, ecs);
    if !keys_ok {
        return false;
    }
    // Strictly better on at least one dimension (or equal pathkeys & cheaper total).
    let strictly_better_cost = a.cost.total < b.cost.total || a.cost.startup < b.cost.startup;
    let strictly_better_keys = a.pathkeys.len() > b.pathkeys.len();
    let equal_everything = (a.cost.total - b.cost.total).abs() <= f64::EPSILON
        && (a.cost.startup - b.cost.startup).abs() <= f64::EPSILON
        && a.pathkeys == b.pathkeys;
    strictly_better_cost || strictly_better_keys || equal_everything
}
