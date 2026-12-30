//! PostgreSQL-style Volcano / Iterator / Pipeline execution model
//! (`src/backend/executor/execProcnode.c`, `execMain.c`).
//!
//! Every physical plan operator implements the [`Operator`] trait with four
//! lifecycle methods matching PostgreSQL's executor interface:
//! - [`Operator::open`] (`ExecInitNode`) — initializes operator state and opens
//!   child operators.
//! - [`Operator::next`] (`ExecProcNode`) — pulls and returns the next [`Tuple`],
//!   or `Ok(None)` as the EOF marker when no more tuples remain.
//! - [`Operator::close`] (`ExecEndNode`) — releases resources (buffers, hash
//!   tables, temporary spill files) and closes child operators.
//! - [`Operator::rescan`] (`ExecReScan`) — resets the operator to the beginning
//!   of its stream so a parent (such as [`NestLoopOperator`]) can re-iterate it.
//!
//! # Pull-Based Pipelining
//! Streaming operators ([`ValuesScan`], [`BitmapHeapScanOperator`], [`Filter`],
//! [`Project`], [`Limit`], [`NestLoopOperator`], [`IndexNestLoopOperator`])
//! pull tuples on demand one at a time without materializing intermediate
//! results, enabling early termination under [`Limit`]. Pipeline-breaking
//! operators ([`SortOperator`], [`AggOperator`], [`HashJoinOperator`],
//! [`MergeJoinOperator`], [`Materialize`]) buffer or spill to disk only as
//! required by their algorithm and still stream their output tuple-at-a-time.

pub mod adapters;
pub mod parallel;
pub mod pipeline;
pub mod scans;

pub use adapters::{
    AggOperator, HashJoinOperator, IndexNestLoopOperator, MergeJoinOperator, NestLoopOperator,
    SortKeySpec, SortOperator,
};
pub use parallel::{
    GatherMergeOperator, ParallelAggOperator, ParallelAggStats, ParallelHashJoinOperator,
    ParallelHashJoinStats,
};
pub use pipeline::{BitmapHeapScanOperator, Filter, Limit, Materialize, Project, ValuesScan};
pub use scans::{
    BrinScanOperator, IndexOnlyScanOperator, IndexScanOperator, IndexScanStats,
    ParallelSeqScanOperator, ParallelSeqScanStats, SeqScanOperator,
};

use crate::agg::AggValue;
use std::io;

/// A single runtime tuple flowing between Volcano [`Operator`]s.
pub type Tuple = Vec<AggValue>;

/// Type-erased heap-allocated [`Operator`] that may borrow storage handles
/// (such as [`access::TableAccessMethod`] or [`access::TIDBitmap`]) for `'a`.
pub type BoxedOperator<'a> = Box<dyn Operator + 'a>;

/// Volcano / Iterator Model operator interface (`PlanState` in PostgreSQL).
///
/// Mirrors PostgreSQL's `ExecInitNode` ([`open`](Self::open)),
/// `ExecProcNode` ([`next`](Self::next)), `ExecEndNode` ([`close`](Self::close)),
/// and `ExecReScan` ([`rescan`](Self::rescan)).
pub trait Operator {
    /// Initializes operator state and opens any child operators (`ExecInitNode`).
    fn open(&mut self) -> io::Result<()>;

    /// Pulls the next tuple from this operator (`ExecProcNode`).
    ///
    /// Returns `Ok(Some(tuple))` for the next row, or `Ok(None)` as the EOF
    /// marker once the stream is exhausted.
    fn next(&mut self) -> io::Result<Option<Tuple>>;

    /// Releases operator resources and closes any child operators (`ExecEndNode`).
    ///
    /// Implementations should be idempotent so calling `close()` multiple times
    /// (e.g., on error unwind or drop) is safe.
    fn close(&mut self) -> io::Result<()>;

    /// Rewinds the operator to the beginning of its output stream (`ExecReScan`).
    ///
    /// The default implementation closes and re-opens the operator; operators
    /// that can rewind cheaply in place (such as [`ValuesScan`] and
    /// [`Materialize`]) override this to avoid re-initializing or re-scanning.
    fn rescan(&mut self) -> io::Result<()> {
        self.close()?;
        self.open()
    }

    /// Returns the human-readable operator name (for `EXPLAIN` output).
    fn name(&self) -> &'static str;
}

/// Runs a Volcano operator tree from start to finish (`ExecutorStart` ->
/// `ExecutorRun` -> `ExecutorEnd`), returning all produced tuples.
///
/// Always calls [`Operator::close`] before returning, even if `open()` or
/// `next()` returns an error.
pub fn execute_plan(root: &mut dyn Operator) -> io::Result<Vec<Tuple>> {
    if let Err(err) = root.open() {
        let _ = root.close();
        return Err(err);
    }

    let mut rows = Vec::new();
    let run_result = loop {
        match root.next() {
            Ok(Some(tuple)) => rows.push(tuple),
            Ok(None) => break Ok(()),
            Err(err) => break Err(err),
        }
    };

    let close_result = root.close();
    run_result?;
    close_result?;
    Ok(rows)
}

/// Runs a Volcano operator tree pulling at most `limit` tuples before closing.
///
/// Demonstrates lazy pull-based execution: upstream operators stop producing
/// tuples as soon as `limit` rows have been retrieved.
pub fn execute_plan_limit(root: &mut dyn Operator, limit: usize) -> io::Result<Vec<Tuple>> {
    if let Err(err) = root.open() {
        let _ = root.close();
        return Err(err);
    }

    let mut rows = Vec::with_capacity(limit.min(1024));
    let mut run_result = Ok(());
    while rows.len() < limit {
        match root.next() {
            Ok(Some(tuple)) => rows.push(tuple),
            Ok(None) => break,
            Err(err) => {
                run_result = Err(err);
                break;
            }
        }
    }

    let close_result = root.close();
    run_result?;
    close_result?;
    Ok(rows)
}

/// Drains all remaining tuples from an already-opened [`Operator`].
pub(crate) fn drain_operator(op: &mut dyn Operator) -> io::Result<Vec<Tuple>> {
    let mut rows = Vec::new();
    while let Some(tuple) = op.next()? {
        rows.push(tuple);
    }
    Ok(rows)
}
