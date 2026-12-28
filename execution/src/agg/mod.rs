//! PostgreSQL-style Aggregation subsystem (`src/backend/executor/nodeAgg.c`).
//!
//! - [`function`] — [`AggValue`], [`AggFunc`] (`COUNT(*)`, `COUNT`,
//!   `COUNT(DISTINCT)`, `SUM`, `AVG`, `MIN`, `MAX`), [`AggSpec`], [`AggState`],
//!   and [`GroupRow`].
//! - [`node_agg`] — [`AggNode`] supporting all four PostgreSQL [`AggStrategy`]
//!   modes: `Plain` (`AGG_PLAIN`), `Sorted` (`GroupAggregate` over presorted
//!   streams or [`crate::sort::Tuplesort`]), `Hashed` (`HashAggregate` over
//!   [`access::hash::SimpleHash`] with PG 13+ partitioned disk spilling), and
//!   `Mixed` (`GROUPING SETS` / `ROLLUP`).

pub mod function;
pub mod node_agg;

pub use function::{
    decode_row, encode_row, normalize_group_keys, read_row, write_row, AggFunc, AggSpec, AggState,
    AggValue, GroupRow,
};
pub use node_agg::{AggNode, AggStats, AggStrategy, HASHAGG_SPILL_PARTITIONS};
