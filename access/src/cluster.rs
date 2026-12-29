//! PostgreSQL-style physical table clustering (`CLUSTER table USING index`,
//! `src/backend/commands/cluster.c`).
//!
//! Rewrites a [`HeapRelation`] into a new physical relation whose tuples are
//! packed in ascending [`BTreeIndex`] key order. Physically clustering a table
//! turns random index lookups into sequential I/O and maximizes data skipping
//! for [`crate::BrinIndex`] zone maps.

use crate::{BTreeError, BTreeIndex, HeapRelation, TableAccessMethod};
use buffer::BufferError;
use disk_manager::{ForkNumber, Page, RelFileLocator};

/// Execution telemetry returned by [`TableAccessMethod::cluster_by_btree`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ClusterStats {
    /// Total live tuples copied into the clustered target relation.
    pub tuples_copied: usize,
    /// Total heap pages written to the clustered target relation.
    pub pages_written: u32,
}

/// Rewrites all live tuples of `source` in ascending `index` order into a
/// freshly created heap relation at `target_locator`.
pub fn cluster_heap_by_btree(
    access: &TableAccessMethod<'_>,
    source: HeapRelation,
    index: &BTreeIndex<'_>,
    target_locator: RelFileLocator,
) -> Result<(HeapRelation, ClusterStats), BTreeError> {
    let bpm = access.buffer_pool();
    let dm = bpm.disk_manager();
    if !dm.exists(target_locator, ForkNumber::Main) {
        dm.create_relation(target_locator, ForkNumber::Main)
            .map_err(BufferError::Io)?;
    }

    let entries = index.range_scan(None, None)?;
    let mut current_page = Page::new();
    let mut page_has_tuples = false;
    let mut stats = ClusterStats::default();

    for (_, ctid) in entries {
        let Some(tuple_bytes) = access.fetch_tuple(source, ctid)? else {
            continue;
        };

        if current_page.add_item(&tuple_bytes).is_err() {
            // Current page is full: flush it to disk via BufferPoolManager.
            let (_, buf_id) =
                bpm.extend_relation(target_locator, ForkNumber::Main, current_page, None)?;
            bpm.unpin_buffer(buf_id, true)?;
            stats.pages_written += 1;

            current_page = Page::new();
            current_page
                .add_item(&tuple_bytes)
                .map_err(|_| BTreeError::CorruptPage(stats.pages_written))?;
        }
        page_has_tuples = true;
        stats.tuples_copied += 1;
    }

    if page_has_tuples {
        let (_, buf_id) =
            bpm.extend_relation(target_locator, ForkNumber::Main, current_page, None)?;
        bpm.unpin_buffer(buf_id, true)?;
        stats.pages_written += 1;
    }

    bpm.flush_all()?;
    Ok((
        HeapRelation {
            locator: target_locator,
        },
        stats,
    ))
}
