//! PostgreSQL-style Heap Sequential Scan (`src/backend/access/heap/heapam.c`,
//! `nodeSeqscan.c`).
//!
//! Scans all live tuples of a [`HeapRelation`] page-by-page through
//! [`BufferPoolManager`]:
//! - Supports optional `BAS_BULKREAD` [`BufferAccessStrategy`] ring buffers so
//!   large table scans do not evict hot pages from the shared buffer pool.
//! - Supports PostgreSQL's synchronized sequential scans (`syncscan.c` via
//!   [`SyncSeqScan`]), starting from another concurrent scan's reported block
//!   and wrapping around `0..nblocks`.
//! - Pins one heap page at a time, extracts its live tuples, and immediately
//!   unpins the buffer frame so no pins are held across `next_tuple()` calls.

use crate::HeapRelation;
use buffer::{
    BufferAccessStrategy, BufferAccessStrategyType, BufferError, BufferPoolManager, BufferTag,
    SyncSeqScan,
};
use disk_manager::{BlockNumber, ForkNumber, ItemPointer};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// A single live heap tuple yielded by [`HeapSeqScan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapTuple {
    /// Physical tuple address (`(block, offset)`).
    pub ctid: ItemPointer,
    /// Raw serialized tuple bytes copied from the slotted heap page.
    pub data: Vec<u8>,
}

/// Execution telemetry for a [`HeapSeqScan`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SeqScanStats {
    /// Total number of heap blocks in the relation when the scan started.
    pub total_blocks: u32,
    /// Block number where the scan began (`0` for standard scans, or a shared
    /// starting block when synchronized scanning is enabled).
    pub start_block: BlockNumber,
    /// Number of heap pages read from the buffer pool so far.
    pub blocks_visited: usize,
    /// Total live tuples yielded so far.
    pub tuples_returned: usize,
}

enum BlockOrder<'a> {
    Sequential {
        next_block: BlockNumber,
        nblocks: u32,
    },
    Synchronized(SyncSeqScan<'a>),
}

impl BlockOrder<'_> {
    fn next_block(&mut self) -> Option<BlockNumber> {
        match self {
            Self::Sequential {
                next_block,
                nblocks,
            } => {
                if *next_block < *nblocks {
                    let blk = *next_block;
                    *next_block += 1;
                    Some(blk)
                } else {
                    None
                }
            }
            Self::Synchronized(sync) => sync.next(),
        }
    }
}

/// Page-at-a-time sequential heap scan backed by [`BufferPoolManager`].
pub struct HeapSeqScan<'a> {
    bpm: &'a BufferPoolManager,
    relation: HeapRelation,
    order: BlockOrder<'a>,
    page_tuples: VecDeque<HeapTuple>,
    strategy: Option<BufferAccessStrategy>,
    stats: SeqScanStats,
}

impl<'a> HeapSeqScan<'a> {
    /// Starts a standard sequential scan from block `0` through `nblocks - 1`.
    pub fn new(bpm: &'a BufferPoolManager, relation: HeapRelation) -> Result<Self, BufferError> {
        let nblocks = bpm
            .disk_manager()
            .nblocks(relation.locator, ForkNumber::Main)?;
        Ok(Self {
            bpm,
            relation,
            order: BlockOrder::Sequential {
                next_block: 0,
                nblocks,
            },
            page_tuples: VecDeque::new(),
            strategy: None,
            stats: SeqScanStats {
                total_blocks: nblocks,
                start_block: 0,
                blocks_visited: 0,
                tuples_returned: 0,
            },
        })
    }

    /// Starts a synchronized sequential scan (`syncscan.c`), beginning at the
    /// shared cursor in [`BufferPoolManager::sync_scan`] and wrapping around
    /// `0..nblocks`.
    pub fn synchronized(
        bpm: &'a BufferPoolManager,
        relation: HeapRelation,
    ) -> Result<Self, BufferError> {
        let nblocks = bpm
            .disk_manager()
            .nblocks(relation.locator, ForkNumber::Main)?;
        let sync = bpm.start_sync_scan(relation.locator, ForkNumber::Main)?;
        let start_block = sync.start_block();
        Ok(Self {
            bpm,
            relation,
            order: BlockOrder::Synchronized(sync),
            page_tuples: VecDeque::new(),
            strategy: None,
            stats: SeqScanStats {
                total_blocks: nblocks,
                start_block,
                blocks_visited: 0,
                tuples_returned: 0,
            },
        })
    }

    /// Attaches a PostgreSQL `BAS_BULKREAD` ring buffer strategy to avoid
    /// polluting the shared buffer pool during full-table scans.
    #[must_use]
    pub fn with_bulkread_strategy(mut self) -> Self {
        self.strategy =
            BufferAccessStrategy::new(BufferAccessStrategyType::BulkRead, self.bpm.capacity());
        self
    }

    /// Attaches an explicit [`BufferAccessStrategy`] ring buffer.
    #[must_use]
    pub fn with_strategy(mut self, strategy: BufferAccessStrategy) -> Self {
        self.strategy = Some(strategy);
        self
    }

    /// Pulls the next live [`HeapTuple`] from the relation, or `Ok(None)` at EOF.
    pub fn next_tuple(&mut self) -> Result<Option<HeapTuple>, BufferError> {
        loop {
            if let Some(tuple) = self.page_tuples.pop_front() {
                self.stats.tuples_returned += 1;
                return Ok(Some(tuple));
            }
            if !self.load_next_page()? {
                return Ok(None);
            }
        }
    }

    /// Returns execution statistics accumulated so far.
    pub fn stats(&self) -> SeqScanStats {
        self.stats
    }

    fn load_next_page(&mut self) -> Result<bool, BufferError> {
        let Some(blockno) = self.order.next_block() else {
            return Ok(false);
        };

        let tag = BufferTag::new(self.relation.locator, ForkNumber::Main, blockno);
        let buf_id = self
            .bpm
            .read_buffer_with_strategy(tag, self.strategy.as_mut())?;

        {
            let guard = self.bpm.blocks().read(buf_id);
            self.stats.blocks_visited += 1;
            for (offset, bytes) in guard.items() {
                self.page_tuples.push_back(HeapTuple {
                    ctid: ItemPointer {
                        block: blockno,
                        offset,
                    },
                    data: bytes.to_vec(),
                });
            }
        }

        self.bpm.unpin_buffer(buf_id, false)?;
        Ok(true)
    }
}

/// Shared lock-free block allocator for PostgreSQL-style Parallel Seq Scan
/// (`table_block_parallelscan_nextpage` in `src/backend/access/table/tableam.c`).
///
/// Multiple worker threads call [`claim_next_chunk`](Self::claim_next_chunk)
/// concurrently to claim disjoint `[start, end)` ranges of heap blocks without
/// any mutex contention.
pub struct ParallelSeqScanState {
    relation: HeapRelation,
    nblocks: u32,
    chunk_size: u32,
    next_block: AtomicU32,
    blocks_claimed: AtomicUsize,
}

impl ParallelSeqScanState {
    /// Creates a new shared parallel scan state over `relation` (`0..nblocks`),
    /// handing out chunks of `chunk_size` contiguous blocks at a time.
    pub fn new(relation: HeapRelation, nblocks: u32, chunk_size: u32) -> Self {
        Self {
            relation,
            nblocks,
            chunk_size: chunk_size.max(1),
            next_block: AtomicU32::new(0),
            blocks_claimed: AtomicUsize::new(0),
        }
    }

    /// Returns the target [`HeapRelation`].
    pub fn relation(&self) -> HeapRelation {
        self.relation
    }

    /// Returns the total number of blocks in the relation.
    pub fn total_blocks(&self) -> u32 {
        self.nblocks
    }

    /// Atomically claims the next `[start, end)` range of heap blocks, or
    /// returns `None` once all blocks have been claimed.
    pub fn claim_next_chunk(&self) -> Option<(BlockNumber, BlockNumber)> {
        let start = self
            .next_block
            .fetch_add(self.chunk_size, Ordering::Relaxed);
        if start >= self.nblocks {
            return None;
        }
        let end = start.saturating_add(self.chunk_size).min(self.nblocks);
        self.blocks_claimed
            .fetch_add((end - start) as usize, Ordering::Relaxed);
        Some((start, end))
    }

    /// Returns the total number of blocks claimed across all workers so far.
    pub fn blocks_claimed(&self) -> usize {
        self.blocks_claimed.load(Ordering::Relaxed)
    }
}
