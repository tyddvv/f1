//! Buffer pool manager (Layer 4).
//!
//! Sits directly above [`disk_manager`] and caches fixed-size 8 KiB pages in
//! memory. Mirrors PostgreSQL's `src/backend/storage/buffer/`:
//! - [`tag`] — `BufferTag` (`RelFileLocator`, `ForkNumber`, `BlockNumber`) and
//!   partitioned hashing (`BufTableHashCode` / `BufTableHashPartition`).
//! - [`table`] — partitioned `BufTable` (`buf_table.c`) mapping `BufferTag` ->
//!   `BufferId` under 128 independent partition locks.
//! - [`blocks`] — `BufferBlocks` array holding `N` fixed-size 8 KiB page frames
//!   indexed by `BufferId`.
//! - [`desc`] — `BufferDesc` per-frame metadata with packed atomic `state`
//!   (`refcount`, `usage_count`, `BM_DIRTY`, `BM_VALID`, `BM_TAG_VALID`).
//! - [`freelist`] — `StrategyControl` freelist, clock-sweep eviction, and
//!   [`BufferAccessStrategy`] ring buffers (`freelist.c`).
//! - [`syncscan`] — `SyncScanTable` and `SyncSeqScan` for synchronized
//!   sequential scan sharing (`syncscan.c`).
//! - [`prefetch`] — `AsyncIoEngine` background worker I/O and `ReadStream`
//!   lookahead prefetching (`read_stream.c` / `aio`).

pub mod blocks;
pub mod desc;
pub mod freelist;
pub mod prefetch;
pub mod syncscan;
pub mod table;
pub mod tag;

use disk_manager::{DiskManager, ForkNumber, Page, RelFileLocator};
use std::fmt;
use std::io;

pub use blocks::{BufferBlocks, BufferFrameReadGuard, BufferFrameWriteGuard};
pub use desc::{
    BufferDesc, BM_DIRTY, BM_IO_ERROR, BM_IO_IN_PROGRESS, BM_JUST_DIRTIED, BM_MAX_USAGE_COUNT,
    BM_PERMANENT, BM_TAG_VALID, BM_VALID, BUF_REFCOUNT_MASK, BUF_USAGECOUNT_MASK,
    BUF_USAGECOUNT_ONE, BUF_USAGECOUNT_SHIFT,
};
pub use freelist::{BufferAccessStrategy, BufferAccessStrategyType, StrategyControl};
pub use prefetch::{
    AsyncIoEngine, IoHandle, IoMethod, ReadStream, DEFAULT_IO_WORKERS, DEFAULT_PREFETCH_LOOKAHEAD,
};
pub use syncscan::{SyncScanTable, SyncSeqScan, SYNC_SCAN_NELEM, SYNC_SCAN_REPORT_INTERVAL};
pub use table::BufTable;
pub use tag::{BufferId, BufferTag, NUM_BUFFER_PARTITIONS};

/// Backwards-compatible alias for [`BufferTag`].
pub type PageTag = BufferTag;

/// Errors returned by [`BufferPoolManager`] operations.
#[derive(Debug)]
pub enum BufferError {
    /// Every frame in the buffer pool is currently pinned, so no victim could be claimed.
    NoFreeBuffers,
    /// Caller supplied a [`BufferId`] outside `0..capacity`.
    InvalidBufferId(BufferId),
    /// Underlying [`DiskManager`] I/O failure.
    Io(io::Error),
}

impl fmt::Display for BufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoFreeBuffers => write!(f, "no unpinned buffers available"),
            Self::InvalidBufferId(id) => write!(f, "invalid buffer id: {id}"),
            Self::Io(err) => write!(f, "buffer I/O error: {err}"),
        }
    }
}

impl std::error::Error for BufferError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::NoFreeBuffers | Self::InvalidBufferId(_) => None,
        }
    }
}

impl From<io::Error> for BufferError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Manages an in-memory cache of pages backed by a [`DiskManager`].
pub struct BufferPoolManager {
    disk_manager: DiskManager,
    buf_table: BufTable,
    blocks: BufferBlocks,
    descs: Vec<BufferDesc>,
    strategy: StrategyControl,
    sync_scan: SyncScanTable,
    capacity: usize,
}

impl BufferPoolManager {
    /// Creates a new buffer pool manager with the given frame capacity.
    pub fn new(disk_manager: DiskManager, capacity: usize) -> Self {
        let descs = (0..capacity).map(BufferDesc::new).collect();
        Self {
            disk_manager,
            buf_table: BufTable::new(capacity),
            blocks: BufferBlocks::new(capacity),
            descs,
            strategy: StrategyControl::new(capacity),
            sync_scan: SyncScanTable::new(),
            capacity,
        }
    }

    /// Returns the maximum number of pages this pool can hold in memory.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns a reference to the underlying [`DiskManager`].
    pub fn disk_manager(&self) -> &DiskManager {
        &self.disk_manager
    }

    /// Returns a reference to the partitioned page lookup table ([`BufTable`]).
    pub fn buf_table(&self) -> &BufTable {
        &self.buf_table
    }

    /// Returns a reference to the underlying 8 KiB frame array ([`BufferBlocks`]).
    pub fn blocks(&self) -> &BufferBlocks {
        &self.blocks
    }

    /// Returns the slice of per-frame descriptors ([`BufferDesc`]).
    pub fn descs(&self) -> &[BufferDesc] {
        &self.descs
    }

    /// Returns a reference to the clock-sweep replacement controller ([`StrategyControl`]).
    pub fn strategy(&self) -> &StrategyControl {
        &self.strategy
    }

    /// Returns a reference to the synchronized scan table ([`SyncScanTable`]).
    pub fn sync_scan(&self) -> &SyncScanTable {
        &self.sync_scan
    }

    /// Starts a synchronized sequential scan over all blocks of `(locator, fork)`.
    ///
    /// Joins any in-progress scan's current block position so concurrent scans
    /// share pages in the buffer pool instead of reading from block `0`.
    pub fn start_sync_scan(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
    ) -> Result<SyncSeqScan<'_>, BufferError> {
        let nblocks = self.disk_manager.nblocks(locator, fork)?;
        Ok(SyncSeqScan::new(&self.sync_scan, locator, fork, nblocks))
    }

    /// Installs a page that was already read asynchronously by [`AsyncIoEngine`]
    /// into a pinned buffer frame.
    ///
    /// If `tag` entered [`BufTable`] while the asynchronous read was in flight,
    /// returns the already-cached frame pinned instead of duplicating it.
    pub fn install_prefetched_page(
        &self,
        tag: BufferTag,
        page: Page,
        strategy: Option<&mut BufferAccessStrategy>,
    ) -> Result<BufferId, BufferError> {
        let hash = tag.hash_code();
        if let Some(buf_id) = self.buf_table.lookup(&tag, hash) {
            self.descs[buf_id].pin();
            return Ok(buf_id);
        }

        let victim = self.claim_victim_for_miss(strategy)?;
        self.evict_if_occupied(victim)?;
        self.install_page(victim, tag, hash, page);
        Ok(victim)
    }

    /// Fetches and pins the page identified by `tag` using normal clock-sweep
    /// replacement (`ReadBuffer`).
    ///
    /// Call [`Self::unpin_buffer`] once done with the returned [`BufferId`].
    pub fn read_buffer(&self, tag: BufferTag) -> Result<BufferId, BufferError> {
        self.read_buffer_with_strategy(tag, None)
    }

    /// Fetches and pins the page identified by `tag`, using an optional
    /// [`BufferAccessStrategy`] ring buffer to avoid sequential flooding
    /// (`ReadBufferExtended`).
    ///
    /// On a cache hit, the existing frame is pinned and returned immediately.
    /// On a cache miss:
    /// 1. Claims a victim frame via [`StrategyControl::get_victim_with_strategy`].
    /// 2. If `strategy` is `BulkRead` and the ring returned a dirty frame,
    ///    drops that slot via [`BufferAccessStrategy::reject_buffer`] and retries
    ///    so the read scan avoids synchronous write-back.
    /// 3. Flushes the victim to disk if dirty and removes its old tag from
    ///    [`BufTable`].
    /// 4. Reads the requested page from [`DiskManager`], loads it into the
    ///    frame, marks it valid with `usage_count >= 1`, and inserts `tag` into
    ///    [`BufTable`].
    pub fn read_buffer_with_strategy(
        &self,
        tag: BufferTag,
        strategy: Option<&mut BufferAccessStrategy>,
    ) -> Result<BufferId, BufferError> {
        let hash = tag.hash_code();

        // Fast path: cache hit.
        if let Some(buf_id) = self.buf_table.lookup(&tag, hash) {
            self.descs[buf_id].pin();
            return Ok(buf_id);
        }

        // Slow path: claim a victim frame, rejecting dirty frames on BulkRead rings.
        let victim = self.claim_victim_for_miss(strategy)?;
        self.evict_if_occupied(victim)?;

        let page = match self
            .disk_manager
            .read_page(tag.locator, tag.fork, tag.block_num)
        {
            Ok(page) => page,
            Err(err) => {
                self.descs[victim].unpin();
                self.strategy.return_to_freelist(victim);
                return Err(BufferError::Io(err));
            }
        };

        self.install_page(victim, tag, hash, page);
        Ok(victim)
    }

    /// Appends a new page to `(locator, fork)` on disk (`mdextend`), loads it
    /// into a pinned buffer frame, and returns its `(BufferTag, BufferId)`.
    pub fn extend_relation(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
        page: Page,
        strategy: Option<&mut BufferAccessStrategy>,
    ) -> Result<(BufferTag, BufferId), BufferError> {
        let block_num = self.disk_manager.nblocks(locator, fork)?;
        self.disk_manager
            .extend_page(locator, fork, block_num, &page)?;

        let tag = BufferTag::new(locator, fork, block_num);
        let hash = tag.hash_code();

        let victim = self.claim_victim_for_miss(strategy)?;
        self.evict_if_occupied(victim)?;
        self.install_page(victim, tag, hash, page);
        Ok((tag, victim))
    }

    /// Unpins frame `buf_id`, optionally marking it dirty (`ReleaseBuffer`).
    pub fn unpin_buffer(&self, buf_id: BufferId, is_dirty: bool) -> Result<(), BufferError> {
        let desc = self.desc_checked(buf_id)?;
        if is_dirty {
            desc.mark_dirty();
        }
        desc.unpin();
        Ok(())
    }

    /// Marks frame `buf_id` as dirty (`MarkBufferDirty`).
    pub fn mark_dirty(&self, buf_id: BufferId) -> Result<(), BufferError> {
        let desc = self.desc_checked(buf_id)?;
        desc.mark_dirty();
        Ok(())
    }

    /// Flushes frame `buf_id` to disk if it holds a valid dirty page
    /// (`FlushBuffer`).
    pub fn flush_buffer(&self, buf_id: BufferId) -> Result<(), BufferError> {
        let desc = self.desc_checked(buf_id)?;
        if !desc.has_valid_tag() || !desc.is_dirty() {
            return Ok(());
        }
        let Some(tag) = desc.tag() else {
            return Ok(());
        };
        let guard = self.blocks.read(buf_id);
        self.disk_manager
            .write_page(tag.locator, tag.fork, tag.block_num, &guard)?;
        desc.clear_dirty();
        Ok(())
    }

    /// Flushes all valid dirty frames in the pool to disk (`Checkpoint`).
    pub fn flush_all(&self) -> Result<(), BufferError> {
        for buf_id in 0..self.capacity {
            self.flush_buffer(buf_id)?;
        }
        Ok(())
    }

    fn desc_checked(&self, buf_id: BufferId) -> Result<&BufferDesc, BufferError> {
        self.descs
            .get(buf_id)
            .ok_or(BufferError::InvalidBufferId(buf_id))
    }

    fn claim_victim_for_miss(
        &self,
        mut strategy: Option<&mut BufferAccessStrategy>,
    ) -> Result<BufferId, BufferError> {
        loop {
            let victim = self
                .strategy
                .get_victim_with_strategy(&self.descs, strategy.as_deref_mut())
                .ok_or(BufferError::NoFreeBuffers)?;

            if self.descs[victim].is_dirty() {
                if let Some(strat) = strategy.as_deref_mut() {
                    if strat.reject_buffer(victim) {
                        self.descs[victim].unpin();
                        continue;
                    }
                }
            }

            return Ok(victim);
        }
    }

    fn evict_if_occupied(&self, buf_id: BufferId) -> Result<(), BufferError> {
        let desc = &self.descs[buf_id];
        if let Some(old_tag) = desc.tag() {
            if desc.is_dirty() {
                if let Err(err) = self.flush_buffer(buf_id) {
                    desc.unpin();
                    return Err(err);
                }
            }
            let _ = self.buf_table.delete_tag(&old_tag);
            desc.clear_tag();
        }
        Ok(())
    }

    fn install_page(&self, buf_id: BufferId, tag: BufferTag, hash: u32, page: Page) {
        self.blocks.load_page(buf_id, page);
        let desc = &self.descs[buf_id];
        desc.set_tag(tag);
        desc.mark_valid();
        desc.ensure_min_usage_count();
        let _ = self.buf_table.insert(tag, hash, buf_id);
    }
}
