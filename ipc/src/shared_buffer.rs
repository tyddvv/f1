//! PostgreSQL-style Shared Buffer Pool stored directly in `mmap` shared memory
//! (`src/backend/storage/buffer/buf_init.c`, `bufmgr.c`, `buf_table.c`, `freelist.c`).
//!
//! All buffer frames (`BufferBlocks`), descriptors (`BufferDesc`), partitioned
//! mapping hash table (`BufTable`), and clock-sweep control (`StrategyControl`)
//! reside inside the Postmaster's [`SharedMemorySegment`]. When Backend Process A
//! modifies a page in the shared buffer pool and marks it dirty, Backend Process B
//! (a separate OS process) immediately observes the modification as a shared
//! buffer cache hit without going to disk.

use crate::proc::SharedProcArray;
use crate::shmem::{shmem_array_bytes, SharedMemorySegment, ShmemRef, ShmemSlice};
use crate::sync::{ShmemLWLock, ShmemLWLockGuard, ShmemLWLockTranche, ShmemSpinLock};
use disk_manager::{
    BlockNumber, DiskManager, ForkNumber, ItemPointer, Page, PageError, RelFileLocator, BLCKSZ,
    MAX_TUPLE_SIZE,
};
use std::cell::UnsafeCell;
use std::collections::HashSet;
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Number of independent hash-table partitions (`BufTable` lock striping).
pub const NUM_SHARED_BUF_PARTITIONS: usize = 16;

/// Packed `BufferDesc.state` constants (identical to PostgreSQL `buf_internals.h`).
pub const BUF_REFCOUNT_MASK: u32 = (1 << 18) - 1;
/// Bit shift for the 4-bit clock-sweep `usage_count`.
pub const BUF_USAGECOUNT_SHIFT: u32 = 18;
/// Single increment of `usage_count`.
pub const BUF_USAGECOUNT_ONE: u32 = 1 << BUF_USAGECOUNT_SHIFT;
/// Bit mask for the 4-bit `usage_count`.
pub const BUF_USAGECOUNT_MASK: u32 = 0x0F << BUF_USAGECOUNT_SHIFT;
/// Maximum clock-sweep usage count (`BM_MAX_USAGE_COUNT`).
pub const BM_MAX_USAGE_COUNT: u32 = 5;
/// Flag: frame has been dirtied and must be flushed before eviction.
pub const BM_DIRTY: u32 = 1 << 22;
/// Flag: frame holds a valid copy of the page identified by `tag`.
pub const BM_VALID: u32 = 1 << 23;
/// Flag: descriptor's `tag` field is valid.
pub const BM_TAG_VALID: u32 = 1 << 24;
/// Flag: frame was dirtied since the last write started.
pub const BM_JUST_DIRTIED: u32 = 1 << 27;

const ENTRY_EMPTY: u8 = 0;
const ENTRY_OCCUPIED: u8 = 1;
const ENTRY_TOMBSTONE: u8 = 2;

/// Fixed-size shared-memory page identifier (`BufferTag`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(C)]
pub struct SharedBufferTag {
    /// Tablespace OID.
    pub spc_oid: u32,
    /// Database OID.
    pub db_oid: u32,
    /// Relation filenode number.
    pub rel_number: u32,
    /// Logical block number within the fork.
    pub block_num: BlockNumber,
    /// Encoded [`ForkNumber`].
    pub fork: u8,
}

impl SharedBufferTag {
    /// Constructs a [`SharedBufferTag`] from relation locator, fork, and block.
    pub const fn new(locator: RelFileLocator, fork: ForkNumber, block_num: BlockNumber) -> Self {
        let fork_byte = match fork {
            ForkNumber::Main => 0,
            ForkNumber::Fsm => 1,
            ForkNumber::Vm => 2,
            ForkNumber::Init => 3,
        };
        Self {
            spc_oid: locator.spc_oid,
            db_oid: locator.db_oid,
            rel_number: locator.rel_number,
            block_num,
            fork: fork_byte,
        }
    }

    /// Converts back to `(RelFileLocator, ForkNumber, BlockNumber)`.
    pub const fn to_parts(self) -> (RelFileLocator, ForkNumber, BlockNumber) {
        let fork = match self.fork {
            1 => ForkNumber::Fsm,
            2 => ForkNumber::Vm,
            3 => ForkNumber::Init,
            _ => ForkNumber::Main,
        };
        (
            RelFileLocator::new(self.spc_oid, self.db_oid, self.rel_number),
            fork,
            self.block_num,
        )
    }

    /// 32-bit FNV-1a hash matching PostgreSQL's `BufTableHashCode` partitioning.
    pub const fn hash_code(self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        h ^= self.spc_oid;
        h = h.wrapping_mul(0x0100_0193);
        h ^= self.db_oid;
        h = h.wrapping_mul(0x0100_0193);
        h ^= self.rel_number;
        h = h.wrapping_mul(0x0100_0193);
        h ^= self.block_num;
        h = h.wrapping_mul(0x0100_0193);
        h ^= self.fork as u32;
        h = h.wrapping_mul(0x0100_0193);
        h
    }

    /// Returns the partition index (`0..NUM_SHARED_BUF_PARTITIONS`).
    pub const fn partition(self) -> usize {
        (self.hash_code() as usize) % NUM_SHARED_BUF_PARTITIONS
    }
}

/// Errors produced by [`SharedBufferPool`] operations.
#[derive(Debug)]
pub enum SharedBufferError {
    /// Every frame in the shared buffer pool is currently pinned.
    NoFreeBuffers,
    /// Shared hash table partition has no free slots.
    HashTableFull,
    /// Underlying [`DiskManager`] I/O failure.
    Io(io::Error),
    /// Page-level error (e.g. tuple too large).
    Page(PageError),
}

impl fmt::Display for SharedBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoFreeBuffers => write!(f, "no unpinned buffers available in shared buffer pool"),
            Self::HashTableFull => write!(f, "shared BufTable partition exhausted"),
            Self::Io(err) => write!(f, "shared buffer I/O error: {err}"),
            Self::Page(err) => write!(f, "page error: {err}"),
        }
    }
}

impl std::error::Error for SharedBufferError {}

impl From<io::Error> for SharedBufferError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<PageError> for SharedBufferError {
    fn from(err: PageError) -> Self {
        Self::Page(err)
    }
}

/// Snapshot of shared buffer pool telemetry across all OS worker processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedBufferStats {
    /// Total 8 KiB frames in `mmap` shared memory (`shared_buffers`).
    pub capacity: usize,
    /// Frames currently holding a valid page.
    pub valid_buffers: usize,
    /// Frames currently marked `BM_DIRTY`.
    pub dirty_buffers: usize,
    /// Frames currently pinned (`refcount > 0`).
    pub pinned_buffers: usize,
    /// Cumulative shared-memory cache hits across all worker processes.
    pub buffer_hits: u64,
    /// Cumulative disk reads into shared memory across all worker processes.
    pub buffer_reads: u64,
    /// Cumulative page evictions via clock-sweep.
    pub evictions: u64,
    /// Cumulative dirty-page flushes to disk.
    pub flushes: u64,
}

/// Per-frame descriptor in `mmap` shared memory (`BufferDescPadded`).
#[repr(C, align(128))]
pub struct SharedBufferDesc {
    buf_id: usize,
    state: AtomicU32,
    header_lock: ShmemSpinLock,
    tag: UnsafeCell<SharedBufferTag>,
    content_lock: ShmemLWLock,
}

// SAFETY: `tag` is accessed strictly under `header_lock`; `state` and
// `content_lock` are internally synchronized across processes via atomics.
unsafe impl Sync for SharedBufferDesc {}

impl SharedBufferDesc {
    fn new(buf_id: usize) -> Self {
        Self {
            buf_id,
            state: AtomicU32::new(0),
            header_lock: ShmemSpinLock::new(),
            tag: UnsafeCell::new(SharedBufferTag::default()),
            content_lock: ShmemLWLock::new(ShmemLWLockTranche::BufferContent),
        }
    }

    /// Returns the raw 32-bit atomic state word.
    pub fn raw_state(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }

    /// Returns the current pin reference count.
    pub fn refcount(&self) -> u32 {
        self.raw_state() & BUF_REFCOUNT_MASK
    }

    /// Returns the current clock-sweep usage count.
    pub fn usage_count(&self) -> u32 {
        (self.raw_state() & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT
    }

    /// Returns `true` if `BM_DIRTY` is set.
    pub fn is_dirty(&self) -> bool {
        (self.raw_state() & BM_DIRTY) != 0
    }

    /// Returns `true` if `BM_VALID` is set.
    pub fn is_valid(&self) -> bool {
        (self.raw_state() & BM_VALID) != 0
    }

    /// Returns `true` if `BM_TAG_VALID` is set.
    pub fn has_valid_tag(&self) -> bool {
        (self.raw_state() & BM_TAG_VALID) != 0
    }

    /// Reads the assigned [`SharedBufferTag`], if `BM_TAG_VALID` is set.
    pub fn tag(&self) -> Option<SharedBufferTag> {
        let _guard = self.header_lock.lock();
        if (self.state.load(Ordering::Acquire) & BM_TAG_VALID) == 0 {
            None
        } else {
            // SAFETY: Protected by `self.header_lock`.
            Some(unsafe { *self.tag.get() })
        }
    }

    fn set_tag(&self, tag: SharedBufferTag) {
        let _guard = self.header_lock.lock();
        // SAFETY: Exclusively protected by `self.header_lock`.
        unsafe {
            *self.tag.get() = tag;
        }
        self.state.fetch_or(BM_TAG_VALID, Ordering::Release);
    }

    fn clear_tag(&self) {
        let _guard = self.header_lock.lock();
        // SAFETY: Exclusively protected by `self.header_lock`.
        unsafe {
            *self.tag.get() = SharedBufferTag::default();
        }
        self.state
            .fetch_and(!(BM_TAG_VALID | BM_VALID), Ordering::Release);
    }

    fn pin(&self) {
        let mut current = self.state.load(Ordering::Relaxed);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            assert!(
                refcount < BUF_REFCOUNT_MASK,
                "shared buffer refcount overflow"
            );
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            let mut next = current + 1;
            if usage < BM_MAX_USAGE_COUNT {
                next += BUF_USAGECOUNT_ONE;
            }
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    fn unpin(&self) {
        let mut current = self.state.load(Ordering::Relaxed);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            assert!(refcount > 0, "unpinned shared buffer with refcount 0");
            let next = current - 1;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    fn try_pin_for_eviction(&self) -> bool {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            if refcount != 0 || usage != 0 {
                return false;
            }
            let next = current + 1;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    fn decrement_usage_count(&self) -> bool {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            let refcount = current & BUF_REFCOUNT_MASK;
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            if refcount != 0 || usage == 0 {
                return false;
            }
            let next = current - BUF_USAGECOUNT_ONE;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    fn ensure_min_usage_count(&self) {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            let usage = (current & BUF_USAGECOUNT_MASK) >> BUF_USAGECOUNT_SHIFT;
            if usage >= 1 {
                return;
            }
            let next = current + BUF_USAGECOUNT_ONE;
            match self.state.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    fn mark_dirty(&self) {
        self.state
            .fetch_or(BM_DIRTY | BM_JUST_DIRTIED, Ordering::Release);
    }

    fn clear_dirty(&self) {
        self.state
            .fetch_and(!(BM_DIRTY | BM_JUST_DIRTIED), Ordering::Release);
    }

    fn mark_valid(&self) {
        self.state.fetch_or(BM_VALID, Ordering::Release);
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BufTableSlotData {
    state: u8,
    tag: SharedBufferTag,
    buf_id: usize,
}

#[repr(C)]
struct BufTableSlot {
    data: UnsafeCell<BufTableSlotData>,
}

// SAFETY: Accessed strictly while holding the owning partition's `ShmemLWLock`.
unsafe impl Sync for BufTableSlot {}

impl BufTableSlot {
    fn empty() -> Self {
        Self {
            data: UnsafeCell::new(BufTableSlotData::default()),
        }
    }
}

#[repr(C, align(128))]
struct SharedStrategyControl {
    lock: ShmemSpinLock,
    capacity: usize,
    buckets_per_partition: usize,
    next_victim_buffer: AtomicUsize,
    first_free_buffer: AtomicI32,
    extend_lock: ShmemLWLock,
    buffer_hits: AtomicU64,
    buffer_reads: AtomicU64,
    evictions: AtomicU64,
    flushes: AtomicU64,
}

const fn compute_buckets_per_partition(nbuffers: usize) -> usize {
    let min_needed = (nbuffers * 4 / NUM_SHARED_BUF_PARTITIONS) + 16;
    min_needed.next_power_of_two()
}

/// Computes the exact shared-memory byte budget required for a
/// [`SharedBufferPool`] with `nbuffers` 8 KiB frames.
pub const fn buffer_pool_shmem_bytes(nbuffers: usize) -> usize {
    let buckets = compute_buckets_per_partition(nbuffers) * NUM_SHARED_BUF_PARTITIONS;
    shmem_array_bytes::<SharedStrategyControl>(1)
        + shmem_array_bytes::<SharedBufferDesc>(nbuffers)
        + shmem_array_bytes::<AtomicI32>(nbuffers)
        + shmem_array_bytes::<ShmemLWLock>(NUM_SHARED_BUF_PARTITIONS)
        + shmem_array_bytes::<BufTableSlot>(buckets)
        + nbuffers * BLCKSZ
        + BLCKSZ * 2
}

/// PostgreSQL-style shared-memory Buffer Pool shared across all `fork()`ed OS
/// worker processes.
pub struct SharedBufferPool<'a> {
    shmem: &'a SharedMemorySegment,
    proc_array: &'a SharedProcArray<'a>,
    ctrl: ShmemRef<SharedStrategyControl>,
    descs: ShmemSlice<SharedBufferDesc>,
    free_next: ShmemSlice<AtomicI32>,
    part_locks: ShmemSlice<ShmemLWLock>,
    table_slots: ShmemSlice<BufTableSlot>,
    blocks: ShmemSlice<u8>,
}

impl<'a> SharedBufferPool<'a> {
    /// Initializes a new [`SharedBufferPool`] with `nbuffers` 8 KiB frames
    /// inside `shmem` (`InitBufferPool`).
    pub fn init_in_shmem(
        shmem: &'a SharedMemorySegment,
        proc_array: &'a SharedProcArray<'a>,
        nbuffers: usize,
    ) -> io::Result<Self> {
        if nbuffers == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shared_buffers must be at least 1",
            ));
        }

        let buckets_per_partition = compute_buckets_per_partition(nbuffers);
        let total_buckets = buckets_per_partition * NUM_SHARED_BUF_PARTITIONS;

        let ctrl = shmem.alloc_value(SharedStrategyControl {
            lock: ShmemSpinLock::new(),
            capacity: nbuffers,
            buckets_per_partition,
            next_victim_buffer: AtomicUsize::new(0),
            first_free_buffer: AtomicI32::new(0),
            extend_lock: ShmemLWLock::new(ShmemLWLockTranche::RelationExtend),
            buffer_hits: AtomicU64::new(0),
            buffer_reads: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            flushes: AtomicU64::new(0),
        })?;
        let descs = shmem.alloc_slice_with(nbuffers, SharedBufferDesc::new)?;
        let free_next = shmem.alloc_slice_with(nbuffers, |idx| {
            if idx + 1 < nbuffers {
                AtomicI32::new(i32::try_from(idx + 1).expect("nbuffers fits in i32"))
            } else {
                AtomicI32::new(-1)
            }
        })?;
        let part_locks = shmem.alloc_slice_with(NUM_SHARED_BUF_PARTITIONS, |_| {
            ShmemLWLock::new(ShmemLWLockTranche::BufferMapping)
        })?;
        let table_slots = shmem.alloc_slice_with(total_buckets, |_| BufTableSlot::empty())?;
        let blocks = shmem.alloc_zeroed_bytes(nbuffers * BLCKSZ, BLCKSZ)?;

        Ok(Self {
            shmem,
            proc_array,
            ctrl,
            descs,
            free_next,
            part_locks,
            table_slots,
            blocks,
        })
    }

    /// Returns the number of 8 KiB page frames in the shared buffer pool.
    pub fn capacity(&self) -> usize {
        self.shmem.get(self.ctrl).capacity
    }

    /// Returns a reference to descriptor `buf_id`.
    pub fn desc(&self, buf_id: usize) -> &SharedBufferDesc {
        &self.shmem.get_slice(self.descs)[buf_id]
    }

    /// Acquires a shared content latch (`BUFFER_LOCK_SHARE`) on `buf_id` and
    /// copies out the 8 KiB [`Page`] from shared memory.
    pub fn read_frame_page(&self, buf_id: usize) -> Page {
        let _guard = self
            .desc(buf_id)
            .content_lock
            .acquire_shared(self.proc_array);
        self.copy_frame_out_locked(buf_id)
    }

    /// Acquires an exclusive content latch (`BUFFER_LOCK_EXCLUSIVE`) on
    /// `buf_id`, runs `f` against the in-memory [`Page`], and writes the
    /// updated 8 KiB bytes back into `mmap` shared memory.
    pub fn mutate_frame_page<R, F>(&self, buf_id: usize, f: F) -> R
    where
        F: FnOnce(&mut Page) -> R,
    {
        let _guard = self
            .desc(buf_id)
            .content_lock
            .acquire_exclusive(self.proc_array);
        let mut page = self.copy_frame_out_locked(buf_id);
        let result = f(&mut page);
        self.copy_frame_in_locked(buf_id, &page);
        result
    }

    /// Pins and returns the shared buffer frame containing
    /// `(locator, fork, block_num)`, loading from `disk` on cache miss
    /// (`ReadBuffer`).
    pub fn read_buffer(
        &self,
        disk: &DiskManager,
        locator: RelFileLocator,
        fork: ForkNumber,
        block_num: BlockNumber,
    ) -> Result<SharedBufferPin<'_>, SharedBufferError> {
        let tag = SharedBufferTag::new(locator, fork, block_num);
        let ctrl = self.shmem.get(self.ctrl);
        let part = tag.partition();

        // 1. Fast lookup in shared `BufTable` under shared partition lock.
        {
            let _part_guard = self.part_lock(part).acquire_shared(self.proc_array);
            if let Some(buf_id) = self.table_lookup_locked(part, tag) {
                self.desc(buf_id).pin();
                ctrl.buffer_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(SharedBufferPin { pool: self, buf_id });
            }
        }

        // 2. Miss: claim a victim frame from freelist or clock-sweep.
        let victim_id = self.claim_victim_buffer()?;
        let victim_desc = self.desc(victim_id);

        // Hold victim's exclusive content lock while evicting & loading.
        let content_guard = victim_desc.content_lock.acquire_exclusive(self.proc_array);

        if let Some(old_tag) = victim_desc.tag() {
            if victim_desc.is_dirty() {
                let old_page = self.copy_frame_out_locked(victim_id);
                let (old_loc, old_fork, old_blk) = old_tag.to_parts();
                disk.write_page(old_loc, old_fork, old_blk, &old_page)?;
                victim_desc.clear_dirty();
                ctrl.flushes.fetch_add(1, Ordering::Relaxed);
            }
            let old_part = old_tag.partition();
            {
                let _old_part_guard = self.part_lock(old_part).acquire_exclusive(self.proc_array);
                self.table_remove_locked(old_part, old_tag);
            }
            victim_desc.clear_tag();
            ctrl.evictions.fetch_add(1, Ordering::Relaxed);
        }

        // 3. Re-check target partition under exclusive lock to handle races
        //    where another OS worker loaded the same block concurrently.
        {
            let part_guard = self.part_lock(part).acquire_exclusive(self.proc_array);
            if let Some(existing_id) = self.table_lookup_locked(part, tag) {
                self.desc(existing_id).pin();
                ctrl.buffer_hits.fetch_add(1, Ordering::Relaxed);
                drop(part_guard);
                drop(content_guard);
                victim_desc.unpin();
                return Ok(SharedBufferPin {
                    pool: self,
                    buf_id: existing_id,
                });
            }

            let page = disk.read_page(locator, fork, block_num)?;
            self.copy_frame_in_locked(victim_id, &page);
            victim_desc.set_tag(tag);
            victim_desc.clear_dirty();
            victim_desc.mark_valid();
            victim_desc.ensure_min_usage_count();

            if !self.table_insert_locked(part, tag, victim_id) {
                victim_desc.clear_tag();
                drop(part_guard);
                drop(content_guard);
                victim_desc.unpin();
                return Err(SharedBufferError::HashTableFull);
            }
            ctrl.buffer_reads.fetch_add(1, Ordering::Relaxed);
        }

        Ok(SharedBufferPin {
            pool: self,
            buf_id: victim_id,
        })
    }

    /// Extends `(locator, fork)` by one new 8 KiB page, places it directly in
    /// the shared buffer pool, and returns `(block_num, SharedBufferPin)`
    /// (`ReadBuffer(..., P_NEW)`).
    pub fn extend_buffer(
        &self,
        disk: &DiskManager,
        locator: RelFileLocator,
        fork: ForkNumber,
        page: &Page,
    ) -> Result<(BlockNumber, SharedBufferPin<'_>), SharedBufferError> {
        let ctrl = self.shmem.get(self.ctrl);
        let _ext_guard = ctrl.extend_lock.acquire_exclusive(self.proc_array);
        self.extend_buffer_locked(disk, locator, fork, page)
    }

    fn extend_buffer_locked(
        &self,
        disk: &DiskManager,
        locator: RelFileLocator,
        fork: ForkNumber,
        page: &Page,
    ) -> Result<(BlockNumber, SharedBufferPin<'_>), SharedBufferError> {
        let ctrl = self.shmem.get(self.ctrl);
        if !disk.exists(locator, fork) {
            disk.create_relation(locator, fork)?;
        }
        let block_num = disk.nblocks(locator, fork)?;
        disk.extend_page(locator, fork, block_num, page)?;

        let tag = SharedBufferTag::new(locator, fork, block_num);
        let part = tag.partition();
        let victim_id = self.claim_victim_buffer()?;
        let victim_desc = self.desc(victim_id);

        let content_guard = victim_desc.content_lock.acquire_exclusive(self.proc_array);
        if let Some(old_tag) = victim_desc.tag() {
            if victim_desc.is_dirty() {
                let old_page = self.copy_frame_out_locked(victim_id);
                let (old_loc, old_fork, old_blk) = old_tag.to_parts();
                disk.write_page(old_loc, old_fork, old_blk, &old_page)?;
                victim_desc.clear_dirty();
                ctrl.flushes.fetch_add(1, Ordering::Relaxed);
            }
            let old_part = old_tag.partition();
            {
                let _old_guard = self.part_lock(old_part).acquire_exclusive(self.proc_array);
                self.table_remove_locked(old_part, old_tag);
            }
            victim_desc.clear_tag();
            ctrl.evictions.fetch_add(1, Ordering::Relaxed);
        }

        self.copy_frame_in_locked(victim_id, page);
        victim_desc.set_tag(tag);
        victim_desc.clear_dirty();
        victim_desc.mark_valid();
        victim_desc.ensure_min_usage_count();

        {
            let part_guard = self.part_lock(part).acquire_exclusive(self.proc_array);
            if !self.table_insert_locked(part, tag, victim_id) {
                victim_desc.clear_tag();
                drop(part_guard);
                drop(content_guard);
                victim_desc.unpin();
                return Err(SharedBufferError::HashTableFull);
            }
        }

        Ok((
            block_num,
            SharedBufferPin {
                pool: self,
                buf_id: victim_id,
            },
        ))
    }

    /// Inserts a tuple into `(locator, fork)` directly via the shared buffer
    /// pool, leaving the modified page dirty in `mmap` shared memory so all
    /// other worker OS processes immediately see it as a shared buffer hit.
    pub fn insert_tuple(
        &self,
        disk: &DiskManager,
        locator: RelFileLocator,
        fork: ForkNumber,
        tuple: &[u8],
    ) -> Result<ItemPointer, SharedBufferError> {
        if tuple.len() > MAX_TUPLE_SIZE {
            return Err(SharedBufferError::Page(PageError::TupleTooLarge(
                tuple.len(),
            )));
        }

        let ctrl = self.shmem.get(self.ctrl);
        let _ext_guard = ctrl.extend_lock.acquire_exclusive(self.proc_array);

        if !disk.exists(locator, fork) {
            disk.create_relation(locator, fork)?;
        }

        let nblocks = disk.nblocks(locator, fork)?;
        if nblocks > 0 {
            let last_block = nblocks - 1;
            let pin = self.read_buffer(disk, locator, fork, last_block)?;
            let attempt = self.mutate_frame_page(pin.buf_id(), |page| {
                let res = page.add_item(tuple);
                if res.is_ok() {
                    page.set_checksum();
                }
                res
            });
            match attempt {
                Ok(offset) => {
                    pin.mark_dirty();
                    return Ok(ItemPointer {
                        block: last_block,
                        offset,
                    });
                }
                Err(PageError::NotEnoughSpace { .. }) => {
                    // Fall through to allocate a new page.
                }
                Err(err) => return Err(SharedBufferError::Page(err)),
            }
        }

        let mut new_page = Page::new();
        let offset = new_page.add_item(tuple)?;
        new_page.set_checksum();
        let (block, _pin) = self.extend_buffer_locked(disk, locator, fork, &new_page)?;
        Ok(ItemPointer { block, offset })
    }

    /// Reads a single tuple by `ctid` (`ItemPointer`) through the shared
    /// buffer pool.
    pub fn read_tuple(
        &self,
        disk: &DiskManager,
        locator: RelFileLocator,
        fork: ForkNumber,
        ctid: ItemPointer,
    ) -> Result<Option<Vec<u8>>, SharedBufferError> {
        let pin = self.read_buffer(disk, locator, fork, ctid.block)?;
        let page = self.read_frame_page(pin.buf_id());
        Ok(page.get_item(ctid.offset).map(<[u8]>::to_vec))
    }

    /// Scans all live tuples in `(locator, fork)` through the shared buffer pool.
    pub fn scan_tuples(
        &self,
        disk: &DiskManager,
        locator: RelFileLocator,
        fork: ForkNumber,
    ) -> Result<Vec<(ItemPointer, Vec<u8>)>, SharedBufferError> {
        if !disk.exists(locator, fork) {
            return Ok(Vec::new());
        }
        let nblocks = disk.nblocks(locator, fork)?;
        let mut results = Vec::new();
        for block in 0..nblocks {
            let pin = self.read_buffer(disk, locator, fork, block)?;
            let page = self.read_frame_page(pin.buf_id());
            for (offset, bytes) in page.items() {
                results.push((ItemPointer { block, offset }, bytes.to_vec()));
            }
        }
        Ok(results)
    }

    /// Flushes every dirty shared buffer page to disk and fsyncs modified
    /// relations (`BufferSync` / `CHECKPOINT`). Returns the number of pages flushed.
    pub fn flush_all(&self, disk: &DiskManager) -> Result<usize, SharedBufferError> {
        let ctrl = self.shmem.get(self.ctrl);
        let mut flushed = 0usize;
        let mut dirty_rels: HashSet<(RelFileLocator, ForkNumber)> = HashSet::new();

        for buf_id in 0..ctrl.capacity {
            let desc = self.desc(buf_id);
            if !desc.is_valid() || !desc.is_dirty() {
                continue;
            }
            desc.pin();
            let guard = desc.content_lock.acquire_shared(self.proc_array);
            if desc.is_valid() && desc.is_dirty() {
                if let Some(tag) = desc.tag() {
                    let page = self.copy_frame_out_locked(buf_id);
                    let (loc, fork, block_num) = tag.to_parts();
                    disk.write_page(loc, fork, block_num, &page)?;
                    desc.clear_dirty();
                    ctrl.flushes.fetch_add(1, Ordering::Relaxed);
                    dirty_rels.insert((loc, fork));
                    flushed += 1;
                }
            }
            drop(guard);
            desc.unpin();
        }

        for (loc, fork) in dirty_rels {
            disk.sync(loc, fork)?;
        }

        Ok(flushed)
    }

    /// Returns a live telemetry snapshot of the shared buffer pool.
    pub fn stats(&self) -> SharedBufferStats {
        let ctrl = self.shmem.get(self.ctrl);
        let mut valid_buffers = 0usize;
        let mut dirty_buffers = 0usize;
        let mut pinned_buffers = 0usize;

        for buf_id in 0..ctrl.capacity {
            let state = self.desc(buf_id).raw_state();
            if (state & BM_VALID) != 0 {
                valid_buffers += 1;
            }
            if (state & BM_DIRTY) != 0 {
                dirty_buffers += 1;
            }
            if (state & BUF_REFCOUNT_MASK) != 0 {
                pinned_buffers += 1;
            }
        }

        SharedBufferStats {
            capacity: ctrl.capacity,
            valid_buffers,
            dirty_buffers,
            pinned_buffers,
            buffer_hits: ctrl.buffer_hits.load(Ordering::Relaxed),
            buffer_reads: ctrl.buffer_reads.load(Ordering::Relaxed),
            evictions: ctrl.evictions.load(Ordering::Relaxed),
            flushes: ctrl.flushes.load(Ordering::Relaxed),
        }
    }

    fn claim_victim_buffer(&self) -> Result<usize, SharedBufferError> {
        let ctrl = self.shmem.get(self.ctrl);
        let free_next = self.shmem.get_slice(self.free_next);

        // 1. Try O(1) freelist first (mirrors `StrategyGetBuffer` freelist path).
        {
            let _guard = ctrl.lock.lock();
            loop {
                let head = ctrl.first_free_buffer.load(Ordering::Acquire);
                if head < 0 {
                    break;
                }
                let idx = usize::try_from(head).expect("valid freelist index");
                let next = free_next[idx].load(Ordering::Acquire);
                ctrl.first_free_buffer.store(next, Ordering::Release);
                free_next[idx].store(-1, Ordering::Release);

                if self.desc(idx).try_pin_for_eviction() {
                    return Ok(idx);
                }
            }
        }

        // 2. Clock-sweep algorithm (`StrategyGetBuffer` clock hand).
        let cap = ctrl.capacity;
        let max_passes = cap * (BM_MAX_USAGE_COUNT as usize + 2);
        let mut trycounter = cap;

        for _ in 0..max_passes {
            let hand = ctrl.next_victim_buffer.fetch_add(1, Ordering::AcqRel) % cap;
            let desc = self.desc(hand);
            if desc.try_pin_for_eviction() {
                return Ok(hand);
            }
            if desc.decrement_usage_count() {
                trycounter = cap;
            } else if desc.refcount() > 0 {
                trycounter = trycounter.saturating_sub(1);
                if trycounter == 0 {
                    return Err(SharedBufferError::NoFreeBuffers);
                }
            }
        }

        Err(SharedBufferError::NoFreeBuffers)
    }

    fn part_lock(&self, part: usize) -> &ShmemLWLock {
        &self.shmem.get_slice(self.part_locks)[part]
    }

    fn partition_range(&self, part: usize) -> (usize, usize) {
        let bpp = self.shmem.get(self.ctrl).buckets_per_partition;
        (part * bpp, bpp)
    }

    fn table_lookup_locked(&self, part: usize, tag: SharedBufferTag) -> Option<usize> {
        let slots = self.shmem.get_slice(self.table_slots);
        let (base, bpp) = self.partition_range(part);
        let mask = bpp - 1;
        let start = (tag.hash_code() as usize) & mask;

        for probe in 0..bpp {
            let idx = base + ((start + probe) & mask);
            // SAFETY: Caller holds `part_lock(part)` in Shared or Exclusive mode.
            let entry = unsafe { *slots[idx].data.get() };
            match entry.state {
                ENTRY_EMPTY => return None,
                ENTRY_OCCUPIED if entry.tag == tag => return Some(entry.buf_id),
                _ => {}
            }
        }
        None
    }

    fn table_insert_locked(&self, part: usize, tag: SharedBufferTag, buf_id: usize) -> bool {
        let slots = self.shmem.get_slice(self.table_slots);
        let (base, bpp) = self.partition_range(part);
        let mask = bpp - 1;
        let start = (tag.hash_code() as usize) & mask;
        let mut first_tombstone: Option<usize> = None;

        for probe in 0..bpp {
            let idx = base + ((start + probe) & mask);
            // SAFETY: Caller holds `part_lock(part)` in Exclusive mode.
            let entry = unsafe { *slots[idx].data.get() };
            match entry.state {
                ENTRY_EMPTY => {
                    let target = first_tombstone.unwrap_or(idx);
                    // SAFETY: Caller holds `part_lock(part)` in Exclusive mode.
                    unsafe {
                        *slots[target].data.get() = BufTableSlotData {
                            state: ENTRY_OCCUPIED,
                            tag,
                            buf_id,
                        };
                    }
                    return true;
                }
                ENTRY_TOMBSTONE => {
                    if first_tombstone.is_none() {
                        first_tombstone = Some(idx);
                    }
                }
                ENTRY_OCCUPIED if entry.tag == tag => {
                    // SAFETY: Caller holds `part_lock(part)` in Exclusive mode.
                    unsafe {
                        *slots[idx].data.get() = BufTableSlotData {
                            state: ENTRY_OCCUPIED,
                            tag,
                            buf_id,
                        };
                    }
                    return true;
                }
                _ => {}
            }
        }

        if let Some(target) = first_tombstone {
            // SAFETY: Caller holds `part_lock(part)` in Exclusive mode.
            unsafe {
                *slots[target].data.get() = BufTableSlotData {
                    state: ENTRY_OCCUPIED,
                    tag,
                    buf_id,
                };
            }
            return true;
        }
        false
    }

    fn table_remove_locked(&self, part: usize, tag: SharedBufferTag) {
        let slots = self.shmem.get_slice(self.table_slots);
        let (base, bpp) = self.partition_range(part);
        let mask = bpp - 1;
        let start = (tag.hash_code() as usize) & mask;

        for probe in 0..bpp {
            let idx = base + ((start + probe) & mask);
            // SAFETY: Caller holds `part_lock(part)` in Exclusive mode.
            let entry = unsafe { *slots[idx].data.get() };
            match entry.state {
                ENTRY_EMPTY => return,
                ENTRY_OCCUPIED if entry.tag == tag => {
                    // SAFETY: Caller holds `part_lock(part)` in Exclusive mode.
                    unsafe {
                        (*slots[idx].data.get()).state = ENTRY_TOMBSTONE;
                    }
                    return;
                }
                _ => {}
            }
        }
    }

    fn copy_frame_out_locked(&self, buf_id: usize) -> Page {
        let byte_offset = buf_id * BLCKSZ;
        let mut buf = [0u8; BLCKSZ];
        let src = self.shmem.byte_slice_ptr(self.blocks, byte_offset);
        // SAFETY: Caller holds `desc(buf_id).content_lock`; `byte_offset + BLCKSZ <= blocks.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), BLCKSZ);
        }
        Page::from_bytes(buf)
    }

    fn copy_frame_in_locked(&self, buf_id: usize, page: &Page) {
        let byte_offset = buf_id * BLCKSZ;
        // SAFETY: Caller holds `desc(buf_id).content_lock` in Exclusive mode;
        // `byte_offset + BLCKSZ <= blocks.len()`.
        unsafe {
            let dst = self.shmem.byte_slice_mut_ptr(self.blocks, byte_offset);
            std::ptr::copy_nonoverlapping(page.as_bytes().as_ptr(), dst, BLCKSZ);
        }
    }
}

/// RAII pin on a frame inside [`SharedBufferPool`].
///
/// Automatically decrements the shared descriptor's `refcount` on drop
/// (`ReleaseBuffer`).
pub struct SharedBufferPin<'a> {
    pool: &'a SharedBufferPool<'a>,
    buf_id: usize,
}

impl SharedBufferPin<'_> {
    /// Returns the 0-based `BufferId` of this pinned frame.
    pub const fn buf_id(&self) -> usize {
        self.buf_id
    }

    /// Marks this pinned frame as dirty (`MarkBufferDirty`).
    pub fn mark_dirty(&self) {
        self.pool.desc(self.buf_id).mark_dirty();
    }

    /// Acquires a shared content latch on this frame and copies out its [`Page`].
    pub fn read_page(&self) -> Page {
        self.pool.read_frame_page(self.buf_id)
    }

    /// Acquires an exclusive content latch on this frame (`LockBuffer(..., EXCLUSIVE)`).
    pub fn lock_exclusive(&self) -> ShmemLWLockGuard<'_> {
        self.pool
            .desc(self.buf_id)
            .content_lock
            .acquire_exclusive(self.pool.proc_array)
    }
}

impl Drop for SharedBufferPin<'_> {
    fn drop(&mut self) {
        self.pool.desc(self.buf_id).unpin();
    }
}
