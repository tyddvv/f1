//! PostgreSQL-style Intra-Query Parallel Execution across `fork()`ed OS worker
//! processes (`src/backend/access/transam/parallel.c`, `shm_mq.c`, `barrier.c`,
//! `nodeGather.c`, `nodeHash.c`, `nodeAgg.c`).
//!
//! When a client backend (the **Leader**) executes a parallel query:
//! 1. Allocates a per-query Dynamic Shared Memory (`DSM`) [`SharedMemorySegment`]
//!    holding the [`ParallelScanDesc`] atomic block allocator, optional
//!    [`ShmBarrier`] phase barrier, and shared parallel hash table.
//! 2. Creates a streaming POSIX pipe `TupleQueue` per parallel worker.
//! 3. `fork()`s `N` dedicated OS [`ProcRole::ParallelWorker`] processes, each
//!    inheriting the cluster's `SharedBufferPool` + `SharedProcArray` and the
//!    query's `DSM` mapping.
//! 4. Coordinates **Parallel Seq Scan + Gather / Gather Merge**, **2-phase
//!    Partial/Finalize Parallel Aggregation**, and **Barrier-Synchronized
//!    Shared Parallel Hash Join** across those real OS worker processes, then
//!    reaps every worker via `waitpid`.

use crate::proc::{BackendState, ProcRole, SharedProcArray};
use crate::shared_buffer::{SharedBufferError, SharedBufferPool};
use crate::shmem::{shmem_array_bytes, SharedMemorySegment, ShmemRef, ShmemSlice};
use crate::sync::{CrossProcSemaphore, ShmemSpinLock};
use crate::sys::{self, ForkResult, Pid};
use disk_manager::{DiskManager, ForkNumber, ItemPointer, RelFileLocator};
use std::cell::UnsafeCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_int;
use std::io;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Maximum key byte length stored inline in a shared parallel hash-join entry.
pub const PHJ_MAX_KEY_LEN: usize = 64;

/// Maximum payload byte length stored inline in a shared parallel hash-join entry.
pub const PHJ_MAX_VAL_LEN: usize = 192;

/// Number of lock-striped buckets in the shared parallel hash table.
pub const PHJ_DEFAULT_BUCKETS: usize = 256;

/// Lock-free atomic block allocator stored in `DSM` shared memory
/// (`ParallelBlockTableScanDescData` / `table_block_parallelscan_nextpage`).
#[repr(C, align(128))]
pub struct ParallelScanDesc {
    next_block: AtomicU32,
    total_blocks: u32,
    chunk_size: u32,
    blocks_claimed: AtomicU32,
    tuples_scanned: AtomicU64,
}

impl ParallelScanDesc {
    /// Initializes a scan descriptor covering blocks `0..total_blocks`.
    pub const fn new(total_blocks: u32, chunk_size: u32) -> Self {
        Self {
            next_block: AtomicU32::new(0),
            total_blocks,
            chunk_size: if chunk_size == 0 { 1 } else { chunk_size },
            blocks_claimed: AtomicU32::new(0),
            tuples_scanned: AtomicU64::new(0),
        }
    }

    /// Atomically claims the next contiguous `[start, end)` block range for
    /// the calling parallel worker OS process.
    pub fn claim_next_chunk(&self) -> Option<(u32, u32)> {
        let start = self.next_block.fetch_add(self.chunk_size, Ordering::AcqRel);
        if start >= self.total_blocks {
            return None;
        }
        let end = start.saturating_add(self.chunk_size).min(self.total_blocks);
        self.blocks_claimed
            .fetch_add(end - start, Ordering::Relaxed);
        Some((start, end))
    }

    /// Records `count` tuples scanned by a worker.
    pub fn record_tuples(&self, count: u64) {
        self.tuples_scanned.fetch_add(count, Ordering::Relaxed);
    }

    /// Returns total blocks in the relation.
    pub const fn total_blocks(&self) -> u32 {
        self.total_blocks
    }

    /// Returns total blocks claimed across all workers.
    pub fn blocks_claimed(&self) -> u32 {
        self.blocks_claimed.load(Ordering::Acquire)
    }

    /// Returns total tuples scanned across all workers.
    pub fn tuples_scanned(&self) -> u64 {
        self.tuples_scanned.load(Ordering::Acquire)
    }
}

/// Cross-process phase barrier in `DSM` shared memory (`src/backend/storage/ipc/barrier.c`).
///
/// Used by PostgreSQL's Shared Parallel Hash Join so all `fork()`ed workers
/// complete `PHJ_BUILD_HASH_INNERS` before any worker begins `PHJ_PROBE`.
#[repr(C, align(128))]
pub struct ShmBarrierState {
    lock: ShmemSpinLock,
    participants: u32,
    arrived: AtomicU32,
    phase: AtomicU32,
}

/// Handle pairing [`ShmBarrierState`] in `DSM` with per-worker wakeup pipes.
pub struct ShmBarrier<'a> {
    shmem: &'a SharedMemorySegment,
    state: ShmemRef<ShmBarrierState>,
    wake_sems: Vec<CrossProcSemaphore>,
}

impl<'a> ShmBarrier<'a> {
    /// Initializes a cross-process barrier for `participants` parallel workers.
    pub fn init_in_shmem(shmem: &'a SharedMemorySegment, participants: u32) -> io::Result<Self> {
        let state = shmem.alloc_value(ShmBarrierState {
            lock: ShmemSpinLock::new(),
            participants: participants.max(1),
            arrived: AtomicU32::new(0),
            phase: AtomicU32::new(0),
        })?;
        let mut wake_sems = Vec::with_capacity(participants.max(1) as usize);
        for _ in 0..participants.max(1) {
            wake_sems.push(CrossProcSemaphore::create()?);
        }
        Ok(Self {
            shmem,
            state,
            wake_sems,
        })
    }

    /// Arrives at the barrier for `worker_idx` (`0..participants`) and blocks
    /// at 0% CPU until all `participants` OS processes have arrived.
    ///
    /// Returns the new phase number (`1`, `2`, ...).
    pub fn arrive_and_wait(&self, worker_idx: usize) -> u32 {
        let st = self.shmem.get(self.state);
        let guard = st.lock.lock();
        let arrived = st.arrived.fetch_add(1, Ordering::AcqRel) + 1;
        if arrived == st.participants {
            st.arrived.store(0, Ordering::Release);
            let next_phase = st.phase.fetch_add(1, Ordering::AcqRel) + 1;
            drop(guard);
            for (idx, sem) in self.wake_sems.iter().enumerate() {
                if idx != worker_idx {
                    sem.unlock();
                }
            }
            next_phase
        } else {
            let my_phase = st.phase.load(Ordering::Acquire);
            drop(guard);
            self.wake_sems[worker_idx].lock();
            my_phase + 1
        }
    }

    /// Closes all pipe FDs owned by the barrier (called by Leader after reaping).
    pub fn close(self) {
        for sem in self.wake_sems {
            sem.close();
        }
    }
}

/// Streaming cross-process tuple queue (`shm_mq.c` equivalent) backed by a
/// POSIX pipe carrying length-prefixed binary frames (`u32 len` + `payload`).
struct TupleQueue {
    read_fd: c_int,
    write_fd: c_int,
}

impl TupleQueue {
    fn create() -> io::Result<Self> {
        let (read_fd, write_fd) = sys::create_pipe()?;
        Ok(Self { read_fd, write_fd })
    }

    fn close_read(&self) {
        let _ = sys::close_fd(self.read_fd);
    }

    fn close_write(&self) {
        let _ = sys::close_fd(self.write_fd);
    }

    fn send_frame(&self, payload: &[u8]) -> io::Result<()> {
        let len = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
        write_all_fd(self.write_fd, &len.to_le_bytes())?;
        write_all_fd(self.write_fd, payload)?;
        Ok(())
    }

    fn recv_frame(&self) -> io::Result<Option<Vec<u8>>> {
        let mut hdr = [0u8; 4];
        let got = read_exact_or_eof(self.read_fd, &mut hdr)?;
        if !got {
            return Ok(None);
        }
        let len = u32::from_le_bytes(hdr) as usize;
        let mut buf = vec![0u8; len];
        if len > 0 && !read_exact_or_eof(self.read_fd, &mut buf)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated tuple queue frame from parallel worker",
            ));
        }
        Ok(Some(buf))
    }
}

fn write_all_fd(fd: c_int, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = sys::write_fd(fd, buf)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "short write to TupleQueue pipe",
            ));
        }
        buf = &buf[n..];
    }
    Ok(())
}

fn read_exact_or_eof(fd: c_int, buf: &mut [u8]) -> io::Result<bool> {
    let mut offset = 0usize;
    while offset < buf.len() {
        let n = sys::read_fd(fd, &mut buf[offset..])?;
        if n == 0 {
            if offset == 0 {
                return Ok(false);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF mid-frame in TupleQueue",
            ));
        }
        offset += n;
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// 1. Multi-Process Parallel Seq Scan + Gather / Gather Merge
// ---------------------------------------------------------------------------

/// Result of a multi-process [`parallel_seq_scan`].
#[derive(Debug, Clone)]
pub struct ParallelScanResult {
    /// Gathered `(ctid, payload)` tuples from all parallel worker OS processes.
    pub rows: Vec<(ItemPointer, Vec<u8>)>,
    /// Number of `fork()`ed OS worker processes launched.
    pub workers_used: usize,
    /// Real OS PIDs of the spawned parallel worker processes.
    pub worker_pids: Vec<Pid>,
    /// Total 8 KiB blocks in the scanned relation.
    pub total_blocks: u32,
    /// Total tuples scanned across all workers (before filtering).
    pub tuples_scanned: u64,
}

/// Runs a PostgreSQL-style **Parallel Sequential Scan + Gather** across
/// `num_workers` `fork()`ed OS worker processes sharing `buf_pool` and a
/// per-query `DSM` [`ParallelScanDesc`].
///
/// If `gather_merge` is `true`, the Leader performs a **Gather Merge**
/// (`nodeGatherMerge.c`), ordering gathered tuples by `(block, offset)`.
pub fn parallel_seq_scan(
    disk: &DiskManager,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
    locator: RelFileLocator,
    num_workers: usize,
    filter_substr: Option<&str>,
    gather_merge: bool,
) -> Result<ParallelScanResult, SharedBufferError> {
    if !disk.exists(locator, ForkNumber::Main) {
        return Ok(ParallelScanResult {
            rows: Vec::new(),
            workers_used: 0,
            worker_pids: Vec::new(),
            total_blocks: 0,
            tuples_scanned: 0,
        });
    }

    let total_blocks = disk.nblocks(locator, ForkNumber::Main)?;
    if total_blocks == 0 {
        return Ok(ParallelScanResult {
            rows: Vec::new(),
            workers_used: 0,
            worker_pids: Vec::new(),
            total_blocks: 0,
            tuples_scanned: 0,
        });
    }

    let workers = num_workers.max(1).min(total_blocks as usize);
    let dsm_bytes = 32 * 1024 + shmem_array_bytes::<ParallelScanDesc>(1);
    let dsm = SharedMemorySegment::create(dsm_bytes)?;
    let scan_ref = dsm.alloc_value(ParallelScanDesc::new(total_blocks, 1))?;

    let mut queues = Vec::with_capacity(workers);
    for _ in 0..workers {
        queues.push(TupleQueue::create()?);
    }

    let pg_data = disk.pg_data().to_path_buf();
    let filter_bytes = filter_substr.map(|s| s.as_bytes().to_vec());
    let mut worker_pids = Vec::with_capacity(workers);

    for worker_idx in 0..workers {
        // SAFETY: Leader backend is single-threaded; forked parallel worker
        // exits via `sys::exit_process` without unwinding into Leader state.
        match unsafe { sys::fork_process() }? {
            ForkResult::Parent { child_pid } => {
                queues[worker_idx].close_write();
                worker_pids.push(child_pid);
            }
            ForkResult::Child => {
                for (idx, q) in queues.iter().enumerate() {
                    q.close_read();
                    if idx != worker_idx {
                        q.close_write();
                    }
                }
                let code = run_parallel_scan_worker(
                    &pg_data,
                    proc_array,
                    buf_pool,
                    locator,
                    dsm.get(scan_ref),
                    &queues[worker_idx],
                    filter_bytes.as_deref(),
                );
                queues[worker_idx].close_write();
                sys::exit_process(code);
            }
        }
    }

    // Leader Gather loop: drain all worker TupleQueues.
    let mut rows = Vec::new();
    for q in &queues {
        while let Some(frame) = q.recv_frame()? {
            if frame.len() >= 6 {
                let block = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                let offset = u16::from_le_bytes([frame[4], frame[5]]);
                rows.push((ItemPointer { block, offset }, frame[6..].to_vec()));
            }
        }
        q.close_read();
    }

    reap_workers(&worker_pids, proc_array)?;

    if gather_merge {
        rows.sort_by_key(|(ctid, _)| (ctid.block, ctid.offset));
    }

    let tuples_scanned = dsm.get(scan_ref).tuples_scanned();
    Ok(ParallelScanResult {
        rows,
        workers_used: workers,
        worker_pids,
        total_blocks,
        tuples_scanned,
    })
}

fn run_parallel_scan_worker(
    pg_data: &std::path::Path,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
    locator: RelFileLocator,
    scan_desc: &ParallelScanDesc,
    queue: &TupleQueue,
    filter_bytes: Option<&[u8]>,
) -> i32 {
    let slot = proc_array.register_backend(ProcRole::ParallelWorker, "parallel-scan");
    if let Some(ref g) = slot {
        g.set_activity(BackendState::Active, "Parallel Seq Scan");
    }

    let worker_disk = DiskManager::new(pg_data);
    while let Some((start, end)) = scan_desc.claim_next_chunk() {
        for block in start..end {
            let Ok(pin) = buf_pool.read_buffer(&worker_disk, locator, ForkNumber::Main, block)
            else {
                return 1;
            };
            let page = pin.read_page();
            let items = page.items();
            scan_desc.record_tuples(items.len() as u64);
            for (offset, bytes) in items {
                if let Some(needle) = filter_bytes {
                    if !contains_subslice(bytes, needle) {
                        continue;
                    }
                }
                let mut frame = Vec::with_capacity(6 + bytes.len());
                frame.extend_from_slice(&block.to_le_bytes());
                frame.extend_from_slice(&offset.to_le_bytes());
                frame.extend_from_slice(bytes);
                if queue.send_frame(&frame).is_err() {
                    return 1;
                }
            }
        }
    }

    drop(slot);
    0
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

// ---------------------------------------------------------------------------
// 2. Multi-Process 2-Phase Parallel Aggregation (Partial -> Gather -> Finalize)
// ---------------------------------------------------------------------------

/// Partial / finalized per-group aggregate statistics (`COUNT`, `SUM`, `MIN`, `MAX`, `AVG`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupAggStats {
    /// Group key string (e.g. `"sales"`).
    pub group: String,
    /// Number of rows in this group.
    pub count: u64,
    /// Exact integer sum of values in this group.
    pub sum: i64,
    /// Minimum value observed in this group.
    pub min: i64,
    /// Maximum value observed in this group.
    pub max: i64,
}

impl GroupAggStats {
    fn single(group: String, val: i64) -> Self {
        Self {
            group,
            count: 1,
            sum: val,
            min: val,
            max: val,
        }
    }

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.sum += other.sum;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    fn encode(&self) -> Vec<u8> {
        let key_bytes = self.group.as_bytes();
        let mut out = Vec::with_capacity(2 + key_bytes.len() + 32);
        let key_len = u16::try_from(key_bytes.len()).unwrap_or(u16::MAX);
        out.extend_from_slice(&key_len.to_le_bytes());
        out.extend_from_slice(&key_bytes[..usize::from(key_len)]);
        out.extend_from_slice(&self.count.to_le_bytes());
        out.extend_from_slice(&self.sum.to_le_bytes());
        out.extend_from_slice(&self.min.to_le_bytes());
        out.extend_from_slice(&self.max.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 2 {
            return None;
        }
        let key_len = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        if bytes.len() < 2 + key_len + 32 {
            return None;
        }
        let group = String::from_utf8_lossy(&bytes[2..2 + key_len]).into_owned();
        let rest = &bytes[2 + key_len..];
        let count = u64::from_le_bytes(rest[0..8].try_into().ok()?);
        let sum = i64::from_le_bytes(rest[8..16].try_into().ok()?);
        let min = i64::from_le_bytes(rest[16..24].try_into().ok()?);
        let max = i64::from_le_bytes(rest[24..32].try_into().ok()?);
        Some(Self {
            group,
            count,
            sum,
            min,
            max,
        })
    }
}

/// Result of a multi-process [`parallel_aggregate`].
#[derive(Debug, Clone)]
pub struct ParallelAggResult {
    /// Finalized per-group aggregates sorted by group key.
    pub groups: Vec<GroupAggStats>,
    /// Number of `fork()`ed OS worker processes launched.
    pub workers_used: usize,
    /// Real OS PIDs of the spawned parallel worker processes.
    pub worker_pids: Vec<Pid>,
    /// Total tuples scanned across all workers.
    pub tuples_scanned: u64,
}

/// Runs PostgreSQL-style **2-Phase Parallel Aggregation** (`Partial HashAggregate`
/// in `fork()`ed OS workers → `Gather` → `Finalize HashAggregate` in Leader)
/// over tuples formatted as `"<group>:<i64_value>"`.
pub fn parallel_aggregate(
    disk: &DiskManager,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
    locator: RelFileLocator,
    num_workers: usize,
) -> Result<ParallelAggResult, SharedBufferError> {
    if !disk.exists(locator, ForkNumber::Main) {
        return Ok(ParallelAggResult {
            groups: Vec::new(),
            workers_used: 0,
            worker_pids: Vec::new(),
            tuples_scanned: 0,
        });
    }

    let total_blocks = disk.nblocks(locator, ForkNumber::Main)?;
    if total_blocks == 0 {
        return Ok(ParallelAggResult {
            groups: Vec::new(),
            workers_used: 0,
            worker_pids: Vec::new(),
            tuples_scanned: 0,
        });
    }

    let workers = num_workers.max(1).min(total_blocks as usize);
    let dsm_bytes = 32 * 1024 + shmem_array_bytes::<ParallelScanDesc>(1);
    let dsm = SharedMemorySegment::create(dsm_bytes)?;
    let scan_ref = dsm.alloc_value(ParallelScanDesc::new(total_blocks, 1))?;

    let mut queues = Vec::with_capacity(workers);
    for _ in 0..workers {
        queues.push(TupleQueue::create()?);
    }

    let pg_data = disk.pg_data().to_path_buf();
    let mut worker_pids = Vec::with_capacity(workers);

    for worker_idx in 0..workers {
        // SAFETY: Leader backend is single-threaded; forked parallel worker
        // terminates via `sys::exit_process`.
        match unsafe { sys::fork_process() }? {
            ForkResult::Parent { child_pid } => {
                queues[worker_idx].close_write();
                worker_pids.push(child_pid);
            }
            ForkResult::Child => {
                for (idx, q) in queues.iter().enumerate() {
                    q.close_read();
                    if idx != worker_idx {
                        q.close_write();
                    }
                }
                let code = run_partial_agg_worker(
                    &pg_data,
                    proc_array,
                    buf_pool,
                    locator,
                    dsm.get(scan_ref),
                    &queues[worker_idx],
                );
                queues[worker_idx].close_write();
                sys::exit_process(code);
            }
        }
    }

    // Phase 2 (Leader Finalize Aggregate): merge partial states from all OS workers.
    let mut final_groups: BTreeMap<String, GroupAggStats> = BTreeMap::new();
    for q in &queues {
        while let Some(frame) = q.recv_frame()? {
            if let Some(partial) = GroupAggStats::decode(&frame) {
                final_groups
                    .entry(partial.group.clone())
                    .and_modify(|existing| existing.merge(&partial))
                    .or_insert(partial);
            }
        }
        q.close_read();
    }

    reap_workers(&worker_pids, proc_array)?;

    Ok(ParallelAggResult {
        groups: final_groups.into_values().collect(),
        workers_used: workers,
        worker_pids,
        tuples_scanned: dsm.get(scan_ref).tuples_scanned(),
    })
}

fn run_partial_agg_worker(
    pg_data: &std::path::Path,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
    locator: RelFileLocator,
    scan_desc: &ParallelScanDesc,
    queue: &TupleQueue,
) -> i32 {
    let slot = proc_array.register_backend(ProcRole::ParallelWorker, "parallel-agg");
    if let Some(ref g) = slot {
        g.set_activity(BackendState::Active, "Partial HashAggregate");
    }

    let worker_disk = DiskManager::new(pg_data);
    let mut local: HashMap<String, GroupAggStats> = HashMap::new();

    while let Some((start, end)) = scan_desc.claim_next_chunk() {
        for block in start..end {
            let Ok(pin) = buf_pool.read_buffer(&worker_disk, locator, ForkNumber::Main, block)
            else {
                return 1;
            };
            let page = pin.read_page();
            let items = page.items();
            scan_desc.record_tuples(items.len() as u64);
            for (_, bytes) in items {
                let text = String::from_utf8_lossy(bytes);
                if let Some((grp, val_str)) = text.split_once(':') {
                    if let Ok(val) = val_str.trim().parse::<i64>() {
                        let key = grp.trim().to_string();
                        local
                            .entry(key.clone())
                            .and_modify(|st| {
                                st.count += 1;
                                st.sum += val;
                                st.min = st.min.min(val);
                                st.max = st.max.max(val);
                            })
                            .or_insert_with(|| GroupAggStats::single(key, val));
                    }
                }
            }
        }
    }

    for stats in local.values() {
        if queue.send_frame(&stats.encode()).is_err() {
            return 1;
        }
    }

    drop(slot);
    0
}

// ---------------------------------------------------------------------------
// 3. Multi-Process Shared Parallel Hash Join (Build -> Barrier -> Probe -> Gather)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
#[repr(C)]
struct PhjEntryData {
    occupied: u8,
    key_len: u8,
    val_len: u8,
    next: i32,
    key: [u8; PHJ_MAX_KEY_LEN],
    val: [u8; PHJ_MAX_VAL_LEN],
}

impl Default for PhjEntryData {
    fn default() -> Self {
        Self {
            occupied: 0,
            key_len: 0,
            val_len: 0,
            next: -1,
            key: [0u8; PHJ_MAX_KEY_LEN],
            val: [0u8; PHJ_MAX_VAL_LEN],
        }
    }
}

#[repr(C)]
struct PhjEntry {
    data: UnsafeCell<PhjEntryData>,
}

// SAFETY: Entries are written exclusively during `PHJ_BUILD_HASH_INNERS` under
// bucket spinlock + atomic allocator, then read-only after `ShmBarrier`.
unsafe impl Sync for PhjEntry {}

#[repr(C)]
struct PhjBucket {
    lock: ShmemSpinLock,
    head: UnsafeCell<i32>,
}

// SAFETY: `head` is mutated strictly under `lock` during build, read-only after barrier.
unsafe impl Sync for PhjBucket {}

#[repr(C, align(128))]
struct PhjTableHeader {
    num_buckets: usize,
    max_entries: usize,
    next_entry: AtomicU32,
}

struct SharedParallelHashTable<'a> {
    shmem: &'a SharedMemorySegment,
    hdr: ShmemRef<PhjTableHeader>,
    buckets: ShmemSlice<PhjBucket>,
    entries: ShmemSlice<PhjEntry>,
}

impl<'a> SharedParallelHashTable<'a> {
    const fn required_bytes(num_buckets: usize, max_entries: usize) -> usize {
        shmem_array_bytes::<PhjTableHeader>(1)
            + shmem_array_bytes::<PhjBucket>(num_buckets)
            + shmem_array_bytes::<PhjEntry>(max_entries)
    }

    fn init_in_shmem(
        shmem: &'a SharedMemorySegment,
        num_buckets: usize,
        max_entries: usize,
    ) -> io::Result<Self> {
        let hdr = shmem.alloc_value(PhjTableHeader {
            num_buckets,
            max_entries,
            next_entry: AtomicU32::new(0),
        })?;
        let buckets = shmem.alloc_slice_with(num_buckets, |_| PhjBucket {
            lock: ShmemSpinLock::new(),
            head: UnsafeCell::new(-1),
        })?;
        let entries = shmem.alloc_slice_with(max_entries, |_| PhjEntry {
            data: UnsafeCell::new(PhjEntryData::default()),
        })?;
        Ok(Self {
            shmem,
            hdr,
            buckets,
            entries,
        })
    }

    fn insert(&self, key: &[u8], val: &[u8]) -> bool {
        let hdr = self.shmem.get(self.hdr);
        let idx = self
            .shmem
            .get(self.hdr)
            .next_entry
            .fetch_add(1, Ordering::AcqRel) as usize;
        if idx >= hdr.max_entries {
            return false;
        }
        let entries = self.shmem.get_slice(self.entries);
        let buckets = self.shmem.get_slice(self.buckets);

        let klen = key.len().min(PHJ_MAX_KEY_LEN);
        let vlen = val.len().min(PHJ_MAX_VAL_LEN);
        let mut entry = PhjEntryData {
            occupied: 1,
            key_len: u8::try_from(klen).unwrap_or(0),
            val_len: u8::try_from(vlen).unwrap_or(0),
            next: -1,
            key: [0u8; PHJ_MAX_KEY_LEN],
            val: [0u8; PHJ_MAX_VAL_LEN],
        };
        entry.key[..klen].copy_from_slice(&key[..klen]);
        entry.val[..vlen].copy_from_slice(&val[..vlen]);

        let b_idx = fnv1a_bytes(&key[..klen]) as usize % hdr.num_buckets;
        let bucket = &buckets[b_idx];
        let _guard = bucket.lock.lock();
        // SAFETY: Protected by `bucket.lock` during build phase; `idx` is uniquely
        // owned via atomic `next_entry.fetch_add(1)`.
        unsafe {
            entry.next = *bucket.head.get();
            *entries[idx].data.get() = entry;
            *bucket.head.get() = i32::try_from(idx).expect("entry index fits in i32");
        }
        true
    }

    /// Lock-free probe of the shared hash table (valid strictly after the
    /// cross-process [`ShmBarrier`] completes the build phase).
    fn probe(&self, key: &[u8]) -> Vec<Vec<u8>> {
        let hdr = self.shmem.get(self.hdr);
        let entries = self.shmem.get_slice(self.entries);
        let buckets = self.shmem.get_slice(self.buckets);
        let klen = key.len().min(PHJ_MAX_KEY_LEN);
        let b_idx = fnv1a_bytes(&key[..klen]) as usize % hdr.num_buckets;

        let mut matches = Vec::new();
        // SAFETY: Build phase completed before the `ShmBarrier`; table is immutable during probe.
        let mut cur = unsafe { *buckets[b_idx].head.get() };
        while cur >= 0 {
            let idx = usize::try_from(cur).expect("valid entry idx");
            // SAFETY: Immutable during probe phase.
            let e = unsafe { *entries[idx].data.get() };
            if e.occupied == 1 && e.key[..usize::from(e.key_len)] == key[..klen] {
                matches.push(e.val[..usize::from(e.val_len)].to_vec());
            }
            cur = e.next;
        }
        matches
    }
}

fn fnv1a_bytes(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Result of a multi-process [`parallel_hash_join`].
#[derive(Debug, Clone)]
pub struct ParallelHashJoinResult {
    /// Joined rows `(join_key, outer_val, inner_val)`.
    pub rows: Vec<(String, String, String)>,
    /// Number of `fork()`ed OS worker processes launched.
    pub workers_used: usize,
    /// Real OS PIDs of the spawned parallel worker processes.
    pub worker_pids: Vec<Pid>,
    /// Total inner (build) tuples scanned across all workers.
    pub build_tuples: u64,
    /// Total outer (probe) tuples scanned across all workers.
    pub probe_tuples: u64,
}

/// Runs PostgreSQL's **Shared Parallel Hash Join** (`PHJ_BUILD_HASH_INNERS` →
/// [`ShmBarrier`] → `PHJ_PROBE` → `Gather`) across `num_workers` `fork()`ed OS
/// worker processes over `"<key>:<value>"` tuples.
pub fn parallel_hash_join(
    disk: &DiskManager,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
    outer_locator: RelFileLocator,
    inner_locator: RelFileLocator,
    num_workers: usize,
) -> Result<ParallelHashJoinResult, SharedBufferError> {
    if !disk.exists(outer_locator, ForkNumber::Main)
        || !disk.exists(inner_locator, ForkNumber::Main)
    {
        return Ok(ParallelHashJoinResult {
            rows: Vec::new(),
            workers_used: 0,
            worker_pids: Vec::new(),
            build_tuples: 0,
            probe_tuples: 0,
        });
    }

    let outer_blocks = disk.nblocks(outer_locator, ForkNumber::Main)?;
    let inner_blocks = disk.nblocks(inner_locator, ForkNumber::Main)?;
    if outer_blocks == 0 || inner_blocks == 0 {
        return Ok(ParallelHashJoinResult {
            rows: Vec::new(),
            workers_used: 0,
            worker_pids: Vec::new(),
            build_tuples: 0,
            probe_tuples: 0,
        });
    }

    let workers = num_workers
        .max(1)
        .min(outer_blocks.max(inner_blocks) as usize);
    let max_entries = ((inner_blocks as usize) * 256).clamp(1024, 32_768);
    let dsm_bytes = 64 * 1024
        + shmem_array_bytes::<ParallelScanDesc>(2)
        + shmem_array_bytes::<ShmBarrierState>(1)
        + SharedParallelHashTable::required_bytes(PHJ_DEFAULT_BUCKETS, max_entries);

    let dsm = SharedMemorySegment::create(dsm_bytes)?;
    let inner_scan_ref = dsm.alloc_value(ParallelScanDesc::new(inner_blocks, 1))?;
    let outer_scan_ref = dsm.alloc_value(ParallelScanDesc::new(outer_blocks, 1))?;
    let barrier =
        ShmBarrier::init_in_shmem(&dsm, u32::try_from(workers).expect("workers fits in u32"))?;
    let hash_table =
        SharedParallelHashTable::init_in_shmem(&dsm, PHJ_DEFAULT_BUCKETS, max_entries)?;

    let mut queues = Vec::with_capacity(workers);
    for _ in 0..workers {
        queues.push(TupleQueue::create()?);
    }

    let pg_data = disk.pg_data().to_path_buf();
    let mut worker_pids = Vec::with_capacity(workers);

    for worker_idx in 0..workers {
        // SAFETY: Leader backend is single-threaded; forked parallel worker
        // terminates via `sys::exit_process`.
        match unsafe { sys::fork_process() }? {
            ForkResult::Parent { child_pid } => {
                queues[worker_idx].close_write();
                worker_pids.push(child_pid);
            }
            ForkResult::Child => {
                for (idx, q) in queues.iter().enumerate() {
                    q.close_read();
                    if idx != worker_idx {
                        q.close_write();
                    }
                }
                let code = run_parallel_hash_join_worker(
                    worker_idx,
                    &pg_data,
                    proc_array,
                    buf_pool,
                    outer_locator,
                    inner_locator,
                    dsm.get(inner_scan_ref),
                    dsm.get(outer_scan_ref),
                    &barrier,
                    &hash_table,
                    &queues[worker_idx],
                );
                queues[worker_idx].close_write();
                sys::exit_process(code);
            }
        }
    }

    let mut rows = Vec::new();
    for q in &queues {
        while let Some(frame) = q.recv_frame()? {
            if let Ok(line) = String::from_utf8(frame) {
                let mut parts = line.splitn(3, '\t');
                if let (Some(k), Some(ov), Some(iv)) = (parts.next(), parts.next(), parts.next()) {
                    rows.push((k.to_string(), ov.to_string(), iv.to_string()));
                }
            }
        }
        q.close_read();
    }

    reap_workers(&worker_pids, proc_array)?;
    barrier.close();

    Ok(ParallelHashJoinResult {
        rows,
        workers_used: workers,
        worker_pids,
        build_tuples: dsm.get(inner_scan_ref).tuples_scanned(),
        probe_tuples: dsm.get(outer_scan_ref).tuples_scanned(),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_parallel_hash_join_worker(
    worker_idx: usize,
    pg_data: &std::path::Path,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
    outer_locator: RelFileLocator,
    inner_locator: RelFileLocator,
    inner_scan: &ParallelScanDesc,
    outer_scan: &ParallelScanDesc,
    barrier: &ShmBarrier<'_>,
    hash_table: &SharedParallelHashTable<'_>,
    queue: &TupleQueue,
) -> i32 {
    let slot = proc_array.register_backend(ProcRole::ParallelWorker, "parallel-hash-join");
    if let Some(ref g) = slot {
        g.set_activity(BackendState::Active, "Parallel Hash Build");
    }

    let worker_disk = DiskManager::new(pg_data);

    // Phase 1: `PHJ_BUILD_HASH_INNERS` — all workers build the shared hash table concurrently.
    while let Some((start, end)) = inner_scan.claim_next_chunk() {
        for block in start..end {
            let Ok(pin) =
                buf_pool.read_buffer(&worker_disk, inner_locator, ForkNumber::Main, block)
            else {
                return 1;
            };
            let page = pin.read_page();
            let items = page.items();
            inner_scan.record_tuples(items.len() as u64);
            for (_, bytes) in items {
                let text = String::from_utf8_lossy(bytes);
                if let Some((k, v)) = text.split_once(':') {
                    let _ = hash_table.insert(k.trim().as_bytes(), v.trim().as_bytes());
                }
            }
        }
    }

    // Barrier: wait until EVERY parallel worker process has finished building.
    let _phase = barrier.arrive_and_wait(worker_idx);

    if let Some(ref g) = slot {
        g.set_activity(BackendState::Active, "Parallel Hash Probe");
    }

    // Phase 2: `PHJ_PROBE` — all workers scan outer relation & probe lock-free!
    while let Some((start, end)) = outer_scan.claim_next_chunk() {
        for block in start..end {
            let Ok(pin) =
                buf_pool.read_buffer(&worker_disk, outer_locator, ForkNumber::Main, block)
            else {
                return 1;
            };
            let page = pin.read_page();
            let items = page.items();
            outer_scan.record_tuples(items.len() as u64);
            for (_, bytes) in items {
                let text = String::from_utf8_lossy(bytes);
                if let Some((k, outer_val)) = text.split_once(':') {
                    let key_trimmed = k.trim();
                    let matches = hash_table.probe(key_trimmed.as_bytes());
                    for inner_val in matches {
                        let inner_str = String::from_utf8_lossy(&inner_val);
                        let joined = format!("{key_trimmed}\t{}\t{inner_str}", outer_val.trim());
                        if queue.send_frame(joined.as_bytes()).is_err() {
                            return 1;
                        }
                    }
                }
            }
        }
    }

    drop(slot);
    0
}

fn reap_workers(worker_pids: &[Pid], proc_array: &SharedProcArray<'_>) -> io::Result<()> {
    for &pid in worker_pids {
        let (_, status) = sys::waitpid_blocking(pid)?;
        proc_array.release_by_pid(pid);
        if !status.is_clean_exit() {
            return Err(io::Error::other(format!(
                "parallel worker pid={pid} exited abnormally: {status:?}"
            )));
        }
    }
    Ok(())
}
