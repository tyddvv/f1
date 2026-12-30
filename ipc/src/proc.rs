//! Shared-memory `ProcArray` and `PGPROC` table
//! (`src/backend/storage/ipc/proc.c` and `procarray.c`).
//!
//! Every OS process attached to the `f1` cluster (the Postmaster in slot `0`
//! and each `fork()`ed client backend worker in slots `1..max_procs`) owns a
//! [`SharedPgProc`] slot in `mmap` shared memory plus a dedicated
//! [`CrossProcSemaphore`] for kernel-blocking lock contention wakeups.

use crate::shmem::{shmem_array_bytes, SharedMemorySegment, ShmemRef, ShmemSlice};
use crate::sync::{CrossProcSemaphore, ShmemSpinLock};
use crate::sys::{self, Pid};
use std::io;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering,
};

/// Sentinel `ProcNumber` indicating "no process" / end of intrusive wait list.
pub const INVALID_PROC_NUMBER: i32 = -1;

/// Reserved `ProcNumber` slot owned by the Postmaster process itself.
pub const POSTMASTER_PROC_NUMBER: usize = 0;

/// Wait state: backend is not waiting on any `ShmemLWLock` (`LW_WS_NOT_WAITING`).
pub const LW_WS_NOT_WAITING: u8 = 0;

/// Wait state: backend is queued on a `ShmemLWLock` wait list (`LW_WS_WAITING`).
pub const LW_WS_WAITING: u8 = 1;

/// Wait state: releaser dequeued this backend and is waking its semaphore
/// (`LW_WS_PENDING_WAKEUP`).
pub const LW_WS_PENDING_WAKEUP: u8 = 2;

/// Maximum UTF-8 byte length stored for a backend's client address.
pub const MAX_CLIENT_ADDR_LEN: usize = 64;

/// Maximum UTF-8 byte length stored for a backend's current query (`pg_stat_activity`).
pub const MAX_QUERY_LEN: usize = 256;

/// Process-local `MyProcNumber` (PostgreSQL `MyProcNumber` global variable).
///
/// Each PostgreSQL backend is a dedicated OS process, so a process-local
/// `AtomicI32` cleanly identifies the calling process's `PGPROC` slot.
static MY_PROC_NUMBER: AtomicI32 = AtomicI32::new(INVALID_PROC_NUMBER);

/// Sets this OS process's bound `ProcNumber` (`MyProcNumber`).
pub fn set_my_proc_number(proc_no: Option<usize>) {
    let val = match proc_no {
        Some(n) => i32::try_from(n).expect("proc_no fits in i32"),
        None => INVALID_PROC_NUMBER,
    };
    MY_PROC_NUMBER.store(val, Ordering::Release);
}

/// Returns this OS process's bound `ProcNumber`, if registered.
pub fn my_proc_number() -> Option<usize> {
    let raw = MY_PROC_NUMBER.load(Ordering::Acquire);
    if raw < 0 {
        None
    } else {
        usize::try_from(raw).ok()
    }
}

/// Role of a process registered in [`SharedProcArray`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ProcRole {
    /// Slot is unused.
    Unused = 0,
    /// Cluster supervisor / connection dispatcher (`Postmaster`).
    Postmaster = 1,
    /// Per-connection client worker process (`Backend`).
    ClientBackend = 2,
    /// Parallel query execution worker (`ParallelWorker`).
    ParallelWorker = 3,
}

impl ProcRole {
    /// Decodes a raw `u8` role tag from shared memory.
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Postmaster,
            2 => Self::ClientBackend,
            3 => Self::ParallelWorker,
            _ => Self::Unused,
        }
    }

    /// Returns a PostgreSQL-style display name (`backend_type` in `pg_stat_activity`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unused => "unused",
            Self::Postmaster => "postmaster",
            Self::ClientBackend => "client backend",
            Self::ParallelWorker => "parallel worker",
        }
    }
}

/// Current execution state of a backend (`state` column in `pg_stat_activity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BackendState {
    /// Slot is unused.
    Unused = 0,
    /// Backend is starting up.
    Starting = 1,
    /// Waiting for the next command from its client.
    Idle = 2,
    /// Actively executing a command / query.
    Active = 3,
    /// Shutting down.
    Exiting = 4,
}

impl BackendState {
    /// Decodes a raw `u8` state tag from shared memory.
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Starting,
            2 => Self::Idle,
            3 => Self::Active,
            4 => Self::Exiting,
            _ => Self::Unused,
        }
    }

    /// Returns a display string matching `pg_stat_activity.state`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unused => "unused",
            Self::Starting => "starting",
            Self::Idle => "idle",
            Self::Active => "active",
            Self::Exiting => "exiting",
        }
    }
}

/// Per-process descriptor stored in `mmap` shared memory (`PGPROC` in
/// `src/include/storage/proc.h`).
#[repr(C, align(128))]
pub struct SharedPgProc {
    /// Whether this slot is currently claimed by a live OS process.
    pub in_use: AtomicBool,
    /// OS process identifier (`getpid()`).
    pub pid: AtomicI32,
    /// 1-based logical backend ID (`slot + 1`).
    pub backend_id: AtomicU32,
    /// Process role ([`ProcRole`]).
    pub role: AtomicU8,
    /// Execution state ([`BackendState`]).
    pub state: AtomicU8,
    /// Current `ShmemLWLock` wait state (`LW_WS_*`).
    pub(crate) lw_waiting: AtomicU8,
    /// Requested `ShmemLWLockMode` encoded as `u8`.
    pub(crate) lw_wait_mode: AtomicU8,
    /// Intrusive next-waiter `ProcNumber` for `ShmemLWLock` wait lists.
    pub(crate) lw_wait_next: AtomicI32,
    /// Active transaction ID (`0` if outside a transaction).
    pub xid: AtomicU64,
    /// Total commands/queries executed by this worker process.
    pub queries_executed: AtomicU64,
    /// Spinlock protecting variable-length diagnostic strings (`client_addr`, `query`).
    meta_lock: ShmemSpinLock,
    client_addr_len: AtomicU8,
    query_len: AtomicU16,
    client_addr: [AtomicU8; MAX_CLIENT_ADDR_LEN],
    query: [AtomicU8; MAX_QUERY_LEN],
}

impl SharedPgProc {
    /// Initializes an unused `SharedPgProc` slot for `slot_index`.
    pub fn new(slot_index: usize) -> Self {
        Self {
            in_use: AtomicBool::new(false),
            pid: AtomicI32::new(0),
            backend_id: AtomicU32::new(u32::try_from(slot_index + 1).expect("slot fits in u32")),
            role: AtomicU8::new(ProcRole::Unused as u8),
            state: AtomicU8::new(BackendState::Unused as u8),
            lw_waiting: AtomicU8::new(LW_WS_NOT_WAITING),
            lw_wait_mode: AtomicU8::new(0),
            lw_wait_next: AtomicI32::new(INVALID_PROC_NUMBER),
            xid: AtomicU64::new(0),
            queries_executed: AtomicU64::new(0),
            meta_lock: ShmemSpinLock::new(),
            client_addr_len: AtomicU8::new(0),
            query_len: AtomicU16::new(0),
            client_addr: std::array::from_fn(|_| AtomicU8::new(0)),
            query: std::array::from_fn(|_| AtomicU8::new(0)),
        }
    }

    /// Updates the client endpoint label displayed in `pg_stat_activity`.
    pub fn set_client_addr(&self, addr: &str) {
        let _guard = self.meta_lock.lock();
        let bytes = addr.as_bytes();
        let len = bytes.len().min(MAX_CLIENT_ADDR_LEN);
        for (dst, src) in self.client_addr.iter().zip(bytes.iter()).take(len) {
            dst.store(*src, Ordering::Relaxed);
        }
        self.client_addr_len
            .store(u8::try_from(len).unwrap_or(0), Ordering::Release);
    }

    /// Updates the current query string and execution state.
    pub fn set_activity(&self, state: BackendState, query: &str) {
        {
            let _guard = self.meta_lock.lock();
            let bytes = query.as_bytes();
            let len = bytes.len().min(MAX_QUERY_LEN);
            for (dst, src) in self.query.iter().zip(bytes.iter()).take(len) {
                dst.store(*src, Ordering::Relaxed);
            }
            self.query_len
                .store(u16::try_from(len).unwrap_or(0), Ordering::Release);
        }
        self.state.store(state as u8, Ordering::Release);
    }

    /// Increments the executed query counter for this backend.
    pub fn record_query_completed(&self) {
        self.queries_executed.fetch_add(1, Ordering::Relaxed);
    }

    fn read_client_addr(&self) -> String {
        let _guard = self.meta_lock.lock();
        let len =
            usize::from(self.client_addr_len.load(Ordering::Acquire)).min(MAX_CLIENT_ADDR_LEN);
        let mut buf = Vec::with_capacity(len);
        for b in self.client_addr.iter().take(len) {
            buf.push(b.load(Ordering::Relaxed));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn read_query(&self) -> String {
        let _guard = self.meta_lock.lock();
        let len = usize::from(self.query_len.load(Ordering::Acquire)).min(MAX_QUERY_LEN);
        let mut buf = Vec::with_capacity(len);
        for b in self.query.iter().take(len) {
            buf.push(b.load(Ordering::Relaxed));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn reset(&self) {
        self.pid.store(0, Ordering::Relaxed);
        self.role.store(ProcRole::Unused as u8, Ordering::Relaxed);
        self.state
            .store(BackendState::Unused as u8, Ordering::Relaxed);
        self.lw_waiting.store(LW_WS_NOT_WAITING, Ordering::Relaxed);
        self.lw_wait_mode.store(0, Ordering::Relaxed);
        self.lw_wait_next
            .store(INVALID_PROC_NUMBER, Ordering::Relaxed);
        self.xid.store(0, Ordering::Relaxed);
        self.queries_executed.store(0, Ordering::Relaxed);
        self.set_client_addr("");
        self.set_activity(BackendState::Unused, "");
        self.in_use.store(false, Ordering::Release);
    }
}

/// Snapshot row returned by [`SharedProcArray::snapshot_activity`]
/// (mirrors `pg_stat_activity`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcActivity {
    /// 0-based `ProcNumber` slot index.
    pub proc_no: usize,
    /// 1-based logical backend ID.
    pub backend_id: u32,
    /// Real OS PID of this worker process.
    pub pid: Pid,
    /// Process role (`postmaster`, `client backend`, `parallel worker`).
    pub role: ProcRole,
    /// Current state (`idle`, `active`, ...).
    pub state: BackendState,
    /// Client socket address (if any).
    pub client_addr: String,
    /// Current or last query string.
    pub query: String,
    /// Cumulative queries executed by this backend.
    pub queries_executed: u64,
}

#[repr(C)]
struct ProcArrayHeader {
    alloc_lock: ShmemSpinLock,
    max_procs: usize,
    active_backends: AtomicU32,
}

/// Computes the shared-memory byte budget needed for a [`SharedProcArray`]
/// with `max_procs` total slots.
pub const fn proc_array_shmem_bytes(max_procs: usize) -> usize {
    shmem_array_bytes::<ProcArrayHeader>(1) + shmem_array_bytes::<SharedPgProc>(max_procs)
}

/// Handle to the shared-memory `ProcArray` plus per-slot OS semaphores.
pub struct SharedProcArray<'a> {
    shmem: &'a SharedMemorySegment,
    header: ShmemRef<ProcArrayHeader>,
    procs: ShmemSlice<SharedPgProc>,
    sems: Vec<CrossProcSemaphore>,
}

impl<'a> SharedProcArray<'a> {
    /// Allocates and initializes a [`SharedProcArray`] inside `shmem` with
    /// `max_procs` slots (slot `0` is reserved for the Postmaster, slots
    /// `1..max_procs` for forked backend workers).
    pub fn init_in_shmem(shmem: &'a SharedMemorySegment, max_procs: usize) -> io::Result<Self> {
        if max_procs < 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "max_procs must be at least 2 (postmaster + >= 1 backend)",
            ));
        }

        let header = shmem.alloc_value(ProcArrayHeader {
            alloc_lock: ShmemSpinLock::new(),
            max_procs,
            active_backends: AtomicU32::new(0),
        })?;
        let procs = shmem.alloc_slice_with(max_procs, SharedPgProc::new)?;

        let mut sems = Vec::with_capacity(max_procs);
        for _ in 0..max_procs {
            sems.push(CrossProcSemaphore::create()?);
        }

        Ok(Self {
            shmem,
            header,
            procs,
            sems,
        })
    }

    /// Returns the total number of `PGPROC` slots (Postmaster + backends).
    pub fn max_procs(&self) -> usize {
        self.shmem.get(self.header).max_procs
    }

    /// Returns the maximum number of concurrent client/parallel worker slots.
    pub fn max_backends(&self) -> usize {
        self.max_procs().saturating_sub(1)
    }

    /// Returns the current number of active non-Postmaster backends.
    pub fn active_backends(&self) -> u32 {
        self.shmem
            .get(self.header)
            .active_backends
            .load(Ordering::Acquire)
    }

    /// Returns a reference to slot `proc_no`.
    pub fn proc(&self, proc_no: usize) -> &SharedPgProc {
        &self.shmem.get_slice(self.procs)[proc_no]
    }

    /// Returns the cross-process semaphore assigned to slot `proc_no`.
    pub fn sem(&self, proc_no: usize) -> &CrossProcSemaphore {
        &self.sems[proc_no]
    }

    /// Registers the Postmaster process in slot [`POSTMASTER_PROC_NUMBER`] (`0`)
    /// and binds `MyProcNumber = 0` in the calling process.
    pub fn register_postmaster(&self) {
        let slot = self.proc(POSTMASTER_PROC_NUMBER);
        slot.in_use.store(true, Ordering::Release);
        slot.pid.store(sys::current_pid(), Ordering::Release);
        slot.role
            .store(ProcRole::Postmaster as u8, Ordering::Release);
        slot.set_client_addr("local");
        slot.set_activity(BackendState::Active, "postmaster ServerLoop");
        set_my_proc_number(Some(POSTMASTER_PROC_NUMBER));
    }

    /// Claims a free `PGPROC` slot (`1..max_procs`) for the calling forked
    /// backend process and binds `MyProcNumber`.
    ///
    /// Returns `None` if all `max_backends` slots are occupied.
    pub fn register_backend(&self, role: ProcRole, client_addr: &str) -> Option<ProcSlotGuard<'_>> {
        let hdr = self.shmem.get(self.header);
        let procs = self.shmem.get_slice(self.procs);
        let _guard = hdr.alloc_lock.lock();

        for (idx, proc_slot) in procs.iter().enumerate().skip(1) {
            if !proc_slot.in_use.load(Ordering::Acquire) {
                self.sems[idx].reset();
                proc_slot.reset();
                proc_slot.in_use.store(true, Ordering::Release);
                proc_slot.pid.store(sys::current_pid(), Ordering::Release);
                proc_slot.role.store(role as u8, Ordering::Release);
                proc_slot.set_client_addr(client_addr);
                proc_slot.set_activity(BackendState::Idle, "");
                hdr.active_backends.fetch_add(1, Ordering::AcqRel);
                set_my_proc_number(Some(idx));
                return Some(ProcSlotGuard {
                    proc_array: self,
                    proc_no: idx,
                });
            }
        }
        None
    }

    /// Releases a `PGPROC` slot cleanly (called by [`ProcSlotGuard::drop`] or
    /// by the Postmaster when reaping an exited child PID).
    pub fn release_slot(&self, proc_no: usize) {
        if proc_no == POSTMASTER_PROC_NUMBER || proc_no >= self.max_procs() {
            return;
        }
        let hdr = self.shmem.get(self.header);
        let _guard = hdr.alloc_lock.lock();
        let slot = self.proc(proc_no);
        if slot.in_use.load(Ordering::Acquire) {
            slot.reset();
            hdr.active_backends.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Finds and releases any `PGPROC` slot still held by `pid` after the OS
    /// process exits (mirrors Postmaster cleanup in `CleanupBackend`).
    pub fn release_by_pid(&self, pid: Pid) {
        let hdr = self.shmem.get(self.header);
        let procs = self.shmem.get_slice(self.procs);
        let _guard = hdr.alloc_lock.lock();
        for slot in procs.iter().skip(1) {
            if slot.in_use.load(Ordering::Acquire) && slot.pid.load(Ordering::Acquire) == pid {
                slot.reset();
                hdr.active_backends.fetch_sub(1, Ordering::AcqRel);
                break;
            }
        }
    }

    /// Captures a `pg_stat_activity`-style snapshot of all active processes in
    /// the cluster.
    pub fn snapshot_activity(&self) -> Vec<ProcActivity> {
        let procs = self.shmem.get_slice(self.procs);
        let mut rows = Vec::new();
        for (idx, slot) in procs.iter().enumerate() {
            if !slot.in_use.load(Ordering::Acquire) {
                continue;
            }
            rows.push(ProcActivity {
                proc_no: idx,
                backend_id: slot.backend_id.load(Ordering::Relaxed),
                pid: slot.pid.load(Ordering::Acquire),
                role: ProcRole::from_u8(slot.role.load(Ordering::Acquire)),
                state: BackendState::from_u8(slot.state.load(Ordering::Acquire)),
                client_addr: slot.read_client_addr(),
                query: slot.read_query(),
                queries_executed: slot.queries_executed.load(Ordering::Relaxed),
            });
        }
        rows
    }

    /// Closes all semaphore pipe FDs owned by this array (called by Postmaster
    /// on shutdown or crash-recovery reset).
    pub fn close_semaphores(&mut self) {
        for sem in self.sems.drain(..) {
            sem.close();
        }
    }
}

/// RAII guard for a registered backend's `PGPROC` slot.
pub struct ProcSlotGuard<'a> {
    proc_array: &'a SharedProcArray<'a>,
    proc_no: usize,
}

impl ProcSlotGuard<'_> {
    /// Returns this backend's 0-based `ProcNumber`.
    pub const fn proc_no(&self) -> usize {
        self.proc_no
    }

    /// Returns this backend's 1-based logical backend ID.
    pub fn backend_id(&self) -> u32 {
        self.proc_array
            .proc(self.proc_no)
            .backend_id
            .load(Ordering::Relaxed)
    }

    /// Updates this backend's state and query string in shared memory.
    pub fn set_activity(&self, state: BackendState, query: &str) {
        self.proc_array
            .proc(self.proc_no)
            .set_activity(state, query);
    }

    /// Increments this backend's executed query counter.
    pub fn record_query_completed(&self) {
        self.proc_array.proc(self.proc_no).record_query_completed();
    }
}

impl Drop for ProcSlotGuard<'_> {
    fn drop(&mut self) {
        self.proc_array.release_slot(self.proc_no);
        set_my_proc_number(None);
    }
}
