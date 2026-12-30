//! PostgreSQL-style Process-per-Worker IPC, anonymous `mmap` shared memory,
//! cross-process synchronization, shared buffer pool, and `Postmaster` server.
//!
//! This crate is the **only** crate in the `f1` workspace permitted to invoke
//! POSIX syscalls (`mmap`, `fork`, `waitpid`, `pipe`, `poll`, `kill`, `signal`)
//! directly behind safe Rust APIs. All other workspace crates retain
//! `unsafe_code = "forbid"`.
//!
//! ## Modules
//! - [`sys`] — minimal zero-dependency POSIX syscall wrappers (macOS & Linux).
//! - [`shmem`] — `mmap(MAP_SHARED | MAP_ANON)` shared memory segment and
//!   cache-line aligned bump allocator (`shmem.c` / `sysv_shmem.c`).
//! - [`sync`] — cross-process [`ShmemSpinLock`], [`CrossProcSemaphore`], and
//!   128-byte padded [`ShmemLWLock`] with intrusive shared-memory wait lists
//!   (`s_lock.c`, `pg_sema.h`, `lwlock.c`).
//! - [`proc`] — shared-memory [`SharedProcArray`] and [`SharedPgProc`] slots
//!   (`proc.c` / `procarray.c`, powering `pg_stat_activity`).
//! - [`shared_buffer`] — shared-memory [`SharedBufferPool`] (`BufferBlocks`,
//!   `BufferDesc`, partitioned `BufTable`, clock-sweep `StrategyControl`).
//! - [`backend`] — per-connection `fork()`ed worker session (`postgres.c`).
//! - [`postmaster`] — single-threaded `Postmaster` supervisor, `postmaster.pid`
//!   lockfile, `fork()`-per-connection dispatcher, and `HandleChildCrash`
//!   shared-memory recovery (`postmaster.c`).

pub mod backend;
pub mod parallel;
pub mod postmaster;
pub mod proc;
pub mod shared_buffer;
pub mod shmem;
pub mod sync;
pub mod sys;

pub use parallel::{
    parallel_aggregate, parallel_hash_join, parallel_seq_scan, GroupAggStats, ParallelAggResult,
    ParallelHashJoinResult, ParallelScanDesc, ParallelScanResult, ShmBarrier, ShmBarrierState,
    PHJ_DEFAULT_BUCKETS, PHJ_MAX_KEY_LEN, PHJ_MAX_VAL_LEN,
};
pub use postmaster::{
    Postmaster, PostmasterConfig, PostmasterSummary, DEFAULT_MAX_CONNECTIONS, DEFAULT_PORT,
    DEFAULT_SHARED_BUFFERS,
};
pub use proc::{
    my_proc_number, proc_array_shmem_bytes, set_my_proc_number, BackendState, ProcActivity,
    ProcRole, ProcSlotGuard, SharedPgProc, SharedProcArray, INVALID_PROC_NUMBER,
    POSTMASTER_PROC_NUMBER,
};
pub use shared_buffer::{
    buffer_pool_shmem_bytes, SharedBufferDesc, SharedBufferError, SharedBufferPin,
    SharedBufferPool, SharedBufferStats, SharedBufferTag, BM_DIRTY, BM_JUST_DIRTIED,
    BM_MAX_USAGE_COUNT, BM_TAG_VALID, BM_VALID, NUM_SHARED_BUF_PARTITIONS,
};
pub use shmem::{
    align_up, shmem_array_bytes, PostmasterState, SharedMemorySegment, ShmemHeader, ShmemRef,
    ShmemSlice, SHMEM_CACHELINE_ALIGN, SHMEM_MAGIC, SHMEM_PAGE_ALIGN, SHMEM_VERSION,
};
pub use sync::{
    CrossProcSemaphore, ShmemLWLock, ShmemLWLockGuard, ShmemLWLockMode, ShmemLWLockTranche,
    ShmemLockedMut, ShmemLockedRef, ShmemSpinGuard, ShmemSpinLock, SpinDelay,
};
pub use sys::{ForkResult, Pid, WaitStatus};
