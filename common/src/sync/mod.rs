//! PostgreSQL's three-layer synchronization & latching stack.
//!
//! Layers the exact three primitives PostgreSQL combines in shared memory:
//! 1. [`spinlock`] — Test-and-Set [`SpinLock`] (`slock_t` in `s_lock.h`) with
//!    CPU pause hints and exponential backoff [`SpinDelayStatus`] safety valve
//!    for nanosecond-scale critical sections.
//! 2. [`semaphore`] — Blocking OS [`PGSemaphore`] (`pg_sema.h`) and per-backend
//!    [`PgProc`] wait entries so contended backends sleep in the OS kernel at
//!    0% CPU.
//! 3. [`lwlock`] — Reader-Writer [`LWLock`] (`lwlock.h` / `lwlock.c`), the
//!    primary database latch combining a 32-bit atomic fast path with an
//!    embedded wait-queue spinlock and [`PGSemaphore`] slow path, plus
//!    128-byte cache-line aligned [`LWLockPadded`].

pub mod lwlock;
pub mod semaphore;
pub mod spinlock;

pub use lwlock::{
    LWLock, LWLockGuard, LWLockMode, LWLockPadded, LWLockStats, LWLockTranche, LW_FLAG_HAS_WAITERS,
    LW_FLAG_LOCKED, LW_FLAG_RELEASE_OK, LW_LOCK_MASK, LW_SHARED_MAX, LW_VAL_EXCLUSIVE,
    LW_VAL_SHARED,
};
pub use semaphore::{
    current_proc, PGSemaphore, PgProc, LW_WS_NOT_WAITING, LW_WS_PENDING_WAKEUP, LW_WS_WAITING,
};
pub use spinlock::{
    SpinDelayStatus, SpinLock, SpinLockError, SpinLockGuard, DEFAULT_SPINS_PER_DELAY,
    MAX_DELAY_USEC, MAX_SPINS_PER_DELAY, MIN_DELAY_USEC, MIN_SPINS_PER_DELAY, NUM_DELAYS,
};
