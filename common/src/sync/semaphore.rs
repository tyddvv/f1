//! PostgreSQL-style OS Semaphore (`pg_sema.h` / `posix_sema.c`) and
//! per-backend wait entry (`PGPROC` in `src/include/storage/proc.h`).
//!
//! In PostgreSQL, every backend process is assigned a single [`PGSemaphore`]
//! at startup. When a backend cannot acquire a contended [`crate::sync::LWLock`],
//! it enqueues its [`PgProc`] onto the lock's wait list and calls
//! [`PGSemaphore::lock`], letting the OS kernel put it to sleep at 0% CPU until
//! the lock holder calls [`PGSemaphore::unlock`] to wake it.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Wait state: backend is not waiting on any `LWLock` (`LW_WS_NOT_WAITING`).
pub const LW_WS_NOT_WAITING: u8 = 0;

/// Wait state: backend is queued on an `LWLock` wait list (`LW_WS_WAITING`).
pub const LW_WS_WAITING: u8 = 1;

/// Wait state: releaser removed backend from the wait list and is about to
/// call `PGSemaphore::unlock` (`LW_WS_PENDING_WAKEUP`).
pub const LW_WS_PENDING_WAKEUP: u8 = 2;

/// Global monotonic counter assigning a unique backend ID to each [`PgProc`].
static NEXT_BACKEND_ID: AtomicU64 = AtomicU64::new(1);

/// Blocking OS semaphore mirroring PostgreSQL's `PGSemaphore` (`pg_sema.h`).
///
/// Built in 100% safe Rust over `Mutex<u32>` + `Condvar` (backed by OS futex /
/// ulock / pthread condition variables so sleeping waiters consume 0% CPU).
#[derive(Debug)]
pub struct PGSemaphore {
    count: Mutex<u32>,
    cvar: Condvar,
}

impl Default for PGSemaphore {
    fn default() -> Self {
        Self::new(0)
    }
}

impl PGSemaphore {
    /// Creates a new semaphore initialized to `initial_count` (`PGSemaphoreCreate`).
    ///
    /// Per-backend wait semaphores are initialized with `0`.
    pub fn new(initial_count: u32) -> Self {
        Self {
            count: Mutex::new(initial_count),
            cvar: Condvar::new(),
        }
    }

    /// Decrements the semaphore count, blocking in the OS kernel (0% CPU) if
    /// the count is currently `0` (`PGSemaphoreLock`).
    pub fn lock(&self) {
        let mut count = self.count.lock().expect("PGSemaphore mutex poisoned");
        while *count == 0 {
            count = self.cvar.wait(count).expect("PGSemaphore mutex poisoned");
        }
        *count -= 1;
    }

    /// Decrements the semaphore count, blocking at most `timeout`.
    ///
    /// Returns `true` if a permit was acquired, or `false` if `timeout` elapsed.
    pub fn lock_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut count = self.count.lock().expect("PGSemaphore mutex poisoned");
        while *count == 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (guard, result) = self
                .cvar
                .wait_timeout(count, remaining)
                .expect("PGSemaphore mutex poisoned");
            count = guard;
            if result.timed_out() && *count == 0 {
                return false;
            }
        }
        *count -= 1;
        true
    }

    /// Non-blocking attempt to decrement the semaphore (`PGSemaphoreTryLock`).
    ///
    /// Returns `true` if a permit was available and consumed, `false` otherwise.
    pub fn try_lock(&self) -> bool {
        let mut count = self.count.lock().expect("PGSemaphore mutex poisoned");
        if *count > 0 {
            *count -= 1;
            true
        } else {
            false
        }
    }

    /// Increments the semaphore count and wakes one sleeping waiter
    /// (`PGSemaphoreUnlock`).
    pub fn unlock(&self) {
        let mut count = self.count.lock().expect("PGSemaphore mutex poisoned");
        *count = count.checked_add(1).expect("PGSemaphore count overflow");
        self.cvar.notify_one();
    }

    /// Resets the semaphore count to `0` (`PGSemaphoreReset`).
    pub fn reset(&self) {
        let mut count = self.count.lock().expect("PGSemaphore mutex poisoned");
        *count = 0;
    }

    /// Returns the current semaphore count (for diagnostics/tests).
    pub fn count(&self) -> u32 {
        *self.count.lock().expect("PGSemaphore mutex poisoned")
    }
}

/// Per-backend wait descriptor mirroring the `LWLock` fields of PostgreSQL's
/// `PGPROC` (`src/include/storage/proc.h`).
#[derive(Debug)]
pub struct PgProc {
    /// Unique logical backend ID.
    pub backend_id: u64,
    /// Per-backend OS semaphore used to sleep and wake on lock contention.
    pub sem: PGSemaphore,
    /// Current `LWLock` wait state (`LW_WS_NOT_WAITING`, `LW_WS_WAITING`, or
    /// `LW_WS_PENDING_WAKEUP`).
    pub(crate) lw_waiting: AtomicU8,
    /// Requested `LWLockMode` encoded as a `u8`.
    pub(crate) lw_wait_mode: AtomicU8,
}

impl PgProc {
    /// Allocates a new `PgProc` with a fresh backend ID and zero-initialized
    /// [`PGSemaphore`].
    pub fn new() -> Self {
        Self {
            backend_id: NEXT_BACKEND_ID.fetch_add(1, Ordering::Relaxed),
            sem: PGSemaphore::new(0),
            lw_waiting: AtomicU8::new(LW_WS_NOT_WAITING),
            lw_wait_mode: AtomicU8::new(0),
        }
    }

    /// Returns the backend's current `LWLock` wait state.
    pub fn wait_state(&self) -> u8 {
        self.lw_waiting.load(Ordering::Acquire)
    }
}

impl Default for PgProc {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    static MY_PROC: Arc<PgProc> = Arc::new(PgProc::new());
}

/// Returns the calling thread's persistent [`PgProc`] (`MyProc` in PostgreSQL),
/// initialized lazily once per backend thread with its own [`PGSemaphore`].
pub fn current_proc() -> Arc<PgProc> {
    MY_PROC.with(Arc::clone)
}
