//! PostgreSQL-style Test-and-Set Spinlock (`s_lock.h` / `s_lock.c`).
//!
//! Designed for ultra-short critical sections (a few CPU instructions, such as
//! updating shared counters or wait queues):
//! - **Fast path:** Uses an atomic Test-and-Set (`swap(true, Acquire)`) with
//!   zero syscalls.
//! - **Contended path (TTAS):** Reads the lock relaxed while spinning with
//!   [`std::hint::spin_loop`] (`PAUSE` on x86, `YIELD` on ARM64) to minimize
//!   cache-line invalidation traffic before attempting the atomic swap.
//! - **Safety valve ([`SpinDelayStatus`]):** Mirrors PostgreSQL's
//!   `perform_spin_delay()`. If spinning exceeds `spins_per_delay` iterations
//!   (e.g., because the lock holder was preempted by the OS), backs off with
//!   exponentially increasing sleeps (`MIN_DELAY_USEC` to `MAX_DELAY_USEC`)
//!   instead of burning 100% CPU forever, and reports [`SpinLockError::Stuck`]
//!   if `max_delays` is exceeded.

use std::fmt;
use std::hint;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

/// Default number of spin iterations before sleeping (`DEFAULT_SPINS_PER_DELAY`
/// in PostgreSQL's `s_lock.c`).
pub const DEFAULT_SPINS_PER_DELAY: u32 = 100;

/// Minimum adaptive spin count (`MIN_SPINS_PER_DELAY`).
pub const MIN_SPINS_PER_DELAY: u32 = 10;

/// Maximum adaptive spin count (`MAX_SPINS_PER_DELAY`).
pub const MAX_SPINS_PER_DELAY: u32 = 1000;

/// Initial backoff sleep duration in microseconds (1 ms, `MIN_DELAY_USEC`).
pub const MIN_DELAY_USEC: u64 = 1_000;

/// Maximum backoff sleep duration in microseconds (1 s, `MAX_DELAY_USEC`).
pub const MAX_DELAY_USEC: u64 = 1_000_000;

/// Maximum number of sleep delays before declaring a spinlock stuck
/// (`NUM_DELAYS` in PostgreSQL's `s_lock.c`).
pub const NUM_DELAYS: u32 = 1000;

/// Errors returned by checked spinlock acquisition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpinLockError {
    /// Spinlock could not be acquired after `delays` sleep intervals, matching
    /// PostgreSQL's `s_lock_stuck()` safety valve.
    Stuck {
        /// Number of sleep delays performed before aborting.
        delays: u32,
    },
}

impl fmt::Display for SpinLockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stuck { delays } => {
                write!(f, "stuck spinlock detected after {delays} delay intervals")
            }
        }
    }
}

impl std::error::Error for SpinLockError {}

/// Tracks spin count and exponential backoff sleep state for a contended
/// spinlock acquisition (`SpinDelayStatus` in `src/include/storage/s_lock.h`).
#[derive(Debug, Clone)]
pub struct SpinDelayStatus {
    spins: u32,
    delays: u32,
    cur_delay_usec: u64,
    spins_per_delay: u32,
    min_delay_usec: u64,
    max_delay_usec: u64,
}

impl Default for SpinDelayStatus {
    fn default() -> Self {
        Self::new()
    }
}

impl SpinDelayStatus {
    /// Initializes a `SpinDelayStatus` with PostgreSQL's default spin/delay
    /// parameters (`DEFAULT_SPINS_PER_DELAY`, `MIN_DELAY_USEC`, `MAX_DELAY_USEC`).
    pub fn new() -> Self {
        Self {
            spins: 0,
            delays: 0,
            cur_delay_usec: 0,
            spins_per_delay: DEFAULT_SPINS_PER_DELAY,
            min_delay_usec: MIN_DELAY_USEC,
            max_delay_usec: MAX_DELAY_USEC,
        }
    }

    /// Creates a `SpinDelayStatus` with custom spin and sleep thresholds
    /// (useful for tests or latency-sensitive subsystems).
    pub fn with_params(spins_per_delay: u32, min_delay_usec: u64, max_delay_usec: u64) -> Self {
        let clamped_min = min_delay_usec.max(1);
        Self {
            spins: 0,
            delays: 0,
            cur_delay_usec: 0,
            spins_per_delay: spins_per_delay.max(1),
            min_delay_usec: clamped_min,
            max_delay_usec: max_delay_usec.max(clamped_min),
        }
    }

    /// Performs one spin step (`perform_spin_delay` in `s_lock.c`).
    ///
    /// Emits a CPU pause hint (`spin_loop`). Once `spins_per_delay` iterations
    /// elapse, sleeps for `cur_delay_usec` and increases the next delay. Returns
    /// [`SpinLockError::Stuck`] if `delays` reaches `max_delays`.
    pub fn perform_spin_delay(&mut self, max_delays: u32) -> Result<(), SpinLockError> {
        hint::spin_loop();
        self.spins += 1;

        if self.spins >= self.spins_per_delay {
            self.delays += 1;
            if self.delays > max_delays {
                return Err(SpinLockError::Stuck {
                    delays: self.delays,
                });
            }

            if self.cur_delay_usec == 0 {
                self.cur_delay_usec = self.min_delay_usec;
            }

            thread::sleep(Duration::from_micros(self.cur_delay_usec));

            // Exponential backoff up to max_delay_usec, resetting to
            // min_delay_usec once the cap is reached (matching s_lock.c).
            let next = self.cur_delay_usec.saturating_mul(2);
            self.cur_delay_usec = if next > self.max_delay_usec {
                self.min_delay_usec
            } else {
                next
            };
            self.spins = 0;
        }

        Ok(())
    }

    /// Returns the number of sleep delays performed so far.
    pub fn delays(&self) -> u32 {
        self.delays
    }
}

/// PostgreSQL-style Test-and-Set spinlock (`slock_t` in `s_lock.h`).
///
/// Use [`SpinLock::acquire`] for an RAII [`SpinLockGuard`], or
/// [`SpinLock::try_acquire`] for a non-blocking test-and-set attempt.
#[derive(Debug)]
pub struct SpinLock {
    locked: AtomicBool,
    contention_spins: AtomicU64,
}

impl Default for SpinLock {
    fn default() -> Self {
        Self::new()
    }
}

impl SpinLock {
    /// Initializes an unlocked spinlock (`SpinLockInit`).
    pub const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
            contention_spins: AtomicU64::new(0),
        }
    }

    /// Attempts to acquire the spinlock without spinning (`TAS` / `TAS_SPIN`).
    ///
    /// Returns `Some(SpinLockGuard)` if acquired, or `None` if already held.
    #[inline]
    pub fn try_acquire(&self) -> Option<SpinLockGuard<'_>> {
        // Test-and-Test-and-Set: avoid dirtying the cache line if already held.
        if !self.locked.load(Ordering::Relaxed) && !self.locked.swap(true, Ordering::Acquire) {
            Some(SpinLockGuard { lock: self })
        } else {
            None
        }
    }

    /// Acquires the spinlock (`SpinLockAcquire`), spinning with CPU pause hints
    /// and backing off via [`SpinDelayStatus`] if contended.
    ///
    /// # Panics
    ///
    /// Panics if the spinlock remains stuck beyond [`NUM_DELAYS`] sleep
    /// intervals (mirroring PostgreSQL's `s_lock_stuck()`).
    #[inline]
    pub fn acquire(&self) -> SpinLockGuard<'_> {
        // Fast path: single atomic Test-and-Set, zero syscalls.
        if !self.locked.swap(true, Ordering::Acquire) {
            return SpinLockGuard { lock: self };
        }
        self.acquire_slow(SpinDelayStatus::new(), NUM_DELAYS)
            .expect("stuck spinlock detected")
    }

    /// Acquires the spinlock using a custom [`SpinDelayStatus`] and
    /// `max_delays` safety valve, returning [`SpinLockError::Stuck`] instead
    /// of panicking if the lock holder never releases.
    pub fn acquire_checked(
        &self,
        status: SpinDelayStatus,
        max_delays: u32,
    ) -> Result<SpinLockGuard<'_>, SpinLockError> {
        if !self.locked.swap(true, Ordering::Acquire) {
            return Ok(SpinLockGuard { lock: self });
        }
        self.acquire_slow(status, max_delays)
    }

    #[cold]
    fn acquire_slow(
        &self,
        mut status: SpinDelayStatus,
        max_delays: u32,
    ) -> Result<SpinLockGuard<'_>, SpinLockError> {
        loop {
            while self.locked.load(Ordering::Relaxed) {
                self.contention_spins.fetch_add(1, Ordering::Relaxed);
                status.perform_spin_delay(max_delays)?;
            }
            if !self.locked.swap(true, Ordering::Acquire) {
                return Ok(SpinLockGuard { lock: self });
            }
        }
    }

    /// Returns `true` if the spinlock is currently held (`!SpinLockFree`).
    #[inline]
    pub fn is_locked(&self) -> bool {
        self.locked.load(Ordering::Acquire)
    }

    /// Returns the cumulative number of contended spin iterations observed on
    /// this spinlock (for diagnostics/telemetry).
    pub fn contention_spins(&self) -> u64 {
        self.contention_spins.load(Ordering::Relaxed)
    }

    /// Releases the spinlock (`SpinLockRelease`).
    #[inline]
    fn release(&self) {
        self.locked.store(false, Ordering::Release);
    }
}

/// RAII guard that releases a [`SpinLock`] when dropped.
#[derive(Debug)]
pub struct SpinLockGuard<'a> {
    lock: &'a SpinLock,
}

impl Drop for SpinLockGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.lock.release();
    }
}
