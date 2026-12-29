//! PostgreSQL-style Lightweight Reader-Writer Lock (`lwlock.h` / `lwlock.c`).
//!
//! This is PostgreSQL's primary database "latch" protecting shared memory
//! structures (buffer pool pages, buffer mapping partitions, B-tree pages,
//! WAL insertion slots, etc.). It layers all three synchronization primitives:
//!
//! 1. **Fast path (no syscall, no mutex):** A single 32-bit atomic state word
//!    (`AtomicU32`) packs the exclusive bit, 24-bit shared reader count, and
//!    wait-queue flags:
//!    ```text
//!    Bit 30:    LW_FLAG_HAS_WAITERS  (wait queue is non-empty)
//!    Bit 29:    LW_FLAG_RELEASE_OK   (releaser should wake queued waiters)
//!    Bit 28:    LW_FLAG_LOCKED       (spinlock bit protecting the wait queue)
//!    Bit 24:    LW_VAL_EXCLUSIVE     (held in Exclusive mode)
//!    Bits 0..24: shared holder count (up to 16,777,215 concurrent readers)
//!    ```
//! 2. **Wait-queue spinlock (`LW_FLAG_LOCKED`):** Uses [`SpinDelayStatus`]
//!    test-and-set backoff only when manipulating the wait queue on contention.
//! 3. **Slow path ([`PGSemaphore`](crate::sync::PGSemaphore)):** Contended backends append their
//!    [`PgProc`] to the FIFO wait queue and sleep on their per-backend
//!    [`PGSemaphore`](crate::sync::PGSemaphore) (0% CPU) until woken by a
//!    releaser.

use crate::sync::semaphore::{
    current_proc, PgProc, LW_WS_NOT_WAITING, LW_WS_PENDING_WAKEUP, LW_WS_WAITING,
};
use crate::sync::spinlock::{SpinDelayStatus, NUM_DELAYS};
use std::collections::VecDeque;
use std::ops::Deref;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// State bit: at least one [`PgProc`] is waiting in the wait queue
/// (`LW_FLAG_HAS_WAITERS`).
pub const LW_FLAG_HAS_WAITERS: u32 = 1 << 30;

/// State bit: a releaser is allowed to wake up queued waiters
/// (`LW_FLAG_RELEASE_OK`). Cleared when a wakeup is in flight to avoid
/// thundering herds, and re-armed by the woken waiter.
pub const LW_FLAG_RELEASE_OK: u32 = 1 << 29;

/// State bit: embedded spinlock protecting the wait queue (`LW_FLAG_LOCKED`).
pub const LW_FLAG_LOCKED: u32 = 1 << 28;

/// State bit: lock is held in [`LWLockMode::Exclusive`] mode
/// (`LW_VAL_EXCLUSIVE`).
pub const LW_VAL_EXCLUSIVE: u32 = 1 << 24;

/// State increment for one [`LWLockMode::Shared`] holder (`LW_VAL_SHARED`).
pub const LW_VAL_SHARED: u32 = 1;

/// Bit mask covering the exclusive bit and 24-bit shared holder count
/// (`LW_LOCK_MASK`).
pub const LW_LOCK_MASK: u32 = (1 << 25) - 1;

/// Maximum number of concurrent shared readers (`16_777_215`).
pub const LW_SHARED_MAX: u32 = LW_VAL_EXCLUSIVE - 1;

/// Lock acquisition mode (`LWLockMode` in `src/include/storage/lwlock.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LWLockMode {
    /// Exclusive (writer) lock: conflicts with all other Shared and Exclusive
    /// holders.
    Exclusive = 0,
    /// Shared (reader) lock: compatible with other Shared holders, conflicts
    /// with Exclusive holders.
    Shared = 1,
}

impl LWLockMode {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Exclusive,
            _ => Self::Shared,
        }
    }
}

/// Named diagnostic tranche identifying the subsystem owning an [`LWLock`]
/// (mirrors PostgreSQL's `BuiltinTrancheIds` in `lwlock.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LWLockTranche {
    /// Buffer pool page content lock (`LWTRANCHE_BUFFER_CONTENT`).
    BufferContent,
    /// Buffer hash table partition lock (`LWTRANCHE_BUFFER_MAPPING`).
    BufferMapping,
    /// WAL insertion lock (`LWTRANCHE_WAL_INSERT`).
    WalInsert,
    /// Process array lock (`LWTRANCHE_PROC_ARRAY`).
    ProcArray,
    /// Transaction / lock manager partition (`LWTRANCHE_LOCK_MANAGER`).
    LockManager,
    /// Custom user-defined tranche name.
    Custom(&'static str),
}

/// Telemetry counters recorded by an [`LWLock`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LWLockStats {
    /// Number of acquisitions satisfied immediately via atomic CAS (no sleep).
    pub fast_acquires: u64,
    /// Number of acquisitions that had to sleep on [`PGSemaphore`](crate::sync::PGSemaphore).
    pub slow_waits: u64,
}

/// PostgreSQL-style Lightweight Reader-Writer Lock (`LWLock`).
#[derive(Debug)]
pub struct LWLock {
    tranche: LWLockTranche,
    state: AtomicU32,
    waiters: Mutex<VecDeque<Arc<PgProc>>>,
    fast_acquires: AtomicU64,
    slow_waits: AtomicU64,
}

impl Default for LWLock {
    fn default() -> Self {
        Self::new(LWLockTranche::Custom("default"))
    }
}

impl LWLock {
    /// Initializes a new unlocked `LWLock` in `tranche` (`LWLockInitialize`).
    pub fn new(tranche: LWLockTranche) -> Self {
        Self {
            tranche,
            state: AtomicU32::new(LW_FLAG_RELEASE_OK),
            waiters: Mutex::new(VecDeque::new()),
            fast_acquires: AtomicU64::new(0),
            slow_waits: AtomicU64::new(0),
        }
    }

    /// Returns the diagnostic [`LWLockTranche`] assigned to this lock.
    pub fn tranche(&self) -> LWLockTranche {
        self.tranche
    }

    /// Returns the raw 32-bit atomic state word (for diagnostics/tests).
    pub fn raw_state(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }

    /// Returns `true` if held in [`LWLockMode::Exclusive`] mode.
    pub fn is_exclusively_locked(&self) -> bool {
        (self.raw_state() & LW_VAL_EXCLUSIVE) != 0
    }

    /// Returns the number of active [`LWLockMode::Shared`] readers.
    pub fn shared_count(&self) -> u32 {
        self.raw_state() & LW_SHARED_MAX
    }

    /// Returns `true` if at least one backend is queued on the wait list.
    pub fn has_waiters(&self) -> bool {
        (self.raw_state() & LW_FLAG_HAS_WAITERS) != 0
    }

    /// Returns cumulative fast-path and slow-path acquisition counters.
    pub fn stats(&self) -> LWLockStats {
        LWLockStats {
            fast_acquires: self.fast_acquires.load(Ordering::Relaxed),
            slow_waits: self.slow_waits.load(Ordering::Relaxed),
        }
    }

    /// Acquires the lock in `mode` (`LWLockAcquire`), using the atomic fast
    /// path when uncontended and sleeping on the calling backend's
    /// [`PGSemaphore`](crate::sync::PGSemaphore) when contended.
    ///
    /// Returns an RAII [`LWLockGuard`] that automatically releases the lock on
    /// drop.
    pub fn acquire(&self, mode: LWLockMode) -> LWLockGuard<'_> {
        // Fast path: pure atomic CAS, zero syscalls, never touches wait queue.
        if self.attempt_lock(mode) {
            self.fast_acquires.fetch_add(1, Ordering::Relaxed);
            return LWLockGuard { lock: self, mode };
        }

        // Slow path: queue current backend's PgProc and sleep on PGSemaphore.
        let proc = current_proc();
        self.acquire_slow(mode, &proc);
        LWLockGuard { lock: self, mode }
    }

    /// Convenience helper to acquire in [`LWLockMode::Shared`] (reader) mode.
    pub fn acquire_shared(&self) -> LWLockGuard<'_> {
        self.acquire(LWLockMode::Shared)
    }

    /// Convenience helper to acquire in [`LWLockMode::Exclusive`] (writer) mode.
    pub fn acquire_exclusive(&self) -> LWLockGuard<'_> {
        self.acquire(LWLockMode::Exclusive)
    }

    /// Non-blocking attempt to acquire the lock (`LWLockConditionalAcquire`).
    ///
    /// Returns `Some(LWLockGuard)` if acquired immediately via atomic CAS, or
    /// `None` if held in a conflicting mode.
    pub fn conditional_acquire(&self, mode: LWLockMode) -> Option<LWLockGuard<'_>> {
        if self.attempt_lock(mode) {
            self.fast_acquires.fetch_add(1, Ordering::Relaxed);
            Some(LWLockGuard { lock: self, mode })
        } else {
            None
        }
    }

    /// Single-instruction atomic fast-path lock attempt (`LWLockAttemptLock`).
    #[inline]
    fn attempt_lock(&self, mode: LWLockMode) -> bool {
        let mut old = self.state.load(Ordering::Relaxed);
        loop {
            let desired = match mode {
                LWLockMode::Exclusive => {
                    if (old & LW_LOCK_MASK) != 0 {
                        return false;
                    }
                    old | LW_VAL_EXCLUSIVE
                }
                LWLockMode::Shared => {
                    if (old & LW_VAL_EXCLUSIVE) != 0 {
                        return false;
                    }
                    let readers = old & LW_SHARED_MAX;
                    assert!(readers < LW_SHARED_MAX, "LWLock shared reader overflow");
                    old + LW_VAL_SHARED
                }
            };

            match self.state.compare_exchange_weak(
                old,
                desired,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => old = actual,
            }
        }
    }

    /// Contended slow path (`LWLockAcquire` slow loop in `lwlock.c`).
    #[cold]
    fn acquire_slow(&self, mode: LWLockMode, proc: &Arc<PgProc>) {
        loop {
            // Add ourselves to the wait queue before re-checking the lock.
            self.queue_self(mode, proc);

            // Re-check after queuing to close the race window where the holder
            // released just before we added ourselves to the wait queue.
            if self.attempt_lock(mode) {
                self.dequeue_self(proc);
                return;
            }

            // Sleep in the OS kernel (0% CPU) on our per-backend PGSemaphore
            // until a releaser transitions us to LW_WS_NOT_WAITING.
            self.slow_waits.fetch_add(1, Ordering::Relaxed);
            loop {
                proc.sem.lock();
                if proc.lw_waiting.load(Ordering::Acquire) == LW_WS_NOT_WAITING {
                    break;
                }
            }

            // Re-arm LW_FLAG_RELEASE_OK so subsequent releasers will wake any
            // remaining waiters if we lose the race to re-acquire.
            self.state.fetch_or(LW_FLAG_RELEASE_OK, Ordering::Release);

            if self.attempt_lock(mode) {
                return;
            }
        }
    }

    /// Acquires the embedded `LW_FLAG_LOCKED` spinlock bit (`LWLockWaitListLock`).
    fn wait_list_lock(&self) {
        let mut delay = SpinDelayStatus::new();
        loop {
            let old = self.state.fetch_or(LW_FLAG_LOCKED, Ordering::Acquire);
            if (old & LW_FLAG_LOCKED) == 0 {
                return;
            }
            while (self.state.load(Ordering::Relaxed) & LW_FLAG_LOCKED) != 0 {
                delay
                    .perform_spin_delay(NUM_DELAYS)
                    .expect("stuck LWLock wait list spinlock");
            }
        }
    }

    /// Atomically updates flag bits and clears `LW_FLAG_LOCKED`
    /// (`LWLockWaitListUnlock`).
    fn wait_list_unlock(&self, set_mask: u32, clear_mask: u32) {
        let mut cur = self.state.load(Ordering::Relaxed);
        loop {
            let next = (cur | set_mask) & !(LW_FLAG_LOCKED | clear_mask);
            match self
                .state
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
            {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Appends `proc` to the wait queue under `LW_FLAG_LOCKED` (`LWLockQueueSelf`).
    fn queue_self(&self, mode: LWLockMode, proc: &Arc<PgProc>) {
        proc.lw_wait_mode.store(mode as u8, Ordering::Relaxed);
        proc.lw_waiting.store(LW_WS_WAITING, Ordering::Release);

        self.wait_list_lock();
        {
            let mut waiters = self.waiters.lock().expect("LWLock waiters mutex poisoned");
            waiters.push_back(Arc::clone(proc));
        }
        self.wait_list_unlock(LW_FLAG_HAS_WAITERS, 0);
    }

    /// Removes `proc` from the wait queue if still queued, or drains an
    /// already-dispatched wakeup token (`LWLockDequeueSelf`).
    fn dequeue_self(&self, proc: &Arc<PgProc>) {
        self.wait_list_lock();
        let state = proc.lw_waiting.load(Ordering::Acquire);
        if state == LW_WS_WAITING {
            let empty = {
                let mut waiters = self.waiters.lock().expect("LWLock waiters mutex poisoned");
                if let Some(pos) = waiters.iter().position(|p| Arc::ptr_eq(p, proc)) {
                    waiters.remove(pos);
                }
                waiters.is_empty()
            };
            proc.lw_waiting.store(LW_WS_NOT_WAITING, Ordering::Release);
            let clear = if empty { LW_FLAG_HAS_WAITERS } else { 0 };
            self.wait_list_unlock(0, clear);
        } else {
            // A releaser already popped us (LW_WS_PENDING_WAKEUP or
            // LW_WS_NOT_WAITING) and is posting to `proc.sem`. Re-arm
            // LW_FLAG_RELEASE_OK and consume that token so `proc.sem` stays at 0.
            self.wait_list_unlock(LW_FLAG_RELEASE_OK, 0);
            loop {
                proc.sem.lock();
                if proc.lw_waiting.load(Ordering::Acquire) == LW_WS_NOT_WAITING {
                    break;
                }
            }
        }
    }

    /// Releases the lock held in `mode` (`LWLockRelease`), waking queued
    /// waiters if the lock is now completely free.
    fn release(&self, mode: LWLockMode) {
        let delta = match mode {
            LWLockMode::Exclusive => LW_VAL_EXCLUSIVE,
            LWLockMode::Shared => LW_VAL_SHARED,
        };
        let old = self.state.fetch_sub(delta, Ordering::Release);
        let remaining_holders = (old & LW_LOCK_MASK).saturating_sub(delta);

        if remaining_holders == 0
            && (old & (LW_FLAG_HAS_WAITERS | LW_FLAG_RELEASE_OK))
                == (LW_FLAG_HAS_WAITERS | LW_FLAG_RELEASE_OK)
        {
            self.wakeup();
        }
    }

    /// Wakes either the head [`LWLockMode::Exclusive`] waiter or all contiguous
    /// head [`LWLockMode::Shared`] waiters (`LWLockWakeup`).
    #[cold]
    fn wakeup(&self) {
        self.wait_list_lock();

        let (wakeups, still_has_waiters) = {
            let mut waiters = self.waiters.lock().expect("LWLock waiters mutex poisoned");
            let mut wakeups = Vec::new();

            while let Some(front) = waiters.front() {
                let mode = LWLockMode::from_u8(front.lw_wait_mode.load(Ordering::Relaxed));
                match mode {
                    LWLockMode::Exclusive => {
                        if !wakeups.is_empty() {
                            // Already waking shared readers; leave the
                            // exclusive waiter at the head of the queue.
                            break;
                        }
                        if let Some(proc) = waiters.pop_front() {
                            proc.lw_waiting
                                .store(LW_WS_PENDING_WAKEUP, Ordering::Release);
                            wakeups.push(proc);
                        }
                        break;
                    }
                    LWLockMode::Shared => {
                        if let Some(proc) = waiters.pop_front() {
                            proc.lw_waiting
                                .store(LW_WS_PENDING_WAKEUP, Ordering::Release);
                            wakeups.push(proc);
                        }
                    }
                }
            }

            (wakeups, !waiters.is_empty())
        };

        let mut clear_mask = 0u32;
        if !wakeups.is_empty() {
            clear_mask |= LW_FLAG_RELEASE_OK;
        }
        if !still_has_waiters {
            clear_mask |= LW_FLAG_HAS_WAITERS;
        }
        self.wait_list_unlock(0, clear_mask);

        // Perform OS semaphore wakeups outside the wait-list spinlock.
        for proc in wakeups {
            proc.lw_waiting.store(LW_WS_NOT_WAITING, Ordering::Release);
            proc.sem.unlock();
        }
    }
}

/// RAII guard that releases an [`LWLock`] when dropped.
#[derive(Debug)]
pub struct LWLockGuard<'a> {
    lock: &'a LWLock,
    mode: LWLockMode,
}

impl LWLockGuard<'_> {
    /// Returns the [`LWLockMode`] in which this guard holds the lock.
    pub fn mode(&self) -> LWLockMode {
        self.mode
    }
}

impl Drop for LWLockGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.lock.release(self.mode);
    }
}

/// Cache-line padded [`LWLock`] (`LWLockPadded` in `src/include/storage/lwlock.h`,
/// aligned to 128 bytes to prevent false sharing across CPU cores).
#[derive(Debug, Default)]
#[repr(align(128))]
pub struct LWLockPadded {
    inner: LWLock,
}

impl LWLockPadded {
    /// Creates a new 128-byte aligned [`LWLock`] in `tranche`.
    pub fn new(tranche: LWLockTranche) -> Self {
        Self {
            inner: LWLock::new(tranche),
        }
    }
}

impl Deref for LWLockPadded {
    type Target = LWLock;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}
