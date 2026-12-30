//! Cross-process PostgreSQL synchronization primitives living in `mmap` shared
//! memory (`s_lock.h`, `pg_sema.h`, `lwlock.h` / `lwlock.c`).
//!
//! Unlike `common::sync` (which uses process-local `Mutex` / `Condvar`), every
//! primitive here is safe to share across **separate `fork()`ed OS processes**:
//! - [`ShmemSpinLock`] — atomic test-and-test-and-set spinlock with
//!   PostgreSQL's exponential backoff (`s_lock.c`).
//! - [`CrossProcSemaphore`] — kernel-blocking OS semaphore backed by an
//!   inherited POSIX pipe pair (`0%` CPU while waiting, works identically on
//!   macOS and Linux with zero leaked kernel semaphore objects on `SIGKILL`).
//! - [`ShmemLWLock`] — 128-byte cache-line padded reader-writer latch with an
//!   intrusive `ProcNumber` FIFO wait list stored directly in shared memory
//!   (`lwlock.c`).

use crate::proc::{
    my_proc_number, SharedProcArray, INVALID_PROC_NUMBER, LW_WS_NOT_WAITING, LW_WS_PENDING_WAKEUP,
    LW_WS_WAITING,
};
use crate::sys::{self, PollFd, POLLIN};
use std::ffi::c_int;
use std::io;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// ShmemSpinLock (`s_lock.h` / `s_lock.c`)
// ---------------------------------------------------------------------------

const SPINS_PER_DELAY: u32 = 100;
const MIN_DELAY_USEC: u64 = 1_000;
const MAX_DELAY_USEC: u64 = 1_000_000;
const NUM_DELAYS: u32 = 1_000;

/// Exponential backoff state mirroring PostgreSQL's `SpinDelayStatus`.
#[derive(Debug, Clone)]
pub struct SpinDelay {
    spins: u32,
    delays: u32,
    cur_delay_usec: u64,
}

impl Default for SpinDelay {
    fn default() -> Self {
        Self::new()
    }
}

impl SpinDelay {
    /// Initializes a fresh backoff state.
    pub const fn new() -> Self {
        Self {
            spins: 0,
            delays: 0,
            cur_delay_usec: 0,
        }
    }

    /// Executes one spin iteration, transitioning to sleeping backoff after
    /// `SPINS_PER_DELAY` tight CPU pauses.
    pub fn delay(&mut self) -> bool {
        std::hint::spin_loop();
        self.spins += 1;
        if self.spins >= SPINS_PER_DELAY {
            self.delays += 1;
            if self.delays > NUM_DELAYS {
                return false;
            }
            if self.cur_delay_usec == 0 {
                self.cur_delay_usec = MIN_DELAY_USEC;
            } else {
                self.cur_delay_usec = (self.cur_delay_usec * 2).min(MAX_DELAY_USEC);
            }
            thread::sleep(Duration::from_micros(self.cur_delay_usec));
            self.spins = 0;
        }
        true
    }
}

/// Cross-process test-and-test-and-set spinlock stored directly in `mmap`
/// shared memory (`slock_t`).
#[derive(Debug)]
#[repr(C)]
pub struct ShmemSpinLock {
    locked: AtomicBool,
}

impl Default for ShmemSpinLock {
    fn default() -> Self {
        Self::new()
    }
}

impl ShmemSpinLock {
    /// Initializes an unlocked spinlock.
    pub const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
        }
    }

    /// Attempts to acquire the spinlock without spinning.
    pub fn try_lock(&self) -> Option<ShmemSpinGuard<'_>> {
        if self
            .locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(ShmemSpinGuard { lock: self })
        } else {
            None
        }
    }

    /// Spins with PostgreSQL exponential backoff until the lock is acquired.
    pub fn lock(&self) -> ShmemSpinGuard<'_> {
        let mut delay = SpinDelay::new();
        loop {
            if self
                .locked
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return ShmemSpinGuard { lock: self };
            }
            while self.locked.load(Ordering::Relaxed) {
                assert!(delay.delay(), "stuck cross-process ShmemSpinLock detected");
            }
        }
    }

    /// Releases the spinlock (`S_UNLOCK`).
    fn unlock(&self) {
        self.locked.store(false, Ordering::Release);
    }
}

/// RAII guard for [`ShmemSpinLock`].
pub struct ShmemSpinGuard<'a> {
    lock: &'a ShmemSpinLock,
}

impl Drop for ShmemSpinGuard<'_> {
    fn drop(&mut self) {
        self.lock.unlock();
    }
}

// ---------------------------------------------------------------------------
// CrossProcSemaphore (`pg_sema.h` / `latch.c` self-pipe wakeup)
// ---------------------------------------------------------------------------

/// Cross-process OS semaphore backed by a pre-allocated POSIX pipe pair.
///
/// Created by the Postmaster before `fork()`, so all worker processes inherit
/// both descriptors. Sleeping workers block in kernel `read(2)` at 0% CPU;
/// any other process wakes them by writing a 1-byte token to `write_fd`.
#[derive(Debug, Clone, Copy)]
pub struct CrossProcSemaphore {
    read_fd: c_int,
    write_fd: c_int,
}

impl CrossProcSemaphore {
    /// Allocates a new OS pipe-backed cross-process semaphore (`PGSemaphoreCreate`).
    pub fn create() -> io::Result<Self> {
        let (read_fd, write_fd) = sys::create_pipe()?;
        Ok(Self { read_fd, write_fd })
    }

    /// Consumes one permit, blocking in the OS kernel (0% CPU) until another
    /// process calls [`Self::unlock`] (`PGSemaphoreLock`).
    pub fn lock(&self) {
        let mut byte = [0u8; 1];
        loop {
            match sys::read_fd(self.read_fd, &mut byte) {
                Ok(1) => return,
                Ok(_) => {}
                Err(err) => panic!("CrossProcSemaphore::lock failed: {err}"),
            }
        }
    }

    /// Consumes one permit, blocking at most `timeout`.
    ///
    /// Returns `true` if a permit was acquired, or `false` if `timeout` elapsed.
    pub fn lock_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let timeout_ms = c_int::try_from(remaining.as_millis()).unwrap_or(c_int::MAX);
            let mut pfd = [PollFd {
                fd: self.read_fd,
                events: POLLIN,
                revents: 0,
            }];
            match sys::poll_fds(&mut pfd, timeout_ms) {
                Ok(n) if n > 0 && (pfd[0].revents & POLLIN) != 0 => {
                    let mut byte = [0u8; 1];
                    if matches!(sys::read_fd(self.read_fd, &mut byte), Ok(1)) {
                        return true;
                    }
                }
                Ok(_) => {
                    if Instant::now() >= deadline {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }
    }

    /// Non-blocking attempt to consume one permit (`PGSemaphoreTryLock`).
    pub fn try_lock(&self) -> bool {
        let mut pfd = [PollFd {
            fd: self.read_fd,
            events: POLLIN,
            revents: 0,
        }];
        if matches!(sys::poll_fds(&mut pfd, 0), Ok(n) if n > 0 && (pfd[0].revents & POLLIN) != 0) {
            let mut byte = [0u8; 1];
            return matches!(sys::read_fd(self.read_fd, &mut byte), Ok(1));
        }
        false
    }

    /// Releases one permit, waking a process blocked in [`Self::lock`]
    /// (`PGSemaphoreUnlock`).
    pub fn unlock(&self) {
        let byte = [1u8; 1];
        match sys::write_fd(self.write_fd, &byte) {
            Ok(1) => {}
            Ok(n) => panic!("CrossProcSemaphore::unlock short write: {n}"),
            Err(err) => panic!("CrossProcSemaphore::unlock failed: {err}"),
        }
    }

    /// Drains any stale permits from the semaphore (`PGSemaphoreReset`).
    pub fn reset(&self) {
        while self.try_lock() {}
    }

    /// Closes both underlying OS file descriptors (called during Postmaster
    /// shutdown or shared-memory reset).
    pub fn close(self) {
        let _ = sys::close_fd(self.read_fd);
        let _ = sys::close_fd(self.write_fd);
    }
}

// ---------------------------------------------------------------------------
// ShmemLWLock (`lwlock.h` / `lwlock.c`)
// ---------------------------------------------------------------------------

/// State bit: at least one backend is queued on the wait list (`LW_FLAG_HAS_WAITERS`).
pub const LW_FLAG_HAS_WAITERS: u32 = 1 << 30;

/// State bit: releaser may wake queued waiters (`LW_FLAG_RELEASE_OK`).
pub const LW_FLAG_RELEASE_OK: u32 = 1 << 29;

/// State bit: embedded spinlock protecting the intrusive wait list (`LW_FLAG_LOCKED`).
pub const LW_FLAG_LOCKED: u32 = 1 << 28;

/// State bit: lock is held exclusively (`LW_VAL_EXCLUSIVE`).
pub const LW_VAL_EXCLUSIVE: u32 = 1 << 24;

/// State increment for one shared reader (`LW_VAL_SHARED`).
pub const LW_VAL_SHARED: u32 = 1;

/// Bit mask covering the exclusive bit and 24-bit shared holder count (`LW_LOCK_MASK`).
pub const LW_LOCK_MASK: u32 = (1 << 25) - 1;

/// Maximum concurrent shared readers (`16_777_215`).
pub const LW_SHARED_MAX: u32 = LW_VAL_EXCLUSIVE - 1;

/// Lock acquisition mode (`LWLockMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ShmemLWLockMode {
    /// Exclusive (writer) mode.
    Exclusive = 0,
    /// Shared (reader) mode.
    Shared = 1,
}

impl ShmemLWLockMode {
    const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Exclusive,
            _ => Self::Shared,
        }
    }
}

/// Built-in tranche IDs identifying the shared-memory subsystem owning a
/// [`ShmemLWLock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum ShmemLWLockTranche {
    /// Buffer pool page content lock (`LWTRANCHE_BUFFER_CONTENT`).
    BufferContent = 1,
    /// Buffer hash table partition lock (`LWTRANCHE_BUFFER_MAPPING`).
    BufferMapping = 2,
    /// Process array lock (`LWTRANCHE_PROC_ARRAY`).
    ProcArray = 3,
    /// Relation extension lock (`LWTRANCHE_RELATION_EXTEND`).
    RelationExtend = 4,
    /// Custom tranche.
    Custom = 5,
}

/// 128-byte cache-line padded cross-process PostgreSQL Lightweight Lock
/// (`LWLockPadded` in `lwlock.h`).
///
/// Lives directly inside `mmap` shared memory with an intrusive FIFO wait list
/// referencing `SharedProcArray` slot indices (`ProcNumber`), so it contains
/// zero heap pointers and works identically across `fork()`ed OS processes.
#[derive(Debug)]
#[repr(C, align(128))]
pub struct ShmemLWLock {
    tranche: u16,
    state: AtomicU32,
    wait_head: AtomicI32,
    wait_tail: AtomicI32,
    fast_acquires: AtomicU64,
    slow_waits: AtomicU64,
}

impl ShmemLWLock {
    /// Initializes an unlocked [`ShmemLWLock`] in `tranche` (`LWLockInitialize`).
    pub const fn new(tranche: ShmemLWLockTranche) -> Self {
        Self {
            tranche: tranche as u16,
            state: AtomicU32::new(LW_FLAG_RELEASE_OK),
            wait_head: AtomicI32::new(INVALID_PROC_NUMBER),
            wait_tail: AtomicI32::new(INVALID_PROC_NUMBER),
            fast_acquires: AtomicU64::new(0),
            slow_waits: AtomicU64::new(0),
        }
    }

    /// Returns the tranche identifier assigned to this lock.
    pub const fn tranche_id(&self) -> u16 {
        self.tranche
    }

    /// Returns the raw 32-bit atomic state word.
    pub fn raw_state(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }

    /// Returns `(fast_acquires, slow_waits)` telemetry counters.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.fast_acquires.load(Ordering::Relaxed),
            self.slow_waits.load(Ordering::Relaxed),
        )
    }

    /// Acquires the lock in [`ShmemLWLockMode::Shared`] mode across processes.
    pub fn acquire_shared<'a>(
        &'a self,
        proc_array: &'a SharedProcArray<'a>,
    ) -> ShmemLWLockGuard<'a> {
        self.acquire(proc_array, ShmemLWLockMode::Shared)
    }

    /// Acquires the lock in [`ShmemLWLockMode::Exclusive`] mode across processes.
    pub fn acquire_exclusive<'a>(
        &'a self,
        proc_array: &'a SharedProcArray<'a>,
    ) -> ShmemLWLockGuard<'a> {
        self.acquire(proc_array, ShmemLWLockMode::Exclusive)
    }

    /// Non-blocking acquisition attempt (`LWLockConditionalAcquire`).
    pub fn conditional_acquire<'a>(
        &'a self,
        proc_array: &'a SharedProcArray<'a>,
        mode: ShmemLWLockMode,
    ) -> Option<ShmemLWLockGuard<'a>> {
        if self.attempt_lock(mode) {
            self.fast_acquires.fetch_add(1, Ordering::Relaxed);
            Some(ShmemLWLockGuard {
                lock: self,
                proc_array,
                mode,
            })
        } else {
            None
        }
    }

    /// Acquires the lock in `mode`, sleeping on this backend's
    /// [`CrossProcSemaphore`] if contended (`LWLockAcquire`).
    pub fn acquire<'a>(
        &'a self,
        proc_array: &'a SharedProcArray<'a>,
        mode: ShmemLWLockMode,
    ) -> ShmemLWLockGuard<'a> {
        if self.attempt_lock(mode) {
            self.fast_acquires.fetch_add(1, Ordering::Relaxed);
            return ShmemLWLockGuard {
                lock: self,
                proc_array,
                mode,
            };
        }

        let proc_no = my_proc_number().expect(
            "ShmemLWLock contention requires a registered ProcNumber (call register_backend or bind_postmaster_slot)",
        );
        let my_proc = proc_array.proc(proc_no);
        let my_sem = proc_array.sem(proc_no);

        loop {
            self.queue_self(proc_array, proc_no, mode);

            // Re-check after queuing to close the lost-wakeup window.
            if self.attempt_lock(mode) {
                if !self.dequeue_self(proc_array, proc_no) {
                    // A releaser already dequeued us and sent (or is sending)
                    // a wakeup token; consume it so future waits stay balanced.
                    my_sem.lock();
                    self.state.fetch_or(LW_FLAG_RELEASE_OK, Ordering::AcqRel);
                }
                return ShmemLWLockGuard {
                    lock: self,
                    proc_array,
                    mode,
                };
            }

            self.slow_waits.fetch_add(1, Ordering::Relaxed);
            let mut extra_waits = 0u32;
            loop {
                my_sem.lock();
                if my_proc.lw_waiting.load(Ordering::Acquire) == LW_WS_NOT_WAITING {
                    break;
                }
                extra_waits += 1;
            }
            for _ in 0..extra_waits {
                my_sem.unlock();
            }

            // Re-arm wakeup eligibility before retrying the fast path.
            self.state.fetch_or(LW_FLAG_RELEASE_OK, Ordering::AcqRel);

            if self.attempt_lock(mode) {
                return ShmemLWLockGuard {
                    lock: self,
                    proc_array,
                    mode,
                };
            }
        }
    }

    fn attempt_lock(&self, mode: ShmemLWLockMode) -> bool {
        let mut old_state = self.state.load(Ordering::Relaxed);
        loop {
            let lock_free = match mode {
                ShmemLWLockMode::Exclusive => (old_state & LW_LOCK_MASK) == 0,
                ShmemLWLockMode::Shared => {
                    (old_state & LW_VAL_EXCLUSIVE) == 0
                        && (old_state & LW_SHARED_MAX) < LW_SHARED_MAX
                }
            };
            if !lock_free {
                return false;
            }
            let desired = match mode {
                ShmemLWLockMode::Exclusive => old_state | LW_VAL_EXCLUSIVE,
                ShmemLWLockMode::Shared => old_state + LW_VAL_SHARED,
            };
            match self.state.compare_exchange_weak(
                old_state,
                desired,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => old_state = actual,
            }
        }
    }

    fn lock_wait_list(&self) {
        let mut delay = SpinDelay::new();
        loop {
            let old = self.state.fetch_or(LW_FLAG_LOCKED, Ordering::Acquire);
            if (old & LW_FLAG_LOCKED) == 0 {
                return;
            }
            while (self.state.load(Ordering::Relaxed) & LW_FLAG_LOCKED) != 0 {
                assert!(
                    delay.delay(),
                    "stuck ShmemLWLock wait-list spinlock detected"
                );
            }
        }
    }

    fn unlock_wait_list(&self) {
        self.state.fetch_and(!LW_FLAG_LOCKED, Ordering::Release);
    }

    fn queue_self(&self, proc_array: &SharedProcArray<'_>, proc_no: usize, mode: ShmemLWLockMode) {
        let proc_i32 = i32::try_from(proc_no).expect("proc_no fits in i32");
        let my_proc = proc_array.proc(proc_no);

        self.lock_wait_list();

        my_proc.lw_wait_mode.store(mode as u8, Ordering::Relaxed);
        my_proc
            .lw_wait_next
            .store(INVALID_PROC_NUMBER, Ordering::Relaxed);
        my_proc.lw_waiting.store(LW_WS_WAITING, Ordering::Release);

        let tail = self.wait_tail.load(Ordering::Relaxed);
        if tail == INVALID_PROC_NUMBER {
            self.wait_head.store(proc_i32, Ordering::Relaxed);
        } else {
            let tail_idx = usize::try_from(tail).expect("valid tail proc_no");
            proc_array
                .proc(tail_idx)
                .lw_wait_next
                .store(proc_i32, Ordering::Relaxed);
        }
        self.wait_tail.store(proc_i32, Ordering::Relaxed);
        self.state.fetch_or(LW_FLAG_HAS_WAITERS, Ordering::Release);

        self.unlock_wait_list();
    }

    /// Attempts to remove `proc_no` from the wait list before a releaser wakes
    /// it. Returns `true` if removed cleanly, or `false` if a releaser already
    /// dequeued `proc_no` for wakeup.
    fn dequeue_self(&self, proc_array: &SharedProcArray<'_>, proc_no: usize) -> bool {
        let proc_i32 = i32::try_from(proc_no).expect("proc_no fits in i32");
        let my_proc = proc_array.proc(proc_no);

        self.lock_wait_list();

        if my_proc.lw_waiting.load(Ordering::Acquire) != LW_WS_WAITING {
            self.unlock_wait_list();
            return false;
        }

        let mut prev = INVALID_PROC_NUMBER;
        let mut cur = self.wait_head.load(Ordering::Relaxed);
        while cur != INVALID_PROC_NUMBER {
            let cur_idx = usize::try_from(cur).expect("valid cur proc_no");
            let next = proc_array
                .proc(cur_idx)
                .lw_wait_next
                .load(Ordering::Relaxed);
            if cur == proc_i32 {
                if prev == INVALID_PROC_NUMBER {
                    self.wait_head.store(next, Ordering::Relaxed);
                } else {
                    let prev_idx = usize::try_from(prev).expect("valid prev proc_no");
                    proc_array
                        .proc(prev_idx)
                        .lw_wait_next
                        .store(next, Ordering::Relaxed);
                }
                if self.wait_tail.load(Ordering::Relaxed) == cur {
                    self.wait_tail.store(prev, Ordering::Relaxed);
                }
                my_proc
                    .lw_wait_next
                    .store(INVALID_PROC_NUMBER, Ordering::Relaxed);
                my_proc
                    .lw_waiting
                    .store(LW_WS_NOT_WAITING, Ordering::Release);
                if self.wait_head.load(Ordering::Relaxed) == INVALID_PROC_NUMBER {
                    self.state
                        .fetch_and(!LW_FLAG_HAS_WAITERS, Ordering::Release);
                }
                self.unlock_wait_list();
                return true;
            }
            prev = cur;
            cur = next;
        }

        self.unlock_wait_list();
        false
    }

    fn release(&self, proc_array: &SharedProcArray<'_>, mode: ShmemLWLockMode) {
        let delta = match mode {
            ShmemLWLockMode::Exclusive => LW_VAL_EXCLUSIVE,
            ShmemLWLockMode::Shared => LW_VAL_SHARED,
        };
        let old_state = self.state.fetch_sub(delta, Ordering::AcqRel);
        let new_state = old_state - delta;

        if (new_state & LW_LOCK_MASK) == 0
            && (new_state & LW_FLAG_HAS_WAITERS) != 0
            && (new_state & LW_FLAG_RELEASE_OK) != 0
        {
            self.wakeup(proc_array);
        }
    }

    fn wakeup(&self, proc_array: &SharedProcArray<'_>) {
        let mut to_wake = Vec::new();

        self.lock_wait_list();

        let mut woke_any = false;
        loop {
            let head = self.wait_head.load(Ordering::Relaxed);
            if head == INVALID_PROC_NUMBER {
                break;
            }
            let head_idx = usize::try_from(head).expect("valid head proc_no");
            let waiter = proc_array.proc(head_idx);
            let mode = ShmemLWLockMode::from_u8(waiter.lw_wait_mode.load(Ordering::Relaxed));

            if mode == ShmemLWLockMode::Exclusive && woke_any {
                break;
            }

            let next = waiter.lw_wait_next.load(Ordering::Relaxed);
            self.wait_head.store(next, Ordering::Relaxed);
            if next == INVALID_PROC_NUMBER {
                self.wait_tail.store(INVALID_PROC_NUMBER, Ordering::Relaxed);
            }
            waiter
                .lw_wait_next
                .store(INVALID_PROC_NUMBER, Ordering::Relaxed);
            waiter
                .lw_waiting
                .store(LW_WS_PENDING_WAKEUP, Ordering::Release);

            to_wake.push(head_idx);
            woke_any = true;

            if mode == ShmemLWLockMode::Exclusive {
                break;
            }
        }

        let mut clear_mask = 0u32;
        if self.wait_head.load(Ordering::Relaxed) == INVALID_PROC_NUMBER {
            clear_mask |= LW_FLAG_HAS_WAITERS;
        }
        if woke_any {
            clear_mask |= LW_FLAG_RELEASE_OK;
        }
        if clear_mask != 0 {
            self.state.fetch_and(!clear_mask, Ordering::Release);
        }

        self.unlock_wait_list();

        // Wake dequeued processes outside the wait-list spinlock.
        for proc_no in to_wake {
            proc_array
                .proc(proc_no)
                .lw_waiting
                .store(LW_WS_NOT_WAITING, Ordering::Release);
            proc_array.sem(proc_no).unlock();
        }
    }
}

/// RAII guard holding a [`ShmemLWLock`] in shared or exclusive mode.
pub struct ShmemLWLockGuard<'a> {
    lock: &'a ShmemLWLock,
    proc_array: &'a SharedProcArray<'a>,
    mode: ShmemLWLockMode,
}

impl ShmemLWLockGuard<'_> {
    /// Returns the mode in which this guard holds the lock.
    pub const fn mode(&self) -> ShmemLWLockMode {
        self.mode
    }
}

impl Drop for ShmemLWLockGuard<'_> {
    fn drop(&mut self) {
        self.lock.release(self.proc_array, self.mode);
    }
}

/// Wrapper providing typed shared-memory access protected by a [`ShmemLWLock`].
pub struct ShmemLockedRef<'a, T> {
    value: &'a T,
    _guard: ShmemLWLockGuard<'a>,
}

impl<'a, T> ShmemLockedRef<'a, T> {
    /// Wraps a shared reference paired with an active [`ShmemLWLockGuard`].
    pub const fn new(value: &'a T, guard: ShmemLWLockGuard<'a>) -> Self {
        Self {
            value,
            _guard: guard,
        }
    }
}

impl<T> Deref for ShmemLockedRef<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.value
    }
}

/// Wrapper providing mutable shared-memory access protected by an exclusive
/// [`ShmemLWLock`].
pub struct ShmemLockedMut<'a, T> {
    value: &'a mut T,
    _guard: ShmemLWLockGuard<'a>,
}

impl<'a, T> ShmemLockedMut<'a, T> {
    /// Wraps a mutable reference paired with an exclusive [`ShmemLWLockGuard`].
    pub fn new(value: &'a mut T, guard: ShmemLWLockGuard<'a>) -> Self {
        debug_assert_eq!(guard.mode(), ShmemLWLockMode::Exclusive);
        Self {
            value,
            _guard: guard,
        }
    }
}

impl<T> Deref for ShmemLockedMut<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.value
    }
}

impl<T> DerefMut for ShmemLockedMut<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value
    }
}
