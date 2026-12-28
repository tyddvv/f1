//! Integration and concurrency stress tests for PostgreSQL's three-layer
//! synchronization stack in `common::sync`:
//! 1. `SpinLock` (`s_lock.h`)
//! 2. `PGSemaphore` & `PgProc` (`pg_sema.h`)
//! 3. `LWLock` & `LWLockPadded` (`lwlock.h` / `lwlock.c`)

use common::sync::{
    current_proc, LWLock, LWLockMode, LWLockPadded, LWLockTranche, PGSemaphore, SpinDelayStatus,
    SpinLock, SpinLockError,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

#[test]
fn spinlock_basic_try_acquire_and_stuck_safety_valve() {
    let lock = SpinLock::new();
    assert!(!lock.is_locked());

    let guard = lock.acquire();
    assert!(lock.is_locked());
    assert!(lock.try_acquire().is_none());

    // Verify safety valve triggers SpinLockError::Stuck instead of spinning forever.
    let status = SpinDelayStatus::with_params(4, 100, 500);
    let err = lock.acquire_checked(status, 2).unwrap_err();
    assert_eq!(err, SpinLockError::Stuck { delays: 3 });

    drop(guard);
    assert!(!lock.is_locked());
    assert!(lock.try_acquire().is_some());
}

#[test]
fn spinlock_mutual_exclusion_under_contention() {
    let lock = Arc::new(SpinLock::new());
    let counter = Arc::new(AtomicUsize::new(0));
    let threads = 8;
    let iters = 2_000;
    let barrier = Arc::new(Barrier::new(threads));

    let mut handles = Vec::new();
    for _ in 0..threads {
        let lock = Arc::clone(&lock);
        let counter = Arc::clone(&counter);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            for _ in 0..iters {
                let _g = lock.acquire();
                // Non-atomic read-modify-write protected strictly by SpinLock.
                let cur = counter.load(Ordering::Relaxed);
                counter.store(cur + 1, Ordering::Relaxed);
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::SeqCst), threads * iters);
    assert!(!lock.is_locked());
}

#[test]
fn pg_semaphore_blocking_wakeup_timeout_and_reset() {
    let sem = Arc::new(PGSemaphore::new(0));
    assert_eq!(sem.count(), 0);
    assert!(!sem.try_lock());
    assert!(!sem.lock_timeout(Duration::from_millis(5)));

    let sem_bg = Arc::clone(&sem);
    let woken = Arc::new(AtomicUsize::new(0));
    let woken_bg = Arc::clone(&woken);

    let worker = thread::spawn(move || {
        sem_bg.lock();
        woken_bg.fetch_add(1, Ordering::SeqCst);
    });

    thread::sleep(Duration::from_millis(10));
    assert_eq!(woken.load(Ordering::SeqCst), 0);

    sem.unlock();
    worker.join().unwrap();
    assert_eq!(woken.load(Ordering::SeqCst), 1);
    assert_eq!(sem.count(), 0);

    sem.unlock();
    sem.unlock();
    assert_eq!(sem.count(), 2);
    sem.reset();
    assert_eq!(sem.count(), 0);
}

#[test]
fn current_proc_is_persistent_per_thread_and_unique_across_threads() {
    let main_proc_a = current_proc();
    let main_proc_b = current_proc();
    assert_eq!(main_proc_a.backend_id, main_proc_b.backend_id);
    assert!(Arc::ptr_eq(&main_proc_a, &main_proc_b));

    let other_id = thread::spawn(|| current_proc().backend_id).join().unwrap();
    assert_ne!(main_proc_a.backend_id, other_id);
}

#[test]
fn lwlock_fast_path_shared_concurrency_and_conditional_conflicts() {
    let lock = LWLockPadded::new(LWLockTranche::BufferContent);
    assert_eq!(std::mem::align_of::<LWLockPadded>(), 128);
    assert_eq!(lock.tranche(), LWLockTranche::BufferContent);

    let r1 = lock.acquire_shared();
    let r2 = lock.acquire_shared();
    let r3 = lock.conditional_acquire(LWLockMode::Shared).unwrap();

    assert_eq!(lock.shared_count(), 3);
    assert!(!lock.is_exclusively_locked());
    assert!(lock.conditional_acquire(LWLockMode::Exclusive).is_none());

    drop(r1);
    drop(r2);
    drop(r3);
    assert_eq!(lock.shared_count(), 0);

    let w = lock.acquire_exclusive();
    assert!(lock.is_exclusively_locked());
    assert_eq!(w.mode(), LWLockMode::Exclusive);
    assert!(lock.conditional_acquire(LWLockMode::Shared).is_none());
    assert!(lock.conditional_acquire(LWLockMode::Exclusive).is_none());

    let stats = lock.stats();
    assert_eq!(stats.fast_acquires, 4);
    assert_eq!(stats.slow_waits, 0);
}

#[test]
fn lwlock_slow_path_wakes_multiple_queued_readers_concurrently() {
    let lock = Arc::new(LWLock::new(LWLockTranche::BufferMapping));
    let writer_guard = lock.acquire_exclusive();

    let reader_count = 4;
    let active_readers = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));
    let all_readers_inside = Arc::new(Barrier::new(reader_count));

    let mut handles = Vec::new();
    for _ in 0..reader_count {
        let lock = Arc::clone(&lock);
        let active = Arc::clone(&active_readers);
        let max_c = Arc::clone(&max_concurrent);
        let inside = Arc::clone(&all_readers_inside);
        handles.push(thread::spawn(move || {
            let _g = lock.acquire_shared();
            let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
            max_c.fetch_max(cur, Ordering::SeqCst);
            // All 4 woken readers must be able to hold Shared simultaneously.
            inside.wait();
            active.fetch_sub(1, Ordering::SeqCst);
        }));
    }

    // Give readers time to enqueue on the wait list and sleep on PGSemaphore.
    thread::sleep(Duration::from_millis(20));
    assert!(lock.has_waiters());

    // Release exclusive lock -> LWLockWakeup wakes all 4 shared readers at once.
    drop(writer_guard);

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(max_concurrent.load(Ordering::SeqCst), reader_count);
    assert!(lock.stats().slow_waits >= 1);
    assert!(!lock.has_waiters());
    assert_eq!(lock.shared_count(), 0);
    assert!(!lock.is_exclusively_locked());
}

#[test]
fn lwlock_high_contention_reader_writer_invariant_stress() {
    let lock = Arc::new(LWLock::new(LWLockTranche::WalInsert));
    let active_readers = Arc::new(AtomicUsize::new(0));
    let active_writers = Arc::new(AtomicUsize::new(0));
    let writes_done = Arc::new(AtomicUsize::new(0));

    let num_readers = 6;
    let num_writers = 4;
    let iters = 400;
    let barrier = Arc::new(Barrier::new(num_readers + num_writers));

    let mut handles = Vec::new();

    for _ in 0..num_readers {
        let lock = Arc::clone(&lock);
        let ar = Arc::clone(&active_readers);
        let aw = Arc::clone(&active_writers);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            for _ in 0..iters {
                let _g = lock.acquire_shared();
                ar.fetch_add(1, Ordering::SeqCst);
                assert_eq!(
                    aw.load(Ordering::SeqCst),
                    0,
                    "reader observed active writer!"
                );
                thread::yield_now();
                ar.fetch_sub(1, Ordering::SeqCst);
            }
        }));
    }

    for _ in 0..num_writers {
        let lock = Arc::clone(&lock);
        let ar = Arc::clone(&active_readers);
        let aw = Arc::clone(&active_writers);
        let wd = Arc::clone(&writes_done);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            for _ in 0..iters {
                let _g = lock.acquire_exclusive();
                let prev_w = aw.fetch_add(1, Ordering::SeqCst);
                assert_eq!(prev_w, 0, "two writers active simultaneously!");
                assert_eq!(
                    ar.load(Ordering::SeqCst),
                    0,
                    "writer observed active reader!"
                );
                wd.fetch_add(1, Ordering::Relaxed);
                thread::yield_now();
                aw.fetch_sub(1, Ordering::SeqCst);
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(writes_done.load(Ordering::SeqCst), num_writers * iters);
    assert_eq!(lock.shared_count(), 0);
    assert!(!lock.is_exclusively_locked());
    assert!(!lock.has_waiters());
}
