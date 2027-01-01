//! Unit and concurrency tests for PostgreSQL Strict 2PL locking
//! (`TableLockMode`, `RowLockMode`, `LockManager`, `NOWAIT`, `SKIP LOCKED`,
//! `XactLockTableWait`, and Wait-For Graph deadlock detection).

use disk_manager::ItemPointer;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;
use txn::{LockAcquireResult, LockManager, LockWaitPolicy, RowLockMode, TableLockMode, TxnError};

#[test]
fn postgres_table_and_row_lock_conflict_matrices() {
    // 8x8 Table Lock conflict matrix (`lock.c`)
    assert!(!TableLockMode::AccessShare.conflicts_with(TableLockMode::RowExclusive));
    assert!(!TableLockMode::AccessShare.conflicts_with(TableLockMode::Exclusive));
    assert!(TableLockMode::AccessShare.conflicts_with(TableLockMode::AccessExclusive));
    assert!(TableLockMode::RowExclusive.conflicts_with(TableLockMode::Share));
    assert!(!TableLockMode::RowExclusive.conflicts_with(TableLockMode::RowExclusive));
    assert!(!TableLockMode::Share.conflicts_with(TableLockMode::Share));
    assert!(TableLockMode::ShareUpdateExclusive.conflicts_with(TableLockMode::ShareUpdateExclusive));
    assert!(TableLockMode::AccessExclusive.conflicts_with(TableLockMode::AccessShare));

    // 4x4 Row Lock conflict matrix (`heapam.c`)
    // FOR KEY SHARE conflicts ONLY with FOR UPDATE!
    assert!(!RowLockMode::ForKeyShare.conflicts_with(RowLockMode::ForKeyShare));
    assert!(!RowLockMode::ForKeyShare.conflicts_with(RowLockMode::ForShare));
    assert!(!RowLockMode::ForKeyShare.conflicts_with(RowLockMode::ForNoKeyUpdate));
    assert!(RowLockMode::ForKeyShare.conflicts_with(RowLockMode::ForUpdate));

    // FOR SHARE conflicts with FOR NO KEY UPDATE and FOR UPDATE.
    assert!(!RowLockMode::ForShare.conflicts_with(RowLockMode::ForShare));
    assert!(RowLockMode::ForShare.conflicts_with(RowLockMode::ForNoKeyUpdate));
    assert!(RowLockMode::ForShare.conflicts_with(RowLockMode::ForUpdate));

    // FOR NO KEY UPDATE conflicts with everything except FOR KEY SHARE.
    assert!(!RowLockMode::ForNoKeyUpdate.conflicts_with(RowLockMode::ForKeyShare));
    assert!(RowLockMode::ForNoKeyUpdate.conflicts_with(RowLockMode::ForNoKeyUpdate));
    assert!(RowLockMode::ForNoKeyUpdate.conflicts_with(RowLockMode::ForUpdate));

    // FOR UPDATE conflicts with all 4 modes.
    assert!(RowLockMode::ForUpdate.conflicts_with(RowLockMode::ForKeyShare));
    assert!(RowLockMode::ForUpdate.conflicts_with(RowLockMode::ForUpdate));
}

#[test]
fn strict_2pl_blocks_conflicting_writer_until_release_all() {
    let lm = Arc::new(LockManager::new());
    let row = ItemPointer {
        block: 0,
        offset: 1,
    };

    // T1 acquires FOR UPDATE (growing phase).
    lm.lock_row(1, 100, row, RowLockMode::ForUpdate, LockWaitPolicy::Wait)
        .unwrap();
    assert!(lm.holds_row_lock(1, 100, row, RowLockMode::ForUpdate));
    assert_eq!(
        lm.conflicting_row_holders(2, 100, row, RowLockMode::ForNoKeyUpdate),
        vec![1]
    );

    // T2 attempts to lock the same row on a background thread and must wait until T1 releases.
    let acquired = Arc::new(AtomicBool::new(false));
    let lm2 = Arc::clone(&lm);
    let acq2 = Arc::clone(&acquired);
    let handle = thread::spawn(move || {
        let res = lm2.lock_row(2, 100, row, RowLockMode::ForUpdate, LockWaitPolicy::Wait);
        acq2.store(true, Ordering::SeqCst);
        res
    });

    thread::sleep(Duration::from_millis(25));
    assert!(
        !acquired.load(Ordering::SeqCst),
        "Strict 2PL must block conflicting transaction until holder commits/aborts"
    );

    // T1 commits/aborts -> releases all locks (shrinking phase at EOT) -> T2 wakes up and acquires!
    lm.release_all(1);
    assert_eq!(handle.join().unwrap().unwrap(), LockAcquireResult::Granted);
    assert!(acquired.load(Ordering::SeqCst));
    lm.release_all(2);
}

#[test]
fn lock_manager_nowait_skip_locked_and_wait_for_xid() {
    let lm = Arc::new(LockManager::new());
    let row = ItemPointer {
        block: 0,
        offset: 1,
    };

    lm.register_xid_lock(10);
    lm.lock_row(10, 100, row, RowLockMode::ForUpdate, LockWaitPolicy::Wait)
        .unwrap();

    // NOWAIT immediately returns 55P03 LockNotAvailable.
    let err = lm
        .lock_row(11, 100, row, RowLockMode::ForUpdate, LockWaitPolicy::NoWait)
        .unwrap_err();
    assert_eq!(err.sqlstate(), "55P03");

    // SKIP LOCKED returns Skipped without blocking.
    assert_eq!(
        lm.lock_row(
            11,
            100,
            row,
            RowLockMode::ForUpdate,
            LockWaitPolicy::SkipLocked
        )
        .unwrap(),
        LockAcquireResult::Skipped
    );

    // wait_for_xid (`XactLockTableWait`) blocks until T10 finishes and calls release_all.
    let lm_wait = Arc::clone(&lm);
    let waiter = thread::spawn(move || lm_wait.wait_for_xid(11, 10, LockWaitPolicy::Wait));
    thread::sleep(Duration::from_millis(20));
    lm.release_all(10);
    assert_eq!(waiter.join().unwrap().unwrap(), LockAcquireResult::Granted);
}

#[test]
fn wait_for_graph_detects_two_way_and_three_way_deadlocks() {
    // --- 2-way deadlock: T20 (A -> B) vs T21 (B -> A) ---
    let lm = Arc::new(LockManager::new());
    let row_a = ItemPointer {
        block: 0,
        offset: 1,
    };
    let row_b = ItemPointer {
        block: 0,
        offset: 2,
    };
    let barrier = Arc::new(Barrier::new(2));

    let (lm1, b1) = (Arc::clone(&lm), Arc::clone(&barrier));
    let h1 = thread::spawn(move || {
        lm1.lock_row(20, 100, row_a, RowLockMode::ForUpdate, LockWaitPolicy::Wait)
            .unwrap();
        b1.wait();
        let res = lm1.lock_row(20, 100, row_b, RowLockMode::ForUpdate, LockWaitPolicy::Wait);
        lm1.release_all(20);
        res
    });

    let (lm2, b2) = (Arc::clone(&lm), Arc::clone(&barrier));
    let h2 = thread::spawn(move || {
        lm2.lock_row(21, 100, row_b, RowLockMode::ForUpdate, LockWaitPolicy::Wait)
            .unwrap();
        b2.wait();
        let res = lm2.lock_row(21, 100, row_a, RowLockMode::ForUpdate, LockWaitPolicy::Wait);
        lm2.release_all(21);
        res
    });

    let results = [h1.join().unwrap(), h2.join().unwrap()];
    let deadlocks = results
        .iter()
        .filter(|r| matches!(r, Err(TxnError::DeadlockDetected { .. })))
        .count();
    assert_eq!(deadlocks, 1);

    // --- 3-way deadlock: T30 (A -> B), T31 (B -> C), T32 (C -> A) ---
    let row_c = ItemPointer {
        block: 0,
        offset: 3,
    };
    let barrier3 = Arc::new(Barrier::new(3));
    let targets = [(30, row_a, row_b), (31, row_b, row_c), (32, row_c, row_a)];
    let handles: Vec<_> = targets
        .into_iter()
        .map(|(xid, first, second)| {
            let lm_t = Arc::clone(&lm);
            let b_t = Arc::clone(&barrier3);
            thread::spawn(move || {
                lm_t.lock_row(
                    xid,
                    100,
                    first,
                    RowLockMode::ForUpdate,
                    LockWaitPolicy::Wait,
                )
                .unwrap();
                b_t.wait();
                let res = lm_t.lock_row(
                    xid,
                    100,
                    second,
                    RowLockMode::ForUpdate,
                    LockWaitPolicy::Wait,
                );
                lm_t.release_all(xid);
                res
            })
        })
        .collect();

    let results3: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let deadlocks3 = results3
        .iter()
        .filter(|r| matches!(r, Err(TxnError::DeadlockDetected { .. })))
        .count();
    assert_eq!(deadlocks3, 1);
}
