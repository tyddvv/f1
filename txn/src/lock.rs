//! PostgreSQL Heavyweight Lock Manager, Row-Level Lock Matrix, and Deadlock Detector
//! (`src/backend/storage/lmgr/lock.c`, `deadlock.c`, `src/include/storage/lockdefs.h`).
//!
//! Implements:
//! - PostgreSQL's **8 Table Lock Modes** (`AccessShare` .. `AccessExclusive`) with
//!   the exact 8×8 conflict matrix.
//! - PostgreSQL's **4 Row-Level Lock Strengths** (`ForKeyShare`, `ForShare`,
//!   `ForNoKeyUpdate`, `ForUpdate`) with the exact 4×4 conflict matrix:
//!   - `ForKeyShare` (taken automatically on referenced parent rows by `FOREIGN KEY`
//!     checks) conflicts **only** with `ForUpdate`—so updating non-key columns on a
//!     parent row (`ForNoKeyUpdate`) does **not** block concurrent child FK inserts!
//! - Wait-for graph cycle detection (`DeadlockCheck` -> SQLSTATE `40P01`).
//! - `NOWAIT` (`55P03`) and `SKIP LOCKED` policies.

use crate::error::TxnError;
use catalog::Oid;
use disk_manager::{ItemPointer, TransactionId};
use std::collections::{HashMap, HashSet};
use std::sync::{Condvar, Mutex};

/// PostgreSQL's 8 table-level lock modes (`LOCKMODE` in `lockdefs.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TableLockMode {
    /// `ACCESS SHARE` (`SELECT`). Conflicts only with `AccessExclusive`.
    AccessShare = 0,
    /// `ROW SHARE` (`SELECT ... FOR UPDATE / FOR SHARE`).
    RowShare = 1,
    /// `ROW EXCLUSIVE` (`INSERT`, `UPDATE`, `DELETE`).
    RowExclusive = 2,
    /// `SHARE UPDATE EXCLUSIVE` (`VACUUM`, `ANALYZE`, `CREATE INDEX CONCURRENTLY`).
    ShareUpdateExclusive = 3,
    /// `SHARE` (`CREATE INDEX`).
    Share = 4,
    /// `SHARE ROW EXCLUSIVE` (`CREATE TRIGGER`, some `ALTER TABLE`).
    ShareRowExclusive = 5,
    /// `EXCLUSIVE` (blocks concurrent writes and `FOR SHARE`, allows plain `SELECT`).
    Exclusive = 6,
    /// `ACCESS EXCLUSIVE` (`DROP TABLE`, `TRUNCATE`, `ALTER TABLE`). Conflicts with all modes.
    AccessExclusive = 7,
}

impl TableLockMode {
    /// Exact PostgreSQL 8×8 table lock conflict matrix (`lock.c`).
    pub const fn conflicts_with(self, other: Self) -> bool {
        // Matrix indexed as [self][other], symmetric.
        const MATRIX: [[bool; 8]; 8] = [
            // AS     RS     RE     SUE    S      SRE    E      AE
            [false, false, false, false, false, false, false, true], // AccessShare
            [false, false, false, false, false, false, true, true],  // RowShare
            [false, false, false, false, true, true, true, true],    // RowExclusive
            [false, false, false, true, true, true, true, true],     // ShareUpdateExclusive
            [false, false, true, true, false, true, true, true],     // Share
            [false, false, true, true, true, true, true, true],      // ShareRowExclusive
            [false, true, true, true, true, true, true, true],       // Exclusive
            [true, true, true, true, true, true, true, true],        // AccessExclusive
        ];
        MATRIX[self as usize][other as usize]
    }
}

/// PostgreSQL's 4 row-level lock strengths (`LockTupleMode` in `lockdefs.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum RowLockMode {
    /// `FOR KEY SHARE` — weakest row lock; taken on referenced parent rows by `FOREIGN KEY`.
    /// Conflicts **only** with [`RowLockMode::ForUpdate`].
    ForKeyShare = 0,
    /// `FOR SHARE` — prevents any concurrent modification or delete.
    /// Conflicts with [`RowLockMode::ForNoKeyUpdate`] and [`RowLockMode::ForUpdate`].
    ForShare = 1,
    /// `FOR NO KEY UPDATE` — taken by `UPDATE` that does not touch key columns.
    /// Does **not** conflict with [`RowLockMode::ForKeyShare`].
    ForNoKeyUpdate = 2,
    /// `FOR UPDATE` — strongest row lock; taken by `DELETE`, key-modifying `UPDATE`,
    /// and `SELECT ... FOR UPDATE`. Conflicts with all 4 modes.
    ForUpdate = 3,
}

impl RowLockMode {
    /// Exact PostgreSQL 4×4 row-level lock conflict matrix (`heapam.c`).
    pub const fn conflicts_with(self, other: Self) -> bool {
        const MATRIX: [[bool; 4]; 4] = [
            // KeyShr Share  NoKey  Update
            [false, false, false, true], // ForKeyShare
            [false, false, true, true],  // ForShare
            [false, true, true, true],   // ForNoKeyUpdate
            [true, true, true, true],    // ForUpdate
        ];
        MATRIX[self as usize][other as usize]
    }
}

/// Behavior when a requested lock is currently held in a conflicting mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LockWaitPolicy {
    /// Block until the conflicting holder commits/aborts (with deadlock detection).
    #[default]
    Wait,
    /// Immediately return [`TxnError::LockNotAvailable`] (`55P03`) instead of waiting.
    NoWait,
    /// Skip locked rows (`SELECT ... FOR UPDATE SKIP LOCKED`).
    SkipLocked,
}

/// Lockable resource identifier (`LOCKTAG` in `lock.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LockTag {
    /// Relation-level lock (`LOCKTAG_RELATION`).
    Relation(Oid),
    /// Tuple-level row lock (`LOCKTAG_TUPLE`).
    Tuple {
        /// Owning relation OID.
        rel_oid: Oid,
        /// Physical tuple address.
        ctid: ItemPointer,
    },
    /// Virtual transaction / XID completion lock (`LOCKTAG_TRANSACTION`), used
    /// to wait for a concurrent transaction to commit or abort (`XactLockTableWait`).
    Transaction(TransactionId),
}

/// Outcome of a row-lock acquisition attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockAcquireResult {
    /// Lock granted to the caller.
    Granted,
    /// Row was locked by another transaction and [`LockWaitPolicy::SkipLocked`] was requested.
    Skipped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LockMode {
    Table(TableLockMode),
    Row(RowLockMode),
    XactExclusive,
    XactWaitShare,
}

impl LockMode {
    fn conflicts_with(self, other: Self) -> bool {
        match (self, other) {
            (Self::Table(a), Self::Table(b)) => a.conflicts_with(b),
            (Self::Row(a), Self::Row(b)) => a.conflicts_with(b),
            (Self::XactExclusive, Self::XactWaitShare | Self::XactExclusive)
            | (Self::XactWaitShare, Self::XactExclusive) => true,
            _ => false,
        }
    }
}

#[derive(Default)]
struct LockTableState {
    /// Map: `LockTag` -> (holder XID -> held modes for that XID).
    holders: HashMap<LockTag, HashMap<TransactionId, Vec<LockMode>>>,
    /// Reverse index: XID -> all `LockTag`s currently held by this XID (for O(k) release on commit/abort).
    xid_locks: HashMap<TransactionId, HashSet<LockTag>>,
    /// Wait-for graph: waiter XID -> set of blocker XIDs it is currently blocked on.
    wait_for: HashMap<TransactionId, HashSet<TransactionId>>,
}

impl LockTableState {
    fn conflicting_holders(
        &self,
        tag: LockTag,
        requester: TransactionId,
        mode: LockMode,
    ) -> Vec<TransactionId> {
        let Some(tag_holders) = self.holders.get(&tag) else {
            return Vec::new();
        };
        let mut conflicts = Vec::new();
        for (&holder_xid, modes) in tag_holders {
            if holder_xid == requester {
                continue;
            }
            if modes.iter().any(|&held| held.conflicts_with(mode)) {
                conflicts.push(holder_xid);
            }
        }
        conflicts.sort_unstable();
        conflicts
    }

    fn grant(&mut self, tag: LockTag, xid: TransactionId, mode: LockMode) {
        let entry = self.holders.entry(tag).or_default().entry(xid).or_default();
        if !entry.contains(&mode) {
            entry.push(mode);
        }
        self.xid_locks.entry(xid).or_default().insert(tag);
    }

    /// Runs PostgreSQL-style DFS cycle detection (`DeadLockCheck`) on the
    /// wait-for graph starting from `start_xid`. Returns `Some(cycle)` if adding
    /// `start_xid -> blockers` creates a deadlock cycle.
    fn detect_deadlock(
        &self,
        start_xid: TransactionId,
        blockers: &[TransactionId],
    ) -> Option<Vec<TransactionId>> {
        let mut path = vec![start_xid];
        let mut visited = HashSet::new();
        for &blocker in blockers {
            if self.dfs_cycle(blocker, start_xid, &mut visited, &mut path) {
                return Some(path);
            }
        }
        None
    }

    fn dfs_cycle(
        &self,
        current: TransactionId,
        target: TransactionId,
        visited: &mut HashSet<TransactionId>,
        path: &mut Vec<TransactionId>,
    ) -> bool {
        path.push(current);
        if current == target {
            return true;
        }
        if !visited.insert(current) {
            path.pop();
            return false;
        }
        if let Some(nexts) = self.wait_for.get(&current) {
            for &next in nexts {
                if self.dfs_cycle(next, target, visited, path) {
                    return true;
                }
            }
        }
        path.pop();
        false
    }

    fn release_all(&mut self, xid: TransactionId) {
        self.wait_for.remove(&xid);
        for blockers in self.wait_for.values_mut() {
            blockers.remove(&xid);
        }
        if let Some(tags) = self.xid_locks.remove(&xid) {
            for tag in tags {
                if let Some(tag_holders) = self.holders.get_mut(&tag) {
                    tag_holders.remove(&xid);
                    if tag_holders.is_empty() {
                        self.holders.remove(&tag);
                    }
                }
            }
        }
    }
}

/// Thread-safe PostgreSQL-style Heavyweight Lock Manager with wait-for graph
/// deadlock detection.
#[derive(Default)]
pub struct LockManager {
    state: Mutex<LockTableState>,
    cv: Condvar,
}

impl LockManager {
    /// Creates an empty [`LockManager`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a transaction's own exclusive `LOCKTAG_TRANSACTION` lock
    /// (held until commit/abort so other transactions can wait on `xid` via
    /// [`wait_for_xid`](Self::wait_for_xid)).
    pub fn register_xid_lock(&self, xid: TransactionId) {
        let mut st = self.state.lock().expect("lock manager poisoned");
        st.grant(LockTag::Transaction(xid), xid, LockMode::XactExclusive);
    }

    /// Waits for `target_xid` to commit or abort (`XactLockTableWait` in `lmgr.c`),
    /// with full deadlock detection.
    pub fn wait_for_xid(
        &self,
        waiter_xid: TransactionId,
        target_xid: TransactionId,
        policy: LockWaitPolicy,
    ) -> Result<LockAcquireResult, TxnError> {
        if waiter_xid == target_xid {
            return Ok(LockAcquireResult::Granted);
        }
        let res = self.acquire_internal(
            waiter_xid,
            LockTag::Transaction(target_xid),
            LockMode::XactWaitShare,
            policy,
            false,
        )?;
        Ok(res)
    }

    /// Acquires a relation-level lock in `mode`.
    pub fn lock_table(
        &self,
        xid: TransactionId,
        rel_oid: Oid,
        mode: TableLockMode,
        policy: LockWaitPolicy,
    ) -> Result<LockAcquireResult, TxnError> {
        self.acquire_internal(
            xid,
            LockTag::Relation(rel_oid),
            LockMode::Table(mode),
            policy,
            true,
        )
    }

    /// Acquires a row-level lock on `(rel_oid, ctid)` in `mode` (`LockTuple`).
    pub fn lock_row(
        &self,
        xid: TransactionId,
        rel_oid: Oid,
        ctid: ItemPointer,
        mode: RowLockMode,
        policy: LockWaitPolicy,
    ) -> Result<LockAcquireResult, TxnError> {
        self.acquire_internal(
            xid,
            LockTag::Tuple { rel_oid, ctid },
            LockMode::Row(mode),
            policy,
            true,
        )
    }

    /// Checks whether any other transaction currently holds a conflicting row lock
    /// on `(rel_oid, ctid)` without waiting or mutating state.
    pub fn conflicting_row_holders(
        &self,
        xid: TransactionId,
        rel_oid: Oid,
        ctid: ItemPointer,
        mode: RowLockMode,
    ) -> Vec<TransactionId> {
        let st = self.state.lock().expect("lock manager poisoned");
        st.conflicting_holders(LockTag::Tuple { rel_oid, ctid }, xid, LockMode::Row(mode))
    }

    /// Checks whether `xid` holds any row lock of strength `>= mode` on `(rel_oid, ctid)`.
    pub fn holds_row_lock(
        &self,
        xid: TransactionId,
        rel_oid: Oid,
        ctid: ItemPointer,
        min_mode: RowLockMode,
    ) -> bool {
        let st = self.state.lock().expect("lock manager poisoned");
        st.holders
            .get(&LockTag::Tuple { rel_oid, ctid })
            .and_then(|m| m.get(&xid))
            .is_some_and(|modes| {
                modes
                    .iter()
                    .any(|m| matches!(m, LockMode::Row(r) if *r >= min_mode))
            })
    }

    /// Releases all locks held by `xid` (called on `COMMIT` or `ABORT`, enforcing
    /// Strict 2PL for acquired locks) and wakes all waiting transactions.
    pub fn release_all(&self, xid: TransactionId) {
        let mut st = self.state.lock().expect("lock manager poisoned");
        st.release_all(xid);
        self.cv.notify_all();
    }

    fn acquire_internal(
        &self,
        xid: TransactionId,
        tag: LockTag,
        mode: LockMode,
        policy: LockWaitPolicy,
        keep_lock: bool,
    ) -> Result<LockAcquireResult, TxnError> {
        let mut st = self.state.lock().expect("lock manager poisoned");
        loop {
            let conflicts = st.conflicting_holders(tag, xid, mode);
            if conflicts.is_empty() {
                st.wait_for.remove(&xid);
                if keep_lock {
                    st.grant(tag, xid, mode);
                }
                return Ok(LockAcquireResult::Granted);
            }

            match policy {
                LockWaitPolicy::NoWait => {
                    return Err(TxnError::LockNotAvailable {
                        target: format!("{tag:?}"),
                        holder: conflicts[0],
                    });
                }
                LockWaitPolicy::SkipLocked => {
                    return Ok(LockAcquireResult::Skipped);
                }
                LockWaitPolicy::Wait => {
                    if let Some(cycle) = st.detect_deadlock(xid, &conflicts) {
                        st.wait_for.remove(&xid);
                        return Err(TxnError::DeadlockDetected { cycle });
                    }
                    let wait_set = st.wait_for.entry(xid).or_default();
                    wait_set.clear();
                    for &c in &conflicts {
                        wait_set.insert(c);
                    }
                    st = self.cv.wait(st).expect("lock manager condvar poisoned");
                }
            }
        }
    }
}
