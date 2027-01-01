//! Transaction manager, Strict 2PL heavyweight/row locking, and deadlock detection.

pub mod error;
pub mod lock;

pub use error::TxnError;
pub use lock::{
    LockAcquireResult, LockManager, LockTag, LockWaitPolicy, RowLockMode, TableLockMode,
};

use common::Xid;

/// Lifecycle state of a database transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxnState {
    /// Transaction is actively reading/writing.
    Active,
    /// Transaction has durably committed.
    Committed,
    /// Transaction has rolled back.
    Aborted,
}

/// Lightweight handle describing a transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transaction {
    /// Unique transaction identifier.
    pub xid: Xid,
    /// Current transaction lifecycle state.
    pub state: TxnState,
}
