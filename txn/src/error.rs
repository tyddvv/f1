//! PostgreSQL SQLSTATE-compatible transaction and locking errors.

use disk_manager::TransactionId;
use std::fmt;

/// Errors returned by transaction locking and deadlock detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TxnError {
    /// Transaction is not active (already committed or aborted).
    TransactionNotActive(TransactionId),
    /// Unknown transaction ID.
    UnknownTransaction(TransactionId),
    /// Wait-for graph cycle detected by the deadlock detector (SQLSTATE `40P01`).
    DeadlockDetected {
        /// Cycle of transaction IDs involved in the deadlock.
        cycle: Vec<TransactionId>,
    },
    /// Lock could not be acquired immediately under `NOWAIT` (SQLSTATE `55P03`).
    LockNotAvailable {
        /// Description of the contended lock target.
        target: String,
        /// Transaction currently holding the conflicting lock.
        holder: TransactionId,
    },
}

impl TxnError {
    /// Returns the 5-character PostgreSQL SQLSTATE error code.
    pub const fn sqlstate(&self) -> &'static str {
        match self {
            Self::TransactionNotActive(_) | Self::UnknownTransaction(_) => "25P01",
            Self::DeadlockDetected { .. } => "40P01",
            Self::LockNotAvailable { .. } => "55P03",
        }
    }
}

impl fmt::Display for TxnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TransactionNotActive(xid) => {
                write!(f, "transaction {xid} is no longer active")
            }
            Self::UnknownTransaction(xid) => write!(f, "unknown transaction {xid}"),
            Self::DeadlockDetected { cycle } => {
                write!(f, "deadlock detected involving transactions {cycle:?}")
            }
            Self::LockNotAvailable { target, holder } => {
                write!(
                    f,
                    "could not obtain lock on {target} (held by transaction {holder})"
                )
            }
        }
    }
}

impl std::error::Error for TxnError {}
