//! Shared identifiers, types, and utilities used across `f1`.

/// Unique identifier for a node in a distributed cluster.
pub type NodeId = u64;

/// Log sequence number (LSN) representing a byte offset in the WAL stream.
pub type Lsn = u64;

/// Transaction identifier (XID).
pub type Xid = u64;

/// Raft consensus term number.
pub type Term = u64;
