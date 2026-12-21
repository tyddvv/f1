//! Write-ahead log (WAL) records and recovery interfaces.

use common::{Lsn, Xid};

/// Header describing a single write-ahead log record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalRecordHeader {
    /// Log sequence number assigned to this record.
    pub lsn: Lsn,
    /// Transaction that produced this record.
    pub xid: Xid,
    /// Payload length in bytes.
    pub len: u32,
}
