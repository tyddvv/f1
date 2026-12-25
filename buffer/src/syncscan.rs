//! PostgreSQL-style Synchronized Sequential Scans (`src/backend/access/heap/syncscan.c`).
//!
//! When a large table is scanned sequentially by multiple queries at the same
//! time, a late-starting scan joins the leader's current block position instead
//! of starting at block `0`, riding along on pages already loaded into the
//! buffer pool and wrapping around to `0` at the end of the relation.
//!
//! Mirrors PostgreSQL's shared-memory LRU (`ss_get_location` /
//! `ss_report_location`) with `SYNC_SCAN_NELEM = 20` tracked relations.

use disk_manager::{BlockNumber, ForkNumber, RelFileLocator};
use std::collections::VecDeque;
use std::sync::Mutex;

/// Maximum number of relations tracked simultaneously in [`SyncScanTable`]
/// (matches PostgreSQL's `SYNC_SCAN_NELEM`).
pub const SYNC_SCAN_NELEM: usize = 20;

/// Default block interval between location reports (`SYNC_SCAN_REPORT_INTERVAL`).
pub const SYNC_SCAN_REPORT_INTERVAL: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SyncScanEntry {
    locator: RelFileLocator,
    fork: ForkNumber,
    location: BlockNumber,
}

/// Shared LRU table tracking the active sequential-scan position of recently
/// scanned relations (`ss_scan_locations`).
#[derive(Debug)]
pub struct SyncScanTable {
    capacity: usize,
    entries: Mutex<VecDeque<SyncScanEntry>>,
}

impl Default for SyncScanTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SyncScanTable {
    /// Creates a new table with PostgreSQL's default capacity ([`SYNC_SCAN_NELEM`]).
    pub fn new() -> Self {
        Self::with_capacity(SYNC_SCAN_NELEM)
    }

    /// Creates a new table tracking up to `capacity` distinct `(locator, fork)` pairs.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Mutex::new(VecDeque::with_capacity(capacity)),
        }
    }

    /// Returns the recommended starting block for a new sequential scan on
    /// `(locator, fork)` (`ss_get_location`).
    ///
    /// If another scan recently reported a position `< nblocks`, returns that
    /// block so the new scan can share pages in the buffer pool; otherwise
    /// returns `0`.
    pub fn get_location(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
        nblocks: u32,
    ) -> BlockNumber {
        if nblocks == 0 || self.capacity == 0 {
            return 0;
        }
        let mut guard = self.entries.lock().expect("SyncScanTable lock poisoned");
        if let Some(pos) = guard
            .iter()
            .position(|e| e.locator == locator && e.fork == fork)
        {
            let entry = guard.remove(pos).expect("position must be valid");
            guard.push_front(entry);
            if entry.location < nblocks {
                return entry.location;
            }
        }
        0
    }

    /// Records the current block position of an active sequential scan
    /// (`ss_report_location`).
    ///
    /// Updates the entry in-place and promotes it to the MRU front, evicting
    /// the LRU entry if the table is at capacity.
    pub fn report_location(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
        location: BlockNumber,
    ) {
        if self.capacity == 0 {
            return;
        }
        let mut guard = self.entries.lock().expect("SyncScanTable lock poisoned");
        if let Some(pos) = guard
            .iter()
            .position(|e| e.locator == locator && e.fork == fork)
        {
            guard.remove(pos);
        } else if guard.len() >= self.capacity {
            guard.pop_back();
        }
        guard.push_front(SyncScanEntry {
            locator,
            fork,
            location,
        });
    }

    /// Returns the number of relations currently tracked in the table.
    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .expect("SyncScanTable lock poisoned")
            .len()
    }

    /// Returns `true` if no relations are currently tracked.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Cursor for a synchronized sequential scan that starts at a shared leader
/// position and wraps around `0..nblocks` until every block is visited once.
#[derive(Debug, Clone)]
pub struct SyncSeqScan<'a> {
    table: &'a SyncScanTable,
    locator: RelFileLocator,
    fork: ForkNumber,
    nblocks: u32,
    start_block: BlockNumber,
    next_block: BlockNumber,
    remaining: u32,
    report_interval: u32,
    since_last_report: u32,
}

impl<'a> SyncSeqScan<'a> {
    /// Starts a synchronized sequential scan over `0..nblocks` for `(locator, fork)`.
    ///
    /// Queries `table.get_location()` to join any in-progress scan on the same
    /// relation fork.
    pub fn new(
        table: &'a SyncScanTable,
        locator: RelFileLocator,
        fork: ForkNumber,
        nblocks: u32,
    ) -> Self {
        let start_block = table.get_location(locator, fork, nblocks);
        Self {
            table,
            locator,
            fork,
            nblocks,
            start_block,
            next_block: start_block,
            remaining: nblocks,
            report_interval: SYNC_SCAN_REPORT_INTERVAL,
            since_last_report: 0,
        }
    }

    /// Overrides how often (in blocks) this scan reports its position back to
    /// [`SyncScanTable`]. A value of `1` reports every block.
    #[must_use]
    pub fn with_report_interval(mut self, interval: u32) -> Self {
        self.report_interval = interval.max(1);
        self
    }

    /// Returns the block number where this scan started (either `0` or a joined
    /// leader's position).
    pub fn start_block(&self) -> BlockNumber {
        self.start_block
    }

    /// Returns the number of blocks still remaining to be visited.
    pub fn remaining(&self) -> u32 {
        self.remaining
    }
}

impl Iterator for SyncSeqScan<'_> {
    type Item = BlockNumber;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }

        let current = self.next_block;
        self.remaining -= 1;
        self.next_block += 1;
        if self.next_block >= self.nblocks {
            self.next_block = 0;
        }

        self.since_last_report += 1;
        if self.since_last_report >= self.report_interval || self.remaining == 0 {
            self.table.report_location(self.locator, self.fork, current);
            self.since_last_report = 0;
        }

        Some(current)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.remaining as usize;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for SyncSeqScan<'_> {}
