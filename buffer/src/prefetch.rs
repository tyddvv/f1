//! PostgreSQL 17/18-style Async I/O Prefetching and Read Streams (`read_stream.c` / `aio`).
//!
//! Provides:
//! - [`IoMethod`] — mirrors PostgreSQL 18's `io_method` (`Sync`, `Worker`, `IoUring`).
//! - [`AsyncIoEngine`] — background I/O worker pool with a submission queue and
//!   per-request completion handles ([`IoHandle`]), performing off-thread
//!   8 KiB page reads with zero `unsafe` code (`unsafe_code = "forbid"`).
//! - [`ReadStream`] — lookahead prefetcher that keeps up to `lookahead`
//!   upcoming cache-miss blocks in-flight via [`AsyncIoEngine`] while feeding
//!   pinned [`BufferId`]s to the caller through [`BufferPoolManager`].
//!
//! Note on `io_uring`: Linux `io_uring` requires Linux kernel syscalls and
//! `unsafe` FFI/crate bindings. Because this workspace forbids `unsafe_code`
//! and targets macOS + Linux with zero external dependencies, [`IoMethod::IoUring`]
//! reports [`IoMethod::Worker`] as its [`IoMethod::effective`] runtime backend
//! while preserving the exact PostgreSQL 18 configuration surface.

use crate::freelist::BufferAccessStrategy;
use crate::tag::{BufferId, BufferTag};
use crate::{BufferError, BufferPoolManager};
use disk_manager::{BlockNumber, ForkNumber, Page, RelFileLocator, BLCKSZ};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Default number of background I/O worker threads (`io_workers` in PG 18).
pub const DEFAULT_IO_WORKERS: usize = 3;

/// Default lookahead distance for [`ReadStream`] (`effective_io_concurrency`).
pub const DEFAULT_PREFETCH_LOOKAHEAD: usize = 8;

/// Asynchronous I/O execution backend mirroring PostgreSQL 18's `io_method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoMethod {
    /// Execute disk reads synchronously on the caller's thread.
    Sync,
    /// Execute disk reads asynchronously on a pool of background I/O workers.
    Worker,
    /// Linux `io_uring` backend (falls back to [`Self::Worker`] on platforms
    /// without a native `io_uring` driver).
    IoUring,
}

impl IoMethod {
    /// Returns the runtime backend actually used on this build/platform.
    ///
    /// [`Self::IoUring`] currently resolves to [`Self::Worker`] so the engine
    /// remains 100% safe, portable Rust across macOS and Linux.
    #[must_use]
    pub const fn effective(self) -> Self {
        match self {
            Self::Sync => Self::Sync,
            Self::Worker | Self::IoUring => Self::Worker,
        }
    }
}

struct CompletionSlot {
    result: Mutex<Option<io::Result<Page>>>,
    ready: Condvar,
}

impl CompletionSlot {
    fn new() -> Self {
        Self {
            result: Mutex::new(None),
            ready: Condvar::new(),
        }
    }

    fn complete(&self, res: io::Result<Page>) {
        let mut guard = self.result.lock().expect("IoHandle lock poisoned");
        *guard = Some(res);
        self.ready.notify_all();
    }
}

/// Handle to an in-flight asynchronous 8 KiB page read.
pub struct IoHandle {
    tag: BufferTag,
    slot: Arc<CompletionSlot>,
}

impl IoHandle {
    /// Returns the [`BufferTag`] being read by this request.
    pub fn tag(&self) -> BufferTag {
        self.tag
    }

    /// Returns `true` if the background I/O worker has already finished reading
    /// the page (non-blocking check).
    pub fn is_ready(&self) -> bool {
        self.slot
            .result
            .lock()
            .expect("IoHandle lock poisoned")
            .is_some()
    }

    /// Waits for the asynchronous read to complete and returns the loaded [`Page`].
    pub fn wait(self) -> io::Result<Page> {
        let mut guard = self.slot.result.lock().expect("IoHandle lock poisoned");
        loop {
            if let Some(res) = guard.take() {
                return res;
            }
            guard = self.slot.ready.wait(guard).expect("IoHandle lock poisoned");
        }
    }
}

struct ReadRequest {
    path: PathBuf,
    byte_offset: u64,
    slot: Arc<CompletionSlot>,
}

struct SubmissionQueue {
    pending: VecDeque<ReadRequest>,
    shutdown: bool,
}

/// Background asynchronous I/O engine with a submission queue and worker pool.
///
/// Reads segmented relation files directly from `$PG_DATA` using the exact same
/// `(segment = block / relseg_size, offset = (block % relseg_size) * BLCKSZ)`
/// layout as [`disk_manager::DiskManager`].
pub struct AsyncIoEngine {
    pg_data: PathBuf,
    relseg_size: u32,
    method: IoMethod,
    queue: Arc<(Mutex<SubmissionQueue>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl AsyncIoEngine {
    /// Creates a new async I/O engine targeting `pg_data` with `relseg_size`
    /// blocks per segment file and `num_workers` background threads (ignored
    /// when `method == IoMethod::Sync`).
    pub fn new(
        pg_data: impl Into<PathBuf>,
        relseg_size: u32,
        method: IoMethod,
        num_workers: usize,
    ) -> Self {
        assert!(relseg_size > 0, "relseg_size must be greater than zero");
        let pg_data = pg_data.into();
        let queue = Arc::new((
            Mutex::new(SubmissionQueue {
                pending: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let mut workers = Vec::new();
        if method.effective() == IoMethod::Worker {
            let count = num_workers.max(1);
            for idx in 0..count {
                let q = Arc::clone(&queue);
                let handle = thread::Builder::new()
                    .name(format!("f1-aio-worker-{idx}"))
                    .spawn(move || worker_loop(&q))
                    .expect("failed to spawn async I/O worker thread");
                workers.push(handle);
            }
        }

        Self {
            pg_data,
            relseg_size,
            method,
            queue,
            workers,
        }
    }

    /// Creates an async I/O engine configured from an existing [`BufferPoolManager`].
    pub fn for_pool(bpm: &BufferPoolManager, method: IoMethod, num_workers: usize) -> Self {
        let dm = bpm.disk_manager();
        Self::new(dm.pg_data(), dm.relseg_size(), method, num_workers)
    }

    /// Returns the configured [`IoMethod`].
    pub fn method(&self) -> IoMethod {
        self.method
    }

    /// Returns the number of active background worker threads (`0` for `Sync`).
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Submits a non-blocking 8 KiB page read for `tag` and returns an [`IoHandle`].
    ///
    /// In [`IoMethod::Sync`] mode, completes the read immediately before returning.
    pub fn submit_read(&self, tag: BufferTag) -> IoHandle {
        let seg = tag.block_num / self.relseg_size;
        let seg_block = tag.block_num % self.relseg_size;
        let byte_offset = u64::from(seg_block) * BLCKSZ as u64;
        let path = tag.locator.segment_path(&self.pg_data, tag.fork, seg);

        let slot = Arc::new(CompletionSlot::new());
        if self.method.effective() == IoMethod::Sync {
            slot.complete(read_page_from_path(&path, byte_offset));
            return IoHandle { tag, slot };
        }

        let (lock, cv) = &*self.queue;
        {
            let mut guard = lock.lock().expect("AsyncIoEngine queue poisoned");
            guard.pending.push_back(ReadRequest {
                path,
                byte_offset,
                slot: Arc::clone(&slot),
            });
        }
        cv.notify_one();

        IoHandle { tag, slot }
    }
}

impl Drop for AsyncIoEngine {
    fn drop(&mut self) {
        let (lock, cv) = &*self.queue;
        {
            let mut guard = lock.lock().expect("AsyncIoEngine queue poisoned");
            guard.shutdown = true;
        }
        cv.notify_all();

        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(queue: &(Mutex<SubmissionQueue>, Condvar)) {
    let (lock, cv) = queue;
    loop {
        let req = {
            let mut guard = lock.lock().expect("AsyncIoEngine queue poisoned");
            while guard.pending.is_empty() && !guard.shutdown {
                guard = cv.wait(guard).expect("AsyncIoEngine queue poisoned");
            }
            if let Some(req) = guard.pending.pop_front() {
                req
            } else if guard.shutdown {
                return;
            } else {
                continue;
            }
        };

        let res = read_page_from_path(&req.path, req.byte_offset);
        req.slot.complete(res);
    }
}

fn read_page_from_path(path: &PathBuf, byte_offset: u64) -> io::Result<Page> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(byte_offset))?;
    let mut buf = [0u8; BLCKSZ];
    file.read_exact(&mut buf)?;
    Ok(Page::from_bytes(buf))
}

enum StreamItem {
    /// Page was already in `BufTable` when lookahead checked it.
    Cached(BufferTag),
    /// Page missed in `BufTable` and was prefetched via [`AsyncIoEngine`].
    InFlight(IoHandle),
}

/// Lookahead prefetcher mirroring PostgreSQL 17/18's `ReadStream` (`read_stream.c`).
///
/// Pulls upcoming block numbers from any `Iterator<Item = BlockNumber>` (such as
/// [`crate::syncscan::SyncSeqScan`] or a Bitmap Heap Scan block list), submits
/// cache misses ahead of time to an [`AsyncIoEngine`], and delivers pinned
/// [`BufferId`]s from [`BufferPoolManager`] in order.
pub struct ReadStream<'a, I>
where
    I: Iterator<Item = BlockNumber>,
{
    locator: RelFileLocator,
    fork: ForkNumber,
    blocks: I,
    engine: &'a AsyncIoEngine,
    lookahead: usize,
    pending: VecDeque<StreamItem>,
    prefetched_count: usize,
    cache_hit_count: usize,
}

impl<'a, I> ReadStream<'a, I>
where
    I: Iterator<Item = BlockNumber>,
{
    /// Creates a new [`ReadStream`] prefetching up to `lookahead` blocks ahead.
    pub fn new(
        locator: RelFileLocator,
        fork: ForkNumber,
        blocks: I,
        engine: &'a AsyncIoEngine,
        lookahead: usize,
    ) -> Self {
        let lookahead = lookahead.max(1);
        Self {
            locator,
            fork,
            blocks,
            engine,
            lookahead,
            pending: VecDeque::with_capacity(lookahead),
            prefetched_count: 0,
            cache_hit_count: 0,
        }
    }

    /// Number of cache-miss blocks submitted to the [`AsyncIoEngine`] so far.
    pub fn prefetched_count(&self) -> usize {
        self.prefetched_count
    }

    /// Number of blocks that were already present in [`crate::BufTable`] when
    /// inspected by the lookahead queue.
    pub fn cache_hit_count(&self) -> usize {
        self.cache_hit_count
    }

    /// Advances the stream, returning the next `(BufferTag, BufferId)` pinned in
    /// `bpm`, or `None` when the underlying block iterator is exhausted.
    ///
    /// The caller is responsible for calling [`BufferPoolManager::unpin_buffer`]
    /// on the returned [`BufferId`].
    pub fn next_buffer(
        &mut self,
        bpm: &BufferPoolManager,
        strategy: Option<&mut BufferAccessStrategy>,
    ) -> Result<Option<(BufferTag, BufferId)>, BufferError> {
        self.fill_lookahead(bpm);

        let Some(item) = self.pending.pop_front() else {
            return Ok(None);
        };

        // Immediately top up the lookahead window before blocking on the front item.
        self.fill_lookahead(bpm);

        match item {
            StreamItem::Cached(tag) => {
                let buf_id = bpm.read_buffer_with_strategy(tag, strategy)?;
                Ok(Some((tag, buf_id)))
            }
            StreamItem::InFlight(handle) => {
                let tag = handle.tag();
                let page = handle.wait()?;
                let buf_id = bpm.install_prefetched_page(tag, page, strategy)?;
                Ok(Some((tag, buf_id)))
            }
        }
    }

    fn fill_lookahead(&mut self, bpm: &BufferPoolManager) {
        while self.pending.len() < self.lookahead {
            let Some(block_num) = self.blocks.next() else {
                break;
            };
            let tag = BufferTag::new(self.locator, self.fork, block_num);
            if bpm.buf_table().lookup_tag(&tag).is_some() {
                self.cache_hit_count += 1;
                self.pending.push_back(StreamItem::Cached(tag));
            } else {
                self.prefetched_count += 1;
                let handle = self.engine.submit_read(tag);
                self.pending.push_back(StreamItem::InFlight(handle));
            }
        }
    }
}
