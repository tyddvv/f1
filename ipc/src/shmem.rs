//! PostgreSQL-style anonymous shared memory segment and bump allocator
//! (`src/backend/storage/ipc/shmem.c` and `sysv_shmem.c`).
//!
//! At startup (`CreateSharedMemoryAndSemaphores`), the Postmaster allocates a
//! single contiguous `mmap(MAP_SHARED | MAP_ANON)` memory segment and carves
//! out cache-line aligned structures (`ProcArray`, `BufferBlocks`, `BufferDesc`,
//! `BufTable`, `StrategyControl`, `LWLock`s) from it using a monotonic bump
//! allocator.
//!
//! Because every child backend is spawned via `fork()`, all worker processes
//! inherit this exact mapping at the **identical virtual base address**
//! (`ShmemBase`), allowing direct zero-copy sharing of atomics, locks, and
//! 8 KiB buffer pages across separate OS processes.

use crate::sys::{self, Pid};
use std::io;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// Magic bytes stored at the start of every `f1` shared memory segment.
pub const SHMEM_MAGIC: [u8; 8] = *b"F1SHMEM1";

/// Shared memory layout format version.
pub const SHMEM_VERSION: u32 = 1;

/// Minimum allocation alignment in shared memory (cache-line / `PG_CACHE_LINE_SIZE`).
pub const SHMEM_CACHELINE_ALIGN: usize = 128;

/// Alignment granularity for total `mmap` segment size (16 KiB covers both
/// 4 KiB `x86_64/Linux` pages and 16 KiB Apple Silicon macOS pages).
pub const SHMEM_PAGE_ALIGN: usize = 16 * 1024;

/// Postmaster lifecycle state stored in the shared memory header so all
/// backends can observe shutdown or crash-recovery transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum PostmasterState {
    /// Postmaster is starting up and initializing shared memory.
    Starting = 0,
    /// Normal operation: accepting connections and running queries.
    Running = 1,
    /// A backend crashed abnormally; Postmaster is terminating peers and
    /// resetting shared memory (`PM_RECOVERY` / `PM_WAIT_DEAD_END`).
    CrashRecovery = 2,
    /// Graceful shutdown in progress (`PM_WAIT_BACKENDS`).
    ShuttingDown = 3,
}

impl PostmasterState {
    /// Decodes a raw `u32` state word from shared memory.
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Starting,
            1 => Self::Running,
            2 => Self::CrashRecovery,
            _ => Self::ShuttingDown,
        }
    }
}

/// Fixed header at offset `0` of every [`SharedMemorySegment`]
/// (mirrors PostgreSQL's `PGShmemHeader`).
#[repr(C)]
pub struct ShmemHeader {
    /// Magic identifier ([`SHMEM_MAGIC`]).
    pub magic: [u8; 8],
    /// Format version ([`SHMEM_VERSION`]).
    pub version: u32,
    /// OS PID of the owning Postmaster process.
    pub creator_pid: Pid,
    /// Total mapped size of the shared memory segment in bytes.
    pub total_size: usize,
    /// Current bump allocation frontier (bytes used from base).
    pub free_offset: AtomicUsize,
    /// Current [`PostmasterState`] encoded as a `u32`.
    pub pm_state: AtomicU32,
    /// Number of crash-recovery cycles performed by the Postmaster.
    pub recovery_epoch: AtomicU32,
}

/// Aligns `offset` upward to the nearest multiple of `align` (power of two).
pub const fn align_up(offset: usize, align: usize) -> usize {
    let mask = align - 1;
    (offset + mask) & !mask
}

/// Computes the exact byte size needed to lay out a slice of `len` elements of
/// `T` with at least [`SHMEM_CACHELINE_ALIGN`] alignment.
pub const fn shmem_array_bytes<T>(len: usize) -> usize {
    let align = if align_of::<T>() > SHMEM_CACHELINE_ALIGN {
        align_of::<T>()
    } else {
        SHMEM_CACHELINE_ALIGN
    };
    align_up(size_of::<T>() * len, align) + align
}

/// Owns a POSIX `mmap(MAP_SHARED | MAP_ANON)` shared memory segment.
///
/// The segment is created by the Postmaster before calling `fork()`. All
/// `fork()`ed child processes inherit read/write access to the exact same
/// physical pages at the identical virtual address.
pub struct SharedMemorySegment {
    base: NonNull<u8>,
    size: usize,
    owner_pid: Pid,
}

// SAFETY: The `mmap(MAP_SHARED)` segment is designed for concurrent access
// across processes and threads via internal atomics, spinlocks, and LWLocks.
unsafe impl Send for SharedMemorySegment {}
// SAFETY: Shared references provide access only to interior-synchronized
// shared memory structures (`ShmemHeader`, `ShmemRef`, `ShmemSlice`).
unsafe impl Sync for SharedMemorySegment {}

impl SharedMemorySegment {
    /// Allocates a new zero-initialized anonymous shared memory segment of at
    /// least `requested_bytes` (rounded up to [`SHMEM_PAGE_ALIGN`]).
    pub fn create(requested_bytes: usize) -> io::Result<Self> {
        let min_size = align_up(size_of::<ShmemHeader>(), SHMEM_CACHELINE_ALIGN);
        let size = align_up(requested_bytes.max(min_size), SHMEM_PAGE_ALIGN);
        let raw_ptr = sys::mmap_anonymous_shared(size)?;
        let base = NonNull::new(raw_ptr)
            .ok_or_else(|| io::Error::other("mmap returned null base address"))?;

        let creator_pid = sys::current_pid();
        let header_size = align_up(size_of::<ShmemHeader>(), SHMEM_CACHELINE_ALIGN);

        // SAFETY: `base` is OS page-aligned (>= 4096 B), writable, and at least
        // `size_of::<ShmemHeader>()` bytes.
        #[allow(clippy::cast_ptr_alignment)]
        unsafe {
            let header = base.as_ptr().cast::<ShmemHeader>();
            header.write(ShmemHeader {
                magic: SHMEM_MAGIC,
                version: SHMEM_VERSION,
                creator_pid,
                total_size: size,
                free_offset: AtomicUsize::new(header_size),
                pm_state: AtomicU32::new(PostmasterState::Starting as u32),
                recovery_epoch: AtomicU32::new(0),
            });
        }

        Ok(Self {
            base,
            size,
            owner_pid: creator_pid,
        })
    }

    /// Returns the total mapped byte size of the segment.
    pub fn total_size(&self) -> usize {
        self.size
    }

    /// Returns the number of bytes currently allocated from the segment.
    pub fn used_bytes(&self) -> usize {
        self.header().free_offset.load(Ordering::Acquire)
    }

    /// Returns the number of free bytes remaining in the segment.
    pub fn remaining_bytes(&self) -> usize {
        self.size.saturating_sub(self.used_bytes())
    }

    /// Returns a shared reference to the [`ShmemHeader`] at offset `0`.
    pub fn header(&self) -> &ShmemHeader {
        // SAFETY: `ShmemHeader` was initialized at OS page-aligned offset `0`
        // in `Self::create` and remains valid for the lifetime of `SharedMemorySegment`.
        #[allow(clippy::cast_ptr_alignment)]
        unsafe {
            &*self.base.as_ptr().cast::<ShmemHeader>()
        }
    }

    /// Updates the [`PostmasterState`] stored in the shared memory header.
    pub fn set_postmaster_state(&self, state: PostmasterState) {
        self.header()
            .pm_state
            .store(state as u32, Ordering::Release);
    }

    /// Reads the current [`PostmasterState`] from the shared memory header.
    pub fn postmaster_state(&self) -> PostmasterState {
        PostmasterState::from_u32(self.header().pm_state.load(Ordering::Acquire))
    }

    /// Allocates and initializes a single `T` inside this shared memory segment
    /// (`ShmemAlloc`), aligned to `max(align_of::<T>(), SHMEM_CACHELINE_ALIGN)`.
    pub fn alloc_value<T>(&self, value: T) -> io::Result<ShmemRef<T>> {
        let align = align_of::<T>().max(SHMEM_CACHELINE_ALIGN);
        let offset = self.bump_alloc(size_of::<T>(), align)?;
        // SAFETY: `offset` is aligned to `align >= align_of::<T>()` and
        // `offset + size_of::<T>() <= self.size` with exclusive bump ownership.
        unsafe {
            let ptr = self.base.as_ptr().add(offset).cast::<T>();
            ptr.write(value);
        }
        Ok(ShmemRef {
            offset,
            _marker: PhantomData,
        })
    }

    /// Allocates and initializes a contiguous slice of `len` elements of `T`
    /// inside this shared memory segment using `init(index)`.
    pub fn alloc_slice_with<T, F>(&self, len: usize, mut init: F) -> io::Result<ShmemSlice<T>>
    where
        F: FnMut(usize) -> T,
    {
        let align = align_of::<T>().max(SHMEM_CACHELINE_ALIGN);
        let total_bytes = size_of::<T>().checked_mul(len).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "shared slice size overflow")
        })?;
        let offset = self.bump_alloc(total_bytes, align)?;
        // SAFETY: `offset` is aligned to `align >= align_of::<T>()` and
        // `offset + total_bytes <= self.size` with exclusive bump ownership.
        unsafe {
            let ptr = self.base.as_ptr().add(offset).cast::<T>();
            for idx in 0..len {
                ptr.add(idx).write(init(idx));
            }
        }
        Ok(ShmemSlice {
            offset,
            len,
            _marker: PhantomData,
        })
    }

    /// Allocates a zero-initialized byte slice of `len` bytes aligned to
    /// `align` (must be a power of two).
    pub fn alloc_zeroed_bytes(&self, len: usize, align: usize) -> io::Result<ShmemSlice<u8>> {
        let eff_align = align.max(SHMEM_CACHELINE_ALIGN);
        let offset = self.bump_alloc(len, eff_align)?;
        // SAFETY: Freshly mapped anonymous pages are zeroed, and we explicitly
        // zero the range to guarantee clean state after any reuse.
        unsafe {
            let ptr = self.base.as_ptr().add(offset);
            ptr.write_bytes(0, len);
        }
        Ok(ShmemSlice {
            offset,
            len,
            _marker: PhantomData,
        })
    }

    /// Resolves a [`ShmemRef<T>`] handle into a `&T` bound to `&self`.
    pub fn get<T>(&self, handle: ShmemRef<T>) -> &T {
        debug_assert!(handle.offset + size_of::<T>() <= self.size);
        // SAFETY: `handle` was created by `alloc_value::<T>` on this segment,
        // is properly aligned, initialized, and lives as long as `self`.
        unsafe { &*self.base.as_ptr().add(handle.offset).cast::<T>() }
    }

    /// Resolves a [`ShmemSlice<T>`] handle into a `&[T]` bound to `&self`.
    pub fn get_slice<T>(&self, handle: ShmemSlice<T>) -> &[T] {
        debug_assert!(handle.offset + handle.len * size_of::<T>() <= self.size);
        // SAFETY: `handle` was created by `alloc_slice_with::<T>` on this
        // segment and all `handle.len` elements are initialized.
        unsafe {
            let ptr = self.base.as_ptr().add(handle.offset).cast::<T>();
            std::slice::from_raw_parts(ptr, handle.len)
        }
    }

    /// Resolves a mutable pointer to element `index` of a byte slice inside
    /// shared memory.
    ///
    /// # Safety
    /// The caller must hold an exclusive cross-process lock (such as a
    /// `ShmemLWLock` in exclusive mode) covering the target byte range so no
    /// concurrent reader or writer aliases it.
    pub unsafe fn byte_slice_mut_ptr(&self, handle: ShmemSlice<u8>, byte_offset: usize) -> *mut u8 {
        debug_assert!(byte_offset <= handle.len);
        // SAFETY: `handle.offset + byte_offset` lies within the mapped segment.
        unsafe { self.base.as_ptr().add(handle.offset + byte_offset) }
    }

    /// Resolves an immutable pointer into a byte slice inside shared memory.
    pub fn byte_slice_ptr(&self, handle: ShmemSlice<u8>, byte_offset: usize) -> *const u8 {
        debug_assert!(byte_offset <= handle.len);
        // SAFETY: `handle.offset + byte_offset` lies within the mapped segment.
        unsafe { self.base.as_ptr().add(handle.offset + byte_offset) }
    }

    fn bump_alloc(&self, bytes: usize, align: usize) -> io::Result<usize> {
        debug_assert!(align.is_power_of_two());
        let free = &self.header().free_offset;
        let mut current = free.load(Ordering::Acquire);
        loop {
            let aligned = align_up(current, align);
            let next = aligned.checked_add(bytes).ok_or_else(|| {
                io::Error::new(io::ErrorKind::OutOfMemory, "shared memory offset overflow")
            })?;
            if next > self.size {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!(
                        "shared memory exhausted: requested {bytes} bytes (aligned end {next} > segment size {})",
                        self.size
                    ),
                ));
            }
            match free.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(aligned),
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for SharedMemorySegment {
    fn drop(&mut self) {
        // Each process has its own page-table mapping; unmapping releases only
        // this process's virtual mapping. Guard against unused warnings on
        // `owner_pid` while keeping creator diagnostics intact.
        let _ = self.owner_pid;
        // SAFETY: `self.base` and `self.size` came directly from
        // `mmap_anonymous_shared`, and no references outlive `&mut self`.
        let _ = unsafe { sys::munmap_region(self.base.as_ptr(), self.size) };
    }
}

/// Offset-based handle to a single `T` allocated inside a [`SharedMemorySegment`].
#[derive(Debug)]
pub struct ShmemRef<T> {
    offset: usize,
    _marker: PhantomData<T>,
}

impl<T> Clone for ShmemRef<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ShmemRef<T> {}

impl<T> ShmemRef<T> {
    /// Returns the byte offset of this value from the start of the segment.
    pub const fn offset(self) -> usize {
        self.offset
    }
}

/// Offset-based handle to a contiguous `[T]` slice allocated inside a
/// [`SharedMemorySegment`].
#[derive(Debug)]
pub struct ShmemSlice<T> {
    offset: usize,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> Clone for ShmemSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ShmemSlice<T> {}

impl<T> ShmemSlice<T> {
    /// Returns the byte offset of this slice from the start of the segment.
    pub const fn offset(self) -> usize {
        self.offset
    }

    /// Returns the number of elements in this slice.
    pub const fn len(self) -> usize {
        self.len
    }

    /// Returns `true` if the slice has zero elements.
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}
