//! Cross-process integration tests for `ipc` (`mmap` shared memory,
//! `ShmemSpinLock`, `CrossProcSemaphore`, `ShmemLWLock`, `SharedProcArray`,
//! and `SharedBufferPool`) using real POSIX `fork()`ed OS processes.
//!
//! All `fork()` scenarios run sequentially inside one test entry point so the
//! Rust test harness never has sibling threads allocating concurrently while
//! `fork()` is invoked.

#![allow(unsafe_code)]

use disk_manager::{DiskManager, ForkNumber, RelFileLocator, TEMPLATE1_DB_OID};
use ipc::sys::{self, ForkResult};
use ipc::{
    buffer_pool_shmem_bytes, parallel_aggregate, parallel_hash_join, parallel_seq_scan,
    proc_array_shmem_bytes, ProcRole, SharedBufferPool, SharedMemorySegment, SharedProcArray,
    ShmemLWLock, ShmemLWLockTranche, ShmemSpinLock,
};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

fn temp_pgdata(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("f1_ipc_test_{name}_{}", sys::current_pid()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp pgdata");
    dir
}

#[test]
fn cross_process_ipc_and_shared_buffer_suite() {
    test_mmap_spinlock_across_forked_processes();
    test_shmem_lwlock_blocking_wakeup_across_fork();
    test_shared_buffer_pool_visibility_across_fork();
    test_multi_process_parallel_scan_agg_and_hash_join();
}

fn test_mmap_spinlock_across_forked_processes() {
    #[repr(C)]
    struct SharedCounters {
        lock: ShmemSpinLock,
        protected_sum: AtomicU64,
        distinct_children: AtomicU64,
    }

    let shmem = SharedMemorySegment::create(64 * 1024).expect("create shmem");
    let counters_ref = shmem
        .alloc_value(SharedCounters {
            lock: ShmemSpinLock::new(),
            protected_sum: AtomicU64::new(0),
            distinct_children: AtomicU64::new(0),
        })
        .expect("alloc counters");

    let parent_pid = sys::current_pid();
    let mut children = Vec::new();
    let num_workers = 4usize;
    let iters_per_worker = 2_000u64;

    for _ in 0..num_workers {
        // SAFETY: Test suite runs all fork tests sequentially in this single thread.
        match unsafe { sys::fork_process() }.expect("fork worker") {
            ForkResult::Parent { child_pid } => {
                assert_ne!(child_pid, parent_pid);
                children.push(child_pid);
            }
            ForkResult::Child => {
                let c = shmem.get(counters_ref);
                c.distinct_children.fetch_add(1, Ordering::AcqRel);
                for _ in 0..iters_per_worker {
                    let _g = c.lock.lock();
                    let cur = c.protected_sum.load(Ordering::Relaxed);
                    c.protected_sum.store(cur + 1, Ordering::Relaxed);
                }
                sys::exit_process(0);
            }
        }
    }

    for pid in children {
        let (_, status) = sys::waitpid_blocking(pid).expect("waitpid child");
        assert!(status.is_clean_exit(), "child {pid} failed: {status:?}");
    }

    let c = shmem.get(counters_ref);
    assert_eq!(
        c.distinct_children.load(Ordering::Acquire),
        num_workers as u64
    );
    assert_eq!(
        c.protected_sum.load(Ordering::Acquire),
        num_workers as u64 * iters_per_worker
    );
}

fn test_shmem_lwlock_blocking_wakeup_across_fork() {
    #[repr(C)]
    struct SharedLockBox {
        lwlock: ShmemLWLock,
        value: AtomicU64,
        child_started: AtomicU64,
    }

    let total_bytes = 64 * 1024 + proc_array_shmem_bytes(8);
    let shmem = SharedMemorySegment::create(total_bytes).expect("create shmem");
    let mut proc_array = SharedProcArray::init_in_shmem(&shmem, 8).expect("init proc array");
    proc_array.register_postmaster();

    let box_ref = shmem
        .alloc_value(SharedLockBox {
            lwlock: ShmemLWLock::new(ShmemLWLockTranche::Custom),
            value: AtomicU64::new(10),
            child_started: AtomicU64::new(0),
        })
        .expect("alloc SharedLockBox");

    let shared = shmem.get(box_ref);

    // Parent acquires the cross-process LWLock exclusively BEFORE forking.
    let guard = shared.lwlock.acquire_exclusive(&proc_array);

    // SAFETY: Sequential fork test.
    match unsafe { sys::fork_process() }.expect("fork waiter") {
        ForkResult::Parent { child_pid } => {
            // Wait until the child is actively attempting to acquire the contended lock.
            while shared.child_started.load(Ordering::Acquire) == 0 {
                thread::sleep(Duration::from_millis(5));
            }
            // Give the child process time to enqueue on the wait list and block on its semaphore.
            thread::sleep(Duration::from_millis(40));

            shared.value.store(42, Ordering::Release);
            drop(guard); // Wakes the child OS process via its CrossProcSemaphore pipe!

            let (_, status) = sys::waitpid_blocking(child_pid).expect("waitpid child");
            assert!(status.is_clean_exit(), "waiter child failed: {status:?}");

            assert_eq!(shared.value.load(Ordering::Acquire), 142);
            let (_fast, slow) = shared.lwlock.stats();
            assert!(
                slow >= 1,
                "expected at least 1 cross-process slow wait on ShmemLWLock, got {slow}"
            );
        }
        ForkResult::Child => {
            let slot = proc_array
                .register_backend(ProcRole::ClientBackend, "test-waiter")
                .expect("register backend slot");
            shared.child_started.store(1, Ordering::Release);

            // Blocks on CrossProcSemaphore until parent releases `guard`.
            let child_guard = shared.lwlock.acquire_exclusive(&proc_array);
            let observed = shared.value.load(Ordering::Acquire);
            assert_eq!(observed, 42);
            shared.value.store(observed + 100, Ordering::Release);
            drop(child_guard);
            drop(slot);
            sys::exit_process(0);
        }
    }

    proc_array.close_semaphores();
}

fn test_shared_buffer_pool_visibility_across_fork() {
    let pgdata = temp_pgdata("bufpool");
    let disk = DiskManager::new(&pgdata);
    disk.init_layout().expect("init layout");

    let locator = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 16389);
    disk.create_relation(locator, ForkNumber::Main)
        .expect("create relation");

    let nbuffers = 32;
    let total_bytes = 64 * 1024 + proc_array_shmem_bytes(8) + buffer_pool_shmem_bytes(nbuffers);
    let shmem = SharedMemorySegment::create(total_bytes).expect("create shmem");
    let mut proc_array = SharedProcArray::init_in_shmem(&shmem, 8).expect("init proc array");
    proc_array.register_postmaster();
    let buf_pool =
        SharedBufferPool::init_in_shmem(&shmem, &proc_array, nbuffers).expect("init bufpool");

    // Process 1: inserts two tuples (second stays dirty ONLY in mmap shared memory!).
    // SAFETY: Sequential fork test.
    match unsafe { sys::fork_process() }.expect("fork writer") {
        ForkResult::Parent { child_pid } => {
            let (_, status) = sys::waitpid_blocking(child_pid).expect("wait writer");
            assert!(status.is_clean_exit(), "writer failed: {status:?}");
        }
        ForkResult::Child => {
            let slot = proc_array
                .register_backend(ProcRole::ClientBackend, "writer-proc")
                .expect("register writer");
            let child_disk = DiskManager::new(&pgdata);
            let c1 = buf_pool
                .insert_tuple(&child_disk, locator, ForkNumber::Main, b"first_row")
                .expect("insert 1");
            let c2 = buf_pool
                .insert_tuple(
                    &child_disk,
                    locator,
                    ForkNumber::Main,
                    b"dirty_in_shmem_only",
                )
                .expect("insert 2");
            assert_eq!((c1.block, c1.offset), (0, 1));
            assert_eq!((c2.block, c2.offset), (0, 2));
            drop(slot);
            sys::exit_process(0);
        }
    }

    // Verify dirty tuple is NOT yet on disk, proving Process 2 reads it from mmap shared memory!
    let disk_only = disk
        .read_tuple(
            locator,
            ForkNumber::Main,
            disk_manager::ItemPointer {
                block: 0,
                offset: 2,
            },
        )
        .expect("disk read");
    assert!(
        disk_only.is_none(),
        "tuple 2 must still be dirty in shared memory, not flushed to disk yet"
    );

    // Process 2 (brand new OS process): reads tuple 2 directly from SharedBufferPool!
    // SAFETY: Sequential fork test.
    match unsafe { sys::fork_process() }.expect("fork reader") {
        ForkResult::Parent { child_pid } => {
            let (_, status) = sys::waitpid_blocking(child_pid).expect("wait reader");
            assert!(status.is_clean_exit(), "reader failed: {status:?}");
        }
        ForkResult::Child => {
            let slot = proc_array
                .register_backend(ProcRole::ClientBackend, "reader-proc")
                .expect("register reader");
            let child_disk = DiskManager::new(&pgdata);
            let row = buf_pool
                .read_tuple(
                    &child_disk,
                    locator,
                    ForkNumber::Main,
                    disk_manager::ItemPointer {
                        block: 0,
                        offset: 2,
                    },
                )
                .expect("read tuple")
                .expect("tuple must exist in shared memory");
            assert_eq!(row, b"dirty_in_shmem_only");
            drop(slot);
            sys::exit_process(0);
        }
    }

    let stats = buf_pool.stats();
    assert!(stats.dirty_buffers >= 1);
    assert!(stats.buffer_hits >= 2);

    // Checkpoint flushes dirty shared buffers to disk.
    let flushed = buf_pool.flush_all(&disk).expect("flush_all");
    assert_eq!(flushed, 1);
    let on_disk = disk
        .read_tuple(
            locator,
            ForkNumber::Main,
            disk_manager::ItemPointer {
                block: 0,
                offset: 2,
            },
        )
        .expect("disk read after flush");
    assert_eq!(on_disk.as_deref(), Some(b"dirty_in_shmem_only".as_slice()));

    proc_array.close_semaphores();
    let _ = fs::remove_dir_all(&pgdata);
}

fn test_multi_process_parallel_scan_agg_and_hash_join() {
    let pgdata = temp_pgdata("parallel_exec");
    let disk = DiskManager::new(&pgdata);
    disk.init_layout().expect("init layout");

    let nbuffers = 64;
    let total_bytes = 64 * 1024 + proc_array_shmem_bytes(16) + buffer_pool_shmem_bytes(nbuffers);
    let shmem = SharedMemorySegment::create(total_bytes).expect("create shmem");
    let mut proc_array = SharedProcArray::init_in_shmem(&shmem, 16).expect("init proc array");
    proc_array.register_postmaster();
    let buf_pool =
        SharedBufferPool::init_in_shmem(&shmem, &proc_array, nbuffers).expect("init bufpool");

    // Populate a multi-block table (`rel_oid = 20001`) with `group:value` rows
    // (~500 B padding per row so rows span >= 4 blocks for 4 parallel OS workers!).
    let agg_rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 20001);
    disk.create_relation(agg_rel, ForkNumber::Main)
        .expect("create agg_rel");

    let mut expected_sales = 0i64;
    let mut expected_eng = 0i64;
    for i in 1..=80i64 {
        let (grp, val) = if i % 2 == 0 {
            expected_sales += i * 10;
            ("sales", i * 10)
        } else {
            expected_eng += i * 10;
            ("eng", i * 10)
        };
        let payload = format!("{grp}:{val}");
        buf_pool
            .insert_tuple(&disk, agg_rel, ForkNumber::Main, payload.as_bytes())
            .expect("insert agg row");
        // Add a larger filler tuple on every 10th row to force multiple 8 KiB blocks.
        if i % 10 == 0 {
            let pad = format!("pad_block_{i}_{}", "x".repeat(1200));
            buf_pool
                .insert_tuple(&disk, agg_rel, ForkNumber::Main, pad.as_bytes())
                .expect("insert pad");
        }
    }
    buf_pool.flush_all(&disk).expect("flush agg_rel");
    assert!(disk.nblocks(agg_rel, ForkNumber::Main).expect("nblocks") >= 2);

    // 1. Multi-process Parallel Seq Scan + Gather Merge with pushed-down filter.
    let scan_res = parallel_seq_scan(
        &disk,
        &proc_array,
        &buf_pool,
        agg_rel,
        4,
        Some("sales:"),
        true,
    )
    .expect("parallel_seq_scan");
    assert_eq!(scan_res.rows.len(), 40);
    assert!(scan_res.workers_used >= 2);
    assert_eq!(scan_res.worker_pids.len(), scan_res.workers_used);
    // Verify Gather Merge global `(block, offset)` ordering.
    for pair in scan_res.rows.windows(2) {
        assert!((pair[0].0.block, pair[0].0.offset) < (pair[1].0.block, pair[1].0.offset));
    }

    // 2. Multi-process 2-Phase Parallel Aggregation (Partial -> Gather -> Finalize).
    let pagg_out =
        parallel_aggregate(&disk, &proc_array, &buf_pool, agg_rel, 4).expect("parallel_aggregate");
    assert_eq!(pagg_out.groups.len(), 2);
    assert_eq!(pagg_out.groups[0].group, "eng");
    assert_eq!(pagg_out.groups[0].count, 40);
    assert_eq!(pagg_out.groups[0].sum, expected_eng);
    assert_eq!(pagg_out.groups[1].group, "sales");
    assert_eq!(pagg_out.groups[1].count, 40);
    assert_eq!(pagg_out.groups[1].sum, expected_sales);

    // 3. Multi-process Shared Parallel Hash Join (`Build -> ShmBarrier -> Probe -> Gather`).
    let outer_rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 20002);
    let inner_rel = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, 20003);
    disk.create_relation(outer_rel, ForkNumber::Main)
        .expect("create outer");
    disk.create_relation(inner_rel, ForkNumber::Main)
        .expect("create inner");

    for k in 0..40 {
        let row = format!("k{k}:outer_{k}_{}", "a".repeat(300));
        buf_pool
            .insert_tuple(&disk, outer_rel, ForkNumber::Main, row.as_bytes())
            .expect("insert outer");
    }
    for k in 20..60 {
        let row = format!("k{k}:inner_{k}_{}", "b".repeat(300));
        buf_pool
            .insert_tuple(&disk, inner_rel, ForkNumber::Main, row.as_bytes())
            .expect("insert inner");
    }
    buf_pool.flush_all(&disk).expect("flush join tables");

    let join_res = parallel_hash_join(&disk, &proc_array, &buf_pool, outer_rel, inner_rel, 4)
        .expect("parallel_hash_join");
    // Keys 20..40 overlap -> 20 exact joined rows!
    assert_eq!(join_res.rows.len(), 20);
    assert!(join_res.workers_used >= 2);
    assert_eq!(join_res.build_tuples, 40);
    assert_eq!(join_res.probe_tuples, 40);

    proc_array.close_semaphores();
    let _ = fs::remove_dir_all(&pgdata);
}
