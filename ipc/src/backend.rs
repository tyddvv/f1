//! Per-connection backend worker process (`src/backend/tcop/postgres.c`).
//!
//! Each accepted TCP connection runs inside its own `fork()`ed OS worker
//! process (`BackendStartup` -> `run_backend_session`), with:
//! - Its own OS PID (`getpid()`) and dedicated [`crate::proc::SharedPgProc`] slot in
//!   `mmap` shared memory.
//! - Direct zero-copy access to the cluster's [`SharedBufferPool`] and
//!   [`SharedProcArray`].
//! - A process-local [`DiskManager`] VFD cache backed by `$PGDATA` (exact
//!   PostgreSQL `md.c` architecture).

use crate::parallel::{parallel_aggregate, parallel_hash_join, parallel_seq_scan};
use crate::proc::{BackendState, ProcRole, SharedProcArray};
use crate::shared_buffer::SharedBufferPool;
use crate::shmem::SharedMemorySegment;
use crate::sys;
use disk_manager::{DiskManager, ForkNumber, ItemPointer, RelFileLocator, TEMPLATE1_DB_OID};
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::Ordering;

/// Runs a dedicated OS backend worker session for a single accepted client
/// connection (`PostgresMain` loop).
///
/// Called strictly inside a `fork()`ed child process; returns an exit code
/// (`0` on clean disconnect, `1` on fatal session error) that the caller passes
/// to [`sys::exit_process`].
pub fn run_backend_session(
    mut stream: TcpStream,
    peer_addr: &str,
    pg_data: &Path,
    shmem: &SharedMemorySegment,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
) -> i32 {
    let Some(proc_guard) = proc_array.register_backend(ProcRole::ClientBackend, peer_addr) else {
        let _ = writeln!(stream, "ERR FATAL: sorry, too many clients already");
        let _ = stream.flush();
        return 1;
    };

    let disk = DiskManager::new(pg_data);
    let worker_pid = sys::current_pid();
    let postmaster_pid = shmem.header().creator_pid;
    let recovery_epoch = shmem.header().recovery_epoch.load(Ordering::Acquire);
    let backend_id = proc_guard.backend_id();
    let proc_no = proc_guard.proc_no();

    let Ok(read_stream) = stream.try_clone() else {
        return 1;
    };
    let mut reader = BufReader::new(read_stream);
    let mut line = String::new();

    loop {
        proc_guard.set_activity(BackendState::Idle, "");
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => {
                // Client closed connection cleanly.
                break;
            }
            Ok(_) => {}
            Err(_) => {
                break;
            }
        }

        let cmd = line.trim();
        if cmd.is_empty() {
            continue;
        }

        proc_guard.set_activity(BackendState::Active, cmd);
        let outcome = execute_command(
            cmd,
            &mut stream,
            &disk,
            proc_array,
            buf_pool,
            BackendContext {
                backend_pid: worker_pid,
                backend_id,
                proc_no,
                postmaster_pid,
                recovery_epoch,
            },
        );
        proc_guard.record_query_completed();

        match outcome {
            Ok(CommandFlow::Continue) => {
                if stream.flush().is_err() {
                    break;
                }
            }
            Ok(CommandFlow::Quit) => {
                let _ = stream.flush();
                break;
            }
            Err(_) => {
                break;
            }
        }
    }

    proc_guard.set_activity(BackendState::Exiting, "");
    drop(proc_guard);
    0
}

#[derive(Clone, Copy)]
struct BackendContext {
    backend_pid: sys::Pid,
    backend_id: u32,
    proc_no: usize,
    postmaster_pid: sys::Pid,
    recovery_epoch: u32,
}

enum CommandFlow {
    Continue,
    Quit,
}

fn execute_command(
    raw: &str,
    out: &mut TcpStream,
    disk: &DiskManager,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
    ctx: BackendContext,
) -> io::Result<CommandFlow> {
    let upper = raw.to_ascii_uppercase();
    let mut parts = raw.splitn(3, char::is_whitespace);
    let verb = parts.next().unwrap_or("").to_ascii_uppercase();

    match verb.as_str() {
        "PING" => {
            writeln!(
                out,
                "OK PONG backend_pid={} backend_id={} postmaster_pid={} recovery_epoch={}",
                ctx.backend_pid, ctx.backend_id, ctx.postmaster_pid, ctx.recovery_epoch
            )?;
        }
        "WHOAMI" => {
            writeln!(
                out,
                "OK backend_pid={} backend_id={} proc_no={} postmaster_pid={} recovery_epoch={}",
                ctx.backend_pid,
                ctx.backend_id,
                ctx.proc_no,
                ctx.postmaster_pid,
                ctx.recovery_epoch
            )?;
        }
        "SHOW" => {
            let target = parts.next().unwrap_or("").trim().to_ascii_uppercase();
            match target.as_str() {
                "PROCESSES" | "ACTIVITY" => {
                    write_processes(out, proc_array)?;
                }
                "BUFFERS" => {
                    write_buffers(out, buf_pool)?;
                }
                _ => {
                    writeln!(
                        out,
                        "ERR unknown SHOW target (try SHOW PROCESSES or SHOW BUFFERS)"
                    )?;
                }
            }
        }
        "CREATE" => {
            handle_create(raw, out, disk)?;
        }
        "INSERT" => {
            handle_insert(raw, out, disk, buf_pool)?;
        }
        "SELECT" => {
            if upper.contains("PG_STAT_ACTIVITY") {
                write_processes(out, proc_array)?;
            } else {
                handle_select(raw, out, disk, buf_pool)?;
            }
        }
        "SCAN" => {
            handle_scan(raw, out, disk, buf_pool)?;
        }
        "PSCAN" => {
            handle_parallel_scan(raw, out, disk, proc_array, buf_pool)?;
        }
        "PAGG" => {
            handle_parallel_agg(raw, out, disk, proc_array, buf_pool)?;
        }
        "PJOIN" => {
            handle_parallel_join(raw, out, disk, proc_array, buf_pool)?;
        }
        "CHECKPOINT" => match buf_pool.flush_all(disk) {
            Ok(flushed) => writeln!(out, "OK flushed {flushed} dirty buffers")?,
            Err(err) => writeln!(out, "ERR {err}")?,
        },
        "CRASH" => {
            // Simulate a fatal backend crash (`SIGKILL` to self). Postmaster
            // catches the abnormal termination in `waitpid` and performs
            // PostgreSQL-style `HandleChildCrash` shared-memory recovery.
            let _ = sys::send_signal(sys::current_pid(), sys::SIGKILL);
            sys::exit_process(137);
        }
        "HELP" => {
            write_help(out)?;
        }
        "QUIT" | "EXIT" | "\\Q" => {
            writeln!(out, "OK bye")?;
            return Ok(CommandFlow::Quit);
        }
        _ => {
            writeln!(out, "ERR unknown command '{verb}' (type HELP)")?;
        }
    }

    Ok(CommandFlow::Continue)
}

fn write_help(out: &mut TcpStream) -> io::Result<()> {
    writeln!(out, "ROWS 14")?;
    writeln!(
        out,
        "PING                                 - check backend worker liveness & OS PID"
    )?;
    writeln!(
        out,
        "WHOAMI                               - show backend PID, slot, postmaster PID"
    )?;
    writeln!(
        out,
        "SHOW PROCESSES                       - list live OS worker processes (pg_stat_activity)"
    )?;
    writeln!(
        out,
        "SHOW BUFFERS                         - show shared-memory buffer pool statistics"
    )?;
    writeln!(
        out,
        "CREATE TABLE <rel_oid>               - create relation file under $PGDATA/base/1/"
    )?;
    writeln!(
        out,
        "INSERT <rel_oid> <payload>           - insert tuple into shared buffer pool"
    )?;
    writeln!(
        out,
        "SELECT <rel_oid> <blk> <off>         - read tuple by ctid from shared buffer pool"
    )?;
    writeln!(
        out,
        "SCAN <rel_oid>                       - scan all tuples through shared buffer pool"
    )?;
    writeln!(
        out,
        "PSCAN <rel_oid> <workers> [substr]   - multi-process Parallel Seq Scan + Gather Merge"
    )?;
    writeln!(
        out,
        "PAGG <rel_oid> <workers>             - multi-process 2-phase Partial/Finalize Parallel Agg"
    )?;
    writeln!(
        out,
        "PJOIN <outer> <inner> <workers>      - multi-process Shared Parallel Hash Join"
    )?;
    writeln!(
        out,
        "CHECKPOINT                           - flush all dirty shared buffers to disk"
    )?;
    writeln!(
        out,
        "CRASH                                - crash THIS backend process to test Postmaster recovery"
    )?;
    writeln!(
        out,
        "QUIT                                 - disconnect cleanly"
    )?;
    writeln!(out, "OK 14 commands")
}

fn write_processes(out: &mut TcpStream, proc_array: &SharedProcArray<'_>) -> io::Result<()> {
    let rows = proc_array.snapshot_activity();
    writeln!(out, "ROWS {}", rows.len())?;
    for row in &rows {
        writeln!(
            out,
            "pid={} backend_id={} proc_no={} role={} state={} client={} queries={} query={}",
            row.pid,
            row.backend_id,
            row.proc_no,
            row.role.as_str(),
            row.state.as_str(),
            row.client_addr,
            row.queries_executed,
            row.query
        )?;
    }
    writeln!(out, "OK {} processes", rows.len())
}

fn write_buffers(out: &mut TcpStream, buf_pool: &SharedBufferPool<'_>) -> io::Result<()> {
    let s = buf_pool.stats();
    writeln!(
        out,
        "OK capacity={} valid={} dirty={} pinned={} hits={} reads={} evictions={} flushes={}",
        s.capacity,
        s.valid_buffers,
        s.dirty_buffers,
        s.pinned_buffers,
        s.buffer_hits,
        s.buffer_reads,
        s.evictions,
        s.flushes
    )
}

fn handle_create(raw: &str, out: &mut TcpStream, disk: &DiskManager) -> io::Result<()> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() != 3 || !tokens[1].eq_ignore_ascii_case("TABLE") {
        return writeln!(out, "ERR usage: CREATE TABLE <rel_oid>");
    }
    let Ok(rel_oid) = tokens[2].parse::<u32>() else {
        return writeln!(out, "ERR invalid rel_oid: {}", tokens[2]);
    };
    let locator = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, rel_oid);
    match disk.create_relation(locator, ForkNumber::Main) {
        Ok(()) => writeln!(out, "OK created relation {rel_oid}"),
        Err(err) => writeln!(out, "ERR {err}"),
    }
}

fn handle_insert(
    raw: &str,
    out: &mut TcpStream,
    disk: &DiskManager,
    buf_pool: &SharedBufferPool<'_>,
) -> io::Result<()> {
    let mut iter = raw.splitn(3, char::is_whitespace);
    let _verb = iter.next();
    let Some(rel_str) = iter.next() else {
        return writeln!(out, "ERR usage: INSERT <rel_oid> <payload>");
    };
    let Some(payload) = iter.next() else {
        return writeln!(out, "ERR usage: INSERT <rel_oid> <payload>");
    };
    let Ok(rel_oid) = rel_str.parse::<u32>() else {
        return writeln!(out, "ERR invalid rel_oid: {rel_str}");
    };
    let locator = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, rel_oid);
    match buf_pool.insert_tuple(disk, locator, ForkNumber::Main, payload.as_bytes()) {
        Ok(ctid) => writeln!(out, "OK ctid=({},{})", ctid.block, ctid.offset),
        Err(err) => writeln!(out, "ERR {err}"),
    }
}

fn handle_select(
    raw: &str,
    out: &mut TcpStream,
    disk: &DiskManager,
    buf_pool: &SharedBufferPool<'_>,
) -> io::Result<()> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() != 4 {
        return writeln!(out, "ERR usage: SELECT <rel_oid> <block> <offset>");
    }
    let (Ok(rel_oid), Ok(block), Ok(offset)) = (
        tokens[1].parse::<u32>(),
        tokens[2].parse::<u32>(),
        tokens[3].parse::<u16>(),
    ) else {
        return writeln!(out, "ERR invalid numeric arguments in SELECT");
    };
    let locator = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, rel_oid);
    let ctid = ItemPointer { block, offset };
    match buf_pool.read_tuple(disk, locator, ForkNumber::Main, ctid) {
        Ok(Some(bytes)) => writeln!(out, "OK {}", String::from_utf8_lossy(&bytes)),
        Ok(None) => writeln!(out, "ERR tuple not found at ({block},{offset})"),
        Err(err) => writeln!(out, "ERR {err}"),
    }
}

fn handle_scan(
    raw: &str,
    out: &mut TcpStream,
    disk: &DiskManager,
    buf_pool: &SharedBufferPool<'_>,
) -> io::Result<()> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() != 2 {
        return writeln!(out, "ERR usage: SCAN <rel_oid>");
    }
    let Ok(rel_oid) = tokens[1].parse::<u32>() else {
        return writeln!(out, "ERR invalid rel_oid: {}", tokens[1]);
    };
    let locator = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, rel_oid);
    match buf_pool.scan_tuples(disk, locator, ForkNumber::Main) {
        Ok(rows) => {
            writeln!(out, "ROWS {}", rows.len())?;
            for (ctid, bytes) in &rows {
                writeln!(
                    out,
                    "({},{}) {}",
                    ctid.block,
                    ctid.offset,
                    String::from_utf8_lossy(bytes)
                )?;
            }
            writeln!(out, "OK {} rows", rows.len())
        }
        Err(err) => writeln!(out, "ERR {err}"),
    }
}

fn format_pids(pids: &[sys::Pid]) -> String {
    pids.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn handle_parallel_scan(
    raw: &str,
    out: &mut TcpStream,
    disk: &DiskManager,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
) -> io::Result<()> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() < 3 {
        return writeln!(out, "ERR usage: PSCAN <rel_oid> <workers> [filter_substr]");
    }
    let (Ok(rel_oid), Ok(workers)) = (tokens[1].parse::<u32>(), tokens[2].parse::<usize>()) else {
        return writeln!(out, "ERR invalid numeric arguments in PSCAN");
    };
    let filter = tokens.get(3).copied();
    let locator = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, rel_oid);

    match parallel_seq_scan(disk, proc_array, buf_pool, locator, workers, filter, true) {
        Ok(res) => {
            writeln!(out, "ROWS {}", res.rows.len())?;
            for (ctid, bytes) in &res.rows {
                writeln!(
                    out,
                    "({},{}) {}",
                    ctid.block,
                    ctid.offset,
                    String::from_utf8_lossy(bytes)
                )?;
            }
            writeln!(
                out,
                "OK rows={} workers={} worker_pids=[{}] blocks={} scanned={}",
                res.rows.len(),
                res.workers_used,
                format_pids(&res.worker_pids),
                res.total_blocks,
                res.tuples_scanned
            )
        }
        Err(err) => writeln!(out, "ERR {err}"),
    }
}

fn handle_parallel_agg(
    raw: &str,
    out: &mut TcpStream,
    disk: &DiskManager,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
) -> io::Result<()> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() != 3 {
        return writeln!(out, "ERR usage: PAGG <rel_oid> <workers>");
    }
    let (Ok(rel_oid), Ok(workers)) = (tokens[1].parse::<u32>(), tokens[2].parse::<usize>()) else {
        return writeln!(out, "ERR invalid numeric arguments in PAGG");
    };
    let locator = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, rel_oid);

    match parallel_aggregate(disk, proc_array, buf_pool, locator, workers) {
        Ok(res) => {
            writeln!(out, "ROWS {}", res.groups.len())?;
            for g in &res.groups {
                #[allow(clippy::cast_precision_loss)]
                let avg = if g.count > 0 {
                    g.sum as f64 / g.count as f64
                } else {
                    0.0
                };
                writeln!(
                    out,
                    "group={} count={} sum={} min={} max={} avg={avg:.2}",
                    g.group, g.count, g.sum, g.min, g.max
                )?;
            }
            writeln!(
                out,
                "OK groups={} workers={} worker_pids=[{}] scanned={}",
                res.groups.len(),
                res.workers_used,
                format_pids(&res.worker_pids),
                res.tuples_scanned
            )
        }
        Err(err) => writeln!(out, "ERR {err}"),
    }
}

fn handle_parallel_join(
    raw: &str,
    out: &mut TcpStream,
    disk: &DiskManager,
    proc_array: &SharedProcArray<'_>,
    buf_pool: &SharedBufferPool<'_>,
) -> io::Result<()> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() != 4 {
        return writeln!(out, "ERR usage: PJOIN <outer_oid> <inner_oid> <workers>");
    }
    let (Ok(outer_oid), Ok(inner_oid), Ok(workers)) = (
        tokens[1].parse::<u32>(),
        tokens[2].parse::<u32>(),
        tokens[3].parse::<usize>(),
    ) else {
        return writeln!(out, "ERR invalid numeric arguments in PJOIN");
    };
    let outer = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, outer_oid);
    let inner = RelFileLocator::default_tablespace(TEMPLATE1_DB_OID, inner_oid);

    match parallel_hash_join(disk, proc_array, buf_pool, outer, inner, workers) {
        Ok(res) => {
            writeln!(out, "ROWS {}", res.rows.len())?;
            for (k, ov, iv) in &res.rows {
                writeln!(out, "key={k} outer={ov} inner={iv}")?;
            }
            writeln!(
                out,
                "OK rows={} workers={} worker_pids=[{}] build={} probe={}",
                res.rows.len(),
                res.workers_used,
                format_pids(&res.worker_pids),
                res.build_tuples,
                res.probe_tuples
            )
        }
        Err(err) => writeln!(out, "ERR {err}"),
    }
}
