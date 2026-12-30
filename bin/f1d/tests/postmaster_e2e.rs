//! End-to-end integration tests for the PostgreSQL-style `f1d` Postmaster.
//!
//! Spawns the real single-threaded `f1d` daemon binary and verifies:
//! 1. `$PGDATA/postmaster.pid` creation, single-instance lockfile enforcement,
//!    and cleanup on graceful `SIGTERM` shutdown.
//! 2. `fork()`-per-connection OS worker isolation (distinct OS PIDs per client,
//!    live `SHOW PROCESSES` / `pg_stat_activity` in `mmap` shared memory).
//! 3. Zero-disk shared-memory `SharedBufferPool` visibility across separate OS
//!    worker processes.
//! 4. PostgreSQL `HandleChildCrash` recovery: killing one backend with `SIGKILL`
//!    (`CRASH`) does NOT take down the Postmaster; Postmaster resets shared
//!    memory (`recovery_epoch` increments) and serves subsequent clients cleanly.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct TestClient {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
}

impl TestClient {
    fn connect(port: u16) -> Self {
        let stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to f1d");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        let reader = BufReader::new(stream.try_clone().expect("clone stream"));
        Self { stream, reader }
    }

    fn send(&mut self, cmd: &str) -> Vec<String> {
        writeln!(self.stream, "{cmd}").expect("write command");
        self.stream.flush().expect("flush command");

        let mut lines = Vec::new();
        let mut buf = String::new();
        loop {
            buf.clear();
            let n = self.reader.read_line(&mut buf).expect("read response line");
            if n == 0 {
                break;
            }
            let trimmed = buf.trim_end_matches(['\r', '\n']).to_string();
            let done = trimmed.starts_with("OK ") || trimmed == "OK" || trimmed.starts_with("ERR ");
            lines.push(trimmed);
            if done {
                break;
            }
        }
        lines
    }

    fn send_fire_and_forget(&mut self, cmd: &str) {
        let _ = writeln!(self.stream, "{cmd}");
        let _ = self.stream.flush();
    }
}

struct RunningPostmaster {
    child: Child,
    pgdata: PathBuf,
    pid: i32,
    port: u16,
}

impl RunningPostmaster {
    fn start(name: &str) -> Self {
        let pgdata = std::env::temp_dir().join(format!("f1d_e2e_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&pgdata);
        fs::create_dir_all(&pgdata).expect("create pgdata");

        let child = Command::new(env!("CARGO_BIN_EXE_f1d"))
            .arg("--pgdata")
            .arg(&pgdata)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg("0")
            .arg("--max-connections")
            .arg("8")
            .arg("--shared-buffers")
            .arg("64")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn f1d");

        let (pid, port) = wait_for_pidfile_ready(&pgdata);
        Self {
            child,
            pgdata,
            pid,
            port,
        }
    }

    fn shutdown_gracefully(&mut self) {
        ipc::sys::send_signal(self.pid, ipc::sys::SIGTERM).expect("send SIGTERM to f1d");
        let status = self.child.wait().expect("wait for f1d exit");
        assert!(status.success(), "f1d did not exit cleanly: {status:?}");
    }
}

impl Drop for RunningPostmaster {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = ipc::sys::send_signal(self.pid, ipc::sys::SIGKILL);
            let _ = self.child.wait();
        }
        let _ = fs::remove_dir_all(&self.pgdata);
    }
}

fn wait_for_pidfile_ready(pgdata: &Path) -> (i32, u16) {
    let pid_path = pgdata.join("postmaster.pid");
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Ok(text) = fs::read_to_string(&pid_path) {
            let lines: Vec<&str> = text.lines().collect();
            if lines.len() >= 6 && lines[5].trim() == "ready" {
                let pid = lines[0].trim().parse::<i32>().expect("parse pid");
                let port = lines[3].trim().parse::<u16>().expect("parse port");
                return (pid, port);
            }
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!(
        "timed out waiting for {} to become ready",
        pid_path.display()
    );
}

fn parse_kv(line: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    line.split_whitespace()
        .find_map(|tok| tok.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("missing {key}= in response: {line}"))
        .to_string()
}

#[test]
fn postmaster_process_per_worker_shared_buffers_and_crash_recovery() {
    let mut pm = RunningPostmaster::start("full_lifecycle");

    // 1. Lockfile prevents a second Postmaster from binding the same $PGDATA.
    let dup = Command::new(env!("CARGO_BIN_EXE_f1d"))
        .arg("--pgdata")
        .arg(&pm.pgdata)
        .arg("--port")
        .arg("0")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .expect("run duplicate f1d");
    assert!(
        !dup.status.success(),
        "second f1d on same pgdata must fail due to postmaster.pid"
    );

    // 2. Connect two clients simultaneously -> distinct OS worker PIDs!
    let mut c1 = TestClient::connect(pm.port);
    let mut c2 = TestClient::connect(pm.port);

    let p1 = c1.send("PING");
    let p2 = c2.send("PING");
    let pid1: i32 = parse_kv(&p1[0], "backend_pid").parse().expect("pid1");
    let pid2: i32 = parse_kv(&p2[0], "backend_pid").parse().expect("pid2");
    let pm_pid1: i32 = parse_kv(&p1[0], "postmaster_pid").parse().expect("pm_pid1");
    let pm_pid2: i32 = parse_kv(&p2[0], "postmaster_pid").parse().expect("pm_pid2");

    assert_eq!(pm_pid1, pm.pid);
    assert_eq!(pm_pid2, pm.pid);
    assert_ne!(pid1, pm.pid, "worker 1 must be a separate OS process");
    assert_ne!(pid2, pm.pid, "worker 2 must be a separate OS process");
    assert_ne!(
        pid1, pid2,
        "each connection must have its own OS worker PID"
    );

    // 3. `SHOW PROCESSES` (`pg_stat_activity`) shows Postmaster + both live OS workers.
    let procs = c1.send("SHOW PROCESSES");
    let joined = procs.join("\n");
    assert!(joined.contains(&format!("pid={}", pm.pid)), "{joined}");
    assert!(joined.contains(&format!("pid={pid1}")), "{joined}");
    assert!(joined.contains(&format!("pid={pid2}")), "{joined}");

    // 4. Worker 1 inserts tuples into shared memory; Worker 2 reads the dirty page
    //    immediately as a SharedBufferPool cache HIT without going to disk!
    assert_eq!(
        c1.send("CREATE TABLE 16389"),
        vec!["OK created relation 16389"]
    );
    assert_eq!(
        c1.send("INSERT 16389 hello_from_worker_1"),
        vec!["OK ctid=(0,1)"]
    );
    assert_eq!(
        c1.send("INSERT 16389 dirty_tuple_shared_across_pids"),
        vec!["OK ctid=(0,2)"]
    );

    // Worker 2 (separate OS PID!) reads tuple (0,2) straight from mmap shared memory!
    assert_eq!(
        c2.send("SELECT 16389 0 2"),
        vec!["OK dirty_tuple_shared_across_pids"]
    );

    let buf_stats = c2.send("SHOW BUFFERS");
    let hits: u64 = parse_kv(&buf_stats[0], "hits").parse().expect("hits");
    let dirty: u64 = parse_kv(&buf_stats[0], "dirty").parse().expect("dirty");
    assert!(
        hits >= 1,
        "expected shared buffer cache hit, got: {buf_stats:?}"
    );
    assert!(
        dirty >= 1,
        "expected dirty page in shared memory, got: {buf_stats:?}"
    );

    // Persist dirty shared buffers to disk via CHECKPOINT before simulating a crash.
    assert_eq!(c1.send("CHECKPOINT"), vec!["OK flushed 1 dirty buffers"]);

    // 5. Simulate fatal backend crash (`SIGKILL` in Worker 1).
    //    Postmaster must survive, reset shared memory (`recovery_epoch=1`), and
    //    serve new clients with all checkpointed data intact!
    c1.send_fire_and_forget("CRASH");
    drop(c1);
    drop(c2);

    verify_crash_recovery(pm.port, pm.pid, pid1);

    // 6. Graceful `SIGTERM` shutdown cleans up `postmaster.pid`.
    pm.shutdown_gracefully();
    assert!(
        !pm.pgdata.join("postmaster.pid").exists(),
        "postmaster.pid must be removed on graceful shutdown"
    );
}

#[test]
fn postmaster_intra_query_parallel_scan_agg_and_hash_join() {
    let mut pm = RunningPostmaster::start("intra_parallel");
    let mut client = TestClient::connect(pm.port);

    assert_eq!(
        client.send("CREATE TABLE 30001"),
        vec!["OK created relation 30001"]
    );
    assert_eq!(
        client.send("CREATE TABLE 30002"),
        vec!["OK created relation 30002"]
    );

    // Insert enough tuples to span multiple 8 KiB blocks so multiple forked
    // parallel worker OS processes are spawned.
    let pad = "p".repeat(500);
    for i in 1..=30 {
        let grp = if i % 2 == 0 { "sales" } else { "eng" };
        let cmd = format!("INSERT 30001 {grp}:{}", i * 10);
        let r = client.send(&cmd);
        assert!(r[0].starts_with("OK ctid="), "{r:?}");

        let join_cmd = format!("INSERT 30002 k{i}:v{i}_{pad}");
        let jr = client.send(&join_cmd);
        assert!(jr[0].starts_with("OK ctid="), "{jr:?}");
    }
    assert_eq!(
        client.send("CREATE TABLE 30003"),
        vec!["OK created relation 30003"]
    );
    for i in 16..=45 {
        let cmd = format!("INSERT 30003 k{i}:m{i}_{pad}");
        let r = client.send(&cmd);
        assert!(r[0].starts_with("OK ctid="), "{r:?}");
    }

    // 1. PSCAN across forked OS workers
    let pscan = client.send("PSCAN 30002 3 k20:");
    let pscan_summary = pscan.last().expect("pscan summary");
    assert!(pscan_summary.starts_with("OK rows=1 "), "{pscan:?}");
    let workers: usize = parse_kv(pscan_summary, "workers").parse().expect("workers");
    assert!(
        workers >= 2,
        "expected >= 2 forked parallel workers: {pscan:?}"
    );

    // 2. PAGG 2-phase partial/finalize parallel aggregation
    let pagg = client.send("PAGG 30001 2");
    let pagg_text = pagg.join("\n");
    assert!(
        pagg_text.contains("group=eng count=15 sum=2250"),
        "{pagg_text}"
    );
    assert!(
        pagg_text.contains("group=sales count=15 sum=2400"),
        "{pagg_text}"
    );

    // 3. PJOIN barrier-synchronized shared parallel hash join (keys 16..=30 -> 15 matches)
    let pjoin = client.send("PJOIN 30002 30003 3");
    let pjoin_summary = pjoin.last().expect("pjoin summary");
    assert!(pjoin_summary.starts_with("OK rows=15 "), "{pjoin:?}");
    let join_workers: usize = parse_kv(pjoin_summary, "workers").parse().expect("workers");
    assert!(
        join_workers >= 2,
        "expected >= 2 forked parallel join workers: {pjoin:?}"
    );

    assert_eq!(client.send("QUIT"), vec!["OK bye"]);
    pm.shutdown_gracefully();
}

#[test]
fn postmaster_tablespaces_symlink_placement_and_alter_table_move() {
    let mut pm = RunningPostmaster::start("tablespaces");
    let ssd_dir = std::env::temp_dir().join(format!("f1d_e2e_ssd_mount_{}", std::process::id()));
    let _ = fs::remove_dir_all(&ssd_dir);
    fs::create_dir_all(&ssd_dir).expect("create ssd_dir");

    let mut client = TestClient::connect(pm.port);

    // 1. CREATE TABLESPACE fast_ssd LOCATION '<ssd_dir>'
    let create_ts = client.send(&format!(
        "CREATE TABLESPACE fast_ssd LOCATION '{}'",
        ssd_dir.display()
    ));
    assert!(
        create_ts[0].starts_with("OK created tablespace fast_ssd oid=16384"),
        "{create_ts:?}"
    );

    // 2. ALTER TABLESPACE fast_ssd SET (random_page_cost=1.1)
    let set_opt = client.send("ALTER TABLESPACE fast_ssd SET (random_page_cost=1.1)");
    assert!(set_opt[0].contains("random_page_cost=1.1"), "{set_opt:?}");

    // 3. CREATE TABLE 40001 TABLESPACE fast_ssd + INSERT + SELECT + CHECKPOINT
    let create_tbl = client.send("CREATE TABLE 40001 TABLESPACE fast_ssd");
    assert!(
        create_tbl[0].contains("tablespace=fast_ssd spc_oid=16384"),
        "{create_tbl:?}"
    );
    assert_eq!(
        client.send("INSERT 40001 stored_on_nvme_ssd"),
        vec!["OK ctid=(0,1)"]
    );
    assert_eq!(
        client.send("SELECT 40001 0 1"),
        vec!["OK stored_on_nvme_ssd"]
    );
    assert_eq!(
        client.send("CHECKPOINT"),
        vec!["OK flushed 0 dirty buffers"]
    );

    // Verify the physical relation file exists under `<ssd_dir>/PG_16_202307071/1/40001`.
    let physical = ssd_dir.join("PG_16_202307071").join("1").join("40001");
    assert!(
        physical.is_file(),
        "expected physical file at {}",
        physical.display()
    );

    // 4. SHOW TABLESPACES lists pg_default, pg_global, and fast_ssd
    let listed = client.send("SHOW TABLESPACES").join("\n");
    assert!(listed.contains("name=pg_default"), "{listed}");
    assert!(listed.contains("name=pg_global"), "{listed}");
    assert!(listed.contains("name=fast_ssd"), "{listed}");

    // 5. DROP TABLESPACE fast_ssd fails while non-empty
    let drop_fail = client.send("DROP TABLESPACE fast_ssd");
    assert!(drop_fail[0].contains("not empty"), "{drop_fail:?}");

    // 6. ALTER TABLE 40001 SET TABLESPACE pg_default moves files back to $PGDATA/base/1/40001
    let moved = client.send("ALTER TABLE 40001 SET TABLESPACE pg_default");
    assert!(moved[0].starts_with("OK moved relation 40001"), "{moved:?}");
    assert!(!physical.exists());

    // 7. DROP TABLESPACE fast_ssd now succeeds cleanly
    let dropped = client.send("DROP TABLESPACE fast_ssd");
    assert!(
        dropped[0].starts_with("OK dropped tablespace fast_ssd"),
        "{dropped:?}"
    );

    assert_eq!(client.send("QUIT"), vec!["OK bye"]);
    pm.shutdown_gracefully();
    let _ = fs::remove_dir_all(&ssd_dir);
}

fn verify_crash_recovery(port: u16, expected_pm_pid: i32, crashed_pid: i32) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Ok(stream) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut c3 = TestClient { stream, reader };
            let resp = c3.send("PING");
            if let Some(first) = resp.first() {
                if first.starts_with("OK PONG") {
                    let epoch: u32 = parse_kv(first, "recovery_epoch").parse().expect("epoch");
                    let pm_after: i32 =
                        parse_kv(first, "postmaster_pid").parse().expect("pm_after");
                    let pid3: i32 = parse_kv(first, "backend_pid").parse().expect("pid3");
                    if epoch >= 1 {
                        assert_eq!(
                            pm_after, expected_pm_pid,
                            "Postmaster PID must survive backend crash"
                        );
                        assert_ne!(pid3, crashed_pid);
                        assert_ne!(pid3, expected_pm_pid);

                        let scan = c3.send("SCAN 16389");
                        let scan_text = scan.join("\n");
                        assert!(
                            scan_text.contains("(0,1) hello_from_worker_1"),
                            "{scan_text}"
                        );
                        assert!(
                            scan_text.contains("(0,2) dirty_tuple_shared_across_pids"),
                            "{scan_text}"
                        );
                        assert_eq!(c3.send("QUIT"), vec!["OK bye"]);
                        return;
                    }
                }
            }
        }
        thread::sleep(Duration::from_millis(30));
    }
    panic!("Postmaster did not complete HandleChildCrash recovery in time");
}
