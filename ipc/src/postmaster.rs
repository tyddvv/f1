//! PostgreSQL-style `Postmaster` supervisor and `fork()`-per-connection
//! dispatcher (`src/backend/postmaster/postmaster.c`).
//!
//! Architecture:
//! 1. Strictly single-threaded parent process (`Postmaster`) so POSIX `fork()`
//!    is safe and race-free.
//! 2. Creates `$PGDATA/postmaster.pid` lockfile to guarantee single-cluster
//!    ownership.
//! 3. Allocates a single anonymous `mmap(MAP_SHARED)` segment holding
//!    [`SharedProcArray`] and [`SharedBufferPool`] (`CreateSharedMemoryAndSemaphores`).
//! 4. Runs `ServerLoop` via `poll(2)` over `[tcp_listener_fd, signal_pipe_rd]`.
//! 5. On every incoming client connection, calls `fork()` (`BackendStartup`)
//!    so the client runs inside an isolated OS worker process.
//! 6. Reaps exited children via `waitpid(-1, WNOHANG)` (`reaper()`):
//!    - Normal exit (`exit(0)` / `exit(1)`): releases the slot; all peer
//!      worker processes continue unaffected.
//!    - Abnormal crash (`WIFSIGNALED`, e.g. `SIGKILL` / `SIGSEGV`): executes
//!      PostgreSQL's `HandleChildCrash` protocol — Postmaster **survives**,
//!      terminates surviving backends with `SIGQUIT`, resets shared memory to
//!      a clean state, and immediately resumes accepting connections.
//! 7. On `SIGTERM` / `SIGINT`, shuts down active backends, checkpoints dirty
//!    shared buffers to disk, removes `postmaster.pid`, and exits cleanly.

use crate::backend::run_backend_session;
use crate::proc::{proc_array_shmem_bytes, SharedProcArray};
use crate::shared_buffer::{buffer_pool_shmem_bytes, SharedBufferPool};
use crate::shmem::{PostmasterState, SharedMemorySegment};
use crate::sys::{self, ForkResult, Pid, PollFd, POLLIN};
use disk_manager::DiskManager;
use std::collections::HashSet;
use std::ffi::c_int;
use std::fs;
use std::io::{self, Write};
use std::net::TcpListener;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default PostgreSQL listen port.
pub const DEFAULT_PORT: u16 = 5432;

/// Default maximum concurrent client backend worker processes.
pub const DEFAULT_MAX_CONNECTIONS: usize = 32;

/// Default number of 8 KiB frames in `mmap` shared memory (`256 * 8 KiB = 2 MiB`).
pub const DEFAULT_SHARED_BUFFERS: usize = 256;

/// Write end of the Postmaster's async-signal-safe wakeup self-pipe.
static SIG_PIPE_WR: AtomicI32 = AtomicI32::new(-1);

/// Set by the `SIGINT` / `SIGTERM` / `SIGQUIT` signal handler.
static GOT_SHUTDOWN: AtomicBool = AtomicBool::new(false);

/// Set by the `SIGCHLD` signal handler.
static GOT_SIGCHLD: AtomicBool = AtomicBool::new(false);

extern "C" fn postmaster_signal_handler(sig: c_int) {
    if sig == sys::SIGCHLD {
        GOT_SIGCHLD.store(true, Ordering::Release);
    } else {
        GOT_SHUTDOWN.store(true, Ordering::Release);
    }
    let fd = SIG_PIPE_WR.load(Ordering::Relaxed);
    if fd >= 0 {
        #[allow(clippy::cast_sign_loss)]
        sys::write_byte_nonblocking(fd, (sig & 0xff) as u8);
    }
}

/// Configuration for starting a PostgreSQL-style [`Postmaster`].
#[derive(Debug, Clone)]
pub struct PostmasterConfig {
    /// Root `$PGDATA` directory containing `base/`, `global/`, `pg_tblspc/`, and `postmaster.pid`.
    pub pg_data: PathBuf,
    /// Host IP address to bind (e.g. `"127.0.0.1"`).
    pub listen_addr: String,
    /// TCP port to bind (`0` requests an OS-assigned ephemeral port).
    pub port: u16,
    /// Maximum number of concurrent client worker OS processes (`max_connections`).
    pub max_connections: usize,
    /// Number of 8 KiB shared buffer pool frames (`shared_buffers`).
    pub shared_buffers: usize,
}

impl PostmasterConfig {
    /// Builds a default configuration rooted at `pg_data`.
    pub fn new(pg_data: impl Into<PathBuf>) -> Self {
        Self {
            pg_data: pg_data.into(),
            listen_addr: "127.0.0.1".to_string(),
            port: DEFAULT_PORT,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            shared_buffers: DEFAULT_SHARED_BUFFERS,
        }
    }
}

/// Summary returned when [`Postmaster::run`] exits gracefully.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostmasterSummary {
    /// OS PID of the Postmaster.
    pub postmaster_pid: Pid,
    /// Bound TCP port that served client connections.
    pub bound_port: u16,
    /// Total client worker processes spawned across the Postmaster's lifetime.
    pub total_backends_spawned: u64,
    /// Number of `HandleChildCrash` shared-memory recovery cycles executed.
    pub recovery_epochs: u32,
}

/// PostgreSQL `Postmaster` server instance.
pub struct Postmaster {
    config: PostmasterConfig,
}

impl Postmaster {
    /// Creates a new [`Postmaster`] with `config`.
    pub fn new(config: PostmasterConfig) -> Self {
        Self { config }
    }

    /// Computes total `mmap` shared memory bytes required for `config`.
    pub fn required_shmem_bytes(config: &PostmasterConfig) -> usize {
        let max_procs = config.max_connections + 4;
        // 64 KiB headroom for header and cache-line padding.
        64 * 1024
            + proc_array_shmem_bytes(max_procs)
            + buffer_pool_shmem_bytes(config.shared_buffers)
    }

    /// Starts the Postmaster, creates `$PGDATA/postmaster.pid`, initializes
    /// `mmap` shared memory, and runs the PostgreSQL `ServerLoop` until a
    /// graceful shutdown signal (`SIGTERM` / `SIGINT`) arrives.
    pub fn run(&self) -> io::Result<PostmasterSummary> {
        if self.config.max_connections == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "max_connections must be at least 1",
            ));
        }

        let disk = DiskManager::new(&self.config.pg_data);
        disk.init_layout()?;

        let bind_addr = format!("{}:{}", self.config.listen_addr, self.config.port);
        let listener = TcpListener::bind(&bind_addr)?;
        listener.set_nonblocking(true)?;
        let bound_port = listener.local_addr()?.port();

        let pm_pid = sys::current_pid();
        let pid_file_guard = PostmasterPidFile::create(
            &self.config.pg_data,
            pm_pid,
            &self.config.listen_addr,
            bound_port,
        )?;

        // Install signal wakeup pipe & POSIX handlers before spawning workers.
        let sig_pipe = SignalPipe::install()?;

        let shmem_bytes = Self::required_shmem_bytes(&self.config);
        let max_procs = self.config.max_connections + 4;
        let mut recovery_epoch: u32 = 0;
        let mut total_backends_spawned: u64 = 0;

        eprintln!(
            "[postmaster pid={pm_pid}] listening on {}:{} (pgdata={}, max_connections={}, shared_buffers={}, shmem={} KiB)",
            self.config.listen_addr,
            bound_port,
            self.config.pg_data.display(),
            self.config.max_connections,
            self.config.shared_buffers,
            shmem_bytes / 1024
        );

        // Outer PostgreSQL state-machine loop: survives backend crashes by
        // resetting shared memory (`HandleChildCrash` -> `ResetSharedMemory`).
        loop {
            let shmem = SharedMemorySegment::create(shmem_bytes)?;
            let mut proc_array = SharedProcArray::init_in_shmem(&shmem, max_procs)?;
            proc_array.register_postmaster();
            let buf_pool =
                SharedBufferPool::init_in_shmem(&shmem, &proc_array, self.config.shared_buffers)?;

            shmem
                .header()
                .recovery_epoch
                .store(recovery_epoch, Ordering::Release);
            shmem.set_postmaster_state(PostmasterState::Running);

            // Mark `postmaster.pid` ready once shared memory & listener are live.
            pid_file_guard.mark_ready()?;

            let mut active_children: HashSet<Pid> = HashSet::new();
            let epoch_outcome = self.run_server_epoch(
                &listener,
                &sig_pipe,
                &shmem,
                &proc_array,
                &buf_pool,
                &mut active_children,
                &mut total_backends_spawned,
            )?;

            match epoch_outcome {
                EpochOutcome::GracefulShutdown => {
                    shmem.set_postmaster_state(PostmasterState::ShuttingDown);
                    terminate_all_children(&mut active_children, sys::SIGTERM);
                    let flushed = buf_pool.flush_all(&disk).unwrap_or(0);
                    eprintln!(
                        "[postmaster pid={pm_pid}] graceful shutdown complete (checkpointed {flushed} dirty buffers)"
                    );
                    proc_array.close_semaphores();
                    break;
                }
                EpochOutcome::CrashRecovery { crashed_pid, sig } => {
                    eprintln!(
                        "[postmaster pid={pm_pid}] WARNING: backend pid={crashed_pid} crashed with signal {sig}; entering PostgreSQL HandleChildCrash recovery"
                    );
                    shmem.set_postmaster_state(PostmasterState::CrashRecovery);
                    terminate_all_children(&mut active_children, sys::SIGQUIT);
                    proc_array.close_semaphores();
                    recovery_epoch = recovery_epoch.saturating_add(1);
                    eprintln!(
                        "[postmaster pid={pm_pid}] shared memory reset complete; resuming ServerLoop (recovery_epoch={recovery_epoch})"
                    );
                }
            }
        }

        drop(sig_pipe);
        drop(pid_file_guard);

        Ok(PostmasterSummary {
            postmaster_pid: pm_pid,
            bound_port,
            total_backends_spawned,
            recovery_epochs: recovery_epoch,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_server_epoch(
        &self,
        listener: &TcpListener,
        sig_pipe: &SignalPipe,
        shmem: &SharedMemorySegment,
        proc_array: &SharedProcArray<'_>,
        buf_pool: &SharedBufferPool<'_>,
        active_children: &mut HashSet<Pid>,
        total_backends_spawned: &mut u64,
    ) -> io::Result<EpochOutcome> {
        let listener_fd = listener.as_raw_fd();
        let sig_fd = sig_pipe.read_fd;

        loop {
            // 1. Check shutdown signal.
            if GOT_SHUTDOWN.load(Ordering::Acquire) {
                return Ok(EpochOutcome::GracefulShutdown);
            }

            // 2. Reap any exited or crashed child processes (`reaper()`).
            if let Some(crash) = reap_children(active_children, proc_array)? {
                return Ok(crash);
            }

            // 3. Wait for incoming connections or signals via `poll(2)`.
            let mut pfds = [
                PollFd {
                    fd: listener_fd,
                    events: POLLIN,
                    revents: 0,
                },
                PollFd {
                    fd: sig_fd,
                    events: POLLIN,
                    revents: 0,
                },
            ];
            let ready = sys::poll_fds(&mut pfds, 100)?;

            if ready > 0 && (pfds[1].revents & POLLIN) != 0 {
                sig_pipe.drain();
            }

            if GOT_SHUTDOWN.load(Ordering::Acquire) {
                return Ok(EpochOutcome::GracefulShutdown);
            }

            if GOT_SIGCHLD.swap(false, Ordering::AcqRel) {
                if let Some(crash) = reap_children(active_children, proc_array)? {
                    return Ok(crash);
                }
            }

            if ready > 0 && (pfds[0].revents & POLLIN) != 0 {
                // Drain all pending connections on the listening socket.
                loop {
                    match listener.accept() {
                        Ok((mut stream, addr)) => {
                            let peer_addr = addr.to_string();
                            if active_children.len() >= self.config.max_connections {
                                let _ = stream.set_nonblocking(false);
                                let _ = writeln!(
                                    stream,
                                    "ERR FATAL: sorry, too many clients already (max_connections={})",
                                    self.config.max_connections
                                );
                                let _ = stream.flush();
                                drop(stream);
                                continue;
                            }

                            stream.set_nonblocking(false)?;
                            // Flush stdio before `fork()` so buffered parent
                            // output is never duplicated in child processes.
                            let _ = io::stdout().flush();
                            let _ = io::stderr().flush();

                            // SAFETY: Postmaster is strictly single-threaded
                            // during `ServerLoop`, matching PostgreSQL's `fork_process()`.
                            match unsafe { sys::fork_process() }? {
                                ForkResult::Parent { child_pid } => {
                                    // Parent closes accepted client socket; child owns it.
                                    drop(stream);
                                    active_children.insert(child_pid);
                                    *total_backends_spawned += 1;
                                }
                                ForkResult::Child => {
                                    // Child closes listening socket and signal pipe
                                    // (`ClosePostmasterPorts`), resets signal
                                    // dispositions, runs backend loop, and terminates
                                    // via `_exit()`.
                                    let _ = sys::close_fd(listener_fd);
                                    sig_pipe.close_in_child();
                                    let _ = sys::reset_signal_default(sys::SIGINT);
                                    let _ = sys::reset_signal_default(sys::SIGTERM);
                                    let _ = sys::reset_signal_default(sys::SIGQUIT);
                                    let _ = sys::reset_signal_default(sys::SIGCHLD);
                                    let _ = sys::ignore_signal(sys::SIGPIPE);

                                    let code = run_backend_session(
                                        stream,
                                        &peer_addr,
                                        &self.config.pg_data,
                                        shmem,
                                        proc_array,
                                        buf_pool,
                                    );
                                    sys::exit_process(code);
                                }
                            }
                        }
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                        Err(err) => return Err(err),
                    }
                }
            }
        }
    }
}

enum EpochOutcome {
    GracefulShutdown,
    CrashRecovery { crashed_pid: Pid, sig: c_int },
}

fn reap_children(
    active_children: &mut HashSet<Pid>,
    proc_array: &SharedProcArray<'_>,
) -> io::Result<Option<EpochOutcome>> {
    while let Some((pid, status)) = sys::waitpid_nohang(-1)? {
        active_children.remove(&pid);
        proc_array.release_by_pid(pid);

        if let sys::WaitStatus::Signaled(sig) = status {
            return Ok(Some(EpochOutcome::CrashRecovery {
                crashed_pid: pid,
                sig,
            }));
        }
    }
    Ok(None)
}

fn terminate_all_children(active_children: &mut HashSet<Pid>, first_signal: c_int) {
    if active_children.is_empty() {
        return;
    }
    for &pid in active_children.iter() {
        let _ = sys::send_signal(pid, first_signal);
    }

    let deadline = Instant::now() + Duration::from_secs(2);
    while !active_children.is_empty() && Instant::now() < deadline {
        if let Ok(Some((pid, _))) = sys::waitpid_nohang(-1) {
            active_children.remove(&pid);
        } else {
            thread::sleep(Duration::from_millis(10));
        }
    }

    // Escalate to `SIGKILL` if any child remained wedged on a lock held by a crashed peer.
    if !active_children.is_empty() {
        for &pid in active_children.iter() {
            let _ = sys::send_signal(pid, sys::SIGKILL);
        }
        let kill_deadline = Instant::now() + Duration::from_secs(2);
        while !active_children.is_empty() && Instant::now() < kill_deadline {
            if let Ok(Some((pid, _))) = sys::waitpid_nohang(-1) {
                active_children.remove(&pid);
            } else {
                thread::sleep(Duration::from_millis(10));
            }
        }
        active_children.clear();
    }
}

struct SignalPipe {
    read_fd: c_int,
    write_fd: c_int,
}

impl SignalPipe {
    fn install() -> io::Result<Self> {
        GOT_SHUTDOWN.store(false, Ordering::Release);
        GOT_SIGCHLD.store(false, Ordering::Release);

        let (read_fd, write_fd) = sys::create_pipe()?;
        sys::set_nonblocking(read_fd)?;
        sys::set_nonblocking(write_fd)?;
        SIG_PIPE_WR.store(write_fd, Ordering::Release);

        sys::ignore_signal(sys::SIGPIPE)?;
        sys::install_signal_handler(sys::SIGINT, postmaster_signal_handler)?;
        sys::install_signal_handler(sys::SIGTERM, postmaster_signal_handler)?;
        sys::install_signal_handler(sys::SIGQUIT, postmaster_signal_handler)?;
        sys::install_signal_handler(sys::SIGCHLD, postmaster_signal_handler)?;

        Ok(Self { read_fd, write_fd })
    }

    fn drain(&self) {
        let mut buf = [0u8; 64];
        loop {
            match sys::read_fd(self.read_fd, &mut buf) {
                Ok(0) => break,
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
    }

    fn close_in_child(&self) {
        SIG_PIPE_WR.store(-1, Ordering::Release);
        let _ = sys::close_fd(self.read_fd);
        let _ = sys::close_fd(self.write_fd);
    }
}

impl Drop for SignalPipe {
    fn drop(&mut self) {
        SIG_PIPE_WR.store(-1, Ordering::Release);
        let _ = sys::reset_signal_default(sys::SIGINT);
        let _ = sys::reset_signal_default(sys::SIGTERM);
        let _ = sys::reset_signal_default(sys::SIGQUIT);
        let _ = sys::reset_signal_default(sys::SIGCHLD);
        let _ = sys::close_fd(self.read_fd);
        let _ = sys::close_fd(self.write_fd);
    }
}

/// Manages `$PGDATA/postmaster.pid`, mirroring PostgreSQL's `CreateLockFile`.
struct PostmasterPidFile {
    path: PathBuf,
    pid: Pid,
    pg_data: PathBuf,
    start_ts: u64,
    listen_addr: String,
    port: u16,
}

impl PostmasterPidFile {
    fn create(pg_data: &Path, pid: Pid, listen_addr: &str, port: u16) -> io::Result<Self> {
        let path = pg_data.join("postmaster.pid");
        if path.exists() {
            if let Ok(contents) = fs::read_to_string(&path) {
                if let Some(first_line) = contents.lines().next() {
                    if let Ok(existing_pid) = first_line.trim().parse::<Pid>() {
                        if existing_pid != pid && sys::process_exists(existing_pid) {
                            return Err(io::Error::new(
                                io::ErrorKind::AlreadyExists,
                                format!(
                                    "lock file \"{}\" already exists; another postmaster (PID {existing_pid}) is running",
                                    path.display()
                                ),
                            ));
                        }
                    }
                }
            }
        }

        let start_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let lock = Self {
            path,
            pid,
            pg_data: pg_data.to_path_buf(),
            start_ts,
            listen_addr: listen_addr.to_string(),
            port,
        };
        lock.write_status("starting")?;
        Ok(lock)
    }

    fn mark_ready(&self) -> io::Result<()> {
        self.write_status("ready")
    }

    fn write_status(&self, status: &str) -> io::Result<()> {
        let content = format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n",
            self.pid,
            self.pg_data.display(),
            self.start_ts,
            self.port,
            self.listen_addr,
            status
        );
        fs::write(&self.path, content)
    }
}

impl Drop for PostmasterPidFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
