//! Minimal zero-dependency POSIX syscall bindings for PostgreSQL-style IPC.
//!
//! Covers anonymous shared memory (`mmap` / `munmap`), process creation and
//! reaping (`fork` / `waitpid` / `kill` / `_exit`), self-pipe semaphores and
//! signal wakeups (`pipe` / `read` / `write` / `close` / `poll` / `fcntl`),
//! and signal installation (`signal`).
//!
//! Supports macOS and Linux (64-bit POSIX).

use std::ffi::{c_int, c_void};
use std::io;
use std::ptr;

/// POSIX process identifier (`pid_t`).
pub type Pid = c_int;

/// `mmap` protection: pages may be read (`PROT_READ`).
pub const PROT_READ: c_int = 0x1;

/// `mmap` protection: pages may be written (`PROT_WRITE`).
pub const PROT_WRITE: c_int = 0x2;

/// `mmap` flag: updates are shared across `fork()`ed processes (`MAP_SHARED`).
pub const MAP_SHARED: c_int = 0x01;

/// `mmap` flag: anonymous mapping not backed by a file (`MAP_ANON` / `MAP_ANONYMOUS`).
#[cfg(target_os = "macos")]
pub const MAP_ANON: c_int = 0x1000;

/// `mmap` flag: anonymous mapping not backed by a file (`MAP_ANON` / `MAP_ANONYMOUS`).
#[cfg(target_os = "linux")]
pub const MAP_ANON: c_int = 0x0020;

/// Sentinel pointer returned by `mmap` on failure (`MAP_FAILED`).
pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

/// `waitpid` option: return immediately if no child has exited (`WNOHANG`).
pub const WNOHANG: c_int = 1;

/// `poll` event: data is available to read (`POLLIN`).
pub const POLLIN: i16 = 0x0001;

/// `fcntl` command: get file status flags (`F_GETFL`).
pub const F_GETFL: c_int = 3;

/// `fcntl` command: set file status flags (`F_SETFL`).
pub const F_SETFL: c_int = 4;

/// File status flag: non-blocking I/O (`O_NONBLOCK`).
#[cfg(target_os = "macos")]
pub const O_NONBLOCK: c_int = 0x0004;

/// File status flag: non-blocking I/O (`O_NONBLOCK`).
#[cfg(target_os = "linux")]
pub const O_NONBLOCK: c_int = 0x0800;

/// POSIX signal: interrupt from keyboard (`SIGINT`).
pub const SIGINT: c_int = 2;

/// POSIX signal: quit / immediate emergency termination (`SIGQUIT`).
pub const SIGQUIT: c_int = 3;

/// POSIX signal: unconditional kill (`SIGKILL`).
pub const SIGKILL: c_int = 9;

/// POSIX signal: broken pipe (`SIGPIPE`).
pub const SIGPIPE: c_int = 13;

/// POSIX signal: graceful termination (`SIGTERM`).
pub const SIGTERM: c_int = 15;

/// POSIX signal: child process stopped or terminated (`SIGCHLD`).
#[cfg(target_os = "macos")]
pub const SIGCHLD: c_int = 20;

/// POSIX signal: child process stopped or terminated (`SIGCHLD`).
#[cfg(target_os = "linux")]
pub const SIGCHLD: c_int = 17;

/// Signal disposition: default action (`SIG_DFL`).
pub const SIG_DFL: usize = 0;

/// Signal disposition: ignore signal (`SIG_IGN`).
pub const SIG_IGN: usize = 1;

/// POSIX `struct pollfd` for [`poll_fds`].
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct PollFd {
    /// File descriptor to monitor.
    pub fd: c_int,
    /// Requested event bitmask (e.g., [`POLLIN`]).
    pub events: i16,
    /// Returned event bitmask.
    pub revents: i16,
}

/// Outcome of calling [`fork_process`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForkResult {
    /// Returned in the parent (Postmaster) process with the child's OS PID.
    Parent {
        /// OS PID of the newly spawned child process.
        child_pid: Pid,
    },
    /// Returned in the newly spawned child (Backend) process.
    Child,
}

/// Decoded exit status of a reaped child process from [`waitpid_nohang`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitStatus {
    /// Child terminated normally via `exit(code)` / `_exit(code)`.
    Exited(c_int),
    /// Child was terminated abnormally by signal `sig` (e.g., `SIGKILL`, `SIGSEGV`).
    Signaled(c_int),
    /// Child stopped or changed state without terminating.
    Other(c_int),
}

impl WaitStatus {
    /// Decodes a raw POSIX `waitpid` status integer.
    pub const fn from_raw(raw: c_int) -> Self {
        let termsig = raw & 0x7f;
        if termsig == 0 {
            Self::Exited((raw >> 8) & 0xff)
        } else if termsig != 0x7f {
            Self::Signaled(termsig)
        } else {
            Self::Other(raw)
        }
    }

    /// Returns `true` if the child exited cleanly with status `0`.
    pub const fn is_clean_exit(self) -> bool {
        matches!(self, Self::Exited(0))
    }

    /// Returns `true` if the child died abnormally (killed by a signal or fatal crash).
    pub const fn is_crash(self) -> bool {
        matches!(self, Self::Signaled(_))
    }
}

extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn fork() -> Pid;
    fn waitpid(pid: Pid, status: *mut c_int, options: c_int) -> Pid;
    fn kill(pid: Pid, sig: c_int) -> c_int;
    fn getpid() -> Pid;
    fn getppid() -> Pid;
    fn _exit(status: c_int) -> !;
    fn pipe(fds: *mut c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn close(fd: c_int) -> c_int;
    fn poll(fds: *mut PollFd, nfds: u32, timeout: c_int) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn signal(sig: c_int, handler: usize) -> usize;
}

/// Allocates an anonymous shared memory mapping (`MAP_SHARED | MAP_ANON`) of
/// `len` bytes, zero-initialized by the OS kernel and shared across `fork()`.
pub fn mmap_anonymous_shared(len: usize) -> io::Result<*mut u8> {
    if len == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "mmap length must be non-zero",
        ));
    }
    // SAFETY: Requesting a fresh anonymous read/write shared mapping from the OS.
    let ptr = unsafe {
        mmap(
            ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_ANON,
            -1,
            0,
        )
    };
    if ptr == MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(ptr.cast::<u8>())
}

/// Unmaps a previously mapped shared memory region in the calling process.
///
/// # Safety
/// `ptr` and `len` must match a live mapping created by [`mmap_anonymous_shared`],
/// and no references into the mapping may remain alive after this call.
pub unsafe fn munmap_region(ptr: *mut u8, len: usize) -> io::Result<()> {
    // SAFETY: Caller guarantees `ptr..ptr+len` is a valid live mmap region.
    let rc = unsafe { munmap(ptr.cast::<c_void>(), len) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Forks the calling process (`fork(2)`), mirroring PostgreSQL's `fork_process()`.
///
/// # Safety
/// The caller must ensure the parent process is single-threaded (like
/// PostgreSQL's `Postmaster`) or that the child will only invoke async-signal-safe
/// operations before calling [`exit_process`].
pub unsafe fn fork_process() -> io::Result<ForkResult> {
    // SAFETY: Caller upholds POSIX `fork()` preconditions.
    let pid = unsafe { fork() };
    match pid.cmp(&0) {
        std::cmp::Ordering::Less => Err(io::Error::last_os_error()),
        std::cmp::Ordering::Equal => Ok(ForkResult::Child),
        std::cmp::Ordering::Greater => Ok(ForkResult::Parent { child_pid: pid }),
    }
}

/// Non-blocking child reap (`waitpid(-1, &status, WNOHANG)`).
///
/// Returns `Ok(Some((pid, status)))` if a child terminated, or `Ok(None)` if
/// no child has changed state yet (including when no children exist).
pub fn waitpid_nohang(target_pid: Pid) -> io::Result<Option<(Pid, WaitStatus)>> {
    let mut raw_status: c_int = 0;
    loop {
        // SAFETY: `raw_status` is a valid stack pointer for `waitpid`.
        let pid = unsafe { waitpid(target_pid, &raw mut raw_status, WNOHANG) };
        if pid > 0 {
            return Ok(Some((pid, WaitStatus::from_raw(raw_status))));
        }
        if pid == 0 {
            return Ok(None);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        // ECHILD (10 on macOS and Linux) means there are currently no child processes.
        if err.raw_os_error() == Some(10) {
            return Ok(None);
        }
        return Err(err);
    }
}

/// Blocking wait for a specific child process (`waitpid(pid, &status, 0)`).
pub fn waitpid_blocking(target_pid: Pid) -> io::Result<(Pid, WaitStatus)> {
    let mut raw_status: c_int = 0;
    loop {
        // SAFETY: `raw_status` is a valid stack pointer for `waitpid`.
        let pid = unsafe { waitpid(target_pid, &raw mut raw_status, 0) };
        if pid > 0 {
            return Ok((pid, WaitStatus::from_raw(raw_status)));
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

/// Sends POSIX signal `sig` to `pid` (`kill(2)`).
pub fn send_signal(pid: Pid, sig: c_int) -> io::Result<()> {
    // SAFETY: Standard POSIX `kill` syscall.
    let rc = unsafe { kill(pid, sig) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Returns `true` if a process with `pid` currently exists (`kill(pid, 0)`).
pub fn process_exists(pid: Pid) -> bool {
    if pid <= 0 {
        return false;
    }
    // SAFETY: Signal `0` performs existence check without delivering a signal.
    let rc = unsafe { kill(pid, 0) };
    if rc == 0 {
        return true;
    }
    // EPERM (1) means the process exists even if owned by another user.
    io::Error::last_os_error().raw_os_error() == Some(1)
}

/// Returns the calling process's OS PID (`getpid(2)`).
pub fn current_pid() -> Pid {
    // SAFETY: `getpid` is always safe and cannot fail.
    unsafe { getpid() }
}

/// Returns the calling process's parent OS PID (`getppid(2)`).
pub fn parent_pid() -> Pid {
    // SAFETY: `getppid` is always safe and cannot fail.
    unsafe { getppid() }
}

/// Immediately terminates the calling process without running Rust destructors
/// or flushing parent stdio buffers (`_exit(2)`).
pub fn exit_process(code: c_int) -> ! {
    // SAFETY: `_exit` terminates the calling OS process cleanly.
    unsafe { _exit(code) }
}

/// Creates a POSIX pipe, returning `(read_fd, write_fd)`.
pub fn create_pipe() -> io::Result<(c_int, c_int)> {
    let mut fds = [0 as c_int; 2];
    // SAFETY: `fds` points to a 2-element `c_int` array.
    let rc = unsafe { pipe(fds.as_mut_ptr()) };
    if rc == 0 {
        Ok((fds[0], fds[1]))
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Sets `O_NONBLOCK` on file descriptor `fd`.
pub fn set_nonblocking(fd: c_int) -> io::Result<()> {
    // SAFETY: Standard `fcntl(fd, F_GETFL)` / `F_SETFL` calls.
    let flags = unsafe { fcntl(fd, F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: Standard `fcntl(fd, F_SETFL, ...)` call with valid flags.
    let rc = unsafe { fcntl(fd, F_SETFL, flags | O_NONBLOCK) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Reads up to `buf.len()` bytes from raw file descriptor `fd`, retrying `EINTR`.
pub fn read_fd(fd: c_int, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        // SAFETY: `buf` is a valid mutable slice of length `buf.len()`.
        let n = unsafe { read(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
        if n >= 0 {
            return Ok(n.cast_unsigned());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

/// Writes up to `buf.len()` bytes to raw file descriptor `fd`, retrying `EINTR`.
pub fn write_fd(fd: c_int, buf: &[u8]) -> io::Result<usize> {
    loop {
        // SAFETY: `buf` is a valid immutable slice of length `buf.len()`.
        let n = unsafe { write(fd, buf.as_ptr().cast::<c_void>(), buf.len()) };
        if n >= 0 {
            return Ok(n.cast_unsigned());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

/// Writes 1 byte without retrying `EAGAIN` (safe to call from signal handlers).
pub fn write_byte_nonblocking(fd: c_int, byte: u8) {
    let buf = [byte];
    // SAFETY: `write(2)` is POSIX async-signal-safe; `buf` is a valid 1-byte buffer.
    let _ = unsafe { write(fd, buf.as_ptr().cast::<c_void>(), 1) };
}

/// Closes a raw file descriptor (`close(2)`).
pub fn close_fd(fd: c_int) -> io::Result<()> {
    // SAFETY: Standard POSIX `close` syscall.
    let rc = unsafe { close(fd) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Polls `fds` for I/O readiness up to `timeout_ms` milliseconds (`-1` = block
/// indefinitely, `0` = non-blocking check), retrying `EINTR`.
pub fn poll_fds(fds: &mut [PollFd], timeout_ms: c_int) -> io::Result<usize> {
    let nfds = u32::try_from(fds.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "too many poll file descriptors",
        )
    })?;
    // SAFETY: `fds` is a valid contiguous slice of `PollFd`.
    let rc = unsafe { poll(fds.as_mut_ptr(), nfds, timeout_ms) };
    if rc >= 0 {
        return Ok(rc.cast_unsigned() as usize);
    }
    let err = io::Error::last_os_error();
    if err.kind() == io::ErrorKind::Interrupted {
        return Ok(0);
    }
    Err(err)
}

/// Installs a C signal handler function for `sig`.
pub fn install_signal_handler(sig: c_int, handler: extern "C" fn(c_int)) -> io::Result<()> {
    // SAFETY: `handler` is a valid `extern "C" fn(c_int)` pointer.
    let prev = unsafe { signal(sig, handler as usize) };
    if prev == usize::MAX {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Resets signal `sig` to its default OS disposition (`SIG_DFL`).
pub fn reset_signal_default(sig: c_int) -> io::Result<()> {
    // SAFETY: `SIG_DFL` is a standard POSIX signal disposition constant.
    let prev = unsafe { signal(sig, SIG_DFL) };
    if prev == usize::MAX {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Ignores signal `sig` (`SIG_IGN`), e.g. `SIGPIPE`.
pub fn ignore_signal(sig: c_int) -> io::Result<()> {
    // SAFETY: `SIG_IGN` is a standard POSIX signal disposition constant.
    let prev = unsafe { signal(sig, SIG_IGN) };
    if prev == usize::MAX {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
