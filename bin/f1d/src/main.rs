//! `f1d` — PostgreSQL-style Process-per-Worker database server daemon.
//!
//! Launches a single-threaded `Postmaster` that allocates an anonymous `mmap`
//! shared memory segment (`SharedProcArray` + `SharedBufferPool`), writes
//! `$PGDATA/postmaster.pid`, and `fork()`s a dedicated OS backend worker
//! process for every incoming client TCP connection.
//!
//! ## Usage
//!
//! ```text
//! f1d [--pgdata <dir>] [--host <addr>] [--port <port>]
//!     [--max-connections <n>] [--shared-buffers <n>]
//! ```

use ipc::{
    Postmaster, PostmasterConfig, DEFAULT_MAX_CONNECTIONS, DEFAULT_PORT, DEFAULT_SHARED_BUFFERS,
};
use std::env;
use std::path::PathBuf;
use std::process;

fn main() {
    let config = match parse_args(env::args().skip(1)) {
        Ok(Some(cfg)) => cfg,
        Ok(None) => return,
        Err(msg) => {
            eprintln!("f1d: {msg}");
            print_usage();
            process::exit(2);
        }
    };

    let postmaster = Postmaster::new(config);
    if let Err(err) = postmaster.run() {
        eprintln!("f1d FATAL: {err}");
        process::exit(1);
    }
}

fn parse_args<I>(mut args: I) -> Result<Option<PostmasterConfig>, String>
where
    I: Iterator<Item = String>,
{
    let mut cfg = PostmasterConfig::new(PathBuf::from("pg_data"));

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "-D" | "--pgdata" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                cfg.pg_data = PathBuf::from(val);
            }
            "--host" => {
                cfg.listen_addr = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
            }
            "-p" | "--port" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                cfg.port = val
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port: {val}"))?;
            }
            "--max-connections" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                cfg.max_connections = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid max-connections: {val}"))?;
            }
            "--shared-buffers" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                cfg.shared_buffers = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid shared-buffers: {val}"))?;
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }

    Ok(Some(cfg))
}

fn print_usage() {
    eprintln!(
        "Usage: f1d [OPTIONS]\n\
         \n\
         Options:\n\
           -D, --pgdata <DIR>           Data directory (default: ./pg_data)\n\
               --host <ADDR>            Listen address (default: 127.0.0.1)\n\
           -p, --port <PORT>            Listen port (default: {DEFAULT_PORT}, 0 = ephemeral)\n\
               --max-connections <N>    Max worker processes (default: {DEFAULT_MAX_CONNECTIONS})\n\
               --shared-buffers <N>     Shared 8 KiB buffer frames (default: {DEFAULT_SHARED_BUFFERS})\n\
           -h, --help                   Show this help"
    );
}
