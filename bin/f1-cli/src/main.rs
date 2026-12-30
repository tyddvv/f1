//! `f1-cli` — interactive command-line client for `f1d` (like `psql`).
//!
//! Connects over TCP to a running `f1d` Postmaster; the Postmaster `fork()`s
//! a dedicated OS backend worker process for this client session.
//!
//! ## Usage
//!
//! ```text
//! f1-cli [--host <addr>] [--port <port>] [-c <command>]
//! ```

use std::env;
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpStream;
use std::process;

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 5432;

struct CliOptions {
    host: String,
    port: u16,
    command: Option<String>,
}

fn main() {
    let opts = match parse_args(env::args().skip(1)) {
        Ok(Some(o)) => o,
        Ok(None) => return,
        Err(msg) => {
            eprintln!("f1-cli: {msg}");
            print_usage();
            process::exit(2);
        }
    };

    if let Err(err) = run_client(&opts) {
        eprintln!("f1-cli error: {err}");
        process::exit(1);
    }
}

fn run_client(opts: &CliOptions) -> io::Result<()> {
    let addr = format!("{}:{}", opts.host, opts.port);
    let mut stream = TcpStream::connect(&addr)?;
    let read_stream = stream.try_clone()?;
    let mut reader = BufReader::new(read_stream);

    if let Some(cmd) = &opts.command {
        send_and_print(&mut stream, &mut reader, cmd)?;
        return Ok(());
    }

    println!("Connected to f1d at {addr}. Type HELP for commands, QUIT or \\q to exit.");
    let stdin = io::stdin();
    let mut input = String::new();

    loop {
        print!("f1> ");
        io::stdout().flush()?;
        input.clear();
        if stdin.read_line(&mut input)? == 0 {
            break;
        }
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        let should_quit = send_and_print(&mut stream, &mut reader, trimmed)?;
        if should_quit {
            break;
        }
    }

    Ok(())
}

fn send_and_print(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    cmd: &str,
) -> io::Result<bool> {
    writeln!(stream, "{cmd}")?;
    stream.flush()?;

    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            eprintln!("(server closed connection)");
            return Ok(true);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        println!("{trimmed}");

        if trimmed.starts_with("OK ") || trimmed == "OK" || trimmed.starts_with("ERR ") {
            let is_quit = cmd.eq_ignore_ascii_case("QUIT")
                || cmd.eq_ignore_ascii_case("EXIT")
                || cmd.eq_ignore_ascii_case("\\q");
            return Ok(is_quit);
        }
    }
}

fn parse_args<I>(mut args: I) -> Result<Option<CliOptions>, String>
where
    I: Iterator<Item = String>,
{
    let mut opts = CliOptions {
        host: DEFAULT_HOST.to_string(),
        port: DEFAULT_PORT,
        command: None,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--host" => {
                opts.host = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
            }
            "-p" | "--port" => {
                let val = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                opts.port = val
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port: {val}"))?;
            }
            "-c" | "--command" => {
                opts.command = Some(
                    args.next()
                        .ok_or_else(|| format!("missing value for {arg}"))?,
                );
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }

    Ok(Some(opts))
}

fn print_usage() {
    eprintln!(
        "Usage: f1-cli [OPTIONS]\n\
         \n\
         Options:\n\
               --host <ADDR>      Server address (default: {DEFAULT_HOST})\n\
           -p, --port <PORT>      Server port (default: {DEFAULT_PORT})\n\
           -c, --command <CMD>    Run a single command and exit\n\
           -h, --help             Show this help"
    );
}
