//! PostgreSQL-style Logical Tape Set (`src/backend/utils/sort/logtape.c`).
//!
//! Spills sorted runs to temporary files on disk when a [`crate::sort::Tuplesort`]
//! exceeds `work_mem`, and streams tuples back sequentially via buffered
//! [`TapeReader`]s during the external K-way merge phase. All temporary run
//! files are automatically removed when [`LogicalTapeSet`] is dropped.

use crate::sort::tuplesort::SortTuple;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Buffered sequential reader over a single spilled sorted run on disk.
pub struct TapeReader {
    reader: BufReader<File>,
}

impl TapeReader {
    /// Reads the next [`SortTuple`] from the tape, returning `Ok(None)` at EOF.
    pub fn next_tuple(&mut self) -> io::Result<Option<SortTuple>> {
        let mut header = [0u8; 17];
        match self.reader.read_exact(&mut header) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }

        let datum1 = u64::from_le_bytes(header[0..8].try_into().unwrap());
        let is_null = header[8] != 0;
        let key_len = u32::from_le_bytes(header[9..13].try_into().unwrap()) as usize;
        let payload_len = u32::from_le_bytes(header[13..17].try_into().unwrap()) as usize;

        let mut key = vec![0u8; key_len];
        self.reader.read_exact(&mut key)?;

        let mut payload = vec![0u8; payload_len];
        self.reader.read_exact(&mut payload)?;

        Ok(Some(SortTuple {
            datum1,
            is_null,
            key,
            payload,
        }))
    }
}

/// Manages temporary sorted run files on disk for external merge sorting.
pub struct LogicalTapeSet {
    temp_dir: PathBuf,
    run_paths: Vec<PathBuf>,
    bytes_written: u64,
}

impl LogicalTapeSet {
    /// Creates a new logical tape set rooted at `temp_dir`.
    pub fn new(temp_dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = temp_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            temp_dir: dir,
            run_paths: Vec::new(),
            bytes_written: 0,
        })
    }

    /// Writes a sorted slice of [`SortTuple`]s as a new temporary run file on
    /// disk, returning its 0-based run ID.
    pub fn write_run(&mut self, tuples: &[SortTuple]) -> io::Result<usize> {
        let run_id = self.run_paths.len();
        let path = self.temp_dir.join(format!("pg_sort_run_{run_id:06}.tape"));
        let file = File::create(&path)?;
        let mut writer = BufWriter::new(file);

        let mut written = 0u64;
        for tup in tuples {
            let mut header = [0u8; 17];
            header[0..8].copy_from_slice(&tup.datum1.to_le_bytes());
            header[8] = u8::from(tup.is_null);
            header[9..13].copy_from_slice(&(tup.key.len() as u32).to_le_bytes());
            header[13..17].copy_from_slice(&(tup.payload.len() as u32).to_le_bytes());

            writer.write_all(&header)?;
            writer.write_all(&tup.key)?;
            writer.write_all(&tup.payload)?;

            written += 17 + tup.key.len() as u64 + tup.payload.len() as u64;
        }
        writer.flush()?;

        self.bytes_written += written;
        self.run_paths.push(path);
        Ok(run_id)
    }

    /// Opens a streaming [`TapeReader`] for `run_id`.
    pub fn open_run(&self, run_id: usize) -> io::Result<TapeReader> {
        let file = File::open(&self.run_paths[run_id])?;
        Ok(TapeReader {
            reader: BufReader::new(file),
        })
    }

    /// Returns the number of spilled runs currently stored on disk.
    pub fn num_runs(&self) -> usize {
        self.run_paths.len()
    }

    /// Returns total bytes written across all spilled runs.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }
}

impl Drop for LogicalTapeSet {
    fn drop(&mut self) {
        for path in &self.run_paths {
            let _ = fs::remove_file(path);
        }
    }
}
