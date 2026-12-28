//! PostgreSQL Magnetic Disk Manager (`md.c`) implementation in Rust.
//!
//! Translates logical `(RelFileLocator, ForkNumber, BlockNumber)` addresses
//! into segmented OS files under `$PG_DATA`, caches open file descriptors, and
//! reads/writes 8 KiB [`Page`]s containing tuples.
//!
//! Mapping formula:
//! - `segment_number = block_number / relseg_size`
//! - `segment_block  = block_number % relseg_size`
//! - `byte_offset    = segment_block * BLCKSZ`

use crate::fsm::{
    fsm_space_avail_to_cat, fsm_space_needed_to_cat, get_page_with_free_space,
    record_page_with_free_space,
};
use crate::page::{ItemPointer, Page, PageError, BLCKSZ, ITEM_ID_SIZE, MAX_TUPLE_SIZE};
use crate::relfile::{BlockNumber, ForkNumber, RelFileLocator, SegmentNumber};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Default PostgreSQL segment size: 1 GiB / 8 KiB = 131,072 blocks per file.
pub const DEFAULT_RELSEG_SIZE: u32 = 131_072;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SegmentKey {
    locator: RelFileLocator,
    fork: ForkNumber,
    segment: SegmentNumber,
}

/// Manages segmented relation files under a `$PG_DATA` directory.
pub struct DiskManager {
    pg_data: PathBuf,
    relseg_size: u32,
    open_files: Mutex<HashMap<SegmentKey, File>>,
}

impl DiskManager {
    /// Creates a `DiskManager` rooted at `pg_data` with PostgreSQL's default
    /// 1 GiB segment size (`131,072` blocks of 8 KiB).
    pub fn new(pg_data: impl Into<PathBuf>) -> Self {
        Self::with_relseg_size(pg_data, DEFAULT_RELSEG_SIZE)
    }

    /// Creates a `DiskManager` with a custom number of blocks per segment file.
    ///
    /// Useful for testing and demonstrating segment rollover (e.g. `6783`, `6783.1`).
    pub fn with_relseg_size(pg_data: impl Into<PathBuf>, relseg_size: u32) -> Self {
        assert!(relseg_size > 0, "relseg_size must be greater than zero");
        Self {
            pg_data: pg_data.into(),
            relseg_size,
            open_files: Mutex::new(HashMap::new()),
        }
    }

    /// Returns the `$PG_DATA` root directory path.
    pub fn pg_data(&self) -> &Path {
        &self.pg_data
    }

    /// Returns the configured maximum number of blocks per segment file.
    pub fn relseg_size(&self) -> u32 {
        self.relseg_size
    }

    /// Creates the standard top-level `$PG_DATA` directories (`base`, `global`, `pg_tblspc`).
    pub fn init_layout(&self) -> io::Result<()> {
        fs::create_dir_all(self.pg_data.join("base"))?;
        fs::create_dir_all(self.pg_data.join("global"))?;
        fs::create_dir_all(self.pg_data.join("pg_tblspc"))?;
        Ok(())
    }

    /// Maps a logical `BlockNumber` to `(SegmentNumber, block_within_segment)`.
    pub fn split_block(&self, block_num: BlockNumber) -> (SegmentNumber, BlockNumber) {
        (block_num / self.relseg_size, block_num % self.relseg_size)
    }

    /// Creates segment 0 for a relation fork (mirrors `mdcreate`).
    pub fn create_relation(&self, locator: RelFileLocator, fork: ForkNumber) -> io::Result<()> {
        let dir = locator.parent_dir(&self.pg_data);
        fs::create_dir_all(&dir)?;

        let path = locator.segment_path(&self.pg_data, fork, 0);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        let key = SegmentKey {
            locator,
            fork,
            segment: 0,
        };
        self.open_files
            .lock()
            .expect("DiskManager fd cache poisoned")
            .insert(key, file);
        Ok(())
    }

    /// Returns `true` if segment 0 of the relation fork exists on disk (mirrors `mdexists`).
    pub fn exists(&self, locator: RelFileLocator, fork: ForkNumber) -> bool {
        locator.segment_path(&self.pg_data, fork, 0).exists()
    }

    /// Returns the total number of 8 KiB blocks across all segments (mirrors `mdnblocks`).
    pub fn nblocks(&self, locator: RelFileLocator, fork: ForkNumber) -> io::Result<u32> {
        let mut total_blocks: u32 = 0;
        let mut seg: SegmentNumber = 0;

        loop {
            let path = locator.segment_path(&self.pg_data, fork, seg);
            if !path.exists() {
                break;
            }
            let len = fs::metadata(&path)?.len();
            let seg_blocks = (len / BLCKSZ as u64) as u32;
            total_blocks += seg_blocks;

            if seg_blocks < self.relseg_size {
                break;
            }
            seg += 1;
        }

        Ok(total_blocks)
    }

    /// Reads an 8 KiB page at `block_num` (mirrors `mdread`).
    pub fn read_page(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
        block_num: BlockNumber,
    ) -> io::Result<Page> {
        let (seg, seg_block) = self.split_block(block_num);
        let byte_offset = seg_block as u64 * BLCKSZ as u64;

        let mut cache = self
            .open_files
            .lock()
            .expect("DiskManager fd cache poisoned");
        let file = self.open_segment_in_cache(&mut cache, locator, fork, seg, false)?;

        let mut buf = [0u8; BLCKSZ];
        file.seek(SeekFrom::Start(byte_offset))?;
        file.read_exact(&mut buf)?;
        Ok(Page::from_bytes(buf))
    }

    /// Writes an 8 KiB page at `block_num` (mirrors `mdwrite`).
    pub fn write_page(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
        block_num: BlockNumber,
        page: &Page,
    ) -> io::Result<()> {
        let (seg, seg_block) = self.split_block(block_num);
        let byte_offset = seg_block as u64 * BLCKSZ as u64;

        let mut cache = self
            .open_files
            .lock()
            .expect("DiskManager fd cache poisoned");
        let file = self.open_segment_in_cache(&mut cache, locator, fork, seg, true)?;

        file.seek(SeekFrom::Start(byte_offset))?;
        file.write_all(page.as_bytes())?;
        Ok(())
    }

    /// Extends a relation fork by writing a new page at `block_num` (mirrors `mdextend`).
    ///
    /// Automatically creates the next segment file (`.1`, `.2`, ...) when
    /// `block_num` crosses a `relseg_size` boundary.
    pub fn extend_page(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
        block_num: BlockNumber,
        page: &Page,
    ) -> io::Result<()> {
        let expected = self.nblocks(locator, fork)?;
        if block_num != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("mdextend expected block {expected} (current nblocks), got {block_num}"),
            ));
        }
        self.write_page(locator, fork, block_num, page)
    }

    /// Inserts a tuple into the relation fork, consulting and updating the Free
    /// Space Map (`_fsm`) for `ForkNumber::Main` before extending a new page.
    /// Returns the tuple's physical `ItemPointer`.
    pub fn insert_tuple(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
        tuple: &[u8],
    ) -> io::Result<ItemPointer> {
        if tuple.len() > MAX_TUPLE_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                PageError::TupleTooLarge(tuple.len()),
            ));
        }

        if !self.exists(locator, fork) {
            self.create_relation(locator, fork)?;
        }

        let num_blocks = self.nblocks(locator, fork)?;

        if fork == ForkNumber::Main {
            return self.insert_tuple_with_fsm(locator, tuple, num_blocks);
        }

        if num_blocks > 0 {
            let last_block = num_blocks - 1;
            let mut page = self.read_page(locator, fork, last_block)?;
            match page.add_item(tuple) {
                Ok(offset) => {
                    page.set_checksum();
                    self.write_page(locator, fork, last_block, &page)?;
                    return Ok(ItemPointer {
                        block: last_block,
                        offset,
                    });
                }
                Err(PageError::NotEnoughSpace { .. }) => {
                    // Fall through to allocate a new page.
                }
                Err(err) => {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, err));
                }
            }
        }

        let mut new_page = Page::new();
        let offset = new_page
            .add_item(tuple)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
        new_page.set_checksum();
        self.extend_page(locator, fork, num_blocks, &new_page)?;

        Ok(ItemPointer {
            block: num_blocks,
            offset,
        })
    }

    fn insert_tuple_with_fsm(
        &self,
        locator: RelFileLocator,
        tuple: &[u8],
        num_blocks: u32,
    ) -> io::Result<ItemPointer> {
        let needed = tuple.len() + ITEM_ID_SIZE;
        let needed_cat = fsm_space_needed_to_cat(needed);

        // 1. Consult `_fsm` for an existing page with enough room.
        //    If the FSM entry is stale, correct it and retry.
        while let Some(target_block) = get_page_with_free_space(self, locator, needed)? {
            if target_block >= num_blocks {
                record_page_with_free_space(self, locator, target_block, 0)?;
                continue;
            }

            let mut page = self.read_page(locator, ForkNumber::Main, target_block)?;
            match page.add_item(tuple) {
                Ok(offset) => {
                    page.set_checksum();
                    self.write_page(locator, ForkNumber::Main, target_block, &page)?;
                    record_page_with_free_space(self, locator, target_block, page.free_space())?;
                    return Ok(ItemPointer {
                        block: target_block,
                        offset,
                    });
                }
                Err(PageError::NotEnoughSpace { .. }) => {
                    let actual_free = page.free_space();
                    record_page_with_free_space(self, locator, target_block, actual_free)?;
                    // Guard against the 8-byte edge (8161..=8168) where both
                    // avail and needed quantize to category 255.
                    if fsm_space_avail_to_cat(actual_free) >= needed_cat {
                        break;
                    }
                }
                Err(err) => {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, err));
                }
            }
        }

        // 2. Fallback for relations with pre-existing blocks written directly
        //    via `extend_page` before `_fsm` was initialized.
        if num_blocks > 0 && !self.exists(locator, ForkNumber::Fsm) {
            let last_block = num_blocks - 1;
            let mut page = self.read_page(locator, ForkNumber::Main, last_block)?;
            match page.add_item(tuple) {
                Ok(offset) => {
                    page.set_checksum();
                    self.write_page(locator, ForkNumber::Main, last_block, &page)?;
                    record_page_with_free_space(self, locator, last_block, page.free_space())?;
                    return Ok(ItemPointer {
                        block: last_block,
                        offset,
                    });
                }
                Err(PageError::NotEnoughSpace { .. }) => {
                    record_page_with_free_space(self, locator, last_block, page.free_space())?;
                }
                Err(err) => {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, err));
                }
            }
        }

        // 3. No existing page can hold the tuple: extend by one new page and
        //    record its remaining free space in `_fsm`.
        let mut new_page = Page::new();
        let offset = new_page
            .add_item(tuple)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
        new_page.set_checksum();
        self.extend_page(locator, ForkNumber::Main, num_blocks, &new_page)?;
        record_page_with_free_space(self, locator, num_blocks, new_page.free_space())?;

        Ok(ItemPointer {
            block: num_blocks,
            offset,
        })
    }

    /// Fetches a tuple by its physical `ItemPointer` (`ctid`).
    pub fn read_tuple(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
        ctid: ItemPointer,
    ) -> io::Result<Option<Vec<u8>>> {
        let page = self.read_page(locator, fork, ctid.block)?;
        Ok(page.get_item(ctid.offset).map(<[u8]>::to_vec))
    }

    /// Fsyncs all existing segments of a relation fork to durable storage (mirrors `mdsync`).
    pub fn sync(&self, locator: RelFileLocator, fork: ForkNumber) -> io::Result<()> {
        let mut cache = self
            .open_files
            .lock()
            .expect("DiskManager fd cache poisoned");
        for seg in 0.. {
            let path = locator.segment_path(&self.pg_data, fork, seg);
            if !path.exists() {
                break;
            }
            let file = self.open_segment_in_cache(&mut cache, locator, fork, seg, false)?;
            file.sync_all()?;
        }
        Ok(())
    }

    /// Closes cached descriptors and deletes all segment files for a relation fork (mirrors `mdunlink`).
    pub fn unlink(&self, locator: RelFileLocator, fork: ForkNumber) -> io::Result<()> {
        self.open_files
            .lock()
            .expect("DiskManager fd cache poisoned")
            .retain(|k, _| !(k.locator == locator && k.fork == fork));

        for seg in 0.. {
            let path = locator.segment_path(&self.pg_data, fork, seg);
            if !path.exists() {
                break;
            }
            fs::remove_file(path)?;
        }
        Ok(())
    }

    /// Lists all existing segment file paths on disk for a relation fork.
    pub fn segment_paths(
        &self,
        locator: RelFileLocator,
        fork: ForkNumber,
    ) -> io::Result<Vec<PathBuf>> {
        let mut paths = Vec::new();
        for seg in 0.. {
            let path = locator.segment_path(&self.pg_data, fork, seg);
            if !path.exists() {
                break;
            }
            paths.push(path);
        }
        Ok(paths)
    }

    /// Number of currently cached open segment file descriptors.
    pub fn open_fd_count(&self) -> usize {
        self.open_files
            .lock()
            .expect("DiskManager fd cache poisoned")
            .len()
    }

    fn open_segment_in_cache<'a>(
        &self,
        cache: &'a mut HashMap<SegmentKey, File>,
        locator: RelFileLocator,
        fork: ForkNumber,
        segment: SegmentNumber,
        create: bool,
    ) -> io::Result<&'a mut File> {
        let key = SegmentKey {
            locator,
            fork,
            segment,
        };

        if let std::collections::hash_map::Entry::Vacant(e) = cache.entry(key) {
            if create {
                fs::create_dir_all(locator.parent_dir(&self.pg_data))?;
            }
            let path = locator.segment_path(&self.pg_data, fork, segment);
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(create)
                .open(path)?;
            e.insert(file);
        }

        Ok(cache.get_mut(&key).expect("segment fd must be cached"))
    }
}
