//! PostgreSQL-style on-disk Linear Hashing index (`src/backend/access/hash/`).
//!
//! Built directly on top of [`BufferPoolManager`] and 8 KiB slotted [`Page`]s:
//! - **Block 0 (Metapage):** Stores `HASH_MAGIC`, `max_bucket`, `low_mask`,
//!   `high_mask`, `num_tuples`, `fill_factor`, and the `bucket -> BlockNumber`
//!   primary-bucket mapping table.
//! - **Bucket & Overflow Pages:** Standard 8 KiB slotted pages with a 16-byte
//!   [`HashPageOpaque`] trailer at `pd_special = BLCKSZ - 16` holding
//!   `prev_blkno`, `next_blkno` (overflow chain), `bucket`, `flags`, and
//!   `HASHO_PAGE_ID`.
//! - **Index Tuples:** Just like PostgreSQL's Hash Index, each index entry
//!   stores only the **32-bit hash code + heap `ItemPointer` (`ctid`)**
//!   (10 bytes total), never the full key—the caller rechecks the heap tuple on
//!   lookup to resolve 32-bit hash collisions.
//! - **Linear Hashing Splits:** When `num_tuples / (max_bucket + 1) >= fill_factor`,
//!   splits a single bucket (`old_bucket = new_bucket & low_mask`) into
//!   `old_bucket` and `new_bucket = max_bucket + 1` without rebuilding the
//!   entire index.

use buffer::{BufferError, BufferPoolManager, BufferTag};
use common::sync::{LWLock, LWLockTranche};
use disk_manager::{
    BlockNumber, ForkNumber, ItemPointer, Page, PageError, RelFileLocator, BLCKSZ, PAGE_HEADER_SIZE,
};
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};

/// PostgreSQL's `HASH_MAGIC` constant identifying a hash index metapage.
pub const HASH_MAGIC: u32 = 0x6440_6400;

/// PostgreSQL's `HASHO_PAGE_ID` constant stored in every hash page opaque trailer.
pub const HASHO_PAGE_ID: u16 = 0xFF80;

/// Page flag marking an overflow page (`LH_OVERFLOW_PAGE`).
pub const LH_OVERFLOW_PAGE: u16 = 0x0001;

/// Page flag marking a primary bucket page (`LH_BUCKET_PAGE`).
pub const LH_BUCKET_PAGE: u16 = 0x0002;

/// Page flag marking the metapage (`LH_META_PAGE`).
pub const LH_META_PAGE: u16 = 0x0004;

/// Sentinel block number meaning "no previous/next page in chain".
pub const INVALID_BLOCK: BlockNumber = u32::MAX;

/// Block number of the hash index metapage (`HASH_METAPAGE`).
pub const HASH_METAPAGE: BlockNumber = 0;

/// Byte size of [`HashPageOpaque`] stored at the end of each bucket/overflow page.
const HASH_OPAQUE_SIZE: usize = 16;

/// `pd_special` offset for bucket and overflow pages.
const HASH_PAGE_SPECIAL: usize = BLCKSZ - HASH_OPAQUE_SIZE;

/// Serialized size of a single hash index tuple: `hash_code (u32) + block (u32) + offset (u16)`.
const INDEX_TUPLE_SIZE: usize = 10;

/// Byte offset where the metapage header fields begin (right after `PageHeaderData`).
const META_HEADER_OFFSET: usize = PAGE_HEADER_SIZE;

/// Byte offset where the `bucket -> BlockNumber` table begins inside the metapage.
const META_BUCKETS_OFFSET: usize = META_HEADER_OFFSET + 32;

/// Maximum number of logical buckets addressable by the single metapage (`2034`).
pub const MAX_HASH_BUCKETS: usize = (BLCKSZ - META_BUCKETS_OFFSET) / 4;

/// Errors returned by [`HashIndex`] operations.
#[derive(Debug)]
pub enum HashIndexError {
    /// Underlying buffer pool / disk I/O error.
    Buffer(BufferError),
    /// Metapage magic or layout was invalid.
    CorruptMetapage,
    /// Index reached [`MAX_HASH_BUCKETS`].
    MaxBucketsReached,
}

impl fmt::Display for HashIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(err) => write!(f, "hash index buffer error: {err}"),
            Self::CorruptMetapage => write!(f, "corrupt hash index metapage"),
            Self::MaxBucketsReached => {
                write!(f, "hash index reached max buckets ({MAX_HASH_BUCKETS})")
            }
        }
    }
}

impl std::error::Error for HashIndexError {}

impl From<BufferError> for HashIndexError {
    fn from(err: BufferError) -> Self {
        Self::Buffer(err)
    }
}

/// 16-byte trailer stored in the special space of every hash bucket/overflow page
/// (`HashPageOpaqueData`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashPageOpaque {
    /// Previous page in the bucket/overflow chain (`INVALID_BLOCK` for primary bucket).
    pub prev_blkno: BlockNumber,
    /// Next overflow page in the chain (`INVALID_BLOCK` if tail).
    pub next_blkno: BlockNumber,
    /// Logical bucket number that owns this page.
    pub bucket: u32,
    /// `LH_BUCKET_PAGE` or `LH_OVERFLOW_PAGE`.
    pub flags: u16,
    /// Constant page identifier ([`HASHO_PAGE_ID`]).
    pub page_id: u16,
}

impl HashPageOpaque {
    fn encode(self) -> [u8; HASH_OPAQUE_SIZE] {
        let mut buf = [0u8; HASH_OPAQUE_SIZE];
        buf[0..4].copy_from_slice(&self.prev_blkno.to_le_bytes());
        buf[4..8].copy_from_slice(&self.next_blkno.to_le_bytes());
        buf[8..12].copy_from_slice(&self.bucket.to_le_bytes());
        buf[12..14].copy_from_slice(&self.flags.to_le_bytes());
        buf[14..16].copy_from_slice(&self.page_id.to_le_bytes());
        buf
    }

    fn decode(buf: &[u8]) -> Self {
        Self {
            prev_blkno: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            next_blkno: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            bucket: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            flags: u16::from_le_bytes(buf[12..14].try_into().unwrap()),
            page_id: u16::from_le_bytes(buf[14..16].try_into().unwrap()),
        }
    }
}

/// Decoded snapshot of the hash index metapage (Block 0).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashMetaData {
    /// Highest valid logical bucket number (`bucket_count = max_bucket + 1`).
    pub max_bucket: u32,
    /// Mask for lower half of the current doubling phase.
    pub low_mask: u32,
    /// Mask for full current doubling phase.
    pub high_mask: u32,
    /// Total live index tuples stored across all buckets.
    pub num_tuples: u64,
    /// Target average entries per bucket before triggering a bucket split.
    pub fill_factor: u32,
    /// Primary `BlockNumber` for each logical bucket `0..=max_bucket`.
    pub bucket_blocks: Vec<BlockNumber>,
}

/// On-disk Linear Hashing index backed by [`BufferPoolManager`].
///
/// Uses PostgreSQL's [`LWLock`] latching discipline:
/// - `meta_lock` (`LW_SHARED` for concurrent searches, `LW_EXCLUSIVE` for
///   bucket splits and metapage updates).
/// - Per-page `BufferContent` [`LWLock`]s via [`buffer::BufferBlocks`] with
///   overflow-chain lock coupling on scans.
pub struct HashIndex<'a> {
    bpm: &'a BufferPoolManager,
    locator: RelFileLocator,
    meta_lock: LWLock,
}

impl<'a> HashIndex<'a> {
    /// Initializes a new on-disk hash index at `locator` with block 0 as the
    /// metapage and blocks 1 and 2 as initial primary buckets 0 and 1.
    pub fn create(
        bpm: &'a BufferPoolManager,
        locator: RelFileLocator,
        fill_factor: u32,
    ) -> Result<Self, HashIndexError> {
        assert!(fill_factor > 0, "fill_factor must be > 0");

        let dm = bpm.disk_manager();
        if !dm.exists(locator, ForkNumber::Main) {
            dm.create_relation(locator, ForkNumber::Main)
                .map_err(BufferError::Io)?;
        }

        let meta = HashMetaData {
            max_bucket: 1,
            low_mask: 0,
            high_mask: 1,
            num_tuples: 0,
            fill_factor,
            bucket_blocks: vec![1, 2],
        };

        // Block 0: metapage.
        let meta_page = encode_metapage(&meta);
        let (_, meta_buf) = bpm.extend_relation(locator, ForkNumber::Main, meta_page, None)?;
        bpm.unpin_buffer(meta_buf, true)?;

        // Block 1 & Block 2: initial primary buckets 0 and 1.
        for bucket in 0..2u32 {
            let page = new_hash_page(bucket, LH_BUCKET_PAGE, INVALID_BLOCK);
            let (_, buf_id) = bpm.extend_relation(locator, ForkNumber::Main, page, None)?;
            bpm.unpin_buffer(buf_id, true)?;
        }

        Ok(Self {
            bpm,
            locator,
            meta_lock: LWLock::new(LWLockTranche::Custom("HashMeta")),
        })
    }

    /// Opens an existing hash index at `locator` (validates `HASH_MAGIC`).
    pub fn open(
        bpm: &'a BufferPoolManager,
        locator: RelFileLocator,
    ) -> Result<Self, HashIndexError> {
        let index = Self {
            bpm,
            locator,
            meta_lock: LWLock::new(LWLockTranche::Custom("HashMeta")),
        };
        let _ = index.read_meta()?;
        Ok(index)
    }

    /// Returns a reference to the hash index metapage/split [`LWLock`].
    pub fn meta_latch(&self) -> &LWLock {
        &self.meta_lock
    }

    /// Reads the current metapage metadata snapshot.
    pub fn read_meta(&self) -> Result<HashMetaData, HashIndexError> {
        let tag = BufferTag::new(self.locator, ForkNumber::Main, HASH_METAPAGE);
        let buf_id = self.bpm.read_buffer(tag)?;
        let res = {
            let guard = self.bpm.blocks().read(buf_id);
            decode_metapage(&guard)
        };
        self.bpm.unpin_buffer(buf_id, false)?;
        res
    }

    /// Inserts `(hash32(key), ctid)` into the index, extending an overflow page
    /// if the target bucket page is full and triggering a Linear Hash bucket
    /// split if the fill factor is exceeded.
    pub fn insert(&self, key: &[u8], ctid: ItemPointer) -> Result<(), HashIndexError> {
        let hash = hash_key_u32(key);
        let _meta_guard = self.meta_lock.acquire_exclusive();
        let mut meta = self.read_meta()?;
        let bucket = hash_to_bucket(hash, meta.max_bucket, meta.low_mask, meta.high_mask);
        let primary_blk = meta.bucket_blocks[bucket as usize];

        self.insert_into_bucket_chain(bucket, primary_blk, hash, ctid)?;

        meta.num_tuples += 1;
        let bucket_count = u64::from(meta.max_bucket) + 1;
        if meta.num_tuples / bucket_count >= u64::from(meta.fill_factor)
            && (meta.max_bucket as usize + 1) < MAX_HASH_BUCKETS
        {
            self.split_bucket(&mut meta)?;
        }

        self.write_meta(&meta)?;
        Ok(())
    }

    /// Searches the bucket chain for `key`, returning all candidate heap
    /// [`ItemPointer`]s whose stored 32-bit hash code matches `hash32(key)`.
    ///
    /// Acquires `meta_lock` in `LW_SHARED` mode and walks overflow chains with
    /// per-page `BufferContent` `LW_SHARED` lock coupling.
    pub fn search(&self, key: &[u8]) -> Result<Vec<ItemPointer>, HashIndexError> {
        let hash = hash_key_u32(key);
        let _meta_guard = self.meta_lock.acquire_shared();
        let meta = self.read_meta()?;
        let bucket = hash_to_bucket(hash, meta.max_bucket, meta.low_mask, meta.high_mask);
        let primary_blk = meta.bucket_blocks[bucket as usize];
        let mut results = Vec::new();

        if primary_blk == INVALID_BLOCK {
            return Ok(results);
        }

        let mut cur_buf = self.bpm.read_buffer(BufferTag::new(
            self.locator,
            ForkNumber::Main,
            primary_blk,
        ))?;
        let mut cur_guard = self.bpm.blocks().read(cur_buf);

        loop {
            for (_, bytes) in cur_guard.items() {
                if let Some((entry_hash, ctid)) = decode_index_tuple(bytes) {
                    if entry_hash == hash {
                        results.push(ctid);
                    }
                }
            }
            let next_blk = read_opaque(&cur_guard).next_blkno;
            if next_blk == INVALID_BLOCK {
                drop(cur_guard);
                self.bpm.unpin_buffer(cur_buf, false)?;
                break;
            }

            // Lock coupling along the overflow chain: acquire next page's
            // BufferContent LWLock before releasing the current page's latch.
            let next_buf = self.bpm.read_buffer(BufferTag::new(
                self.locator,
                ForkNumber::Main,
                next_blk,
            ))?;
            let next_guard = self.bpm.blocks().read(next_buf);
            drop(cur_guard);
            self.bpm.unpin_buffer(cur_buf, false)?;
            cur_buf = next_buf;
            cur_guard = next_guard;
        }

        Ok(results)
    }

    /// Deletes a specific `(key, ctid)` entry from its bucket chain.
    ///
    /// Returns `Ok(true)` if the entry was found and marked dead.
    pub fn delete(&self, key: &[u8], ctid: ItemPointer) -> Result<bool, HashIndexError> {
        let hash = hash_key_u32(key);
        let _meta_guard = self.meta_lock.acquire_exclusive();
        let mut meta = self.read_meta()?;
        let bucket = hash_to_bucket(hash, meta.max_bucket, meta.low_mask, meta.high_mask);
        let mut cur_blk = meta.bucket_blocks[bucket as usize];

        while cur_blk != INVALID_BLOCK {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;
            let (deleted, next_blk) = {
                let mut guard = self.bpm.blocks().write(buf_id);
                let mut found_off = None;
                for (off, bytes) in guard.items() {
                    if let Some((entry_hash, entry_ctid)) = decode_index_tuple(bytes) {
                        if entry_hash == hash && entry_ctid == ctid {
                            found_off = Some(off);
                            break;
                        }
                    }
                }
                if let Some(off) = found_off {
                    let _ = guard.delete_item(off);
                    guard.set_checksum();
                    (true, INVALID_BLOCK)
                } else {
                    (false, read_opaque(&guard).next_blkno)
                }
            };
            self.bpm.unpin_buffer(buf_id, deleted)?;

            if deleted {
                meta.num_tuples = meta.num_tuples.saturating_sub(1);
                self.write_meta(&meta)?;
                return Ok(true);
            }
            cur_blk = next_blk;
        }

        Ok(false)
    }

    fn insert_into_bucket_chain(
        &self,
        bucket: u32,
        primary_blk: BlockNumber,
        hash: u32,
        ctid: ItemPointer,
    ) -> Result<(), HashIndexError> {
        let tuple = encode_index_tuple(hash, ctid);
        let mut cur_blk = primary_blk;

        loop {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;

            let outcome = {
                let mut guard = self.bpm.blocks().write(buf_id);
                match guard.add_item(&tuple) {
                    Ok(_) => {
                        guard.set_checksum();
                        Ok(None)
                    }
                    Err(PageError::NotEnoughSpace { .. }) => {
                        let next = read_opaque(&guard).next_blkno;
                        Ok(Some(next))
                    }
                    Err(_) => Err(HashIndexError::CorruptMetapage),
                }
            };

            match outcome? {
                None => {
                    self.bpm.unpin_buffer(buf_id, true)?;
                    return Ok(());
                }
                Some(next_blk) if next_blk != INVALID_BLOCK => {
                    self.bpm.unpin_buffer(buf_id, false)?;
                    cur_blk = next_blk;
                }
                Some(_) => {
                    // End of overflow chain and page is full: allocate a new overflow page.
                    let mut ovfl = new_hash_page(bucket, LH_OVERFLOW_PAGE, cur_blk);
                    ovfl.add_item(&tuple)
                        .expect("fresh overflow page must fit 10-byte index tuple");
                    ovfl.set_checksum();

                    let (ovfl_tag, ovfl_buf) =
                        self.bpm
                            .extend_relation(self.locator, ForkNumber::Main, ovfl, None)?;
                    self.bpm.unpin_buffer(ovfl_buf, true)?;

                    {
                        let mut guard = self.bpm.blocks().write(buf_id);
                        let mut opaque = read_opaque(&guard);
                        opaque.next_blkno = ovfl_tag.block_num;
                        write_opaque(&mut guard, opaque);
                        guard.set_checksum();
                    }
                    self.bpm.unpin_buffer(buf_id, true)?;
                    return Ok(());
                }
            }
        }
    }

    /// Splits a single bucket (`old_bucket = new_bucket & low_mask`) into
    /// `old_bucket` and `new_bucket = max_bucket + 1`.
    fn split_bucket(&self, meta: &mut HashMetaData) -> Result<(), HashIndexError> {
        let new_bucket = meta.max_bucket + 1;
        if new_bucket as usize >= MAX_HASH_BUCKETS {
            return Err(HashIndexError::MaxBucketsReached);
        }

        if new_bucket > meta.high_mask {
            meta.low_mask = meta.high_mask;
            meta.high_mask = (meta.high_mask << 1) | 1;
        }

        let old_bucket = new_bucket & meta.low_mask;
        let old_primary = meta.bucket_blocks[old_bucket as usize];

        // 1. Collect all live tuples from `old_bucket`'s primary + overflow chain.
        let mut entries = Vec::new();
        let mut cur_blk = old_primary;
        while cur_blk != INVALID_BLOCK {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, cur_blk);
            let buf_id = self.bpm.read_buffer(tag)?;
            let next_blk = {
                let guard = self.bpm.blocks().read(buf_id);
                for (_, bytes) in guard.items() {
                    if let Some(pair) = decode_index_tuple(bytes) {
                        entries.push(pair);
                    }
                }
                read_opaque(&guard).next_blkno
            };
            self.bpm.unpin_buffer(buf_id, false)?;
            cur_blk = next_blk;
        }

        // 2. Allocate a fresh primary bucket page for `new_bucket`.
        let new_page = new_hash_page(new_bucket, LH_BUCKET_PAGE, INVALID_BLOCK);
        let (new_tag, new_buf) =
            self.bpm
                .extend_relation(self.locator, ForkNumber::Main, new_page, None)?;
        let new_primary = new_tag.block_num;
        self.bpm.unpin_buffer(new_buf, true)?;

        // 3. Reset `old_bucket`'s primary page cleanly.
        {
            let tag = BufferTag::new(self.locator, ForkNumber::Main, old_primary);
            let buf_id = self.bpm.read_buffer(tag)?;
            {
                let mut guard = self.bpm.blocks().write(buf_id);
                **guard = new_hash_page(old_bucket, LH_BUCKET_PAGE, INVALID_BLOCK);
            }
            self.bpm.unpin_buffer(buf_id, true)?;
        }

        // 4. Re-insert partitioned tuples into `old_bucket` or `new_bucket`.
        let high_mask = meta.high_mask;
        for (h, ctid) in entries {
            if (h & high_mask) == new_bucket {
                self.insert_into_bucket_chain(new_bucket, new_primary, h, ctid)?;
            } else {
                self.insert_into_bucket_chain(old_bucket, old_primary, h, ctid)?;
            }
        }

        meta.max_bucket = new_bucket;
        meta.bucket_blocks.push(new_primary);
        Ok(())
    }

    fn write_meta(&self, meta: &HashMetaData) -> Result<(), HashIndexError> {
        let tag = BufferTag::new(self.locator, ForkNumber::Main, HASH_METAPAGE);
        let buf_id = self.bpm.read_buffer(tag)?;
        {
            let mut guard = self.bpm.blocks().write(buf_id);
            **guard = encode_metapage(meta);
        }
        self.bpm.unpin_buffer(buf_id, true)?;
        Ok(())
    }
}

/// Maps a 32-bit hash code to an active logical bucket using PostgreSQL's
/// `_hash_hashkey2bucket` linear-hashing formula.
#[inline]
pub const fn hash_to_bucket(hash: u32, max_bucket: u32, low_mask: u32, high_mask: u32) -> u32 {
    let mut bucket = hash & high_mask;
    if bucket > max_bucket {
        bucket &= low_mask;
    }
    bucket
}

/// Computes a deterministic 32-bit hash code for an index key.
#[inline]
pub fn hash_key_u32(key: &[u8]) -> u32 {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    let h = hasher.finish();
    ((h >> 32) ^ (h & 0xFFFF_FFFF)) as u32
}

fn new_hash_page(bucket: u32, flags: u16, prev_blkno: BlockNumber) -> Page {
    let mut page = Page::new();
    let mut hdr = page.header();
    hdr.pd_upper = HASH_PAGE_SPECIAL as u16;
    hdr.pd_special = HASH_PAGE_SPECIAL as u16;
    page.set_header(hdr);

    write_opaque(
        &mut page,
        HashPageOpaque {
            prev_blkno,
            next_blkno: INVALID_BLOCK,
            bucket,
            flags,
            page_id: HASHO_PAGE_ID,
        },
    );
    page.set_checksum();
    page
}

fn read_opaque(page: &Page) -> HashPageOpaque {
    HashPageOpaque::decode(&page.as_bytes()[HASH_PAGE_SPECIAL..BLCKSZ])
}

fn write_opaque(page: &mut Page, opaque: HashPageOpaque) {
    let mut raw = *page.as_bytes();
    raw[HASH_PAGE_SPECIAL..BLCKSZ].copy_from_slice(&opaque.encode());
    *page = Page::from_bytes(raw);
}

fn encode_index_tuple(hash: u32, ctid: ItemPointer) -> [u8; INDEX_TUPLE_SIZE] {
    let mut buf = [0u8; INDEX_TUPLE_SIZE];
    buf[0..4].copy_from_slice(&hash.to_le_bytes());
    buf[4..8].copy_from_slice(&ctid.block.to_le_bytes());
    buf[8..10].copy_from_slice(&ctid.offset.to_le_bytes());
    buf
}

fn decode_index_tuple(bytes: &[u8]) -> Option<(u32, ItemPointer)> {
    if bytes.len() != INDEX_TUPLE_SIZE {
        return None;
    }
    let hash = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let block = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let offset = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
    Some((hash, ItemPointer { block, offset }))
}

fn encode_metapage(meta: &HashMetaData) -> Page {
    let mut raw = *Page::new().as_bytes();
    let off = META_HEADER_OFFSET;
    raw[off..off + 4].copy_from_slice(&HASH_MAGIC.to_le_bytes());
    raw[off + 4..off + 8].copy_from_slice(&meta.max_bucket.to_le_bytes());
    raw[off + 8..off + 12].copy_from_slice(&meta.low_mask.to_le_bytes());
    raw[off + 12..off + 16].copy_from_slice(&meta.high_mask.to_le_bytes());
    raw[off + 16..off + 24].copy_from_slice(&meta.num_tuples.to_le_bytes());
    raw[off + 24..off + 28].copy_from_slice(&meta.fill_factor.to_le_bytes());
    raw[off + 28..off + 32].copy_from_slice(&u32::from(LH_META_PAGE).to_le_bytes());

    for (i, &blk) in meta.bucket_blocks.iter().enumerate() {
        let pos = META_BUCKETS_OFFSET + i * 4;
        raw[pos..pos + 4].copy_from_slice(&blk.to_le_bytes());
    }

    let mut page = Page::from_bytes(raw);
    page.set_checksum();
    page
}

fn decode_metapage(page: &Page) -> Result<HashMetaData, HashIndexError> {
    let raw = page.as_bytes();
    let off = META_HEADER_OFFSET;
    let magic = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
    if magic != HASH_MAGIC {
        return Err(HashIndexError::CorruptMetapage);
    }

    let max_bucket = u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
    let bucket_count = max_bucket as usize + 1;
    if bucket_count > MAX_HASH_BUCKETS {
        return Err(HashIndexError::CorruptMetapage);
    }

    let low_mask = u32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap());
    let high_mask = u32::from_le_bytes(raw[off + 12..off + 16].try_into().unwrap());
    let num_tuples = u64::from_le_bytes(raw[off + 16..off + 24].try_into().unwrap());
    let fill_factor = u32::from_le_bytes(raw[off + 24..off + 28].try_into().unwrap());

    let mut bucket_blocks = Vec::with_capacity(bucket_count);
    for i in 0..bucket_count {
        let pos = META_BUCKETS_OFFSET + i * 4;
        bucket_blocks.push(u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
    }

    Ok(HashMetaData {
        max_bucket,
        low_mask,
        high_mask,
        num_tuples,
        fill_factor,
        bucket_blocks,
    })
}
