# Storage

PostgreSQL-inspired disk manager (`md.c`), relation file layout, and 8 KiB slotted pages.

## `$PGDATA` Directory Layout

```text
$PGDATA/
├── PG_VERSION              # Major Postgres version (e.g., 16)
├── postgresql.conf         # Main config
├── pg_hba.conf             # Client auth config
│
├── base/                   # Default tablespace: one folder per DATABASE
│   ├── 1/                  # template1 (OID = 1)
│   ├── 4/                  # template0 (OID = 4)
│   ├── 5/                  # postgres  (OID = 5)
│   └── 16384/              # Your custom database (OID = 16384)
│       ├── 16389           # Table or index data (relfilenode = 16389, segment 0)
│       ├── 16389.1         # Segment 1 (created when file exceeds 1 GB)
│       ├── 16389.2         # Segment 2 (2–3 GB), etc.
│       ├── 16389_fsm       # Free Space Map fork
│       ├── 16389_vm        # Visibility Map fork
│       ├── 16389_init      # Init fork (unlogged tables only)
│       ├── PG_VERSION
│       ├── pg_filenode.map # Maps shared/nailed system catalogs to relfilenodes
│       └── pg_internal.init
│
├── global/                 # Cluster-wide system tables (shared by ALL databases)
│   ├── pg_control          # Cluster state, checkpoint & WAL metadata
│   ├── 1262                # e.g., pg_database
│   └── 1260                # e.g., pg_authid (roles/users)
│
├── pg_tblspc/              # Symlinks to custom user-created tablespaces
│   └── 16400 -> /mnt/ssd/ts
│       └── PG_16_202307071/
│           └── 16384/      # Database OID
│               └── 16405   # Table relfilenode
│
├── pg_wal/                 # Write-Ahead Log (WAL) segments (default 16 MB each)
├── pg_xact/                # Transaction commit/abort status (CLOG)
├── pg_multixact/           # Multi-transaction lock info
├── pg_subtrans/            # Subtransaction status
├── pg_stat/                # Runtime statistics
└── pg_logical/             # Logical replication state
```

## How `DiskManager` Works

`DiskManager` (`src/disk_manager.rs`) maps logical `(RelFileLocator, ForkNumber, BlockNumber)` addresses onto 1 GiB segmented OS files, caches open file descriptors, and coordinates Free Space Map (`_fsm`) lookups when inserting tuples.

### 1. Logical Block → Segment File & Byte Offset (`read_page` / `write_page`)

```text
  Caller: read_page(locator, fork, block_num)
                 │
                 ▼
  ┌──────────────────────────────────────────────────────┐
  │ split_block(block_num)    (relseg_size = 131,072)    │
  │                                                      │
  │   segment     = block_num / relseg_size              │
  │   seg_block   = block_num % relseg_size              │
  │   byte_offset = seg_block * 8192 (BLCKSZ)            │
  └──────────────────────────┬───────────────────────────┘
                             │
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │ FD Cache: Mutex<HashMap<SegmentKey, File>>           │
  │   Key = (RelFileLocator, ForkNumber, segment)        │
  │                                                      │
  │   HIT  ──► reuse cached File handle                  │
  │   MISS ──► open "$PGDATA/.../<rel>[_<fork>][.<seg>]" │
  │            and insert into cache                     │
  └──────────────────────────┬───────────────────────────┘
                             │
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │ OS File I/O                                          │
  │   file.seek(Start(byte_offset))                      │
  │   file.read_exact(8 KiB)  /  file.write_all(8 KiB)   │
  └──────────────────────────────────────────────────────┘
```

### 2. Segment Rollover (`extend_page`)

When a relation grows past `relseg_size` blocks (1 GiB by default), `DiskManager` transparently rolls over to `.1`, `.2`, etc.:

```text
  Logical Blocks:  [ 0 .. N-1 ]        [ N .. 2N-1 ]       [ 2N .. 3N-1 ]
                        │                    │                    │
                        ▼                    ▼                    ▼
  On-Disk Files:   base/1/16389        base/1/16389.1      base/1/16389.2
                   (segment 0)         (segment 1)         (segment 2)
                   (up to 1 GiB)       (up to 1 GiB)       (up to 1 GiB)

  * N = relseg_size (default 131,072 blocks × 8 KiB = 1 GiB)
```

### 3. FSM-Backed Tuple Insertion (`insert_tuple` on `Main` fork)

```text
  insert_tuple(locator, Main, tuple)
                 │
                 ▼
  ┌──────────────────────────────────────────┐
  │ 1. Query _fsm: get_page_with_free_space  │◄──────────┐
  └──────────────────┬───────────────────────┘           │
                     │                                   │
           ┌─────────┴─────────┐                         │
           │                   │                         │
      Some(block)             None                       │
           │                   │                         │
           ▼                   ▼                         │
  read_page(block)      Create new Page                  │
  page.add_item()       page.add_item()                  │
           │            set_checksum()                   │
     ┌─────┴─────┐      extend_page(nblocks)             │
     │           │      update _fsm(nblocks, free)       │
    Ok     NotEnoughSpace      │                         │
     │           │             ▼                         │
     ▼           │      Return ItemPointer               │
  set_checksum() │                                       │
  write_page()   └──► update _fsm(block, actual_free) ───┘
  update _fsm()       (fix stale entry & retry)
     │
     ▼
  Return ItemPointer { block, offset }
```

## Modules

- `src/relfile.rs` — `RelFileLocator`, `ForkNumber` (`_fsm`, `_vm`, `_init`), and segment path mapping.
- `src/page.rs` — 8 KiB slotted page (`PageHeaderData`, packed `ItemIdData`, tuples, `ItemPointer`, checksums).
- `src/tuple.rs` — `HeapTupleHeaderData` (23 B fixed + optional `t_bits` null bitmap + `MAXALIGN = 8` padding) and aligned tuple data (`HeapTuple::form` / `deform`, `AttrType`, `Datum`).
- `src/numeric.rs` — exact arbitrary-precision `NUMERIC` / `DECIMAL` using PostgreSQL's base-10000 digit array (varlena, `0.1 + 0.2 == 0.3`).
- `src/toast.rs` — TOAST out-of-line chunk storage (`> 2 KiB` threshold, 18 B `ToastPointer`, optional RLE compression).
- `src/disk_manager.rs` — segmented file I/O (`md.c` equivalent) with open FD caching and FSM-backed `insert_tuple`.
- `src/fsm.rs` — PostgreSQL-style Free Space Map (`_fsm` fork) using 8 KiB binary max-tree pages (32-byte quantized categories, 4,069 heap pages per FSM page).
- `src/main.rs` — demo binary creating sample files under `storage/pg_data/`.

## Running

```bash
cargo run -p disk_manager
cargo test -p disk_manager
```
