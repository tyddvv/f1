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
