# f1

> making databases go brrr.

A distributed, PostgreSQL-inspired relational database engine written from scratch in Rust. Repository structure follows [tyddvv/lokey](https://github.com/tyddvv/lokey) for clean modular boundaries across storage, execution, consensus, and networking.

## Architecture

```mermaid
flowchart LR
    CLI["bin/f1-cli"] --> SRV["bin/f1d"]
    SRV --> SQL["sql<br/>(Parser & Planner)"]
    SQL --> EX["execution<br/>(Operators)"]
    EX --> AM["access<br/>(Heap & Indexes)"]
    AM --> BUF["buffer<br/>(8 KiB Page Cache)"]
    BUF --> ST["storage<br/>(Disk Manager & Slotted Pages)"]
    EX --> CAT["catalog"]
    EX --> TXN["txn"]
    TXN --> WAL["wal"]
    WAL --> RAFT["raft"]
    RAFT --> RPC["rpc"]
```

## Workspace Layout

```text
f1/
├── .cargo/config.toml          # Cargo aliases
├── .github/workflows/ci.yml    # GitHub Actions (fmt, clippy, test, docs)
├── .editorconfig               # Consistent editor formatting
├── .gitattributes              # Line ending and diff rules
├── Cargo.toml                  # Workspace root & shared lints
├── Makefile                    # Common developer targets
├── clippy.toml                 # Clippy configuration
├── deny.toml                   # Dependency & license policy
├── run_clippy.sh               # Workspace clippy runner
├── rustfmt.toml                # Formatting rules
├── CONTRIBUTING.md             # Contributor guide
├── common/                     # Shared IDs, types, and utilities
├── storage/                    # Segmented disk manager (md.c) & 8 KiB slotted pages
├── buffer/                     # Buffer pool manager (page cache, pinning, eviction)
├── access/                     # Table & index access methods (heap, B-tree)
├── catalog/                    # System catalogs (schema, table, index metadata)
├── sql/                        # SQL parser, analyzer, logical/physical planner
├── execution/                  # Operator executor (Volcano iterator model)
├── txn/                        # Transactions & MVCC concurrency control
├── wal/                        # Write-ahead logging & crash recovery
├── raft/                       # Raft consensus for replication & failover
├── rpc/                        # Inter-node RPC protocol & transport
└── bin/
    ├── f1d/                    # Distributed database server daemon
    └── f1-cli/                 # Interactive CLI client
```

## Quick Start

Run the `storage` demo to create a sample `$PG_DATA` directory with `base/1/6783`, its `_fsm` fork, and multi-segment rollover (`base/1/6784`, `base/1/6784.1`):

```bash
make demo
# or: cargo run -p disk_manager
```

## Development

```bash
make fmt-check   # cargo fmt --all -- --check
make clippy      # ./run_clippy.sh
make test        # cargo test --workspace
make doc         # RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
make check       # run all CI checks locally
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for architecture boundaries and commit conventions.

## License

Dual-licensed under MIT or Apache-2.0.
