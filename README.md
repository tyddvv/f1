# f1

> making databases go brrr.

A PostgreSQL-inspired relational database engine written from scratch in Rust, structured with clear layered boundaries modeled after clean storage/compute architectures like [neondatabase/neon](https://github.com/neondatabase/neon).

## Architecture

```mermaid
flowchart LR
    QP["query_planner<br/>(Logical & Physical Plans)"] --> EX["executor<br/>(Volcano Operators)"]
    EX --> AM["access_methods<br/>(Heap & Index Scans)"]
    AM --> BP["buffer_pool<br/>(8 KiB Page Cache)"]
    BP --> DM["storage/disk_manager<br/>(Segmented RelFiles & Slotted Pages)"]
```

| Layer | Crate | Path | Status | Responsibility |
| --- | --- | --- | --- | --- |
| 1 | `query_planner` | `query_planner/` | Scaffolded | Logical/physical planning and optimization |
| 2 | `executor` | `executor/` | Scaffolded | Operator execution (Volcano iterator model) |
| 3 | `access_methods` | `access_methods/` | Scaffolded | Table/index scans and heap tuple operations |
| 4 | `buffer_pool` | `buffer_pool/` | Scaffolded | In-memory 8 KiB page cache, pinning, eviction |
| 5 | `disk_manager` | `storage/disk_manager/` | Implemented | PostgreSQL `md.c` segment files, `$PG_DATA` layout, 8 KiB slotted pages |

## Repository Layout

```text
f1/
├── Cargo.toml                  # Workspace root & shared Clippy/rustc lints
├── clippy.toml                 # Clippy thresholds
├── rustfmt.toml                # Code formatting rules
├── CONTRIBUTING.md             # Contributor workflow & conventions
├── .github/workflows/ci.yml    # GitHub Actions (fmt, clippy, test, docs)
├── query_planner/              # Layer 1: query planner & optimizer
├── executor/                   # Layer 2: operator executor
├── access_methods/             # Layer 3: heap & index access methods
├── buffer_pool/                # Layer 4: buffer pool manager
└── storage/
    └── disk_manager/           # Layer 5: Postgres-style disk manager
```

## Quick Start

Run the `disk_manager` demo to create a sample `$PG_DATA` directory with `base/1/6783`, its `_fsm` fork, and multi-segment rollover (`base/1/6784`, `base/1/6784.1`):

```bash
cargo run -p disk_manager
```

## Development

All workspace checks run in CI on every push and pull request:

```bash
# Format check
cargo fmt --all -- --check

# Lint (warnings treated as errors)
cargo clippy --workspace --all-targets -- -D warnings

# Run all tests across the workspace
cargo test --workspace

# Build API docs (warnings treated as errors)
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for architecture boundaries and commit conventions.

## License

Dual-licensed under MIT or Apache-2.0.
