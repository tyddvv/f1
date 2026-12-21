# Contributing to f1

Thanks for helping build `f1`!

## Local Checks

Before opening a pull request, run the same checks enforced by CI:

```bash
make check
```

Or individually:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## Architecture Boundaries

Keep dependencies flowing cleanly along the workspace layers:

```
sql -> execution -> access -> buffer -> storage
```

Cross-cutting crates (`common`, `catalog`, `txn`, `wal`, `raft`, `rpc`) should stay minimal and avoid circular dependencies.

## Commit Style

Prefer small, focused commits using conventional prefixes:

- `feat(<crate>): ...` — new functionality
- `fix(<crate>): ...` — bug fixes
- `refactor(<crate>): ...` — internal restructuring
- `test(<crate>): ...` — adding or updating tests
- `docs: ...` — documentation updates
- `chore: ...` — tooling, CI, or workspace maintenance
