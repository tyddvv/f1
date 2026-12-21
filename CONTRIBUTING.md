# Contributing to f1

Thanks for helping build `f1`!

## Local Checks

Before opening a pull request, run the same checks enforced by CI:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps
```

## Architecture Boundaries

Keep dependencies flowing downward through the layered workspace:

```
query_planner -> executor -> access_methods -> buffer_pool -> storage/disk_manager
```

Avoid introducing circular dependencies or bypassing a layer directly.

## Commit Style

Prefer small, focused commits using conventional prefixes:

- `feat(<crate>): ...` — new functionality
- `fix(<crate>): ...` — bug fixes
- `refactor(<crate>): ...` — internal restructuring
- `test(<crate>): ...` — adding or updating tests
- `docs: ...` — documentation updates
- `chore: ...` — tooling, CI, or workspace maintenance
