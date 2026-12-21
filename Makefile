.PHONY: fmt fmt-check clippy test doc check demo

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clippy:
	./run_clippy.sh

test:
	cargo test --workspace

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

check: fmt-check clippy test doc

demo:
	cargo run -p disk_manager
