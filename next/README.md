# Project VI `next`

Project VI written from scratch. Start with [docs/architecture.md](docs/architecture.md) (what and why) and [docs/coding-standard.md](docs/coding-standard.md) (how; binding for every line here).

`next` is its own Cargo workspace. From the repository root:

```powershell
$env:CARGO_TARGET_DIR = 'C:\vtn'
cargo fmt --all --manifest-path next/Cargo.toml -- --check
cargo clippy --workspace --all-targets --locked --manifest-path next/Cargo.toml -- -D warnings
cargo test --workspace --locked --manifest-path next/Cargo.toml
```
