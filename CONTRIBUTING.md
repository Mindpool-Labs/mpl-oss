# Contributing to mpl-oss

Thank you for your interest in contributing to `mpl-oss`.

## Developer Certificate of Origin (DCO)

Every commit must include a `Signed-off-by` trailer (`git commit -s`) certifying that you have the
right to submit the work under the [Apache License, Version 2.0](LICENSE).

## Engineering & Safety Rules

- `#![forbid(unsafe_code)]` across the crate.
- Parse all manifests (`catalog.json`, `components.lock`) with `#[serde(deny_unknown_fields)]`.
- Never execute shell strings or paths from model/capability catalogs; validators are closed Rust
  enums.
- Keep Pillar 01 (`oips`) and Pillar 02 (`oags`) state directories, `0o600` Unix sockets, and
  evidence logs strictly isolated.
- Never add `--unsafe-bind-all` or browser-driven live approval mutations to `mpl studio`.

## Verification

Run all checks locally before opening a pull request against `dev`:

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```
