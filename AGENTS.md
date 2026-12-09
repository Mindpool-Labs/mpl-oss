# mpl-oss — Repository Context

`mpl-oss` builds the clean-room Apache-2.0 `mpl` Developer Edition CLI and embedded localhost Web
Studio (`mpl studio`) for running Mindpool's Sovereign AI infrastructure locally.

## Architecture Invariants

- **Release-pinned trust root:** `manifests/catalog.json` and `manifests/components.lock` are
  verified against compiled-in SHA-256 digests (`src/trust.rs`). Whenever a manifest is updated,
  update its pinned digest in `src/trust.rs` and run `cargo test`.
- **Two-Pillar + Attested Inference separation:** Pillar 01 (`oips`: Bowline, Tack, Keel,
  `llama-server`), Pillar 02 (`oags`: Task Runtime), and the `ballast` (`v0.5.0`) attested
  inference boundary always use separate `0o700` state directories, separate `0o600` Unix
  sockets, and separate evidence logs. Never fabricate or silently downgrade Ballast assurance
  tiers (`sovereign-local`, `confidential-cpu`, `confidential-gpu`).
- **No unsafe code:** `#![forbid(unsafe_code)]`.
- **Loopback-only Studio:** `mpl studio` binds strictly to `127.0.0.1`, requires exact `Host` and
  `Origin`, uses a single-use 60s launch nonce exchanged for an in-memory bearer token, and keeps
  live Task Runtime approvals read-only (CLI-only via `mpl approve`).
- **Claims discipline:** Say "open models / open weights," never "open-source AI." `mpl fips-check`
  must state that `mindpool-fips` builds with a FIPS-capable cryptographic module
  (`aws-lc-fips-sys`) and is not CMVP-validated unless a specific module certificate is cited.

## Quality Gate

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```
