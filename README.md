# `mpl` — Mindpool Developer Edition & Local Studio

Apache-2.0 clean-room Rust CLI and embedded localhost Web Studio (`mpl studio`) for running
Mindpool's Sovereign AI infrastructure locally on hardware you own.

## Architecture

`mpl` is a thin Rust orchestrator that keeps Mindpool's two open-source pillars strictly isolated:

- **Pillar 01 — Open Intelligence Placement (OIPS, `--profile oips`):**
  `llama-server`, `bowline` (`v0.2.0`), `tack` (`v1.2.0`, `advisory_observe`), and `keel`
  (`v0.1.0`, deterministic DuckDB SQL validation and abstention) running inside an isolated
  `0o700` state directory on `0o600` Unix sockets.
- **Pillar 02 — Open Agent Governance (OAGS, `--profile oags`):**
  `task-runtime` (`v0.2.1`) running in a separate `0o700` state directory with its own `0o600`
  Unix socket, CLI approvals (`mpl approve`), and Ed25519 evidence verification.
- **Attested Inference Boundary (`--profile ballast` / `mpl ballast`):**
  `ballast` (`v1.0.2`, Apache-2.0) wraps unmodified `vLLM`, `SGLang`, `MLX`, and `llama.cpp`
  backends over `0o600` Unix sockets in an isolated `0o700` state directory — enforcing 3
  fail-closed assurance tiers (`sovereign-local`, `confidential-cpu`, `confidential-gpu`),
  RFC 9180 HPKE encryption, loopback `ballast client-proxy` sidecar, OpenAI `/v1/responses`
  streaming SSE & tool calling, structured outputs, Multi-LoRA attested adapter routing with
  per-tenant/per-adapter KV isolation, zero-downtime `SIGHUP` key/cert rotation & grant
  revocation, durable receipt ledger rotation & multi-segment compliance evidence bundles
  (`hash-weights`, `export-evidence`, `verify-evidence`), NVIDIA Confidential Computing H100/B200
  kit, operator-authenticated `/metrics` with content-free latency histograms, content-free OIPS
  locality signals, and Ed25519 OAGS receipts (`ballast verify-ledger`).
- **Low-RAM / WSL2 Mode (`--fixtures-only`):**
  Run Pillar 01 demos, Pillar 02 governance flows, and `mpl studio` using bundled synthetic
  fixtures without downloading 4–8 GiB GGUF weights.

## Quickstart

```sh
# List release-pinned open weights from Mindpool-Labs on Hugging Face
mpl models list

# Pull a release-pinned GGUF pack with exact commit SHA and SHA-256 verification
mpl pull keel-sql-warehouse-v1

# Install SHA-256-verified Ballast v1.0.2, bootstrap local TLS/OAGS/metrics, and run live attested inference
mpl ballast install
mpl ballast init-local
mpl ballast status
mpl ballast serve keel-sql-warehouse-v1 --backend llama-cpp --enable-metrics --spawn-bin /abs/path/to/llama-server
mpl ballast attest
printf "List tables in the warehouse schema.\n" | mpl ballast chat keel-sql-warehouse-v1 --prompt-stdin
mpl ballast verify-ledger --ledger ~/.mpl/ballast/receipts-<boot>-<key>.jsonl --pubkey <verifying-key-b64>

# Run a local Pillar 01 + Pillar 02 + Ballast fixture demo (works on 8 GB laptops & WSL2)
mpl demo --fixtures-only

# Launch the hardened loopback-only Studio (127.0.0.1)
mpl studio --fixtures-only
```

## Security Properties

- **Release-pinned trust root:** `catalog.json` and `components.lock` are verified against
  compiled-in SHA-256 digests to prevent rollback or unpinned manifest injection.
- **Zero-code declarative packs:** Parsed with `#[serde(deny_unknown_fields)]`; validators are
  compiled-in Rust enums.
- **Air-gapped bundles (`mpl bundle export` / `import`):** Extracts only listed regular files into
  a `0o700` staging directory with `O_NOFOLLOW`, rejecting symlinks, hardlinks, path traversal,
  special files, and unlisted entries before SHA-256 verification.
- **Secret isolation:** `HF_TOKEN` is sent only over HTTPS to allowlisted Hugging Face hosts with
  `Authorization` stripped on cross-host redirects and is never inherited by child daemons.
- **Loopback-only Studio:** `mpl studio` binds strictly to `127.0.0.1`, uses a single-use 60s
  launch nonce exchanged for an in-memory bearer token, enforces exact `Host` and `Origin`, and
  keeps live `task-runtime` approvals CLI-only (`mpl approve <grant-id>`).

## Cryptography Disclaimer

`mpl fips-check` reports local cryptographic readiness for `mindpool-fips`. `mindpool-fips` builds
with a FIPS-capable cryptographic module (`aws-lc-fips-sys`); it is not CMVP-validated unless a
specific module certificate is cited.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
