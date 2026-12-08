# Security policy

## Supported versions

`mpl-oss` (`mpl` v1.x) supports the current minor release line and its immediate predecessor unless
a release note states otherwise.

## Private reporting

Do not open a public issue for a suspected supply-chain, manifest-verification, localhost-studio
auth/CSRF/DNS-rebinding, secret-isolation, or Unix-socket boundary vulnerability. Email
`security@mindpool.io` with:

- affected version/commit and target OS/architecture;
- reproduction steps or proof of concept;
- impact, prerequisites, and whether exploitation is active;
- suggested mitigation, if known; and
- a safe contact method.

We aim to acknowledge reports within three business days, provide a triage update within seven,
coordinate remediation and disclosure, and credit reporters who want attribution.

## Security Boundary

- **Release-pinned trust root:** `mpl` compiles in the exact SHA-256 digests of its paired
  `catalog.json` and `components.lock`. Older or unpinned manifests are rejected fail-closed.
- **Secret isolation:** `HF_TOKEN` is only sent over HTTPS to explicitly allowlisted Hugging Face
  hosts with `Authorization` stripped on cross-host redirects and is never passed to child daemons.
- **Loopback-only Studio:** `mpl studio` binds strictly to `127.0.0.1`, exchanges a single-use
  60-second launch nonce for an in-memory bearer token, enforces exact `Host` and `Origin`, and
  never approves live Task Runtime grants from the browser.
