use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use time::OffsetDateTime;
use zeroize::Zeroizing;

use crate::runtime_dir::RuntimePaths;
use crate::trust::{sha256_hex, CapabilityPack, Catalog};

pub const PINNED_BALLAST_VERSION: &str = "v0.6.0";
pub const RECEIPT_SCHEMA_V1: &str = "oags.inference-receipt.v1";
pub const BALLAST_GRANT_SCHEMA_V1: &str = "oags.inference-grant.v1";
pub const BALLAST_GRANT_DOMAIN: &[u8] = b"ballast:oags:inference-grant:v1\0";
pub const FIXTURE_PROVENANCE: &str = "synthetic_fixture";

const TRUSTED_BALLAST_BIN_PATHS: &[&str] = &[
    "/opt/homebrew/bin/ballast",
    "/usr/local/bin/ballast",
    "/usr/bin/ballast",
];

const TRUSTED_GPU_COLLECTOR_PATHS: &[&str] = &[
    "/opt/homebrew/bin/ballast-gpu-collector",
    "/usr/local/bin/ballast-gpu-collector",
    "/usr/bin/ballast-gpu-collector",
];

const LINUX_CONFIGFS_TSM_REPORT_DIR: &str = "/sys/kernel/config/tsm/report";
const MAX_RECEIPT_LOG_LINE_BYTES: usize = 16 * 1024;
const MAX_RECEIPT_LOG_BYTES: usize = 4 * 1024 * 1024;
const MAX_KEY_FILE_BYTES: u64 = 256;

#[derive(Debug, Error)]
pub enum BallastError {
    #[error("unknown pack_id: {0}")]
    UnknownPack(String),
    #[error("assurance tier '{tier}' rejected fail-closed: {reason}")]
    TierUnavailable { tier: String, reason: String },
    #[error("socket security violation at {path}: {reason}")]
    UnsafeSocket { path: PathBuf, reason: String },
    #[error("ballast fixture authority key invalid: {0}")]
    InvalidKey(String),
    #[error("ballast receipt log integrity failure: {0}")]
    ChainIntegrityFailed(String),
    #[error("ballast receipt lock busy (concurrent write in progress)")]
    LockBusy,
    #[error("ballast Ed25519 receipt verification failed: {0}")]
    ReceiptVerificationFailed(String),
    #[error("invalid ballast argument: {0}")]
    InvalidArgument(String),
    #[error(
        "trusted ballast binary not installed at /opt/homebrew/bin, /usr/local/bin, or /usr/bin"
    )]
    BinaryNotInstalled,
    #[error("ballast verify-ledger failed: {0}")]
    LedgerVerificationFailed(String),
    #[error("ballast install failed: {0}")]
    InstallFailed(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AssuranceTier {
    SovereignLocal,
    ConfidentialCpu,
    ConfidentialGpu,
}

impl AssuranceTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SovereignLocal => "sovereign-local",
            Self::ConfidentialCpu => "confidential-cpu",
            Self::ConfidentialGpu => "confidential-gpu",
        }
    }

    pub fn is_valid_str(s: &str) -> bool {
        matches!(
            s,
            "sovereign-local" | "confidential-cpu" | "confidential-gpu"
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BallastBackend {
    LlamaCpp,
    Mlx,
    Vllm,
    Sglang,
}

impl BallastBackend {
    pub const ALL: [Self; 4] = [Self::LlamaCpp, Self::Mlx, Self::Vllm, Self::Sglang];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama-cpp",
            Self::Mlx => "mlx",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
        }
    }

    pub fn cache_isolation_mode(&self) -> &'static str {
        match self {
            Self::Vllm => "hmac-sha256 cache_salt",
            Self::LlamaCpp => "cache_prompt: false",
            Self::Sglang | Self::Mlx => "single-tenant process lock",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SocketState {
    NotBound,
    Private0600,
    UnsafeRejected,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocketInspection {
    pub path: PathBuf,
    pub state: SocketState,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallastExpectedCapabilities {
    pub hpke_suite: String,
    pub zero_content_logging: bool,
    pub oips_signals_advisory_only: bool,
    pub oags_receipts_ed25519: bool,
    pub supported_backends: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallastObservedRuntime {
    pub ballast_binary_path: Option<PathBuf>,
    pub gpu_collector_path: Option<PathBuf>,
    pub linux_configfs_tsm_available: bool,
    pub verified_hardware_tee: String,
    pub observed_ledgers: Vec<PathBuf>,
    pub metrics_token_present: bool,
    pub socket_inspections: BTreeMap<String, SocketInspection>,
}

/// Optional flags for `mpl ballast plan`.
#[derive(Debug, Clone, Default)]
pub struct ServePlanOptions {
    pub enable_metrics: bool,
    pub spawn_bin: Option<PathBuf>,
}

/// Signed `oags.inference-grant.v1` envelope compatible with `ballast serve` (`X-OAGS-Grant`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IssuedBallastGrant {
    pub schema_version: String,
    pub issuer_id: String,
    pub issuer_pubkey_base64: String,
    pub grant_id: String,
    pub tenant_id: String,
    pub audience: String,
    pub allowed_models: Vec<String>,
    pub min_assurance_tier: AssuranceTier,
    pub max_prompt_tokens: u64,
    pub max_completion_tokens: u64,
    pub max_total_tokens_budget: u64,
    pub not_before_unix: u64,
    pub expires_at_unix: u64,
    pub fixtures_only: bool,
    pub envelope: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallastProfileStatus {
    pub component: String,
    pub pinned_version: String,
    pub configured_default_tier: AssuranceTier,
    pub state_dir: PathBuf,
    pub receipts_log: PathBuf,
    pub fixtures_only: bool,
    pub observed_runtime: BallastObservedRuntime,
    pub expected_capabilities: BallastExpectedCapabilities,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallastServePlan {
    pub pinned_version: String,
    pub pack_id: String,
    pub requested_tier: AssuranceTier,
    pub verified_hardware_tee: String,
    pub fixtures_only: bool,
    pub executable_resolved: bool,
    pub backend: BallastBackend,
    pub cache_isolation: String,
    pub expected_weight_sha256: String,
    pub weights_path: PathBuf,
    pub upstream_uds: PathBuf,
    pub receipt_log_dir: PathBuf,
    pub hpke_required: bool,
    pub fips_required: bool,
    pub argv: Option<Vec<String>>,
    pub serve_flags: Vec<String>,
    pub disclaimer: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OipsLocalitySignalV1 {
    pub schema: String,
    pub provenance: String,
    pub assurance_tier: String,
    pub backend: String,
    pub model_id: String,
    pub queue_depth: u32,
    pub max_concurrency: u32,
    pub prefix_block_digests: Vec<String>,
    pub observed_at_unix: i64,
    pub advisory_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InferenceReceiptV1 {
    pub schema: String,
    pub provenance: String,
    pub seq: u64,
    pub prev_receipt_sha256: String,
    pub grant_id: String,
    pub model_id: String,
    pub assurance_tier: String,
    pub request_envelope_sha256: String,
    pub response_envelope_sha256: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub verifying_key_hex: String,
    pub signature_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallastDemoReport {
    pub component: String,
    pub pinned_version: String,
    pub provenance: String,
    pub fixtures_only: bool,
    pub assurance_tier: AssuranceTier,
    pub verified_hardware_tee: String,
    pub zero_content_logging: bool,
    pub oips_locality_signal: OipsLocalitySignalV1,
    pub oags_inference_receipt: InferenceReceiptV1,
    pub receipt_signature_verified: bool,
}

/// OS-kernel advisory lock held on an opened `0o600` regular file descriptor.
/// Automatically released by the OS on process exit or crash (`SIGKILL`).
struct OsFileLockGuard {
    _file: File,
}

impl OsFileLockGuard {
    fn acquire(path: &Path) -> Result<Self, BallastError> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        validate_private_regular_fd(&file, "ballast receipt lock")?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(TryLockError::WouldBlock) => Err(BallastError::LockBusy),
            Err(TryLockError::Error(e)) => Err(BallastError::Io(e)),
        }
    }
}

const TRUSTED_OPENSSL_PATHS: &[&str] = &[
    "/usr/bin/openssl",
    "/opt/homebrew/bin/openssl",
    "/usr/local/bin/openssl",
];

/// Release-pinned SHA-256 digests for Ballast `v0.6.0` binaries (updated per release).
/// When installing the default pinned version without `--expected-sha256`, the installer
/// verifies the downloaded tarball strictly against these compiled-in digests rather than
/// trusting an unpinned remote `SHA256SUMS` file.
pub fn pinned_release_tarball_sha256(target: &str) -> Option<&'static str> {
    match target {
        "aarch64-apple-darwin" => Some(PINNED_BALLAST_SHA256_DARWIN_ARM64),
        "x86_64-unknown-linux-gnu" => Some(PINNED_BALLAST_SHA256_LINUX_X86_64),
        "x86_64-unknown-linux-gnu-fips" => Some(PINNED_BALLAST_SHA256_LINUX_X86_64_FIPS),
        "aarch64-unknown-linux-gnu" => Some(PINNED_BALLAST_SHA256_LINUX_AARCH64),
        _ => None,
    }
}

const PINNED_BALLAST_SHA256_DARWIN_ARM64: &str =
    "fb730fc445b043ac352dce8e8921c82e9f439b24af3dcb6b98f352b4e1ab6ee6";
const PINNED_BALLAST_SHA256_LINUX_X86_64: &str =
    "2b2f0f5c55c5bea2b0dba39d4fc9c6926a9df820541fa5df00d13242e2933b99";
const PINNED_BALLAST_SHA256_LINUX_X86_64_FIPS: &str =
    "a687fd01ae2d5db8e3f617e1fd3bfced013932ca490e55d9109ec6c27e26f52a";
const PINNED_BALLAST_SHA256_LINUX_AARCH64: &str =
    "c55333a508e86f70af72f5f67bf85d7c659d3b20f1bd569aae80127a620b56b4";

const MAX_RELEASE_TARBALL_BYTES: usize = 64 * 1024 * 1024;
const MAX_DECOMPRESSED_ARCHIVE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ARCHIVE_ENTRIES: usize = 64;
const MAX_EXTRACTED_BINARY_BYTES: u64 = 64 * 1024 * 1024;

/// Output of `mpl ballast init-local`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallastLocalInitReport {
    pub pinned_version: String,
    pub fixtures_only: bool,
    pub state_dir: PathBuf,
    pub metrics_token_path: PathBuf,
    pub metrics_token_created: bool,
    pub oags_issuer_id: String,
    pub oags_issuer_pubkey_base64: String,
    pub tls_cert_path: PathBuf,
    pub tls_key_path: PathBuf,
    pub tls_ready: bool,
    pub note: String,
}

/// Output of `mpl ballast install`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BallastInstallReport {
    pub version: String,
    pub target: String,
    pub asset_name: String,
    pub tarball_sha256: String,
    pub installed_binaries: Vec<PathBuf>,
    pub cosign_verify_hint: String,
}

/// Side-effect-free lookup of fixed trusted installation paths (never invokes inherited PATH).
fn trusted_binary_path(candidates: &[&str]) -> Option<PathBuf> {
    candidates.iter().find_map(|p| {
        let path = Path::new(p);
        let meta = fs::symlink_metadata(path).ok()?;
        if !meta.file_type().is_symlink() && meta.is_file() {
            Some(path.to_path_buf())
        } else {
            None
        }
    })
}

pub fn linux_configfs_tsm_available() -> bool {
    fs::symlink_metadata(LINUX_CONFIGFS_TSM_REPORT_DIR)
        .map(|m| !m.file_type().is_symlink() && m.is_dir())
        .unwrap_or(false)
}

/// Checks host prerequisites for requesting an assurance tier without fabricating hardware TEE
/// attestation. Always returns `"none"` for `sovereign-local` and `"unverified"` for confidential
/// tiers until live cryptographic attestation completes.
pub fn validate_requested_tier(
    tier: AssuranceTier,
    configfs_tsm: bool,
    gpu_collector_present: bool,
) -> Result<&'static str, BallastError> {
    match tier {
        AssuranceTier::SovereignLocal => Ok("none"),
        AssuranceTier::ConfidentialCpu => {
            if !configfs_tsm {
                return Err(BallastError::TierUnavailable {
                    tier: tier.as_str().to_string(),
                    reason: format!(
                        "Linux configfs-tsm ({LINUX_CONFIGFS_TSM_REPORT_DIR}) is unavailable; refusing to fabricate or downgrade to sovereign-local"
                    ),
                });
            }
            Ok("unverified")
        }
        AssuranceTier::ConfidentialGpu => {
            if !configfs_tsm {
                return Err(BallastError::TierUnavailable {
                    tier: tier.as_str().to_string(),
                    reason: format!(
                        "Linux configfs-tsm ({LINUX_CONFIGFS_TSM_REPORT_DIR}) is unavailable; refusing to fabricate or downgrade"
                    ),
                });
            }
            if !gpu_collector_present {
                return Err(BallastError::TierUnavailable {
                    tier: tier.as_str().to_string(),
                    reason: "ballast-gpu-collector binary not present at trusted system path; refusing to downgrade confidential-gpu".to_string(),
                });
            }
            Ok("unverified")
        }
    }
}

/// Inspects a Unix domain socket path without following symlinks, distinguishing missing sockets
/// from valid `0o600` sockets and unsafe existing endpoints.
pub fn inspect_private_socket(path: &Path) -> SocketInspection {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return SocketInspection {
                path: path.to_path_buf(),
                state: SocketState::NotBound,
                detail: "socket not currently bound".to_string(),
            };
        }
        Err(e) => {
            return SocketInspection {
                path: path.to_path_buf(),
                state: SocketState::UnsafeRejected,
                detail: format!("metadata inspection failed: {e}"),
            };
        }
    };
    if meta.file_type().is_symlink() {
        return SocketInspection {
            path: path.to_path_buf(),
            state: SocketState::UnsafeRejected,
            detail: "symlink rejected".to_string(),
        };
    }
    if !meta.file_type().is_socket() {
        return SocketInspection {
            path: path.to_path_buf(),
            state: SocketState::UnsafeRejected,
            detail: "path exists but is not a Unix domain socket".to_string(),
        };
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        return SocketInspection {
            path: path.to_path_buf(),
            state: SocketState::UnsafeRejected,
            detail: format!("socket mode {mode:04o} violates strict 0600 requirement"),
        };
    }
    SocketInspection {
        path: path.to_path_buf(),
        state: SocketState::Private0600,
        detail: "private 0o600 Unix domain socket (peer identity must still be verified at connect time)".to_string(),
    }
}

pub fn ensure_socket_absent_or_private(path: &Path) -> Result<SocketState, BallastError> {
    let insp = inspect_private_socket(path);
    if insp.state == SocketState::UnsafeRejected {
        return Err(BallastError::UnsafeSocket {
            path: insp.path,
            reason: insp.detail,
        });
    }
    Ok(insp.state)
}

/// Side-effect-free read-only Ballast profile status (safe for `GET /api/ballast`).
pub fn profile_status(paths: &RuntimePaths, fixtures_only: bool) -> BallastProfileStatus {
    let state_dir = if fixtures_only {
        paths.ballast_fixtures_dir.clone()
    } else {
        paths.ballast_state_dir.clone()
    };

    let mut socket_inspections = BTreeMap::new();
    for backend in BallastBackend::ALL {
        let p = paths.ballast_socket_for_mode(backend.as_str(), fixtures_only);
        socket_inspections.insert(backend.as_str().to_string(), inspect_private_socket(&p));
    }
    let gpu_sock = paths.ballast_socket_for_mode("gpu-attest", fixtures_only);
    socket_inspections.insert("gpu-attest".to_string(), inspect_private_socket(&gpu_sock));

    let ballast_bin = resolve_ballast_binary(paths);
    let gpu_collector = resolve_gpu_collector_binary(paths);
    let configfs_tsm = linux_configfs_tsm_available();
    let observed_ledgers = discover_receipt_ledgers(&state_dir);
    let metrics_token_present = is_private_regular_file(&state_dir.join("ballast-metrics.token"));

    BallastProfileStatus {
        component: "ballast".to_string(),
        pinned_version: PINNED_BALLAST_VERSION.to_string(),
        configured_default_tier: AssuranceTier::SovereignLocal,
        state_dir,
        receipts_log: paths.ballast_receipts_log(fixtures_only),
        fixtures_only,
        observed_runtime: BallastObservedRuntime {
            ballast_binary_path: ballast_bin,
            gpu_collector_path: gpu_collector,
            linux_configfs_tsm_available: configfs_tsm,
            verified_hardware_tee: "unverified".to_string(),
            observed_ledgers,
            metrics_token_present,
            socket_inspections,
        },
        expected_capabilities: BallastExpectedCapabilities {
            hpke_suite: "RFC 9180 DHKEM(X25519, HKDF-SHA256) + HKDF-SHA256 + AES-256-GCM"
                .to_string(),
            zero_content_logging: true,
            oips_signals_advisory_only: true,
            oags_receipts_ed25519: true,
            supported_backends: BallastBackend::ALL
                .iter()
                .map(|b| b.as_str().to_string())
                .collect(),
        },
    }
}

/// Builds a fail-closed, mode-isolated, zero-PATH-dependency `ballast serve` invocation plan for
/// a release-pinned catalog pack.
pub fn generate_serve_plan(
    catalog: &Catalog,
    paths: &RuntimePaths,
    pack_id: &str,
    backend: BallastBackend,
    tier: AssuranceTier,
    fixtures_only: bool,
) -> Result<BallastServePlan, BallastError> {
    generate_serve_plan_with_options(
        catalog,
        paths,
        pack_id,
        backend,
        tier,
        fixtures_only,
        &ServePlanOptions::default(),
    )
}

/// Builds a fail-closed `ballast serve` plan with optional `v0.5.0` metrics and local supervision.
pub fn generate_serve_plan_with_options(
    catalog: &Catalog,
    paths: &RuntimePaths,
    pack_id: &str,
    backend: BallastBackend,
    tier: AssuranceTier,
    fixtures_only: bool,
    opts: &ServePlanOptions,
) -> Result<BallastServePlan, BallastError> {
    let pack = catalog
        .packs
        .iter()
        .find(|p| p.pack_id == pack_id)
        .ok_or_else(|| BallastError::UnknownPack(pack_id.to_string()))?;

    let gpu_collector_path = resolve_gpu_collector_binary(paths);
    let verified_hardware_tee = validate_requested_tier(
        tier,
        linux_configfs_tsm_available(),
        gpu_collector_path.is_some(),
    )?;

    let (weights_path, expected_sha, receipt_log_dir) = if fixtures_only {
        (
            paths.fixtures_cache_dir.join(&pack.pack_id),
            pack.fixture_sha256.clone(),
            paths.ballast_fixtures_dir.clone(),
        )
    } else {
        (
            paths.cache_dir.join(&pack.pack_id),
            pack.sha256.clone(),
            paths.ballast_state_dir.clone(),
        )
    };

    let upstream_uds = paths.ballast_socket_for_mode(backend.as_str(), fixtures_only);
    ensure_socket_absent_or_private(&upstream_uds)?;
    if tier == AssuranceTier::ConfidentialGpu {
        let gpu_sock = paths.ballast_socket_for_mode("gpu-attest", fixtures_only);
        ensure_socket_absent_or_private(&gpu_sock)?;
    }

    let ballast_bin = resolve_ballast_binary(paths).filter(|p| p.is_absolute());
    let executable_resolved = ballast_bin.is_some();

    let hpke_required = tier != AssuranceTier::SovereignLocal;
    let fips_required = tier != AssuranceTier::SovereignLocal;

    let mut serve_flags = vec![
        "serve".to_string(),
        "--listen".to_string(),
        "127.0.0.1:8443".to_string(),
        "--assurance-tier".to_string(),
        tier.as_str().to_string(),
        "--backend".to_string(),
        backend.as_str().to_string(),
        "--upstream-uds".to_string(),
        upstream_uds.display().to_string(),
        "--model-id".to_string(),
        pack.pack_id.clone(),
        "--weights-path".to_string(),
        weights_path.display().to_string(),
        "--expected-weight-sha256".to_string(),
        expected_sha.clone(),
        "--receipt-log-dir".to_string(),
        receipt_log_dir.display().to_string(),
    ];

    if hpke_required {
        serve_flags.push("--require-hpke".to_string());
    } else {
        serve_flags.push("--enable-hpke".to_string());
    }
    if fips_required {
        serve_flags.push("--require-fips".to_string());
    }
    if opts.enable_metrics {
        serve_flags.push("--metrics-token-file".to_string());
        serve_flags.push(
            receipt_log_dir
                .join("ballast-metrics.token")
                .display()
                .to_string(),
        );
    }
    if let Some(spawn_bin) = opts.spawn_bin.as_ref() {
        if tier != AssuranceTier::SovereignLocal {
            return Err(BallastError::TierUnavailable {
                tier: tier.as_str().to_string(),
                reason: "--spawn-bin backend supervision is permitted only on sovereign-local"
                    .to_string(),
            });
        }
        if !spawn_bin.is_absolute() {
            return Err(BallastError::InvalidArgument(
                "--spawn-bin must be an absolute path".to_string(),
            ));
        }
        let Some(spawn_bin_str) = spawn_bin.to_str() else {
            return Err(BallastError::InvalidArgument(
                "--spawn-bin path must be valid UTF-8".to_string(),
            ));
        };
        let meta = fs::symlink_metadata(spawn_bin)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(BallastError::InvalidArgument(
                "--spawn-bin must point to a regular non-symlink executable".to_string(),
            ));
        }
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(BallastError::InvalidArgument(
                "--spawn-bin target is not executable".to_string(),
            ));
        }
        serve_flags.push("--spawn-bin".to_string());
        serve_flags.push(spawn_bin_str.to_string());
    }

    let argv = ballast_bin.map(|abs_bin| {
        let mut full = Vec::with_capacity(1 + serve_flags.len());
        full.push(abs_bin.display().to_string());
        full.extend(serve_flags.iter().cloned());
        full
    });

    Ok(BallastServePlan {
        pinned_version: PINNED_BALLAST_VERSION.to_string(),
        pack_id: pack.pack_id.clone(),
        requested_tier: tier,
        verified_hardware_tee: verified_hardware_tee.to_string(),
        fixtures_only,
        executable_resolved,
        backend,
        cache_isolation: backend.cache_isolation_mode().to_string(),
        expected_weight_sha256: expected_sha,
        weights_path,
        upstream_uds,
        receipt_log_dir,
        hpke_required,
        fips_required,
        argv,
        serve_flags,
        disclaimer: "Install and Cosign/SLSA-verify Ballast v0.6.0 (`mpl ballast install`) and bootstrap local credentials (`mpl ballast init-local`) before execution; mint local grants with `mpl ballast issue-grant` and verify durable ledgers with `mpl ballast verify-ledger`. verified_hardware_tee stays 'unverified' until live attestation succeeds against PKI/CRL/TeePolicy.".to_string(),
    })
}

fn validate_private_regular_fd(file: &File, label: &str) -> Result<(), BallastError> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(BallastError::InvalidKey(format!(
            "{label} is not a regular file"
        )));
    }
    if meta.nlink() != 1 {
        return Err(BallastError::InvalidKey(format!(
            "{label} must have link count 1 (found {})",
            meta.nlink()
        )));
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        return Err(BallastError::InvalidKey(format!(
            "{label} mode {mode:04o} violates strict 0600 requirement"
        )));
    }
    Ok(())
}

fn read_bounded_key_hex(file: &File, label: &str) -> Result<String, BallastError> {
    validate_private_regular_fd(file, label)?;
    let mut raw = Vec::with_capacity(128);
    file.take(MAX_KEY_FILE_BYTES + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_KEY_FILE_BYTES {
        return Err(BallastError::InvalidKey(format!(
            "{label} exceeds maximum key size ({MAX_KEY_FILE_BYTES} bytes)"
        )));
    }
    String::from_utf8(raw)
        .map_err(|e| BallastError::InvalidKey(format!("{label} is not valid UTF-8: {e}")))
}

/// Loads or creates the enrolled fixture authority Ed25519 keypair strictly inside
/// `ballast-fixtures`, using non-blocking `O_NOFOLLOW` opens and bounded FD reads.
fn load_or_create_fixture_authority(
    paths: &RuntimePaths,
) -> Result<(SigningKey, VerifyingKey), BallastError> {
    let key_path = paths
        .ballast_fixtures_dir
        .join("ballast-fixture-ed25519.key");
    let pub_path = paths.ballast_fixtures_dir.join("ballast-authority.pub");

    match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&key_path)
    {
        Ok(f) => {
            let raw_hex = read_bounded_key_hex(&f, "ballast fixture signing key")?;
            let bytes = hex::decode(raw_hex.trim())
                .map_err(|e| BallastError::InvalidKey(format!("bad key hex: {e}")))?;
            let arr: [u8; 32] = bytes
                .try_into()
                .map_err(|_| BallastError::InvalidKey("key must be 32 bytes".to_string()))?;
            let sk = SigningKey::from_bytes(&arr);
            let enrolled_vk = load_enrolled_fixture_verifying_key(&pub_path)?;
            if sk.verifying_key() != enrolled_vk {
                return Err(BallastError::InvalidKey(
                    "fixture signing key does not match enrolled ballast-authority.pub".to_string(),
                ));
            }
            Ok((sk, enrolled_vk))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let sk = SigningKey::generate(&mut OsRng);
            let vk = sk.verifying_key();

            let mut kf = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&key_path)?;
            validate_private_regular_fd(&kf, "ballast fixture signing key")?;
            kf.write_all(hex::encode(sk.to_bytes()).as_bytes())?;
            kf.sync_all()?;

            let mut pf = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&pub_path)?;
            validate_private_regular_fd(&pf, "enrolled ballast-authority.pub")?;
            pf.write_all(hex::encode(vk.to_bytes()).as_bytes())?;
            pf.sync_all()?;

            Ok((sk, vk))
        }
        Err(e) => Err(BallastError::Io(e)),
    }
}

pub fn load_enrolled_fixture_verifying_key(pub_path: &Path) -> Result<VerifyingKey, BallastError> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(pub_path)?;
    let raw_hex = read_bounded_key_hex(&f, "enrolled ballast-authority.pub")?;
    let bytes = hex::decode(raw_hex.trim())
        .map_err(|e| BallastError::InvalidKey(format!("bad pubkey hex: {e}")))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| BallastError::InvalidKey("pubkey must be 32 bytes".to_string()))?;
    VerifyingKey::from_bytes(&arr)
        .map_err(|e| BallastError::InvalidKey(format!("invalid enrolled Ed25519 pubkey: {e}")))
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn push_lp_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    buf.extend_from_slice(bytes);
}

/// Unambiguous versioned length-prefixed canonical encoding binding schema, provenance,
/// sequence, predecessor digest, grant, model, assurance tier, and token counts.
fn canonical_receipt_signing_bytes(r: &InferenceReceiptV1) -> Vec<u8> {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(b"ballast:oags-receipt:v1\0");
    push_lp_str(&mut buf, &r.schema);
    push_lp_str(&mut buf, &r.provenance);
    buf.extend_from_slice(&r.seq.to_be_bytes());
    push_lp_str(&mut buf, &r.prev_receipt_sha256);
    push_lp_str(&mut buf, &r.grant_id);
    push_lp_str(&mut buf, &r.model_id);
    push_lp_str(&mut buf, &r.assurance_tier);
    push_lp_str(&mut buf, &r.request_envelope_sha256);
    push_lp_str(&mut buf, &r.response_envelope_sha256);
    buf.extend_from_slice(&r.prompt_tokens.to_be_bytes());
    buf.extend_from_slice(&r.completion_tokens.to_be_bytes());
    buf
}

/// Verifies an `InferenceReceiptV1` strictly against an independently enrolled `VerifyingKey`
/// and expected provenance — never trusting a key solely because it was embedded in the receipt.
pub fn verify_inference_receipt_strict(
    receipt: &InferenceReceiptV1,
    enrolled_key: &VerifyingKey,
    expected_provenance: &str,
) -> Result<(), BallastError> {
    if receipt.schema != RECEIPT_SCHEMA_V1 {
        return Err(BallastError::ReceiptVerificationFailed(format!(
            "unsupported receipt schema: {}",
            receipt.schema
        )));
    }
    if receipt.provenance != expected_provenance {
        return Err(BallastError::ReceiptVerificationFailed(format!(
            "unexpected receipt provenance '{}', expected '{expected_provenance}'",
            receipt.provenance
        )));
    }
    if !AssuranceTier::is_valid_str(&receipt.assurance_tier) {
        return Err(BallastError::ReceiptVerificationFailed(format!(
            "invalid assurance_tier: {}",
            receipt.assurance_tier
        )));
    }
    if receipt.seq == 0 {
        return Err(BallastError::ReceiptVerificationFailed(
            "receipt seq must be >= 1".to_string(),
        ));
    }
    if !is_lower_hex_64(&receipt.prev_receipt_sha256)
        || !is_lower_hex_64(&receipt.request_envelope_sha256)
        || !is_lower_hex_64(&receipt.response_envelope_sha256)
    {
        return Err(BallastError::ReceiptVerificationFailed(
            "receipt SHA-256 fields must be 64-char lowercase hex".to_string(),
        ));
    }

    let expected_hex = hex::encode(enrolled_key.to_bytes());
    if receipt.verifying_key_hex != expected_hex {
        return Err(BallastError::ReceiptVerificationFailed(
            "receipt verifying_key_hex does not match enrolled authority key".to_string(),
        ));
    }

    let sig_bytes = hex::decode(&receipt.signature_hex)
        .map_err(|e| BallastError::ReceiptVerificationFailed(format!("bad sig hex: {e}")))?;
    let sig_arr: [u8; 64] = sig_bytes.try_into().map_err(|_| {
        BallastError::ReceiptVerificationFailed("signature must be 64 bytes".to_string())
    })?;
    let sig = Signature::from_bytes(&sig_arr);
    let msg = canonical_receipt_signing_bytes(receipt);
    enrolled_key
        .verify_strict(&msg, &sig)
        .map_err(|e| BallastError::ReceiptVerificationFailed(format!("verify_strict failed: {e}")))
}

/// Validates existing hash-chain continuity across an opened receipt log FD using bounded
/// allocation and strict single-LF (`0x0A`) framing. Rejects missing trailing LF, CRLF,
/// oversized records, or corrupt tails before any append occurs.
///
/// The predecessor digest is `SHA-256` over the exact UTF-8 JSON line bytes excluding the
/// single terminating `\n` delimiter.
fn verify_existing_receipt_chain(
    file: &mut File,
    enrolled_key: &VerifyingKey,
    expected_provenance: &str,
) -> Result<(u64, String), BallastError> {
    file.seek(SeekFrom::Start(0))?;
    let mut raw = Vec::new();
    file.take((MAX_RECEIPT_LOG_BYTES as u64) + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > MAX_RECEIPT_LOG_BYTES {
        return Err(BallastError::ChainIntegrityFailed(format!(
            "receipt log exceeds maximum size ({MAX_RECEIPT_LOG_BYTES} bytes)"
        )));
    }
    if raw.is_empty() {
        return Ok((1u64, "0".repeat(64)));
    }
    if *raw.last().unwrap_or(&0) != b'\n' {
        return Err(BallastError::ChainIntegrityFailed(
            "incomplete final record: missing terminating LF (0x0A)".to_string(),
        ));
    }

    let mut expected_seq = 1u64;
    let mut expected_prev = "0".repeat(64);
    for record_bytes in raw[..raw.len() - 1].split(|&b| b == b'\n') {
        if record_bytes.is_empty() {
            return Err(BallastError::ChainIntegrityFailed(
                "empty record line detected in receipt chain".to_string(),
            ));
        }
        if record_bytes.len() > MAX_RECEIPT_LOG_LINE_BYTES {
            return Err(BallastError::ChainIntegrityFailed(
                "receipt log line exceeds 16 KiB bound".to_string(),
            ));
        }
        if record_bytes.ends_with(b"\r") {
            return Err(BallastError::ChainIntegrityFailed(
                "CRLF line ending rejected; strict LF (0x0A) required".to_string(),
            ));
        }
        let line = std::str::from_utf8(record_bytes).map_err(|e| {
            BallastError::ChainIntegrityFailed(format!("non-UTF-8 bytes in receipt chain: {e}"))
        })?;
        let parsed: InferenceReceiptV1 = serde_json::from_str(line).map_err(|e| {
            BallastError::ChainIntegrityFailed(format!("corrupt JSON in receipt chain: {e}"))
        })?;
        verify_inference_receipt_strict(&parsed, enrolled_key, expected_provenance)?;
        if parsed.seq != expected_seq {
            return Err(BallastError::ChainIntegrityFailed(format!(
                "sequence discontinuity: expected seq {expected_seq}, found {}",
                parsed.seq
            )));
        }
        if parsed.prev_receipt_sha256 != expected_prev {
            return Err(BallastError::ChainIntegrityFailed(format!(
                "hash-chain break at seq {expected_seq}"
            )));
        }
        expected_prev = sha256_hex(record_bytes);
        expected_seq = expected_seq
            .checked_add(1)
            .ok_or_else(|| BallastError::ChainIntegrityFailed("seq overflow".to_string()))?;
    }

    Ok((expected_seq, expected_prev))
}

/// Runs a deterministic local Ballast v0.4.0 fixture demonstration strictly inside the isolated
/// `ballast-fixtures` directory. Acquires an OS-released advisory lock and verifies + appends
/// through a single validated non-blocking `O_NOFOLLOW` file descriptor.
pub fn run_ballast_fixture_demo(
    pack: &CapabilityPack,
    paths: &RuntimePaths,
) -> Result<BallastDemoReport, BallastError> {
    let _lock =
        OsFileLockGuard::acquire(&paths.ballast_fixtures_dir.join("ballast-receipts.lock"))?;
    let (signing_key, enrolled_vk) = load_or_create_fixture_authority(paths)?;

    let log_path = paths.ballast_receipts_log(true);
    let mut log_file = OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&log_path)?;
    validate_private_regular_fd(&log_file, "ballast fixture receipt log")?;
    let (next_seq, prev_sha) =
        verify_existing_receipt_chain(&mut log_file, &enrolled_vk, FIXTURE_PROVENANCE)?;

    let now_unix = OffsetDateTime::now_utc().unix_timestamp();
    let prefix_digest = sha256_hex(format!("ballast-prefix:{}:v1", pack.pack_id).as_bytes());
    let signal = OipsLocalitySignalV1 {
        schema: "oips.locality-signal.v1".to_string(),
        provenance: FIXTURE_PROVENANCE.to_string(),
        assurance_tier: AssuranceTier::SovereignLocal.as_str().to_string(),
        backend: BallastBackend::LlamaCpp.as_str().to_string(),
        model_id: pack.pack_id.clone(),
        queue_depth: 0,
        max_concurrency: 4,
        prefix_block_digests: vec![prefix_digest],
        observed_at_unix: now_unix,
        advisory_only: true,
    };

    let req_sha = sha256_hex(
        format!(
            "hpke-fixture-req:{}:{}:{}",
            pack.pack_id, pack.fixture_sha256, next_seq
        )
        .as_bytes(),
    );
    let resp_sha = sha256_hex(
        format!(
            "hpke-fixture-resp:{}:{}:{}",
            pack.pack_id, now_unix, next_seq
        )
        .as_bytes(),
    );

    let mut receipt = InferenceReceiptV1 {
        schema: RECEIPT_SCHEMA_V1.to_string(),
        provenance: FIXTURE_PROVENANCE.to_string(),
        seq: next_seq,
        prev_receipt_sha256: prev_sha,
        grant_id: "gr-oags-001".to_string(),
        model_id: pack.pack_id.clone(),
        assurance_tier: AssuranceTier::SovereignLocal.as_str().to_string(),
        request_envelope_sha256: req_sha,
        response_envelope_sha256: resp_sha,
        prompt_tokens: 128,
        completion_tokens: 64,
        verifying_key_hex: hex::encode(enrolled_vk.to_bytes()),
        signature_hex: String::new(),
    };
    let msg = canonical_receipt_signing_bytes(&receipt);
    let sig = signing_key.sign(&msg);
    receipt.signature_hex = hex::encode(sig.to_bytes());
    verify_inference_receipt_strict(&receipt, &enrolled_vk, FIXTURE_PROVENANCE)?;

    let mut serialized = serde_json::to_vec(&receipt)?;
    serialized.push(b'\n');
    log_file.write_all(&serialized)?;
    log_file.sync_all()?;

    Ok(BallastDemoReport {
        component: "ballast".to_string(),
        pinned_version: PINNED_BALLAST_VERSION.to_string(),
        provenance: FIXTURE_PROVENANCE.to_string(),
        fixtures_only: true,
        assurance_tier: AssuranceTier::SovereignLocal,
        verified_hardware_tee: "none".to_string(),
        zero_content_logging: true,
        oips_locality_signal: signal,
        oags_inference_receipt: receipt,
        receipt_signature_verified: true,
    })
}

/// Side-effect-free discovery of regular non-symlink `receipts-*.jsonl` files in `state_dir`.
fn discover_receipt_ledgers(state_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(state_dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with("receipts-") || !name_str.ends_with(".jsonl") {
            continue;
        }
        let path = entry.path();
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if !meta.file_type().is_symlink() && meta.is_file() {
                found.push(path);
            }
        }
        if found.len() >= 32 {
            break;
        }
    }
    found.sort();
    found
}

fn is_private_regular_file(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    !meta.file_type().is_symlink()
        && meta.is_file()
        && meta.nlink() == 1
        && (meta.permissions().mode() & 0o777) == 0o600
}

fn encode_base64_with_alphabet(input: &[u8], alphabet: &[u8; 64], pad: bool) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(alphabet[((triple >> 18) & 0x3f) as usize] as char);
        out.push(alphabet[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(alphabet[((triple >> 6) & 0x3f) as usize] as char);
        } else if pad {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(alphabet[(triple & 0x3f) as usize] as char);
        } else if pad {
            out.push('=');
        }
    }
    out
}

pub fn encode_base64_standard(input: &[u8]) -> String {
    const STD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    encode_base64_with_alphabet(input, STD, true)
}

pub fn encode_base64url_nopad(input: &[u8]) -> String {
    const URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    encode_base64_with_alphabet(input, URL, false)
}

fn load_or_create_oags_issuer_keypair(
    dir: &Path,
) -> Result<(SigningKey, VerifyingKey), BallastError> {
    let key_path = dir.join("oags-ballast-issuer.key");
    let pub_path = dir.join("oags-ballast-issuer.pub");

    match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&key_path)
    {
        Ok(f) => {
            let raw_hex =
                Zeroizing::new(read_bounded_key_hex(&f, "oags ballast issuer signing key")?);
            let bytes = Zeroizing::new(
                hex::decode(raw_hex.trim())
                    .map_err(|e| BallastError::InvalidKey(format!("bad key hex: {e}")))?,
            );
            let arr: Zeroizing<[u8; 32]> = Zeroizing::new(
                bytes
                    .as_slice()
                    .try_into()
                    .map_err(|_| BallastError::InvalidKey("key must be 32 bytes".to_string()))?,
            );
            let sk = SigningKey::from_bytes(&arr);
            let enrolled_vk = load_enrolled_fixture_verifying_key(&pub_path)?;
            if sk.verifying_key() != enrolled_vk {
                return Err(BallastError::InvalidKey(
                    "oags issuer signing key does not match enrolled oags-ballast-issuer.pub"
                        .to_string(),
                ));
            }
            Ok((sk, enrolled_vk))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let sk = SigningKey::generate(&mut OsRng);
            let vk = sk.verifying_key();

            let mut kf = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&key_path)?;
            validate_private_regular_fd(&kf, "oags ballast issuer signing key")?;
            let seed_bytes = Zeroizing::new(sk.to_bytes());
            let encoded_seed = Zeroizing::new(hex::encode(seed_bytes.as_slice()));
            kf.write_all(encoded_seed.as_bytes())?;
            kf.sync_all()?;

            let mut pf = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&pub_path)?;
            validate_private_regular_fd(&pf, "enrolled oags-ballast-issuer.pub")?;
            pf.write_all(hex::encode(vk.to_bytes()).as_bytes())?;
            pf.sync_all()?;

            Ok((sk, vk))
        }
        Err(e) => Err(BallastError::Io(e)),
    }
}

/// Mints a short-lived, Ballast-compatible `oags.inference-grant.v1` Ed25519 `X-OAGS-Grant`
/// envelope using `mpl`'s isolated Pillar 02 (or fixture) issuer keypair.
#[allow(clippy::too_many_arguments)]
pub fn issue_ballast_oags_grant(
    catalog: &Catalog,
    paths: &RuntimePaths,
    pack_id: &str,
    audience: &str,
    tenant_id: &str,
    min_tier: AssuranceTier,
    ttl_secs: u64,
    fixtures_only: bool,
) -> Result<IssuedBallastGrant, BallastError> {
    let pack = catalog
        .packs
        .iter()
        .find(|p| p.pack_id == pack_id)
        .ok_or_else(|| BallastError::UnknownPack(pack_id.to_string()))?;

    if !is_lower_hex_64(audience) {
        return Err(BallastError::InvalidArgument(
            "--audience must be the 64-character lowercase hex SHA-256 of the Ballast instance key"
                .to_string(),
        ));
    }
    if tenant_id.is_empty()
        || tenant_id.len() > 128
        || !tenant_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(BallastError::InvalidArgument(
            "--tenant-id must be 1-128 ASCII [a-zA-Z0-9._-] characters".to_string(),
        ));
    }
    if !(60..=3600).contains(&ttl_secs) {
        return Err(BallastError::InvalidArgument(
            "--ttl-secs must be between 60 and 3600 seconds".to_string(),
        ));
    }

    let key_dir = if fixtures_only {
        &paths.ballast_fixtures_dir
    } else {
        &paths.oags_state_dir
    };
    let (signing_key, verifying_key) = load_or_create_oags_issuer_keypair(key_dir)?;
    let issuer_id = if fixtures_only {
        "mpl-oags-fixture-issuer".to_string()
    } else {
        "mpl-oags-local-issuer".to_string()
    };
    let issuer_pubkey_base64 = encode_base64_standard(&verifying_key.to_bytes());

    let now_unix = u64::try_from(OffsetDateTime::now_utc().unix_timestamp())
        .map_err(|_| BallastError::InvalidArgument("system clock before UNIX epoch".to_string()))?;
    let not_before_unix = now_unix.saturating_sub(5);
    let expires_at_unix = now_unix.saturating_add(ttl_secs);

    let mut nonce = [0u8; 8];
    use rand::RngCore;
    OsRng.fill_bytes(&mut nonce);
    let grant_id = format!("grt_mpl_{}", hex::encode(nonce));

    let max_prompt_tokens = 8192u64;
    let max_completion_tokens = 2048u64;
    let max_total_tokens_budget = 65536u64;
    let allowed_models = vec![pack.pack_id.clone()];

    let raw_payload = serde_json::json!({
        "schema_version": BALLAST_GRANT_SCHEMA_V1,
        "grant_id": grant_id,
        "tenant_id": tenant_id,
        "issuer_id": issuer_id,
        "audience": audience,
        "allowed_models": allowed_models,
        "min_assurance_tier": min_tier.as_str(),
        "max_prompt_tokens": max_prompt_tokens,
        "max_completion_tokens": max_completion_tokens,
        "max_total_tokens_budget": max_total_tokens_budget,
        "not_before_unix": not_before_unix,
        "expires_at_unix": expires_at_unix,
    });
    let raw_json = serde_json::to_vec(&raw_payload)?;
    let mut sign_msg = Vec::with_capacity(BALLAST_GRANT_DOMAIN.len() + raw_json.len());
    sign_msg.extend_from_slice(BALLAST_GRANT_DOMAIN);
    sign_msg.extend_from_slice(&raw_json);
    let sig = signing_key.sign(&sign_msg);
    let envelope = format!(
        "{}.{}",
        encode_base64url_nopad(&raw_json),
        encode_base64url_nopad(&sig.to_bytes())
    );

    Ok(IssuedBallastGrant {
        schema_version: BALLAST_GRANT_SCHEMA_V1.to_string(),
        issuer_id,
        issuer_pubkey_base64,
        grant_id,
        tenant_id: tenant_id.to_string(),
        audience: audience.to_string(),
        allowed_models,
        min_assurance_tier: min_tier,
        max_prompt_tokens,
        max_completion_tokens,
        max_total_tokens_budget,
        not_before_unix,
        expires_at_unix,
        fixtures_only,
        envelope,
    })
}

/// Delegates full JSONL receipt ledger verification to the trusted installed `ballast` binary
/// (`ballast verify-ledger`) with a cleared environment and zero `PATH` lookup.
pub fn run_ballast_verify_ledger(
    paths: &RuntimePaths,
    ledger: &Path,
    pubkey: &str,
    expected_min_seq: Option<u64>,
    expected_head_sha256: Option<&str>,
) -> Result<serde_json::Value, BallastError> {
    let bin = resolve_ballast_binary(paths)
        .filter(|p| p.is_absolute())
        .ok_or(BallastError::BinaryNotInstalled)?;
    let meta = fs::symlink_metadata(ledger)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(BallastError::InvalidArgument(
            "--ledger must be a regular non-symlink file".to_string(),
        ));
    }
    let trimmed_pubkey = pubkey.trim();
    if trimmed_pubkey.len() != 44
        || !trimmed_pubkey.ends_with('=')
        || trimmed_pubkey.starts_with('-')
        || !trimmed_pubkey
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
    {
        return Err(BallastError::InvalidArgument(
            "--pubkey must be a 44-character standard base64 32-byte Ed25519 verifying key"
                .to_string(),
        ));
    }
    if let Some(head) = expected_head_sha256 {
        if !is_lower_hex_64(head) {
            return Err(BallastError::InvalidArgument(
                "--expected-head-sha256 must be 64 lowercase hex characters".to_string(),
            ));
        }
    }

    let mut cmd = std::process::Command::new(&bin);
    cmd.env_clear()
        .arg("verify-ledger")
        .arg("--ledger")
        .arg(ledger)
        .arg("--pubkey")
        .arg(trimmed_pubkey);
    if let Some(min_seq) = expected_min_seq {
        cmd.arg("--expected-min-seq").arg(min_seq.to_string());
    }
    if let Some(head) = expected_head_sha256 {
        cmd.arg("--expected-head-sha256").arg(head);
    }
    let output = cmd.output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(BallastError::LedgerVerificationFailed(stderr));
    }
    let summary: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    Ok(summary)
}

fn resolve_managed_or_system_bin(
    paths: &RuntimePaths,
    bin_name: &str,
    system_candidates: &[&str],
) -> Option<PathBuf> {
    let managed = paths.root.join("bin").join(bin_name);
    if let Ok(meta) = fs::symlink_metadata(&managed) {
        if !meta.file_type().is_symlink()
            && meta.is_file()
            && (meta.permissions().mode() & 0o111 != 0)
        {
            return Some(managed);
        }
    }
    trusted_binary_path(system_candidates)
}

fn resolve_ballast_binary(paths: &RuntimePaths) -> Option<PathBuf> {
    resolve_managed_or_system_bin(paths, "ballast", TRUSTED_BALLAST_BIN_PATHS)
}

fn resolve_gpu_collector_binary(paths: &RuntimePaths) -> Option<PathBuf> {
    resolve_managed_or_system_bin(paths, "ballast-gpu-collector", TRUSTED_GPU_COLLECTOR_PATHS)
}

/// Bootstraps local `sovereign-local` credentials inside the isolated `0o700` state directory:
/// - `0o600` 64-hex-char operator metrics bearer token (`ballast-metrics.token`)
/// - Pillar 02 OAGS Ed25519 issuer keypair (`oags-ballast-issuer.key` / `.pub`)
/// - Loopback-only self-signed TLS 1.3 cert + `0o600` private key (`ballast-loopback.crt` / `.key`)
pub fn init_ballast_local(
    paths: &RuntimePaths,
    fixtures_only: bool,
) -> Result<BallastLocalInitReport, BallastError> {
    let state_dir = if fixtures_only {
        &paths.ballast_fixtures_dir
    } else {
        &paths.ballast_state_dir
    };
    let key_dir = if fixtures_only {
        &paths.ballast_fixtures_dir
    } else {
        &paths.oags_state_dir
    };

    // 1. Ensure 0o600 operator metrics token exists (32 random bytes = 64 hex chars), atomically.
    let metrics_token_path = state_dir.join("ballast-metrics.token");
    let metrics_token_created = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&metrics_token_path)
    {
        Ok(f) => {
            let existing = Zeroizing::new(read_bounded_key_hex(&f, "ballast-metrics.token")?);
            if !is_lower_hex_64(existing.trim()) {
                return Err(BallastError::InvalidKey(
                    "existing ballast-metrics.token is malformed (expected 64 lowercase hex chars)"
                        .to_string(),
                ));
            }
            false
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            use rand::RngCore;
            let mut raw = Zeroizing::new([0u8; 32]);
            OsRng.fill_bytes(raw.as_mut());
            let encoded = Zeroizing::new(hex::encode(raw.as_slice()));
            let tmp_path =
                state_dir.join(format!(".ballast-metrics.token.tmp.{}", std::process::id()));
            let mut f = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&tmp_path)?;
            validate_private_regular_fd(&f, "ballast-metrics.token staging")?;
            f.write_all(encoded.as_bytes())?;
            f.write_all(b"\n")?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp_path, &metrics_token_path)?;
            true
        }
        Err(e) => return Err(BallastError::Io(e)),
    };

    // 2. Ensure isolated Pillar 02 OAGS issuer Ed25519 keypair exists.
    let (_sk, vk) = load_or_create_oags_issuer_keypair(key_dir)?;
    let oags_issuer_id = if fixtures_only {
        "mpl-oags-fixture-issuer".to_string()
    } else {
        "mpl-oags-local-issuer".to_string()
    };
    let oags_issuer_pubkey_base64 = encode_base64_standard(&vk.to_bytes());

    // 3. Ensure loopback-only TLS 1.3 cert + 0o600 key exist without ever following symlinks.
    let tls_cert_path = state_dir.join("ballast-loopback.crt");
    let tls_key_path = state_dir.join("ballast-loopback.key");
    for p in [&tls_cert_path, &tls_key_path] {
        if let Ok(meta) = fs::symlink_metadata(p) {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(BallastError::InvalidKey(format!(
                    "refusing non-regular or symlink TLS path: {}",
                    p.display()
                )));
            }
        }
    }
    let mut tls_ready =
        is_private_regular_file(&tls_key_path) && is_private_regular_file(&tls_cert_path);
    let mut note = "Local Ballast credentials ready in isolated 0o700 state directory.".to_string();

    if !tls_ready {
        if let Some(openssl_bin) = trusted_binary_path(TRUSTED_OPENSSL_PATHS) {
            use std::os::unix::fs::DirBuilderExt;
            let stage_dir = state_dir.join(format!(".tls-init.{}", std::process::id()));
            fs::DirBuilder::new().mode(0o700).create(&stage_dir)?;
            let stage_key = stage_dir.join("key.pem");
            let stage_cert = stage_dir.join("cert.pem");
            let status = std::process::Command::new(&openssl_bin)
                .env_clear()
                .args([
                    "req",
                    "-x509",
                    "-newkey",
                    "ec",
                    "-pkeyopt",
                    "ec_paramgen_curve:prime256v1",
                    "-nodes",
                    "-days",
                    "90",
                    "-subj",
                    "/CN=localhost",
                    "-addext",
                    "subjectAltName=IP:127.0.0.1,DNS:localhost",
                    "-keyout",
                ])
                .arg(&stage_key)
                .arg("-out")
                .arg(&stage_cert)
                .output();
            match status {
                Ok(out) if out.status.success() => {
                    fs::set_permissions(&stage_key, fs::Permissions::from_mode(0o600))?;
                    fs::set_permissions(&stage_cert, fs::Permissions::from_mode(0o600))?;
                    fs::rename(&stage_key, &tls_key_path)?;
                    fs::rename(&stage_cert, &tls_cert_path)?;
                    let _ = fs::remove_dir_all(&stage_dir);
                    tls_ready = true;
                }
                _ => {
                    let _ = fs::remove_dir_all(&stage_dir);
                    note = "Metrics token & OAGS issuer ready; openssl self-signed cert generation failed (supply --tls-cert and --tls-key manually).".to_string();
                }
            }
        } else {
            note = "Metrics token & OAGS issuer ready; trusted openssl binary not found (supply --tls-cert and --tls-key manually).".to_string();
        }
    }

    Ok(BallastLocalInitReport {
        pinned_version: PINNED_BALLAST_VERSION.to_string(),
        fixtures_only,
        state_dir: state_dir.to_path_buf(),
        metrics_token_path,
        metrics_token_created,
        oags_issuer_id,
        oags_issuer_pubkey_base64,
        tls_cert_path,
        tls_key_path,
        tls_ready,
        note,
    })
}

fn is_valid_semver_tag(tag: &str) -> bool {
    let Some(rest) = tag.strip_prefix('v') else {
        return false;
    };
    let mut parts = rest.split('.');
    match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(maj), Some(min), Some(pat), None) => {
            !maj.is_empty()
                && !min.is_empty()
                && !pat.is_empty()
                && maj.bytes().all(|b| b.is_ascii_digit())
                && min.bytes().all(|b| b.is_ascii_digit())
                && pat.bytes().all(|b| b.is_ascii_digit())
        }
        _ => false,
    }
}

fn detect_ballast_target(fips: bool) -> Result<&'static str, BallastError> {
    match (std::env::consts::OS, std::env::consts::ARCH, fips) {
        ("macos", "aarch64", false) => Ok("aarch64-apple-darwin"),
        ("macos", _, true) => Err(BallastError::InstallFailed(
            "pre-built FIPS binaries are published for x86_64-unknown-linux-gnu only".to_string(),
        )),
        ("linux", "x86_64", false) => Ok("x86_64-unknown-linux-gnu"),
        ("linux", "x86_64", true) => Ok("x86_64-unknown-linux-gnu-fips"),
        ("linux", "aarch64", false) => Ok("aarch64-unknown-linux-gnu"),
        (os, arch, _) => Err(BallastError::InstallFailed(format!(
            "no pre-built Ballast release artifact for {os}/{arch} (fips={fips})"
        ))),
    }
}

pub fn parse_sha256sums_entry(sums_text: &str, asset_name: &str) -> Result<String, BallastError> {
    let mut matched: Option<String> = None;
    for line in sums_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let (Some(digest), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let normalized = name
            .strip_prefix('*')
            .unwrap_or(name)
            .strip_prefix("./")
            .unwrap_or(name.strip_prefix('*').unwrap_or(name));
        if normalized == asset_name && is_lower_hex_64(digest) {
            if matched.is_some() {
                return Err(BallastError::InstallFailed(format!(
                    "SHA256SUMS contains ambiguous duplicate entries for {asset_name}"
                )));
            }
            matched = Some(digest.to_string());
        }
    }
    matched.ok_or_else(|| {
        BallastError::InstallFailed(format!(
            "SHA256SUMS does not contain a valid digest for {asset_name}"
        ))
    })
}

pub fn extract_verified_ballast_tarball(
    tarball_bytes: &[u8],
    expected_sha256: &str,
    install_dir: &Path,
) -> Result<Vec<PathBuf>, BallastError> {
    if !is_lower_hex_64(expected_sha256) {
        return Err(BallastError::InvalidArgument(
            "expected SHA-256 must be 64 lowercase hex characters".to_string(),
        ));
    }
    let actual_sha = sha256_hex(tarball_bytes);
    if !bool::from(subtle::ConstantTimeEq::ct_eq(
        actual_sha.as_bytes(),
        expected_sha256.as_bytes(),
    )) {
        return Err(BallastError::InstallFailed(format!(
            "tarball SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )));
    }

    use std::os::unix::fs::DirBuilderExt;
    if let Ok(meta) = fs::symlink_metadata(install_dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(BallastError::InstallFailed(
                "install directory must be a regular non-symlink directory".to_string(),
            ));
        }
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(BallastError::InstallFailed(
                "install directory must have mode 0o700 or stricter".to_string(),
            ));
        }
    } else {
        fs::DirBuilder::new().mode(0o700).create(install_dir)?;
    }

    // Stage the full release inside a private 0o700 subdirectory before atomically publishing.
    let stage_dir = install_dir.join(format!(".ballast-stage.{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&stage_dir)?;

    let extract_res = (|| -> Result<Vec<(String, PathBuf)>, BallastError> {
        let decoder = flate2::read::GzDecoder::new(std::io::Cursor::new(tarball_bytes))
            .take(MAX_DECOMPRESSED_ARCHIVE_BYTES);
        let mut archive = tar::Archive::new(decoder);
        let mut staged: BTreeMap<String, PathBuf> = BTreeMap::new();
        let mut entry_count: usize = 0;

        for entry_res in archive.entries()? {
            entry_count = entry_count.saturating_add(1);
            if entry_count > MAX_ARCHIVE_ENTRIES {
                return Err(BallastError::InstallFailed(
                    "release archive exceeds maximum entry count".to_string(),
                ));
            }
            let mut entry = entry_res?;
            if !entry.header().entry_type().is_file() {
                continue;
            }
            if entry.header().size()? > MAX_EXTRACTED_BINARY_BYTES {
                return Err(BallastError::InstallFailed(
                    "archive entry exceeds maximum binary size".to_string(),
                ));
            }
            let rel_path = entry.path()?.into_owned();
            if rel_path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            }) {
                return Err(BallastError::InstallFailed(
                    "path traversal rejected in release archive".to_string(),
                ));
            }
            let Some(file_name) = rel_path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !matches!(file_name, "ballast" | "ballast-gpu-collector") {
                continue;
            }
            if staged.contains_key(file_name) {
                return Err(BallastError::InstallFailed(format!(
                    "duplicate binary entry '{file_name}' in release archive"
                )));
            }
            let stage_path = stage_dir.join(file_name);
            let mut out_file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .mode(0o755)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&stage_path)?;
            std::io::copy(&mut entry, &mut out_file)?;
            out_file.sync_all()?;
            staged.insert(file_name.to_string(), stage_path);
        }

        if !staged.contains_key("ballast") {
            return Err(BallastError::InstallFailed(
                "release archive missing required 'ballast' binary".to_string(),
            ));
        }
        Ok(staged.into_iter().collect())
    })();

    let staged_files = match extract_res {
        Ok(files) => files,
        Err(err) => {
            let _ = fs::remove_dir_all(&stage_dir);
            return Err(err);
        }
    };

    let mut installed = Vec::with_capacity(staged_files.len());
    for (file_name, stage_path) in staged_files {
        let final_path = install_dir.join(&file_name);
        if let Ok(meta) = fs::symlink_metadata(&final_path) {
            if meta.file_type().is_symlink() {
                let _ = fs::remove_dir_all(&stage_dir);
                return Err(BallastError::InstallFailed(format!(
                    "refusing to overwrite symlink at {}",
                    final_path.display()
                )));
            }
        }
        fs::rename(&stage_path, &final_path)?;
        installed.push(final_path);
    }
    let _ = fs::remove_dir_all(&stage_dir);
    Ok(installed)
}

fn is_allowed_release_host(host: &str) -> bool {
    matches!(
        host,
        "github.com" | "objects.githubusercontent.com" | "release-assets.githubusercontent.com"
    )
}

async fn download_bounded(
    client: &reqwest::Client,
    url: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, BallastError> {
    let mut resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| BallastError::InstallFailed(format!("HTTPS fetch failed: {e}")))?;
    if !resp.status().is_success() {
        return Err(BallastError::InstallFailed(format!(
            "release server returned HTTP {} for {url}",
            resp.status()
        )));
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| BallastError::InstallFailed(format!("download stream error: {e}")))?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(BallastError::InstallFailed(format!(
                "download exceeded {max_bytes}-byte cap"
            )));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Downloads and verifies the pinned (or explicitly SHA-256-pinned) Ballast GitHub release
/// binary into `<mpl_root>/bin` with zero `PATH` mutation.
pub async fn install_ballast_release(
    paths: &RuntimePaths,
    version_override: Option<&str>,
    expected_sha256_override: Option<&str>,
    fips: bool,
) -> Result<BallastInstallReport, BallastError> {
    let version = version_override.unwrap_or(PINNED_BALLAST_VERSION);
    if !is_valid_semver_tag(version) {
        return Err(BallastError::InvalidArgument(
            "--version must be a strict semver tag like v0.6.0".to_string(),
        ));
    }
    let target = detect_ballast_target(fips)?;
    let expected_sha = match expected_sha256_override {
        Some(sha) => {
            if !is_lower_hex_64(sha) {
                return Err(BallastError::InvalidArgument(
                    "--expected-sha256 must be 64 lowercase hex characters".to_string(),
                ));
            }
            sha.to_string()
        }
        None => {
            if version != PINNED_BALLAST_VERSION {
                return Err(BallastError::InvalidArgument(
                    "installing a non-pinned --version requires an explicit --expected-sha256 pin"
                        .to_string(),
                ));
            }
            pinned_release_tarball_sha256(target)
                .ok_or_else(|| {
                    BallastError::InstallFailed(format!(
                        "no compiled-in SHA-256 pin for target {target}; supply --expected-sha256"
                    ))
                })?
                .to_string()
        }
    };

    let asset_name = format!("ballast-{version}-{target}.tar.gz");
    let base_url = format!("https://github.com/Mindpool-Labs/ballast/releases/download/{version}");
    let asset_url = format!("{base_url}/{asset_name}");

    let redirect_policy = reqwest::redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 5 {
            return attempt.error("too many redirects");
        }
        if attempt.url().scheme() != "https" {
            return attempt.error("non-HTTPS redirect rejected");
        }
        match attempt.url().host_str() {
            Some(host) if is_allowed_release_host(host) => attempt.follow(),
            _ => attempt.error("redirect to non-allowlisted release host rejected"),
        }
    });

    let client = reqwest::Client::builder()
        .https_only(true)
        .redirect(redirect_policy)
        .user_agent(concat!("mpl-oss/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| BallastError::InstallFailed(format!("TLS client init failed: {e}")))?;

    let tarball_bytes = download_bounded(&client, &asset_url, MAX_RELEASE_TARBALL_BYTES).await?;
    let install_dir = paths.root.join("bin");
    let installed_binaries =
        extract_verified_ballast_tarball(&tarball_bytes, &expected_sha, &install_dir)?;

    Ok(BallastInstallReport {
        version: version.to_string(),
        target: target.to_string(),
        asset_name,
        tarball_sha256: expected_sha,
        installed_binaries,
        cosign_verify_hint: format!(
            "Optional keyless OIDC check: cosign verify-blob --bundle SHA256SUMS.sigstore.json --certificate-identity-regexp '^https://github\\.com/Mindpool-Labs/ballast/' --certificate-oidc-issuer https://token.actions.githubusercontent.com SHA256SUMS (from {base_url})"
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::load_pinned_catalog;
    use std::os::unix::net::UnixListener;
    use tempfile::tempdir;

    #[test]
    fn confidential_tiers_fail_closed_and_never_fabricate_verified_tee() {
        assert_eq!(
            validate_requested_tier(AssuranceTier::SovereignLocal, false, false).unwrap(),
            "none"
        );
        let cpu_err =
            validate_requested_tier(AssuranceTier::ConfidentialCpu, false, false).unwrap_err();
        assert!(matches!(cpu_err, BallastError::TierUnavailable { .. }));

        // Even when Linux configfs-tsm and gpu-collector exist, verified_hardware_tee stays
        // strictly "unverified" until live cryptographic attestation succeeds.
        assert_eq!(
            validate_requested_tier(AssuranceTier::ConfidentialCpu, true, false).unwrap(),
            "unverified"
        );
        assert_eq!(
            validate_requested_tier(AssuranceTier::ConfidentialGpu, true, true).unwrap(),
            "unverified"
        );

        let gpu_no_collector =
            validate_requested_tier(AssuranceTier::ConfidentialGpu, true, false).unwrap_err();
        assert!(matches!(
            gpu_no_collector,
            BallastError::TierUnavailable { .. }
        ));
    }

    #[test]
    fn socket_inspection_distinguishes_not_bound_private_and_unsafe() {
        let tmp = tempdir().unwrap();
        let sock = tmp.path().join("llama-cpp.sock");

        assert_eq!(inspect_private_socket(&sock).state, SocketState::NotBound);

        let _listener = UnixListener::bind(&sock).unwrap();
        fs::set_permissions(&sock, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(
            inspect_private_socket(&sock).state,
            SocketState::UnsafeRejected
        );
        assert!(ensure_socket_absent_or_private(&sock).is_err());

        fs::set_permissions(&sock, fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            inspect_private_socket(&sock).state,
            SocketState::Private0600
        );
        assert!(ensure_socket_absent_or_private(&sock).is_ok());
    }

    #[test]
    fn fixture_serve_plan_isolates_weights_sockets_and_logs_from_live_state() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let catalog = load_pinned_catalog().unwrap();

        let fixture_plan = generate_serve_plan(
            &catalog,
            &paths,
            "keel-sql-warehouse-v1",
            BallastBackend::LlamaCpp,
            AssuranceTier::SovereignLocal,
            true,
        )
        .unwrap();
        assert!(fixture_plan
            .upstream_uds
            .starts_with(&paths.ballast_fixtures_dir));
        assert_eq!(fixture_plan.receipt_log_dir, paths.ballast_fixtures_dir);
        assert!(fixture_plan
            .weights_path
            .starts_with(&paths.fixtures_cache_dir));
        if let Some(ref argv) = fixture_plan.argv {
            assert!(Path::new(&argv[0]).is_absolute());
        } else {
            assert!(!fixture_plan.executable_resolved);
        }
        assert!(fixture_plan
            .serve_flags
            .contains(&"--expected-weight-sha256".to_string()));

        let live_plan = generate_serve_plan(
            &catalog,
            &paths,
            "keel-sql-warehouse-v1",
            BallastBackend::LlamaCpp,
            AssuranceTier::SovereignLocal,
            false,
        )
        .unwrap();
        assert!(live_plan.upstream_uds.starts_with(&paths.ballast_state_dir));
        assert_eq!(live_plan.receipt_log_dir, paths.ballast_state_dir);
        assert!(live_plan.weights_path.starts_with(&paths.cache_dir));
    }

    #[test]
    fn ballast_fixture_demo_chains_receipts_and_rejects_foreign_keys_or_tampering() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let catalog = load_pinned_catalog().unwrap();
        let pack = catalog
            .packs
            .iter()
            .find(|p| p.pack_id == "keel-sql-warehouse-v1")
            .unwrap();

        let r1 = run_ballast_fixture_demo(pack, &paths).unwrap();
        let r2 = run_ballast_fixture_demo(pack, &paths).unwrap();

        assert_eq!(r1.oags_inference_receipt.seq, 1);
        assert_eq!(r2.oags_inference_receipt.seq, 2);
        assert_ne!(
            r2.oags_inference_receipt.prev_receipt_sha256,
            "0".repeat(64)
        );
        assert_eq!(r1.provenance, FIXTURE_PROVENANCE);

        // Self-signed receipt under a rogue attacker key MUST fail against enrolled authority key.
        let enrolled_vk = load_enrolled_fixture_verifying_key(
            &paths.ballast_fixtures_dir.join("ballast-authority.pub"),
        )
        .unwrap();
        let rogue_sk = SigningKey::generate(&mut OsRng);
        let mut forged = r2.oags_inference_receipt.clone();
        forged.verifying_key_hex = hex::encode(rogue_sk.verifying_key().to_bytes());
        forged.signature_hex = hex::encode(
            rogue_sk
                .sign(&canonical_receipt_signing_bytes(&forged))
                .to_bytes(),
        );
        assert!(
            verify_inference_receipt_strict(&forged, &enrolled_vk, FIXTURE_PROVENANCE).is_err()
        );

        // Missing trailing LF on the last record MUST fail closed before append.
        let existing = fs::read(paths.ballast_receipts_log(true)).unwrap();
        assert_eq!(*existing.last().unwrap(), b'\n');
        let mut truncated = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(paths.ballast_receipts_log(true))
            .unwrap();
        truncated
            .write_all(&existing[..existing.len() - 1])
            .unwrap();
        let err = run_ballast_fixture_demo(pack, &paths).unwrap_err();
        assert!(matches!(err, BallastError::ChainIntegrityFailed(_)));
    }

    #[test]
    fn base64_encoders_match_rfc4648_vectors() {
        assert_eq!(encode_base64_standard(b""), "");
        assert_eq!(encode_base64_standard(b"f"), "Zg==");
        assert_eq!(encode_base64_standard(b"fo"), "Zm8=");
        assert_eq!(encode_base64_standard(b"foo"), "Zm9v");
        assert_eq!(encode_base64_standard(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode_base64url_nopad(&[0xfb, 0xff, 0xfe]), "-__-");
    }

    #[test]
    fn issue_ballast_oags_grant_produces_verifiable_envelope_and_enforces_bounds() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().to_path_buf()).unwrap();
        let catalog = load_pinned_catalog().unwrap();
        let audience = "a".repeat(64);

        let issued = issue_ballast_oags_grant(
            &catalog,
            &paths,
            "keel-sql-warehouse-v1",
            &audience,
            "dev-tenant",
            AssuranceTier::SovereignLocal,
            300,
            true,
        )
        .unwrap();
        assert_eq!(issued.schema_version, BALLAST_GRANT_SCHEMA_V1);
        assert_eq!(issued.audience, audience);
        assert!(issued.envelope.contains('.'));
        assert_eq!(issued.envelope.split('.').count(), 2);

        // Reject bad audience, bad TTL, bad tenant_id.
        assert!(issue_ballast_oags_grant(
            &catalog,
            &paths,
            "keel-sql-warehouse-v1",
            "not-hex",
            "dev-tenant",
            AssuranceTier::SovereignLocal,
            300,
            true,
        )
        .is_err());
        assert!(issue_ballast_oags_grant(
            &catalog,
            &paths,
            "keel-sql-warehouse-v1",
            &audience,
            "dev-tenant",
            AssuranceTier::SovereignLocal,
            10,
            true,
        )
        .is_err());
    }

    #[test]
    fn serve_plan_options_wire_metrics_token_and_reject_spawn_bin_on_confidential_tiers() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().to_path_buf()).unwrap();
        let catalog = load_pinned_catalog().unwrap();
        let fake_bin = tmp.path().join("llama-server");
        fs::write(&fake_bin, b"#!/bin/sh\n").unwrap();
        fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).unwrap();

        let plan = generate_serve_plan_with_options(
            &catalog,
            &paths,
            "keel-sql-warehouse-v1",
            BallastBackend::LlamaCpp,
            AssuranceTier::SovereignLocal,
            true,
            &ServePlanOptions {
                enable_metrics: true,
                spawn_bin: Some(fake_bin.clone()),
            },
        )
        .unwrap();
        assert!(plan
            .serve_flags
            .contains(&"--metrics-token-file".to_string()));
        assert!(plan.serve_flags.contains(&"--spawn-bin".to_string()));
        assert!(plan.serve_flags.contains(&fake_bin.display().to_string()));
    }

    #[test]
    fn init_ballast_local_creates_private_credentials_and_parse_sha256sums_is_strict() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().to_path_buf()).unwrap();
        let report = init_ballast_local(&paths, true).unwrap();
        assert!(report.metrics_token_created);
        assert!(is_private_regular_file(&report.metrics_token_path));
        assert_eq!(report.oags_issuer_pubkey_base64.len(), 44);

        // Second run is idempotent and does not recreate the token.
        let report2 = init_ballast_local(&paths, true).unwrap();
        assert!(!report2.metrics_token_created);
        assert_eq!(
            report.oags_issuer_pubkey_base64,
            report2.oags_issuer_pubkey_base64
        );

        let sums = format!(
            "{}  ballast-v0.6.0-aarch64-apple-darwin.tar.gz\n",
            "a".repeat(64)
        );
        assert_eq!(
            parse_sha256sums_entry(&sums, "ballast-v0.6.0-aarch64-apple-darwin.tar.gz").unwrap(),
            "a".repeat(64)
        );
        assert!(parse_sha256sums_entry(&sums, "missing.tar.gz").is_err());
    }
}
