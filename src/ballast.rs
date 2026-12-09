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

use crate::runtime_dir::RuntimePaths;
use crate::trust::{sha256_hex, CapabilityPack, Catalog};

pub const PINNED_BALLAST_VERSION: &str = "v0.4.0";
pub const RECEIPT_SCHEMA_V1: &str = "oags.inference-receipt.v1";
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
    pub socket_inspections: BTreeMap<String, SocketInspection>,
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

    let ballast_bin = trusted_binary_path(TRUSTED_BALLAST_BIN_PATHS);
    let gpu_collector = trusted_binary_path(TRUSTED_GPU_COLLECTOR_PATHS);
    let configfs_tsm = linux_configfs_tsm_available();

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
    let pack = catalog
        .packs
        .iter()
        .find(|p| p.pack_id == pack_id)
        .ok_or_else(|| BallastError::UnknownPack(pack_id.to_string()))?;

    let gpu_collector_path = trusted_binary_path(TRUSTED_GPU_COLLECTOR_PATHS);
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

    let ballast_bin = trusted_binary_path(TRUSTED_BALLAST_BIN_PATHS).filter(|p| p.is_absolute());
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
        disclaimer: "Install and Cosign/SLSA-verify Ballast v0.4.0 before execution; supply --tls-cert, --tls-key, --oags-issuer-id, and --oags-issuer-pubkey for live serving. verified_hardware_tee stays 'unverified' until live attestation succeeds against PKI/CRL/TeePolicy.".to_string(),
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
}
