use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::Duration;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use time::OffsetDateTime;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use zeroize::Zeroizing;

use crate::runtime_dir::RuntimePaths;
use crate::trust::sha256_hex;

const SOCKET_IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_SOCKET_RESPONSE_BYTES: u64 = 64 * 1024;

#[derive(Debug, Error)]
pub enum OagsError {
    #[error("grant not found: {0}")]
    GrantNotFound(String),
    #[error("grant {0} has already been decided")]
    GrantAlreadyDecided(String),
    #[error("live task-runtime approvals require the CLI (`mpl approve <grant-id>`) over the 0o600 Unix socket")]
    LiveApprovalForbiddenInBrowser,
    #[error("live task-runtime authority socket unavailable or invalid at {0}; start task-runtime or pass --fixtures-only")]
    LiveAuthorityUnavailable(PathBuf),
    #[error("enrolled authority public key missing or invalid at {0}")]
    AuthorityKeyMissing(PathBuf),
    #[error("live authority rejected request: {0}")]
    AuthorityRejected(String),
    #[error("evidence signature verification failed: {0}")]
    EvidenceVerification(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrantStatus {
    Pending,
    Approved,
    Denied,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopedGrant {
    pub grant_id: String,
    pub task_id: String,
    pub capability: String,
    pub resource_scope: String,
    pub status: GrantStatus,
    pub is_fixture: bool,
    pub cli_command: String,
    pub created_at: String,
}

/// Complete canonical decision payload signed by the authority Ed25519 key.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidencePayloadV1 {
    pub schema_version: u32,
    pub task_id: String,
    pub grant_id: String,
    pub capability: String,
    pub resource_scope: String,
    pub decision: String,
    pub is_fixture: bool,
    pub nonce: Option<String>,
    pub timestamp: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceManifest {
    pub payload: EvidencePayloadV1,
    pub payload_sha256: String,
    pub signer_pubkey_hex: String,
    pub signature_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OagsProfileStatus {
    pub pillar: String,
    pub state_dir: PathBuf,
    pub socket: PathBuf,
    pub evidence_log: PathBuf,
    pub fixtures_only: bool,
}

pub fn profile_status(paths: &RuntimePaths, fixtures_only: bool) -> OagsProfileStatus {
    OagsProfileStatus {
        pillar: "oags".to_string(),
        state_dir: paths.oags_state_dir.clone(),
        socket: paths.oags_socket("task-runtime"),
        evidence_log: paths.oags_evidence_log(),
        fixtures_only,
    }
}

fn fixture_grants_path(paths: &RuntimePaths) -> PathBuf {
    paths.oags_fixtures_dir.join("grants.json")
}

fn fixture_evidence_log(paths: &RuntimePaths) -> PathBuf {
    paths.oags_fixtures_dir.join("oags-fixture-evidence.jsonl")
}

fn fixture_authority_key_path(paths: &RuntimePaths) -> PathBuf {
    paths.oags_fixtures_dir.join("fixture-authority.key")
}

pub fn fixture_authority_pubkey_path(paths: &RuntimePaths) -> PathBuf {
    paths.oags_fixtures_dir.join("authority.pub")
}

pub fn live_authority_pubkey_path(paths: &RuntimePaths) -> PathBuf {
    paths.oags_state_dir.join("authority.pub")
}

/// Reads an independently enrolled 32-byte Ed25519 verifying key (64-char hex) from `path`.
pub fn load_enrolled_verifying_key(path: &Path) -> Result<VerifyingKey, OagsError> {
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|_| OagsError::AuthorityKeyMissing(path.to_path_buf()))?;
    let meta = f.metadata()?;
    if !meta.file_type().is_file() || meta.nlink() != 1 || meta.len() > 256 {
        return Err(OagsError::AuthorityKeyMissing(path.to_path_buf()));
    }
    let mut text = String::new();
    f.read_to_string(&mut text)?;
    let bytes =
        hex::decode(text.trim()).map_err(|_| OagsError::AuthorityKeyMissing(path.to_path_buf()))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| OagsError::AuthorityKeyMissing(path.to_path_buf()))?;
    VerifyingKey::from_bytes(&arr).map_err(|_| OagsError::AuthorityKeyMissing(path.to_path_buf()))
}

/// Loads or exclusively initializes the enrolled fixture-mode authority Ed25519 keypair (`0o600`),
/// publishing its public key to `oags-fixtures/authority.pub` without clobbering an existing key.
pub fn load_or_create_fixture_authority_key(paths: &RuntimePaths) -> Result<SigningKey, OagsError> {
    let key_path = fixture_authority_key_path(paths);
    let pub_path = fixture_authority_pubkey_path(paths);

    // Attempt exclusive creation first so concurrent callers never overwrite each other's key.
    let mut csprng = OsRng;
    let candidate = SigningKey::generate(&mut csprng);
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&key_path)
    {
        Ok(mut f) => {
            f.write_all(&candidate.to_bytes())?;
            f.sync_all()?;
            drop(f);
            let pub_hex = hex::encode(candidate.verifying_key().to_bytes());
            let mut pf = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&pub_path)?;
            pf.write_all(pub_hex.as_bytes())?;
            pf.sync_all()?;
            Ok(candidate)
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let mut f = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&key_path)?;
            let meta = f.metadata()?;
            if !meta.file_type().is_file() || meta.nlink() != 1 {
                return Err(OagsError::EvidenceVerification(
                    "fixture authority key must be an unshared regular file".into(),
                ));
            }
            let mut raw = Zeroizing::new(Vec::new());
            f.read_to_end(&mut raw)?;
            let arr: [u8; 32] = raw.as_slice().try_into().map_err(|_| {
                OagsError::EvidenceVerification("invalid authority key length".into())
            })?;
            Ok(SigningKey::from_bytes(&arr))
        }
        Err(e) => Err(OagsError::Io(e)),
    }
}

/// Returns default synthetic fixture grants without mutating disk (side-effect free for GET).
pub fn default_fixture_grants() -> Vec<ScopedGrant> {
    let now = OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string());
    vec![
        ScopedGrant {
            grant_id: "gr-oags-001".to_string(),
            task_id: "task-sql-export-01".to_string(),
            capability: "fs:read_scoped".to_string(),
            resource_scope: "warehouse/reports/q4-summary.parquet".to_string(),
            status: GrantStatus::Pending,
            is_fixture: true,
            cli_command: "mpl approve gr-oags-001 --fixtures-only".to_string(),
            created_at: now.clone(),
        },
        ScopedGrant {
            grant_id: "gr-oags-002".to_string(),
            task_id: "task-evidence-seal-02".to_string(),
            capability: "evidence:sign_ed25519".to_string(),
            resource_scope: "oags/evidence-bundle".to_string(),
            status: GrantStatus::Pending,
            is_fixture: true,
            cli_command: "mpl approve gr-oags-002 --fixtures-only".to_string(),
            created_at: now,
        },
    ]
}

/// Side-effect-free read of fixture grants.
pub fn list_fixture_grants_readonly(paths: &RuntimePaths) -> Result<Vec<ScopedGrant>, OagsError> {
    let store = fixture_grants_path(paths);
    if !store.exists() {
        return Ok(default_fixture_grants());
    }
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(&store)?;
    let meta = f.metadata()?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        return Err(OagsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "fixture grant store must be an unshared regular file",
        )));
    }
    let mut raw = String::new();
    f.read_to_string(&mut raw)?;
    Ok(serde_json::from_str(&raw)?)
}

fn save_fixture_grants_atomic(
    paths: &RuntimePaths,
    grants: &[ScopedGrant],
) -> Result<(), OagsError> {
    let store = fixture_grants_path(paths);
    let tmp = paths
        .oags_fixtures_dir
        .join(format!(".grants-{}.tmp", rand::random::<u64>()));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&tmp)?;
    f.write_all(serde_json::to_string_pretty(grants)?.as_bytes())?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, &store)?;
    Ok(())
}

/// Decides a **fixture** grant in `oags-fixtures/` (NEVER touches live `oags/` state).
/// Uses an exclusive lockfile so concurrent fixture decisions cannot race or produce
/// conflicting signed evidence.
pub fn decide_fixture_grant(
    paths: &RuntimePaths,
    grant_id: &str,
    approve: bool,
    nonce: Option<String>,
) -> Result<(ScopedGrant, EvidenceManifest), OagsError> {
    let lock_path = paths.oags_fixtures_dir.join(".fixture-decision.lock");
    let _lock = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&lock_path)
        .map_err(|_| {
            OagsError::AuthorityRejected("concurrent fixture decision in progress; retry".into())
        })?;
    struct LockGuard(PathBuf);
    impl Drop for LockGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _guard = LockGuard(lock_path);

    let mut grants = list_fixture_grants_readonly(paths)?;
    let Some(grant) = grants.iter_mut().find(|g| g.grant_id == grant_id) else {
        return Err(OagsError::GrantNotFound(grant_id.to_string()));
    };
    if !grant.is_fixture {
        return Err(OagsError::LiveApprovalForbiddenInBrowser);
    }
    if grant.status != GrantStatus::Pending {
        return Err(OagsError::GrantAlreadyDecided(grant_id.to_string()));
    }

    let authority_key = load_or_create_fixture_authority_key(paths)?;
    let payload = EvidencePayloadV1 {
        schema_version: 1,
        task_id: grant.task_id.clone(),
        grant_id: grant.grant_id.clone(),
        capability: grant.capability.clone(),
        resource_scope: grant.resource_scope.clone(),
        decision: if approve {
            "approved".to_string()
        } else {
            "denied".to_string()
        },
        is_fixture: true,
        nonce,
        timestamp: OffsetDateTime::now_utc()
            .format(&time::format_description::well_known::Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string()),
    };
    let manifest = sign_evidence_manifest(&authority_key, payload)?;

    let log_path = fixture_evidence_log(paths);
    let mut log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&log_path)?;
    let meta = log_file.metadata()?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        return Err(OagsError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "evidence log must be an unshared regular file",
        )));
    }
    writeln!(log_file, "{}", serde_json::to_string(&manifest)?)?;
    log_file.sync_all()?;

    grant.status = if approve {
        GrantStatus::Approved
    } else {
        GrantStatus::Denied
    };
    let updated = grant.clone();
    save_fixture_grants_atomic(paths, &grants)?;

    Ok((updated, manifest))
}

#[derive(Debug, Serialize)]
struct LiveAuthorityRpcRequest<'a> {
    action: &'a str,
    grant_id: Option<&'a str>,
    approve: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LiveAuthorityListResponse {
    grants: Vec<ScopedGrant>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LiveAuthorityDecideResponse {
    ok: bool,
    error: Option<String>,
    grant: Option<ScopedGrant>,
    evidence_manifest: Option<EvidenceManifest>,
}

fn validate_live_socket_metadata(sock_path: &Path) -> Result<(), OagsError> {
    let meta = fs::symlink_metadata(sock_path)
        .map_err(|_| OagsError::LiveAuthorityUnavailable(sock_path.to_path_buf()))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_socket() {
        return Err(OagsError::LiveAuthorityUnavailable(sock_path.to_path_buf()));
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        return Err(OagsError::LiveAuthorityUnavailable(sock_path.to_path_buf()));
    }
    Ok(())
}

async fn read_bounded_socket_line(stream: UnixStream) -> Result<String, OagsError> {
    let mut buf = Vec::new();
    let mut limited = stream.take(MAX_SOCKET_RESPONSE_BYTES + 1);
    tokio::time::timeout(SOCKET_IO_TIMEOUT, limited.read_to_end(&mut buf))
        .await
        .map_err(|_| OagsError::AuthorityRejected("task-runtime socket read timed out".into()))??;
    if buf.len() as u64 > MAX_SOCKET_RESPONSE_BYTES {
        return Err(OagsError::AuthorityRejected(
            "task-runtime socket response exceeded 64 KiB cap".into(),
        ));
    }
    let text = String::from_utf8(buf)
        .map_err(|_| OagsError::AuthorityRejected("non-UTF-8 socket response".into()))?;
    Ok(text.lines().next().unwrap_or("").to_string())
}

/// Queries pending grants from the live `task-runtime` `0o600` Unix socket (strictly read-only,
/// bounded read + 5s timeout). Returns `Err` when the live authority is offline or invalid.
pub async fn list_live_grants_over_socket(
    paths: &RuntimePaths,
) -> Result<Vec<ScopedGrant>, OagsError> {
    let sock_path = paths.oags_socket("task-runtime");
    validate_live_socket_metadata(&sock_path)?;

    let mut stream = tokio::time::timeout(SOCKET_IO_TIMEOUT, UnixStream::connect(&sock_path))
        .await
        .map_err(|_| OagsError::LiveAuthorityUnavailable(sock_path.clone()))?
        .map_err(|_| OagsError::LiveAuthorityUnavailable(sock_path.clone()))?;

    let req = serde_json::to_string(&LiveAuthorityRpcRequest {
        action: "list_grants",
        grant_id: None,
        approve: None,
    })?;
    tokio::time::timeout(
        SOCKET_IO_TIMEOUT,
        stream.write_all(format!("{req}\n").as_bytes()),
    )
    .await
    .map_err(|_| OagsError::AuthorityRejected("socket write timed out".into()))??;
    let _ = stream.shutdown().await;

    let line = read_bounded_socket_line(stream).await?;
    let resp: LiveAuthorityListResponse = serde_json::from_str(&line)?;
    Ok(resp.grants)
}

/// Sends a live approval/denial decision strictly over the `0o600` `task-runtime.sock`
/// Unix socket, then verifies the returned Ed25519 receipt against the independently enrolled
/// `<oags_state_dir>/authority.pub`, the requested `grant_id`, the requested `decision`,
/// and `is_fixture == false` before reporting success.
pub async fn decide_live_grant_over_socket(
    paths: &RuntimePaths,
    grant_id: &str,
    approve: bool,
) -> Result<(ScopedGrant, EvidenceManifest), OagsError> {
    let sock_path = paths.oags_socket("task-runtime");
    validate_live_socket_metadata(&sock_path)?;

    // Independently load the enrolled live authority verifying key BEFORE trusting any reply.
    let live_vk = load_enrolled_verifying_key(&live_authority_pubkey_path(paths))?;

    let mut stream = tokio::time::timeout(SOCKET_IO_TIMEOUT, UnixStream::connect(&sock_path))
        .await
        .map_err(|_| OagsError::LiveAuthorityUnavailable(sock_path.clone()))?
        .map_err(|_| OagsError::LiveAuthorityUnavailable(sock_path.clone()))?;

    let req = serde_json::to_string(&LiveAuthorityRpcRequest {
        action: "decide_grant",
        grant_id: Some(grant_id),
        approve: Some(approve),
    })?;
    tokio::time::timeout(
        SOCKET_IO_TIMEOUT,
        stream.write_all(format!("{req}\n").as_bytes()),
    )
    .await
    .map_err(|_| OagsError::AuthorityRejected("socket write timed out".into()))??;
    let _ = stream.shutdown().await;

    let line = read_bounded_socket_line(stream).await?;
    let resp: LiveAuthorityDecideResponse = serde_json::from_str(&line)?;
    if !resp.ok {
        return Err(OagsError::AuthorityRejected(
            resp.error
                .unwrap_or_else(|| "authority denied request".into()),
        ));
    }
    let grant = resp.grant.ok_or_else(|| {
        OagsError::AuthorityRejected("missing grant in authority response".into())
    })?;
    let manifest = resp.evidence_manifest.ok_or_else(|| {
        OagsError::AuthorityRejected("missing evidence_manifest in authority response".into())
    })?;

    // Strictly verify the signed receipt against the enrolled live key AND the requested parameters.
    verify_evidence_manifest(&manifest, &live_vk)?;
    let expected_decision = if approve { "approved" } else { "denied" };
    if grant.grant_id != grant_id
        || grant.is_fixture
        || manifest.payload.grant_id != grant_id
        || manifest.payload.decision != expected_decision
        || manifest.payload.is_fixture
    {
        return Err(OagsError::EvidenceVerification(
            "authority receipt does not match requested live grant_id/decision".into(),
        ));
    }

    Ok((grant, manifest))
}

/// Signs a complete versioned `EvidencePayloadV1` using the enrolled authority Ed25519 key.
pub fn sign_evidence_manifest(
    signing_key: &SigningKey,
    payload: EvidencePayloadV1,
) -> Result<EvidenceManifest, OagsError> {
    if payload.schema_version != 1 {
        return Err(OagsError::EvidenceVerification(format!(
            "unsupported schema_version: {}",
            payload.schema_version
        )));
    }
    let canonical_bytes = serde_json::to_vec(&payload)?;
    let payload_sha256 = sha256_hex(&canonical_bytes);
    let sig = signing_key.sign(&canonical_bytes);
    let verifying_key = signing_key.verifying_key();

    Ok(EvidenceManifest {
        payload,
        payload_sha256,
        signer_pubkey_hex: hex::encode(verifying_key.to_bytes()),
        signature_hex: hex::encode(sig.to_bytes()),
    })
}

/// Verifies an Ed25519 evidence manifest strictly against an **independently obtained**
/// `expected_verifying_key` using `verify_strict`.
pub fn verify_evidence_manifest(
    manifest: &EvidenceManifest,
    expected_verifying_key: &VerifyingKey,
) -> Result<(), OagsError> {
    if manifest.payload.schema_version != 1 {
        return Err(OagsError::EvidenceVerification(format!(
            "unsupported schema_version: {}",
            manifest.payload.schema_version
        )));
    }
    let expected_hex = hex::encode(expected_verifying_key.to_bytes());
    if manifest.signer_pubkey_hex != expected_hex {
        return Err(OagsError::EvidenceVerification(
            "manifest signer_pubkey_hex does not match enrolled authority key".into(),
        ));
    }

    let canonical_bytes = serde_json::to_vec(&manifest.payload)?;
    let expected_sha = sha256_hex(&canonical_bytes);
    if expected_sha != manifest.payload_sha256 {
        return Err(OagsError::EvidenceVerification(
            "payload_sha256 mismatch".into(),
        ));
    }

    let sig_bytes = hex::decode(&manifest.signature_hex)
        .map_err(|_| OagsError::EvidenceVerification("invalid signature hex".into()))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| OagsError::EvidenceVerification("signature must be 64 bytes".into()))?;
    let sig = Signature::from_bytes(&sig_arr);

    expected_verifying_key
        .verify_strict(&canonical_bytes, &sig)
        .map_err(|e| OagsError::EvidenceVerification(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    use tokio::net::UnixListener;

    #[tokio::test]
    async fn live_approval_fails_closed_when_task_runtime_socket_unavailable() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();

        let err = decide_live_grant_over_socket(&paths, "gr-oags-001", true)
            .await
            .unwrap_err();
        assert!(matches!(err, OagsError::LiveAuthorityUnavailable(_)));
    }

    #[tokio::test]
    async fn live_approval_verifies_signed_receipt_against_enrolled_key_and_rejects_forged() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let sock_path = paths.oags_socket("task-runtime");

        let enrolled_key = SigningKey::generate(&mut OsRng);
        let rogue_key = SigningKey::generate(&mut OsRng);
        fs::write(
            live_authority_pubkey_path(&paths),
            hex::encode(enrolled_key.verifying_key().to_bytes()),
        )
        .unwrap();

        let listener = UnixListener::bind(&sock_path).unwrap();
        fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600)).unwrap();

        // Spawn a mock authority that signs with a ROGUE key -> client MUST reject.
        let server = tokio::spawn(async move {
            let (mut conn, _) = listener.accept().await.unwrap();
            let mut req_buf = Vec::new();
            let _ = conn.read_to_end(&mut req_buf).await;
            let manifest = sign_evidence_manifest(
                &rogue_key,
                EvidencePayloadV1 {
                    schema_version: 1,
                    task_id: "t1".into(),
                    grant_id: "gr-live-1".into(),
                    capability: "fs:read".into(),
                    resource_scope: "x".into(),
                    decision: "approved".into(),
                    is_fixture: false,
                    nonce: None,
                    timestamp: "2026-12-08T00:00:00Z".into(),
                },
            )
            .unwrap();
            let resp = serde_json::json!({
                "ok": true,
                "error": null,
                "grant": {
                    "grant_id": "gr-live-1",
                    "task_id": "t1",
                    "capability": "fs:read",
                    "resource_scope": "x",
                    "status": "approved",
                    "is_fixture": false,
                    "cli_command": "mpl approve gr-live-1",
                    "created_at": "2026-12-08T00:00:00Z"
                },
                "evidence_manifest": manifest
            });
            conn.write_all(format!("{resp}\n").as_bytes())
                .await
                .unwrap();
        });

        let err = decide_live_grant_over_socket(&paths, "gr-live-1", true)
            .await
            .unwrap_err();
        assert!(matches!(err, OagsError::EvidenceVerification(_)));
        server.await.unwrap();
    }

    #[test]
    fn fixture_decision_enforces_pending_state_and_independent_key_verification() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();

        let (grant, manifest) = decide_fixture_grant(
            &paths,
            "gr-oags-001",
            true,
            Some("academy-nonce-12345".to_string()),
        )
        .unwrap();
        assert_eq!(grant.status, GrantStatus::Approved);
        assert_eq!(
            manifest.payload.nonce.as_deref(),
            Some("academy-nonce-12345")
        );

        let enrolled_vk =
            load_enrolled_verifying_key(&fixture_authority_pubkey_path(&paths)).unwrap();
        verify_evidence_manifest(&manifest, &enrolled_vk).expect("enrolled key must verify");

        let rogue_key = SigningKey::generate(&mut OsRng);
        assert!(verify_evidence_manifest(&manifest, &rogue_key.verifying_key()).is_err());

        let dup = decide_fixture_grant(&paths, "gr-oags-001", false, None).unwrap_err();
        assert!(matches!(dup, OagsError::GrantAlreadyDecided(_)));

        assert!(!paths.oags_evidence_log().exists());
    }
}
