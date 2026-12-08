use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::PathBuf;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use time::OffsetDateTime;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use zeroize::Zeroizing;

use crate::runtime_dir::RuntimePaths;
use crate::trust::sha256_hex;

#[derive(Debug, Error)]
pub enum OagsError {
    #[error("grant not found: {0}")]
    GrantNotFound(String),
    #[error("grant {0} has already been decided")]
    GrantAlreadyDecided(String),
    #[error("live task-runtime approvals require the CLI (`mpl approve <grant-id>`) over the 0o600 Unix socket")]
    LiveApprovalForbiddenInBrowser,
    #[error("live task-runtime authority socket unavailable at {0}; start task-runtime or pass --fixtures-only")]
    LiveAuthorityUnavailable(PathBuf),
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

/// Loads or initializes the enrolled fixture-mode authority Ed25519 signing key (`0o600`).
pub fn load_or_create_fixture_authority_key(paths: &RuntimePaths) -> Result<SigningKey, OagsError> {
    let key_path = fixture_authority_key_path(paths);
    if key_path.exists() {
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
        let arr: [u8; 32] = raw
            .as_slice()
            .try_into()
            .map_err(|_| OagsError::EvidenceVerification("invalid authority key length".into()))?;
        return Ok(SigningKey::from_bytes(&arr));
    }

    let mut csprng = OsRng;
    let key = SigningKey::generate(&mut csprng);
    let tmp = paths
        .oags_fixtures_dir
        .join(format!(".authority-{}.tmp", rand::random::<u64>()));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&tmp)?;
    f.write_all(&key.to_bytes())?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, &key_path)?;
    Ok(key)
}

/// Returns the default synthetic fixture grants without mutating disk (side-effect free for GET).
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

/// Side-effect-free read of grants.
/// - In fixture mode, reads `oags-fixtures/grants.json` (or returns in-memory defaults without writing).
/// - In live mode, reads strictly from the live `task-runtime.sock` Unix socket (returns empty if offline).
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
/// Enforces pending-state precondition, signs and appends evidence BEFORE committing grant state.
pub fn decide_fixture_grant(
    paths: &RuntimePaths,
    grant_id: &str,
    approve: bool,
    nonce: Option<String>,
) -> Result<(ScopedGrant, EvidenceManifest, VerifyingKey), OagsError> {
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
    let verifying_key = authority_key.verifying_key();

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

    // Persist evidence first so a failure cannot leave a decided grant without evidence.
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

    Ok((updated, manifest, verifying_key))
}

#[derive(Debug, Serialize)]
struct LiveAuthorityRpcRequest<'a> {
    action: &'a str,
    grant_id: Option<&'a str>,
    approve: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct LiveAuthorityListResponse {
    grants: Vec<ScopedGrant>,
}

#[derive(Debug, Deserialize)]
struct LiveAuthorityDecideResponse {
    ok: bool,
    error: Option<String>,
    grant: Option<ScopedGrant>,
    evidence_manifest: Option<EvidenceManifest>,
}

/// Queries pending grants from the live `task-runtime` `0o600` Unix socket (strictly read-only).
/// Returns an empty list if `task-runtime` is not running.
pub async fn list_live_grants_over_socket(paths: &RuntimePaths) -> Vec<ScopedGrant> {
    let sock_path = paths.oags_socket("task-runtime");
    let Ok(mut stream) = UnixStream::connect(&sock_path).await else {
        return Vec::new();
    };
    let req = serde_json::to_string(&LiveAuthorityRpcRequest {
        action: "list_grants",
        grant_id: None,
        approve: None,
    })
    .unwrap_or_default();
    if stream
        .write_all(format!("{req}\n").as_bytes())
        .await
        .is_err()
    {
        return Vec::new();
    }
    let mut line = String::new();
    let mut reader = BufReader::new(stream);
    if reader.read_line(&mut line).await.is_err() {
        return Vec::new();
    }
    serde_json::from_str::<LiveAuthorityListResponse>(&line)
        .map(|r| r.grants)
        .unwrap_or_default()
}

/// Sends a live approval/denial decision strictly over the `0o600` `task-runtime.sock`
/// Unix socket. Fails closed if `task-runtime` is unavailable or rejects the decision.
pub async fn decide_live_grant_over_socket(
    paths: &RuntimePaths,
    grant_id: &str,
    approve: bool,
) -> Result<(ScopedGrant, EvidenceManifest), OagsError> {
    let sock_path = paths.oags_socket("task-runtime");
    let mut stream = UnixStream::connect(&sock_path)
        .await
        .map_err(|_| OagsError::LiveAuthorityUnavailable(sock_path.clone()))?;

    let req = serde_json::to_string(&LiveAuthorityRpcRequest {
        action: "decide_grant",
        grant_id: Some(grant_id),
        approve: Some(approve),
    })?;
    stream.write_all(format!("{req}\n").as_bytes()).await?;
    stream.flush().await?;

    let mut line = String::new();
    let mut reader = BufReader::new(stream);
    reader.read_line(&mut line).await?;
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
/// `expected_verifying_key` using `verify_strict` (never trusting the record's self-declared key).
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

    #[tokio::test]
    async fn live_approval_fails_closed_when_task_runtime_socket_unavailable() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();

        let err = decide_live_grant_over_socket(&paths, "gr-oags-001", true)
            .await
            .unwrap_err();
        assert!(matches!(err, OagsError::LiveAuthorityUnavailable(_)));
    }

    #[test]
    fn fixture_decision_enforces_pending_state_and_independent_key_verification() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();

        let (grant, manifest, authority_vk) = decide_fixture_grant(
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
        verify_evidence_manifest(&manifest, &authority_vk).expect("enrolled key must verify");

        // An independent/rogue key must be rejected even if signature is self-consistent.
        let rogue_key = SigningKey::generate(&mut OsRng);
        assert!(verify_evidence_manifest(&manifest, &rogue_key.verifying_key()).is_err());

        // Re-deciding an already decided grant must fail.
        let dup = decide_fixture_grant(&paths, "gr-oags-001", false, None).unwrap_err();
        assert!(matches!(dup, OagsError::GrantAlreadyDecided(_)));

        // Live OAGS evidence log must remain untouched by fixture operations.
        assert!(!paths.oags_evidence_log().exists());
    }
}
