use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use reqwest::header::AUTHORIZATION;
use reqwest::redirect::Policy;
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zeroize::Zeroizing;

use crate::bundle::{export_bundle, import_bundle};
use crate::fips::run_fips_check;
use crate::oags::{
    decide_fixture_grant, fixture_authority_pubkey_path, load_enrolled_verifying_key,
    verify_evidence_manifest,
};
use crate::oips::run_oips_demo;
use crate::runtime_dir::{ensure_private_dir, RuntimePaths};
use crate::trust::{sha256_hex, Catalog};

pub const DEFAULT_ACADEMY_BASE_URL: &str = "https://academy.mindpool.io";
const KEYCHAIN_SERVICE: &str = "io.mindpool.mpl.academy";
const KEYCHAIN_ACCOUNT: &str = "labs-submit-token";
const MAX_VERIFIABLE_ARTIFACT_BYTES: usize = 8 * 1024;
const MAX_API_RESPONSE_BYTES: usize = 64 * 1024;
const MAX_DEVICE_FLOW_DEADLINE: Duration = Duration::from_secs(600);

#[derive(Debug, Error)]
pub enum AcademyError {
    #[error(
        "academy URL must be HTTPS (port 443) on academy.mindpool.io without credentials (got {0})"
    )]
    InvalidBaseUrl(String),
    #[error("unknown lab_id '{0}' (expected l2-placement, l3a-governance, or l3b-public-sector)")]
    UnknownLab(String),
    #[error("keychain error: {0}")]
    Keychain(String),
    #[error("not authenticated — run `mpl auth login` first")]
    NotAuthenticated,
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("academy API error ({status}): {body}")]
    Api { status: u16, body: String },
    #[error("lab execution error: {0}")]
    LabExecution(String),
}

#[derive(Debug, Clone, Deserialize)]
pub struct DeviceStartResponse {
    pub device_code: String,
    pub user_code: String,
    pub verification_uri: String,
    pub expires_in: u64,
    pub interval: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DevicePollResponse {
    pub status: String,
    pub access_token: Option<String>,
    pub expires_at: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LabChallengeResponse {
    pub challenge_id: String,
    pub lab_id: String,
    pub lab_version: String,
    pub nonce: String,
    pub expires_at: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LabSubmitRequest {
    pub challenge_id: String,
    pub lab_id: String,
    pub lab_version: String,
    pub mpl_version: String,
    pub checks_map: BTreeMap<String, bool>,
    pub verifiable_artifact_json: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabLocalVerification {
    pub lab_id: String,
    pub execution_mode: String,
    pub checks_map: BTreeMap<String, bool>,
    pub verifiable_artifact_json: serde_json::Value,
    pub evidence_hash: String,
}

pub fn validate_academy_base_url(base: &str) -> Result<Url, AcademyError> {
    let url = Url::parse(base).map_err(|_| AcademyError::InvalidBaseUrl(base.to_string()))?;
    if url.scheme() != "https"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.port_or_known_default() != Some(443)
        || !url
            .host_str()
            .is_some_and(|h| h.eq_ignore_ascii_case("academy.mindpool.io"))
    {
        return Err(AcademyError::InvalidBaseUrl(base.to_string()));
    }
    Ok(url)
}

fn keyring_entry() -> Result<keyring::Entry, AcademyError> {
    keyring::Entry::new(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
        .map_err(|e| AcademyError::Keychain(e.to_string()))
}

/// Stores the 24h `labs:submit` bearer token strictly via the native OS Keychain API
/// (in-process Security.framework on macOS / Secret Service on Linux — never CLI args or plaintext disk).
pub fn store_token_in_keychain(token: &str) -> Result<(), AcademyError> {
    let entry = keyring_entry()?;
    entry
        .set_password(token)
        .map_err(|e| AcademyError::Keychain(e.to_string()))
}

pub fn load_token_from_keychain() -> Result<Zeroizing<String>, AcademyError> {
    let entry = keyring_entry()?;
    match entry.get_password() {
        Ok(tok) if !tok.trim().is_empty() => Ok(Zeroizing::new(tok)),
        Ok(_) | Err(keyring::Error::NoEntry) => Err(AcademyError::NotAuthenticated),
        Err(e) => Err(AcademyError::Keychain(e.to_string())),
    }
}

/// Deletes the stored Academy CLI token, returning `Ok(true)` if removed, `Ok(false)` if absent,
/// and propagating real keychain errors.
pub fn delete_token_from_keychain() -> Result<bool, AcademyError> {
    let entry = keyring_entry()?;
    match entry.delete_credential() {
        Ok(()) => Ok(true),
        Err(keyring::Error::NoEntry) => Ok(false),
        Err(e) => Err(AcademyError::Keychain(e.to_string())),
    }
}

async fn read_bounded_bytes(mut resp: reqwest::Response) -> Result<Vec<u8>, AcademyError> {
    let mut buf = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if buf.len().saturating_add(chunk.len()) > MAX_API_RESPONSE_BYTES {
            return Err(AcademyError::Api {
                status: 502,
                body: "academy API response exceeded 64 KiB cap".into(),
            });
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

pub async fn run_device_login(base_url: &str) -> Result<(), AcademyError> {
    let base = validate_academy_base_url(base_url)?;
    let client = Client::builder()
        .redirect(Policy::none())
        .https_only(true)
        .timeout(Duration::from_secs(30))
        .user_agent("mpl-oss/1.0.0")
        .build()?;

    let start_url = base
        .join("/api/cli/device/start")
        .map_err(|_| AcademyError::InvalidBaseUrl(base_url.to_string()))?;
    let start_resp = client.post(start_url).send().await?;
    let status = start_resp.status();
    let body = read_bounded_bytes(start_resp).await?;
    if !status.is_success() {
        return Err(AcademyError::Api {
            status: status.as_u16(),
            body: String::from_utf8_lossy(&body).into_owned(),
        });
    }
    let started: DeviceStartResponse = serde_json::from_slice(&body)
        .map_err(|e| AcademyError::LabExecution(format!("invalid device start JSON: {e}")))?;

    // Validate verification_uri origin and printable user_code format before displaying.
    validate_academy_base_url(&started.verification_uri)?;
    if started.user_code.is_empty()
        || started.user_code.len() > 32
        || !started
            .user_code
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return Err(AcademyError::LabExecution(
            "invalid user_code format returned by server".into(),
        ));
    }

    println!("Open: {}", started.verification_uri);
    println!("Enter code: {}", started.user_code);
    println!("Scope: labs:submit (stored in OS keychain)");

    let poll_url = base
        .join("/api/cli/device/poll")
        .map_err(|_| AcademyError::InvalidBaseUrl(base_url.to_string()))?;
    let interval_secs = started.interval.clamp(5, 30);
    let deadline =
        Instant::now() + Duration::from_secs(started.expires_in).min(MAX_DEVICE_FLOW_DEADLINE);

    while Instant::now() < deadline {
        tokio::time::sleep(Duration::from_secs(interval_secs)).await;
        let poll_resp = client
            .post(poll_url.clone())
            .json(&serde_json::json!({ "device_code": started.device_code }))
            .send()
            .await?;
        let p_status = poll_resp.status();
        let p_body = read_bounded_bytes(poll_resp).await?;
        if !p_status.is_success() {
            return Err(AcademyError::Api {
                status: p_status.as_u16(),
                body: String::from_utf8_lossy(&p_body).into_owned(),
            });
        }
        let polled: DevicePollResponse = serde_json::from_slice(&p_body)
            .map_err(|e| AcademyError::LabExecution(format!("invalid device poll JSON: {e}")))?;
        match polled.status.as_str() {
            "pending" => continue,
            "approved" => {
                if let Some(tok) = polled.access_token {
                    let tok = Zeroizing::new(tok);
                    store_token_in_keychain(&tok)?;
                    let exp_note = polled
                        .expires_at
                        .as_deref()
                        .unwrap_or("server-defined expiry");
                    println!(
                        "Authenticated with academy.mindpool.io (token stored in OS keychain; expires: {exp_note})."
                    );
                    return Ok(());
                }
            }
            other => {
                return Err(AcademyError::Api {
                    status: 403,
                    body: format!("device flow terminated with status: {other}"),
                });
            }
        }
    }

    Err(AcademyError::Api {
        status: 408,
        body: "device code expired before approval".into(),
    })
}

/// Runs deterministic local lab verification checks strictly in an isolated temporary
/// fixture workspace (NEVER mutating live OAGS grants or live evidence logs).
pub fn execute_local_lab_checks(
    catalog: &Catalog,
    paths: &RuntimePaths,
    lab_id: &str,
    nonce: &str,
    fixtures_only: bool,
) -> Result<LabLocalVerification, AcademyError> {
    if nonce.is_empty() || nonce.len() > 256 {
        return Err(AcademyError::LabExecution(
            "challenge nonce must be 1..=256 bytes".into(),
        ));
    }

    // Use a private per-run isolated sandbox directory so lab verification/preview never
    // mutates live runtime grants or collides on predictable temp filenames.
    let run_dir = paths
        .staging_dir
        .join(format!("lab-run-{}", rand::random::<u64>()));
    ensure_private_dir(&run_dir).map_err(|e| AcademyError::LabExecution(e.to_string()))?;
    let res = execute_local_lab_checks_in_dir(catalog, &run_dir, lab_id, nonce, fixtures_only);
    let _ = std::fs::remove_dir_all(&run_dir);
    res
}

fn execute_local_lab_checks_in_dir(
    catalog: &Catalog,
    run_dir: &std::path::Path,
    lab_id: &str,
    nonce: &str,
    fixtures_only: bool,
) -> Result<LabLocalVerification, AcademyError> {
    let isolated_paths = RuntimePaths::from_root(run_dir.to_path_buf())
        .map_err(|e| AcademyError::LabExecution(e.to_string()))?;
    let execution_mode = if fixtures_only {
        "fixtures_only"
    } else {
        "local_sandbox"
    };

    let mut checks = BTreeMap::new();
    let artifact = match lab_id {
        "l2-placement" => {
            let results = run_oips_demo(catalog, &isolated_paths, true)
                .map_err(|e| AcademyError::LabExecution(e.to_string()))?;
            let sql_allow = results
                .iter()
                .any(|r| r.pack_id == "keel-sql-warehouse-v1" && r.verdict == "allow");
            let sql_abstain = results
                .iter()
                .any(|r| r.pack_id == "keel-sql-warehouse-v1" && r.verdict == "abstain");
            let tack_observe = results.iter().any(|r| r.tack_mode == "advisory_observe");
            let bowline_logged = isolated_paths.oips_evidence_log().exists();
            checks.insert("bowline_shadow_placement".into(), bowline_logged);
            checks.insert("tack_advisory_observe".into(), tack_observe);
            checks.insert("keel_sql_allow_verified".into(), sql_allow);
            checks.insert("keel_sql_abstain_verified".into(), sql_abstain);
            serde_json::json!({
                "pillar": "oips",
                "execution_mode": execution_mode,
                "nonce_sha256": sha256_hex(nonce.as_bytes()),
                "cases_evaluated": results.len()
            })
        }
        "l3a-governance" => {
            let (_, manifest) = decide_fixture_grant(
                &isolated_paths,
                "gr-oags-001",
                true,
                Some(nonce.to_string()),
            )
            .map_err(|e| AcademyError::LabExecution(e.to_string()))?;
            let enrolled_vk =
                load_enrolled_verifying_key(&fixture_authority_pubkey_path(&isolated_paths))
                    .map_err(|e| AcademyError::LabExecution(e.to_string()))?;
            let sig_ok = verify_evidence_manifest(&manifest, &enrolled_vk).is_ok();
            let isolated = isolated_paths.oags_state_dir != isolated_paths.oips_state_dir;
            checks.insert("oags_state_isolated".into(), isolated);
            checks.insert("grant_fixture_decided".into(), true);
            checks.insert("ed25519_nonce_verified".into(), sig_ok);
            serde_json::json!({
                "pillar": "oags",
                "execution_mode": execution_mode,
                "authority_key_source": "fixture_enrolled",
                "evidence_manifest": manifest
            })
        }
        "l3b-public-sector" => {
            let fips = run_fips_check();
            let bundle_path = isolated_paths.staging_dir.join("l3b-verify-bundle.tar.gz");
            let inv = export_bundle(
                catalog,
                &isolated_paths,
                &["keel-sql-warehouse-v1".to_string()],
                &bundle_path,
                true,
            )
            .map_err(|e| AcademyError::LabExecution(e.to_string()))?;
            let imported = import_bundle(catalog, &isolated_paths, &bundle_path, true)
                .map_err(|e| AcademyError::LabExecution(e.to_string()))?;
            checks.insert(
                "fips_disclaimer_verified".into(),
                fips.disclaimer.contains("not CMVP-validated"),
            );
            checks.insert(
                "airgap_bundle_export_verified".into(),
                !inv.files.is_empty(),
            );
            checks.insert("airgap_bundle_import_verified".into(), !imported.is_empty());
            serde_json::json!({
                "pillar": "public_sector",
                "execution_mode": execution_mode,
                "nonce_sha256": sha256_hex(nonce.as_bytes()),
                "fips_status": fips.status,
                "catalog_sha256": inv.catalog_sha256
            })
        }
        _ => return Err(AcademyError::UnknownLab(lab_id.to_string())),
    };

    let artifact_bytes =
        serde_json::to_vec(&artifact).map_err(|e| AcademyError::LabExecution(e.to_string()))?;
    if artifact_bytes.len() > MAX_VERIFIABLE_ARTIFACT_BYTES {
        return Err(AcademyError::LabExecution(format!(
            "verifiable artifact exceeds {MAX_VERIFIABLE_ARTIFACT_BYTES} byte cap"
        )));
    }
    let evidence_hash = sha256_hex(&artifact_bytes);

    Ok(LabLocalVerification {
        lab_id: lab_id.to_string(),
        execution_mode: execution_mode.to_string(),
        checks_map: checks,
        verifiable_artifact_json: artifact,
        evidence_hash,
    })
}

pub async fn submit_lab_verification(
    catalog: &Catalog,
    paths: &RuntimePaths,
    base_url: &str,
    lab_id: &str,
    fixtures_only: bool,
) -> Result<serde_json::Value, AcademyError> {
    let base = validate_academy_base_url(base_url)?;
    let token = load_token_from_keychain()?;
    let client = Client::builder()
        .redirect(Policy::none())
        .https_only(true)
        .timeout(Duration::from_secs(30))
        .user_agent("mpl-oss/1.0.0")
        .build()?;

    let challenge_url = base
        .join("/api/labs/challenge")
        .map_err(|_| AcademyError::InvalidBaseUrl(base_url.to_string()))?;
    let ch_resp = client
        .post(challenge_url)
        .header(AUTHORIZATION, format!("Bearer {}", token.as_str()))
        .json(&serde_json::json!({ "lab_id": lab_id }))
        .send()
        .await?;
    let ch_status = ch_resp.status();
    let ch_bytes = read_bounded_bytes(ch_resp).await?;
    if !ch_status.is_success() {
        return Err(AcademyError::Api {
            status: ch_status.as_u16(),
            body: String::from_utf8_lossy(&ch_bytes).into_owned(),
        });
    }
    let challenge: LabChallengeResponse = serde_json::from_slice(&ch_bytes)
        .map_err(|e| AcademyError::LabExecution(format!("invalid challenge JSON: {e}")))?;

    if challenge.lab_id != lab_id {
        return Err(AcademyError::LabExecution(format!(
            "server returned challenge for '{}' instead of requested '{lab_id}'",
            challenge.lab_id
        )));
    }

    let local = execute_local_lab_checks(catalog, paths, lab_id, &challenge.nonce, fixtures_only)?;
    let payload = LabSubmitRequest {
        challenge_id: challenge.challenge_id,
        lab_id: challenge.lab_id,
        lab_version: challenge.lab_version,
        mpl_version: env!("CARGO_PKG_VERSION").to_string(),
        checks_map: local.checks_map,
        verifiable_artifact_json: local.verifiable_artifact_json,
    };

    let submit_url = base
        .join("/api/labs/submit")
        .map_err(|_| AcademyError::InvalidBaseUrl(base_url.to_string()))?;
    let sub_resp = client
        .post(submit_url)
        .header(AUTHORIZATION, format!("Bearer {}", token.as_str()))
        .json(&payload)
        .send()
        .await?;
    let sub_status = sub_resp.status();
    let sub_bytes = read_bounded_bytes(sub_resp).await?;
    if !sub_status.is_success() {
        return Err(AcademyError::Api {
            status: sub_status.as_u16(),
            body: String::from_utf8_lossy(&sub_bytes).into_owned(),
        });
    }
    serde_json::from_slice(&sub_bytes)
        .map_err(|e| AcademyError::LabExecution(format!("invalid submit JSON: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::load_pinned_catalog;
    use tempfile::tempdir;

    #[test]
    fn academy_url_rejects_non_https_alt_ports_credentials_and_foreign_hosts() {
        assert!(validate_academy_base_url("https://academy.mindpool.io").is_ok());
        assert!(validate_academy_base_url("http://academy.mindpool.io").is_err());
        assert!(validate_academy_base_url("https://academy.mindpool.io:8443").is_err());
        assert!(validate_academy_base_url("https://user:pass@academy.mindpool.io").is_err());
        assert!(validate_academy_base_url("https://evil.example.com").is_err());
    }

    #[test]
    fn local_lab_checks_pass_for_l2_l3a_and_l3b_without_touching_live_state() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let catalog = load_pinned_catalog().unwrap();

        for lab in ["l2-placement", "l3a-governance", "l3b-public-sector"] {
            let res = execute_local_lab_checks(&catalog, &paths, lab, "nonce-abc-123", true)
                .expect("lab checks must succeed");
            assert!(
                res.checks_map.values().all(|&v| v),
                "all checks true for {lab}"
            );
            let raw = serde_json::to_vec(&res.verifiable_artifact_json).unwrap();
            assert!(raw.len() <= MAX_VERIFIABLE_ARTIFACT_BYTES);
        }

        // Live OAGS evidence log must remain completely untouched.
        assert!(!paths.oags_evidence_log().exists());
    }
}
