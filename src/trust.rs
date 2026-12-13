use std::io::Read;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const EMBEDDED_CATALOG_JSON: &str = include_str!("../manifests/catalog.json");
pub const EMBEDDED_COMPONENTS_LOCK: &str = include_str!("../manifests/components.lock");

/// Release-pinned SHA-256 digest of `manifests/catalog.json` (per-release manifest integrity).
pub const PINNED_CATALOG_SHA256: &str =
    "76c67cc0908dd70fcddd8a357c192af53f5c87f9db8b807a19d065219c52d505";

/// Release-pinned SHA-256 digest of `manifests/components.lock` (anti-rollback trust root).
pub const PINNED_COMPONENTS_LOCK_SHA256: &str =
    "f0b705d0dbee01c4ee823266263c2601928abf8ab71390b11638ee8cc9923c50";

/// Hard upper bounds on GGUF header metadata to prevent hostile allocation DoS.
pub const MAX_GGUF_TENSORS: u64 = 16_384;
pub const MAX_GGUF_KV_PAIRS: u64 = 4_096;

#[derive(Debug, Error)]
pub enum TrustError {
    #[error("manifest digest mismatch: expected {expected}, got {actual}")]
    DigestMismatch { expected: String, actual: String },
    #[error("manifest parse error (unknown fields rejected fail-closed): {0}")]
    Parse(#[from] serde_json::Error),
    #[error("manifest validation error: {0}")]
    Validation(String),
    #[error("GGUF header validation failed: {0}")]
    InvalidGguf(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pillar {
    Oips,
    Oags,
    Inference,
    Crypto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidatorId {
    KeelDuckdbSqlV1,
    TackBoundedJudgmentV1,
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackCase {
    pub id: String,
    pub label: String,
    pub prompt: String,
    pub expected_verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityPack {
    pub pack_id: String,
    pub version: String,
    pub title: String,
    pub pillar: Pillar,
    pub hf_repo: String,
    pub commit_sha: String,
    pub artifact_path: String,
    pub byte_length: u64,
    pub sha256: String,
    pub fixture_byte_length: u64,
    pub fixture_sha256: String,
    pub min_ram_gb: u32,
    pub license: String,
    pub validator_id: ValidatorId,
    pub sample_cases: Vec<PackCase>,
    pub adversarial_cases: Vec<PackCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    pub schema_version: u32,
    pub catalog_version: String,
    pub packs: Vec<CapabilityPack>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentPin {
    pub id: String,
    pub pillar: Pillar,
    pub repo: String,
    pub version: String,
    pub license: String,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentsLock {
    pub schema_version: u32,
    pub lock_version: String,
    pub components: Vec<ComponentPin>,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

pub fn verify_and_parse_catalog(raw: &str) -> Result<Catalog, TrustError> {
    let actual = sha256_hex(raw.as_bytes());
    if actual != PINNED_CATALOG_SHA256 {
        return Err(TrustError::DigestMismatch {
            expected: PINNED_CATALOG_SHA256.to_string(),
            actual,
        });
    }
    let catalog: Catalog = serde_json::from_str(raw)?;
    validate_catalog(&catalog)?;
    Ok(catalog)
}

pub fn load_pinned_catalog() -> Result<Catalog, TrustError> {
    verify_and_parse_catalog(EMBEDDED_CATALOG_JSON)
}

pub fn verify_and_parse_components_lock(raw: &str) -> Result<ComponentsLock, TrustError> {
    let actual = sha256_hex(raw.as_bytes());
    if actual != PINNED_COMPONENTS_LOCK_SHA256 {
        return Err(TrustError::DigestMismatch {
            expected: PINNED_COMPONENTS_LOCK_SHA256.to_string(),
            actual,
        });
    }
    let lock: ComponentsLock = serde_json::from_str(raw)?;
    validate_components_lock(&lock)?;
    Ok(lock)
}

pub fn load_pinned_components_lock() -> Result<ComponentsLock, TrustError> {
    verify_and_parse_components_lock(EMBEDDED_COMPONENTS_LOCK)
}

fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_safe_relative_artifact_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.contains('\0') {
        return false;
    }
    path.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

pub fn validate_catalog(catalog: &Catalog) -> Result<(), TrustError> {
    if catalog.schema_version != 1 {
        return Err(TrustError::Validation(format!(
            "unsupported catalog schema_version: {}",
            catalog.schema_version
        )));
    }
    if catalog.packs.is_empty() {
        return Err(TrustError::Validation("catalog contains no packs".into()));
    }
    let mut seen_ids = std::collections::HashSet::new();
    for pack in &catalog.packs {
        if !seen_ids.insert(&pack.pack_id) {
            return Err(TrustError::Validation(format!(
                "duplicate pack_id: {}",
                pack.pack_id
            )));
        }
        if !pack.hf_repo.starts_with("Mindpool-Labs/") || pack.hf_repo.contains("..") {
            return Err(TrustError::Validation(format!(
                "pack {} hf_repo must be under Mindpool-Labs/: {}",
                pack.pack_id, pack.hf_repo
            )));
        }
        if !is_lower_hex(&pack.commit_sha, 40) {
            return Err(TrustError::Validation(format!(
                "pack {} commit_sha must be 40-char lowercase hex",
                pack.pack_id
            )));
        }
        if !is_lower_hex(&pack.sha256, 64) || !is_lower_hex(&pack.fixture_sha256, 64) {
            return Err(TrustError::Validation(format!(
                "pack {} sha256/fixture_sha256 must be 64-char lowercase hex",
                pack.pack_id
            )));
        }
        if !is_safe_relative_artifact_path(&pack.artifact_path) {
            return Err(TrustError::Validation(format!(
                "pack {} has unsafe artifact_path: {}",
                pack.pack_id, pack.artifact_path
            )));
        }
        if pack.byte_length == 0 || pack.fixture_byte_length == 0 {
            return Err(TrustError::Validation(format!(
                "pack {} byte_length and fixture_byte_length must be > 0",
                pack.pack_id
            )));
        }
    }
    Ok(())
}

/// Deterministic synthetic GGUF fixture bytes matching each pack's pinned
/// `fixture_byte_length` and `fixture_sha256`.
pub fn deterministic_fixture_bytes(pack_id: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(pack_id.as_bytes());
    out
}

pub fn validate_components_lock(lock: &ComponentsLock) -> Result<(), TrustError> {
    if lock.schema_version != 1 {
        return Err(TrustError::Validation(format!(
            "unsupported components.lock schema_version: {}",
            lock.schema_version
        )));
    }
    if lock.components.is_empty() {
        return Err(TrustError::Validation(
            "components.lock contains no components".into(),
        ));
    }
    for comp in &lock.components {
        if !comp.repo.starts_with("https://github.com/") {
            return Err(TrustError::Validation(format!(
                "component {} repo must use https://github.com/",
                comp.id
            )));
        }
    }
    Ok(())
}

/// Validates GGUF magic, version (2 or 3), and tensor / KV metadata allocation bounds
/// without allocating based on untrusted counts.
pub fn validate_gguf_header<R: Read>(mut reader: R) -> Result<(u32, u64, u64), TrustError> {
    let mut header = [0u8; 24];
    reader.read_exact(&mut header).map_err(|e| {
        TrustError::InvalidGguf(format!("file shorter than 24-byte GGUF header: {e}"))
    })?;
    if &header[0..4] != b"GGUF" {
        return Err(TrustError::InvalidGguf("missing GGUF magic bytes".into()));
    }
    let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    if version != 2 && version != 3 {
        return Err(TrustError::InvalidGguf(format!(
            "unsupported GGUF version: {version}"
        )));
    }
    let tensor_count = u64::from_le_bytes([
        header[8], header[9], header[10], header[11], header[12], header[13], header[14],
        header[15],
    ]);
    let kv_count = u64::from_le_bytes([
        header[16], header[17], header[18], header[19], header[20], header[21], header[22],
        header[23],
    ]);
    if tensor_count > MAX_GGUF_TENSORS {
        return Err(TrustError::InvalidGguf(format!(
            "GGUF tensor_count {tensor_count} exceeds cap {MAX_GGUF_TENSORS}"
        )));
    }
    if kv_count > MAX_GGUF_KV_PAIRS {
        return Err(TrustError::InvalidGguf(format!(
            "GGUF kv_count {kv_count} exceeds cap {MAX_GGUF_KV_PAIRS}"
        )));
    }
    Ok((version, tensor_count, kv_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_manifests_verify_against_release_pins() {
        let catalog = load_pinned_catalog().expect("pinned catalog must load");
        assert!(catalog.packs.len() >= 4);
        assert!(catalog
            .packs
            .iter()
            .any(|p| p.pack_id == "keel-sql-warehouse-v1"));

        let lock = load_pinned_components_lock().expect("pinned lock must load");
        assert!(lock.components.iter().any(|c| c.id == "bowline"));
        assert!(lock.components.iter().any(|c| c.id == "task-runtime"));
        assert!(lock.components.iter().any(|c| c.id == "oags-browser-guard"
            && c.version == "v0.1.0"
            && c.pillar == Pillar::Oags));
        assert!(lock
            .components
            .iter()
            .any(|c| c.id == "ballast" && c.version == "v1.0.2" && c.pillar == Pillar::Inference));
    }

    #[test]
    fn tampered_catalog_rejected_fail_closed() {
        let tampered = EMBEDDED_CATALOG_JSON.replace("1.0.0", "0.9.9");
        let err = verify_and_parse_catalog(&tampered).unwrap_err();
        assert!(matches!(err, TrustError::DigestMismatch { .. }));
    }

    #[test]
    fn unknown_fields_rejected_by_serde() {
        let malicious = r#"{
            "schema_version": 1,
            "catalog_version": "1.0.0",
            "packs": [],
            "exec_command": "rm -rf /"
        }"#;
        let err = serde_json::from_str::<Catalog>(malicious).unwrap_err();
        assert!(err.to_string().contains("unknown field"));
    }

    #[test]
    fn gguf_header_bounds_enforced() {
        let mut valid = Vec::new();
        valid.extend_from_slice(b"GGUF");
        valid.extend_from_slice(&3u32.to_le_bytes());
        valid.extend_from_slice(&256u64.to_le_bytes());
        valid.extend_from_slice(&42u64.to_le_bytes());
        let (v, t, kv) = validate_gguf_header(&valid[..]).expect("valid GGUF");
        assert_eq!((v, t, kv), (3, 256, 42));

        let mut hostile = Vec::new();
        hostile.extend_from_slice(b"GGUF");
        hostile.extend_from_slice(&3u32.to_le_bytes());
        hostile.extend_from_slice(&(MAX_GGUF_TENSORS + 1).to_le_bytes());
        hostile.extend_from_slice(&1u64.to_le_bytes());
        let err = validate_gguf_header(&hostile[..]).unwrap_err();
        assert!(matches!(err, TrustError::InvalidGguf(_)));
    }
}
