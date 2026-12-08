use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use reqwest::header::{AUTHORIZATION, LOCATION};
use reqwest::redirect::Policy;
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zeroize::Zeroizing;

use crate::runtime_dir::RuntimePaths;
use crate::trust::{validate_gguf_header, CapabilityPack, Catalog, TrustError};

pub const ALLOWED_HF_HOSTS: &[&str] = &[
    "huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
    "cas-bridge.xethub.hf.co",
    "xethub.hf.co",
];

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("unknown pack_id '{0}' (only release-pinned catalog entries may be pulled)")]
    UnknownPack(String),
    #[error("disallowed URL or non-HTTPS scheme: {0}")]
    DisallowedUrl(String),
    #[error("download size mismatch: expected {expected} bytes, got {actual}")]
    SizeMismatch { expected: u64, actual: u64 },
    #[error("SHA-256 mismatch for {pack_id}: expected {expected}, got {actual}")]
    Sha256Mismatch {
        pack_id: String,
        expected: String,
        actual: String,
    },
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("trust error: {0}")]
    Trust(#[from] TrustError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredModel {
    pub hf_repo: String,
    pub status: String,
    pub pullable: bool,
}

pub fn is_allowed_hf_url(url: &Url) -> bool {
    if url.scheme() != "https"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.port_or_known_default() != Some(443)
    {
        return false;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    ALLOWED_HF_HOSTS
        .iter()
        .any(|allowed| host.eq_ignore_ascii_case(allowed))
}

/// Returns true only when `Authorization` may be sent to `url`: strictly HTTPS port 443 on
/// `huggingface.co` with no URL credentials (never forwarded on cross-host redirects).
pub fn may_send_hf_auth(url: &Url) -> bool {
    url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && url.port_or_known_default() == Some(443)
        && url
            .host_str()
            .is_some_and(|h| h.eq_ignore_ascii_case("huggingface.co"))
}

pub fn build_hf_download_url(pack: &CapabilityPack) -> Result<Url, ModelError> {
    let raw = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        pack.hf_repo, pack.commit_sha, pack.artifact_path
    );
    let url = Url::parse(&raw).map_err(|_| ModelError::DisallowedUrl(raw.clone()))?;
    if !is_allowed_hf_url(&url) {
        return Err(ModelError::DisallowedUrl(raw));
    }
    Ok(url)
}

pub fn cached_artifact_path(paths: &RuntimePaths, pack: &CapabilityPack) -> PathBuf {
    paths
        .cache_dir
        .join(format!("{}-{}.gguf", pack.pack_id, &pack.sha256[..16]))
}

/// Verifies an on-disk cached GGUF artifact using a single open regular-file handle
/// (rewinding between GGUF header inspection and full SHA-256 verification).
pub fn verify_cached_file(
    path: &Path,
    expected_len: u64,
    expected_sha256: &str,
    pack_id: &str,
) -> Result<(), ModelError> {
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        return Err(ModelError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cached artifact must be an unshared regular file",
        )));
    }
    if meta.len() != expected_len {
        return Err(ModelError::SizeMismatch {
            expected: expected_len,
            actual: meta.len(),
        });
    }
    validate_gguf_header(&mut file)?;
    file.seek(SeekFrom::Start(0))?;

    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    if total != expected_len {
        return Err(ModelError::SizeMismatch {
            expected: expected_len,
            actual: total,
        });
    }
    let actual = hex::encode(hasher.finalize());
    if actual != expected_sha256 {
        return Err(ModelError::Sha256Mismatch {
            pack_id: pack_id.to_string(),
            expected: expected_sha256.to_string(),
            actual,
        });
    }
    Ok(())
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }
    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = fs::remove_file(p);
        }
    }
}

/// Downloads a release-pinned pack by exact `commit_sha`, stripping `Authorization` on
/// cross-host redirects, enforcing allowlisted HTTPS port-443 hosts, verifying exact
/// `byte_length`, GGUF header bounds, and SHA-256 on one handle, then atomically promoting.
pub async fn pull_pack(
    catalog: &Catalog,
    paths: &RuntimePaths,
    pack_id: &str,
) -> Result<PathBuf, ModelError> {
    let pack = catalog
        .packs
        .iter()
        .find(|p| p.pack_id == pack_id)
        .ok_or_else(|| ModelError::UnknownPack(pack_id.to_string()))?;

    let dest = cached_artifact_path(paths, pack);
    if dest.exists() {
        verify_cached_file(&dest, pack.byte_length, &pack.sha256, &pack.pack_id)?;
        return Ok(dest);
    }

    let hf_token: Option<Zeroizing<String>> = std::env::var("HF_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(Zeroizing::new);

    let client = Client::builder()
        .redirect(Policy::none())
        .https_only(true)
        .user_agent("mpl-oss/1.0.0")
        .build()?;

    let mut current_url = build_hf_download_url(pack)?;
    let mut hops = 0u8;
    let resp = loop {
        if !is_allowed_hf_url(&current_url) {
            return Err(ModelError::DisallowedUrl(current_url.to_string()));
        }
        let mut req = client.get(current_url.clone());
        if let Some(ref tok) = hf_token {
            if may_send_hf_auth(&current_url) {
                req = req.header(AUTHORIZATION, format!("Bearer {}", tok.as_str()));
            }
        }
        let resp = req.send().await?;
        if resp.status().is_redirection() {
            hops += 1;
            if hops > 5 {
                return Err(ModelError::DisallowedUrl("too many redirects".into()));
            }
            let loc = resp
                .headers()
                .get(LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| ModelError::DisallowedUrl("missing Location header".into()))?;
            current_url = current_url
                .join(loc)
                .map_err(|_| ModelError::DisallowedUrl(loc.to_string()))?;
            continue;
        }
        break resp.error_for_status()?;
    };

    let tmp_path =
        paths
            .staging_dir
            .join(format!("{}-{}.part", pack.pack_id, rand::random::<u64>()));
    let mut tmp_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&tmp_path)?;
    let mut cleanup = TempFileGuard::new(tmp_path.clone());

    let mut hasher = Sha256::new();
    let mut total = 0u64;
    let mut stream = resp;
    while let Some(chunk) = stream.chunk().await? {
        total = total.saturating_add(chunk.len() as u64);
        if total > pack.byte_length {
            return Err(ModelError::SizeMismatch {
                expected: pack.byte_length,
                actual: total,
            });
        }
        hasher.update(&chunk);
        tmp_file.write_all(&chunk)?;
    }
    tmp_file.sync_all()?;

    if total != pack.byte_length {
        return Err(ModelError::SizeMismatch {
            expected: pack.byte_length,
            actual: total,
        });
    }
    let actual_sha = hex::encode(hasher.finalize());
    if actual_sha != pack.sha256 {
        return Err(ModelError::Sha256Mismatch {
            pack_id: pack.pack_id.clone(),
            expected: pack.sha256.clone(),
            actual: actual_sha,
        });
    }

    tmp_file.seek(SeekFrom::Start(0))?;
    validate_gguf_header(&mut tmp_file)?;
    drop(tmp_file);

    fs::rename(&tmp_path, &dest)?;
    cleanup.disarm();
    Ok(dest)
}

/// Discovers newly uploaded `Mindpool-Labs` HF repos not yet in the release-pinned catalog.
/// Unpinned repos are strictly labeled non-pullable.
pub async fn discover_unpinned_hf_repos(
    catalog: &Catalog,
) -> Result<Vec<DiscoveredModel>, ModelError> {
    let client = Client::builder()
        .redirect(Policy::none())
        .https_only(true)
        .user_agent("mpl-oss/1.0.0")
        .build()?;

    #[derive(Deserialize)]
    struct HfModelItem {
        id: String,
    }

    let items: Vec<HfModelItem> = client
        .get("https://huggingface.co/api/models?author=Mindpool-Labs")
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let pinned: std::collections::HashSet<&str> =
        catalog.packs.iter().map(|p| p.hf_repo.as_str()).collect();

    let mut out = Vec::new();
    for item in items {
        if !pinned.contains(item.id.as_str()) {
            out.push(DiscoveredModel {
                hf_repo: item.id,
                status: "Unverified — awaiting signed catalog release (not pullable)".to_string(),
                pullable: false,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::load_pinned_catalog;
    use tempfile::tempdir;

    #[test]
    fn hf_host_allowlist_and_auth_redirect_isolation() {
        let main_url = Url::parse(
            "https://huggingface.co/Mindpool-Labs/keel-sql-warehouse-v1/resolve/abc/model.gguf",
        )
        .unwrap();
        assert!(is_allowed_hf_url(&main_url));
        assert!(may_send_hf_auth(&main_url));

        let cdn_url = Url::parse("https://cdn-lfs-us-1.hf.co/repos/xyz/blob").unwrap();
        assert!(is_allowed_hf_url(&cdn_url));
        assert!(
            !may_send_hf_auth(&cdn_url),
            "HF_TOKEN must be stripped on cross-host redirects"
        );

        let http_url = Url::parse("http://huggingface.co/foo").unwrap();
        assert!(!is_allowed_hf_url(&http_url));
        assert!(!may_send_hf_auth(&http_url));

        let evil_url = Url::parse("https://evil.example.com/model.gguf").unwrap();
        assert!(!is_allowed_hf_url(&evil_url));
        assert!(!may_send_hf_auth(&evil_url));

        let alt_port = Url::parse("https://huggingface.co:8443/foo").unwrap();
        assert!(!is_allowed_hf_url(&alt_port));
        assert!(!may_send_hf_auth(&alt_port));
    }

    #[test]
    fn cache_hit_reverification_detects_tampering() {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join("test.gguf");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(b"payload");
        fs::write(&path, &bytes).unwrap();

        let digest = crate::trust::sha256_hex(&bytes);
        verify_cached_file(&path, bytes.len() as u64, &digest, "test-pack").expect("valid cache");

        bytes[25] ^= 0xff;
        fs::write(&path, &bytes).unwrap();
        let err = verify_cached_file(&path, bytes.len() as u64, &digest, "test-pack").unwrap_err();
        assert!(matches!(err, ModelError::Sha256Mismatch { .. }));
    }

    #[test]
    fn build_download_url_pins_exact_commit_sha() {
        let catalog = load_pinned_catalog().unwrap();
        let pack = &catalog.packs[0];
        let url = build_hf_download_url(pack).unwrap();
        assert!(url
            .as_str()
            .contains(&format!("/resolve/{}/", pack.commit_sha)));
    }
}
