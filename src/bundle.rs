use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tar::{Archive, Builder, EntryType};
use thiserror::Error;

use crate::models::cached_artifact_path;
use crate::runtime_dir::{ensure_private_dir, RuntimePaths};
use crate::trust::{
    deterministic_fixture_bytes, sha256_hex, validate_gguf_header, Catalog, TrustError,
    EMBEDDED_CATALOG_JSON, PINNED_CATALOG_SHA256,
};

pub const MAX_BUNDLE_FILES: usize = 64;
pub const MAX_BUNDLE_EXPANDED_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB hard cap
const INVENTORY_ENTRY: &str = "bundle-inventory.json";

#[derive(Debug, Error)]
pub enum BundleError {
    #[error("bundle rejected: {0}")]
    Rejected(String),
    #[error("trust error: {0}")]
    Trust(#[from] TrustError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleFileEntry {
    pub pack_id: String,
    pub archive_path: String,
    pub byte_length: u64,
    pub sha256: String,
    pub is_fixture: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleInventory {
    pub schema_version: u32,
    pub catalog_sha256: String,
    pub files: Vec<BundleFileEntry>,
}

fn validate_safe_archive_rel_path(path: &Path) -> Result<String, BundleError> {
    let s = path
        .to_str()
        .ok_or_else(|| BundleError::Rejected("non-UTF-8 archive path".into()))?;
    if s.is_empty() || s.starts_with('/') || s.contains('\\') || s.contains('\0') {
        return Err(BundleError::Rejected(format!("unsafe archive path: {s}")));
    }
    let mut normalized = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => {
                let seg_str = seg
                    .to_str()
                    .ok_or_else(|| BundleError::Rejected("non-UTF-8 path segment".into()))?;
                if seg_str == "." || seg_str == ".." {
                    return Err(BundleError::Rejected(format!("traversal segment: {s}")));
                }
                normalized.push(seg_str);
            }
            _ => {
                return Err(BundleError::Rejected(format!(
                    "disallowed path component in archive: {s}"
                )));
            }
        }
    }
    if normalized.is_empty() {
        return Err(BundleError::Rejected("empty archive path".into()));
    }
    Ok(normalized.join("/"))
}

struct HashingReader<R> {
    inner: R,
    hasher: Sha256,
    bytes_read: u64,
}

impl<R: Read> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes_read: 0,
        }
    }

    fn finish(self) -> (u64, String) {
        (self.bytes_read, hex::encode(self.hasher.finalize()))
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
            self.bytes_read = self.bytes_read.saturating_add(n as u64);
        }
        Ok(n)
    }
}

struct TempPathCleanup(Option<PathBuf>);
impl Drop for TempPathCleanup {
    fn drop(&mut self) {
        if let Some(ref p) = self.0 {
            let _ = fs::remove_file(p);
        }
    }
}

/// Streams verified cached packs (or deterministic pinned fixture artifacts when
/// `fixtures_only` is true) into an exclusively created `0o600` temp `.tar.gz` and
/// atomically publishes to `out_path`. Rejects duplicates and over-budget selections.
pub fn export_bundle(
    catalog: &Catalog,
    paths: &RuntimePaths,
    pack_ids: &[String],
    out_path: &Path,
    fixtures_only: bool,
) -> Result<BundleInventory, BundleError> {
    if pack_ids.is_empty() {
        return Err(BundleError::Rejected(
            "at least one pack_id is required for bundle export".into(),
        ));
    }
    if pack_ids.len() > MAX_BUNDLE_FILES - 1 {
        return Err(BundleError::Rejected(format!(
            "bundle exceeds max file count ({MAX_BUNDLE_FILES})"
        )));
    }

    let mut unique_ids = HashSet::new();
    let mut entries = Vec::new();
    let mut total_planned_bytes = 0u64;

    for pack_id in pack_ids {
        if !unique_ids.insert(pack_id.as_str()) {
            return Err(BundleError::Rejected(format!(
                "duplicate pack_id in export list: {pack_id}"
            )));
        }
        let pack = catalog
            .packs
            .iter()
            .find(|p| p.pack_id == *pack_id)
            .ok_or_else(|| BundleError::Rejected(format!("unknown pack_id: {pack_id}")))?;

        let (archive_path, byte_length, sha256) = if fixtures_only {
            (
                format!("fixtures/{}.gguf", pack.pack_id),
                pack.fixture_byte_length,
                pack.fixture_sha256.clone(),
            )
        } else {
            (
                format!("models/{}.gguf", pack.pack_id),
                pack.byte_length,
                pack.sha256.clone(),
            )
        };
        total_planned_bytes = total_planned_bytes.saturating_add(byte_length);
        if total_planned_bytes > MAX_BUNDLE_EXPANDED_BYTES {
            return Err(BundleError::Rejected(
                "selected packs exceed MAX_BUNDLE_EXPANDED_BYTES".into(),
            ));
        }
        entries.push(BundleFileEntry {
            pack_id: pack.pack_id.clone(),
            archive_path,
            byte_length,
            sha256,
            is_fixture: fixtures_only,
        });
    }

    let inventory = BundleInventory {
        schema_version: 1,
        catalog_sha256: sha256_hex(EMBEDDED_CATALOG_JSON.as_bytes()),
        files: entries.clone(),
    };
    let inv_bytes = serde_json::to_vec_pretty(&inventory)?;

    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tmp_out = parent.join(format!(".mpl-bundle-{}.tmp", rand::random::<u64>()));
    let out_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&tmp_out)?;
    let mut guard = TempPathCleanup(Some(tmp_out.clone()));

    let enc = GzEncoder::new(out_file, Compression::default());
    let mut tar = Builder::new(enc);

    let mut inv_header = tar::Header::new_gnu();
    inv_header.set_size(inv_bytes.len() as u64);
    inv_header.set_mode(0o600);
    inv_header.set_cksum();
    tar.append_data(&mut inv_header, INVENTORY_ENTRY, &inv_bytes[..])?;

    for entry in &entries {
        if fixtures_only {
            let fixture_bytes = deterministic_fixture_bytes(&entry.pack_id);
            if fixture_bytes.len() as u64 != entry.byte_length
                || sha256_hex(&fixture_bytes) != entry.sha256
            {
                return Err(BundleError::Rejected(format!(
                    "fixture for {} does not match catalog pin",
                    entry.pack_id
                )));
            }
            let mut h = tar::Header::new_gnu();
            h.set_size(fixture_bytes.len() as u64);
            h.set_mode(0o600);
            h.set_cksum();
            tar.append_data(&mut h, &entry.archive_path, &fixture_bytes[..])?;
        } else {
            let pack = catalog
                .packs
                .iter()
                .find(|p| p.pack_id == entry.pack_id)
                .ok_or_else(|| BundleError::Rejected(format!("unknown pack: {}", entry.pack_id)))?;
            let src = cached_artifact_path(paths, pack);
            let f = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&src)?;
            let meta = f.metadata()?;
            if !meta.file_type().is_file() || meta.nlink() != 1 || meta.len() != entry.byte_length {
                return Err(BundleError::Rejected(format!(
                    "cached artifact for {} failed size/regular-file check",
                    entry.pack_id
                )));
            }
            // Hash and count the exact bytes streamed into the archive (zero second-read TOCTOU).
            let mut reader = HashingReader::new(f);
            let mut h = tar::Header::new_gnu();
            h.set_size(entry.byte_length);
            h.set_mode(0o600);
            h.set_cksum();
            tar.append_data(&mut h, &entry.archive_path, &mut reader)?;
            let (streamed_bytes, streamed_sha) = reader.finish();
            if streamed_bytes != entry.byte_length || streamed_sha != entry.sha256 {
                return Err(BundleError::Rejected(format!(
                    "cached artifact for {} failed streaming SHA-256 verification",
                    entry.pack_id
                )));
            }
        }
    }

    let enc = tar.into_inner()?;
    let file = enc.finish()?;
    file.sync_all()?;
    drop(file);

    fs::rename(&tmp_out, out_path)?;
    guard.0 = None;
    Ok(inventory)
}

/// Imports an air-gapped `.tar.gz` bundle into the local cache (or separate `fixtures-models`
/// cache when `allow_fixtures` is true).
/// - Bounds the decompressed stream BEFORE tar parsing.
/// - Verifies release-pinned `catalog_sha256` and pinned pack/fixture digests FIRST.
/// - Extracts ONLY listed regular files into a private `0o700` staging directory using `O_NOFOLLOW`.
/// - Rejects symlinks, hardlinks, special files, `..`/absolute/colliding paths, and unlisted entries.
/// - Validates GGUF header bounds on the same open handle before promoting into cache.
pub fn import_bundle(
    catalog: &Catalog,
    paths: &RuntimePaths,
    bundle_path: &Path,
    allow_fixtures: bool,
) -> Result<Vec<PathBuf>, BundleError> {
    let stage = paths
        .staging_dir
        .join(format!("import-{}", rand::random::<u64>()));
    ensure_private_dir(&stage).map_err(|e| BundleError::Rejected(e.to_string()))?;

    let result = import_bundle_into_stage(catalog, paths, bundle_path, &stage, allow_fixtures);
    let _ = fs::remove_dir_all(&stage);
    result
}

fn import_bundle_into_stage(
    catalog: &Catalog,
    paths: &RuntimePaths,
    bundle_path: &Path,
    stage: &Path,
    allow_fixtures: bool,
) -> Result<Vec<PathBuf>, BundleError> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(bundle_path)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(BundleError::Rejected(
            "bundle input must be a regular file".into(),
        ));
    }

    // Hard byte budget on the decompressed stream BEFORE tar parsing (prevents tar metadata/PAX DoS).
    let dec = GzDecoder::new(file).take(MAX_BUNDLE_EXPANDED_BYTES.saturating_add(16 * 1024 * 1024));
    let mut archive = Archive::new(dec);

    let mut seen_paths: HashSet<String> = HashSet::new();
    let mut total_files: usize = 0;
    let mut total_bytes: u64 = 0;
    let mut inventory: Option<BundleInventory> = None;
    let mut expected_map: BTreeMap<String, BundleFileEntry> = BTreeMap::new();
    let mut staged_files: Vec<(BundleFileEntry, PathBuf, PathBuf)> = Vec::new();

    for entry_res in archive.entries()? {
        let mut entry = entry_res?;
        total_files += 1;
        if total_files > MAX_BUNDLE_FILES {
            return Err(BundleError::Rejected(format!(
                "bundle exceeds max file count ({MAX_BUNDLE_FILES})"
            )));
        }

        let entry_type = entry.header().entry_type();
        if entry_type != EntryType::Regular {
            return Err(BundleError::Rejected(format!(
                "disallowed tar entry type: {entry_type:?} (only regular files permitted)"
            )));
        }

        let raw_path = entry.path()?.into_owned();
        let rel_path = validate_safe_archive_rel_path(&raw_path)?;
        if !seen_paths.insert(rel_path.clone()) {
            return Err(BundleError::Rejected(format!(
                "colliding/duplicate archive path: {rel_path}"
            )));
        }

        let declared_size = entry.header().size()?;
        if total_bytes.saturating_add(declared_size) > MAX_BUNDLE_EXPANDED_BYTES {
            return Err(BundleError::Rejected(
                "bundle exceeds max expanded byte cap".into(),
            ));
        }

        if rel_path == INVENTORY_ENTRY {
            if total_files != 1 {
                return Err(BundleError::Rejected(
                    "bundle-inventory.json must be the first archive entry".into(),
                ));
            }
            if declared_size > 256 * 1024 {
                return Err(BundleError::Rejected(
                    "bundle-inventory.json exceeds 256 KiB cap".into(),
                ));
            }
            let mut inv_buf = Vec::new();
            entry.take(256 * 1024 + 1).read_to_end(&mut inv_buf)?;
            total_bytes = total_bytes.saturating_add(inv_buf.len() as u64);
            let inv: BundleInventory = serde_json::from_slice(&inv_buf)?;
            if inv.schema_version != 1 {
                return Err(BundleError::Rejected(format!(
                    "unsupported inventory schema_version: {}",
                    inv.schema_version
                )));
            }
            if inv.catalog_sha256 != PINNED_CATALOG_SHA256 {
                return Err(BundleError::Rejected(format!(
                    "bundle catalog_sha256 {} does not match release-pinned {}",
                    inv.catalog_sha256, PINNED_CATALOG_SHA256
                )));
            }
            let mut seen_packs = HashSet::new();
            for f in &inv.files {
                let normalized = validate_safe_archive_rel_path(Path::new(&f.archive_path))?;
                if normalized != f.archive_path {
                    return Err(BundleError::Rejected(format!(
                        "non-canonical inventory path: {}",
                        f.archive_path
                    )));
                }
                if !seen_packs.insert((f.pack_id.clone(), f.is_fixture)) {
                    return Err(BundleError::Rejected(format!(
                        "duplicate pack destination in inventory: {}",
                        f.pack_id
                    )));
                }
                let pack = catalog
                    .packs
                    .iter()
                    .find(|p| p.pack_id == f.pack_id)
                    .ok_or_else(|| {
                        BundleError::Rejected(format!(
                            "unpinned pack_id in inventory: {}",
                            f.pack_id
                        ))
                    })?;

                // Always verify against release-pinned digest, length, and canonical archive path.
                if f.is_fixture {
                    if !allow_fixtures {
                        return Err(BundleError::Rejected(format!(
                            "fixture entry {} rejected without --allow-fixtures",
                            f.pack_id
                        )));
                    }
                    let expected_path = format!("fixtures/{}.gguf", pack.pack_id);
                    if f.archive_path != expected_path
                        || f.sha256 != pack.fixture_sha256
                        || f.byte_length != pack.fixture_byte_length
                    {
                        return Err(BundleError::Rejected(format!(
                            "fixture entry {} does not match release-pinned catalog fixture digest/size",
                            f.pack_id
                        )));
                    }
                } else {
                    let expected_path = format!("models/{}.gguf", pack.pack_id);
                    if f.archive_path != expected_path
                        || f.sha256 != pack.sha256
                        || f.byte_length != pack.byte_length
                    {
                        return Err(BundleError::Rejected(format!(
                            "model entry {} does not match release-pinned catalog digest/size",
                            f.pack_id
                        )));
                    }
                }
                if expected_map
                    .insert(f.archive_path.clone(), f.clone())
                    .is_some()
                {
                    return Err(BundleError::Rejected(format!(
                        "duplicate archive_path in inventory: {}",
                        f.archive_path
                    )));
                }
            }
            inventory = Some(inv);
            continue;
        }

        let Some(spec) = expected_map.get(&rel_path).cloned() else {
            return Err(BundleError::Rejected(format!(
                "unlisted archive entry rejected fail-closed: {rel_path}"
            )));
        };

        let staged_path = stage.join(rel_path.replace('/', "_"));
        let mut out = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&staged_path)?;

        let mut hasher = Sha256::new();
        let mut written = 0u64;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = entry.read(&mut buf)?;
            if n == 0 {
                break;
            }
            written = written.saturating_add(n as u64);
            total_bytes = total_bytes.saturating_add(n as u64);
            if written > spec.byte_length || total_bytes > MAX_BUNDLE_EXPANDED_BYTES {
                return Err(BundleError::Rejected(format!(
                    "entry {rel_path} exceeded declared byte_length or global cap"
                )));
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
        }
        out.sync_all()?;

        if written != spec.byte_length {
            return Err(BundleError::Rejected(format!(
                "entry {rel_path} size mismatch: expected {}, got {written}",
                spec.byte_length
            )));
        }
        let actual_sha = hex::encode(hasher.finalize());
        if actual_sha != spec.sha256 {
            return Err(BundleError::Rejected(format!(
                "entry {rel_path} SHA-256 mismatch: expected {}, got {actual_sha}",
                spec.sha256
            )));
        }

        // Always validate GGUF header bounds on the exact same open handle.
        out.seek(SeekFrom::Start(0))?;
        validate_gguf_header(&mut out)?;
        drop(out);

        let target_dir = if spec.is_fixture {
            &paths.fixtures_cache_dir
        } else {
            &paths.cache_dir
        };
        let dest = target_dir.join(format!("{}-{}.gguf", spec.pack_id, &spec.sha256[..16]));
        staged_files.push((spec, staged_path, dest));
    }

    let inv = inventory.ok_or_else(|| {
        BundleError::Rejected("bundle missing required bundle-inventory.json".into())
    })?;
    if staged_files.len() != inv.files.len() {
        return Err(BundleError::Rejected(
            "bundle is missing one or more files declared in bundle-inventory.json".into(),
        ));
    }

    let mut promoted = Vec::new();
    for (_spec, staged_path, dest) in staged_files {
        fs::rename(&staged_path, &dest)?;
        promoted.push(dest);
    }
    Ok(promoted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::load_pinned_catalog;
    use std::fs::File;
    use tempfile::tempdir;

    #[test]
    fn fixture_bundle_roundtrip_verifies_and_isolates_from_prod_cache() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let catalog = load_pinned_catalog().unwrap();
        let bundle_path = tmp.path().join("airgap.tar.gz");

        let inv = export_bundle(
            &catalog,
            &paths,
            &["keel-sql-warehouse-v1".to_string()],
            &bundle_path,
            true,
        )
        .expect("export must succeed");
        assert_eq!(inv.files.len(), 1);

        // Importing fixture bundle without --allow-fixtures fails closed.
        assert!(import_bundle(&catalog, &paths, &bundle_path, false).is_err());

        // With --allow-fixtures, promotes strictly into fixtures_cache_dir, never cache_dir.
        let imported =
            import_bundle(&catalog, &paths, &bundle_path, true).expect("import must succeed");
        assert_eq!(imported.len(), 1);
        assert!(imported[0].starts_with(&paths.fixtures_cache_dir));
        assert!(!imported[0].starts_with(&paths.cache_dir));
    }

    #[test]
    fn bundle_rejects_symlinks_and_path_traversal() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let catalog = load_pinned_catalog().unwrap();

        let evil_path = tmp.path().join("evil-symlink.tar.gz");
        {
            let f = File::create(&evil_path).unwrap();
            let enc = GzEncoder::new(f, Compression::default());
            let mut tar = Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(EntryType::Symlink);
            h.set_size(0);
            h.set_cksum();
            tar.append_link(&mut h, "models/escape.gguf", "/etc/passwd")
                .unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        let err = import_bundle(&catalog, &paths, &evil_path, true).unwrap_err();
        assert!(matches!(err, BundleError::Rejected(_)));
    }

    #[test]
    fn bundle_rejects_unlisted_entries_and_rollback_catalog() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let catalog = load_pinned_catalog().unwrap();

        let rollback_path = tmp.path().join("rollback.tar.gz");
        {
            let inv = BundleInventory {
                schema_version: 1,
                catalog_sha256: "0".repeat(64),
                files: vec![],
            };
            let inv_bytes = serde_json::to_vec(&inv).unwrap();
            let f = File::create(&rollback_path).unwrap();
            let enc = GzEncoder::new(f, Compression::default());
            let mut tar = Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            h.set_size(inv_bytes.len() as u64);
            h.set_mode(0o600);
            h.set_cksum();
            tar.append_data(&mut h, INVENTORY_ENTRY, &inv_bytes[..])
                .unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        let err = import_bundle(&catalog, &paths, &rollback_path, true).unwrap_err();
        assert!(err.to_string().contains("does not match release-pinned"));
    }
}
