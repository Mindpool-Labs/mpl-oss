use std::collections::BTreeMap;
use std::fs::{self, DirBuilder};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeDirError {
    #[error("unable to determine user runtime directories")]
    NoBaseDirs,
    #[error("refusing to use symlink path: {0}")]
    SymlinkRejected(PathBuf),
    #[error("path {0} is not a directory")]
    NotDirectory(PathBuf),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Manages strictly isolated `0o700` state directories for Pillar 01 (`oips`),
/// Pillar 02 (`oags`), Ballast attested inference (`ballast`), browser, model cache, and staging.
#[derive(Debug, Clone)]
pub struct RuntimePaths {
    pub root: PathBuf,
    pub cache_dir: PathBuf,
    pub fixtures_cache_dir: PathBuf,
    pub staging_dir: PathBuf,
    pub oips_state_dir: PathBuf,
    pub oags_state_dir: PathBuf,
    pub oags_fixtures_dir: PathBuf,
    pub ballast_state_dir: PathBuf,
    pub ballast_fixtures_dir: PathBuf,
}

impl RuntimePaths {
    pub fn discover() -> Result<Self, RuntimeDirError> {
        let dirs = ProjectDirs::from("io", "mindpool", "mpl").ok_or(RuntimeDirError::NoBaseDirs)?;
        Self::from_root(dirs.data_local_dir().to_path_buf())
    }

    pub fn from_root(root: PathBuf) -> Result<Self, RuntimeDirError> {
        ensure_private_dir(&root)?;
        let cache_dir = root.join("models");
        let fixtures_cache_dir = root.join("fixtures-models");
        let staging_dir = root.join("staging");
        let oips_state_dir = root.join("oips");
        let oags_state_dir = root.join("oags");
        let oags_fixtures_dir = root.join("oags-fixtures");
        let ballast_state_dir = root.join("ballast");
        let ballast_fixtures_dir = root.join("ballast-fixtures");

        ensure_private_dir(&cache_dir)?;
        ensure_private_dir(&fixtures_cache_dir)?;
        ensure_private_dir(&staging_dir)?;
        ensure_private_dir(&oips_state_dir)?;
        ensure_private_dir(&oags_state_dir)?;
        ensure_private_dir(&oags_fixtures_dir)?;
        ensure_private_dir(&ballast_state_dir)?;
        ensure_private_dir(&ballast_fixtures_dir)?;
        ensure_private_dir(&root.join("browser"))?;

        Ok(Self {
            root,
            cache_dir,
            fixtures_cache_dir,
            staging_dir,
            oips_state_dir,
            oags_state_dir,
            oags_fixtures_dir,
            ballast_state_dir,
            ballast_fixtures_dir,
        })
    }

    pub fn oips_socket(&self, service: &str) -> PathBuf {
        self.oips_state_dir.join(format!("{service}.sock"))
    }

    pub fn oags_socket(&self, service: &str) -> PathBuf {
        self.oags_state_dir.join(format!("{service}.sock"))
    }

    pub fn oips_evidence_log(&self) -> PathBuf {
        self.oips_state_dir.join("oips-evidence.jsonl")
    }

    pub fn oags_evidence_log(&self) -> PathBuf {
        self.oags_state_dir.join("oags-evidence.jsonl")
    }

    pub fn browser_dir(&self) -> PathBuf {
        self.root.join("browser")
    }

    /// The guard and operator must use a private 0o600 Unix socket.
    pub fn browser_operator_socket(&self) -> PathBuf {
        self.browser_dir().join("operator.sock")
    }

    pub fn ballast_socket(&self, service: &str) -> PathBuf {
        self.ballast_state_dir.join(format!("{service}.sock"))
    }

    pub fn ballast_socket_for_mode(&self, service: &str, fixtures_only: bool) -> PathBuf {
        let base = if fixtures_only {
            &self.ballast_fixtures_dir
        } else {
            &self.ballast_state_dir
        };
        base.join(format!("{service}.sock"))
    }

    pub fn ballast_receipts_log(&self, fixtures_only: bool) -> PathBuf {
        let base = if fixtures_only {
            &self.ballast_fixtures_dir
        } else {
            &self.ballast_state_dir
        };
        base.join("ballast-receipts.jsonl")
    }
}

/// Creates a directory with mode `0o700` and rejects symlinks or non-directory targets.
pub fn ensure_private_dir(path: &Path) -> Result<(), RuntimeDirError> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(RuntimeDirError::SymlinkRejected(path.to_path_buf()));
        }
        if !meta.is_dir() {
            return Err(RuntimeDirError::NotDirectory(path.to_path_buf()));
        }
    } else {
        let mut builder = DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(path).map_err(|source| RuntimeDirError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }

    // Re-check symlink_metadata after create_dir_all and enforce 0o700.
    let meta = fs::symlink_metadata(path).map_err(|source| RuntimeDirError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(RuntimeDirError::SymlinkRejected(path.to_path_buf()));
    }
    if !meta.is_dir() {
        return Err(RuntimeDirError::NotDirectory(path.to_path_buf()));
    }

    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(|source| {
        RuntimeDirError::Io {
            path: path.to_path_buf(),
            source,
        }
    })?;
    Ok(())
}

/// Sets `0o600` permissions on a newly bound Unix domain socket or sensitive state file.
pub fn set_private_file_mode(path: &Path) -> Result<(), RuntimeDirError> {
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|source| {
        RuntimeDirError::Io {
            path: path.to_path_buf(),
            source,
        }
    })
}

/// Builds a strictly allowlisted minimal environment for spawned child daemons.
/// Never passes `HF_TOKEN`, cloud credentials, Clerk keys, or arbitrary parent env vars.
pub fn sanitized_daemon_env(
    parent_env: impl IntoIterator<Item = (String, String)>,
    extra: &[(&str, &str)],
) -> BTreeMap<String, String> {
    const ALLOWED_KEYS: &[&str] = &["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "TZ", "USER"];
    let mut out = BTreeMap::new();
    for (k, v) in parent_env {
        if ALLOWED_KEYS.contains(&k.as_str()) {
            out.insert(k, v);
        }
    }
    for (k, v) in extra {
        out.insert((*k).to_string(), (*v).to_string());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    #[test]
    fn pillar_directories_and_sockets_are_strictly_isolated_and_0700() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("mpl-rt")).unwrap();

        assert_ne!(paths.oips_state_dir, paths.oags_state_dir);
        assert_ne!(paths.oips_state_dir, paths.ballast_state_dir);
        assert_ne!(paths.oags_state_dir, paths.ballast_state_dir);
        assert_ne!(paths.oips_evidence_log(), paths.oags_evidence_log());
        assert_ne!(paths.oips_socket("service"), paths.oags_socket("service"));
        assert_ne!(
            paths.oips_socket("service"),
            paths.ballast_socket("service")
        );

        for dir in [
            &paths.root,
            &paths.cache_dir,
            &paths.staging_dir,
            &paths.oips_state_dir,
            &paths.oags_state_dir,
            &paths.ballast_state_dir,
            &paths.ballast_fixtures_dir,
        ] {
            let mode = fs::metadata(dir).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "dir {} must be 0o700", dir.display());
        }
    }

    #[test]
    fn symlink_runtime_dir_is_rejected() {
        let tmp = tempdir().unwrap();
        let real = tmp.path().join("real");
        fs::create_dir(&real).unwrap();
        let link = tmp.path().join("link");
        symlink(&real, &link).unwrap();

        let err = ensure_private_dir(&link).unwrap_err();
        assert!(matches!(err, RuntimeDirError::SymlinkRejected(_)));
    }

    #[test]
    fn sanitized_daemon_env_strips_all_secrets() {
        let parent = vec![
            ("PATH".into(), "/usr/bin:/bin".into()),
            ("HOME".into(), "/Users/dev".into()),
            ("HF_TOKEN".into(), "hf_secret_token".into()),
            ("AWS_SECRET_ACCESS_KEY".into(), "aws_secret".into()),
            ("CLERK_SECRET_KEY".into(), "sk_live_secret".into()),
            ("GITHUB_TOKEN".into(), "ghp_secret".into()),
        ];
        let env = sanitized_daemon_env(parent, &[("MPL_PILLAR", "oips")]);
        assert_eq!(env.get("PATH").map(String::as_str), Some("/usr/bin:/bin"));
        assert_eq!(env.get("MPL_PILLAR").map(String::as_str), Some("oips"));
        assert!(!env.contains_key("HF_TOKEN"));
        assert!(!env.contains_key("AWS_SECRET_ACCESS_KEY"));
        assert!(!env.contains_key("CLERK_SECRET_KEY"));
        assert!(!env.contains_key("GITHUB_TOKEN"));
    }
}
