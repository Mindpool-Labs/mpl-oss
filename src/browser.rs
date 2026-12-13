#![forbid(unsafe_code)]

use std::fs;
use std::io;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

use directories::BaseDirs;
use serde_json::Value;

use crate::ballast::{
    download_release, ensure_socket_absent_or_private, extract_verified_release, BallastError,
    SocketState,
};
use crate::runtime_dir::{ensure_private_dir, sanitized_daemon_env, RuntimePaths};
use crate::trust::{load_pinned_components_lock, ComponentPin, Pillar};

const GUARD: &str = "oags-browser-guard";
pub const PINNED_BROWSER_VERSION: &str = "v0.1.0";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn guard_pin() -> Result<ComponentPin> {
    load_pinned_components_lock()?
        .components
        .into_iter()
        .find(|pin| {
            pin.id == GUARD && pin.version == PINNED_BROWSER_VERSION && pin.pillar == Pillar::Oags
        })
        .ok_or_else(|| "missing pinned OAGS browser guard".into())
}

pub fn default_guard_binary() -> Result<PathBuf> {
    Ok(BaseDirs::new()
        .ok_or("cannot determine home directory")?
        .home_dir()
        .join(".mpl/bin")
        .join(GUARD))
}

/// Signed v0.1.0 release archive SHA-256 digests from Mindpool-Labs/oags-browser-guard SHA256SUMS.
pub const PINNED_BROWSER_ARCHIVE_SHA256_DARWIN_ARM64: &str =
    "f757a4b1cdb03e003f374ba54d210c8add224d273ee9b0d81e15dc2e8885c85e";
pub const PINNED_BROWSER_ARCHIVE_SHA256_LINUX_ARM64: &str =
    "0c99ad199eff75b0fdd0be0db474cbdd8c5bf23a25ed5890844195abd9d11287";
pub const PINNED_BROWSER_ARCHIVE_SHA256_LINUX_X86_64: &str =
    "92e64763c9fbfa67c6eb08108d5fc3f548368cd65482a05cc22212efa7a5ab75";

pub fn pinned_archive_sha256(target: &str) -> Result<&'static str> {
    match target {
        "aarch64-apple-darwin" => Ok(PINNED_BROWSER_ARCHIVE_SHA256_DARWIN_ARM64),
        "aarch64-unknown-linux-gnu" => Ok(PINNED_BROWSER_ARCHIVE_SHA256_LINUX_ARM64),
        "x86_64-unknown-linux-gnu" => Ok(PINNED_BROWSER_ARCHIVE_SHA256_LINUX_X86_64),
        _ => Err("no pinned release digest for browser guard target".into()),
    }
}

#[derive(Debug)]
pub struct BrowserInstallOptions {
    pub expected_sha256: Option<String>,
    pub dest: Option<PathBuf>,
}

#[derive(Debug)]
pub struct BrowserInstallPlan {
    pub asset_url: String,
    pub binary: PathBuf,
    pub expected_sha256: String,
}

fn validate_digest(digest: &str) -> Result<()> {
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err("SHA-256 must contain 64 lowercase hex digits".into());
    }
    Ok(())
}

pub fn install_browser_guard_plan(opts: &BrowserInstallOptions) -> Result<BrowserInstallPlan> {
    let pin = guard_pin()?;
    let target = match (std::env::consts::ARCH, std::env::consts::OS) {
        ("aarch64", "macos") => "aarch64-apple-darwin",
        ("aarch64", "linux") => "aarch64-unknown-linux-gnu",
        ("x86_64", "linux") => "x86_64-unknown-linux-gnu",
        _ => return Err("unsupported browser guard target".into()),
    };
    let pinned_digest = pinned_archive_sha256(target)?;
    let expected_sha256 = match &opts.expected_sha256 {
        Some(override_digest) => {
            validate_digest(override_digest)?;
            if override_digest != pinned_digest {
                return Err("expected_sha256 does not match compiled-in release pin".into());
            }
            override_digest.clone()
        }
        None => pinned_digest.to_string(),
    };
    let binary = match &opts.dest {
        Some(dir) => {
            path_arg(dir)?;
            dir.join(GUARD)
        }
        None => default_guard_binary()?,
    };
    let version = pin.version;
    Ok(BrowserInstallPlan {
        asset_url: format!(
            "{}/releases/download/{version}/{GUARD}-{version}-{target}.tar.gz",
            pin.repo
        ),
        binary,
        expected_sha256,
    })
}

fn release_error(error: BallastError) -> Box<dyn std::error::Error> {
    match error {
        BallastError::InstallFailed(reason) => {
            format!("browser guard install failed: {reason}").into()
        }
        other => other.into(),
    }
}

fn install_archive(plan: &BrowserInstallPlan, bytes: &[u8]) -> Result<()> {
    let dir = plan.binary.parent().ok_or("missing install directory")?;
    extract_verified_release(bytes, &plan.expected_sha256, dir, GUARD, None)
        .map_err(release_error)?;
    Ok(())
}

pub async fn install_browser_guard(opts: &BrowserInstallOptions) -> Result<PathBuf> {
    let plan = install_browser_guard_plan(opts)?;
    let bytes = download_release(&plan.asset_url)
        .await
        .map_err(release_error)?;
    install_archive(&plan, &bytes)?;
    Ok(plan.binary)
}

#[derive(Debug)]
pub struct BrowserServeOptions {
    pub chromium_bin: PathBuf,
    pub chromium_sha256: Option<String>,
    pub readonly_policy: bool,
    pub operator_sock: Option<PathBuf>,
    pub ledger: PathBuf,
    pub keys_dir: PathBuf,
}

fn path_arg(path: &Path) -> Result<&str> {
    let value = path.to_str().ok_or("expected a UTF-8 path")?;
    if value.trim().is_empty() || value.starts_with('-') || value.chars().any(char::is_control) {
        return Err("empty or invalid browser path".into());
    }
    Ok(value)
}

fn chromium_args(action: &str, bin: &Path, digest: Option<&str>) -> Result<Vec<String>> {
    let mut args = vec![
        action.into(),
        "--chromium-bin".into(),
        path_arg(bin)?.into(),
    ];
    if let Some(sha) = digest {
        validate_digest(sha)?;
        args.extend(["--chromium-sha256".into(), sha.into()]);
    }
    Ok(args)
}

fn ledger_args(ledger: &Path, keys_dir: &Path) -> Result<[String; 4]> {
    if ledger == keys_dir {
        return Err("ledger and key directory must be separate".into());
    }
    Ok([
        "--ledger".into(),
        path_arg(ledger)?.into(),
        "--keys-dir".into(),
        path_arg(keys_dir)?.into(),
    ])
}

pub fn build_serve_args(opts: &BrowserServeOptions) -> Result<Vec<String>> {
    let mut args = chromium_args(
        "serve-mcp",
        &opts.chromium_bin,
        opts.chromium_sha256.as_deref(),
    )?;
    match (opts.readonly_policy, &opts.operator_sock) {
        (true, None) => args.push("--readonly-policy".into()),
        (false, Some(sock)) if sock != &opts.ledger && sock != &opts.keys_dir => {
            args.extend(["--operator-sock".into(), path_arg(sock)?.into()]);
        }
        _ => {
            return Err(
                "choose exactly one of --readonly-policy or a separate --operator-sock".into(),
            )
        }
    }
    args.extend(ledger_args(&opts.ledger, &opts.keys_dir)?);
    Ok(args)
}

pub fn build_doctor_args(bin: &Path, digest: Option<&str>) -> Result<Vec<String>> {
    chromium_args("doctor", bin, digest)
}

pub fn build_verify_ledger_args(ledger: &Path, keys_dir: &Path) -> Result<Vec<String>> {
    let mut args = vec!["verify-ledger".into()];
    args.extend(ledger_args(ledger, keys_dir)?);
    Ok(args)
}

fn guard_command(binary: &Path, args: Vec<String>) -> Result<Command> {
    if !binary.is_absolute() {
        return Err("guard binary path must be absolute".into());
    }
    let meta = fs::symlink_metadata(binary)?;
    if !meta.is_file() || meta.permissions().mode() & 0o022 != 0 {
        return Err("guard must be a regular file without group or public write access".into());
    }
    let mut cmd = Command::new(binary);
    cmd.env_clear()
        .envs(sanitized_daemon_env(std::env::vars(), &[]))
        .args(args);
    Ok(cmd)
}

fn check_state_path(paths: &RuntimePaths, path: &Path, directory: bool) -> Result<()> {
    if path.parent() != Some(paths.browser_dir().as_path())
        || path.file_name().is_none()
        || path == paths.browser_operator_socket()
    {
        return Err(format!(
            "expected a separate file or directory directly under {}",
            paths.browser_dir().display()
        )
        .into());
    }
    match fs::symlink_metadata(path) {
        Ok(m) if (directory && m.is_dir()) || (!directory && m.is_file() && m.nlink() == 1) => {
            Ok(())
        }
        Ok(_) => Err("unexpected browser state file type or link".into()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Inherit stdin and stdout unchanged for MCP transport.
pub fn run_browser_serve(
    paths: &RuntimePaths,
    binary: &Path,
    opts: &BrowserServeOptions,
) -> Result<()> {
    let mut cmd = guard_command(binary, build_serve_args(opts)?)?;
    ensure_private_dir(&paths.browser_dir())?;
    if let Some(sock) = &opts.operator_sock {
        if sock != &paths.browser_operator_socket() {
            return Err(
                "operator socket must be browser/operator.sock in the runtime directory".into(),
            );
        }
        if ensure_socket_absent_or_private(sock)? != SocketState::Private0600 {
            return Err("operator mode requires an existing 0o600 browser/operator.sock".into());
        }
    }
    check_state_path(paths, &opts.ledger, false)?;
    check_state_path(paths, &opts.keys_dir, true)?;
    ensure_private_dir(&opts.keys_dir)?;
    let status = cmd.status()?;
    if !status.success() {
        return Err(format!("browser serve-mcp failed ({status})").into());
    }
    Ok(())
}

pub fn run_browser_doctor(binary: &Path, chromium: &Path, digest: Option<&str>) -> Result<Value> {
    let output = guard_command(binary, build_doctor_args(chromium, digest)?)?.output()?;
    if !output.status.success() {
        return Err(format!("browser doctor failed ({})", output.status).into());
    }
    #[derive(serde::Deserialize)]
    struct Posture {
        ok: bool,
        #[serde(flatten)]
        details: serde_json::Map<String, Value>,
    }
    let Posture { ok, mut details } = serde_json::from_slice(&output.stdout)?;
    if !ok {
        return Err("browser doctor did not report ok=true".into());
    }
    details.insert("ok".into(), Value::Bool(ok));
    Ok(Value::Object(details))
}

pub fn run_browser_verify_ledger(binary: &Path, ledger: &Path, keys_dir: &Path) -> Result<()> {
    let status = guard_command(binary, build_verify_ledger_args(ledger, keys_dir)?)?.status()?;
    if !status.success() {
        return Err(format!("browser verify-ledger failed ({status})").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_dir::set_private_file_mode;
    use crate::trust::sha256_hex;
    use std::os::unix::{fs::symlink, net::UnixListener};
    use tempfile::tempdir;

    fn serve_options(paths: &RuntimePaths) -> BrowserServeOptions {
        BrowserServeOptions {
            chromium_bin: "/opt/Chrome Browser".into(),
            chromium_sha256: None,
            readonly_policy: true,
            operator_sock: None,
            ledger: paths.browser_dir().join("receipts.jsonl"),
            keys_dir: paths.browser_dir().join("keys"),
        }
    }

    #[test]
    fn verified_pin_selects_release_archive_and_destination() {
        let pin = guard_pin().unwrap();
        assert_eq!(pin.version, "v0.1.0");
        assert_eq!(
            pin.repo,
            "https://github.com/Mindpool-Labs/oags-browser-guard"
        );
        assert_eq!(pin.license, "Apache-2.0");
        let mut opts = BrowserInstallOptions {
            expected_sha256: None,
            dest: None,
        };
        let plan = install_browser_guard_plan(&opts).unwrap();
        assert!(plan.binary.ends_with(".mpl/bin/oags-browser-guard"));
        assert!(plan.asset_url.starts_with(&format!(
            "{}/releases/download/v0.1.0/oags-browser-guard-v0.1.0-{}-",
            pin.repo,
            std::env::consts::ARCH
        )));
        assert!(plan.asset_url.ends_with(".tar.gz"));
        assert_eq!(plan.expected_sha256.len(), 64);
        opts.expected_sha256 = Some("a".repeat(64));
        assert!(install_browser_guard_plan(&opts).is_err());
        opts.expected_sha256 = Some(String::new());
        assert!(install_browser_guard_plan(&opts).is_err());
    }

    #[test]
    fn install_checks_digest_before_replacing_binary_and_extracts_only_guard() {
        use flate2::{write::GzEncoder, Compression};
        let tmp = tempdir().unwrap();
        let mut archive = tar::Builder::new(GzEncoder::new(Vec::new(), Compression::fast()));
        for name in [GUARD, "ballast"] {
            let mut header = tar::Header::new_gnu();
            header.set_size(3);
            header.set_mode(0o755);
            header.set_cksum();
            archive.append_data(&mut header, name, &b"new"[..]).unwrap();
        }
        let bytes = archive.into_inner().unwrap().finish().unwrap();
        let mut plan = install_browser_guard_plan(&BrowserInstallOptions {
            dest: Some(tmp.path().join("bin")),
            expected_sha256: None,
        })
        .unwrap();
        plan.expected_sha256 = sha256_hex(&bytes);
        install_archive(&plan, &bytes).unwrap();
        assert_eq!(fs::read(&plan.binary).unwrap(), b"new");
        assert!(!tmp.path().join("bin/ballast").exists());
        fs::write(&plan.binary, "keep").unwrap();
        plan.expected_sha256 = "0".repeat(64);
        assert!(install_archive(&plan, &bytes)
            .unwrap_err()
            .to_string()
            .contains("SHA-256 mismatch"));
        assert_eq!(fs::read(&plan.binary).unwrap(), b"keep");
    }

    #[test]
    fn command_plans_are_exact_and_preserve_spaces() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().into()).unwrap();
        let mut opts = serve_options(&paths);
        opts.ledger = "ledger".into();
        opts.keys_dir = "keys".into();
        let sha = "ab".repeat(32);
        assert_eq!(
            build_serve_args(&opts).unwrap(),
            [
                "serve-mcp",
                "--chromium-bin",
                "/opt/Chrome Browser",
                "--readonly-policy",
                "--ledger",
                "ledger",
                "--keys-dir",
                "keys"
            ]
        );
        opts.readonly_policy = false;
        opts.operator_sock = Some("operator.sock".into());
        opts.chromium_sha256 = Some(sha.clone());
        assert_eq!(
            build_serve_args(&opts).unwrap(),
            [
                "serve-mcp",
                "--chromium-bin",
                "/opt/Chrome Browser",
                "--chromium-sha256",
                &sha,
                "--operator-sock",
                "operator.sock",
                "--ledger",
                "ledger",
                "--keys-dir",
                "keys"
            ]
        );
        assert_eq!(
            build_doctor_args(&opts.chromium_bin, Some(&sha)).unwrap(),
            [
                "doctor",
                "--chromium-bin",
                "/opt/Chrome Browser",
                "--chromium-sha256",
                &sha
            ]
        );
        assert_eq!(
            build_doctor_args(&opts.chromium_bin, None).unwrap(),
            ["doctor", "--chromium-bin", "/opt/Chrome Browser"]
        );
        assert_eq!(
            build_verify_ledger_args(&opts.ledger, &opts.keys_dir).unwrap(),
            ["verify-ledger", "--ledger", "ledger", "--keys-dir", "keys"]
        );
    }

    #[test]
    fn invalid_arguments_are_rejected_before_launch() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().into()).unwrap();
        let mut opts = serve_options(&paths);
        opts.readonly_policy = false;
        assert!(build_serve_args(&opts).is_err());
        opts.operator_sock = Some(paths.browser_operator_socket());
        opts.readonly_policy = true;
        assert!(build_serve_args(&opts).is_err());
        opts.operator_sock = None;
        opts.chromium_sha256 = Some("Z".repeat(64));
        assert!(build_serve_args(&opts).is_err());
        for bad in ["", "  ", "--other", "x\0y", "\n"] {
            assert!(build_doctor_args(Path::new(bad), None).is_err());
            assert!(build_verify_ledger_args(Path::new(bad), &opts.keys_dir).is_err());
            assert!(build_verify_ledger_args(&opts.ledger, Path::new(bad)).is_err());
        }
    }

    fn fake_guard(root: &Path, script: &str) -> PathBuf {
        let bin = root.join(GUARD);
        fs::write(&bin, format!("#!/bin/sh\n{script}\n")).unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o700)).unwrap();
        bin
    }

    #[test]
    fn browser_directory_and_evidence_are_isolated() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().into()).unwrap();
        let dir = paths.browser_dir();
        assert_eq!(dir, paths.root.join("browser"));
        assert_eq!(
            fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        let sock = paths.browser_operator_socket();
        assert_eq!(sock, dir.join("operator.sock"));
        let binary = fake_guard(tmp.path(), "exit 0");
        let mut opts = serve_options(&paths);
        run_browser_serve(&paths, &binary, &opts).unwrap();
        assert_eq!(fs::metadata(&opts.keys_dir).unwrap().mode() & 0o777, 0o700);
        opts.readonly_policy = false;
        for other in [
            &paths.oips_state_dir,
            &paths.oags_state_dir,
            &paths.ballast_state_dir,
        ] {
            opts.operator_sock = Some(other.join("operator.sock"));
            assert!(run_browser_serve(&paths, &binary, &opts).is_err());
        }
        opts.operator_sock = Some(sock.clone());
        assert!(run_browser_serve(&paths, &binary, &opts).is_err());
        fs::write(&sock, "not a socket").unwrap();
        assert!(run_browser_serve(&paths, &binary, &opts).is_err());
        opts.readonly_policy = true;
        opts.operator_sock = None;
        opts.ledger = paths.oags_evidence_log();
        assert!(run_browser_serve(&paths, &binary, &opts).is_err());
        opts.ledger = dir.join("linked");
        fs::write(paths.oags_evidence_log(), "keep").unwrap();
        fs::hard_link(paths.oags_evidence_log(), &opts.ledger).unwrap();
        assert!(run_browser_serve(&paths, &binary, &opts).is_err());
        opts.ledger = dir.join("symlink");
        symlink(paths.oags_evidence_log(), &opts.ledger).unwrap();
        assert!(run_browser_serve(&paths, &binary, &opts).is_err());
    }

    #[test]
    fn operator_requires_a_private_unix_socket() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().into()).unwrap();
        let sock = paths.browser_operator_socket();
        let _listener = UnixListener::bind(&sock).unwrap();
        let binary = fake_guard(tmp.path(), "exit 0");
        let mut opts = serve_options(&paths);
        opts.readonly_policy = false;
        opts.operator_sock = Some(sock.clone());
        fs::set_permissions(&sock, fs::Permissions::from_mode(0o660)).unwrap();
        assert!(run_browser_serve(&paths, &binary, &opts).is_err());
        set_private_file_mode(&sock).unwrap();
        run_browser_serve(&paths, &binary, &opts).unwrap();
    }

    #[test]
    fn doctor_and_verifier_reject_child_failures_and_invalid_posture() {
        let tmp = tempdir().unwrap();
        let chromium = Path::new("/chrome");
        let ledger = Path::new("ledger");
        let keys = Path::new("keys");
        let bin = fake_guard(
            tmp.path(),
            r#"case "$1" in
            doctor) echo '{"ok":true}' ;;
            verify-ledger) exit 0 ;;
            *) exit 1 ;;
        esac"#,
        );
        assert_eq!(
            run_browser_doctor(&bin, chromium, None).unwrap()["ok"],
            true
        );
        run_browser_verify_ledger(&bin, ledger, keys).unwrap();
        for response in [
            "invalid",
            "[]",
            "{}",
            r#"{"ok":false}"#,
            r#"{"ok":"true"}"#,
            r#"{"ok":false,"ok":true}"#,
        ] {
            fake_guard(tmp.path(), &format!("echo '{response}'"));
            assert!(run_browser_doctor(&bin, chromium, None).is_err());
        }
        fake_guard(
            tmp.path(),
            r#"if [ "$1" = doctor ]; then echo '{"ok":true}'; fi; exit 2"#,
        );
        assert!(run_browser_doctor(&bin, chromium, None).is_err());
        assert!(run_browser_verify_ledger(&bin, ledger, keys).is_err());
    }
}
