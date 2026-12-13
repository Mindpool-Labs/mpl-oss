#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

use mpl_oss::academy::{
    delete_token_from_keychain, execute_local_lab_checks, run_device_login,
    submit_lab_verification, DEFAULT_ACADEMY_BASE_URL,
};
use mpl_oss::ballast::{
    generate_serve_plan_with_options, init_ballast_local, install_ballast_release,
    issue_ballast_oags_grant, profile_status as ballast_status, run_ballast_attest,
    run_ballast_chat, run_ballast_fixture_demo, run_ballast_serve, run_ballast_verify_ledger,
    AssuranceTier, BallastAttestOptions, BallastBackend, BallastChatOptions, BallastServeOptions,
    ServePlanOptions, DEFAULT_BALLAST_LISTEN, DEFAULT_BALLAST_URL,
};
use mpl_oss::browser::{self, BrowserInstallOptions, BrowserServeOptions};
use mpl_oss::bundle::{export_bundle, import_bundle};
use mpl_oss::fips::run_fips_check;
use mpl_oss::models::{discover_unpinned_hf_repos, pull_pack};
use mpl_oss::oags::{
    decide_fixture_grant, decide_live_grant_over_socket, profile_status as oags_status,
};
use mpl_oss::oips::{profile_status as oips_status, run_oips_demo};
use mpl_oss::runtime_dir::RuntimePaths;
use mpl_oss::studio::{run_studio, DEFAULT_STUDIO_PORT};
use mpl_oss::trust::{load_pinned_catalog, load_pinned_components_lock};

#[derive(Debug, Parser)]
#[command(
    name = "mpl",
    version,
    about = "Mindpool Developer Edition CLI & Local Studio for Sovereign AI infrastructure"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Profile {
    Oips,
    Oags,
    Ballast,
    Full,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBallastBackend {
    LlamaCpp,
    Mlx,
    Vllm,
    Sglang,
}

impl From<CliBallastBackend> for BallastBackend {
    fn from(b: CliBallastBackend) -> Self {
        match b {
            CliBallastBackend::LlamaCpp => Self::LlamaCpp,
            CliBallastBackend::Mlx => Self::Mlx,
            CliBallastBackend::Vllm => Self::Vllm,
            CliBallastBackend::Sglang => Self::Sglang,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliAssuranceTier {
    SovereignLocal,
    ConfidentialCpu,
    ConfidentialGpu,
}

impl From<CliAssuranceTier> for AssuranceTier {
    fn from(t: CliAssuranceTier) -> Self {
        match t {
            CliAssuranceTier::SovereignLocal => Self::SovereignLocal,
            CliAssuranceTier::ConfidentialCpu => Self::ConfidentialCpu,
            CliAssuranceTier::ConfidentialGpu => Self::ConfidentialGpu,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// List release-pinned Mindpool-Labs models (and optionally discover unpinned HF repos)
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Pull a release-pinned open-weight GGUF pack with exact commit SHA & SHA-256 verification
    Pull { pack_id: String },
    /// Export or import air-gapped offline bundles
    Bundle {
        #[command(subcommand)]
        action: BundleAction,
    },
    /// Inspect isolated Pillar 01 (oips) / Pillar 02 (oags) runtime profiles
    Status {
        #[arg(long, value_enum, default_value = "full")]
        profile: Profile,
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Run a headless local Pillar 01 + Pillar 02 demonstration
    Demo {
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Approve or deny a Pillar 02 Task Runtime scoped grant via the local CLI authority
    Approve {
        grant_id: String,
        #[arg(long)]
        deny: bool,
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Report local mindpool-fips build & cryptographic readiness
    FipsCheck,
    /// Install and run the isolated OAGS browser guard
    Browser {
        /// Absolute path to a guard installed in a custom directory
        #[arg(long, global = true)]
        guard_bin: Option<PathBuf>,
        #[command(subcommand)]
        action: BrowserAction,
    },
    /// Inspect Ballast v1.0.2 attested inference plane, install verified binaries, and run live attested inference
    Ballast {
        #[command(subcommand)]
        action: BallastAction,
    },
    /// Authenticate with academy.mindpool.io via OAuth 2.0 Device Flow (OS keychain)
    Auth {
        #[command(subcommand)]
        action: AuthAction,
    },
    /// Verify and submit Academy hands-on lab checks
    Lab {
        #[command(subcommand)]
        action: LabAction,
    },
    /// Launch hardened loopback-only Local Web Studio (127.0.0.1)
    Studio {
        #[arg(long, default_value_t = DEFAULT_STUDIO_PORT)]
        port: u16,
        #[arg(long)]
        fixtures_only: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    List {
        #[arg(long)]
        discover: bool,
    },
}

#[derive(Debug, Subcommand)]
enum BundleAction {
    Export {
        #[arg(long, required = true)]
        pack: Vec<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        fixtures_only: bool,
    },
    Import {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        allow_fixtures: bool,
    },
}

#[derive(Debug, Subcommand)]
enum BrowserAction {
    /// Install the pinned guard release after checking the compiled-in archive digest
    Install {
        /// Optional lowercase SHA-256 confirmation (must match the compiled-in release pin)
        #[arg(long)]
        expected_sha256: Option<String>,
        /// Private installation directory (default ~/.mpl/bin)
        #[arg(long)]
        dest: Option<PathBuf>,
    },
    /// Serve MCP over standard input and output
    #[command(group(clap::ArgGroup::new("policy").required(true).args(["readonly_policy", "operator_sock"])))]
    Serve {
        #[arg(long)]
        chromium_bin: PathBuf,
        #[arg(long)]
        chromium_sha256: Option<String>,
        /// Use the guard's read-only policy
        #[arg(long)]
        readonly_policy: bool,
        /// Use an existing 0o600 operator socket at the path shown by browser status
        #[arg(long)]
        operator_sock: Option<PathBuf>,
        #[command(flatten)]
        evidence: BrowserEvidence,
    },
    /// Check Chromium posture and print the guard's JSON report
    Doctor {
        #[arg(long)]
        chromium_bin: PathBuf,
        #[arg(long)]
        chromium_sha256: Option<String>,
    },
    /// Verify the browser receipt chain with the guard
    VerifyLedger(BrowserEvidence),
    /// Show the pinned release, local binary and isolated state paths
    Status,
}

#[derive(Debug, clap::Args, Default)]
struct BrowserEvidence {
    /// Receipt ledger (default browser/receipts.jsonl)
    #[arg(long)]
    ledger: Option<PathBuf>,
    /// Verification keys (default browser/keys)
    #[arg(long)]
    keys_dir: Option<PathBuf>,
}

impl BrowserEvidence {
    fn resolve(self, paths: &RuntimePaths) -> (PathBuf, PathBuf) {
        (
            self.ledger
                .unwrap_or_else(|| paths.browser_dir().join("receipts.jsonl")),
            self.keys_dir
                .unwrap_or_else(|| paths.browser_dir().join("keys")),
        )
    }
}

async fn run_browser(
    paths: &RuntimePaths,
    guard_bin: Option<PathBuf>,
    action: BrowserAction,
) -> Result<(), Box<dyn std::error::Error>> {
    let binary = || guard_bin.map_or_else(browser::default_guard_binary, Ok);
    match action {
        BrowserAction::Install {
            expected_sha256,
            dest,
        } => {
            let installed = browser::install_browser_guard(&BrowserInstallOptions {
                expected_sha256,
                dest,
            })
            .await?;
            println!(
                "Installed verified browser guard at {}",
                installed.display()
            );
        }
        BrowserAction::Serve {
            chromium_bin,
            chromium_sha256,
            readonly_policy,
            operator_sock,
            evidence,
        } => {
            let (ledger, keys_dir) = evidence.resolve(paths);
            browser::run_browser_serve(
                paths,
                &binary()?,
                &BrowserServeOptions {
                    chromium_bin,
                    chromium_sha256,
                    readonly_policy,
                    operator_sock,
                    ledger,
                    keys_dir,
                },
            )?;
        }
        BrowserAction::Doctor {
            chromium_bin,
            chromium_sha256,
        } => {
            let report =
                browser::run_browser_doctor(&binary()?, &chromium_bin, chromium_sha256.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        BrowserAction::VerifyLedger(evidence) => {
            let (ledger, keys_dir) = evidence.resolve(paths);
            browser::run_browser_verify_ledger(&binary()?, &ledger, &keys_dir)?;
        }
        BrowserAction::Status => {
            let bin = binary()?;
            let (ledger, keys_dir) = BrowserEvidence::default().resolve(paths);
            let report = serde_json::json!({
                "pinned_version": browser::PINNED_BROWSER_VERSION,
                "binary": bin,
                "binary_present": bin.is_file(),
                "state_dir": paths.browser_dir(),
                "operator_socket": mpl_oss::ballast::inspect_private_socket(&paths.browser_operator_socket()),
                "ledger": ledger,
                "keys_dir": keys_dir,
            });
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

#[derive(Debug, Subcommand)]
enum BallastAction {
    /// Inspect Ballast v1.0.2 binary, 0o600 UDS, observed ledgers, and hardware TEE readiness
    Status {
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Download and SHA-256-verify the pinned Ballast GitHub release binary into isolated mpl/bin
    Install {
        #[arg(long)]
        version: Option<String>,
        #[arg(long)]
        expected_sha256: Option<String>,
        #[arg(long)]
        fips: bool,
    },
    /// Bootstrap isolated local TLS 1.3 cert, 0o600 metrics token, and Pillar 02 OAGS issuer keypair
    InitLocal {
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Generate a fail-closed, SHA-256-pinned `ballast serve` invocation plan for a catalog pack
    Plan {
        pack_id: String,
        #[arg(long, value_enum, default_value = "llama-cpp")]
        backend: CliBallastBackend,
        #[arg(long, value_enum, default_value = "sovereign-local")]
        tier: CliAssuranceTier,
        #[arg(long)]
        enable_metrics: bool,
        #[arg(long)]
        spawn_bin: Option<PathBuf>,
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Mint a short-lived, Ballast-compatible Ed25519 `X-OAGS-Grant` envelope
    IssueGrant {
        pack_id: String,
        /// 64-character lowercase hex SHA-256 of the Ballast instance Ed25519 key
        #[arg(long)]
        audience: String,
        #[arg(long, default_value = "local-dev")]
        tenant_id: String,
        #[arg(long, value_enum, default_value = "sovereign-local")]
        min_tier: CliAssuranceTier,
        #[arg(long, default_value_t = 300)]
        ttl_secs: u64,
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Verify a durable Ballast JSONL receipt ledger via the trusted installed `ballast` binary
    VerifyLedger {
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        pubkey: String,
        #[arg(long)]
        expected_min_seq: Option<u64>,
        #[arg(long)]
        expected_head_sha256: Option<String>,
    },
    /// Launch a loopback-only local Ballast proxy wired to `init-local` TLS, OAGS issuer, and optional metrics
    Serve {
        pack_id: String,
        #[arg(long, default_value = DEFAULT_BALLAST_LISTEN)]
        listen: std::net::SocketAddr,
        #[arg(long, value_enum, default_value = "llama-cpp")]
        backend: CliBallastBackend,
        #[arg(long, value_enum, default_value = "sovereign-local")]
        tier: CliAssuranceTier,
        #[arg(long)]
        enable_metrics: bool,
        #[arg(long)]
        spawn_bin: Option<PathBuf>,
        #[arg(long, allow_hyphen_values = true)]
        spawn_arg: Vec<String>,
        #[arg(long)]
        upstream_loopback: Option<std::net::SocketAddr>,
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Fetch and verify live Ballast Ed25519 attestation over pinned TLS 1.3 and print derived audience SHA-256
    Attest {
        #[arg(long, default_value = DEFAULT_BALLAST_URL)]
        url: String,
        #[arg(long)]
        ca_cert: Option<PathBuf>,
        #[arg(long)]
        pin_spki: Option<String>,
        #[arg(long)]
        require_hpke: bool,
        #[arg(long)]
        fixtures_only: bool,
    },
    /// Attest, mint a short-lived Ed25519 OAGS grant, and run a verified chat request against Ballast
    Chat {
        pack_id: String,
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        #[arg(long)]
        prompt_stdin: bool,
        #[arg(long)]
        system_file: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_BALLAST_URL)]
        url: String,
        #[arg(long)]
        ca_cert: Option<PathBuf>,
        #[arg(long)]
        pin_spki: Option<String>,
        #[arg(long)]
        max_tokens: Option<u32>,
        #[arg(long)]
        stream: bool,
        #[arg(long)]
        plaintext: bool,
        #[arg(long, default_value = "local-dev")]
        tenant_id: String,
        #[arg(long, value_enum, default_value = "sovereign-local")]
        min_tier: CliAssuranceTier,
        #[arg(long, default_value_t = 120)]
        timeout_secs: u64,
        #[arg(long)]
        fixtures_only: bool,
    },
}

#[derive(Debug, Subcommand)]
enum AuthAction {
    Login {
        #[arg(long, default_value = DEFAULT_ACADEMY_BASE_URL)]
        academy_url: String,
    },
    Logout,
}

#[derive(Debug, Subcommand)]
enum LabAction {
    Verify {
        lab_id: String,
        #[arg(long)]
        fixtures_only: bool,
        #[arg(long)]
        local_only: bool,
        #[arg(long, default_value = DEFAULT_ACADEMY_BASE_URL)]
        academy_url: String,
    },
}

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let catalog = load_pinned_catalog()?;
    let lock = load_pinned_components_lock()?;
    let paths = RuntimePaths::discover()?;

    match cli.command {
        Commands::Models { action } => match action {
            ModelsAction::List { discover } => {
                println!(
                    "Release-pinned catalog v{} ({} packs):",
                    catalog.catalog_version,
                    catalog.packs.len()
                );
                for p in &catalog.packs {
                    println!(
                        "  - {} ({}, {}, {}GB+ RAM) -> {}@{}",
                        p.pack_id,
                        p.license,
                        p.artifact_path,
                        p.min_ram_gb,
                        p.hf_repo,
                        &p.commit_sha[..12]
                    );
                }
                if discover {
                    println!("\nDiscovering additional Mindpool-Labs Hugging Face repos...");
                    let found = discover_unpinned_hf_repos(&catalog).await?;
                    if found.is_empty() {
                        println!(
                            "  (all public Mindpool-Labs repos are already in the pinned catalog)"
                        );
                    } else {
                        for m in found {
                            println!("  - {} — {}", m.hf_repo, m.status);
                        }
                    }
                }
            }
        },
        Commands::Pull { pack_id } => {
            let dest = pull_pack(&catalog, &paths, &pack_id).await?;
            println!("Verified and cached {pack_id} at {}", dest.display());
        }
        Commands::Bundle { action } => match action {
            BundleAction::Export {
                pack,
                out,
                fixtures_only,
            } => {
                let inv = export_bundle(&catalog, &paths, &pack, &out, fixtures_only)?;
                println!(
                    "Exported {} file(s) to {} (catalog_sha256={})",
                    inv.files.len(),
                    out.display(),
                    inv.catalog_sha256
                );
            }
            BundleAction::Import {
                bundle,
                allow_fixtures,
            } => {
                let promoted = import_bundle(&catalog, &paths, &bundle, allow_fixtures)?;
                println!(
                    "Verified and imported {} file(s) into {}",
                    promoted.len(),
                    if allow_fixtures {
                        paths.fixtures_cache_dir.display()
                    } else {
                        paths.cache_dir.display()
                    }
                );
            }
        },
        Commands::Status {
            profile,
            fixtures_only,
        } => {
            let out = match profile {
                Profile::Oips => serde_json::json!({
                    "components_lock_version": lock.lock_version,
                    "oips": oips_status(&paths, fixtures_only),
                }),
                Profile::Oags => serde_json::json!({
                    "components_lock_version": lock.lock_version,
                    "oags": oags_status(&paths, fixtures_only),
                }),
                Profile::Ballast => serde_json::json!({
                    "components_lock_version": lock.lock_version,
                    "ballast": ballast_status(&paths, fixtures_only),
                }),
                Profile::Full => serde_json::json!({
                    "components_lock_version": lock.lock_version,
                    "oips": oips_status(&paths, fixtures_only),
                    "oags": oags_status(&paths, fixtures_only),
                    "ballast": ballast_status(&paths, fixtures_only),
                }),
            };
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::Demo { fixtures_only } => {
            let oips_res = run_oips_demo(&catalog, &paths, fixtures_only)?;
            if fixtures_only {
                let primary_pack = catalog
                    .packs
                    .first()
                    .ok_or("release-pinned catalog contains no packs")?;
                let ballast_demo = run_ballast_fixture_demo(primary_pack, &paths)?;
                let (grant, manifest) = decide_fixture_grant(&paths, "gr-oags-001", true, None)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "fixtures_only": true,
                        "oips_cases_evaluated": oips_res.len(),
                        "oips_results": oips_res,
                        "ballast_fixture_demo": ballast_demo,
                        "oags_fixture_grant": grant,
                        "oags_evidence_manifest": manifest,
                    }))?
                );
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "fixtures_only": false,
                        "oips_cases_evaluated": oips_res.len(),
                        "oips_results": oips_res,
                        "ballast_live_status": "unavailable (run `mpl ballast plan <pack-id>` and live `ballast serve`, or pass --fixtures-only for synthetic fixture demo)",
                        "oags_note": "Live OAGS approvals require `mpl approve <grant-id>` against the running task-runtime 0o600 Unix socket (or pass --fixtures-only)."
                    }))?
                );
            }
        }
        Commands::Approve {
            grant_id,
            deny,
            fixtures_only,
        } => {
            if fixtures_only {
                let (grant, manifest) = decide_fixture_grant(&paths, &grant_id, !deny, None)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "mode": "fixtures_only",
                        "grant": grant,
                        "evidence_manifest": manifest
                    }))?
                );
            } else {
                let (grant, manifest) =
                    decide_live_grant_over_socket(&paths, &grant_id, !deny).await?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "mode": "live_socket",
                        "grant": grant,
                        "evidence_manifest": manifest
                    }))?
                );
            }
        }
        Commands::FipsCheck => {
            let report = run_fips_check();
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Browser { guard_bin, action } => run_browser(&paths, guard_bin, action).await?,
        Commands::Ballast { action } => match action {
            BallastAction::Status { fixtures_only } => {
                let report = ballast_status(&paths, fixtures_only);
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            BallastAction::Install {
                version,
                expected_sha256,
                fips,
            } => {
                let report = install_ballast_release(
                    &paths,
                    version.as_deref(),
                    expected_sha256.as_deref(),
                    fips,
                )
                .await?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            BallastAction::InitLocal { fixtures_only } => {
                let report = init_ballast_local(&paths, fixtures_only)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            BallastAction::Plan {
                pack_id,
                backend,
                tier,
                enable_metrics,
                spawn_bin,
                fixtures_only,
            } => {
                let plan = generate_serve_plan_with_options(
                    &catalog,
                    &paths,
                    &pack_id,
                    backend.into(),
                    tier.into(),
                    fixtures_only,
                    &ServePlanOptions {
                        enable_metrics,
                        spawn_bin,
                    },
                )?;
                println!("{}", serde_json::to_string_pretty(&plan)?);
            }
            BallastAction::IssueGrant {
                pack_id,
                audience,
                tenant_id,
                min_tier,
                ttl_secs,
                fixtures_only,
            } => {
                let grant = issue_ballast_oags_grant(
                    &catalog,
                    &paths,
                    &pack_id,
                    &audience,
                    &tenant_id,
                    min_tier.into(),
                    ttl_secs,
                    fixtures_only,
                )?;
                println!("{}", serde_json::to_string_pretty(&grant)?);
            }
            BallastAction::VerifyLedger {
                ledger,
                pubkey,
                expected_min_seq,
                expected_head_sha256,
            } => {
                let summary = run_ballast_verify_ledger(
                    &paths,
                    &ledger,
                    &pubkey,
                    expected_min_seq,
                    expected_head_sha256.as_deref(),
                )?;
                println!("{}", serde_json::to_string_pretty(&summary)?);
            }
            BallastAction::Serve {
                pack_id,
                listen,
                backend,
                tier,
                enable_metrics,
                spawn_bin,
                spawn_arg,
                upstream_loopback,
                fixtures_only,
            } => {
                run_ballast_serve(
                    &catalog,
                    &paths,
                    &pack_id,
                    &BallastServeOptions {
                        listen,
                        backend: backend.into(),
                        tier: tier.into(),
                        enable_metrics,
                        spawn_bin,
                        spawn_args: spawn_arg,
                        upstream_loopback,
                        fixtures_only,
                    },
                )
                .await?;
            }
            BallastAction::Attest {
                url,
                ca_cert,
                pin_spki,
                require_hpke,
                fixtures_only,
            } => {
                let report = run_ballast_attest(
                    &paths,
                    &BallastAttestOptions {
                        url,
                        ca_cert,
                        pin_spki,
                        require_hpke,
                        fixtures_only,
                    },
                )
                .await?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            BallastAction::Chat {
                pack_id,
                prompt_file,
                prompt_stdin,
                system_file,
                url,
                ca_cert,
                pin_spki,
                max_tokens,
                stream,
                plaintext,
                tenant_id,
                min_tier,
                timeout_secs,
                fixtures_only,
            } => {
                run_ballast_chat(
                    &catalog,
                    &paths,
                    &BallastChatOptions {
                        pack_id,
                        prompt_file,
                        prompt_stdin,
                        system_file,
                        url,
                        ca_cert,
                        pin_spki,
                        max_tokens,
                        stream,
                        plaintext,
                        tenant_id,
                        min_tier: min_tier.into(),
                        timeout_secs,
                        fixtures_only,
                    },
                )
                .await?;
            }
        },
        Commands::Auth { action } => match action {
            AuthAction::Login { academy_url } => {
                run_device_login(&academy_url).await?;
            }
            AuthAction::Logout => {
                let removed = delete_token_from_keychain()?;
                if removed {
                    println!("Removed Academy CLI token from OS keychain.");
                } else {
                    println!("No Academy CLI token was stored in OS keychain.");
                }
            }
        },
        Commands::Lab { action } => match action {
            LabAction::Verify {
                lab_id,
                fixtures_only,
                local_only,
                academy_url,
            } => {
                if local_only {
                    let res = execute_local_lab_checks(
                        &catalog,
                        &paths,
                        &lab_id,
                        "local-dry-run",
                        fixtures_only,
                    )?;
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    let resp = submit_lab_verification(
                        &catalog,
                        &paths,
                        &academy_url,
                        &lab_id,
                        fixtures_only,
                    )
                    .await?;
                    println!("{}", serde_json::to_string_pretty(&resp)?);
                }
            }
        },
        Commands::Studio {
            port,
            fixtures_only,
        } => {
            run_studio(port, fixtures_only, catalog, paths).await?;
        }
    }

    Ok(())
}
