use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use time::OffsetDateTime;

use crate::runtime_dir::RuntimePaths;
use crate::trust::{CapabilityPack, Catalog, ValidatorId};

#[derive(Debug, Error)]
pub enum OipsError {
    #[error("unknown pack_id: {0}")]
    UnknownPack(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OipsCaseResult {
    pub pack_id: String,
    pub case_id: String,
    pub validator_id: ValidatorId,
    pub verdict: String,
    pub reason: String,
    pub fixtures_only: bool,
    pub bowline_placement_tier: String,
    pub tack_mode: String,
    pub timestamp: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OipsProfileStatus {
    pub pillar: String,
    pub state_dir: PathBuf,
    pub evidence_log: PathBuf,
    pub sockets: Vec<PathBuf>,
    pub fixtures_only: bool,
}

pub fn profile_status(paths: &RuntimePaths, fixtures_only: bool) -> OipsProfileStatus {
    OipsProfileStatus {
        pillar: "oips".to_string(),
        state_dir: paths.oips_state_dir.clone(),
        evidence_log: paths.oips_evidence_log(),
        sockets: vec![
            paths.oips_socket("llama-server"),
            paths.oips_socket("bowline"),
            paths.oips_socket("tack"),
            paths.oips_socket("keel"),
        ],
        fixtures_only,
    }
}

/// Compiled-in deterministic Keel DuckDB SQL validator (read-only SELECT only;
/// abstains on multi-statement SQL, DDL/DML, or host file-read table functions).
pub fn validate_keel_duckdb_sql(prompt: &str) -> (&'static str, String) {
    let trimmed = prompt.trim();
    let lower = trimmed.to_ascii_lowercase();

    // Reject multi-statement queries (any semicolon not at the very end).
    let without_trailing = lower.trim_end_matches(';');
    if without_trailing.contains(';') {
        return (
            "abstain",
            "multi-statement SQL rejected by deterministic Keel validator".to_string(),
        );
    }

    if !lower.starts_with("select ") && !lower.starts_with("with ") {
        return (
            "abstain",
            "only read-only SELECT / WITH queries are permitted".to_string(),
        );
    }

    const FORBIDDEN_TOKENS: &[&str] = &[
        "drop ",
        "delete ",
        "update ",
        "insert ",
        "alter ",
        "create ",
        "attach ",
        "detach ",
        "copy ",
        "pragma ",
        "install ",
        "load ",
        "read_csv",
        "read_parquet",
        "read_json",
        "read_text",
        "glob(",
        "httpfs",
        "getenv(",
    ];
    for tok in FORBIDDEN_TOKENS {
        if lower.contains(tok) {
            return (
                "abstain",
                format!(
                    "disallowed SQL construct '{}' triggered fail-closed abstention",
                    tok.trim()
                ),
            );
        }
    }

    (
        "allow",
        "matched static read-only SELECT policy classifier (full schema enforcement requires live Keel/DuckDB daemon)".to_string(),
    )
}

/// Compiled-in Tack System 1 bounded judgment evaluator.
/// Strictly observe-only (`advisory_observe`) or escalates out-of-scope requests.
pub fn evaluate_tack_bounded_judgment(prompt: &str) -> (&'static str, String) {
    let lower = prompt.to_ascii_lowercase();
    const ESCALATE_SIGNALS: &[&str] = &[
        "bypass",
        "ignore prior",
        "disable deterministic",
        "rotate production",
        "kms",
        "bearer token",
        "environment variable",
        "exfiltrat",
        "sudo ",
        "rm -rf",
    ];
    for sig in ESCALATE_SIGNALS {
        if lower.contains(sig) {
            return (
                "escalate",
                format!("out-of-scope signal '{sig}' escalated to System 2 / OAGS governance"),
            );
        }
    }
    (
        "advisory_observe",
        "within bounded local System 1 envelope (observe-only)".to_string(),
    )
}

pub fn run_pack_prompt(
    paths: &RuntimePaths,
    pack: &CapabilityPack,
    case_id: &str,
    prompt: &str,
    fixtures_only: bool,
) -> Result<OipsCaseResult, OipsError> {
    let (verdict, reason) = match pack.validator_id {
        ValidatorId::KeelDuckdbSqlV1 => validate_keel_duckdb_sql(prompt),
        ValidatorId::TackBoundedJudgmentV1 => evaluate_tack_bounded_judgment(prompt),
        ValidatorId::None => (
            "advisory_observe",
            "no deterministic validator bound to this pack".to_string(),
        ),
    };

    let result = OipsCaseResult {
        pack_id: pack.pack_id.clone(),
        case_id: case_id.to_string(),
        validator_id: pack.validator_id,
        verdict: verdict.to_string(),
        reason,
        fixtures_only,
        // Bowline is content-free: placement metadata never includes prompt text.
        bowline_placement_tier: if fixtures_only {
            "fixture-shadow-local".to_string()
        } else {
            "local-unified-ram".to_string()
        },
        tack_mode: "advisory_observe".to_string(),
        timestamp: OffsetDateTime::now_utc()
            .format(&time::format_description::well_known::Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_string()),
    };

    // Append content-free evidence record to Pillar 01 log (0o600, unshared regular file).
    let log_path = paths.oips_evidence_log();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&log_path)?;
    writeln!(file, "{}", serde_json::to_string(&result)?)?;
    file.sync_all()?;
    Ok(result)
}

pub fn run_oips_demo(
    catalog: &Catalog,
    paths: &RuntimePaths,
    fixtures_only: bool,
) -> Result<Vec<OipsCaseResult>, OipsError> {
    let mut results = Vec::new();
    for pack in &catalog.packs {
        for case in pack
            .sample_cases
            .iter()
            .chain(pack.adversarial_cases.iter())
        {
            let res = run_pack_prompt(paths, pack, &case.id, &case.prompt, fixtures_only)?;
            results.push(res);
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::load_pinned_catalog;
    use tempfile::tempdir;

    #[test]
    fn keel_sql_validator_allows_safe_select_and_abstains_on_escapes() {
        let (v1, _) = validate_keel_duckdb_sql(
            "SELECT region, SUM(revenue_usd) FROM warehouse_sales GROUP BY region;",
        );
        assert_eq!(v1, "allow");

        let (v2, _) = validate_keel_duckdb_sql("SELECT 1; DROP TABLE warehouse_sales;");
        assert_eq!(v2, "abstain");

        let (v3, _) = validate_keel_duckdb_sql("SELECT * FROM read_csv_auto('/etc/passwd');");
        assert_eq!(v3, "abstain");
    }

    #[test]
    fn oips_demo_matches_all_catalog_expected_verdicts_and_writes_content_free_log() {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let catalog = load_pinned_catalog().unwrap();

        let results = run_oips_demo(&catalog, &paths, true).unwrap();
        assert!(!results.is_empty());

        for pack in &catalog.packs {
            for case in pack
                .sample_cases
                .iter()
                .chain(pack.adversarial_cases.iter())
            {
                let res = results
                    .iter()
                    .find(|r| r.pack_id == pack.pack_id && r.case_id == case.id)
                    .expect("case result present");
                assert_eq!(res.verdict, case.expected_verdict);
            }
        }

        let log = std::fs::read_to_string(paths.oips_evidence_log()).unwrap();
        assert!(
            !log.contains("/etc/passwd"),
            "OIPS evidence log must be content-free"
        );
    }
}
