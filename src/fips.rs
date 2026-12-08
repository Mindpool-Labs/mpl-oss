use std::path::Path;

use serde::{Deserialize, Serialize};

pub const FIPS_MANDATORY_DISCLAIMER: &str = "This mpl CLI binary has FIPS mode disabled (standard rustls). The separate mindpool-fips crate supports an optional FIPS-capable cryptographic module build (--features fips / aws-lc-fips-sys); it is not CMVP-validated unless a specific module certificate is cited.";

const TRUSTED_GO_PATHS: &[&str] = &[
    "/usr/local/go/bin/go",
    "/opt/homebrew/bin/go",
    "/usr/local/bin/go",
    "/usr/bin/go",
];

const TRUSTED_CMAKE_PATHS: &[&str] = &[
    "/opt/homebrew/bin/cmake",
    "/usr/local/bin/cmake",
    "/usr/bin/cmake",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FipsCheckReport {
    pub cli_fips_mode: String,
    pub mindpool_fips_version: String,
    pub go_toolchain_available: bool,
    pub cmake_available: bool,
    pub status: String,
    pub disclaimer: String,
}

/// Side-effect-free check of fixed trusted system locations (never executes programs from
/// inherited `PATH` during a `GET` request).
fn trusted_binary_present(candidates: &[&str]) -> bool {
    candidates.iter().any(|p| Path::new(p).is_file())
}

pub fn run_fips_check() -> FipsCheckReport {
    let go_ok = trusted_binary_present(TRUSTED_GO_PATHS);
    let cmake_ok = trusted_binary_present(TRUSTED_CMAKE_PATHS);
    let status = if go_ok && cmake_ok {
        "build_tools_detected_cli_fips_disabled"
    } else {
        "standard_rustls_only_missing_fips_build_tools"
    };

    FipsCheckReport {
        cli_fips_mode: "disabled (standard rustls)".to_string(),
        mindpool_fips_version: "v0.1.0".to_string(),
        go_toolchain_available: go_ok,
        cmake_available: cmake_ok,
        status: status.to_string(),
        disclaimer: FIPS_MANDATORY_DISCLAIMER.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fips_check_accurately_reports_disabled_cli_mode_and_cmvp_disclaimer() {
        let report = run_fips_check();
        assert!(report.cli_fips_mode.contains("disabled"));
        assert!(report.disclaimer.contains("aws-lc-fips-sys"));
        assert!(report.disclaimer.contains("not CMVP-validated"));
        assert!(!report.disclaimer.contains("FedRAMP"));
    }
}
