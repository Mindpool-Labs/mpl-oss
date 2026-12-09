use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use zeroize::Zeroizing;

use crate::academy::execute_local_lab_checks;
use crate::ballast::{probe_ballast_live, profile_status as ballast_status, BallastLiveSnapshot};
use crate::fips::run_fips_check;
use crate::oags::{
    decide_fixture_grant, list_fixture_grants_readonly, list_live_grants_over_socket, OagsError,
};
use crate::oips::run_pack_prompt;
use crate::runtime_dir::RuntimePaths;
use crate::trust::Catalog;

const STUDIO_HTML: &str = include_str!("../assets/studio.html");
const STUDIO_CSS: &str = include_str!("../assets/studio.css");
const STUDIO_JS: &str = include_str!("../assets/studio.js");

pub const DEFAULT_STUDIO_PORT: u16 = 7420;
pub const LAUNCH_NONCE_TTL: Duration = Duration::from_secs(60);

const STUDIO_CSP: &str =
    "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'";

struct LaunchNonceState {
    nonce: Zeroizing<String>,
    created_at: Instant,
    consumed: bool,
}

#[derive(Clone)]
pub struct StudioState {
    pub expected_host: String,
    pub expected_origin: String,
    pub fixtures_only: bool,
    pub catalog: Arc<Catalog>,
    pub paths: Arc<RuntimePaths>,
    launch_nonce: Arc<Mutex<LaunchNonceState>>,
    bearer_token: Arc<Zeroizing<String>>,
    live_probe_cache: Arc<tokio::sync::Mutex<Option<(Instant, BallastLiveSnapshot)>>>,
}

impl StudioState {
    pub fn new(
        bound_port: u16,
        fixtures_only: bool,
        catalog: Catalog,
        paths: RuntimePaths,
    ) -> (Self, Zeroizing<String>) {
        let nonce = random_hex_256();
        let bearer = random_hex_256();
        let expected_host = format!("127.0.0.1:{bound_port}");
        let expected_origin = format!("http://127.0.0.1:{bound_port}");
        let state = Self {
            expected_host,
            expected_origin,
            fixtures_only,
            catalog: Arc::new(catalog),
            paths: Arc::new(paths),
            launch_nonce: Arc::new(Mutex::new(LaunchNonceState {
                nonce: nonce.clone(),
                created_at: Instant::now(),
                consumed: false,
            })),
            bearer_token: Arc::new(bearer),
            live_probe_cache: Arc::new(tokio::sync::Mutex::new(None)),
        };
        (state, nonce)
    }

    pub fn launch_url(&self, nonce: &str) -> String {
        format!("{}/#nonce={nonce}", self.expected_origin)
    }
}

fn random_hex_256() -> Zeroizing<String> {
    let mut buf = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut buf);
    Zeroizing::new(hex::encode(buf))
}

fn ct_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    bool::from(ab.ct_eq(bb))
}

fn with_security_headers(mut resp: Response) -> Response {
    let h = resp.headers_mut();
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(STUDIO_CSP),
    );
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

fn check_host(headers: &HeaderMap, state: &StudioState) -> Result<(), Response> {
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if host != state.expected_host {
        return Err(with_security_headers(
            (StatusCode::FORBIDDEN, "invalid Host header").into_response(),
        ));
    }
    Ok(())
}

fn check_host_and_origin(headers: &HeaderMap, state: &StudioState) -> Result<(), Response> {
    check_host(headers, state)?;
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if origin != state.expected_origin {
        return Err(with_security_headers(
            (StatusCode::FORBIDDEN, "invalid Origin header").into_response(),
        ));
    }
    Ok(())
}

fn check_bearer(headers: &HeaderMap, state: &StudioState) -> Result<(), Response> {
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(token) = auth.strip_prefix("Bearer ") else {
        return Err(with_security_headers(
            (StatusCode::UNAUTHORIZED, "missing bearer token").into_response(),
        ));
    };
    if !ct_eq(token, state.bearer_token.as_str()) {
        return Err(with_security_headers(
            (StatusCode::UNAUTHORIZED, "invalid bearer token").into_response(),
        ));
    }
    Ok(())
}

/// Read-only GET guard: requires exact Host and valid Bearer token; if Origin is present,
/// it must match `expected_origin` (allows browsers that omit Origin on same-origin GETs).
fn check_protected_get(headers: &HeaderMap, state: &StudioState) -> Result<(), Response> {
    check_host(headers, state)?;
    if let Some(origin) = headers.get(header::ORIGIN) {
        if origin.to_str().ok() != Some(state.expected_origin.as_str()) {
            return Err(with_security_headers(
                (StatusCode::FORBIDDEN, "invalid Origin header").into_response(),
            ));
        }
    }
    check_bearer(headers, state)
}

/// Mutation POST guard: requires exact Host, exact Origin, and valid Bearer token.
fn check_protected_post(headers: &HeaderMap, state: &StudioState) -> Result<(), Response> {
    check_host_and_origin(headers, state)?;
    check_bearer(headers, state)
}

async fn serve_index(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_host(&headers, &state) {
        return resp;
    }
    let resp = (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        STUDIO_HTML,
    )
        .into_response();
    with_security_headers(resp)
}

async fn serve_css(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_host(&headers, &state) {
        return resp;
    }
    let resp = (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        STUDIO_CSS,
    )
        .into_response();
    with_security_headers(resp)
}

async fn serve_js(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_host(&headers, &state) {
        return resp;
    }
    let resp = (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        STUDIO_JS,
    )
        .into_response();
    with_security_headers(resp)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExchangeRequest {
    nonce: String,
}

#[derive(Serialize)]
struct ExchangeResponse {
    bearer_token: String,
}

async fn api_session_exchange(
    State(state): State<StudioState>,
    headers: HeaderMap,
    Json(req): Json<ExchangeRequest>,
) -> Response {
    if let Err(resp) = check_host_and_origin(&headers, &state) {
        return resp;
    }
    let Ok(mut guard) = state.launch_nonce.lock() else {
        return with_security_headers(
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "session state unavailable",
            )
                .into_response(),
        );
    };
    if guard.consumed || guard.created_at.elapsed() > LAUNCH_NONCE_TTL {
        return with_security_headers(
            (
                StatusCode::UNAUTHORIZED,
                "launch nonce expired or already consumed",
            )
                .into_response(),
        );
    }
    if !ct_eq(&req.nonce, guard.nonce.as_str()) {
        return with_security_headers(
            (StatusCode::UNAUTHORIZED, "invalid launch nonce").into_response(),
        );
    }
    guard.consumed = true;
    with_security_headers(
        Json(ExchangeResponse {
            bearer_token: state.bearer_token.as_str().to_string(),
        })
        .into_response(),
    )
}

async fn api_status(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_protected_get(&headers, &state) {
        return resp;
    }
    with_security_headers(
        Json(serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "fixtures_only": state.fixtures_only,
            "oips_state_dir": state.paths.oips_state_dir,
            "oags_state_dir": state.paths.oags_state_dir,
            "ballast_state_dir": state.paths.ballast_state_dir,
            "live_approvals_mode": if state.fixtures_only { "demo_fixture" } else { "cli_only_read_only" }
        }))
        .into_response(),
    )
}

async fn api_catalog(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_protected_get(&headers, &state) {
        return resp;
    }
    with_security_headers(Json(state.catalog.as_ref()).into_response())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OipsRunRequest {
    pack_id: String,
    case_id: String,
}

async fn api_oips_run(
    State(state): State<StudioState>,
    headers: HeaderMap,
    Json(req): Json<OipsRunRequest>,
) -> Response {
    if let Err(resp) = check_protected_post(&headers, &state) {
        return resp;
    }
    let Some(pack) = state
        .catalog
        .packs
        .iter()
        .find(|p| p.pack_id == req.pack_id)
    else {
        return with_security_headers((StatusCode::NOT_FOUND, "unknown pack_id").into_response());
    };
    let Some(case) = pack
        .sample_cases
        .iter()
        .chain(pack.adversarial_cases.iter())
        .find(|c| c.id == req.case_id)
    else {
        return with_security_headers((StatusCode::NOT_FOUND, "unknown case_id").into_response());
    };

    match run_pack_prompt(
        &state.paths,
        pack,
        &case.id,
        &case.prompt,
        state.fixtures_only,
    ) {
        Ok(res) => with_security_headers(Json(res).into_response()),
        Err(e) => with_security_headers(
            (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        ),
    }
}

async fn api_oags_grants(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_protected_get(&headers, &state) {
        return resp;
    }
    let (grants, authority_connected) = if state.fixtures_only {
        match list_fixture_grants_readonly(&state.paths) {
            Ok(g) => (g, true),
            Err(e) => {
                return with_security_headers(
                    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
                )
            }
        }
    } else {
        match list_live_grants_over_socket(&state.paths).await {
            Ok(g) => (g, true),
            Err(_) => (Vec::new(), false),
        }
    };
    with_security_headers(
        Json(serde_json::json!({
            "fixtures_only": state.fixtures_only,
            "authority_connected": authority_connected,
            "grants": grants
        }))
        .into_response(),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureDecideRequest {
    grant_id: String,
    approve: bool,
}

async fn api_oags_fixture_decide(
    State(state): State<StudioState>,
    headers: HeaderMap,
    Json(req): Json<FixtureDecideRequest>,
) -> Response {
    if let Err(resp) = check_protected_post(&headers, &state) {
        return resp;
    }
    if !state.fixtures_only {
        return with_security_headers(
            (
                StatusCode::FORBIDDEN,
                "live task-runtime approvals are read-only in Studio; use `mpl approve <grant-id>`",
            )
                .into_response(),
        );
    }
    match decide_fixture_grant(&state.paths, &req.grant_id, req.approve, None) {
        Ok((grant, manifest)) => with_security_headers(
            Json(serde_json::json!({
                "grant": grant,
                "evidence_manifest": manifest
            }))
            .into_response(),
        ),
        Err(OagsError::LiveApprovalForbiddenInBrowser) => with_security_headers(
            (
                StatusCode::FORBIDDEN,
                "live task-runtime approvals are read-only in Studio; use `mpl approve <grant-id>`",
            )
                .into_response(),
        ),
        Err(OagsError::GrantNotFound(id)) => with_security_headers(
            (StatusCode::NOT_FOUND, format!("grant not found: {id}")).into_response(),
        ),
        Err(OagsError::GrantAlreadyDecided(id)) => with_security_headers(
            (StatusCode::CONFLICT, format!("grant already decided: {id}")).into_response(),
        ),
        Err(e) => with_security_headers(
            (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        ),
    }
}

async fn api_fips(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_protected_get(&headers, &state) {
        return resp;
    }
    with_security_headers(Json(run_fips_check()).into_response())
}

async fn api_ballast(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_protected_get(&headers, &state) {
        return resp;
    }
    with_security_headers(Json(ballast_status(&state.paths, state.fixtures_only)).into_response())
}

async fn api_ballast_live(State(state): State<StudioState>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_protected_get(&headers, &state) {
        return resp;
    }
    // Serialize live probes (max 1 concurrent child) and share fresh snapshots for 2 seconds.
    let mut cache = state.live_probe_cache.lock().await;
    if let Some((ts, ref cached)) = *cache {
        if ts.elapsed() < Duration::from_secs(2) {
            return with_security_headers(Json(cached.clone()).into_response());
        }
    }
    let snapshot = probe_ballast_live(&state.paths, state.fixtures_only).await;
    *cache = Some((Instant::now(), snapshot.clone()));
    with_security_headers(Json(snapshot).into_response())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LabPreviewRequest {
    lab_id: String,
}

async fn api_labs_preview(
    State(state): State<StudioState>,
    headers: HeaderMap,
    Json(req): Json<LabPreviewRequest>,
) -> Response {
    if let Err(resp) = check_protected_post(&headers, &state) {
        return resp;
    }
    // Always run Studio lab previews strictly in isolated fixture sandbox mode so no Studio
    // endpoint can ever mutate live OAGS grants or live evidence logs.
    match execute_local_lab_checks(
        &state.catalog,
        &state.paths,
        &req.lab_id,
        "local-studio-preview",
        true,
    ) {
        Ok(res) => with_security_headers(Json(res).into_response()),
        Err(e) => with_security_headers((StatusCode::BAD_REQUEST, e.to_string()).into_response()),
    }
}

pub fn build_studio_router(state: StudioState) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/assets/studio.css", get(serve_css))
        .route("/assets/studio.js", get(serve_js))
        .route("/api/session/exchange", post(api_session_exchange))
        .route("/api/status", get(api_status))
        .route("/api/catalog", get(api_catalog))
        .route("/api/oips/run", post(api_oips_run))
        .route("/api/oags/grants", get(api_oags_grants))
        .route("/api/oags/fixture-decide", post(api_oags_fixture_decide))
        .route("/api/fips", get(api_fips))
        .route("/api/ballast", get(api_ballast))
        .route("/api/ballast/live", get(api_ballast_live))
        .route("/api/labs/preview", post(api_labs_preview))
        .with_state(state)
}

/// Binds strictly to `127.0.0.1:<preferred_port>`, automatically falling back to an
/// available ephemeral loopback port if busy. `--unsafe-bind-all` does not exist.
pub async fn bind_loopback_listener(preferred_port: u16) -> std::io::Result<TcpListener> {
    let preferred = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), preferred_port);
    match TcpListener::bind(preferred).await {
        Ok(listener) => Ok(listener),
        Err(_) => {
            let ephemeral = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
            TcpListener::bind(ephemeral).await
        }
    }
}

pub async fn run_studio(
    preferred_port: u16,
    fixtures_only: bool,
    catalog: Catalog,
    paths: RuntimePaths,
) -> std::io::Result<()> {
    let listener = bind_loopback_listener(preferred_port).await?;
    let bound_port = listener.local_addr()?.port();
    let (state, nonce) = StudioState::new(bound_port, fixtures_only, catalog, paths);
    let url = state.launch_url(&nonce);

    println!("mpl studio listening strictly on 127.0.0.1:{bound_port}");
    println!("Open (single-use 60s launch nonce): {url}");
    if fixtures_only {
        println!("Mode: Demo Fixture Mode (--fixtures-only)");
    } else {
        println!(
            "Mode: Live Local Runtime (OAGS approvals are read-only; use `mpl approve <grant-id>`)"
        );
    }

    let app = build_studio_router(state);
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tempfile::{tempdir, TempDir};
    use tower::ServiceExt;

    use crate::trust::load_pinned_catalog;

    fn test_router(
        fixtures_only: bool,
    ) -> (
        TempDir,
        RuntimePaths,
        Router,
        String,
        String,
        Zeroizing<String>,
    ) {
        let tmp = tempdir().unwrap();
        let paths = RuntimePaths::from_root(tmp.path().join("rt")).unwrap();
        let catalog = load_pinned_catalog().unwrap();
        let (state, nonce) = StudioState::new(7420, fixtures_only, catalog, paths.clone());
        let host = state.expected_host.clone();
        let origin = state.expected_origin.clone();
        (tmp, paths, build_studio_router(state), host, origin, nonce)
    }

    #[tokio::test]
    async fn static_shell_enforces_host_and_returns_hardened_csp_without_bearer() {
        let (_tmp, _paths, app, host, _origin, _nonce) = test_router(true);

        let bad = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/")
                    .header(header::HOST, "evil.rebind.test:7420")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::FORBIDDEN);

        let ok = app
            .oneshot(
                Request::builder()
                    .uri("/")
                    .header(header::HOST, host)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok.status(), StatusCode::OK);
        let csp = ok
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(csp.contains("default-src 'self'"));
        assert!(csp.contains("frame-ancestors 'none'"));
        assert_eq!(
            ok.headers().get(header::REFERRER_POLICY).unwrap(),
            "no-referrer"
        );
    }

    #[tokio::test]
    async fn single_use_nonce_exchange_and_live_oags_immutability_across_all_routes() {
        let (_tmp, paths, app, host, origin, nonce) = test_router(false);

        // 1. Exchange with wrong Origin rejected 403.
        let bad_origin = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/session/exchange")
                    .header(header::HOST, &host)
                    .header(header::ORIGIN, "https://evil.example")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(format!(r#"{{"nonce":"{}"}}"#, nonce.as_str())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_origin.status(), StatusCode::FORBIDDEN);

        // 2. Valid exchange returns bearer token once.
        let ok_ex = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/session/exchange")
                    .header(header::HOST, &host)
                    .header(header::ORIGIN, &origin)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(format!(r#"{{"nonce":"{}"}}"#, nonce.as_str())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_ex.status(), StatusCode::OK);
        let body = ok_ex.into_body().collect().await.unwrap().to_bytes();
        let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let token = parsed["bearer_token"].as_str().unwrap().to_string();

        // 3. Replaying the same nonce fails 401.
        let replay = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/session/exchange")
                    .header(header::HOST, &host)
                    .header(header::ORIGIN, &origin)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(format!(r#"{{"nonce":"{}"}}"#, nonce.as_str())))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(replay.status(), StatusCode::UNAUTHORIZED);

        // 4. Same-origin GET works even when browser omits Origin, and rejects foreign Origin.
        let get_no_origin = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/status")
                    .header(header::HOST, &host)
                    .header(header::AUTHORIZATION, format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get_no_origin.status(), StatusCode::OK);

        let get_foreign_origin = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/status")
                    .header(header::HOST, &host)
                    .header(header::ORIGIN, "https://evil.example")
                    .header(header::AUTHORIZATION, format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get_foreign_origin.status(), StatusCode::FORBIDDEN);

        // 5. Direct fixture-decide route returns 403 in live mode.
        let live_approve = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/oags/fixture-decide")
                    .header(header::HOST, &host)
                    .header(header::ORIGIN, &origin)
                    .header(header::AUTHORIZATION, format!("Bearer {token}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"grant_id":"gr-oags-001","approve":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(live_approve.status(), StatusCode::FORBIDDEN);

        // 6. Protected GET /api/ballast/live returns a fail-closed loopback telemetry snapshot.
        let ballast_live = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/ballast/live")
                    .header(header::HOST, &host)
                    .header(header::AUTHORIZATION, format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ballast_live.status(), StatusCode::OK);
        let live_body = ballast_live.into_body().collect().await.unwrap().to_bytes();
        let live_json: serde_json::Value = serde_json::from_slice(&live_body).unwrap();
        assert_eq!(live_json["reachable"], false);
        assert_eq!(live_json["attestation_verified"], false);

        // 7. Calling lab preview for l3a-governance runs in an isolated temp sandbox and
        //    leaves live OAGS state directory & evidence log completely untouched.
        let lab_preview = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/labs/preview")
                    .header(header::HOST, &host)
                    .header(header::ORIGIN, &origin)
                    .header(header::AUTHORIZATION, format!("Bearer {token}"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"lab_id":"l3a-governance"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(lab_preview.status(), StatusCode::OK);
        assert!(!paths.oags_evidence_log().exists());
        assert!(!paths.oags_state_dir.join("grants.json").exists());
    }
}
