(() => {
  "use strict";

  // Strictly in-memory bearer token (never stored in cookies, localStorage, or sessionStorage).
  let bearerToken = null;
  let fixturesOnly = false;

  const statusEl = document.getElementById("session-status");

  function setStatus(text) {
    if (statusEl) statusEl.textContent = text;
  }

  async function apiFetch(path, options = {}) {
    if (!bearerToken) {
      throw new Error("Session not authenticated");
    }
    const headers = Object.assign(
      { "Authorization": `Bearer ${bearerToken}` },
      options.headers || {}
    );
    const resp = await fetch(path, Object.assign({}, options, { headers }));
    if (!resp.ok) {
      const txt = await resp.text();
      throw new Error(`${resp.status}: ${txt}`);
    }
    return resp.json();
  }

  async function exchangeLaunchNonce() {
    const hash = window.location.hash || "";
    const match = hash.match(/nonce=([0-9a-f]{64})/);
    // Immediately strip launch nonce from browser URL history.
    if (window.location.hash) {
      window.history.replaceState(null, "", window.location.pathname);
    }
    if (!match) {
      setStatus("Missing launch nonce — open URL printed by `mpl studio`");
      return false;
    }
    const resp = await fetch("/api/session/exchange", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ nonce: match[1] })
    });
    if (!resp.ok) {
      setStatus("Launch nonce invalid or expired — restart `mpl studio`");
      return false;
    }
    const data = await resp.json();
    bearerToken = data.bearer_token;
    return true;
  }

  function clearEl(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function renderCatalog(catalog) {
    const list = document.getElementById("catalog-list");
    const oipsContainer = document.getElementById("oips-packs");
    clearEl(list);
    clearEl(oipsContainer);

    for (const pack of catalog.packs) {
      const card = document.createElement("div");
      card.className = "card";
      const h3 = document.createElement("h3");
      h3.textContent = pack.title;
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = `${pack.hf_repo} · ${pack.license} · ${pack.min_ram_gb}GB+ RAM · validator=${pack.validator_id}`;
      const sha = document.createElement("div");
      sha.className = "meta";
      sha.textContent = `commit=${pack.commit_sha.slice(0, 12)} · sha256=${pack.sha256.slice(0, 16)}…`;
      card.append(h3, meta, sha);
      list.appendChild(card);

      const pCard = document.createElement("div");
      pCard.className = "card";
      const ph3 = document.createElement("h3");
      ph3.textContent = `${pack.pack_id} (${pack.validator_id})`;
      pCard.appendChild(ph3);

      const allCases = [
        ...pack.sample_cases.map((c) => Object.assign({ kind: "sample" }, c)),
        ...pack.adversarial_cases.map((c) => Object.assign({ kind: "adversarial" }, c))
      ];
      for (const c of allCases) {
        const btn = document.createElement("button");
        btn.className = "btn";
        btn.textContent = `[${c.kind}] ${c.label}`;
        btn.addEventListener("click", async () => {
          const out = document.getElementById("oips-output");
          out.textContent = "Running deterministic validator...";
          try {
            const res = await apiFetch("/api/oips/run", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ pack_id: pack.pack_id, case_id: c.id })
            });
            out.textContent = JSON.stringify(res, null, 2);
          } catch (err) {
            out.textContent = String(err);
          }
        });
        pCard.appendChild(btn);
      }
      oipsContainer.appendChild(pCard);
    }
  }

  async function refreshGrants() {
    const data = await apiFetch("/api/oags/grants");
    const banner = document.getElementById("oags-mode-banner");
    const container = document.getElementById("oags-grants");
    clearEl(container);

    if (fixturesOnly) {
      banner.textContent = "Demo Fixture Mode: interactive mock approve/deny buttons are enabled strictly for synthetic fixtures.";
    } else {
      banner.textContent = "Live OAGS Read-Only Mode: browser approvals are disabled. Run the printed `mpl approve <grant-id>` command in your terminal.";
    }

    for (const g of data.grants) {
      const card = document.createElement("div");
      card.className = "card";
      const h3 = document.createElement("h3");
      h3.textContent = `${g.grant_id} — ${g.capability} [${g.status}]`;
      const meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = `task=${g.task_id} · scope=${g.resource_scope} · CLI: ${g.cli_command}`;
      card.append(h3, meta);

      if (fixturesOnly && g.is_fixture) {
        const approveBtn = document.createElement("button");
        approveBtn.className = "btn";
        approveBtn.textContent = "Approve (Demo Fixture)";
        approveBtn.addEventListener("click", () => decideFixture(g.grant_id, true));

        const denyBtn = document.createElement("button");
        denyBtn.className = "btn";
        denyBtn.textContent = "Deny (Demo Fixture)";
        denyBtn.addEventListener("click", () => decideFixture(g.grant_id, false));
        card.append(approveBtn, denyBtn);
      }
      container.appendChild(card);
    }
  }

  async function decideFixture(grantId, approve) {
    const out = document.getElementById("oags-output");
    try {
      const res = await apiFetch("/api/oags/fixture-decide", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ grant_id: grantId, approve })
      });
      out.textContent = JSON.stringify(res, null, 2);
      await refreshGrants();
    } catch (err) {
      out.textContent = String(err);
    }
  }

  function renderBallast(ballast, live) {
    const card = document.getElementById("ballast-card");
    if (!card) return;
    clearEl(card);
    const h3 = document.createElement("h3");
    h3.textContent = `Ballast ${ballast.pinned_version} · default=${ballast.configured_default_tier} (verified_tee=${ballast.observed_runtime.verified_hardware_tee})`;
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = `Expected capabilities: wraps ${ballast.expected_capabilities.supported_backends.join(", ")} over 0o600 UDS · ${ballast.expected_capabilities.hpke_suite}`;
    const meta = document.createElement("div");
    meta.className = "meta";
    const binStatus = ballast.observed_runtime.ballast_binary_path || "not installed at trusted path";
    const ledgerCount = Array.isArray(ballast.observed_runtime.observed_ledgers)
      ? ballast.observed_runtime.observed_ledgers.length
      : 0;
    meta.textContent = `binary=${binStatus} · configfs_tsm=${ballast.observed_runtime.linux_configfs_tsm_available} · ledgers=${ledgerCount} · metrics_token=${ballast.observed_runtime.metrics_token_present} · zero_content_logging=${ballast.expected_capabilities.zero_content_logging} · oags_ed25519=${ballast.expected_capabilities.oags_receipts_ed25519}`;

    const liveEl = document.createElement("div");
    liveEl.className = "meta";
    if (live && live.reachable) {
      const aud = live.audience_sha256 ? `${live.audience_sha256.slice(0, 16)}…` : "none";
      const metricEntries = live.metrics_summary
        ? Object.entries(live.metrics_summary).map(([k, v]) => `${k}=${v}`).join(", ")
        : "";
      liveEl.textContent = `live=${live.url} · attested=${live.attestation_verified} · tier=${live.assurance_tier || "unknown"} · model=${live.model_id || "unknown"} · fips=${Boolean(live.fips_mode)} · audience=${aud}${metricEntries ? ` · metrics: ${metricEntries}` : ""}`;
    } else if (live) {
      liveEl.textContent = `live=${live.status || "offline"} (${live.detail || "not responding"})`;
    } else {
      liveEl.textContent = "live=probing…";
    }

    const refreshBtn = document.createElement("button");
    refreshBtn.className = "btn";
    refreshBtn.textContent = "Refresh Live Ballast";
    refreshBtn.addEventListener("click", async () => {
      refreshBtn.disabled = true;
      try {
        const [freshBallast, freshLive] = await Promise.all([
          apiFetch("/api/ballast"),
          apiFetch("/api/ballast/live")
        ]);
        renderBallast(freshBallast, freshLive);
      } catch (err) {
        liveEl.textContent = `live probe error: ${err.message}`;
      } finally {
        refreshBtn.disabled = false;
      }
    });

    const hint = document.createElement("p");
    hint.className = "muted";
    hint.textContent = "CLI workflows: `mpl ballast init-local` · `mpl ballast serve <pack> --enable-metrics` · `mpl ballast attest` · `printf '...' | mpl ballast chat <pack> --prompt-stdin` · `mpl ballast verify-ledger --ledger <path> --pubkey <b64>`";
    card.append(h3, p, meta, liveEl, refreshBtn, hint);
  }

  function renderFips(fips) {
    const card = document.getElementById("fips-card");
    clearEl(card);
    const h3 = document.createElement("h3");
    h3.textContent = `mindpool-fips ${fips.mindpool_fips_version} · ${fips.status}`;
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = fips.disclaimer;
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = `go=${fips.go_toolchain_available} · cmake=${fips.cmake_available} · mode=${fips.cli_fips_mode}`;
    card.append(h3, p, meta);
  }

  function bindTabs() {
    document.querySelectorAll(".tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
        document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        const target = document.getElementById(`panel-${tab.dataset.tab}`);
        if (target) target.classList.add("active");
      });
    });

    document.querySelectorAll("[data-lab]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const out = document.getElementById("lab-output");
        out.textContent = "Running local lab preview...";
        try {
          const res = await apiFetch("/api/labs/preview", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ lab_id: btn.dataset.lab })
          });
          out.textContent = JSON.stringify(res, null, 2);
        } catch (err) {
          out.textContent = String(err);
        }
      });
    });
  }

  async function init() {
    bindTabs();
    const ok = await exchangeLaunchNonce();
    if (!ok) return;

    const status = await apiFetch("/api/status");
    fixturesOnly = Boolean(status.fixtures_only);
    setStatus(fixturesOnly ? "Connected · Demo Fixture Mode" : "Connected · Live Local Runtime");

    const [catalog, ballast, fips] = await Promise.all([
      apiFetch("/api/catalog"),
      apiFetch("/api/ballast"),
      apiFetch("/api/fips")
    ]);
    renderCatalog(catalog);
    renderBallast(ballast, null);
    renderFips(fips);
    await refreshGrants();

    // Probe live loopback Ballast asynchronously so other panels render immediately.
    apiFetch("/api/ballast/live")
      .then((live) => renderBallast(ballast, live))
      .catch(() => {});
  }

  init().catch((err) => setStatus(`Error: ${err.message}`));
})();
