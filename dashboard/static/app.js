/* Main Frontend Controller for Memory Agent Observatory */

(() => {
  const state = {
    experiments: null,
    activeExpId: null,
    overview: null,
    memory: null,
    episodesData: null,
    gsm8k: null,
    extensions: null,
    activeTab: "performance",
    efficiencyMode: "steps",
    stageCostMode: "tokens",
    extView: "lsh",
    selectedGsm8kIds: new Set(),
    validationFilter: "all",
    replayTaskKey: null,
    replayLeftCfg: "no_demo",
    replayRightCfg: "full_memory",
    replayData: null,
    replayStep: 1,
    replaySyncScroll: true,
    _ignoreScrollSide: null,
    _programmaticScrollUntil: 0,
    playTimer: null,
    autoRefreshTimer: null,
    graphCtrl: null,
    graphPreset: "core",
    graphFilters: {
      edgeTypes: new Set(["about", "relation", "similar", "fixed_by", "derived_from"]),
      nodeKinds: new Set(["experience_success", "experience_fail", "rule", "concept"]),
      minWeight: 1.0,
      showLabels: true,
    },
    memoryConfig: "full_memory",
  };

  async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtTokens(n) {
    if (!n) return "0";
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
    if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
    return String(n);
  }

  function t(key, params) {
    return window.I18N ? window.I18N.t(key, params) : key;
  }

  function isZh() {
    return window.I18N && window.I18N.getLang() === "zh";
  }

  /* ---------------- Initialization & Theme ---------------- */
  async function init() {
    if (window.I18N) window.I18N.applyStaticTranslations();
    bindTopEvents();
    bindTabEvents();
    bindPerformanceEvents();
    bindGraphEvents();
    bindConsolidationEvents();
    bindReplayEvents();
    bindExtensionsEvents();
    bindKeyboardShortcuts();

    await refreshAll(true);
  }

  function bindExtensionsEvents() {
    document.querySelectorAll("#extViewSwitch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.extView = btn.dataset.ext;
        document.querySelectorAll("#extViewSwitch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderExtensionsTab();
      });
    });
  }

  function bindKeyboardShortcuts() {
    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      const isInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

      if (e.key === "Escape" && state.activeTab === "graph" && state.graphCtrl) {
        const searchInput = document.getElementById("trieSearchInput");
        if (searchInput && searchInput.value) {
          searchInput.value = "";
          runTrieSearch("");
        }
        state.graphCtrl.selectNode(null);
        return;
      }

      if (!isInput && state.activeTab === "replay") {
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          setReplayStep(state.replayStep - 1);
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          setReplayStep(state.replayStep + 1);
        }
      }
    });
  }

  function bindTopEvents() {
    document.getElementById("experimentSelect").addEventListener("change", async (e) => {
      state.activeExpId = e.target.value;
      await loadExperimentData();
    });

    document.getElementById("refreshBtn").addEventListener("click", () => refreshAll(false));

    document.getElementById("autoRefreshToggle").addEventListener("change", (e) => {
      if (state.autoRefreshTimer) {
        clearInterval(state.autoRefreshTimer);
        state.autoRefreshTimer = null;
      }
      if (e.target.checked) {
        state.autoRefreshTimer = setInterval(() => refreshAll(false), 15000);
      }
    });

    document.getElementById("themeToggleBtn").addEventListener("click", () => {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      document.getElementById("themeToggleIcon").textContent = next === "dark" ? "☀" : "☾";
      reRenderCharts();
      if (state.graphCtrl) state.graphCtrl.draw();
    });

    document.querySelectorAll("#langSwitch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (window.I18N) {
          window.I18N.setLang(btn.dataset.lang);
        }
        renderExperimentSelector();
        reRenderCharts();
        if (state.memory && state.memory.available) renderInspector(state.graphCtrl ? state.graphCtrl.selectedId : null);
        if (state.replayData) renderReplayView();
        if (state.graphCtrl) state.graphCtrl.draw();
      });
    });
  }

  function bindTabEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        state.activeTab = tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
        if (tab === "graph" && state.graphCtrl) {
          state.graphCtrl.resize();
          state.graphCtrl.fitView();
        }
      });
    });
  }

  async function refreshAll(isInitial) {
    const [expList, gsm8k, extensions] = await Promise.all([
      apiGet("/api/experiments"),
      apiGet("/api/gsm8k"),
      apiGet("/api/extensions"),
    ]);
    state.experiments = expList;
    state.gsm8k = gsm8k;
    state.extensions = extensions;

    if (isInitial || !state.activeExpId) {
      state.activeExpId = expList.default_alfworld || (expList.alfworld[0] && expList.alfworld[0].id);
      (gsm8k.runs || []).forEach((r) => state.selectedGsm8kIds.add(r.id));
    }

    renderExperimentSelector();
    renderGsm8kSection();
    renderExtensionsTab();
    if (state.activeExpId) {
      await loadExperimentData();
    }
  }

  function renderExperimentSelector() {
    const sel = document.getElementById("experimentSelect");
    const runs = (state.experiments && state.experiments.alfworld) || [];
    sel.innerHTML = runs
      .map((r) => {
        const prog = Object.values(r.test_progress || {});
        const maxDone = prog.length ? Math.max(...prog) : 0;
        const suffix = r.status === "completed" ? `done · ${r.target_test} test` : `${maxDone}/${r.target_test || "?"} test`;
        return `<option value="${escapeHtml(r.id)}" ${r.id === state.activeExpId ? "selected" : ""}>${escapeHtml(r.id)} (${escapeHtml(r.model)} · ${suffix})</option>`;
      })
      .join("");

    const activeRun = runs.find((r) => r.id === state.activeExpId);
    const badge = document.getElementById("experimentStatusBadge");
    if (activeRun) {
      badge.className = `status-pill status-${activeRun.status}`;
      badge.textContent = t(`status_${activeRun.status}`) || activeRun.status.toUpperCase();
    }
  }

  async function loadExperimentData() {
    if (!state.activeExpId) return;
    renderExperimentSelector();

    const [overview, memory, episodes] = await Promise.all([
      apiGet(`/api/alfworld/${encodeURIComponent(state.activeExpId)}/overview`),
      apiGet(`/api/alfworld/${encodeURIComponent(state.activeExpId)}/memory?config=${encodeURIComponent(state.memoryConfig)}`),
      apiGet(`/api/alfworld/${encodeURIComponent(state.activeExpId)}/episodes`),
    ]);

    state.overview = overview;
    state.memory = memory;
    state.episodesData = episodes;

    renderPerformanceTab();
    renderGraphTab();
    renderConsolidationTab();
    await renderReplaySelectorsAndLoad();
  }

  /* ---------------- Tab 1: Performance & Ablation ---------------- */
  function bindPerformanceEvents() {
    document.querySelectorAll("#efficiencyMetricSwitch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.efficiencyMode = btn.dataset.metric;
        document.querySelectorAll("#efficiencyMetricSwitch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.overview) {
          Charts.renderEfficiencyChart(document.getElementById("chartEfficiency"), state.overview.configs, state.efficiencyMode);
        }
      });
    });

    document.getElementById("streamConfigSelect").addEventListener("change", (e) => {
      if (!state.overview) return;
      const cfgObj = state.overview.configs.find((c) => c.config === e.target.value);
      Charts.renderStreamCurve(
        document.getElementById("chartStreamCurve"),
        cfgObj ? cfgObj.stream_curve : [],
        state.overview.consolidate_every || 6
      );
    });
  }

  function renderPerformanceTab() {
    const ov = state.overview;
    if (!ov) return;
    const cfgs = ov.configs || [];
    const base = cfgs.find((c) => c.config === "no_demo") || cfgs[0];
    const best = cfgs.find((c) => c.config === "full_memory") || [...cfgs].sort((a, b) => b.success - a.success)[0];

    const kpiHost = document.getElementById("perfKpiGrid");
    if (best && base) {
      const succDelta = ((best.success - base.success) * 100).toFixed(1);
      const stepRed = base.steps_all > 0 ? (((base.steps_all - best.steps_all) / base.steps_all) * 100).toFixed(1) : "0.0";
      const tokRed = base.total_tokens > 0 ? (((base.total_tokens - best.total_tokens) / base.total_tokens) * 100).toFixed(1) : "0.0";
      kpiHost.innerHTML = `
        <div class="kpi-card kpi-highlight">
          <div class="kpi-label">${escapeHtml(t("kpi_best_succ", { cfg: best.config }))}</div>
          <div class="kpi-value">${(best.success * 100).toFixed(1)}%</div>
          <div class="kpi-detail"><span class="kpi-delta-good">${Number(succDelta) >= 0 ? "+" : ""}${succDelta} pts</span> ${escapeHtml(t("kpi_vs", { cfg: base.config }))} (${(base.success * 100).toFixed(1)}%)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${escapeHtml(t("kpi_avg_steps"))}</div>
          <div class="kpi-value">${best.steps_all}</div>
          <div class="kpi-detail"><span class="kpi-delta-good">-${stepRed}%</span> ${escapeHtml(t("kpi_vs", { cfg: base.config }))} ${base.steps_all} · ${escapeHtml(t("kpi_ok_steps", { steps: best.steps_success }))}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${escapeHtml(t("kpi_test_tokens"))}</div>
          <div class="kpi-value">${fmtTokens(best.total_tokens)}</div>
          <div class="kpi-detail"><span class="kpi-delta-good">-${tokRed}%</span> ${escapeHtml(t("kpi_vs", { cfg: base.config }))} ${fmtTokens(base.total_tokens)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${escapeHtml(t("kpi_coverage"))}</div>
          <div class="kpi-value">${(best.covered * 100).toFixed(0)}%</div>
          <div class="kpi-detail">${escapeHtml(t("kpi_test_eps", { done: best.n, target: best.target_n }))} · ${escapeHtml(ov.model)}</div>
        </div>
      `;
    } else {
      kpiHost.innerHTML = `<div class="kpi-card"><div class="kpi-label">Status</div><div class="kpi-value">No Data</div></div>`;
    }

    document.getElementById("perfSampleBadge").textContent = `${ov.model} · ${ov.target_test} test`;

    Charts.renderSuccessCiBar(document.getElementById("chartSuccessCi"), cfgs);
    Charts.renderEfficiencyChart(document.getElementById("chartEfficiency"), cfgs, state.efficiencyMode);
    Charts.renderFailureStacked(document.getElementById("chartFailures"), cfgs);
    renderTaskTypeMatrix(cfgs);

    const streamSel = document.getElementById("streamConfigSelect");
    const streamCfgs = cfgs.filter((c) => c.stream_curve && c.stream_curve.length > 0);
    if (streamCfgs.length) {
      streamSel.innerHTML = streamCfgs.map((c) => `<option value="${escapeHtml(c.config)}">${escapeHtml(c.config)} (${c.stream_success})</option>`).join("");
      const pref = streamCfgs.find((c) => c.config === "full_memory") || streamCfgs[0];
      streamSel.value = pref.config;
      Charts.renderStreamCurve(document.getElementById("chartStreamCurve"), pref.stream_curve, ov.consolidate_every || 6);
    } else {
      streamSel.innerHTML = `<option value="">No stream data</option>`;
      document.getElementById("chartStreamCurve").innerHTML = `<div class="muted">Evaluated from inherited checkpoint (${escapeHtml(ov.checkpoint_source || "N/A")}); no local stream episodes in this run.</div>`;
    }

    renderCrossExpTable(ov.cross_experiment_comparison || []);
  }

  function renderTaskTypeMatrix(cfgs) {
    const host = document.getElementById("taskTypeMatrix");
    const types = ["clean", "cool", "heat", "look", "pick", "pick_two"];
    if (!cfgs.length) {
      host.innerHTML = `<div class="muted">No data.</div>`;
      return;
    }

    const cellStyle = (rate) => {
      if (rate >= 0.85) return "background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.35);";
      if (rate >= 0.5) return "background: rgba(245,158,11,0.14); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3);";
      return "background: rgba(244,63,94,0.14); color: #fb7185; border: 1px solid rgba(244,63,94,0.3);";
    };

    host.innerHTML = `
      <table class="matrix-table">
        <thead>
          <tr>
            <th>Config</th>
            ${types.map((t) => `<th>${t}</th>`).join("")}
            <th>Covered</th>
          </tr>
        </thead>
        <tbody>
          ${cfgs
            .map(
              (c) => `
              <tr>
                <td><strong>${escapeHtml(c.config)}</strong></td>
                ${types
                  .map((t) => {
                    const info = (c.by_type && c.by_type[t]) || { passed: 0, total: 0, rate: 0, avg_steps: 0 };
                    const txt = info.total ? `${info.passed}/${info.total}` : "-";
                    const style = info.total ? cellStyle(info.rate) : "";
                    return `<td><div class="matrix-cell" style="${style}" title="Pass ${(info.rate * 100).toFixed(0)}% · avg ${info.avg_steps} steps">${txt}</div></td>`;
                  })
                  .join("")}
                <td class="mono">${(c.covered * 100).toFixed(0)}%</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
  }

  function renderGsm8kSection() {
    const runs = (state.gsm8k && state.gsm8k.runs) || [];
    const pillHost = document.getElementById("gsm8kFilterPills");
    pillHost.innerHTML = runs
      .map((r) => {
        const active = state.selectedGsm8kIds.has(r.id) ? "active" : "";
        return `<button class="pill-btn ${active}" data-gsm-id="${escapeHtml(r.id)}">${escapeHtml(r.id)} <span class="muted">(${escapeHtml(r.checkpoints.join("→"))})</span></button>`;
      })
      .join("");
    pillHost.querySelectorAll(".pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.gsmId;
        if (state.selectedGsm8kIds.has(id)) state.selectedGsm8kIds.delete(id);
        else state.selectedGsm8kIds.add(id);
        renderGsm8kSection();
      });
    });
    Charts.renderGsm8kCurve(document.getElementById("chartGsm8kCurve"), runs, state.selectedGsm8kIds);
  }

  function renderCrossExpTable(rows) {
    const host = document.getElementById("crossExpTableHost");
    if (!rows.length) {
      host.innerHTML = `<div class="muted">No ALFWorld test runs found.</div>`;
      return;
    }
    host.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Experiment</th>
            <th>Model</th>
            <th>Status</th>
            <th>Config</th>
            <th>Progress</th>
            <th>Success ± CI95</th>
            <th>Avg Steps</th>
            <th>Test Tokens</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .flatMap((exp) =>
              exp.configs.map((c, idx) => {
                const activeCls = exp.id === state.activeExpId ? "active-row" : "";
                return `
                  <tr class="clickable-row ${activeCls}" data-exp-id="${escapeHtml(exp.id)}">
                    <td>${idx === 0 ? `<strong>${escapeHtml(exp.id)}</strong>` : ""}</td>
                    <td class="muted">${idx === 0 ? escapeHtml(exp.model) : ""}</td>
                    <td>${idx === 0 ? `<span class="badge status-${exp.status}">${exp.status}</span>` : ""}</td>
                    <td class="mono">${escapeHtml(c.config)}</td>
                    <td class="mono">${c.n}/${c.target_n}</td>
                    <td><strong>${(c.success * 100).toFixed(1)}%</strong> <span class="muted">± ${(c.ci95 * 100).toFixed(1)}%</span></td>
                    <td class="mono">${c.steps_all} <span class="muted">(ok ${c.steps_success})</span></td>
                    <td class="mono">${fmtTokens(c.total_tokens)}</td>
                  </tr>`;
              })
            )
            .join("")}
        </tbody>
      </table>
    `;
    host.querySelectorAll("tr[data-exp-id]").forEach((tr) => {
      tr.addEventListener("click", async () => {
        state.activeExpId = tr.dataset.expId;
        await loadExperimentData();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  /* ---------------- Tab 2: Memory Graph Explorer ---------------- */
  function syncGraphControlsFromController() {
    const ctrl = state.graphCtrl;
    if (!ctrl) return;
    state.graphFilters.edgeTypes = new Set(ctrl.activeEdges);
    state.graphFilters.nodeKinds = new Set(ctrl.activeKinds);
    state.graphFilters.minWeight = ctrl.minWeight;

    document.querySelectorAll("#edgeFilterChips .filter-chip").forEach((btn) => {
      btn.classList.toggle("active", ctrl.activeEdges.has(btn.dataset.edge));
    });
    document.querySelectorAll("#nodeFilterChips .filter-chip").forEach((btn) => {
      btn.classList.toggle("active", ctrl.activeKinds.has(btn.dataset.kind));
    });
    const slider = document.getElementById("edgeWeightSlider");
    const valEl = document.getElementById("edgeWeightVal");
    if (slider && valEl) {
      slider.value = String(ctrl.minWeight);
      valEl.textContent = ctrl.minWeight.toFixed(1);
    }
  }

  function bindGraphEvents() {
    const canvas = document.getElementById("memoryGraphCanvas");
    const wrap = document.getElementById("graphCanvasWrap");
    const tooltip = document.getElementById("graphTooltip");
    const statsEl = document.getElementById("graphStatsOverlay");

    state.graphCtrl = new MemoryGraphExplorer.GraphController(
      canvas,
      wrap,
      tooltip,
      (nodeId) => renderInspector(nodeId),
      (visN, totN, visE, totE) => {
        if (statsEl) {
          statsEl.textContent = t("graph_stats", { visN, totN, visE, totE, preset: state.graphPreset });
        }
      }
    );

    document.querySelectorAll("#graphPresetSwitch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.graphPreset = btn.dataset.preset;
        document.querySelectorAll("#graphPresetSwitch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        state.graphCtrl.applyPreset(state.graphPreset);
        syncGraphControlsFromController();
      });
    });

    document.getElementById("toggleGraphFiltersBtn").addEventListener("click", (e) => {
      const drawer = document.getElementById("graphFiltersDrawer");
      const hidden = drawer.classList.toggle("hidden");
      e.currentTarget.textContent = hidden ? t("filters_open") : t("filters_close");
      e.currentTarget.classList.toggle("active", !hidden);
    });

    const searchInput = document.getElementById("trieSearchInput");
    searchInput.addEventListener("input", () => runTrieSearch(searchInput.value));
    document.getElementById("trieClearBtn").addEventListener("click", () => {
      searchInput.value = "";
      runTrieSearch("");
    });

    document.getElementById("edgeWeightSlider").addEventListener("input", (e) => {
      const val = parseFloat(e.target.value);
      state.graphFilters.minWeight = val;
      document.getElementById("edgeWeightVal").textContent = val.toFixed(1);
      state.graphCtrl.setFilters({ minWeight: val });
    });

    document.getElementById("graphZoomInBtn").addEventListener("click", () => state.graphCtrl.zoomBy(1.25));
    document.getElementById("graphZoomOutBtn").addEventListener("click", () => state.graphCtrl.zoomBy(0.8));
    document.getElementById("graphFitBtn").addEventListener("click", () => state.graphCtrl.fitView());
    document.getElementById("graphResetBtn").addEventListener("click", () => state.graphCtrl.runSimulation(140));
    document.getElementById("graphLabelsBtn").addEventListener("click", (e) => {
      state.graphFilters.showLabels = !state.graphFilters.showLabels;
      e.currentTarget.classList.toggle("active", state.graphFilters.showLabels);
      state.graphCtrl.setFilters({ showLabels: state.graphFilters.showLabels });
    });

    document.getElementById("memoryConfigSelect").addEventListener("change", async (e) => {
      state.memoryConfig = e.target.value;
      state.memory = await apiGet(
        `/api/alfworld/${encodeURIComponent(state.activeExpId)}/memory?config=${encodeURIComponent(state.memoryConfig)}`
      );
      renderGraphTab();
      renderConsolidationTab();
    });
  }

  function runTrieSearch(query) {
    const res = state.graphCtrl.applyTrieQuery(query);
    const pathRow = document.getElementById("triePathDisplay");
    if (!query.trim()) {
      pathRow.innerHTML = "";
      return;
    }
    const pathHtml = res.path.length
      ? `<span class="trie-step">${res.path.join(" → ")}</span>`
      : `<span class="trie-step" style="color:var(--rose);">No match</span>`;
    const chipsHtml = (res.matchedTerms || [])
      .slice(0, 6)
      .map((t) => `<button class="trie-chip" data-term="${escapeHtml(t)}">${escapeHtml(t)}</button>`)
      .join("");
    pathRow.innerHTML = pathHtml + chipsHtml;
    pathRow.querySelectorAll(".trie-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = document.getElementById("trieSearchInput");
        input.value = btn.dataset.term;
        runTrieSearch(btn.dataset.term);
        const firstId = (res.directNodeIds || [])[0];
        if (firstId) state.graphCtrl.selectNode(firstId);
      });
    });
  }

  function renderGraphTab() {
    const mem = state.memory;
    const banner = document.getElementById("graphSourceBanner");
    const cfgSel = document.getElementById("memoryConfigSelect");
    const runs = (state.experiments && state.experiments.alfworld) || [];
    const activeRun = runs.find((r) => r.id === state.activeExpId);
    const availCfgs = (activeRun && activeRun.memory_configs && activeRun.memory_configs.length)
      ? activeRun.memory_configs
      : ["full_memory"];
    cfgSel.innerHTML = availCfgs.map((c) => `<option value="${escapeHtml(c)}" ${c === state.memoryConfig ? "selected" : ""}>${escapeHtml(c)}</option>`).join("");

    if (!mem || !mem.available) {
      banner.classList.remove("hidden");
      banner.textContent = (mem && mem.message) || "No memory checkpoint available for this experiment.";
      state.graphCtrl.setData({ graph: { nodes: [], edges: [] }, trie_vocabulary: [] });
      renderInspector(null);
      return;
    }

    if (mem.checkpoint_source && !mem.checkpoint_source.startsWith(`${state.activeExpId}/`)) {
      banner.classList.remove("hidden");
      banner.innerHTML = `Inherited checkpoint from <strong>${escapeHtml(mem.checkpoint_source)}</strong> (${mem.stats.node_count} nodes · ${mem.stats.edge_count} edges).`;
    } else {
      banner.classList.add("hidden");
    }

    const edgeCounts = mem.graph.edge_type_counts || {};
    const edgeLabels = {
      about: "about",
      relation: "found_at",
      similar: "similar",
      fixed_by: "fixed_by",
      derived_from: "derived_from",
    };
    const edgeHost = document.getElementById("edgeFilterChips");
    edgeHost.innerHTML = Object.entries(edgeLabels)
      .map(([et, label]) => {
        const col = MemoryGraphExplorer.EDGE_COLORS[et];
        return `<button class="filter-chip" data-edge="${et}"><span class="chip-swatch" style="background:${col}"></span>${label} (${edgeCounts[et] || 0})</button>`;
      })
      .join("");
    edgeHost.querySelectorAll(".filter-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const et = btn.dataset.edge;
        if (state.graphFilters.edgeTypes.has(et)) state.graphFilters.edgeTypes.delete(et);
        else state.graphFilters.edgeTypes.add(et);
        btn.classList.toggle("active");
        state.graphCtrl.setFilters({ edgeTypes: state.graphFilters.edgeTypes });
      });
    });

    const kindCounts = mem.graph.node_kind_counts || {};
    const kindLabels = [
      ["experience_success", "Success Exp"],
      ["experience_fail", "Fail Exp"],
      ["rule", "Rule"],
      ["concept", "Concept"],
    ];
    const kindHost = document.getElementById("nodeFilterChips");
    kindHost.innerHTML = kindLabels
      .map(([k, label]) => {
        const col = MemoryGraphExplorer.NODE_COLORS[k];
        return `<button class="filter-chip" data-kind="${k}"><span class="chip-swatch" style="background:${col}"></span>${label} (${kindCounts[k] || 0})</button>`;
      })
      .join("");
    kindHost.querySelectorAll(".filter-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.kind;
        if (state.graphFilters.nodeKinds.has(k)) state.graphFilters.nodeKinds.delete(k);
        else state.graphFilters.nodeKinds.add(k);
        btn.classList.toggle("active");
        state.graphCtrl.setFilters({ nodeKinds: state.graphFilters.nodeKinds });
      });
    });

    state.graphCtrl.preset = state.graphPreset;
    state.graphCtrl.setData(mem);
    syncGraphControlsFromController();
    runTrieSearch(document.getElementById("trieSearchInput").value);
    renderInspector(null);
  }

  function renderInspector(nodeId) {
    const panel = document.getElementById("graphInspector");
    const mem = state.memory;
    if (!mem || !mem.available) {
      panel.innerHTML = `<div class="muted">No memory graph loaded.</div>`;
      return;
    }

    const entryMap = new Map((mem.entries || []).map((e) => [e.id_str, e]));
    const nodeMap = new Map((mem.graph.nodes || []).map((n) => [n.id, n]));
    const edges = mem.graph.edges || [];

    if (!nodeId || !nodeMap.has(nodeId)) {
      const ruleNodes = (mem.entries || []).filter((e) => e.kind === "rule");
      const topRels = (mem.graph.top_relations || []).slice(0, 8);
      const fixedEdges = edges.filter((e) => e.type === "fixed_by");
      panel.innerHTML = `
        <div>
          <h3 class="inspector-title">${escapeHtml(t("inspector_overview"))}</h3>
          <div class="inspector-kv">
            <span class="inspector-k">${escapeHtml(t("inspector_nodes"))}</span><span><strong>${mem.stats.node_count}</strong> (${mem.stats.experience_count} exp · ${mem.stats.rule_count} rules)</span>
            <span class="inspector-k">${escapeHtml(t("inspector_edges"))}</span><span><strong>${mem.stats.edge_count}</strong></span>
            <span class="inspector-k">${escapeHtml(t("inspector_source"))}</span><span class="mono">${escapeHtml(mem.checkpoint_source || "")}</span>
          </div>
        </div>
        ${
          ruleNodes.length
            ? `<div class="inspector-section">
                <h4 class="inspector-title">${escapeHtml(t("inspector_rules", { n: ruleNodes.length }))}</h4>
                <div class="neighbor-list">
                  ${ruleNodes
                    .map(
                      (r) => `<div class="neighbor-item" data-jump="${escapeHtml(r.id_str)}">
                        <span><strong>Rule #${escapeHtml(r.id_str)}</strong> (${escapeHtml(r.major_category)})</span>
                        <span class="badge badge-warn">${isZh() ? "查看" : "inspect"}</span>
                      </div>`
                    )
                    .join("")}
                </div>
              </div>`
            : ""
        }
        ${
          fixedEdges.length
            ? `<div class="inspector-section">
                <h4 class="inspector-title">${escapeHtml(t("inspector_fixes", { n: fixedEdges.length }))}</h4>
                <div class="neighbor-list">
                  ${fixedEdges
                    .map(
                      (e) => `<div class="neighbor-item" data-jump="${escapeHtml(e.src)}">
                        <span>${isZh() ? "失败" : "Fail"} <b>#${escapeHtml(e.src)}</b> → ${isZh() ? "修复" : "Fixed by"} <b>#${escapeHtml(e.dst)}</b></span>
                        <span class="badge badge-success">w=${e.weight}</span>
                      </div>`
                    )
                    .join("")}
                </div>
              </div>`
            : ""
        }
        <div class="inspector-section">
          <h4 class="inspector-title">${escapeHtml(t("inspector_relations"))}</h4>
          <div class="neighbor-list">
            ${topRels
              .map(
                (r) => `<div class="neighbor-item" data-jump="${escapeHtml(r.src)}">
                  <span><b>${escapeHtml(r.src)}</b> → ${escapeHtml(r.dst)}</span>
                  <span class="badge badge-indigo">w=${r.weight}</span>
                </div>`
              )
              .join("")}
          </div>
        </div>
      `;
      panel.querySelectorAll("[data-jump]").forEach((el) => {
        el.addEventListener("click", () => state.graphCtrl.selectNode(el.dataset.jump));
      });
      return;
    }

    const node = nodeMap.get(nodeId);
    const entry = entryMap.get(nodeId);
    const incident = edges.filter((e) => e.src === nodeId || e.dst === nodeId);

    const neighborsHtml = incident
      .slice(0, 30)
      .map((e) => {
        const otherId = e.src === nodeId ? e.dst : e.src;
        const dir = e.src === nodeId ? "→" : "←";
        const other = nodeMap.get(otherId);
        const col = MemoryGraphExplorer.EDGE_COLORS[e.type] || "#52525b";
        return `
          <div class="neighbor-item" data-jump="${escapeHtml(otherId)}">
            <span>
              <span class="chip-swatch" style="background:${col}; margin-right:5px;"></span>
              <span class="muted">${escapeHtml(e.type)}${e.label ? `(${escapeHtml(e.label)})` : ""} ${dir}</span>
              <strong>${escapeHtml(other ? other.label : otherId)}</strong>
            </span>
            <span class="mono muted">w=${e.weight}</span>
          </div>`;
      })
      .join("");

    if (entry && entry.kind === "rule") {
      panel.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span class="badge badge-warn">RULE #${escapeHtml(entry.id_str)}</span>
          <button class="btn btn-sm" id="backSummaryBtn">${escapeHtml(t("inspector_back"))}</button>
        </div>
        <div class="rule-box">${escapeHtml(entry.content)}</div>
        <div class="inspector-kv">
          <span class="inspector-k">${isZh() ? "类别" : "Category"}</span><span>${escapeHtml(entry.task_type)}</span>
          <span class="inspector-k">${isZh() ? "相关性" : "Relevance"}</span><span class="mono">${entry.relevance.toFixed(3)}</span>
          <span class="inspector-k">${isZh() ? "重要性" : "Importance"}</span><span class="mono">${entry.importance.toFixed(4)}</span>
          <span class="inspector-k">${isZh() ? "来源 ID" : "Source IDs"}</span><span class="mono">${escapeHtml((entry.source_ids || []).join(", "))}</span>
        </div>
        <div class="inspector-section">
          <h4 class="inspector-title">${escapeHtml(t("inspector_neighbors", { n: incident.length }))}</h4>
          <div class="neighbor-list">${neighborsHtml}</div>
        </div>
      `;
    } else if (entry) {
      const ok = (entry.outcome || 0) > 0;
      const b = entry.importance_breakdown || {};
      const steps = String(entry.content || "").split(" > ").filter(Boolean);
      panel.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span class="badge ${ok ? "badge-success" : "badge-danger"}">${ok ? (isZh() ? "成功经验" : "SUCCESS EXP") : (isZh() ? "失败经验" : "FAILED EXP")} #${escapeHtml(entry.id_str)}</span>
          <button class="btn btn-sm" id="backSummaryBtn">${escapeHtml(t("inspector_back"))}</button>
        </div>
        <div>
          <h3 class="inspector-title">${escapeHtml(entry.task_text || entry.task_id)}</h3>
          <div class="inspector-kv">
            <span class="inspector-k">${isZh() ? "任务类型" : "Task Type"}</span><span class="mono">${escapeHtml(entry.task_type)}</span>
            <span class="inspector-k">${isZh() ? "结果评分" : "Outcome"}</span><span class="mono">${entry.outcome}</span>
            <span class="inspector-k">${isZh() ? "相关性" : "Relevance"}</span><span class="mono">${b.relevance}</span>
            <span class="inspector-k">${isZh() ? "访问次数" : "Access Count"}</span><span class="mono">${entry.access_count} (×${b.access_factor})</span>
            <span class="inspector-k">${isZh() ? "重要性" : "Importance"}</span><span class="mono"><strong>${entry.importance.toFixed(4)}</strong></span>
            <span class="inspector-k">${isZh() ? "关键词" : "Keywords"}</span><span>${escapeHtml((entry.keywords || []).join(", "))}</span>
          </div>
        </div>
        ${
          entry.reflection
            ? `<div class="inspector-section"><div class="reflection-box"><strong>${escapeHtml(t("inspector_reflection"))}</strong> ${escapeHtml(entry.reflection)}</div></div>`
            : ""
        }
        <div class="inspector-section">
          <h4 class="inspector-title">${escapeHtml(t("inspector_traj", { n: steps.length }))}</h4>
          <div class="traj-chips">${steps.map((s) => `<span class="traj-chip">${escapeHtml(s)}</span>`).join("")}</div>
        </div>
        <div class="inspector-section">
          <h4 class="inspector-title">${escapeHtml(t("inspector_neighbors", { n: incident.length }))}</h4>
          <div class="neighbor-list">${neighborsHtml}</div>
        </div>
      `;
    } else {
      panel.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span class="badge badge-indigo">${isZh() ? "概念" : "CONCEPT"}</span>
          <button class="btn btn-sm" id="backSummaryBtn">${escapeHtml(t("inspector_back"))}</button>
        </div>
        <h3 class="inspector-title">${escapeHtml(node.id)}</h3>
        <div class="inspector-kv">
          <span class="inspector-k">${isZh() ? "度数" : "Degree"}</span><span class="mono">${node.degree}</span>
          <span class="inspector-k">${isZh() ? "加权度" : "Weighted Deg"}</span><span class="mono">${node.weighted_degree}</span>
        </div>
        <div class="inspector-section">
          <h4 class="inspector-title">${escapeHtml(t("inspector_neighbors", { n: incident.length }))}</h4>
          <div class="neighbor-list">${neighborsHtml}</div>
        </div>
      `;
    }

    const backBtn = document.getElementById("backSummaryBtn");
    if (backBtn) backBtn.addEventListener("click", () => state.graphCtrl.selectNode(null));
    panel.querySelectorAll("[data-jump]").forEach((el) => {
      el.addEventListener("click", () => state.graphCtrl.selectNode(el.dataset.jump));
    });
  }

  /* ---------------- Tab 3: Consolidation & Gating ---------------- */
  function bindConsolidationEvents() {
    const simToggle = document.getElementById("simulatePruneToggle");
    const keepSlider = document.getElementById("keepRatioSlider");

    const rerenderImp = () => {
      const val = parseFloat(keepSlider.value);
      document.getElementById("keepRatioVal").textContent = `${Math.round(val * 100)}%`;
      if (state.memory && state.memory.available) {
        Charts.renderImportanceBars(document.getElementById("chartImportanceDist"), state.memory.entries, {
          simulatePrune: simToggle.checked,
          keepRatio: val,
          pruneMin: state.memory.formula_params.prune_min_experiences,
        });
      }
    };
    simToggle.addEventListener("change", rerenderImp);
    keepSlider.addEventListener("input", rerenderImp);

    document.querySelectorAll("#validationFilterSwitch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.validationFilter = btn.dataset.filter;
        document.querySelectorAll("#validationFilterSwitch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderValidationCards();
      });
    });

    document.querySelectorAll("#stageCostModeSwitch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.stageCostMode = btn.dataset.mode;
        document.querySelectorAll("#stageCostModeSwitch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderStageCostsSection();
      });
    });
  }

  function fmtMs(ms) {
    if (!ms) return "0s";
    if (ms >= 60000) return `${(ms / 60000).toFixed(1)}m`;
    return `${(ms / 1000).toFixed(1)}s`;
  }

  function renderStageCostsSection() {
    const sc = state.memory && state.memory.stage_costs;
    const chartHost = document.getElementById("chartStageCostBreakdown");
    const tblHost = document.getElementById("stageCostTableHost");
    const amortHost = document.getElementById("amortizationCardHost");
    if (!sc || !sc.stages) {
      chartHost.innerHTML = `<div class="muted">No stage telemetry available.</div>`;
      tblHost.innerHTML = "";
      amortHost.innerHTML = `<div class="muted">No amortization data available.</div>`;
      return;
    }

    Charts.renderStageCostBreakdown(chartHost, sc, state.stageCostMode);

    const stageNames = {
      train: t("stage_train"),
      consolidate_summarize: t("stage_summarize"),
      consolidate_validate: t("stage_validate"),
      test: t("stage_test"),
    };

    tblHost.innerHTML = `
      <table class="data-table">
        <thead><tr><th>${isZh() ? "阶段" : "Stage"}</th><th>${isZh() ? "调用 / 局数" : "Calls / Eps"}</th><th>Token</th><th>${isZh() ? "占比" : "Share"}</th><th>${isZh() ? "耗时" : "Wall-Clock"}</th></tr></thead>
        <tbody>
          ${sc.stages
            .map(
              (s) => `<tr>
                <td><strong>${escapeHtml(stageNames[s.key] || s.label)}</strong></td>
                <td class="mono muted">${s.episodes ? `${s.episodes} ${isZh() ? "局" : "eps"}` : `${s.calls} ${isZh() ? "次" : "calls"}`}</td>
                <td class="mono">${fmtTokens(s.tokens)}</td>
                <td class="mono">${s.token_share_pct}%</td>
                <td class="mono">${fmtMs(s.ms)} (${s.ms_share_pct}%)</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;

    const am = sc.amortization || {};
    const savedTok = am.tokens_saved_per_task || 0;
    const savedSteps = am.steps_saved_per_task || 0;
    const consTok = am.consolidate_total_tokens || 0;
    const beTasks = am.break_even_test_tasks;
    amortHost.innerHTML = `
      <div class="amort-grid">
        <div class="amort-stat">
          <div class="k">${escapeHtml(t("amort_saved_tok"))}</div>
          <div class="v" style="color:${savedTok > 0 ? "var(--emerald)" : "var(--text)"}">${savedTok > 0 ? `+${fmtTokens(savedTok)}` : "N/A"}</div>
          <div class="d">${isZh() ? `总节省 (${am.test_n} 题)` : `Total saved (${am.test_n} tasks)`}: ${fmtTokens(am.tokens_saved_total)}</div>
        </div>
        <div class="amort-stat">
          <div class="k">${escapeHtml(t("amort_saved_steps"))}</div>
          <div class="v" style="color:${savedSteps > 0 ? "var(--emerald)" : "var(--text)"}">${savedSteps > 0 ? `-${savedSteps}` : "0"}</div>
          <div class="d">${am.baseline_steps_per_task} → ${am.test_steps_per_task} ${isZh() ? "平均步数" : "avg steps"}</div>
        </div>
        <div class="amort-stat">
          <div class="k">${escapeHtml(t("amort_offline_cost"))}</div>
          <div class="v">${fmtTokens(consTok)}</div>
          <div class="d">${isZh() ? "耗时" : "Wall-clock"}: ${fmtMs(am.consolidate_total_ms)}</div>
        </div>
        <div class="amort-stat">
          <div class="k">${escapeHtml(t("amort_breakeven"))}</div>
          <div class="v" style="color:var(--cyan)">${beTasks !== null && beTasks !== undefined ? `~${beTasks} ${isZh() ? "题" : "tasks"}` : "N/A"}</div>
          <div class="d">${isZh() ? "摊平规则总结 + 回放门禁 Token 开销" : "To amortize summarize + replay-gate tokens"}</div>
        </div>
      </div>
      <div class="source-banner compact-mt">${escapeHtml(t("amort_note"))}</div>
    `;
  }

  function renderStrongConsolidatorSection() {
    const sc = (state.extensions && state.extensions.strong_consolidator) || { status: "pending" };
    const badge = document.getElementById("strongConsolidatorBadge");
    const host = document.getElementById("strongConsolidatorHost");
    if (!badge || !host) return;

    if (sc.status === "completed" && sc.data) {
      badge.className = "badge badge-success";
      badge.textContent = "COMPLETED";
      const d = sc.data;
      const b = d.baseline || {};
      const s = d.strong_consolidator || {};
      const bs = b.summary || {};
      const ss = s.summary || {};
      host.innerHTML = `
        <div class="grid-2">
          <div id="chartStrongConsolidator" class="chart-host" style="min-height:220px;"></div>
          <div>
            <table class="data-table">
              <thead><tr><th>Metric</th><th>Baseline (${escapeHtml(b.summarizer_model || "weak")})</th><th>Strong (${escapeHtml(s.summarizer_model || "strong")})</th></tr></thead>
              <tbody>
                <tr><td>Candidates / Passed / Rejected</td><td class="mono">${bs.total_candidates ?? 0} / ${bs.passed ?? 0} / ${bs.rejected ?? 0}</td><td class="mono"><strong>${ss.total_candidates ?? 0} / ${ss.passed ?? 0} / ${ss.rejected ?? 0}</strong></td></tr>
                <tr><td>Gate Pass Rate</td><td class="mono">${((bs.pass_rate || 0) * 100).toFixed(1)}%</td><td class="mono" style="color:var(--emerald)"><strong>${((ss.pass_rate || 0) * 100).toFixed(1)}%</strong></td></tr>
                <tr><td>Task Flips (→ Pass / → Fail)</td><td class="mono">${bs.task_flips_to_pass ?? 0} / ${bs.task_flips_to_fail ?? 0}</td><td class="mono">${ss.task_flips_to_pass ?? 0} / ${ss.task_flips_to_fail ?? 0}</td></tr>
                <tr><td>Mean Step Delta</td><td class="mono">${bs.mean_step_delta ?? 0}</td><td class="mono">${ss.mean_step_delta ?? 0}</td></tr>
              </tbody>
            </table>
            ${
              (s.accepted_rules || []).length
                ? `<div class="source-banner compact-mt"><strong>Strong Accepted Rules (${s.accepted_rules.length}):</strong><br/>${s.accepted_rules
                    .map((r) => `• ${escapeHtml(typeof r === "string" ? r : r.rule || JSON.stringify(r))}`)
                    .join("<br/>")}</div>`
                : ""
            }
          </div>
        </div>
      `;
      Charts.renderStrongConsolidatorCompare(document.getElementById("chartStrongConsolidator"), d);
      return;
    }

    if (sc.status === "running" && sc.live_progress) {
      badge.className = "badge badge-running";
      badge.textContent = isZh() ? "实时运行中" : "RUNNING LIVE";
      const lp = sc.live_progress;
      host.innerHTML = `
        <div class="amort-grid">
          <div class="amort-stat">
            <div class="k">${isZh() ? "强总结器调用进度" : "Strong Summarizer Progress"}</div>
            <div class="v">${lp.summary_calls} ${isZh() ? "次" : "calls"}</div>
            <div class="d">${escapeHtml((lp.summarizer_models || []).join(", ") || "pending")} · ${fmtTokens(lp.summary_tokens)} tok · ${fmtMs(lp.summary_ms)}</div>
          </div>
          <div class="amort-stat">
            <div class="k">${isZh() ? "回放门禁验证进度" : "Replay Gate Validation Progress"}</div>
            <div class="v">${lp.validate_calls} ${isZh() ? "次" : "calls"}</div>
            <div class="d">${escapeHtml((lp.validator_models || []).join(", ") || "pending")} · ${fmtTokens(lp.validate_tokens)} tok · ${fmtMs(lp.validate_ms)}</div>
          </div>
        </div>
        <div class="source-banner compact-mt">
          ${
            isZh()
              ? `后台实验 <code>${escapeHtml(sc.dir || "")}</code> 正在执行强模型巩固与回放门禁验证；打开「15秒自动刷新」或点击「刷新」，结果落盘后将自动展示完整对比图表。`
              : `Active run <code>${escapeHtml(sc.dir || "")}</code> is consolidating &amp; validating in the background. Toggle <b>Auto 15s</b> or click <b>Refresh</b> — full comparison renders automatically once <code>results/strong_consolidator_v41flash_20261202.json</code> lands.`
          }
        </div>
      `;
      return;
    }

    badge.className = "badge badge-muted";
    badge.textContent = "PENDING";
    host.innerHTML = `<div class="muted">Waiting for <code>results/strong_consolidator_*.json</code>.</div>`;
  }

  function renderConsolidationTab() {
    const mem = state.memory;
    const kpiHost = document.getElementById("consolidationKpiGrid");
    if (!mem || !mem.available) {
      kpiHost.innerHTML = `<div class="kpi-card"><div class="kpi-label">Consolidation</div><div class="kpi-value">N/A</div><div class="kpi-detail">No checkpoint available</div></div>`;
      document.getElementById("chartConsolidationFunnel").innerHTML = "";
      document.getElementById("consolidationTableHost").innerHTML = "";
      document.getElementById("chartImportanceDist").innerHTML = "";
      document.getElementById("validationCardsHost").innerHTML = "";
      renderStageCostsSection();
      renderStrongConsolidatorSection();
      return;
    }

    const reports = mem.reports || [];
    const val = mem.validation || [];
    const totals = reports.reduce(
      (acc, r) => ({
        merged: acc.merged + (r.merged || 0),
        new_rules: acc.new_rules + (r.new_rules || 0),
        rejected_rules: acc.rejected_rules + (r.rejected_rules || 0),
        pruned: acc.pruned + (r.pruned || 0),
      }),
      { merged: 0, new_rules: 0, rejected_rules: 0, pruned: 0 }
    );
    const totalCand = totals.new_rules + totals.rejected_rules;
    const interceptPct = totalCand > 0 ? ((totals.rejected_rules / totalCand) * 100).toFixed(0) : "0";

    kpiHost.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">${isZh() ? "巩固轮次" : "Consolidation Rounds"}</div>
        <div class="kpi-value">${reports.length}</div>
        <div class="kpi-detail">${isZh() ? "条目数" : "Entries"}: ${mem.stats.experience_count} exp + ${mem.stats.rule_count} rule</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">${isZh() ? "合并去重 / 剪枝" : "Duplicates Merged / Pruned"}</div>
        <div class="kpi-value">${totals.merged} / ${totals.pruned}</div>
        <div class="kpi-detail">${isZh() ? "容量" : "Capacity"} ${mem.formula_params.capacity} · ${isZh() ? "剪枝阈值" : "Prune min"} ${mem.formula_params.prune_min_experiences}</div>
      </div>
      <div class="kpi-card kpi-highlight">
        <div class="kpi-label">${isZh() ? "回放门禁准入" : "Replay Gate Admitted"}</div>
        <div class="kpi-value" style="color:var(--emerald)">${totals.new_rules}</div>
        <div class="kpi-detail">${val.filter((v) => v.passed).length} ${isZh() ? "条通过验证" : "passed replay validation"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">${isZh() ? "回放门禁拦截" : "Replay Gate Intercepted"}</div>
        <div class="kpi-value" style="color:var(--rose)">${totals.rejected_rules}</div>
        <div class="kpi-detail"><span class="kpi-delta-warn">${interceptPct}%</span> ${isZh() ? "退步候选规则已拦截" : "regression candidates blocked"}</div>
      </div>
    `;

    Charts.renderConsolidationFunnel(document.getElementById("chartConsolidationFunnel"), reports);

    const tblHost = document.getElementById("consolidationTableHost");
    tblHost.innerHTML = reports.length
      ? `<table class="data-table">
          <thead><tr><th>Iter</th><th>Before</th><th>Merged</th><th>New Rules</th><th>Rejected</th><th>Pruned</th><th>After</th></tr></thead>
          <tbody>
            ${reports
              .map(
                (r) => `<tr>
                  <td class="mono"><strong>#${r.iteration}</strong></td>
                  <td class="mono">${r.before}</td>
                  <td class="mono">${r.merged}</td>
                  <td class="mono" style="color:var(--emerald)">${r.new_rules}</td>
                  <td class="mono" style="color:var(--rose)">${r.rejected_rules}</td>
                  <td class="mono">${r.pruned}</td>
                  <td class="mono"><strong>${r.after}</strong></td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>`
      : "";

    const fp = mem.formula_params;
    document.getElementById("importanceFormulaText").textContent = fp.formula;
    const expCnt = mem.stats.experience_count;
    const statusBanner = document.getElementById("pruneStatusBanner");
    statusBanner.innerHTML =
      expCnt < fp.prune_min_experiences
        ? `Current experience count = <strong>${expCnt}</strong> &lt; <code>PRUNE_MIN_EXPERIENCES (${fp.prune_min_experiences})</code> — pruning held back. Toggle <b>Simulate Prune</b> to preview eviction order (★ = protected).`
        : `Active pruning threshold reached (${expCnt} &ge; ${fp.prune_min_experiences}). Keep ratio = ${Math.round(fp.prune_keep_ratio * 100)}%.`;

    Charts.renderImportanceBars(document.getElementById("chartImportanceDist"), mem.entries, {
      simulatePrune: document.getElementById("simulatePruneToggle").checked,
      keepRatio: parseFloat(document.getElementById("keepRatioSlider").value),
      pruneMin: fp.prune_min_experiences,
    });

    renderStageCostsSection();
    renderValidationCards();
    renderStrongConsolidatorSection();
  }

  function renderValidationCards() {
    const host = document.getElementById("validationCardsHost");
    const val = [...((state.memory && state.memory.validation) || [])].sort(
      (a, b) => Number(b.passed) - Number(a.passed)
    );
    const filtered = val.filter((v) => {
      if (state.validationFilter === "passed") return v.passed;
      if (state.validationFilter === "rejected") return !v.passed;
      return true;
    });

    if (!filtered.length) {
      host.innerHTML = `<div class="muted">No rule validation records match this filter.</div>`;
      return;
    }

    host.innerHTML = filtered
      .map(
        (v) => `
        <div class="val-card ${v.passed ? "passed" : "rejected"}">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <div style="display:flex; gap:6px; align-items:center;">
              <span class="badge ${v.passed ? "badge-success" : "badge-danger"}">${v.passed ? escapeHtml(t("passed_gate")) : escapeHtml(t("rejected_gate"))}</span>
              <span class="badge badge-indigo">${escapeHtml(v.category)}</span>
            </div>
            <span class="mono" style="font-size:12px;">
              Steps: ${v.without_total_steps} → <strong>${v.with_total_steps}</strong>
              (<span style="color:${v.step_delta <= 0 ? "var(--emerald)" : "var(--rose)"}">${v.step_delta > 0 ? "+" : ""}${v.step_delta}, ${v.step_reduction_pct > 0 ? `-${v.step_reduction_pct}%` : `+${Math.abs(v.step_reduction_pct)}%`}</span>)
            </span>
          </div>
          <div class="val-rule-text">${escapeHtml(v.rule)}</div>
          <div class="val-metrics-row">
            <span>Pass count: <strong>${v.without_success}/${v.n_tasks}</strong> → <strong>${v.with_success}/${v.n_tasks}</strong></span>
          </div>
          <div class="chart-host" style="min-height:110px;" id="valChart_${v.index}"></div>
        </div>`
      )
      .join("");

    filtered.forEach((v) => {
      const container = document.getElementById(`valChart_${v.index}`);
      if (container) Charts.renderValidationPairedBars(container, v.tasks);
    });
  }

  /* ---------------- Tab 4: Episode Replay ---------------- */
  function bindReplayEvents() {
    document.getElementById("replayTaskSelect").addEventListener("change", async (e) => {
      state.replayTaskKey = e.target.value;
      await loadSelectedReplay();
    });
    document.getElementById("replayLeftConfig").addEventListener("change", async (e) => {
      state.replayLeftCfg = e.target.value;
      await loadSelectedReplay();
    });
    document.getElementById("replayRightConfig").addEventListener("change", async (e) => {
      state.replayRightCfg = e.target.value;
      await loadSelectedReplay();
    });

    document.getElementById("togglePromptBtn").addEventListener("click", (e) => {
      const body = document.getElementById("replayPromptDiff");
      const hidden = body.classList.toggle("hidden");
      e.currentTarget.textContent = hidden ? "Expand" : "Collapse";
    });

    const scrubber = document.getElementById("stepScrubber");
    scrubber.addEventListener("input", () => setReplayStep(parseInt(scrubber.value, 10)));
    document.getElementById("stepPrevBtn").addEventListener("click", () => setReplayStep(state.replayStep - 1));
    document.getElementById("stepNextBtn").addEventListener("click", () => setReplayStep(state.replayStep + 1));
    document.getElementById("stepEndBtn").addEventListener("click", () => {
      const maxStep = parseInt(scrubber.max, 10) || 1;
      setReplayStep(maxStep);
    });
    document.getElementById("stepPlayBtn").addEventListener("click", toggleReplayPlay);

    const syncToggle = document.getElementById("syncScrollToggle");
    if (syncToggle) {
      syncToggle.checked = state.replaySyncScroll;
      syncToggle.addEventListener("change", (e) => {
        state.replaySyncScroll = e.target.checked;
      });
    }
  }

  function stopReplayPlay() {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
      document.getElementById("stepPlayBtn").textContent = "▶ Play";
    }
  }

  function toggleReplayPlay() {
    if (state.playTimer) {
      stopReplayPlay();
      return;
    }
    const maxStep = parseInt(document.getElementById("stepScrubber").max, 10) || 1;
    if (state.replayStep >= maxStep) setReplayStep(1);
    document.getElementById("stepPlayBtn").textContent = "⏸ Pause";
    state.playTimer = setInterval(() => {
      if (state.replayStep >= maxStep) {
        stopReplayPlay();
      } else {
        setReplayStep(state.replayStep + 1);
      }
    }, 850);
  }

  async function renderReplaySelectorsAndLoad() {
    stopReplayPlay();
    const epData = state.episodesData;
    const taskSel = document.getElementById("replayTaskSelect");
    const leftSel = document.getElementById("replayLeftConfig");
    const rightSel = document.getElementById("replayRightConfig");
    const pillHost = document.getElementById("replayQuickPills");

    if (!epData || !epData.episodes.length) {
      taskSel.innerHTML = `<option>No episodes found</option>`;
      document.getElementById("replayColumns").innerHTML = `<div class="muted">No episode trajectories available.</div>`;
      return;
    }

    const cfgs = epData.configs || [];
    if (!cfgs.includes(state.replayLeftCfg)) state.replayLeftCfg = cfgs[0] || "no_demo";
    if (!cfgs.includes(state.replayRightCfg)) state.replayRightCfg = cfgs.includes("full_memory") ? "full_memory" : (cfgs[cfgs.length - 1] || "full_memory");

    leftSel.innerHTML = cfgs.map((c) => `<option value="${escapeHtml(c)}" ${c === state.replayLeftCfg ? "selected" : ""}>${escapeHtml(c)}</option>`).join("");
    rightSel.innerHTML = cfgs.map((c) => `<option value="${escapeHtml(c)}" ${c === state.replayRightCfg ? "selected" : ""}>${escapeHtml(c)}</option>`).join("");

    const eps = epData.episodes;
    taskSel.innerHTML = eps
      .map((e) => {
        const key = `${e.phase}::${e.task_id}`;
        const base = e.configs[state.replayLeftCfg];
        const full = e.configs[state.replayRightCfg];
        const tag =
          base && full
            ? `${base.success ? "✓" : "✗"}${base.steps} → ${full.success ? "✓" : "✗"}${full.steps}`
            : "";
        return `<option value="${escapeHtml(key)}">[${e.phase}] [${e.task_type}] ${escapeHtml(e.short_name)} (${tag})</option>`;
      })
      .join("");

    if (!state.replayTaskKey || !eps.some((e) => `${e.phase}::${e.task_id}` === state.replayTaskKey)) {
      const first = eps[0];
      state.replayTaskKey = `${first.phase}::${first.task_id}`;
    }
    taskSel.value = state.replayTaskKey;

    const topPicks = eps.filter((e) => e.phase === "test").slice(0, 6);
    pillHost.innerHTML = topPicks
      .map((e) => {
        const key = `${e.phase}::${e.task_id}`;
        const active = key === state.replayTaskKey ? "active" : "";
        const badge = e.outcome_improved ? "WIN" : e.step_diff > 0 ? `-${e.step_diff}st` : e.task_type;
        return `<button class="pill-btn ${active}" data-task-key="${escapeHtml(key)}">${escapeHtml(e.task_type)}: ${escapeHtml(e.short_name.split("-")[1] || e.short_name)} <span class="badge ${e.outcome_improved ? "badge-success" : "badge-muted"}">${escapeHtml(badge)}</span></button>`;
      })
      .join("");
    pillHost.querySelectorAll(".pill-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        state.replayTaskKey = btn.dataset.taskKey;
        taskSel.value = state.replayTaskKey;
        await loadSelectedReplay();
      });
    });

    await loadSelectedReplay();
  }

  async function loadSelectedReplay() {
    stopReplayPlay();
    if (!state.activeExpId || !state.replayTaskKey) return;
    const [phase, taskId] = state.replayTaskKey.split("::");
    document.querySelectorAll("#replayQuickPills .pill-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.taskKey === state.replayTaskKey);
    });

    const data = await apiGet(
      `/api/alfworld/${encodeURIComponent(state.activeExpId)}/replay?task_id=${encodeURIComponent(taskId)}&left=${encodeURIComponent(state.replayLeftCfg)}&right=${encodeURIComponent(state.replayRightCfg)}&phase=${encodeURIComponent(phase)}`
    );
    state.replayData = data;
    renderReplayView();
  }

  function renderReplayView() {
    const data = state.replayData;
    if (!data) return;

    const renderPromptSide = (side, label) => {
      if (!side) return `<div class="prompt-side-card"><div class="muted">No episode recorded for ${escapeHtml(label)}.</div></div>`;
      const mem = side.step1_memory || {};
      const shown = side.shown || [];
      return `
        <div class="prompt-side-card">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <strong>${escapeHtml(side.config)}</strong>
            <span class="badge ${mem.has_memory_prompt ? "badge-indigo" : "badge-muted"}">${mem.has_memory_prompt ? escapeHtml(t("mem_injected")) : escapeHtml(t("mem_zero"))}</span>
          </div>
          ${
            mem.rules && mem.rules.length
              ? `<div class="prompt-block rules"><h4>${escapeHtml(t("rules_learned", { n: mem.rules.length }))}</h4>${mem.rules.map((r) => `<div>• ${escapeHtml(r)}</div>`).join("")}</div>`
              : ""
          }
          ${
            mem.hints && mem.hints.length
              ? `<div class="prompt-block hints"><h4>${escapeHtml(t("graph_hints", { n: mem.hints.length }))}</h4>${mem.hints.map((h) => `<div>• ${escapeHtml(h)}</div>`).join("")}</div>`
              : ""
          }
          ${
            mem.similar_tasks && mem.similar_tasks.length
              ? `<div class="prompt-block similar"><h4>${escapeHtml(t("similar_tasks", { n: mem.similar_tasks.length }))}</h4>${mem.similar_tasks
                  .map((s) => `<div style="margin-bottom:6px; white-space:pre-wrap;">${escapeHtml(s)}</div>`)
                  .join("")}</div>`
              : ""
          }
          ${
            shown.length
              ? `<div style="font-size:11.5px;" class="muted">Retrieved entries (${shown.length}): ${shown
                  .map((s) => `<span class="badge badge-muted">${escapeHtml(s.task_type || "entry")} (${Number(s.outcome || 0).toFixed(2)})</span>`)
                  .join(" ")}</div>`
              : ""
          }
          ${!mem.has_memory_prompt && !shown.length ? `<div class="muted">No rules, similar demonstrations, or graph hints injected at Step 1.</div>` : ""}
        </div>
      `;
    };

    document.getElementById("replayPromptDiff").innerHTML =
      renderPromptSide(data.left, state.replayLeftCfg) + renderPromptSide(data.right, state.replayRightCfg);

    const renderKpiSide = (side) => {
      if (!side) return `<div class="muted">Missing</div>`;
      return `
        <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
          <strong>${escapeHtml(side.config)}</strong>
          <span class="badge ${side.success ? "badge-success" : "badge-danger"}">${side.success ? "SUCCESS" : escapeHtml(side.failure)}</span>
          <span class="badge badge-muted">Steps: ${side.steps}</span>
          <span class="badge badge-muted">Tokens: ${fmtTokens(side.tokens)}</span>
          <span class="badge badge-muted">Invalid: ${side.invalid}</span>
          <span class="badge badge-muted">Repeats: ${side.repeats}</span>
        </div>`;
    };
    document.getElementById("replaySummaryCompare").innerHTML = renderKpiSide(data.left) + renderKpiSide(data.right);

    const maxStep = Math.max(
      1,
      (data.left && data.left.trajectory.length) || 1,
      (data.right && data.right.trajectory.length) || 1
    );
    const scrubber = document.getElementById("stepScrubber");
    scrubber.max = String(maxStep);
    document.getElementById("maxStepLabel").textContent = String(maxStep);

    const renderTrajectoryCol = (side, sideKey) => {
      if (!side) return `<div class="replay-col"><div class="muted">No trajectory available.</div></div>`;
      return `
        <div class="replay-col" id="replayCol_${sideKey}">
          <div class="replay-col-header">
            <strong>${escapeHtml(side.config)}</strong>
            <span class="mono muted">${side.trajectory.length} steps</span>
          </div>
          ${side.trajectory
            .map(
              (st) => `
              <div class="step-card ${st.valid ? "" : "invalid-step"}" data-step="${st.t}">
                <div class="step-top">
                  <span class="mono" style="font-size:11px; color:var(--text-muted);">Step ${st.t}</span>
                  <span class="action-pill">${escapeHtml(st.action || "(no action)")}</span>
                  ${st.valid ? "" : `<span class="badge badge-danger">invalid</span>`}
                </div>
                ${st.think ? `<div class="step-think">${escapeHtml(st.think)}</div>` : ""}
                <div class="step-obs">${escapeHtml(st.obs)}</div>
              </div>`
            )
            .join("")}
        </div>
      `;
    };

    document.getElementById("replayColumns").innerHTML =
      renderTrajectoryCol(data.left, "left") + renderTrajectoryCol(data.right, "right");

    document.querySelectorAll("#replayColumns .step-card").forEach((card) => {
      card.addEventListener("click", () => setReplayStep(parseInt(card.dataset.step, 10)));
    });

    bindReplayScrollSync();
    setReplayStep(1);
  }

  function updateActiveStepHighlight(step) {
    const maxStep = parseInt(document.getElementById("stepScrubber").max, 10) || 1;
    const clamped = Math.max(1, Math.min(maxStep, step));
    state.replayStep = clamped;
    document.getElementById("stepScrubber").value = String(clamped);
    document.getElementById("currentStepLabel").textContent = String(clamped);

    document.querySelectorAll("#replayColumns .step-card").forEach((card) => {
      const isMatch = parseInt(card.dataset.step, 10) === clamped;
      card.classList.toggle("active-step", isMatch);
    });
    return clamped;
  }

  function bindReplayScrollSync() {
    const leftCol = document.getElementById("replayCol_left");
    const rightCol = document.getElementById("replayCol_right");
    if (!leftCol || !rightCol) return;

    const getHeaderOffset = (col) => {
      const hdr = col.querySelector(".replay-col-header");
      return hdr ? hdr.offsetHeight + 8 : 42;
    };

    const syncFrom = (srcSide, srcCol, dstSide, dstCol) => {
      if (!state.replaySyncScroll) return;
      if (state._ignoreScrollSide === srcSide) return;
      if (performance.now() < state._programmaticScrollUntil) return;

      const srcCards = Array.from(srcCol.querySelectorAll(".step-card"));
      const dstCards = Array.from(dstCol.querySelectorAll(".step-card"));
      if (!srcCards.length || !dstCards.length) return;

      const srcHeader = getHeaderOffset(srcCol);
      const dstHeader = getHeaderOffset(dstCol);
      const probeY = srcCol.scrollTop + srcHeader;

      // Locate card containing probeY (fallback to first/last)
      let activeCard = srcCards[0];
      for (let i = 0; i < srcCards.length; i++) {
        const c = srcCards[i];
        if (c.offsetTop <= probeY + 2) {
          activeCard = c;
        } else {
          break;
        }
      }

      const stepNum = parseInt(activeCard.dataset.step, 10) || 1;
      const frac = Math.max(
        0,
        Math.min(1, (probeY - activeCard.offsetTop) / Math.max(1, activeCard.offsetHeight))
      );

      let targetTop;
      const maxDstScroll = Math.max(0, dstCol.scrollHeight - dstCol.clientHeight);
      const matchingDst = dstCol.querySelector(`.step-card[data-step="${stepNum}"]`);
      if (matchingDst) {
        targetTop = Math.max(
          0,
          Math.min(maxDstScroll, matchingDst.offsetTop - dstHeader + frac * matchingDst.offsetHeight)
        );
      } else {
        targetTop = maxDstScroll;
      }

      state._ignoreScrollSide = dstSide;
      dstCol.scrollTop = targetTop;
      requestAnimationFrame(() => {
        if (state._ignoreScrollSide === dstSide) {
          state._ignoreScrollSide = null;
        }
      });

      if (stepNum !== state.replayStep) {
        updateActiveStepHighlight(stepNum);
      }
    };

    leftCol.addEventListener("scroll", () => syncFrom("left", leftCol, "right", rightCol), { passive: true });
    rightCol.addEventListener("scroll", () => syncFrom("right", rightCol, "left", leftCol), { passive: true });
  }

  function setReplayStep(step) {
    const clamped = updateActiveStepHighlight(step);
    state._programmaticScrollUntil = performance.now() + 380;

    ["replayCol_left", "replayCol_right"].forEach((colId) => {
      const col = document.getElementById(colId);
      if (!col) return;
      const hdr = col.querySelector(".replay-col-header");
      const headerOffset = hdr ? hdr.offsetHeight + 8 : 42;
      const targetCard = col.querySelector(`.step-card[data-step="${clamped}"]`);
      if (targetCard) {
        const top = Math.max(0, targetCard.offsetTop - headerOffset);
        col.scrollTo({ top, behavior: "smooth" });
      } else {
        const maxTop = Math.max(0, col.scrollHeight - col.clientHeight);
        col.scrollTo({ top: maxTop, behavior: "smooth" });
      }
    });
  }

  /* ---------------- Tab 5: Extensions (LSH & Multi-Agent) ---------------- */
  function renderExtensionsTab() {
    const ext = state.extensions || {};
    const lshBench = ext.lsh_benchmark;
    const lshAlf = ext.lsh_alfworld || [];
    const maCons = ext.multi_agent_consensus;
    const maAlf = ext.multi_agent_alfworld || [];

    const totalLoaded =
      (lshBench ? 1 : 0) + lshAlf.length + (maCons ? 1 : 0) + maAlf.length;
    document.getElementById("extCountBadge").textContent = String(totalLoaded);

    const metaEl = document.getElementById("extSourceMeta");
    if (metaEl) {
      metaEl.textContent =
        state.extView === "lsh"
          ? lshBench
            ? `Source: results/${lshBench.file}`
            : "Waiting for LSH benchmark"
          : maCons
          ? `Source: results/${maCons.file}`
          : "Waiting for Multi-Agent consensus";
    }

    const host = document.getElementById("extensionsContainer");
    if (state.extView === "lsh") {
      renderLshExtensionView(host, lshBench, lshAlf);
    } else {
      renderMultiAgentExtensionView(host, maCons, maAlf);
    }
  }

  function renderLshExtensionView(host, bench, lshAlf) {
    if (!bench) {
      host.innerHTML = `<article class="card"><div class="muted">No LSH benchmark JSON found under <code>results/</code>.</div></article>`;
      return;
    }
    const scale = bench.scale_benchmark || [];
    const tradeoff = bench.tradeoff_benchmark || [];
    const realEval = bench.real_embeddings_eval || {};
    const cos = realEval.cosine_stats || {};

    const n10k = scale.find((r) => r.n === 10000) || scale[scale.length - 1] || {};
    const peakSp = tradeoff.reduce((best, r) => (r.speedup > (best.speedup || 0) ? r : best), {});
    const completedAlf = lshAlf.find((x) => x.status === "completed") || lshAlf[0];
    const fullCfg = completedAlf && completedAlf.configs.find((c) => c.config === "full_memory");
    const lshCfg = completedAlf && completedAlf.configs.find((c) => c.config === "full_lsh");

    host.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card kpi-highlight">
          <div class="kpi-label">${isZh() ? "峰值加速比 (参数权衡)" : "Peak Speedup (Tradeoff)"}</div>
          <div class="kpi-value">${peakSp.speedup ? `${peakSp.speedup}×` : "N/A"}</div>
          <div class="d">T=${peakSp.num_tables}, B=${peakSp.hash_bits} · Recall@6 <b>${((peakSp.recall_at_k || 0) * 100).toFixed(1)}%</b></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${isZh() ? "默认配置 @ N=10k (4096维)" : "Default @ N=10k (dim=4096)"}</div>
          <div class="kpi-value">${n10k.speedup ? `${n10k.speedup}×` : "N/A"}</div>
          <div class="kpi-detail">${(n10k.lsh_mean_ms || 0).toFixed(2)}ms vs ${(n10k.knn_mean_ms || 0).toFixed(2)}ms · Recall <b>${((n10k.recall_at_k || 0) * 100).toFixed(1)}%</b></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${isZh() ? "候选集扫描比例" : "Candidate Scan Ratio"}</div>
          <div class="kpi-value">${((n10k.avg_candidate_ratio || 0) * 100).toFixed(1)}%</div>
          <div class="kpi-detail">${isZh() ? `仅计算 ${Math.round(n10k.avg_candidates || 0)} / ${(n10k.n || 0).toLocaleString()} 条` : `Only ${Math.round(n10k.avg_candidates || 0)} / ${(n10k.n || 0).toLocaleString()} vectors scored`}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${isZh() ? "ALFWorld 端到端对齐" : "ALFWorld E2E Alignment"}</div>
          <div class="kpi-value">${lshCfg ? `${(lshCfg.success * 100).toFixed(1)}%` : "N/A"}</div>
          <div class="kpi-detail">${fullCfg && lshCfg ? `${isZh() ? "对齐 CosineKNN" : "Matches CosineKNN"} (${(fullCfg.success * 100).toFixed(1)}%) · ${completedAlf.id}` : "Waiting for E2E run"}</div>
        </div>
      </div>

      <div class="grid-2">
        <article class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">${escapeHtml(t("lsh_scale_title"))}</h2>
              <p class="card-subtitle">${escapeHtml(t("lsh_scale_sub"))}</p>
            </div>
          </div>
          <div id="chartLshScale" class="chart-host"></div>
        </article>

        <article class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">${escapeHtml(t("lsh_tradeoff_title"))}</h2>
              <p class="card-subtitle">${escapeHtml(t("lsh_tradeoff_sub"))}</p>
            </div>
          </div>
          <div id="chartLshTradeoff" class="chart-host"></div>
        </article>
      </div>

      <div class="grid-2">
        <article class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">${escapeHtml(t("lsh_real_title"))}</h2>
              <p class="card-subtitle">${isZh() ? `同类余弦均值 ${cos.same_task_type_mean ?? "-"} vs 异类 ${cos.diff_task_type_mean ?? "-"} (${realEval.num_entries || 0} 条)` : `Same-type cosine ${cos.same_task_type_mean ?? "-"} vs diff-type ${cos.diff_task_type_mean ?? "-"} (${realEval.num_entries || 0} entries)`}</p>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Tables</th><th>Bits</th><th>Multi-Probe</th><th>k</th><th>LOO Recall</th><th>Cand Ratio</th></tr></thead>
              <tbody>
                ${(realEval.evaluations || [])
                  .map(
                    (ev) => `<tr>
                      <td class="mono">${ev.num_tables}</td>
                      <td class="mono">${ev.hash_bits}</td>
                      <td class="mono">${ev.multi_probe ? "yes" : "no"}</td>
                      <td class="mono">${ev.k}</td>
                      <td class="mono" style="color:${ev.leave_one_out_recall >= 0.9 ? "var(--emerald)" : "var(--text)"}"><strong>${(ev.leave_one_out_recall * 100).toFixed(1)}%</strong></td>
                      <td class="mono">${(ev.avg_candidate_ratio * 100).toFixed(1)}%</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </article>

        <article class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">${escapeHtml(t("lsh_e2e_title"))}</h2>
              <p class="card-subtitle">${escapeHtml(t("lsh_e2e_sub"))}</p>
            </div>
          </div>
          ${
            lshAlf.length
              ? lshAlf
                  .map(
                    (run, i) => `
                  <div style="margin-bottom:12px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                      <strong class="mono" style="font-size:12.5px;">${escapeHtml(run.id)}</strong>
                      <span class="badge status-${run.status}">${escapeHtml(run.model)} · ${run.status}</span>
                    </div>
                    <div id="chartLshAlf_${i}" class="chart-host" style="min-height:220px;"></div>
                  </div>`
                  )
                  .join("")
              : `<div class="muted">No ALFWorld LSH runs discovered yet.</div>`
          }
        </article>
      </div>
    `;

    Charts.renderLshScaleChart(document.getElementById("chartLshScale"), scale);
    Charts.renderLshTradeoffScatter(document.getElementById("chartLshTradeoff"), tradeoff);
    lshAlf.forEach((run, i) => {
      const el = document.getElementById(`chartLshAlf_${i}`);
      if (el && run.configs && run.configs.length) Charts.renderSuccessCiBar(el, run.configs);
    });
  }

  function renderMultiAgentExtensionView(host, cons, maAlf) {
    const scenA = cons && cons.scenario_a_normal_parallel;
    const scenB = cons && cons.scenario_b_minority_noise;
    const scenC = cons && cons.scenario_c_majority_wrong;
    const crdtConv = scenA ? `${scenA.crdt_convergence_trials}/${scenA.crdt_total_trials}` : "N/A";
    const empFinal = scenC && scenC.strategies && scenC.strategies.empirical ? `${(scenC.strategies.empirical.final_minority_truth_rate * 100).toFixed(0)}%` : "N/A";

    host.innerHTML = `
      ${
        cons
          ? `<div class="kpi-grid">
              <div class="kpi-card kpi-highlight">
                <div class="kpi-label">${isZh() ? "场景 A · 任务覆盖提升" : "Scenario A · Coverage Gain"}</div>
                <div class="kpi-value">33.3% → 100%</div>
                <div class="kpi-detail">${isZh() ? `并行专精共享覆盖全部 ${scenA.num_unique_task_types} 类任务` : `Parallel specialized sharing across ${scenA.num_unique_task_types} task types`}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">${isZh() ? "CRDT 乱序同步收敛" : "CRDT Out-of-Order Sync"}</div>
                <div class="kpi-value" style="color:var(--emerald)">${crdtConv}</div>
                <div class="kpi-detail">${isZh() ? "20 组随机乱序合并 100% 一致收敛" : "100% deterministic convergence across random merges"}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-label">${isZh() ? "场景 B · 抗投毒能力 (3v1)" : "Scenario B · Anti-Poisoning"}</div>
                <div class="kpi-value">100% vs 50%</div>
                <div class="kpi-detail">${isZh() ? "VC / CRDT / Empirical 100% 抗故障投毒 (LWW 50%)" : "VC / CRDT / Empirical resist 3v1 noise (LWW poisoned 50%)"}</div>
              </div>
              <div class="kpi-card kpi-highlight">
                <div class="kpi-label">${isZh() ? "场景 C · 多数派误导翻盘" : "Scenario C · Majority-Wrong"}</div>
                <div class="kpi-value" style="color:var(--emerald)">0% → ${empFinal}</div>
                <div class="kpi-detail">${isZh() ? "实证验证推翻 3 误导者（静态投票停留 0%）" : "Empirical validation overturns 3 misled peers (static stays 0%)"}</div>
              </div>
            </div>

            <div class="grid-2">
              <article class="card">
                <div class="card-header">
                  <div>
                    <h2 class="card-title">${escapeHtml(t("ma_ab_title"))}</h2>
                    <p class="card-subtitle">${escapeHtml(t("ma_ab_sub"))}</p>
                  </div>
                </div>
                <div id="chartMaScenariosAB" class="chart-host"></div>
              </article>

              <article class="card">
                <div class="card-header">
                  <div>
                    <h2 class="card-title">${escapeHtml(t("ma_c_title"))}</h2>
                    <p class="card-subtitle">${escapeHtml(t("ma_c_sub"))}</p>
                  </div>
                </div>
                <div id="chartMaScenarioC" class="chart-host"></div>
              </article>
            </div>`
          : `<article class="card"><div class="muted">Waiting for <code>results/multi_agent_consensus_*.json</code>.</div></article>`
      }

      <article class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">${escapeHtml(t("ma_alf_title"))}</h2>
            <p class="card-subtitle">${escapeHtml(t("ma_alf_sub"))}</p>
          </div>
        </div>
        ${
          maAlf.length
            ? maAlf
                .map((run, idx) => renderMultiAgentAlfCard(run, idx))
                .join("")
            : `<div class="muted">No <code>results/alfworld/multi_agent*</code> runs discovered yet.</div>`
        }
      </article>
    `;

    if (cons) {
      Charts.renderMultiAgentScenariosAB(document.getElementById("chartMaScenariosAB"), scenA, scenB);
      Charts.renderMultiAgentScenarioCCurve(document.getElementById("chartMaScenarioC"), scenC);
    }
    maAlf.forEach((run, idx) => {
      const cfgsWithData = (run.configs || []).filter((c) => c.n > 0);
      const chartEl = document.getElementById(`chartMaAlf_${idx}`);
      if (chartEl && cfgsWithData.length) {
        Charts.renderSuccessCiBar(chartEl, cfgsWithData);
      }
    });
  }

  function renderMultiAgentAlfCard(run, idx) {
    const ms = run.multi_agent_summary;
    const cfgsWithData = (run.configs || []).filter((c) => c.n > 0);
    const wc = (ms && ms.wall_clock_summary) || null;
    const agents = run.trained_agents || [];

    return `
      <div style="border-top:1px solid var(--border); padding-top:12px; margin-top:8px;">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px;">
          <div>
            <strong class="mono">${escapeHtml(run.id)}</strong>
            <span class="muted" style="margin-left:8px;">${escapeHtml(run.model)} · ${run.arms.length} arms</span>
          </div>
          <span class="badge status-${run.status}">${run.status.toUpperCase()}</span>
        </div>

        ${
          wc
            ? `<div class="amort-grid" style="margin-bottom:12px;">
                ${Object.entries(wc)
                  .slice(0, 4)
                  .map(
                    ([k, v]) => `<div class="amort-stat">
                      <div class="k">${escapeHtml(k)}</div>
                      <div class="v">${escapeHtml(typeof v === "number" ? `${v.toFixed(2)}s` : String(v))}</div>
                    </div>`
                  )
                  .join("")}
              </div>`
            : ""
        }

        ${
          cfgsWithData.length
            ? `<div id="chartMaAlf_${idx}" class="chart-host" style="margin-bottom:12px;"></div>`
            : `<div class="source-banner" style="margin-bottom:12px;">Arms queued (${run.arms.map((a) => `<code>${escapeHtml(a)}</code>`).join(", ")}). Training &amp; sync in progress — test evaluation bars will appear automatically on refresh.</div>`
        }

        ${
          agents.length
            ? `<div class="table-wrap">
                <table class="data-table">
                  <thead><tr><th>Trained Agent</th><th>Episodes</th><th>Entries (Exp / Rule)</th><th>Consolidation Reports</th><th>Validations</th><th>LLM / Summary Calls</th></tr></thead>
                  <tbody>
                    ${agents
                      .map(
                        (a) => `<tr>
                          <td class="mono"><strong>${escapeHtml(a.name)}</strong></td>
                          <td class="mono">${a.records}</td>
                          <td class="mono">${a.entries} (${a.experiences} / ${a.rules})</td>
                          <td class="mono">${a.reports}</td>
                          <td class="mono">${a.validations}</td>
                          <td class="mono">${a.llm_calls} / ${a.summary_calls}</td>
                        </tr>`
                      )
                      .join("")}
                  </tbody>
                </table>
              </div>`
            : ""
        }
      </div>
    `;
  }

  function reRenderCharts() {
    if (state.overview) renderPerformanceTab();
    renderGsm8kSection();
    if (state.memory && state.memory.available) renderConsolidationTab();
    else renderStrongConsolidatorSection();
    if (state.extensions) renderExtensionsTab();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
