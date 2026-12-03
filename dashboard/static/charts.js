/* Reusable SVG Charting Engine for Memory Agent Observatory */

window.Charts = (() => {
  const SVG_NS = "http://www.w3.org/2000/svg";

  const PALETTE = [
    "#52525b", // no_demo / baseline
    "#06b6d4", // own_memory
    "#f59e0b", // full_no_graph
    "#a855f7", // full_no_trie
    "#10b981", // full_memory
    "#818cf8",
    "#f43f5e",
  ];

  const CONFIG_COLORS = {
    no_demo: "#52525b",
    own_memory: "#06b6d4",
    full_no_graph: "#f59e0b",
    full_no_trie: "#a855f7",
    full_memory: "#10b981",
  };

  function colorForConfig(cfg, idx = 0) {
    return CONFIG_COLORS[cfg] || PALETTE[idx % PALETTE.length];
  }

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = String(text);
    return node;
  }

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function attachTooltip(target, htmlBuilder) {
    const tip = document.getElementById("globalTooltip");
    if (!tip) return;
    target.addEventListener("mouseenter", (ev) => {
      tip.innerHTML = htmlBuilder();
      tip.classList.remove("hidden");
      moveTip(ev);
    });
    target.addEventListener("mousemove", moveTip);
    target.addEventListener("mouseleave", () => tip.classList.add("hidden"));

    function moveTip(ev) {
      const pad = 12;
      let left = ev.clientX + pad;
      let top = ev.clientY + pad;
      if (left + 260 > window.innerWidth) left = ev.clientX - 260;
      if (top + 140 > window.innerHeight) top = ev.clientY - 120;
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    }
  }

  function createSvg(container, width, height) {
    container.innerHTML = "";
    const svg = el("svg", {
      viewBox: `0 0 ${width} ${height}`,
      preserveAspectRatio: "xMidYMid meet",
    });
    container.appendChild(svg);
    return svg;
  }

  function drawGridY(svg, pad, plotW, plotH, maxVal, ticks = 5, fmt = (v) => String(v)) {
    const borderCol = cssVar("--border", "#26344f");
    const mutedCol = cssVar("--text-muted", "#93a4c3");
    for (let i = 0; i <= ticks; i++) {
      const ratio = i / ticks;
      const y = pad.top + plotH - ratio * plotH;
      const val = ratio * maxVal;
      svg.appendChild(
        el("line", {
          x1: pad.left,
          y1: y,
          x2: pad.left + plotW,
          y2: y,
          stroke: borderCol,
          "stroke-dasharray": i === 0 ? "" : "3,3",
          "stroke-width": 1,
        })
      );
      svg.appendChild(
        el(
          "text",
          {
            x: pad.left - 8,
            y: y + 4,
            "text-anchor": "end",
            fill: mutedCol,
            "font-size": 11,
          },
          fmt(val)
        )
      );
    }
  }

  function needsRotatedX(labels, plotW) {
    if (!labels || !labels.length) return false;
    const slotW = plotW / labels.length;
    const maxLen = Math.max(...labels.map((s) => String(s || "").length));
    return labels.length >= 6 || maxLen * 6.5 > slotW - 8;
  }

  function drawCategoryXLabels(svg, items, { pad, plotW, plotH, textCol, mutedCol, rotated }) {
    const slotW = plotW / Math.max(1, items.length);
    items.forEach((item, idx) => {
      const cx = pad.left + slotW * idx + slotW / 2;
      if (rotated) {
        const yBase = pad.top + plotH + 14;
        const txt = item.sub ? `${item.label} (${item.sub})` : item.label;
        svg.appendChild(
          el(
            "text",
            {
              x: cx + 4,
              y: yBase,
              "text-anchor": "end",
              fill: textCol,
              "font-size": 10.5,
              "font-weight": 500,
              transform: `rotate(-32, ${cx + 4}, ${yBase})`,
            },
            txt
          )
        );
      } else {
        svg.appendChild(
          el(
            "text",
            {
              x: cx,
              y: pad.top + plotH + 18,
              "text-anchor": "middle",
              fill: textCol,
              "font-size": 11,
              "font-weight": 600,
            },
            item.label
          )
        );
        if (item.sub) {
          svg.appendChild(
            el(
              "text",
              {
                x: cx,
                y: pad.top + plotH + 33,
                "text-anchor": "middle",
                fill: mutedCol,
                "font-size": 10,
              },
              item.sub
            )
          );
        }
      }
    });
  }

  function drawWrappedLegend(svg, items, startX, startY, maxX, mutedCol, isLine = false) {
    let lx = startX;
    let ly = startY;
    items.forEach((item) => {
      const label = String(item.label || "");
      const approxW = [...label].reduce((a, ch) => a + (/[\u4e00-\u9fff]/.test(ch) ? 11 : 6.4), 0) + 28;
      if (lx + approxW > maxX && lx > startX) {
        lx = startX;
        ly += 16;
      }
      if (isLine) {
        svg.appendChild(el("line", { x1: lx, y1: ly + 5, x2: lx + 14, y2: ly + 5, stroke: item.color, "stroke-width": 2.4, "stroke-dasharray": item.dash || "" }));
      } else {
        svg.appendChild(el("rect", { x: lx, y: ly, width: 10, height: 10, rx: 2, fill: item.color }));
      }
      svg.appendChild(el("text", { x: lx + 16, y: ly + 9, fill: mutedCol, "font-size": 10.5 }, label));
      lx += approxW;
    });
    return ly + 16;
  }

  function tr(key, fallback) {
    return window.I18N ? window.I18N.t(key) : fallback;
  }

  /* 1. Success Rate with 95% CI Error Bars */
  function renderSuccessCiBar(container, configs) {
    if (!configs || !configs.length) {
      container.innerHTML = `<div class="muted">No test episode data available yet.</div>`;
      return;
    }
    const labels = configs.map((c) => c.config);
    const rotated = needsRotatedX(labels, 500);
    const W = 580;
    const pad = { top: 24, right: 20, bottom: rotated ? 118 : 48, left: rotated ? 72 : 54 };
    const plotH = 193;
    const H = pad.top + plotH + pad.bottom;
    const plotW = W - pad.left - pad.right;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#e6edf8");
    const mutedCol = cssVar("--text-muted", "#93a4c3");

    drawGridY(svg, pad, plotW, plotH, 100, 5, (v) => `${Math.round(v)}%`);

    const slotW = plotW / configs.length;
    const barW = Math.min(54, slotW * 0.56);
    const valFontSize = configs.length >= 7 ? 9.5 : 11.5;

    configs.forEach((c, idx) => {
      const pct = (c.success || 0) * 100;
      const ci = (c.ci95 || 0) * 100;
      const lo = Math.max(0, pct - ci);
      const hi = Math.min(100, pct + ci);

      const cx = pad.left + slotW * idx + slotW / 2;
      const x = cx - barW / 2;
      const y = pad.top + plotH - (pct / 100) * plotH;
      const h = (pct / 100) * plotH;
      const col = colorForConfig(c.config, idx);

      const bar = el("rect", {
        x,
        y,
        width: barW,
        height: Math.max(2, h),
        rx: 5,
        fill: col,
        opacity: 0.9,
      });
      attachTooltip(bar, () => `
        <strong>${c.config}</strong><br/>
        Success: <b>${pct.toFixed(1)}%</b> ± ${ci.toFixed(1)}% (${c.n_success}/${c.n})<br/>
        Steps (all): ${c.steps_all} · Tokens: ${(c.total_tokens || 0).toLocaleString()}
      `);
      svg.appendChild(bar);

      const yHi = pad.top + plotH - (hi / 100) * plotH;
      const yLo = pad.top + plotH - (lo / 100) * plotH;
      svg.appendChild(el("line", { x1: cx, y1: yHi, x2: cx, y2: yLo, stroke: textCol, "stroke-width": 1.6 }));
      svg.appendChild(el("line", { x1: cx - 5, y1: yHi, x2: cx + 5, y2: yHi, stroke: textCol, "stroke-width": 1.6 }));
      svg.appendChild(el("line", { x1: cx - 5, y1: yLo, x2: cx + 5, y2: yLo, stroke: textCol, "stroke-width": 1.6 }));

      svg.appendChild(
        el(
          "text",
          {
            x: cx,
            y: Math.max(14, yHi - 6),
            "text-anchor": "middle",
            fill: textCol,
            "font-size": valFontSize,
            "font-weight": 700,
          },
          `${pct.toFixed(1)}%`
        )
      );
    });

    drawCategoryXLabels(
      svg,
      configs.map((c) => ({
        label: c.config,
        sub: `${c.n}${c.target_n && c.n < c.target_n ? `/${c.target_n}` : ""}`,
      })),
      { pad, plotW, plotH, textCol, mutedCol, rotated }
    );
  }

  /* 2. Efficiency Chart (steps | tokens | rates) */
  function renderEfficiencyChart(container, configs, mode = "steps") {
    if (!configs || !configs.length) {
      container.innerHTML = `<div class="muted">No data available.</div>`;
      return;
    }
    const labels = configs.map((c) => c.config);
    const rotated = needsRotatedX(labels, 500);
    const W = 580;
    const pad = { top: 28, right: 20, bottom: rotated ? 116 : 44, left: rotated ? 72 : 56 };
    const plotH = 193;
    const H = pad.top + plotH + pad.bottom;
    const plotW = W - pad.left - pad.right;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#e6edf8");
    const mutedCol = cssVar("--text-muted", "#93a4c3");

    const slotW = plotW / configs.length;

    if (mode === "tokens") {
      const vals = configs.map((c) => (c.total_tokens || 0) / 1000);
      const maxVal = Math.max(10, Math.ceil(Math.max(...vals) * 1.18 / 50) * 50);
      drawGridY(svg, pad, plotW, plotH, maxVal, 5, (v) => `${Math.round(v)}k`);
      const barW = Math.min(50, slotW * 0.54);
      configs.forEach((c, idx) => {
        const val = vals[idx];
        const cx = pad.left + slotW * idx + slotW / 2;
        const h = (val / maxVal) * plotH;
        const y = pad.top + plotH - h;
        const rect = el("rect", {
          x: cx - barW / 2,
          y,
          width: barW,
          height: Math.max(2, h),
          rx: 5,
          fill: colorForConfig(c.config, idx),
        });
        attachTooltip(rect, () => `
          <strong>${c.config}</strong><br/>
          Total Test Tokens: <b>${(c.total_tokens || 0).toLocaleString()}</b><br/>
          Avg / Episode: ${Math.round(c.avg_tokens || 0).toLocaleString()}
        `);
        svg.appendChild(rect);
        svg.appendChild(el("text", { x: cx, y: y - 6, "text-anchor": "middle", fill: textCol, "font-size": configs.length >= 7 ? 9.5 : 11, "font-weight": 700 }, `${val.toFixed(0)}k`));
      });
      drawCategoryXLabels(svg, configs.map((c) => ({ label: c.config })), { pad, plotW, plotH, textCol, mutedCol, rotated });
      return;
    }

    const isZh = window.I18N && window.I18N.getLang() === "zh";
    const series =
      mode === "steps"
        ? [
            { key: "steps_all", label: isZh ? "平均步数 (全部)" : "Steps (All)", color: "#6366f1" },
            { key: "steps_success", label: isZh ? "平均步数 (成功)" : "Steps (Success)", color: "#10b981" },
          ]
        : [
            { key: "invalid_rate", label: isZh ? "无效动作率 (%)" : "Invalid Rate (%)", color: "#f43f5e", scale: 100 },
            { key: "repeat_rate", label: isZh ? "重复动作率 (%)" : "Repeat Rate (%)", color: "#f59e0b", scale: 100 },
          ];

    const allVals = configs.flatMap((c) => series.map((s) => (c[s.key] || 0) * (s.scale || 1)));
    const maxVal = Math.max(10, Math.ceil((Math.max(...allVals, 1) * 1.2) / 5) * 5);
    drawGridY(svg, pad, plotW, plotH, maxVal, 5, (v) => (mode === "rates" ? `${v.toFixed(0)}%` : `${v.toFixed(0)}`));

    drawWrappedLegend(svg, series, pad.left, 6, W - pad.right, mutedCol, false);

    const subBarW = Math.min(24, Math.max(10, slotW * 0.28));
    configs.forEach((c, idx) => {
      const cx = pad.left + slotW * idx + slotW / 2;
      series.forEach((s, si) => {
        const val = (c[s.key] || 0) * (s.scale || 1);
        const h = (val / maxVal) * plotH;
        const x = cx + (si === 0 ? -subBarW - 2 : 2);
        const y = pad.top + plotH - h;
        const rect = el("rect", { x, y, width: subBarW, height: Math.max(2, h), rx: 4, fill: s.color });
        attachTooltip(rect, () => `<strong>${c.config}</strong><br/>${s.label}: <b>${val.toFixed(1)}${mode === "rates" ? "%" : ""}</b>`);
        svg.appendChild(rect);
        if (subBarW >= 15) {
          svg.appendChild(el("text", { x: x + subBarW / 2, y: y - 4, "text-anchor": "middle", fill: textCol, "font-size": subBarW < 19 ? 8.5 : 10, "font-weight": 600 }, val.toFixed(1)));
        }
      });
    });
    drawCategoryXLabels(svg, configs.map((c) => ({ label: c.config })), { pad, plotW, plotH, textCol, mutedCol, rotated });
  }

  /* 3. Failure Attribution 100% Stacked Bar */
  function renderFailureStacked(container, configs) {
    if (!configs || !configs.length) {
      container.innerHTML = `<div class="muted">No data available.</div>`;
      return;
    }
    const modeColors = {
      success: "#10b981",
      wrong_procedure: "#f59e0b",
      target_not_found: "#f43f5e",
      found_not_taken: "#06b6d4",
      invalid_actions: "#a855f7",
      invalid_loop: "#ec4899",
      unknown: "#64748b",
    };
    const allModes = Array.from(new Set(configs.flatMap((c) => Object.keys(c.failures || {}))));
    allModes.sort((a, b) => (a === "success" ? -1 : b === "success" ? 1 : a.localeCompare(b)));

    const labels = configs.map((c) => c.config);
    const rotated = needsRotatedX(labels, 500);
    const W = 580;
    const pad = { top: 44, right: 20, bottom: rotated ? 116 : 42, left: rotated ? 72 : 48 };
    const plotH = 191;
    const H = pad.top + plotH + pad.bottom;
    const plotW = W - pad.left - pad.right;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#e6edf8");
    const mutedCol = cssVar("--text-muted", "#93a4c3");

    drawGridY(svg, pad, plotW, plotH, 100, 4, (v) => `${Math.round(v)}%`);

    drawWrappedLegend(
      svg,
      allModes.map((m) => ({ label: m, color: modeColors[m] || "#6366f1" })),
      pad.left,
      6,
      W - pad.right,
      mutedCol,
      false
    );

    const slotW = plotW / configs.length;
    const barW = Math.min(54, slotW * 0.56);

    configs.forEach((c) => {
      const counts = c.failures || {};
      const total = Object.values(counts).reduce((a, b) => a + b, 0) || c.n || 1;
      const cx = pad.left + slotW * configs.indexOf(c) + slotW / 2;
      let accY = pad.top + plotH;

      allModes.forEach((m) => {
        const cnt = counts[m] || 0;
        if (!cnt) return;
        const pct = (cnt / total) * 100;
        const h = (pct / 100) * plotH;
        const y = accY - h;
        accY = y;
        const rect = el("rect", {
          x: cx - barW / 2,
          y,
          width: barW,
          height: h,
          fill: modeColors[m] || "#6366f1",
          stroke: cssVar("--bg-card", "#151e30"),
          "stroke-width": 1,
        });
        attachTooltip(rect, () => `<strong>${c.config}</strong><br/>${m}: <b>${cnt}/${total}</b> (${pct.toFixed(1)}%)`);
        svg.appendChild(rect);
        if (h > 16) {
          svg.appendChild(
            el("text", { x: cx, y: y + h / 2 + 4, "text-anchor": "middle", fill: "#fff", "font-size": 10.5, "font-weight": 700 }, `${cnt}`)
          );
        }
      });
    });

    drawCategoryXLabels(svg, configs.map((c) => ({ label: c.config })), { pad, plotW, plotH, textCol, mutedCol, rotated });
  }

  /* 4. ALFWorld Stream Learning Curve */
  function renderStreamCurve(container, curve, consolidateEvery = 6) {
    if (!curve || !curve.length) {
      container.innerHTML = `<div class="muted">No training stream episodes recorded for this configuration.</div>`;
      return;
    }
    const W = 580, H = 250;
    const pad = { top: 28, right: 20, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#e6edf8");
    const mutedCol = cssVar("--text-muted", "#93a4c3");

    drawGridY(svg, pad, plotW, plotH, 100, 4, (v) => `${Math.round(v)}%`);

    const n = curve.length;
    const xOf = (i) => pad.left + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
    const yOf = (rate) => pad.top + plotH - rate * plotH;

    // Consolidation markers
    if (consolidateEvery && consolidateEvery > 0) {
      for (let k = consolidateEvery; k <= n; k += consolidateEvery) {
        const mx = xOf(k - 1);
        svg.appendChild(el("line", { x1: mx, y1: pad.top, x2: mx, y2: pad.top + plotH, stroke: "#f59e0b", "stroke-dasharray": "4,3", opacity: 0.7 }));
        svg.appendChild(el("text", { x: mx, y: pad.top + 11, "text-anchor": "middle", fill: "#f59e0b", "font-size": 10, "font-weight": 700 }, `C@${k}`));
      }
    }

    const isZh = window.I18N && window.I18N.getLang() === "zh";
    drawWrappedLegend(
      svg,
      [
        { label: isZh ? "累计成功率" : "Cumulative Rate", color: "#06b6d4" },
        { label: isZh ? "近5局滑动率" : "Rolling-5 Rate", color: "#10b981", dash: "4,2" },
      ],
      pad.left,
      5,
      W - pad.right,
      mutedCol,
      true
    );

    const cumPath = curve.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.cum_success_rate).toFixed(1)}`).join(" ");
    const rollPath = curve.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.rolling_success_rate).toFixed(1)}`).join(" ");

    svg.appendChild(el("path", { d: cumPath, fill: "none", stroke: "#06b6d4", "stroke-width": 2.4 }));
    svg.appendChild(el("path", { d: rollPath, fill: "none", stroke: "#10b981", "stroke-width": 2, "stroke-dasharray": "5,3" }));

    curve.forEach((p, i) => {
      const cx = xOf(i);
      const cy = yOf(p.cum_success_rate);
      const dot = el("circle", {
        cx,
        cy,
        r: 4.5,
        fill: p.success ? "#10b981" : "#f43f5e",
        stroke: cssVar("--bg-card", "#151e30"),
        "stroke-width": 1.5,
      });
      attachTooltip(dot, () => `
        <strong>Stream Ep #${p.episode}</strong> (${p.task_type})<br/>
        Outcome: <b>${p.success ? "Success" : "Failed"}</b> · ${p.steps} steps<br/>
        Cumulative: ${(p.cum_success_rate * 100).toFixed(1)}% · Rolling-5: ${(p.rolling_success_rate * 100).toFixed(1)}%
      `);
      svg.appendChild(dot);

      if (n <= 20 || i % 3 === 0 || i === n - 1) {
        svg.appendChild(el("text", { x: cx, y: pad.top + plotH + 18, "text-anchor": "middle", fill: mutedCol, "font-size": 10 }, p.episode));
      }
    });
    svg.appendChild(el("text", { x: pad.left + plotW / 2, y: H - 4, "text-anchor": "middle", fill: textCol, "font-size": 11 }, "Stream Episode"));
  }

  /* 5. GSM8K Multi-Series Learning Curves */
  function renderGsm8kCurve(container, runs, selectedIds) {
    const activeRuns = (runs || []).filter((r) => selectedIds.has(r.id));
    if (!activeRuns.length) {
      container.innerHTML = `<div class="muted">Select at least one GSM8K run above.</div>`;
      return;
    }
    const W = 580, H = 250;
    const pad = { top: 28, right: 24, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const svg = createSvg(container, W, H);
    const mutedCol = cssVar("--text-muted", "#93a4c3");

    drawGridY(svg, pad, plotW, plotH, 100, 5, (v) => `${Math.round(v)}%`);

    const maxCkpt = Math.max(30, ...activeRuns.flatMap((r) => r.curve.map((p) => p.checkpoint)));
    const xOf = (ckpt) => pad.left + (ckpt / maxCkpt) * plotW;
    const yOf = (acc) => pad.top + plotH - acc * plotH;

    // X ticks
    const ckpts = Array.from(new Set(activeRuns.flatMap((r) => r.curve.map((p) => p.checkpoint)))).sort((a, b) => a - b);
    ckpts.forEach((ck) => {
      svg.appendChild(el("text", { x: xOf(ck), y: pad.top + plotH + 18, "text-anchor": "middle", fill: mutedCol, "font-size": 11 }, `Ckpt ${ck}`));
    });

    activeRuns.forEach((run, idx) => {
      const col = PALETTE[(idx + 1) % PALETTE.length];
      const pts = [...run.curve].sort((a, b) => a.checkpoint - b.checkpoint);
      if (pts.length > 1) {
        // CI shaded band
        const upper = pts.map((p) => `${xOf(p.checkpoint).toFixed(1)},${yOf(Math.min(1, p.accuracy + p.ci95)).toFixed(1)}`);
        const lower = [...pts].reverse().map((p) => `${xOf(p.checkpoint).toFixed(1)},${yOf(Math.max(0, p.accuracy - p.ci95)).toFixed(1)}`);
        svg.appendChild(el("polygon", { points: upper.concat(lower).join(" "), fill: col, opacity: 0.14 }));

        const path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.checkpoint).toFixed(1)},${yOf(p.accuracy).toFixed(1)}`).join(" ");
        svg.appendChild(el("path", { d: path, fill: "none", stroke: col, "stroke-width": 2.4 }));
      }
      pts.forEach((p) => {
        const cx = xOf(p.checkpoint);
        const cy = yOf(p.accuracy);
        const dot = el("circle", { cx, cy, r: 5, fill: col, stroke: cssVar("--bg-card", "#151e30"), "stroke-width": 1.6 });
        attachTooltip(dot, () => `
          <strong>${run.id}</strong> (${p.config})<br/>
          Checkpoint ${p.checkpoint} · Accuracy: <b>${(p.accuracy * 100).toFixed(1)}%</b> ± ${(p.ci95 * 100).toFixed(1)}% (n=${p.n})
          ${p.avg_tokens ? `<br/>Avg Tokens: ${Math.round(p.avg_tokens)}` : ""}
        `);
        svg.appendChild(dot);
        svg.appendChild(
          el("text", { x: cx, y: cy - 9, "text-anchor": "middle", fill: col, "font-size": 10.5, "font-weight": 700 }, `${(p.accuracy * 100).toFixed(0)}%`)
        );
      });
    });
  }

  /* 6. Consolidation Dynamics Funnel & Event Chart */
  function renderConsolidationFunnel(container, reports) {
    if (!reports || !reports.length) {
      container.innerHTML = `<div class="muted">No consolidation rounds recorded in this checkpoint.</div>`;
      return;
    }
    const W = 580, H = 240;
    const pad = { top: 32, right: 20, bottom: 40, left: 46 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#e6edf8");
    const mutedCol = cssVar("--text-muted", "#93a4c3");

    const maxCount = Math.max(
      10,
      ...reports.map((r) => Math.max(r.before || 0, r.after || 0, (r.rejected_rules || 0) + (r.new_rules || 0) + (r.merged || 0) + (r.pruned || 0)))
    );
    drawGridY(svg, pad, plotW, plotH, maxCount, 4, (v) => String(Math.round(v)));

    const isZh = window.I18N && window.I18N.getLang() === "zh";
    const series = [
      { key: "after", label: isZh ? "总条目数" : "Total Entries", color: "#6366f1" },
      { key: "merged", label: isZh ? "合并去重" : "Merged", color: "#06b6d4" },
      { key: "new_rules", label: isZh ? "采纳规则" : "Accepted Rules", color: "#10b981" },
      { key: "rejected_rules", label: isZh ? "拦截规则" : "Rejected Rules", color: "#f43f5e" },
      { key: "pruned", label: isZh ? "剪枝淘汰" : "Pruned", color: "#f59e0b" },
    ];

    drawWrappedLegend(svg, series, pad.left, 4, W - pad.right, mutedCol, false);

    const slotW = plotW / reports.length;
    const barW = Math.min(20, (slotW * 0.72) / series.length);

    reports.forEach((r, idx) => {
      const cx = pad.left + slotW * idx + slotW / 2;
      const startX = cx - (series.length * (barW + 2)) / 2;
      series.forEach((s, si) => {
        const val = r[s.key] || 0;
        const h = (val / maxCount) * plotH;
        const x = startX + si * (barW + 2);
        const y = pad.top + plotH - h;
        const rect = el("rect", { x, y, width: barW, height: Math.max(val > 0 ? 3 : 1, h), rx: 3, fill: s.color, opacity: val > 0 ? 0.92 : 0.25 });
        attachTooltip(rect, () => `<strong>Iteration ${r.iteration}</strong><br/>${s.label}: <b>${val}</b> (before=${r.before}, after=${r.after})`);
        svg.appendChild(rect);
        if (val > 0) {
          svg.appendChild(el("text", { x: x + barW / 2, y: y - 4, "text-anchor": "middle", fill: textCol, "font-size": 10, "font-weight": 700 }, val));
        }
      });
      svg.appendChild(el("text", { x: cx, y: pad.top + plotH + 18, "text-anchor": "middle", fill: textCol, "font-size": 11, "font-weight": 600 }, `Iter ${r.iteration}`));
    });
  }

  /* 7. Entry Importance Horizontal Distribution */
  function renderImportanceBars(container, entries, options = {}) {
    if (!entries || !entries.length) {
      container.innerHTML = `<div class="muted">No memory entries found.</div>`;
      return;
    }
    const { simulatePrune = false, keepRatio = 0.8, pruneMin = 30 } = options;
    const sorted = [...entries].sort((a, b) => b.importance - a.importance);

    // Determine which experiences would be pruned under simulated threshold
    const expEntries = sorted.filter((e) => e.kind === "experience");
    const keepTarget = Math.floor(expEntries.length * keepRatio);
    const pruneActive = simulatePrune || expEntries.length >= pruneMin;
    const prunedIds = new Set();
    if (pruneActive && expEntries.length > keepTarget) {
      const candidates = [...expEntries].reverse().filter((e) => !e.protected_reason);
      const toRemove = expEntries.length - keepTarget;
      candidates.slice(0, toRemove).forEach((e) => prunedIds.add(e.id_str));
    }

    const rowH = 22;
    const W = 560;
    const pad = { top: 12, right: 56, bottom: 16, left: 170 };
    const H = pad.top + pad.bottom + sorted.length * rowH;
    const plotW = W - pad.left - pad.right;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#e6edf8");
    const mutedCol = cssVar("--text-muted", "#93a4c3");

    const maxImp = Math.max(0.1, ...sorted.map((e) => e.importance || 0));

    sorted.forEach((e, idx) => {
      const y = pad.top + idx * rowH;
      const isPruned = prunedIds.has(e.id_str);
      const isRule = e.kind === "rule";
      const isSuccess = (e.outcome || 0) > 0;
      const barCol = isPruned ? "#64748b" : isRule ? "#f59e0b" : isSuccess ? "#10b981" : "#f43f5e";

      const labelTxt = isRule
        ? `Rule #${e.id_str} (${e.major_category})`
        : `#${e.id_str} ${e.task_type || e.major_category}`;
      svg.appendChild(
        el(
          "text",
          {
            x: pad.left - 8,
            y: y + 14,
            "text-anchor": "end",
            fill: isPruned ? mutedCol : textCol,
            "font-size": 10.5,
            "text-decoration": isPruned ? "line-through" : "none",
          },
          labelTxt.slice(0, 24)
        )
      );

      const bw = Math.max(4, ((e.importance || 0) / maxImp) * plotW);
      const rect = el("rect", {
        x: pad.left,
        y: y + 3,
        width: bw,
        height: 14,
        rx: 3,
        fill: barCol,
        opacity: isPruned ? 0.38 : 0.9,
      });
      const b = e.importance_breakdown || {};
      attachTooltip(rect, () => `
        <strong>${isRule ? "Rule" : "Experience"} #${e.id_str}</strong> (${e.task_type})<br/>
        Importance: <b>${e.importance.toFixed(4)}</b><br/>
        relevance=${b.relevance} · outcome_term=${b.outcome_term} · access_factor=${b.access_factor}<br/>
        ${e.protected_reason ? `Protected: <b>${e.protected_reason}</b>` : isPruned ? "<b>Would be pruned</b>" : "Retained"}
      `);
      svg.appendChild(rect);

      const tag = e.protected_reason ? " ★" : isPruned ? " ✂" : "";
      svg.appendChild(
        el("text", { x: pad.left + bw + 6, y: y + 14, fill: mutedCol, "font-size": 10.5, "font-family": "monospace" }, `${e.importance.toFixed(3)}${tag}`)
      );
    });
  }

  /* 8. Paired Rule Validation Step Chart */
  function renderValidationPairedBars(container, tasks) {
    if (!tasks || !tasks.length) return;
    const rowH = 34;
    const W = 440;
    const pad = { top: 18, right: 44, bottom: 10, left: 130 };
    const H = pad.top + pad.bottom + tasks.length * rowH;
    const plotW = W - pad.left - pad.right;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#e6edf8");
    const mutedCol = cssVar("--text-muted", "#93a4c3");

    const maxSteps = Math.max(10, ...tasks.flatMap((t) => [t.without_rule.steps, t.with_rule.steps]));

    svg.appendChild(el("rect", { x: pad.left, y: 2, width: 9, height: 9, rx: 2, fill: "#64748b" }));
    svg.appendChild(el("text", { x: pad.left + 13, y: 10, fill: mutedCol, "font-size": 10 }, "without_rule"));
    svg.appendChild(el("rect", { x: pad.left + 95, y: 2, width: 9, height: 9, rx: 2, fill: "#10b981" }));
    svg.appendChild(el("text", { x: pad.left + 108, y: 10, fill: mutedCol, "font-size": 10 }, "with_rule (or rose if fail)"));

    tasks.forEach((t, idx) => {
      const y = pad.top + idx * rowH;
      const short = (t.short_name || t.task_id).replace(/^pick_[^-]+-/, "").slice(0, 19);
      svg.appendChild(el("text", { x: pad.left - 8, y: y + 18, "text-anchor": "end", fill: textCol, "font-size": 10.5 }, short));

      const w1 = Math.max(3, (t.without_rule.steps / maxSteps) * plotW);
      const w2 = Math.max(3, (t.with_rule.steps / maxSteps) * plotW);
      const woCol = t.without_rule.success ? "#64748b" : "#94a3b8";
      const wiCol = t.with_rule.success ? "#10b981" : "#f43f5e";

      svg.appendChild(el("rect", { x: pad.left, y: y + 4, width: w1, height: 10, rx: 3, fill: woCol, opacity: 0.75 }));
      svg.appendChild(el("text", { x: pad.left + w1 + 5, y: y + 13, fill: mutedCol, "font-size": 10 }, `${t.without_rule.steps}${t.without_rule.success ? "✓" : "✗"}`));

      svg.appendChild(el("rect", { x: pad.left, y: y + 16, width: w2, height: 10, rx: 3, fill: wiCol }));
      svg.appendChild(el("text", { x: pad.left + w2 + 5, y: y + 25, fill: wiCol, "font-size": 10, "font-weight": 700 }, `${t.with_rule.steps}${t.with_rule.success ? "✓" : "✗"}`));
    });
  }

  /* 9. 4-Stage Cost-Benefit Proportional & Bar Breakdown */
  function renderStageCostBreakdown(container, stageCosts, mode = "tokens") {
    const stages = (stageCosts && stageCosts.stages) || [];
    const total = mode === "tokens" ? stageCosts.total_tokens : stageCosts.total_ms;
    if (!stages.length || !total) {
      container.innerHTML = `<div class="muted">No 4-stage telemetry available for this run.</div>`;
      return;
    }
    const stageCols = {
      train: "#818cf8",
      consolidate_summarize: "#06b6d4",
      consolidate_validate: "#f59e0b",
      test: "#10b981",
    };
    const fmtVal = (v) =>
      mode === "tokens"
        ? v >= 1e6
          ? `${(v / 1e6).toFixed(2)}M`
          : v >= 1e3
          ? `${(v / 1e3).toFixed(0)}k`
          : String(v)
        : v >= 60000
        ? `${(v / 60000).toFixed(1)}m`
        : `${(v / 1000).toFixed(1)}s`;

    const W = 560, H = 205;
    const pad = { top: 20, right: 20, bottom: 16, left: 168 };
    const plotW = W - pad.left - pad.right;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#f3f4f6");
    const mutedCol = cssVar("--text-muted", "#9ca3af");

    const stageLabelMap = {
      train: tr("stage_train", "Train (Stream)"),
      consolidate_summarize: tr("stage_summarize", "Consolidate: Summarize"),
      consolidate_validate: tr("stage_validate", "Consolidate: Validate Gate"),
      test: tr("stage_test", "Test (Eval)"),
    };
    const isZh = window.I18N && window.I18N.getLang() === "zh";

    // Top 100% stacked proportional bar
    let accX = pad.left;
    const barY = 14, barH = 22;
    stages.forEach((st) => {
      const label = stageLabelMap[st.key] || st.label;
      const val = mode === "tokens" ? st.tokens : st.ms;
      const w = (val / total) * plotW;
      if (w <= 0) return;
      const seg = el("rect", {
        x: accX,
        y: barY,
        width: Math.max(2, w - 1),
        height: barH,
        rx: 3,
        fill: stageCols[st.key] || "#64748b",
      });
      const pct = ((val / total) * 100).toFixed(1);
      attachTooltip(seg, () => `<strong>${label}</strong><br/>${fmtVal(val)} (${pct}%)<br/>${st.extra || ""}`);
      svg.appendChild(seg);
      if (w > 34) {
        svg.appendChild(
          el("text", { x: accX + w / 2, y: barY + 15, "text-anchor": "middle", fill: "#000", "font-size": 10.5, "font-weight": 700 }, `${pct}%`)
        );
      }
      accX += w;
    });
    svg.appendChild(el("text", { x: pad.left - 10, y: barY + 15, "text-anchor": "end", fill: mutedCol, "font-size": 11 }, isZh ? "占比 (100%)" : "Share (100%)"));

    // Per-stage horizontal bars
    const maxVal = Math.max(1, ...stages.map((s) => (mode === "tokens" ? s.tokens : s.ms)));
    stages.forEach((st, idx) => {
      const label = stageLabelMap[st.key] || st.label;
      const y = 58 + idx * 34;
      const val = mode === "tokens" ? st.tokens : st.ms;
      const pct = ((val / total) * 100).toFixed(1);
      const col = stageCols[st.key] || "#64748b";
      svg.appendChild(el("text", { x: pad.left - 10, y: y + 14, "text-anchor": "end", fill: textCol, "font-size": 11.5, "font-weight": 600 }, label));

      const bw = Math.max(3, (val / maxVal) * (plotW - 95));
      const rect = el("rect", { x: pad.left, y: y + 2, width: bw, height: 16, rx: 4, fill: col, opacity: 0.9 });
      attachTooltip(rect, () => `<strong>${label}</strong><br/>${mode === "tokens" ? "Tokens" : (isZh ? "耗时" : "Time")}: <b>${fmtVal(val)}</b> (${pct}%)<br/>${st.extra || ""}`);
      svg.appendChild(rect);
      svg.appendChild(
        el("text", { x: pad.left + bw + 8, y: y + 14, fill: mutedCol, "font-size": 11, "font-family": "monospace" }, `${fmtVal(val)} (${pct}%)`)
      );
    });
  }

  /* 10. Strong vs Weak Consolidator Comparison */
  function renderStrongConsolidatorCompare(container, data) {
    if (!data || !data.baseline || !data.strong_consolidator) {
      container.innerHTML = `<div class="muted">Comparison data unavailable.</div>`;
      return;
    }
    const base = data.baseline.summary || {};
    const strong = data.strong_consolidator.summary || {};
    const isZh = window.I18N && window.I18N.getLang() === "zh";
    const metrics = [
      { label: isZh ? "通过率 (%)" : "Pass Rate (%)", b: (base.pass_rate || 0) * 100, s: (strong.pass_rate || 0) * 100, fmt: (v) => `${v.toFixed(1)}%` },
      { label: isZh ? "采纳规则" : "Accepted Rules", b: base.passed || 0, s: strong.passed || 0, fmt: (v) => String(Math.round(v)) },
      { label: isZh ? "拦截规则" : "Rejected Rules", b: base.rejected || 0, s: strong.rejected || 0, fmt: (v) => String(Math.round(v)) },
      { label: isZh ? "反转→通过" : "Flips → Pass", b: base.task_flips_to_pass || 0, s: strong.task_flips_to_pass || 0, fmt: (v) => String(Math.round(v)) },
      { label: isZh ? "反转→失败" : "Flips → Fail", b: base.task_flips_to_fail || 0, s: strong.task_flips_to_fail || 0, fmt: (v) => String(Math.round(v)) },
    ];
    const W = 540, H = 232;
    const pad = { top: 42, right: 20, bottom: 38, left: 44 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#f3f4f6");
    const mutedCol = cssVar("--text-muted", "#9ca3af");

    drawWrappedLegend(
      svg,
      [
        { label: `${isZh ? "基线" : "Baseline"} (${data.baseline.summarizer_model || "weak"})`, color: "#52525b" },
        { label: `${isZh ? "强模型" : "Strong"} (${data.strong_consolidator.summarizer_model || "strong"})`, color: "#10b981" },
      ],
      pad.left,
      4,
      W - pad.right,
      mutedCol,
      false
    );

    const slotW = plotW / metrics.length;
    const subW = Math.min(22, slotW * 0.28);

    metrics.forEach((m, idx) => {
      const localMax = Math.max(1, m.b, m.s, m.label.includes("%") ? 100 : 5);
      const cx = pad.left + slotW * idx + slotW / 2;
      const hb = (m.b / localMax) * plotH;
      const hs = (m.s / localMax) * plotH;

      const rb = el("rect", { x: cx - subW - 2, y: pad.top + plotH - hb, width: subW, height: Math.max(2, hb), rx: 3, fill: "#52525b" });
      const rs = el("rect", { x: cx + 2, y: pad.top + plotH - hs, width: subW, height: Math.max(2, hs), rx: 3, fill: "#10b981" });
      attachTooltip(rb, () => `<strong>${m.label}</strong><br/>Baseline: <b>${m.fmt(m.b)}</b>`);
      attachTooltip(rs, () => `<strong>${m.label}</strong><br/>Strong: <b>${m.fmt(m.s)}</b>`);
      svg.appendChild(rb);
      svg.appendChild(rs);

      svg.appendChild(el("text", { x: cx - subW / 2 - 2, y: pad.top + plotH - hb - 5, "text-anchor": "middle", fill: mutedCol, "font-size": 10 }, m.fmt(m.b)));
      svg.appendChild(el("text", { x: cx + subW / 2 + 2, y: pad.top + plotH - hs - 5, "text-anchor": "middle", fill: "#10b981", "font-size": 10, "font-weight": 700 }, m.fmt(m.s)));
      svg.appendChild(el("text", { x: cx, y: pad.top + plotH + 18, "text-anchor": "middle", fill: textCol, "font-size": 10.5 }, m.label));
    });
  }

  /* 11. Extra 1: LSH vs KNN Scale Benchmark */
  function renderLshScaleChart(container, rows) {
    if (!rows || !rows.length) {
      container.innerHTML = `<div class="muted">No scale benchmark data.</div>`;
      return;
    }
    const W = 560, H = 260;
    const pad = { top: 34, right: 20, bottom: 42, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#f3f4f6");
    const mutedCol = cssVar("--text-muted", "#9ca3af");

    const maxMs = Math.max(1, Math.ceil(Math.max(...rows.map((r) => Math.max(r.knn_mean_ms, r.lsh_mean_ms))) * 1.18));
    drawGridY(svg, pad, plotW, plotH, maxMs, 5, (v) => `${v.toFixed(0)}ms`);

    svg.appendChild(el("rect", { x: pad.left, y: 6, width: 10, height: 10, rx: 2, fill: "#52525b" }));
    svg.appendChild(el("text", { x: pad.left + 14, y: 15, fill: mutedCol, "font-size": 11 }, "CosineKNN (Brute Force)"));
    svg.appendChild(el("rect", { x: pad.left + 165, y: 6, width: 10, height: 10, rx: 2, fill: "#06b6d4" }));
    svg.appendChild(el("text", { x: pad.left + 179, y: 15, fill: mutedCol, "font-size": 11 }, "CosineLSH (T=16, B=10, MP)"));

    const slotW = plotW / rows.length;
    const barW = Math.min(26, slotW * 0.28);

    rows.forEach((r, idx) => {
      const cx = pad.left + slotW * idx + slotW / 2;
      const hKnn = (r.knn_mean_ms / maxMs) * plotH;
      const hLsh = (r.lsh_mean_ms / maxMs) * plotH;
      const yKnn = pad.top + plotH - hKnn;
      const yLsh = pad.top + plotH - hLsh;

      const rk = el("rect", { x: cx - barW - 2, y: yKnn, width: barW, height: Math.max(2, hKnn), rx: 4, fill: "#52525b" });
      const rl = el("rect", { x: cx + 2, y: yLsh, width: barW, height: Math.max(2, hLsh), rx: 4, fill: "#06b6d4" });
      const tip = () => `
        <strong>N = ${r.n.toLocaleString()}</strong> (dim=${r.dim}, k=${r.k})<br/>
        KNN: <b>${r.knn_mean_ms.toFixed(2)} ms</b> (p95 ${r.knn_p95_ms.toFixed(2)} ms)<br/>
        LSH: <b>${r.lsh_mean_ms.toFixed(2)} ms</b> (p95 ${r.lsh_p95_ms.toFixed(2)} ms)<br/>
        Speedup: <b>${r.speedup}×</b> · Recall@${r.k}: <b>${(r.recall_at_k * 100).toFixed(2)}%</b> · Cand: ${(r.avg_candidate_ratio * 100).toFixed(1)}%
      `;
      attachTooltip(rk, tip);
      attachTooltip(rl, tip);
      svg.appendChild(rk);
      svg.appendChild(rl);

      svg.appendChild(el("text", { x: cx - barW / 2 - 2, y: yKnn - 4, "text-anchor": "middle", fill: mutedCol, "font-size": 10 }, r.knn_mean_ms.toFixed(1)));
      svg.appendChild(el("text", { x: cx + barW / 2 + 2, y: yLsh - 4, "text-anchor": "middle", fill: "#22d3ee", "font-size": 10, "font-weight": 700 }, r.lsh_mean_ms.toFixed(1)));

      svg.appendChild(
        el("text", { x: cx, y: Math.max(26, yKnn - 17), "text-anchor": "middle", fill: "#10b981", "font-size": 10.5, "font-weight": 700 }, `${r.speedup}× · ${(r.recall_at_k * 100).toFixed(1)}%`)
      );
      svg.appendChild(el("text", { x: cx, y: pad.top + plotH + 18, "text-anchor": "middle", fill: textCol, "font-size": 11, "font-weight": 600 }, `N=${r.n >= 1000 ? `${r.n / 1000}k` : r.n}`));
    });
  }

  /* 12. Extra 1: LSH Speedup vs Recall@6 Tradeoff Scatter */
  function renderLshTradeoffScatter(container, rows) {
    if (!rows || !rows.length) {
      container.innerHTML = `<div class="muted">No tradeoff benchmark data.</div>`;
      return;
    }
    const W = 560, H = 260;
    const pad = { top: 28, right: 28, bottom: 42, left: 52 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#f3f4f6");
    const mutedCol = cssVar("--text-muted", "#9ca3af");
    const borderCol = cssVar("--border", "#1f1f26");

    const minRec = 88, maxRec = 101;
    const maxSp = Math.max(7, Math.ceil(Math.max(...rows.map((r) => r.speedup)) + 0.5));
    const xOf = (sp) => pad.left + (sp / maxSp) * plotW;
    const yOf = (recPct) => pad.top + plotH - ((recPct - minRec) / (maxRec - minRec)) * plotH;

    for (let r = 90; r <= 100; r += 2) {
      const y = yOf(r);
      svg.appendChild(el("line", { x1: pad.left, y1: y, x2: pad.left + plotW, y2: y, stroke: borderCol, "stroke-dasharray": "3,3" }));
      svg.appendChild(el("text", { x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: mutedCol, "font-size": 10.5 }, `${r}%`));
    }
    for (let s = 0; s <= maxSp; s += 1) {
      const x = xOf(s);
      svg.appendChild(el("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + plotH, stroke: borderCol, "stroke-dasharray": "3,3" }));
      svg.appendChild(el("text", { x, y: pad.top + plotH + 16, "text-anchor": "middle", fill: mutedCol, "font-size": 10.5 }, `${s}×`));
    }

    svg.appendChild(el("circle", { cx: pad.left + 8, cy: 11, r: 4.5, fill: "#10b981" }));
    svg.appendChild(el("text", { x: pad.left + 17, y: 15, fill: mutedCol, "font-size": 11 }, "multi_probe=true"));
    svg.appendChild(el("circle", { cx: pad.left + 130, cy: 11, r: 4.5, fill: "#f59e0b" }));
    svg.appendChild(el("text", { x: pad.left + 139, y: 15, fill: mutedCol, "font-size": 11 }, "multi_probe=false (size = cand ratio)"));

    rows.forEach((r, idx) => {
      const cx = xOf(r.speedup);
      const cy = yOf(r.recall_at_k * 100);
      const rad = Math.max(5, Math.min(13, 4 + r.avg_candidate_ratio * 45));
      const col = r.multi_probe ? "#10b981" : "#f59e0b";
      const dot = el("circle", { cx, cy, r: rad, fill: col, opacity: 0.85, stroke: textCol, "stroke-width": 1 });
      attachTooltip(dot, () => `
        <strong>T=${r.num_tables}, B=${r.hash_bits}, MP=${r.multi_probe}</strong><br/>
        Speedup: <b>${r.speedup}×</b> (${r.lsh_mean_ms.toFixed(2)} ms vs ${r.knn_mean_ms.toFixed(2)} ms)<br/>
        Recall@6: <b>${(r.recall_at_k * 100).toFixed(2)}%</b> · Cand ratio: ${(r.avg_candidate_ratio * 100).toFixed(2)}%
      `);
      svg.appendChild(dot);
      const tag = `T${r.num_tables} B${r.hash_bits}${r.multi_probe ? "" : " noMP"}`;
      const dyOff = idx % 2 === 0 ? -10 : 12;
      const rightEdge = cx > pad.left + plotW - 80;
      svg.appendChild(
        el(
          "text",
          {
            x: cx + (rightEdge ? -8 : 8),
            y: Math.max(24, Math.min(pad.top + plotH - 4, cy + dyOff)),
            "text-anchor": rightEdge ? "end" : "start",
            fill: textCol,
            "font-size": 10,
          },
          tag
        )
      );
    });
    svg.appendChild(el("text", { x: pad.left + plotW / 2, y: H - 4, "text-anchor": "middle", fill: mutedCol, "font-size": 11 }, tr("lsh_tradeoff_x", "Speedup vs Brute-Force KNN (N=10,000, dim=4096)")));
  }

  /* 13. Extra 2: Multi-Agent Scenarios A & B Comparison */
  function renderMultiAgentScenariosAB(container, scenA, scenB) {
    if (!scenA && !scenB) {
      container.innerHTML = `<div class="muted">No scenario A/B data.</div>`;
      return;
    }
    const groups = [];
    if (scenA) {
      const ns = scenA.no_sharing || {};
      const st = scenA.strategies || {};
      groups.push({
        title: "Scenario A: Coverage",
        bars: [
          { name: "No Sharing", val: (ns.mean_task_type_coverage || 0) * 100, col: "#52525b" },
          { name: "VC / CRDT / Emp", val: ((st.crdt || {}).task_type_coverage || 0) * 100, col: "#10b981" },
        ],
      });
      groups.push({
        title: "Scenario A: Hit Rate",
        bars: [
          { name: "No Sharing", val: (ns.mean_cross_task_hit_rate || 0) * 100, col: "#52525b" },
          { name: "VC / CRDT / Emp", val: ((st.crdt || {}).cross_task_hit_rate || 0) * 100, col: "#06b6d4" },
        ],
      });
    }
    if (scenB) {
      groups.push({
        title: "Scenario B: Anti-Poison (3v1)",
        bars: [
          { name: "LWW", val: ((scenB.lww || {}).poisoning_resistance_rate || 0) * 100, col: "#f43f5e" },
          { name: "VC", val: ((scenB.versioning_consensus || {}).poisoning_resistance_rate || 0) * 100, col: "#818cf8" },
          { name: "CRDT", val: ((scenB.crdt || {}).poisoning_resistance_rate || 0) * 100, col: "#06b6d4" },
          { name: "Emp", val: ((scenB.empirical || {}).poisoning_resistance_rate || 0) * 100, col: "#10b981" },
        ],
      });
    }

    const W = 560, H = 250;
    const pad = { top: 26, right: 20, bottom: 52, left: 46 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const svg = createSvg(container, W, H);
    const textCol = cssVar("--text", "#f3f4f6");
    const mutedCol = cssVar("--text-muted", "#9ca3af");

    drawGridY(svg, pad, plotW, plotH, 100, 5, (v) => `${Math.round(v)}%`);

    const slotW = plotW / groups.length;
    groups.forEach((g, gi) => {
      const cx = pad.left + slotW * gi + slotW / 2;
      const bw = Math.min(26, (slotW * 0.66) / g.bars.length);
      const gap = 6;
      const startX = cx - (g.bars.length * (bw + gap)) / 2 + gap / 2;
      g.bars.forEach((b, bi) => {
        const x = startX + bi * (bw + gap);
        const h = (b.val / 100) * plotH;
        const y = pad.top + plotH - h;
        const rect = el("rect", { x, y, width: bw, height: Math.max(2, h), rx: 4, fill: b.col });
        attachTooltip(rect, () => `<strong>${g.title}</strong><br/>${b.name}: <b>${b.val.toFixed(1)}%</b>`);
        svg.appendChild(rect);
        svg.appendChild(el("text", { x: x + bw / 2, y: y - 5, "text-anchor": "middle", fill: textCol, "font-size": 10, "font-weight": 700 }, `${b.val.toFixed(0)}%`));
        svg.appendChild(el("text", { x: x + bw / 2, y: pad.top + plotH + 14, "text-anchor": "middle", fill: mutedCol, "font-size": 9 }, b.name.split(" ")[0]));
      });
      svg.appendChild(el("text", { x: cx, y: pad.top + plotH + 34, "text-anchor": "middle", fill: textCol, "font-size": 11, "font-weight": 600 }, g.title));
    });
  }

  /* 14. Extra 2: Scenario C Majority-Wrong Recovery Curve */
  function renderMultiAgentScenarioCCurve(container, scenC) {
    if (!scenC || !scenC.strategies) {
      container.innerHTML = `<div class="muted">No Scenario C data.</div>`;
      return;
    }
    const isZh = window.I18N && window.I18N.getLang() === "zh";
    const checkpoints = scenC.round_checkpoints || [0, 2, 4, 6, 8, 10, 12];
    const seriesMeta = [
      { key: "empirical", label: isZh ? "实证验证 (Empirical)" : "Empirical Validation", color: "#10b981", dash: "" },
      { key: "lww", label: "LWW", color: "#f59e0b", dash: "5,3" },
      { key: "versioning_consensus", label: isZh ? "版本共识 (VC)" : "Versioning Consensus", color: "#818cf8", dash: "2,3" },
      { key: "crdt", label: "CRDT", color: "#f43f5e", dash: "6,4" },
    ];

    const W = 560, H = 260;
    const pad = { top: 44, right: 24, bottom: 40, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const svg = createSvg(container, W, H);
    const mutedCol = cssVar("--text-muted", "#9ca3af");

    drawGridY(svg, pad, plotW, plotH, 100, 5, (v) => `${Math.round(v)}%`);

    const maxR = Math.max(12, ...checkpoints);
    const xOf = (r) => pad.left + (r / maxR) * plotW;
    const yOf = (rate) => pad.top + plotH - rate * plotH;

    drawWrappedLegend(svg, seriesMeta, pad.left, 4, W - pad.right, mutedCol, true);

    checkpoints.forEach((r) => {
      svg.appendChild(el("text", { x: xOf(r), y: pad.top + plotH + 17, "text-anchor": "middle", fill: mutedCol, "font-size": 10.5 }, `R${r}`));
    });

    seriesMeta.forEach((s) => {
      const st = scenC.strategies[s.key];
      if (!st || !st.round_curve) return;
      const pts = checkpoints.map((r) => ({ r, val: Number(st.round_curve[String(r)] ?? 0) }));
      const path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.r).toFixed(1)},${yOf(p.val).toFixed(1)}`).join(" ");
      svg.appendChild(el("path", { d: path, fill: "none", stroke: s.color, "stroke-width": 2.4, "stroke-dasharray": s.dash }));

      pts.forEach((p) => {
        const dot = el("circle", { cx: xOf(p.r), cy: yOf(p.val), r: 4, fill: s.color, stroke: cssVar("--bg-card", "#0c0c0f"), "stroke-width": 1.4 });
        attachTooltip(dot, () => `<strong>${s.label}</strong><br/>Round ${p.r} · Minority Truth Rate: <b>${(p.val * 100).toFixed(0)}%</b>`);
        svg.appendChild(dot);
      });
    });
    svg.appendChild(el("text", { x: pad.left + plotW / 2, y: H - 4, "text-anchor": "middle", fill: mutedCol, "font-size": 11 }, "Validation Rounds (3 Misled Agents vs 1 Correct Minority)"));
  }

  return {
    colorForConfig,
    renderSuccessCiBar,
    renderEfficiencyChart,
    renderFailureStacked,
    renderStreamCurve,
    renderGsm8kCurve,
    renderConsolidationFunnel,
    renderImportanceBars,
    renderValidationPairedBars,
    renderStageCostBreakdown,
    renderStrongConsolidatorCompare,
    renderLshScaleChart,
    renderLshTradeoffScatter,
    renderMultiAgentScenariosAB,
    renderMultiAgentScenarioCCurve,
  };
})();
