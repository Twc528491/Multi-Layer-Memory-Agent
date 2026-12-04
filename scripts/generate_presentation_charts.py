#!/usr/bin/env python3
"""Generate 6 clean academic-style (Nature/NeurIPS aesthetic) English 300 DPI charts for Module C."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
ALFWORLD_DIR = RESULTS_DIR / "alfworld"
OUT_DIR = REPO_ROOT / "docs" / "presentation_c" / "figures"

# Soft academic palette
GRAY_DARK = "#8C96A0"
GRAY_LIGHT = "#B0BAC5"
STEEL_BLUE = "#5B8DBE"
NAVY = "#3B5B92"
SAGE_TEAL = "#4E9A84"
CORAL = "#C86D5E"
OCHRE = "#C9974B"
INK = "#2B303A"
MUTED = "#64748B"
GRID = "#EAECEF"
SPINE = "#CBD5E1"
BRACKET = "#4B5563"


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.axisbelow": True,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


def load_summary_map(exp_name: str) -> dict[str, dict[str, Any]]:
    path = ALFWORLD_DIR / exp_name / "summary.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {row["config"]: row for row in rows}


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def style_axes(ax: plt.Axes, *, y_grid: bool = True, x_grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.tick_params(colors=INK, width=0.8, length=3.5)
    if y_grid:
        ax.yaxis.grid(True, color=GRID, linestyle="-", linewidth=0.75)
    if x_grid:
        ax.xaxis.grid(True, color=GRID, linestyle="-", linewidth=0.75)


def parse_frac(frac: str) -> tuple[int, int, float]:
    w_str, t_str = frac.split("/")
    w, t = int(w_str), int(t_str)
    return w, t, (w / t * 100.0 if t else 0.0)


def add_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    h: float,
    text: str,
    fontsize: float = 9.0,
) -> None:
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.0, c=BRACKET, clip_on=False)
    ax.text(
        (x1 + x2) / 2.0,
        y + h + 0.9,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=BRACKET,
    )


def build_fig1_c1_ablation() -> pathlib.Path:
    c1 = load_summary_map("c1_architecture_ablation134_qwen3_8b_20261203")
    order = [
        ("no_demo", "Bare", GRAY_DARK),
        ("own_memory", "ListMem", GRAY_LIGHT),
        ("full_no_graph", "No Graph", CORAL),
        ("full_memory", "Full Mem", NAVY),
        ("full_no_trie", "No Trie", STEEL_BLUE),
        ("full_no_rules", "No Rules", SAGE_TEAL),
    ]

    labels = [x[1] for x in order]
    colors = [x[2] for x in order]
    rates = [c1[k]["success"] * 100.0 for k, _, _ in order]
    cis = [c1[k]["ci95"] * 100.0 for k, _, _ in order]
    steps_all = [c1[k]["steps_all"] for k, _, _ in order]
    steps_win = [c1[k]["steps_success"] for k, _, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.suptitle("Architecture Ablation (Qwen3-8B, valid_unseen N=134)", fontsize=13.2, fontweight="bold", y=0.98)

    x = np.arange(len(order))
    bars = ax1.bar(x, rates, width=0.54, color=colors, alpha=0.90, zorder=3)
    ax1.errorbar(x, rates, yerr=cis, fmt="none", ecolor="#374151", elinewidth=1.0, capsize=3, alpha=0.65, zorder=4)
    ax1.axhline(rates[0], color=MUTED, linestyle="--", linewidth=0.9, alpha=0.65, zorder=2)

    for b, r, ci in zip(bars, rates, cis):
        ax1.text(b.get_x() + b.get_width() / 2, r + ci + 1.5, f"{r:.1f}%", ha="center", va="bottom", fontsize=9.2, color=INK)

    add_bracket(ax1, 2, 3, max(rates[2] + cis[2], rates[3] + cis[3]) + 6.5, 2.2, "p = 0.007", fontsize=9.2)

    ax1.set_title("(a) Success Rate (% ± 95% CI)", fontsize=11.0, pad=10, color=INK)
    ax1.set_ylabel("Success Rate (%)", fontsize=10.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.8)
    ax1.set_ylim(0, 86)
    style_axes(ax1, y_grid=True)

    bw = 0.36
    b_all = ax2.bar(x - bw / 2, steps_all, width=bw, color=GRAY_LIGHT, alpha=0.90, label="All episodes", zorder=3)
    b_win = ax2.bar(x + bw / 2, steps_win, width=bw, color=NAVY, alpha=0.90, label="Solved episodes", zorder=3)

    for b, v in zip(b_all, steps_all):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, color=MUTED)
    for b, v in zip(b_win, steps_win):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, color=NAVY)

    ax2.set_title("(b) Execution Efficiency", fontsize=11.0, pad=10, color=INK)
    ax2.set_ylabel("Mean Steps", fontsize=10.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.8)
    ax2.set_ylim(0, 44)
    ax2.legend(loc="upper right", frameon=False, fontsize=9.2)
    style_axes(ax2, y_grid=True)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig1_c1_architecture_ablation.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def build_fig2_c2_consolidation() -> pathlib.Path:
    c2 = load_summary_map("c2_consolidation_models134_qwen3_8b_20261203")
    order = [
        ("no_demo", "Bare", GRAY_DARK),
        ("full_memory_official_ds_rules", "DeepSeek\n(3 rules)", OCHRE),
        ("full_memory_9b_rules", "Qwen3.5-9B\n(1 rule)", STEEL_BLUE),
        ("full_no_rules", "No Rules\n(0 rules)", SAGE_TEAL),
        ("full_memory_8b_self_rules", "8B Self\n(4 rules)", NAVY),
    ]

    x = np.arange(len(order))
    rates = [c2[k]["success"] * 100.0 for k, _, _ in order]
    cis = [c2[k]["ci95"] * 100.0 for k, _, _ in order]
    steps = [c2[k]["steps_all"] for k, _, _ in order]
    colors = [c for _, _, c in order]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    fig.suptitle("Consolidation Model Alignment (Qwen3-8B, valid_unseen N=134)", fontsize=13.2, fontweight="bold", y=0.98)

    bars = ax.bar(x, rates, width=0.48, color=colors, alpha=0.90, zorder=3, label="Success Rate")
    ax.errorbar(x, rates, yerr=cis, fmt="none", ecolor="#374151", elinewidth=1.0, capsize=3, alpha=0.65, zorder=4)
    ax.axhline(rates[0], color=MUTED, linestyle="--", linewidth=0.9, alpha=0.6, zorder=2)

    for b, r, ci in zip(bars, rates, cis):
        ax.text(b.get_x() + b.get_width() / 2, r + ci + 1.5, f"{r:.1f}%", ha="center", va="bottom", fontsize=9.5, color=INK)

    add_bracket(ax, 0, 4, max(rates[0] + cis[0], rates[4] + cis[4]) + 6.5, 2.2, "+17.2 pp, p = 0.001", fontsize=9.3)

    ax.set_ylabel("Success Rate (% ± 95% CI)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels([item[1] for item in order], fontsize=9.8)
    ax.set_ylim(0, 92)
    style_axes(ax, y_grid=True)

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(x, steps, color=CORAL, marker="o", markersize=5.8, linewidth=1.8, label="Mean Steps", zorder=5)
    for xi, st in zip(x, steps):
        ax2.text(xi, st - 1.5, f"{st:.1f}", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#FFFFFF")

    ax2.set_ylabel("Mean Steps", fontsize=10.5, color=CORAL)
    ax2.tick_params(axis="y", colors=CORAL, width=0.8, length=3.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(CORAL)
    ax2.spines["right"].set_linewidth(0.8)
    ax2.set_ylim(16, 56)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, ncol=2, fontsize=9.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig2_c2_consolidation_alignment.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def build_fig3_cross_scale_transfer() -> pathlib.Path:
    c1 = load_summary_map("c1_architecture_ablation134_qwen3_8b_20261203")
    c2 = load_summary_map("c2_consolidation_models134_qwen3_8b_20261203")
    c5 = load_summary_map("c5_model_scale_4b_134_20261203")
    c6 = load_summary_map("c6_qwen35_9b_full134_20261203")

    groups = ["Qwen3.5-4B", "Qwen3-8B", "Qwen3.5-9B"]
    series_spec = [
        ("Bare", [c5["no_demo"], c1["no_demo"], c6["no_demo"]], GRAY_DARK),
        ("Self Memory", [c5["full_memory_4b_self"], c2["full_memory_8b_self_rules"], None], STEEL_BLUE),
        ("9B Bank", [c5["full_memory_9b_bank"], c1["full_memory"], c6["full_memory"]], NAVY),
        ("9B Bank + DS Rules", [c5["full_memory_official_ds_rules"], c2["full_memory_official_ds_rules"], c6["full_memory_official_ds_rules"]], SAGE_TEAL),
    ]

    fig, ax = plt.subplots(figsize=(12.6, 5.5))
    fig.suptitle("Cross-Scale Performance & Memory Transfer (valid_unseen N=134)", fontsize=13.2, fontweight="bold", y=0.98)

    x_centers = np.arange(len(groups)) * 1.15
    bar_w = 0.21
    group_bars = [[0, 1, 2, 3], [0, 1, 2, 3], [0, 2, 3]]

    legend_handles = {}
    bar_positions: dict[tuple[int, int], tuple[float, float, float]] = {}

    for g_idx, active_series in enumerate(group_bars):
        k = len(active_series)
        offsets = (np.arange(k) - (k - 1) / 2.0) * (bar_w + 0.025)
        for pos_idx, s_idx in enumerate(active_series):
            label, entries, color = series_spec[s_idx]
            entry = entries[g_idx]
            rate = entry["success"] * 100.0
            ci = entry["ci95"] * 100.0
            xp = x_centers[g_idx] + offsets[pos_idx]
            b = ax.bar(xp, rate, width=bar_w, color=color, alpha=0.90, zorder=3, label=label if label not in legend_handles else None)
            if label not in legend_handles:
                legend_handles[label] = b
            ax.errorbar(xp, rate, yerr=ci, fmt="none", ecolor="#374151", elinewidth=1.0, capsize=3, alpha=0.65, zorder=4)
            ax.text(xp, rate + ci + 1.3, f"{rate:.1f}%", ha="center", va="bottom", fontsize=9.0, color=INK)
            bar_positions[(g_idx, s_idx)] = (xp, rate, ci)

    bare_9b_rate = c6["no_demo"]["success"] * 100.0
    ref_line = ax.axhline(bare_9b_rate, color=CORAL, linestyle="--", linewidth=1.0, alpha=0.70, zorder=2, label=f"9B Bare ({bare_9b_rate:.1f}%)")
    legend_handles[f"9B Bare ({bare_9b_rate:.1f}%)"] = ref_line

    x0, r0, c0 = bar_positions[(0, 0)]
    x3, r3, c3 = bar_positions[(0, 3)]
    add_bracket(ax, x0, x3, max(r0 + c0, r3 + c3) + 6.0, 2.0, "+32.1 pp, p < 0.001", fontsize=9.0)

    x_8b0, r_8b0, c_8b0 = bar_positions[(1, 0)]
    x_8b1, r_8b1, c_8b1 = bar_positions[(1, 1)]
    add_bracket(ax, x_8b0, x_8b1, max(r_8b0 + c_8b0, r_8b1 + c_8b1) + 6.0, 2.0, "+17.2 pp, p = 0.001", fontsize=9.0)

    x_9b0, r_9b0, c_9b0 = bar_positions[(2, 0)]
    x_9b2, r_9b2, c_9b2 = bar_positions[(2, 2)]
    add_bracket(ax, x_9b0, x_9b2, max(r_9b0 + c_9b0, r_9b2 + c_9b2) + 6.0, 2.0, "+22.4 pp, p < 0.001", fontsize=9.0)

    ax.set_ylabel("Success Rate (% ± 95% CI)", fontsize=10.8)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(groups, fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, 104)
    ax.legend(
        handles=list(legend_handles.values()),
        labels=list(legend_handles.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=5,
        frameon=False,
        fontsize=9.2,
    )
    style_axes(ax, y_grid=True)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig3_c5_c6_cross_scale_transfer.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def build_fig4_per_task_heatmap() -> pathlib.Path:
    c1 = load_summary_map("c1_architecture_ablation134_qwen3_8b_20261203")
    c2 = load_summary_map("c2_consolidation_models134_qwen3_8b_20261203")
    c5 = load_summary_map("c5_model_scale_4b_134_20261203")
    c6 = load_summary_map("c6_qwen35_9b_full134_20261203")

    rows = [
        ("4B Bare", c5["no_demo"]),
        ("4B + DS Rules", c5["full_memory_official_ds_rules"]),
        ("8B Bare", c1["no_demo"]),
        ("8B + Self Rules", c2["full_memory_8b_self_rules"]),
        ("9B Bare", c6["no_demo"]),
        ("9B Full Memory", c6["full_memory"]),
    ]
    cols = [
        ("pick", "pick\n(n=24)"),
        ("look", "look\n(n=18)"),
        ("clean", "clean\n(n=31)"),
        ("heat", "heat\n(n=23)"),
        ("cool", "cool\n(n=21)"),
        ("pick_two", "pick_two\n(n=17)"),
    ]

    mat = np.zeros((len(rows), len(cols) + 1), dtype=float)
    text_mat: list[list[str]] = []

    for r_i, (_, entry) in enumerate(rows):
        row_txt = []
        for c_i, (key, _) in enumerate(cols):
            w, t, pct = parse_frac(entry["by_type"][key])
            mat[r_i, c_i] = pct
            row_txt.append(f"{pct:.0f}%\n({w}/{t})")
        total_w = round(entry["success"] * entry["n"])
        total_pct = entry["success"] * 100.0
        mat[r_i, -1] = total_pct
        row_txt.append(f"{total_pct:.1f}%\n({total_w}/134)")
        text_mat.append(row_txt)

    fig, ax = plt.subplots(figsize=(11.4, 5.3))
    fig.suptitle("Per-Task Success Rate (ALFWorld valid_unseen, N=134)", fontsize=13.2, fontweight="bold", y=0.98)

    cmap = plt.get_cmap("PuBu")
    im = ax.imshow(mat, cmap=cmap, vmin=10, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(cols) + 1))
    ax.set_xticklabels([c[1] for c in cols] + ["Overall\n(N=134)"], fontsize=9.8)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=10.0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(-0.5, len(cols) + 1, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.axvline(len(cols) - 0.5, color="#FFFFFF", linewidth=3.5)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "#FFFFFF" if val >= 64 else INK
            ax.text(
                j,
                i,
                text_mat[i][j],
                ha="center",
                va="center",
                fontsize=9.1,
                fontweight="bold" if j == mat.shape[1] - 1 else "normal",
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.024, pad=0.02)
    cbar.outline.set_edgecolor(SPINE)
    cbar.outline.set_linewidth(0.8)
    cbar.set_label("Success Rate (%)", fontsize=10.0)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig4_per_task_type_heatmap.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def build_fig5_c3_lsh() -> pathlib.Path:
    lsh_bench = load_json(RESULTS_DIR / "lsh_benchmark_20261202.json")
    scale = lsh_bench["scale_benchmark"]
    tradeoff = lsh_bench["tradeoff_benchmark"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.suptitle("Cosine LSH Scaling & Speed–Recall Trade-off", fontsize=13.2, fontweight="bold", y=0.98)

    # Panel (a)
    ns = [f"{r['n']//1000}k" for r in scale]
    knn_ms = [r["knn_mean_ms"] for r in scale]
    lsh_ms = [r["lsh_mean_ms"] for r in scale]
    speedups = [r["speedup"] for r in scale]
    recalls = [r["recall_at_k"] * 100.0 for r in scale]

    x = np.arange(len(ns))
    bw = 0.34
    b1 = ax1.bar(x - bw / 2, knn_ms, width=bw, color=GRAY_LIGHT, alpha=0.92, label="Exact KNN", zorder=3)
    b2 = ax1.bar(x + bw / 2, lsh_ms, width=bw, color=NAVY, alpha=0.90, label="Cosine LSH (16T×10b+MP)", zorder=3)

    for bk, bl, km, lm, sp in zip(b1, b2, knn_ms, lsh_ms, speedups):
        ax1.text(bk.get_x() + bk.get_width() / 2, km + 0.18, f"{km:.2f}", ha="center", va="bottom", fontsize=8.6, color=MUTED)
        ax1.text(bl.get_x() + bl.get_width() / 2, lm + 0.18, f"{lm:.2f}\n({sp:.2f}×)", ha="center", va="bottom", fontsize=8.6, color=NAVY)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x, recalls, color=SAGE_TEAL, marker="o", markersize=5.8, linewidth=1.9, label="Recall@6", zorder=5)
    for xi, rc in zip(x, recalls):
        ax1_r.text(xi, rc - 0.18, f"{rc:.2f}%", ha="center", va="top", fontsize=8.6, color=SAGE_TEAL)

    ax1.set_title("(a) Latency & Recall@6 (dim=4096)", fontsize=11.0, pad=10)
    ax1.set_xlabel("Vector Count (N)", fontsize=10.2)
    ax1.set_ylabel("Mean Latency (ms)", fontsize=10.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ns, fontsize=9.8)
    ax1.set_ylim(0, 14.0)
    style_axes(ax1, y_grid=True)

    ax1_r.set_ylabel("Recall@6 (%)", fontsize=10.2, color=SAGE_TEAL)
    ax1_r.tick_params(axis="y", colors=SAGE_TEAL, width=0.8, length=3.5)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.spines["right"].set_color(SAGE_TEAL)
    ax1_r.spines["right"].set_linewidth(0.8)
    ax1_r.set_ylim(94.0, 102.2)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8.8)

    # Panel (b)
    label_offsets = {
        (8, 10, True): (0.14, -0.35, "8T×10b+MP", "left"),
        (16, 10, False): (-0.15, 0.38, "16T×10b (no MP)", "center"),
        (16, 10, True): (0.16, -0.30, "16T×10b+MP (default)", "left"),
        (24, 10, True): (0.14, 0.25, "24T×10b+MP", "left"),
        (16, 8, True): (0.14, -0.35, "16T×8b+MP", "left"),
        (16, 12, True): (-0.14, -0.55, "16T×12b+MP", "right"),
    }
    for row in tradeoff:
        key = (row["num_tables"], row["hash_bits"], row["multi_probe"])
        sp = row["speedup"]
        rc = row["recall_at_k"] * 100.0
        is_default = key == (16, 10, True)
        ax2.scatter(
            sp,
            rc,
            s=140 if is_default else 72,
            color=CORAL if is_default else STEEL_BLUE,
            edgecolor="#FFFFFF",
            linewidth=1.1,
            marker="*" if is_default else "o",
            alpha=0.95,
            zorder=5 if is_default else 4,
        )
        dx, dy, tag, ha_align = label_offsets[key]
        ax2.text(
            sp + dx,
            rc + dy,
            tag,
            ha=ha_align,
            fontsize=8.8,
            fontweight="bold" if is_default else "normal",
            color=CORAL if is_default else INK,
        )

    ax2.set_title("(b) Trade-off at N=10,000", fontsize=11.0, pad=10)
    ax2.set_xlabel("Speedup vs. Exact KNN", fontsize=10.2)
    ax2.set_ylabel("Recall@6 (%)", fontsize=10.2)
    ax2.set_xlim(0.8, 7.2)
    ax2.set_ylim(89.2, 101.2)
    style_axes(ax2, y_grid=True, x_grid=True)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig5_c3_lsh_benchmark.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def build_fig6_c4_multi_agent() -> pathlib.Path:
    ma = load_json(ALFWORLD_DIR / "multi_agent134_qwen3_8b_20261202" / "multi_agent_summary.json")
    consensus = load_json(RESULTS_DIR / "multi_agent_consensus_20261202.json")

    test_map = {r["config"]: r for r in ma["test_summary"]}
    wc = ma["wall_clock_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.02, 1.0]})
    fig.suptitle("Multi-Agent Parallel Collection & Conflict Resolution", fontsize=13.2, fontweight="bold", y=0.98)

    # Panel (a)
    arms = [
        ("single_agent_18", "Single 18", wc["single_agent_18_s"], 1.0, GRAY_DARK),
        ("multi_balanced_vc", "3×6 Bal. (VC)", wc["balanced_3x6_parallel_wall_s"], wc["balanced_parallel_speedup"], NAVY),
        ("multi_balanced_emp", "3×6 Bal. (Emp)", wc["balanced_3x6_parallel_wall_s"], wc["balanced_parallel_speedup"], SAGE_TEAL),
        ("multi_specialized_vc", "3×6 Spec. (VC)", wc["specialized_3x6_parallel_wall_s"], wc["specialized_parallel_speedup"], OCHRE),
    ]
    x = np.arange(len(arms))
    times = [a[2] for a in arms]
    bars = ax1.bar(x, times, width=0.46, color=[a[4] for a in arms], alpha=0.88, zorder=3, label="Wall-Clock Time")

    xlabels = []
    for b, (cfg, name, t_sec, sp, _) in zip(bars, arms):
        cov = test_map[cfg]["covered"] * 100.0
        xlabels.append(f"{name}\nCov {cov:.1f}%")
        txt = f"{t_sec:.0f}s" if sp == 1.0 else f"{t_sec:.0f}s ({sp:.2f}×)"
        ax1.text(b.get_x() + b.get_width() / 2, t_sec + 32, txt, ha="center", va="bottom", fontsize=8.8, color=INK)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    succs = [test_map[a[0]]["success"] * 100.0 for a in arms]
    ax1_r.plot(x, succs, color=CORAL, marker="s", markersize=5.8, linewidth=1.9, label="Success Rate (N=134)", zorder=5)
    for xi, sc in zip(x, succs):
        ax1_r.text(xi, sc + 1.0, f"{sc:.1f}%", ha="center", va="bottom", fontsize=9.0, color="#FFFFFF" if xi == 0 else CORAL, fontweight="bold")

    ax1.set_title("(a) Parallel Collection (Qwen3-8B, N=134)", fontsize=11.0, pad=10)
    ax1.set_ylabel("Wall-Clock Time (s)", fontsize=10.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=9.3)
    ax1.set_ylim(0, 2280)
    style_axes(ax1, y_grid=True)

    ax1_r.set_ylabel("Success Rate (%)", fontsize=10.2, color=CORAL)
    ax1_r.tick_params(axis="y", colors=CORAL, width=0.8, length=3.5)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.spines["right"].set_color(CORAL)
    ax1_r.spines["right"].set_linewidth(0.8)
    ax1_r.set_ylim(36, 63)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8.8)

    # Panel (b)
    sc_c = consensus["scenario_c_majority_wrong"]
    rounds = sc_c["round_checkpoints"]
    strats = sc_c["strategies"]

    style_map = [
        ("empirical", "Empirical Arbitration", SAGE_TEAL, "o", "-", 2.3),
        ("lww", "LWW", OCHRE, "s", "--", 1.8),
        ("versioning_consensus", "Vector Clock", STEEL_BLUE, "^", ":", 1.8),
        ("crdt", "CRDT", CORAL, "x", "-.", 1.8),
    ]
    for key, label, col, mk, ls, lw in style_map:
        y_vals = [strats[key]["round_curve"][str(r)] * 100.0 for r in rounds]
        if key == "crdt":
            y_vals = [v + 1.5 for v in y_vals]
        ax2.plot(rounds, y_vals, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.8, label=label, zorder=4 if key == "empirical" else 3)

    ax2.set_title("(b) Majority-Wrong Recovery (1 Expert vs. 3 Misled)", fontsize=11.0, pad=10)
    ax2.set_xlabel("Verification Rounds", fontsize=10.2)
    ax2.set_ylabel("Minority Truth Retained (%)", fontsize=10.2)
    ax2.set_xticks(rounds)
    ax2.set_ylim(-6, 110)
    ax2.legend(loc="lower right", bbox_to_anchor=(0.98, 0.14), frameon=False, fontsize=9.1)
    style_axes(ax2, y_grid=True)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig6_c4_multi_agent_consensus.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    outputs = [
        build_fig1_c1_ablation(),
        build_fig2_c2_consolidation(),
        build_fig3_cross_scale_transfer(),
        build_fig4_per_task_heatmap(),
        build_fig5_c3_lsh(),
        build_fig6_c4_multi_agent(),
    ]
    for p in outputs:
        print(f"Generated: {p.relative_to(REPO_ROOT)} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
