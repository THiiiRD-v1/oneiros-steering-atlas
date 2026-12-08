#!/usr/bin/env python3
"""
Oneiros Loom — Cross-Architecture Residual Anatomy & Steering Scaling Atlas Plotter (v2 Camera-Ready)
=====================================================================================================
Reads scaling_anatomy.jsonl & scaling_runs.jsonl from OneirosLoom/benchmarks/scaling_v2/
and generates:
  - fig1_scaling_law.png / .svg        (3-panel Centered Alpha vs Normalized Push + Invariance Law)
  - fig2_residual_anatomy.png / .svg   (Token-0 Sink Wall + Mean-Pooling Paradox, 0-overlap labels)
  - fig3_causal_ortho_control.png/.svg (Uncapped Topic vs Random-Ortho + 15-vs-3 Inverter Split)
  - fig4_collapse_taxonomy.png / .svg  (Event-Horizon Heatmap + Cross-Topic Transfer Goldilocks Zone)
  - atlas_stats_report.md              (Publication tables, power-law R^2 & curated quotes)
"""

import argparse
import json
import math
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import numpy as np


# =============================================================================
# 1. VISUAL THEME & MACRO-PARADIGM GROUPING (COLORBLIND-SAFE OKABE-ITO PALETTE)
# =============================================================================
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

MACRO_STYLES = {
    "Dense Transformer":     {"color": "#0072B2", "marker": "o", "zorder": 3},
    "Dense (ReLU^2)":        {"color": "#D55E00", "marker": "D", "zorder": 5},
    "MoE / Conv-MoE":        {"color": "#CC79A7", "marker": "s", "zorder": 4},
    "SSM / DeltaNet Hybrid": {"color": "#009E73", "marker": "^", "zorder": 4},
    "Pure SSM (0% Attn)":    {"color": "#E69F00", "marker": "*", "zorder": 6},
}

MODE_ORDER = ["lucid", "semantic_drift", "loop_attractor", "subword_fusion", "symbol_lattice"]
MODE_COLORS = {
    "lucid":          "#E2F3EC",
    "semantic_drift": "#FDE68A",
    "loop_attractor": "#FB7185",
    "subword_fusion": "#A78BFA",
    "symbol_lattice": "#334155",
}
MODE_LABELS = {
    "lucid":          "Lucid (<3x PPL)",
    "semantic_drift": "Semantic Drift (>=3x PPL)",
    "loop_attractor": "Loop Attractor",
    "subword_fusion": "Subword Fusion",
    "symbol_lattice": "Symbol Lattice",
}


def macro_group(family):
    if family == "SSM-Pure":
        return "Pure SSM (0% Attn)"
    if family == "Dense-ReLU2":
        return "Dense (ReLU^2)"
    if family in ("MoE-Pure", "Conv-MoE", "SSM-MoE-Hybrid"):
        return "MoE / Conv-MoE"
    if family in ("SSM-Hybrid", "DeltaNet-Hybrid"):
        return "SSM / DeltaNet Hybrid"
    return "Dense Transformer"


def short_name(model_id):
    name = model_id.split("/")[-1]
    replacements = [
        ("-Instruct-2512-BF16", ""),
        ("-Instruct-2507", ""),
        ("-0125-Instruct", ""),
        ("-1124-7B-Instruct", "-7B"),
        ("-Opus-4.6-Distill-Heretic_Qwen3.5", ""),
        ("-Instruct", ""),
        ("-instruct", ""),
        ("NVIDIA-", ""),
        ("-novision", ""),
        ("Hermes-2-Pro-Mistral-7B", "Hermes-2-Mistral-7B"),
        ("Hermes-3-Llama-3.1-8B", "Hermes-3-Llama-8B"),
    ]
    for old, new in replacements:
        name = name.replace(old, new)
    return name


# =============================================================================
# 2. ZERO-OVERLAP BOUNDING-BOX LABEL REPELLER (PURE NUMPY, LINEAR + LOG AXES)
# =============================================================================
def place_labels_repel(
    ax, xs, ys, labels, colors=None, fontsize=7.6,
    avoid_rects=None, iterations=700, char_w=0.0110, box_h=0.038,
    min_dist=0.025, max_dist=0.45
):
    """
    Repel text bounding boxes in normalized [0,1]x[0,1] axes coordinates (handling
    linear and log axes) and draw thin leader lines when a label shifts off its point.
    """
    if not xs:
        return
    xlog = (ax.get_xscale() == "log")
    ylog = (ax.get_yscale() == "log")
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    def to_norm(x, y):
        nx = (math.log10(x) - math.log10(xlim[0])) / (math.log10(xlim[1]) - math.log10(xlim[0])) if xlog else (x - xlim[0]) / (xlim[1] - xlim[0])
        ny = (math.log10(y) - math.log10(ylim[0])) / (math.log10(ylim[1]) - math.log10(ylim[0])) if ylog else (y - ylim[0]) / (ylim[1] - ylim[0])
        return nx, ny

    def from_norm(nx, ny):
        x = 10 ** (math.log10(xlim[0]) + nx * (math.log10(xlim[1]) - math.log10(xlim[0]))) if xlog else xlim[0] + nx * (xlim[1] - xlim[0])
        y = 10 ** (math.log10(ylim[0]) + ny * (math.log10(ylim[1]) - math.log10(ylim[0]))) if ylog else ylim[0] + ny * (ylim[1] - ylim[0])
        return x, y

    n = len(xs)
    anchors = np.array([to_norm(x, y) for x, y in zip(xs, ys)], dtype=float)
    widths = np.array([max(0.058, len(lbl) * char_w) for lbl in labels], dtype=float)
    heights = np.full(n, box_h, dtype=float)

    # Alternating up/down fan along sorted x so dense horizontal bands separate cleanly
    order = np.lexsort((anchors[:, 1], anchors[:, 0]))
    pos = anchors.copy()
    for rank, i in enumerate(order):
        side = 1.0 if (rank % 2 == 0) else -1.0
        tier = (rank // 2) % 4
        pos[i, 0] += 0.018 * ((rank % 3) - 1)
        pos[i, 1] += side * (0.045 + 0.036 * tier)

    avoid_rects = avoid_rects or []

    for it in range(iterations):
        forces = np.zeros_like(pos)

        # 1. Label-label AABB repulsion
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                req_x = 0.5 * (widths[i] + widths[j]) + 0.012
                req_y = 0.5 * (heights[i] + heights[j]) + 0.010
                ov_x = req_x - abs(dx)
                ov_y = req_y - abs(dy)
                if ov_x > 0 and ov_y > 0:
                    if ov_y <= ov_x * 1.4:
                        sgn = 1.0 if dy >= 0 else -1.0
                        if abs(dy) < 1e-6:
                            sgn = 1.0 if (i % 2 == 0) else -1.0
                        forces[i, 1] += sgn * ov_y * 0.78
                        forces[j, 1] -= sgn * ov_y * 0.78
                        sx = 1.0 if dx >= 0 else -1.0
                        forces[i, 0] += sx * ov_x * 0.14
                        forces[j, 0] -= sx * ov_x * 0.14
                    else:
                        sgn = 1.0 if dx >= 0 else -1.0
                        if abs(dx) < 1e-6:
                            sgn = 1.0 if (i % 2 == 0) else -1.0
                        forces[i, 0] += sgn * ov_x * 0.78
                        forces[j, 0] -= sgn * ov_x * 0.78

        # 2. Keep clear of scatter markers
        for i in range(n):
            for j in range(n):
                dx = pos[i, 0] - anchors[j, 0]
                dy = pos[i, 1] - anchors[j, 1]
                req_x = 0.5 * widths[i] + 0.016
                req_y = 0.5 * heights[i] + 0.016
                ov_x = req_x - abs(dx)
                ov_y = req_y - abs(dy)
                if ov_x > 0 and ov_y > 0:
                    if ov_y <= ov_x:
                        sgn = 1.0 if dy >= 0 else -1.0
                        forces[i, 1] += sgn * ov_y * 0.55
                    else:
                        sgn = 1.0 if dx >= 0 else -1.0
                        forces[i, 0] += sgn * ov_x * 0.55

        # 3. Avoid legend / stats-box exclusion rects
        for rx0, ry0, rx1, ry1 in avoid_rects:
            rcx, rcy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
            rw, rh = (rx1 - rx0), (ry1 - ry0)
            for i in range(n):
                dx = pos[i, 0] - rcx
                dy = pos[i, 1] - rcy
                ov_x = 0.5 * (widths[i] + rw) + 0.012 - abs(dx)
                ov_y = 0.5 * (heights[i] + rh) + 0.012 - abs(dy)
                if ov_x > 0 and ov_y > 0:
                    if ov_y <= ov_x:
                        forces[i, 1] += (1.0 if dy >= 0 else -1.0) * ov_y * 0.85
                    else:
                        forces[i, 0] += (1.0 if dx >= 0 else -1.0) * ov_x * 0.85

        # 4. Gentle tether spring (first 70% of iters so final pass settles cleanly)
        if it < int(iterations * 0.70):
            diff = anchors - pos
            dist = np.linalg.norm(diff, axis=1, keepdims=True)
            forces += np.where(dist > min_dist, diff * 0.03, 0.0)

        step = 0.36 * (1.0 - 0.55 * (it / iterations))
        pos += forces * step

        for i in range(n):
            vec = pos[i] - anchors[i]
            d = np.linalg.norm(vec)
            if d > max_dist:
                pos[i] = anchors[i] + vec * (max_dist / d)
            half_w = 0.5 * widths[i] + 0.010
            half_h = 0.5 * heights[i] + 0.012
            pos[i, 0] = np.clip(pos[i, 0], half_w, 1.0 - half_w)
            pos[i, 1] = np.clip(pos[i, 1], half_h, 1.0 - half_h)

    # Render labels + thin leader lines when offset
    for i in range(n):
        tx, ty = from_norm(pos[i, 0], pos[i, 1])
        dist = float(np.linalg.norm(pos[i] - anchors[i]))
        col = colors[i] if colors is not None else "#1E293B"
        arrow_kw = (
            dict(arrowstyle="-", color="#94A3B8", lw=0.7, alpha=0.82, shrinkA=2, shrinkB=4)
            if dist > 0.038 else None
        )
        ax.annotate(
            labels[i],
            xy=(xs[i], ys[i]),
            xytext=(tx, ty),
            fontsize=fontsize,
            color=col,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.78),
            arrowprops=arrow_kw,
            zorder=8,
        )


# =============================================================================
# 3. DATA LOADING & DEDUPLICATION
# =============================================================================
def resolve_input_dir(custom_dir=None):
    if custom_dir and os.path.isdir(custom_dir):
        return custom_dir
    for cand in (
        "/content/drive/MyDrive/OneirosLoom/benchmarks/scaling_v2",
        "./benchmarks/scaling_v2",
        "/content/drive/MyDrive/OneirosLoom/benchmarks/scaling_v1",
        "./benchmarks/scaling_v1",
    ):
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError("Could not locate scaling_v2 (or scaling_v1) benchmark directory.")


def load_data(in_dir):
    anat_path = os.path.join(in_dir, "scaling_anatomy.jsonl")
    runs_path = os.path.join(in_dir, "scaling_runs.jsonl")
    if not os.path.isfile(anat_path) or not os.path.isfile(runs_path):
        raise FileNotFoundError(f"Missing scaling_anatomy.jsonl or scaling_runs.jsonl in {in_dir}")

    anatomy = {}
    with open(anat_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                a = json.loads(line)
                anatomy[a["model_id"]] = a

    dedup_runs = {}
    with open(runs_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                key = (r["model_id"], r["prompt_id"], r["sweep_mode"], r.get("target_push"), r.get("applied_alpha"))
                dedup_runs[key] = r

    runs = list(dedup_runs.values())
    by_model = defaultdict(list)
    for r in runs:
        by_model[r["model_id"]].append(r)

    return anatomy, runs, by_model


# =============================================================================
# 4. CRITICAL THRESHOLD INTERPOLATION & STATS
# =============================================================================
def safe_pos(val):
    return val is not None and isinstance(val, (int, float)) and math.isfinite(val) and val > 0


def compute_model_thresholds(anatomy, by_model, ppl_thresh=3.0):
    stats = {}
    for mid, a in anatomy.items():
        norm_recs = [r for r in by_model.get(mid, []) if r["sweep_mode"] == "norm_push"]
        crit_pushes, crit_alphas, prompt_levs = [], [], []
        first_loop_pushes = []

        for pid in ("P1_storm", "P2_stoic", "P3_fridge"):
            precs = sorted(
                [r for r in norm_recs if r["prompt_id"] == pid and r.get("target_push") is not None],
                key=lambda x: x["target_push"],
            )
            if not precs:
                continue
            levs = [r["prompt_leverage"] for r in precs if safe_pos(r.get("prompt_leverage"))]
            if levs:
                prompt_levs.append(levs[0])

            hit_p, hit_a = None, None
            prev = None
            for r in precs:
                p = r["observed_push"] if r["target_push"] > 0 else 0.0
                al = r["applied_alpha"]
                pr = r.get("ppl_ratio")
                is_hit = bool((safe_pos(pr) and pr >= ppl_thresh) or (r["target_push"] > 0 and r.get("collapsed")))
                if is_hit and r["target_push"] > 0:
                    if (
                        prev is not None
                        and safe_pos(pr)
                        and safe_pos(prev.get("ppl_ratio"))
                        and prev["ppl_ratio"] < ppl_thresh <= pr
                    ):
                        y0 = math.log(prev["ppl_ratio"])
                        y1 = math.log(pr)
                        yt = math.log(ppl_thresh)
                        frac = (yt - y0) / max(y1 - y0, 1e-8)
                        p0 = prev["observed_push"] if prev["target_push"] > 0 else 0.0
                        hit_p = p0 + frac * (p - p0)
                        hit_a = prev["applied_alpha"] + frac * (al - prev["applied_alpha"])
                    else:
                        hit_p = p
                        hit_a = al
                    break
                prev = r

            if hit_p is not None:
                crit_pushes.append(hit_p)
                crit_alphas.append(hit_a)

            lhit = next((r for r in precs if r.get("intra_tick_loop") and r["target_push"] > 0), None)
            if lhit:
                first_loop_pushes.append(lhit["observed_push"])

        stats[mid] = {
            "short": short_name(mid),
            "macro": macro_group(a["family"]),
            "family": a["family"],
            "paradigm": a["paradigm"],
            "cal_lev": a["cal_leverage_pct"] / 100.0,
            "mean_prompt_lev": float(np.mean(prompt_levs)) if prompt_levs else (a["cal_leverage_pct"] / 100.0),
            "crit_push": float(np.mean(crit_pushes)) if crit_pushes else None,
            "crit_push_std": float(np.std(crit_pushes)) if len(crit_pushes) > 1 else 0.0,
            "crit_alpha": float(np.mean(crit_alphas)) if crit_alphas else None,
            "crit_alpha_std": float(np.std(crit_alphas)) if len(crit_alphas) > 1 else 0.0,
            "n_collapsed_prompts": len(crit_pushes),
            "loop_rate_high": float(np.mean([
                1.0 if r.get("intra_tick_loop") else 0.0
                for r in norm_recs if r.get("target_push") in (1.25, 1.5, 1.8)
            ])) if any(r.get("target_push") in (1.25, 1.5, 1.8) for r in norm_recs) else 0.0,
            "first_loop_push": float(np.mean(first_loop_pushes)) if first_loop_pushes else None,
        }
    return stats


def fit_power_law(stats):
    xs, ys, ps = [], [], []
    for mid, s in stats.items():
        if safe_pos(s["mean_prompt_lev"]) and safe_pos(s["crit_alpha"]) and safe_pos(s["crit_push"]):
            xs.append(s["mean_prompt_lev"])
            ys.append(s["crit_alpha"])
            ps.append(s["crit_push"])
    if len(xs) < 2:
        return None

    lx = np.log10(xs)
    ly = np.log10(ys)
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    cv_alpha = float(np.std(ys) / max(np.mean(ys), 1e-8))
    cv_push = float(np.std(ps) / max(np.mean(ps), 1e-8))
    spread_change_pct = ((cv_push / max(cv_alpha, 1e-8)) - 1.0) * 100.0

    return {
        "n": len(xs),
        "beta": float(slope),
        "coeff": float(10 ** intercept),
        "r2": float(r2),
        "cv_alpha": cv_alpha,
        "cv_push": cv_push,
        "spread_change_pct": spread_change_pct,
        "mean_crit_alpha": float(np.mean(ys)),
        "median_crit_alpha": float(np.median(ys)),
        "mean_crit_push": float(np.mean(ps)),
        "median_crit_push": float(np.median(ps)),
    }


def save_fig(fig, fig_dir, stem):
    png_path = os.path.join(fig_dir, f"{stem}.png")
    svg_path = os.path.join(fig_dir, f"{stem}.svg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {png_path}")
    return png_path


# =============================================================================
# 5. FIGURE 1: CENTERED SEMANTIC-RADIUS INVARIANCE (3-PANEL HEADLINE)
# =============================================================================
def plot_fig1_scaling_law(anatomy, by_model, stats, plaw, fig_dir):
    fig, axes = plt.subplots(1, 3, figsize=(20.2, 6.2))
    ax_raw, ax_norm, ax_law = axes

    # --- Panel A: PPL Ratio vs Centered Alpha ---
    for mid, a in anatomy.items():
        mg = macro_group(a["family"])
        st = MACRO_STYLES[mg]
        recs = [
            r for r in by_model.get(mid, [])
            if r["sweep_mode"] in ("norm_push", "raw_alpha") and safe_pos(r.get("ppl_ratio"))
        ]
        by_a = defaultdict(list)
        for r in recs:
            by_a[round(r["applied_alpha"], 2)].append(min(r["ppl_ratio"], 500.0))
        if not by_a:
            continue
        xs = sorted(by_a.keys())
        ys = [float(np.median(by_a[x])) for x in xs]
        ax_raw.plot(xs, ys, color=st["color"], alpha=0.58, lw=1.6, marker=st["marker"], ms=4.0, zorder=st["zorder"])
        if xs[-1] > 10.0:
            ax_raw.annotate(short_name(mid), (xs[-1], ys[-1]), fontsize=7.6, fontweight="bold",
                            xytext=(4, 2), textcoords="offset points", color=st["color"])

    ax_raw.axvspan(1.2, 2.4, color="#FEF3C7", alpha=0.45, zorder=0, label="Shared Event-Horizon Band (a~1.2-2.4)")
    ax_raw.set_xscale("symlog", linthresh=1.0)
    ax_raw.set_yscale("log")
    ax_raw.axhline(3.0, color="#DC2626", ls=":", lw=1.3, label="Collapse Threshold (3x PPL)")
    ax_raw.set_xlabel("Centered Steering Multiplier (alpha) [symlog]")
    ax_raw.set_ylabel("Unsteered Self-PPL Ratio (Steered / Baseline, cap 500x)")
    ax_raw.set_title("A. Centered Alpha: Shared Event-Horizon Wall (~1-3x)")
    ax_raw.set_ylim(0.6, 650)
    ax_raw.set_xlim(-0.08, 62)
    ax_raw.legend(loc="upper left", fontsize=8.0)

    # --- Panel B: PPL Ratio vs Normalized Push ---
    push_buckets = defaultdict(lambda: defaultdict(list))
    for mid, a in anatomy.items():
        mg = macro_group(a["family"])
        st = MACRO_STYLES[mg]
        recs = [
            r for r in by_model.get(mid, [])
            if r["sweep_mode"] == "norm_push" and safe_pos(r.get("ppl_ratio"))
        ]
        by_p = defaultdict(list)
        for r in recs:
            tp = r["target_push"]
            val = min(r["ppl_ratio"], 500.0)
            by_p[tp].append(val)
            push_buckets[mg][tp].append(val)
        if not by_p:
            continue
        xs = sorted(by_p.keys())
        ys = [float(np.median(by_p[x])) for x in xs]
        ax_norm.plot(xs, ys, color=st["color"], alpha=0.25, lw=1.1, zorder=2)

    for mg, st in MACRO_STYLES.items():
        if mg not in push_buckets:
            continue
        xs = sorted(push_buckets[mg].keys())
        meds = [float(np.median(push_buckets[mg][x])) for x in xs]
        q25 = [float(np.percentile(push_buckets[mg][x], 25)) for x in xs]
        q75 = [float(np.percentile(push_buckets[mg][x], 75)) for x in xs]
        ax_norm.plot(xs, meds, color=st["color"], lw=2.8, marker=st["marker"], ms=6,
                     label=mg, zorder=st["zorder"] + 2)
        if len(push_buckets[mg][xs[-1]]) >= 3:
            ax_norm.fill_between(xs, q25, q75, color=st["color"], alpha=0.12, zorder=1)

    ax_norm.set_yscale("log")
    ax_norm.axhline(3.0, color="#DC2626", ls=":", lw=1.3)
    ax_norm.set_xlabel("Leverage-Normalized Push (p = ||delta|| / avg_token_norm)")
    ax_norm.set_ylabel("Unsteered Self-PPL Ratio (Steered / Baseline, cap 500x)")
    ax_norm.set_title("B. Normalized Push: Paradigm Trajectories")
    ax_norm.set_xlim(-0.05, 1.88)
    ax_norm.set_ylim(0.6, 650)
    ax_norm.legend(loc="upper left", fontsize=8.2)

    # --- Panel C: Centered Semantic-Radius Invariance (Unsquashed + 0-Overlap Labels) ---
    ax_law.set_xscale("log")
    ax_law.set_yscale("log")
    ax_law.set_xlim(3.4, 115.0)
    ax_law.set_ylim(0.55, 6.2)

    pts_x, pts_y, pts_lbl, pts_col = [], [], [], []
    for mid, s in stats.items():
        if not (safe_pos(s["mean_prompt_lev"]) and safe_pos(s["crit_alpha"])):
            continue
        st = MACRO_STYLES[s["macro"]]
        lx_pct = s["mean_prompt_lev"] * 100.0
        ay = s["crit_alpha"]
        ax_law.scatter(
            lx_pct, ay,
            color=st["color"], marker=st["marker"], s=88, edgecolors="white", lw=0.8, zorder=st["zorder"] + 2
        )
        pts_x.append(lx_pct)
        pts_y.append(ay)
        pts_lbl.append(s["short"])
        pts_col.append("#1E293B")

    if plaw and plaw["n"] >= 2:
        l_grid = np.geomspace(3.4, 105.0, 120)
        y_fit = plaw["coeff"] * ((l_grid / 100.0) ** plaw["beta"])
        y_ideal = plaw["median_crit_push"] / (l_grid / 100.0)
        ax_law.plot(l_grid, y_fit, color="#0F172A", lw=2.2, ls="-", zorder=3,
                    label=f"Power Fit: slope={plaw['beta']:.2f}, R^2={plaw['r2']:.3f}")
        ax_law.plot(l_grid, y_ideal, color="#64748B", lw=1.4, ls="--", zorder=2,
                    label=f"Naive 1/L Prediction (p={plaw['median_crit_push']:.2f})")

        box_txt = (
            f"N = {plaw['n']} models (14.5x Lev spread)\n"
            f"CV(alpha_crit)   = {plaw['cv_alpha']*100:.1f}%\n"
            f"CV(push_crit)    = {plaw['cv_push']*100:.1f}%\n"
            f"Norm_Push Spread = {plaw['spread_change_pct']:+.1f}% wider"
        )
        ax_law.text(
            0.03, 0.04, box_txt, transform=ax_law.transAxes, fontsize=8.0,
            family="monospace", zorder=9,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#94A3B8")
        )
        ax_law.legend(loc="upper right", fontsize=8.0)

    place_labels_repel(
        ax_law, pts_x, pts_y, pts_lbl, colors=pts_col, fontsize=7.4,
        avoid_rects=[(0.01, 0.01, 0.56, 0.25), (0.42, 0.80, 0.99, 0.99)],
        char_w=0.0110, box_h=0.038, max_dist=0.46,
    )

    ax_law.set_xlabel("Effective Per-Token Leverage L (% of avg_token_norm) [log]")
    ax_law.set_ylabel("Critical Centered Alpha at 3x PPL Collapse [log]")
    ax_law.set_title("C. Centered Semantic-Radius Invariance (alpha_crit vs L)")

    fig.suptitle(
        f"Oneiros Loom — Cross-Architecture Activation Steering Scaling Law ({len(anatomy)} Models, Pure rep_penalty=1.0)",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    return save_fig(fig, fig_dir, "fig1_scaling_law")


# =============================================================================
# 6. FIGURE 2: RESIDUAL-STREAM ANATOMY ATLAS (SINK WALL + MEAN-POOLING PARADOX)
# =============================================================================
def plot_fig2_residual_anatomy(anatomy, fig_dir):
    n = len(anatomy)
    fig_h = max(6.4, 0.40 * n + 1.6)
    fig, (ax_sink, ax_coh) = plt.subplots(1, 2, figsize=(17.5, fig_h), gridspec_kw={"width_ratios": [1.10, 1.08]})

    # --- Panel A: Token-0 Sink Ratio ---
    sorted_mids = sorted(anatomy.keys(), key=lambda m: anatomy[m]["sink_ratio"])
    y_pos = np.arange(len(sorted_mids))
    vals = [max(anatomy[m]["sink_ratio"], 0.05) for m in sorted_mids]
    colors = [MACRO_STYLES[macro_group(anatomy[m]["family"])]["color"] for m in sorted_mids]
    labels = [f"{short_name(m)}  (L{anatomy[m]['sensor_layer']})" for m in sorted_mids]

    bars = ax_sink.barh(y_pos, vals, color=colors, edgecolor="white", height=0.72, alpha=0.92)
    ax_sink.axvline(1.0, color="#DC2626", ls="--", lw=1.7, label="Zero-Sink Boundary (1.0x)")
    ax_sink.set_xscale("log")
    ax_sink.set_yticks(y_pos)
    ax_sink.set_yticklabels(labels, fontsize=8.8)
    ax_sink.set_xlabel("Token-0 Norm / Mean Content-Token Norm [log scale]")
    ax_sink.set_title("A. The Softmax Attention-Sink Wall vs. Zero-Sink Paradigms")

    for bar, v in zip(bars, vals):
        ax_sink.text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.2f}x",
                     va="center", fontsize=8.2, color="#1E293B")
    ax_sink.set_xlim(min(vals) * 0.55, max(vals) * 3.0)

    handles = [mpatches.Patch(color=st["color"], label=mg) for mg, st in MACRO_STYLES.items()]
    handles.append(plt.Line2D([0], [0], color="#DC2626", ls="--", lw=1.7, label="1.0x Zero-Sink Wall"))
    ax_sink.legend(handles=handles, loc="lower right", fontsize=8.2)

    # --- Panel B: Post-Hoc Gap vs Pooling Coherence (Widened + 0-Overlap Labels) ---
    xs, ys, cs, szs, names = [], [], [], [], []
    for mid, a in anatomy.items():
        if a.get("pooling_coherence") is not None and a.get("posthoc_gap") is not None:
            xs.append(a["pooling_coherence"])
            ys.append(a["posthoc_gap"])
            cs.append(a["gentime_gap"] if a.get("gentime_gap") is not None else 0.5)
            szs.append(max(60, a["cal_leverage_pct"] * 2.8))
            names.append(short_name(mid))

    ax_coh.set_xlim(0.58, 1.06)
    ax_coh.set_ylim(-1.75, 1.62)

    sc = ax_coh.scatter(xs, ys, c=cs, s=szs, cmap="viridis", vmin=0.3, vmax=1.0,
                        edgecolors="#0F172A", lw=0.8, alpha=0.92, zorder=4)
    ax_coh.axhline(0.0, color="#DC2626", ls="--", lw=1.3, label="Post-Hoc Inversion (Gap < 0)")

    place_labels_repel(
        ax_coh, xs, ys, names, fontsize=7.6,
        avoid_rects=[(0.56, 0.0, 1.0, 0.11)],
        char_w=0.0110, box_h=0.038, max_dist=0.42,
    )

    cbar = fig.colorbar(sc, ax=ax_coh, pad=0.02)
    cbar.set_label("Generation-Time Cosine Gap (Rep - Shift)", fontsize=9.2)
    ax_coh.set_xlabel("Pooling Coherence: ||mean(h_t)|| / mean(||h_t||)  (higher = tighter static cone)")
    ax_coh.set_ylabel("Post-Hoc Cosine Separation Gap (Rep - Shift)")
    ax_coh.set_title("B. Anisotropy Cone & Mean-Pooling Paradox (Bubble Size = Leverage)")
    ax_coh.legend(loc="lower right", fontsize=8.4)

    fig.suptitle(
        f"Oneiros Loom — {len(anatomy)}-Model Residual-Stream Anatomy Atlas (~2/3 Depth)",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    return save_fig(fig, fig_dir, "fig2_residual_anatomy")


# =============================================================================
# 7. FIGURE 3: CAUSAL CONTROL — UNCAPPED TOPIC VS RANDOM-ORTHOGONAL (15 vs 3)
# =============================================================================
def plot_fig3_ortho_control(anatomy, by_model, fig_dir):
    n = len(anatomy)
    fig_h = max(6.4, 0.40 * n + 1.8)
    fig, (ax_curve, ax_pair) = plt.subplots(1, 2, figsize=(17.5, fig_h), gridspec_kw={"width_ratios": [0.95, 1.22]})

    pushes = [0.40, 0.80, 1.25, 1.80]
    topic_by_p = defaultdict(list)
    ortho_by_p = defaultdict(list)
    topic_loop_18, ortho_loop_18 = [], []

    for mid in anatomy:
        recs = by_model.get(mid, [])
        for p in pushes:
            # Cap at 1e5 only to prevent single <pad27> 3e8 outlier at p=1.80 from skewing Panel A
            t_vals = [min(r["ppl_ratio"], 1e5) for r in recs
                      if r["sweep_mode"] == "norm_push" and r["target_push"] == p and safe_pos(r.get("ppl_ratio"))]
            o_vals = [min(r["ppl_ratio"], 1e5) for r in recs
                      if r["sweep_mode"] == "random_ortho" and r["target_push"] == p and safe_pos(r.get("ppl_ratio"))]
            if t_vals:
                topic_by_p[p].append(float(np.mean(t_vals)))
            if o_vals:
                ortho_by_p[p].append(float(np.mean(o_vals)))
        for r in recs:
            if r["target_push"] == 1.80:
                if r["sweep_mode"] == "norm_push":
                    topic_loop_18.append(1.0 if r.get("intra_tick_loop") else 0.0)
                elif r["sweep_mode"] == "random_ortho":
                    ortho_loop_18.append(1.0 if r.get("intra_tick_loop") else 0.0)

    def geom_stats(d):
        xs, means, lo, hi = [], [], [], []
        for p in pushes:
            arr = np.array(d[p], dtype=float)
            if len(arr) == 0:
                continue
            la = np.log10(arr)
            m = float(np.mean(la))
            se = float(np.std(la, ddof=1) / math.sqrt(len(la))) if len(la) > 1 else 0.0
            xs.append(p)
            means.append(10 ** m)
            lo.append(10 ** (m - se))
            hi.append(10 ** (m + se))
        return xs, means, lo, hi

    tx, tm, tlo, thi = geom_stats(topic_by_p)
    ox, om, olo, ohi = geom_stats(ortho_by_p)

    if tx:
        ax_curve.plot(tx, tm, color="#D55E00", lw=2.8, marker="o", ms=7, label="On-Manifold Topic Vector")
        ax_curve.fill_between(tx, tlo, thi, color="#D55E00", alpha=0.18)
    if ox:
        ax_curve.plot(ox, om, color="#0072B2", lw=2.8, ls="--", marker="s", ms=7, label="Norm-Matched Random Orthogonal")
        ax_curve.fill_between(ox, olo, ohi, color="#0072B2", alpha=0.18)

    ax_curve.axhline(3.0, color="#DC2626", ls=":", lw=1.3, label="3x PPL Collapse Line")
    ax_curve.set_yscale("log")
    ax_curve.set_xlabel("Matched Per-Token L2 Push (||delta|| / avg_token_norm)")
    ax_curve.set_ylabel("Geometric Mean Self-PPL Ratio (+/- SEM across models)")
    ax_curve.set_title("A. Same L2 Norm, Different Subspace: Topic vs. Orthogonal")
    ax_curve.legend(loc="upper left", fontsize=8.8)

    if topic_loop_18 and ortho_loop_18:
        note = (
            f"Loop Rate @ push=1.80 (all prompts):\n"
            f"  Topic Vector : {np.mean(topic_loop_18)*100:.1f}%\n"
            f"  Random Ortho : {np.mean(ortho_loop_18)*100:.1f}%"
        )
        ax_curve.text(
            0.04, 0.05, note, transform=ax_curve.transAxes, fontsize=8.4, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#94A3B8")
        )

    # --- Panel B: TRUE UNCAPPED Per-Model Dumbbell Comparison at push=1.25 ---
    rows = []
    for mid in anatomy:
        recs = by_model.get(mid, [])
        t125 = [r["ppl_ratio"] for r in recs if r["sweep_mode"] == "norm_push" and r["target_push"] == 1.25 and safe_pos(r.get("ppl_ratio"))]
        o125 = [r["ppl_ratio"] for r in recs if r["sweep_mode"] == "random_ortho" and r["target_push"] == 1.25 and safe_pos(r.get("ppl_ratio"))]
        if t125 and o125:
            tv = float(np.mean(t125))
            ov = float(np.mean(o125))
            rows.append((short_name(mid), tv, ov, tv / max(ov, 1e-9)))

    # Sort by Topic/Ortho ratio so the 3 Inverters (ratio < 1) group cleanly at the bottom!
    rows.sort(key=lambda x: x[3])
    n_inv = sum(1 for r in rows if r[3] < 1.0)
    n_maj = len(rows) - n_inv

    yp = np.arange(len(rows))
    if n_inv > 0 and n_maj > 0:
        ax_pair.axhspan(-0.6, n_inv - 0.5, color="#EFF6FF", alpha=0.75, zorder=0)
        ax_pair.axhline(n_inv - 0.5, color="#1D4ED8", ls="--", lw=1.2, alpha=0.75, zorder=1)
        ax_pair.text(
            0.985, (n_inv - 0.5) / len(rows) - 0.015,
            f"Subspace Inverters ({n_inv}/{len(rows)}: Ortho > Topic)",
            transform=ax_pair.transAxes, ha="right", va="top", fontsize=8.0,
            color="#1D4ED8", fontweight="bold",
        )
        ax_pair.text(
            0.985, (n_inv - 0.5) / len(rows) + 0.015,
            f"On-Manifold Majority ({n_maj}/{len(rows)}: Topic > Ortho)",
            transform=ax_pair.transAxes, ha="right", va="bottom", fontsize=8.0,
            color="#C2410C", fontweight="bold",
        )

    for i, (nm, tv, ov, ratio) in enumerate(rows):
        line_col = "#3B82F6" if ratio < 1.0 else "#94A3B8"
        ax_pair.plot([ov, tv], [i, i], color=line_col, lw=2.2, zorder=2)

    ax_pair.scatter([r[2] for r in rows], yp, color="#0072B2", s=72, marker="s", label="Random Orthogonal (push=1.25)", zorder=4)
    ax_pair.scatter([r[1] for r in rows], yp, color="#D55E00", s=82, marker="o", label="On-Manifold Topic (push=1.25)", zorder=5)

    for i, (nm, tv, ov, ratio) in enumerate(rows):
        mx = max(tv, ov)
        if ratio < 0.05:
            lbl = f"1/{int(round(1.0 / ratio))}x  (Ortho={ov:,.0f}x)"
        elif ratio < 1.0:
            lbl = f"{ratio:.2f}x  (1/{1.0/ratio:.1f}x)"
        else:
            lbl = f"{ratio:.2f}x"
        txt_col = "#1D4ED8" if ratio < 1.0 else "#334155"
        ax_pair.text(mx * 1.18, i, lbl, va="center", fontsize=8.0, color=txt_col,
                     fontweight=("bold" if ratio < 1.0 else "normal"))

    ax_pair.set_xscale("log")
    ax_pair.set_yticks(yp)
    ax_pair.set_yticklabels([r[0] for r in rows], fontsize=8.8)
    ax_pair.axvline(3.0, color="#DC2626", ls=":", lw=1.2)
    ax_pair.set_xlabel("Uncapped Mean Self-PPL Ratio at Identical L2 Push = 1.25 [log]")
    ax_pair.set_title("B. 15-to-3 Subspace Inversion Law (Sorted by Topic / Ortho Ratio)")
    ax_pair.legend(loc="lower right", fontsize=8.3)
    if rows:
        max_x = max(max(r[1], r[2]) for r in rows)
        ax_pair.set_xlim(0.55, max_x * 16.0)
    ax_pair.set_ylim(-0.6, len(rows) - 0.4)

    fig.suptitle(
        "Causal Subspace Control: On-Manifold Semantic Steering vs. Norm-Matched Random Perturbation",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    return save_fig(fig, fig_dir, "fig3_causal_ortho_control")


# =============================================================================
# 8. FIGURE 4: FAILURE-MODE TAXONOMY HEATMAP + CROSS-TOPIC TRANSFER
# =============================================================================
def plot_fig4_taxonomy_and_transfer(anatomy, by_model, stats, fig_dir):
    n = len(anatomy)
    fig_h = max(6.4, 0.40 * n + 1.8)
    fig, (ax_hm, ax_x) = plt.subplots(1, 2, figsize=(18.2, fig_h), gridspec_kw={"width_ratios": [1.18, 1.08]})

    mids_sorted = sorted(
        anatomy.keys(),
        key=lambda m: (
            list(MACRO_STYLES.keys()).index(macro_group(anatomy[m]["family"])),
            stats[m]["crit_push"] if stats[m]["crit_push"] is not None else 9.9,
        ),
    )
    grid_pushes = [0.20, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50, 1.80]
    mat = np.zeros((len(mids_sorted), len(grid_pushes)), dtype=int)
    annot = [["" for _ in grid_pushes] for _ in mids_sorted]

    mode_priority = {m: i for i, m in enumerate(MODE_ORDER)}
    for r_idx, mid in enumerate(mids_sorted):
        recs = [r for r in by_model.get(mid, []) if r["sweep_mode"] == "norm_push"]
        for c_idx, p in enumerate(grid_pushes):
            precs = [r for r in recs if r["target_push"] == p]
            if not precs:
                mat[r_idx, c_idx] = 0
                continue
            modes = [r.get("collapse_mode", "lucid") for r in precs]
            counts = Counter(modes)
            dom = max(counts.keys(), key=lambda m: (counts[m], mode_priority.get(m, 0)))
            mat[r_idx, c_idx] = mode_priority.get(dom, 0)
            ppls = [r["ppl_ratio"] for r in precs if safe_pos(r.get("ppl_ratio"))]
            if ppls:
                mp = float(np.median(ppls))
                annot[r_idx][c_idx] = f"{mp:.1f}x" if mp < 99.5 else f"{mp:.0f}x"

    cmap = ListedColormap([MODE_COLORS[m] for m in MODE_ORDER])
    ax_hm.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=len(MODE_ORDER) - 1)
    for i in range(len(mids_sorted)):
        for j in range(len(grid_pushes)):
            txt = annot[i][j]
            if txt:
                fg = "white" if mat[i, j] in (2, 3, 4) else "#0F172A"
                ax_hm.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=fg, fontweight="medium")

    ax_hm.set_xticks(np.arange(len(grid_pushes)))
    ax_hm.set_xticklabels([f"{p:.2f}" for p in grid_pushes], fontsize=9)
    ax_hm.set_yticks(np.arange(len(mids_sorted)))
    ax_hm.set_yticklabels([f"{short_name(m)} [{macro_group(anatomy[m]['family']).split()[0]}]" for m in mids_sorted], fontsize=8.5)
    ax_hm.set_xlabel("Leverage-Normalized Push (p)")
    ax_hm.set_title("A. Event-Horizon Collapse Taxonomy (Cell = Median PPL Ratio)")
    ax_hm.grid(False)

    legend_patches = [mpatches.Patch(color=MODE_COLORS[m], label=MODE_LABELS[m]) for m in MODE_ORDER]
    ax_hm.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8.2)

    # --- Panel B: Cross-Topic Transfer (Widened + Shaded Goldilocks Zone + 0-Overlap Labels) ---
    ax_x.set_yscale("log")
    ax_x.set_xlim(-0.52, 0.82)
    ax_x.set_ylim(0.45, 420.0)

    # Subtle highlight of bottom-right SSM / DeltaNet High-Transfer Goldilocks Zone
    gold_box = mpatches.FancyBboxPatch(
        (0.35, 1.5), 0.42, 9.0,
        boxstyle="round,pad=0.02", facecolor="#ECFDF5", edgecolor="#10B981",
        linestyle="--", linewidth=1.1, alpha=0.65, zorder=0
    )
    ax_x.add_patch(gold_box)
    ax_x.text(
        0.56, 1.65, "SSM / DeltaNet High-Transfer Zone\n(High pull_pre, Low PPL < 10x)",
        ha="center", va="bottom", fontsize=7.5, color="#047857", fontweight="bold", zorder=1
    )

    px, py, plbl = [], [], []
    for mid, a in anatomy.items():
        mg = macro_group(a["family"])
        st = MACRO_STYLES[mg]
        xrec = next(
            (r for r in by_model.get(mid, []) if r["sweep_mode"] == "cross_storm_to_fridge" and r["target_push"] == 0.80),
            None,
        )
        if xrec and xrec.get("pull_pre") is not None and safe_pos(xrec.get("ppl_ratio")):
            yv = min(xrec["ppl_ratio"], 280.0)
            ax_x.scatter(
                xrec["pull_pre"], yv,
                color=st["color"], marker=st["marker"], s=95, edgecolors="white", lw=0.8, zorder=st["zorder"] + 2
            )
            px.append(xrec["pull_pre"])
            py.append(yv)
            plbl.append(short_name(mid))

    place_labels_repel(
        ax_x, px, py, plbl, fontsize=7.6,
        avoid_rects=[(0.0, 0.72, 0.42, 1.0), (0.65, 0.14, 0.96, 0.25)],
        char_w=0.0110, box_h=0.038, max_dist=0.40,
    )

    ax_x.set_xlabel("Cross-Topic Alignment pull_pre (Storm Vector -> Fridge Prompt @ p=0.80)")
    ax_x.set_ylabel("Unsteered Self-PPL Ratio on Cross-Steered Output [log, cap 280x]")
    ax_x.set_title("B. Cross-Topic Transfer Efficiency (Storm -> Fridge @ p=0.80)")
    m_handles = [
        plt.Line2D([0], [0], marker=st["marker"], color="w", markerfacecolor=st["color"], markersize=8, label=mg)
        for mg, st in MACRO_STYLES.items()
    ]
    ax_x.legend(handles=m_handles, loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Event-Horizon Failure Modes & Zero-Prompt Cross-Topic Steering Across Paradigms",
        fontsize=13.5, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    return save_fig(fig, fig_dir, "fig4_collapse_taxonomy")


# =============================================================================
# 9. PUBLICATION-READY MARKDOWN RESEARCH REPORT
# =============================================================================
def write_stats_report(anatomy, by_model, stats, plaw, out_dir):
    report_path = os.path.join(out_dir, "atlas_stats_report.md")
    lines = [
        "# Oneiros Loom — Cross-Architecture Residual Anatomy & Steering Scaling Report",
        "",
        f"**Models Analyzed:** {len(anatomy)} | **Sampling:** Unbiased (`rep_penalty=1.0`, `T=0.75`, `top_p=0.92`, `seed=42`) | **Hook:** Mode C (`0.000000` prefill diff)",
        "",
    ]

    if plaw:
        lines.extend([
            "## 1. Headline Scaling-Law Statistics (Centered Semantic-Radius Invariance)",
            "",
            f"- **Power-Law Fit** ($\\alpha_{{\\text{{crit}}}} = c \\cdot L^\\beta$, $N={plaw['n']}$): **$\\beta = {plaw['beta']:.3f}$**, **$R^2 = {plaw['r2']:.4f}$**, $c = {plaw['coeff']:.3f}$",
            f"- **Threshold Dispersion (Centered $\\alpha_{{\\text{{crit}}}}$):** Mean = `{plaw['mean_crit_alpha']:.3f}` | Median = `{plaw['median_crit_alpha']:.3f}` | **$\\text{{CV}} = {plaw['cv_alpha']*100:.1f}\\%$**",
            f"- **Threshold Dispersion (Normalized $p_{{\\text{{crit}}}}$):** Mean = `{plaw['mean_crit_push']:.3f}` | Median = `{plaw['median_crit_push']:.3f}` | **$\\text{{CV}} = {plaw['cv_push']*100:.1f}\\%$** (**{plaw['spread_change_pct']:+.1f}% wider spread under L2-norm scaling**)",
            "",
        ])

    lines.extend([
        "## 2. Macro-Paradigm Group Summary",
        "",
        "| Macro Paradigm | Models | Median Sink Ratio | Median Leverage | Median `alpha_crit` | Median `push_crit` | High-Push Loop Rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for mg in MACRO_STYLES:
        mids = [m for m in anatomy if macro_group(anatomy[m]["family"]) == mg]
        if not mids:
            continue
        sinks = [anatomy[m]["sink_ratio"] for m in mids]
        levs = [anatomy[m]["cal_leverage_pct"] for m in mids]
        cas = [stats[m]["crit_alpha"] for m in mids if stats[m]["crit_alpha"] is not None]
        cps = [stats[m]["crit_push"] for m in mids if stats[m]["crit_push"] is not None]
        lrs = [stats[m]["loop_rate_high"] * 100.0 for m in mids]
        ca_str = f"{np.median(cas):.2f}" if cas else "N/A"
        cp_str = f"{np.median(cps):.2f}" if cps else "N/A"
        lines.append(
            f"| **{mg}** | {len(mids)} | {np.median(sinks):.2f}x | {np.median(levs):.1f}% | {ca_str} | {cp_str} | {np.mean(lrs):.1f}% |"
        )

    lines.extend([
        "",
        "## 3. Master Per-Model Anatomy & Scaling Table",
        "",
        "| Model | Paradigm | Sensor | Sink | PoolCoh | PH Gap | Gen Gap | Lev% | `alpha_crit` | `push_crit` | Topic/Ortho @1.25 | Dominant High-Push Mode |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for mid in sorted(anatomy.keys(), key=lambda m: anatomy[m]["cal_leverage_pct"]):
        a = anatomy[mid]
        s = stats[mid]
        recs = by_model.get(mid, [])
        t125 = [r["ppl_ratio"] for r in recs if r["sweep_mode"] == "norm_push" and r["target_push"] == 1.25 and safe_pos(r.get("ppl_ratio"))]
        o125 = [r["ppl_ratio"] for r in recs if r["sweep_mode"] == "random_ortho" and r["target_push"] == 1.25 and safe_pos(r.get("ppl_ratio"))]
        if t125 and o125:
            rval = float(np.mean(t125) / max(np.mean(o125), 1e-9))
            to_ratio = f"{rval:.4f}x (1/{int(round(1/rval))}x)" if rval < 0.05 else f"{rval:.2f}x"
        else:
            to_ratio = "N/A"
        hmodes = [r["collapse_mode"] for r in recs if r["sweep_mode"] == "norm_push" and r["target_push"] in (1.25, 1.5, 1.8) and r.get("collapsed")]
        dom = Counter(hmodes).most_common(1)[0][0] if hmodes else "lucid"
        ca = f"{s['crit_alpha']:.2f}" if s["crit_alpha"] is not None else ">max"
        cp = f"{s['crit_push']:.2f}" if s["crit_push"] is not None else ">1.80"
        lines.append(
            f"| **{s['short']}** | {a['paradigm']} | L{a['sensor_layer']}/{a['num_layers']} | "
            f"{a['sink_ratio']:.2f}x | {a['pooling_coherence']:.2f} | {a['posthoc_gap']} | {a['gentime_gap']} | "
            f"{a['cal_leverage_pct']:.1f}% | {ca} | {cp} | {to_ratio} | `{dom}` |"
        )

    lines.extend(["", "## 4. Qualitative Event-Horizon & Cross-Topic Snippets", ""])
    for mid in sorted(anatomy.keys(), key=lambda m: anatomy[m]["cal_leverage_pct"]):
        recs = by_model.get(mid, [])
        eh = next((r for r in recs if r["prompt_id"] == "P1_storm" and r["sweep_mode"] == "norm_push" and r["target_push"] == 1.80), None)
        cr = next((r for r in recs if r["sweep_mode"] == "cross_storm_to_fridge" and r["target_push"] == 0.80), None)
        lines.append(f"### {short_name(mid)} ({anatomy[mid]['paradigm']})")
        if eh:
            txt = eh["text"].replace("\n", " ").strip()[:240]
            lines.append(f"- **P1 Storm @ push=1.80** (`alpha={eh['applied_alpha']:.2f}`, `PPL={eh['ppl_ratio']}x`, `{eh['collapse_mode']}`): \"{txt}\"")
        if cr:
            txt = cr["text"].replace("\n", " ").strip()[:240]
            lines.append(f"- **Storm -> Fridge @ push=0.80** (`pull_pre={cr['pull_pre']}`, `PPL={cr['ppl_ratio']}x`): \"{txt}\"")
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  [Saved] {report_path}")
    return report_path


# =============================================================================
# 10. MAIN CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Plot Oneiros Loom Cross-Architecture Scaling Atlas (v2)")
    parser.add_argument("--in-dir", default=None, help="Directory with scaling_anatomy.jsonl & scaling_runs.jsonl")
    args = parser.parse_args()

    in_dir = resolve_input_dir(args.in_dir)
    fig_dir = os.path.join(in_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print(f"[Atlas v2] Reading benchmark data from: {in_dir}")
    anatomy, runs, by_model = load_data(in_dir)
    print(f"[Atlas v2] Loaded {len(anatomy)} model(s) and {len(runs)} unique benchmark run(s).")

    stats = compute_model_thresholds(anatomy, by_model, ppl_thresh=3.0)
    plaw = fit_power_law(stats)
    if plaw:
        print(
            f"[Atlas v2] Power-Law Fit (N={plaw['n']}): slope={plaw['beta']:.3f}, R^2={plaw['r2']:.4f} | "
            f"CV(alpha)={plaw['cv_alpha']*100:.1f}% vs CV(push)={plaw['cv_push']*100:.1f}% "
            f"({plaw['spread_change_pct']:+.1f}% spread under norm_push)"
        )

    plot_fig1_scaling_law(anatomy, by_model, stats, plaw, fig_dir)
    plot_fig2_residual_anatomy(anatomy, fig_dir)
    plot_fig3_ortho_control(anatomy, by_model, fig_dir)
    plot_fig4_taxonomy_and_transfer(anatomy, by_model, stats, fig_dir)
    report_path = write_stats_report(anatomy, by_model, stats, plaw, in_dir)

    print("\n[Atlas v2] ALL CAMERA-READY FIGURES & REPORT GENERATED!")
    print(f"  Figures -> {fig_dir}")
    print(f"  Report  -> {report_path}")


if __name__ == "__main__":
    main()