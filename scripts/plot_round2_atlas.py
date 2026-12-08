#!/usr/bin/env python3
"""
Oneiros Loom — Round-2 Brutal Mechanistic Suite Plotter & Report Generator
==========================================================================
Reads whichever JSONL files exist in OneirosLoom/benchmarks/round2/ and generates:
  - fig5_autopsy_jacobian.png / .svg  (2x3 Layer-by-Layer Downstream Gain G(l) + Norm/KL Summary)
  - fig5b_autopsy_summary.png / .svg  (1-Step Final Gain & KL Ratio vs 3-Seed AR PPL Verification)
  - fig6_depth_phase_maps.png / .svg  (2x3 2D Depth x Centered-Alpha Phase Diagrams across 6 Paradigms)
  - fig7_scale_and_controls.png / .svg(Qwen3 0.6B->14B Scale Ladder + Base/Instruct + 3-Seed Ortho)
  - round2_stats_report.md            (Publication Markdown tables & mechanistic metrics)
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
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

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


def short_name(model_id):
    name = model_id.split("/")[-1]
    replacements = [
        ("-1124-7B-Instruct", "-7B"),
        ("-0125-Instruct", ""),
        ("-novision", ""),
        ("Hermes-3-Llama-3.1-8B", "Hermes-3-Llama-8B"),
        ("falcon-mamba-7b-instruct", "Falcon-Mamba-7B-Inst"),
        ("falcon-mamba-7b", "Falcon-Mamba-7B-Base"),
    ]
    for old, new in replacements:
        name = name.replace(old, new)
    return name


def safe_pos(val):
    return val is not None and isinstance(val, (int, float)) and math.isfinite(val) and val > 0


def resolve_round2_dir(custom_dir=None):
    if custom_dir and os.path.isdir(custom_dir):
        return custom_dir
    for cand in (
        "/content/drive/MyDrive/OneirosLoom/benchmarks/round2",
        "./benchmarks/round2",
    ):
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError("Could not locate benchmarks/round2 directory.")


def load_jsonl(path, key_fn=None):
    if not os.path.isfile(path):
        return []
    rows = []
    dedup = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    r = json.loads(line)
                    if key_fn is not None:
                        dedup[key_fn(r)] = r
                    else:
                        rows.append(r)
                except Exception:
                    pass
    return list(dedup.values()) if key_fn is not None else rows


def save_fig(fig, fig_dir, stem):
    png = os.path.join(fig_dir, f"{stem}.png")
    svg = os.path.join(fig_dir, f"{stem}.svg")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {png}")
    return png


# =============================================================================
# FIGURE 5 & 5B: R2-A DOWNSTREAM NORM-EXPLOSION AUTOPSY
# =============================================================================
def plot_r2a_autopsy(in_dir, fig_dir, report_lines):
    jac_rows = load_jsonl(
        os.path.join(in_dir, "autopsy_jacobian.jsonl"),
        lambda r: (r["model_id"], r["prompt_id"], r["condition"], r["scale_mode"], r["scale_val"]),
    )
    ar_rows = load_jsonl(
        os.path.join(in_dir, "autopsy_autoregressive.jsonl"),
        lambda r: (r["model_id"], r["prompt_id"], r["condition"], r["target_push"]),
    )
    if not jac_rows:
        print("  [R2-A] No autopsy_jacobian.jsonl found yet — skipping Fig 5.")
        return

    # Order: 3 Inverters on top row, 3 Majority Flagships on bottom row
    preferred_order = [
        "arcee-ai/AFM-4.5B",
        "LiquidAI/LFM2-8B-A1B",
        "allenai/OLMo-2-1124-7B-Instruct",
        "tiiuae/falcon-mamba-7b-instruct",
        "allenai/OLMoE-1B-7B-0125-Instruct",
        "NousResearch/Hermes-3-Llama-3.1-8B",
    ]
    present = list(dict.fromkeys([m for m in preferred_order if any(r["model_id"] == m for r in jac_rows)]
                                 + [r["model_id"] for r in jac_rows]))
    n_models = len(present)
    ncols = min(3, max(1, n_models))
    nrows = math.ceil(n_models / ncols)

    # --- Fig 5A: Layer-by-Layer Perturbation Gain G(l) @ push=1.25 ---
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.7 * nrows), squeeze=False)
    summary_stats = []

    for idx, mid in enumerate(present):
        ax = axes[idx // ncols][idx % ncols]
        m_jac = [r for r in jac_rows if r["model_id"] == mid and r["scale_mode"] == "push" and r["scale_val"] == 1.25]
        m_ar = [r for r in ar_rows if r["model_id"] == mid and r["target_push"] == 1.25]
        if not m_jac:
            ax.set_visible(False)
            continue

        grp = m_jac[0]["group"]
        paradigm = m_jac[0]["paradigm"]
        n_layers = m_jac[0]["num_layers"]
        hook_l = m_jac[0]["sensor_layer"]

        t_recs = [r for r in m_jac if not r["is_ortho"]]
        o_recs = [r for r in m_jac if r["is_ortho"]]

        def stack_curves(recs, key):
            if not recs:
                return None, None, None
            min_len = min(len(r[key]) for r in recs)
            arr = np.array([r[key][:min_len] for r in recs], dtype=float)
            xs = np.linspace(0.0, 100.0, min_len)
            return xs, np.mean(arr, axis=0), np.std(arr, axis=0)

        tx, tm, ts = stack_curves(t_recs, "gain_curve")
        ox, om, osd = stack_curves(o_recs, "gain_curve")

        if tx is not None:
            ax.plot(tx, tm, color="#D55E00", lw=2.6, label="On-Manifold Topic (3 prompts)")
            ax.fill_between(tx, np.maximum(tm - ts, 1e-3), tm + ts, color="#D55E00", alpha=0.16)
        if ox is not None:
            ax.plot(ox, om, color="#0072B2", lw=2.6, ls="--", label="Random Ortho (3x3 seeds)")
            ax.fill_between(ox, np.maximum(om - osd, 1e-3), om + osd, color="#0072B2", alpha=0.16)

        ax.axhline(1.0, color="#64748B", ls=":", lw=1.1, label="Unit Gain (1.0x)")
        ax.set_yscale("log")
        ax.set_xlim(0, 100)
        ax.set_xlabel(f"Downstream Depth: L{hook_l} (0%) -> L{n_layers} (100%)")
        ax.set_ylabel("Perturbation Gain ||dh_l|| / ||d_in|| [log]")

        tag_col = "#1D4ED8" if grp == "Inverter" else "#C2410C"
        ax.set_title(f"{short_name(mid)}  [{grp}]\n{paradigm}", color=tag_col, fontsize=10.5)

        # Compute summary metrics for inset & report
        t_fg = float(np.mean([r["final_gain"] for r in t_recs])) if t_recs else float("nan")
        o_fg = float(np.mean([r["final_gain"] for r in o_recs])) if o_recs else float("nan")
        t_nr = float(np.mean([r["final_norm_ratio"] for r in t_recs])) if t_recs else float("nan")
        o_nr = float(np.mean([r["final_norm_ratio"] for r in o_recs])) if o_recs else float("nan")
        t_kl = float(np.mean([r["kl_p0_ps"] for r in t_recs])) if t_recs else float("nan")
        o_kl = float(np.mean([r["kl_p0_ps"] for r in o_recs])) if o_recs else float("nan")

        t_ar_vals = [r["ppl_ratio"] for r in m_ar if not r["is_ortho"] and safe_pos(r.get("ppl_ratio"))]
        o_ar_vals = [r["ppl_ratio"] for r in m_ar if r["is_ortho"] and safe_pos(r.get("ppl_ratio"))]
        t_ar = float(np.mean(t_ar_vals)) if t_ar_vals else float("nan")
        o_ar = float(np.mean(o_ar_vals)) if o_ar_vals else float("nan")
        o_ar_se = float(np.std(o_ar_vals, ddof=1) / math.sqrt(len(o_ar_vals))) if len(o_ar_vals) > 1 else 0.0

        summary_stats.append({
            "model_id": mid, "short": short_name(mid), "group": grp, "paradigm": paradigm,
            "t_fg": t_fg, "o_fg": o_fg, "fg_ratio": o_fg / max(t_fg, 1e-8),
            "t_nr": t_nr, "o_nr": o_nr,
            "t_kl": t_kl, "o_kl": o_kl, "kl_ratio": o_kl / max(t_kl, 1e-8),
            "t_ar": t_ar, "o_ar": o_ar, "o_ar_se": o_ar_se,
            "ar_ratio": o_ar / max(t_ar, 1e-8) if (math.isfinite(t_ar) and math.isfinite(o_ar)) else float("nan"),
        })

        inset = (
            f"Final Gain O/T : {o_fg/max(t_fg,1e-8):.2f}x\n"
            f"1-Step KL  O/T : {o_kl/max(t_kl,1e-8):.2f}x\n"
            f"AR-64 PPL  O/T : {o_ar/max(t_ar,1e-8):.2f}x"
        )
        ax.text(
            0.03, 0.96, inset, transform=ax.transAxes, va="top", fontsize=7.8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#94A3B8", alpha=0.92),
        )
        if idx == 0:
            ax.legend(loc="lower right", fontsize=7.8)

    for k in range(n_models, nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)

    fig.suptitle(
        "R2-A Downstream Norm-Explosion Autopsy: Layer-by-Layer Perturbation Gain G(l) @ Matched Push = 1.25",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, fig_dir, "fig5_autopsy_jacobian")

    # --- Fig 5B: 2-Panel Mechanistic Bridge (1-Step Gain/KL Ratio vs 3-Seed AR PPL) ---
    if summary_stats:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.6))
        y = np.arange(len(summary_stats))
        lbls = [f"{s['short']}\n[{s['group']}]" for s in summary_stats]

        # Panel A: 1-Step Ortho / Topic Amplification Ratios (Final Gain & KL Divergence)
        h = 0.36
        fg_r = [max(s["fg_ratio"], 0.05) for s in summary_stats]
        kl_r = [max(s["kl_ratio"], 0.05) for s in summary_stats]
        ax1.barh(y + h / 2, fg_r, height=h, color="#0072B2", alpha=0.88, label="Final-Layer Gain Ratio (Ortho / Topic)")
        ax1.barh(y - h / 2, kl_r, height=h, color="#D55E00", alpha=0.88, label="1-Step Output KL Ratio (Ortho / Topic)")
        ax1.axvline(1.0, color="#DC2626", ls="--", lw=1.4, label="1.0x Parity (Right = Ortho Amplified)")
        ax1.set_xscale("log")
        ax1.set_yticks(y)
        ax1.set_yticklabels(lbls, fontsize=8.8)
        ax1.invert_yaxis()
        ax1.set_xlabel("Ortho / Topic Amplification Ratio (>1 = Off-Manifold Amplified) [log]")
        ax1.set_title("A. Single-Pass Downstream Amplification (Zero Autoregressive Drift)")
        for i, (g, k) in enumerate(zip(fg_r, kl_r)):
            ax1.text(g * 1.08, i + h / 2, f"{g:.2f}x", va="center", fontsize=8.0, color="#0072B2")
            ax1.text(k * 1.08, i - h / 2, f"{k:.2f}x", va="center", fontsize=8.0, color="#D55E00")
        ax1.set_xlim(min(min(fg_r), min(kl_r)) * 0.55, max(max(fg_r), max(kl_r)) * 3.0)
        ax1.legend(loc="lower right", fontsize=8.2)

        # Panel B: 3-Seed Autoregressive PPL Verification
        t_vals = [max(s["t_ar"], 0.5) for s in summary_stats]
        o_vals = [max(s["o_ar"], 0.5) for s in summary_stats]
        for i, s in enumerate(summary_stats):
            col = "#2563EB" if s["o_ar"] > s["t_ar"] else "#94A3B8"
            ax2.plot([s["t_ar"], s["o_ar"]], [i, i], color=col, lw=2.4, zorder=2)
        ax2.scatter(t_vals, y, color="#D55E00", s=85, marker="o", label="On-Manifold Topic (3 prompts)", zorder=4)
        ax2.scatter(o_vals, y, color="#0072B2", s=85, marker="s", label="Random Ortho Mean (3x3 seeds)", zorder=5)
        for i, s in enumerate(summary_stats):
            mx = max(s["t_ar"], s["o_ar"])
            ax2.text(mx * 1.18, i, f"O/T = {s['ar_ratio']:.2f}x", va="center", fontsize=8.3,
                     color=("#1D4ED8" if s["ar_ratio"] > 1 else "#334155"),
                     fontweight=("bold" if s["ar_ratio"] > 1 else "normal"))
        ax2.axvline(3.0, color="#DC2626", ls=":", lw=1.2)
        ax2.set_xscale("log")
        ax2.set_yticks(y)
        ax2.set_yticklabels(lbls, fontsize=8.8)
        ax2.invert_yaxis()
        ax2.set_xlabel("Mean Autoregressive Self-PPL Ratio @ Push = 1.25 [log]")
        ax2.set_title("B. 3-Seed Autoregressive Verification (64 tok, rep_penalty=1.0)")
        ax2.set_xlim(0.5, max(max(t_vals), max(o_vals)) * 7.0)
        ax2.legend(loc="lower right", fontsize=8.2)

        fig.suptitle("Causal Mechanism of the 15-to-3 Subspace Inversion Law", fontsize=13.5, fontweight="bold", y=1.02)
        plt.tight_layout()
        save_fig(fig, fig_dir, "fig5b_autopsy_summary")

    # Append R2-A section to Markdown report
    report_lines.extend([
        "## R2-A. Downstream Norm-Explosion Autopsy (Matched Push = 1.25)",
        "",
        "| Model | Group | Paradigm | Topic Final Gain | Ortho Final Gain | Gain O/T | Topic NormRatio | Ortho NormRatio | 1-Step KL (T / O) | KL O/T | AR-64 PPL (T / O) | AR O/T |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in summary_stats:
        report_lines.append(
            f"| **{s['short']}** | {s['group']} | {s['paradigm']} | "
            f"{s['t_fg']:.2f}x | {s['o_fg']:.2f}x | **{s['fg_ratio']:.2f}x** | "
            f"{s['t_nr']:.2f}x | {s['o_nr']:.2f}x | "
            f"{s['t_kl']:.2f} / {s['o_kl']:.2f} | **{s['kl_ratio']:.2f}x** | "
            f"{s['t_ar']:.1f}x / {s['o_ar']:.1f}x | **{s['ar_ratio']:.2f}x** |"
        )
    report_lines.append("")


# =============================================================================
# FIGURE 6: R2-B 2D LAYER-DEPTH x FINE CENTERED-ALPHA PHASE MAPS
# =============================================================================
def plot_r2b_depth_maps(in_dir, fig_dir, report_lines):
    rows = load_jsonl(
        os.path.join(in_dir, "depth_phase_runs.jsonl"),
        lambda r: (r["model_id"], r["prompt_id"], r["layer_idx"], r["applied_alpha"]),
    )
    if not rows:
        print("  [R2-B] No depth_phase_runs.jsonl found yet — skipping Fig 6.")
        return

    preferred = [
        "arcee-ai/AFM-4.5B",
        "gghfez/gemma-3-4b-novision",
        "tiiuae/falcon-mamba-7b-instruct",
        "allenai/OLMoE-1B-7B-0125-Instruct",
        "LiquidAI/LFM2-8B-A1B",
        "NousResearch/Hermes-3-Llama-3.1-8B",
    ]
    present = list(dict.fromkeys([m for m in preferred if any(r["model_id"] == m for r in rows)]
                                 + [r["model_id"] for r in rows]))
    ncols = min(3, max(1, len(present)))
    nrows = math.ceil(len(present) / ncols)

    alphas = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.75, 4.00]
    depths = [0.15, 0.33, 0.50, 0.67, 0.83, 0.92]
    mode_priority = {m: i for i, m in enumerate(MODE_ORDER)}
    cmap = ListedColormap([MODE_COLORS[m] for m in MODE_ORDER])

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 4.7 * nrows), squeeze=False)
    depth_summary = []

    for idx, mid in enumerate(present):
        ax = axes[idx // ncols][idx % ncols]
        m_rows = [r for r in rows if r["model_id"] == mid]
        paradigm = m_rows[0]["paradigm"]
        n_layers = m_rows[0]["num_layers"]

        mat = np.zeros((len(depths), len(alphas)), dtype=int)
        annot = [["" for _ in alphas] for _ in depths]
        ylabels = []
        crit_by_depth = {}

        for r_i, df in enumerate(depths):
            d_rows = [r for r in m_rows if abs(r["depth_frac"] - df) < 0.02]
            if d_rows:
                l1 = d_rows[0]["layer_1idx"]
                lev_pct = np.mean([r["depth_leverage"] for r in d_rows if safe_pos(r.get("depth_leverage"))]) * 100.0
                ylabels.append(f"{int(round(df*100))}% (L{l1}, {lev_pct:.0f}%)")
            else:
                ylabels.append(f"{int(round(df*100))}%")

            first_hit_a = None
            for c_i, al in enumerate(alphas):
                cell = [r for r in d_rows if abs(r["applied_alpha"] - al) < 1e-3]
                if not cell:
                    continue
                modes = [r.get("collapse_mode", "lucid") for r in cell]
                counts = Counter(modes)
                dom = max(counts.keys(), key=lambda m: (counts[m], mode_priority.get(m, 0)))
                mat[r_i, c_i] = mode_priority.get(dom, 0)
                ppls = [r["ppl_ratio"] for r in cell if safe_pos(r.get("ppl_ratio"))]
                if ppls:
                    mp = float(np.median(ppls))
                    annot[r_i][c_i] = f"{mp:.1f}x" if mp < 99.5 else f"{mp:.0f}x"
                if first_hit_a is None and dom != "lucid":
                    first_hit_a = al
            crit_by_depth[df] = first_hit_a

        depth_summary.append((short_name(mid), paradigm, crit_by_depth))

        ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=len(MODE_ORDER) - 1)
        for i in range(len(depths)):
            for j in range(len(alphas)):
                if annot[i][j]:
                    fg = "white" if mat[i, j] in (2, 3, 4) else "#0F172A"
                    ax.text(j, i, annot[i][j], ha="center", va="center", fontsize=7.0, color=fg)

        ax.set_xticks(np.arange(len(alphas)))
        ax.set_xticklabels([f"{a:g}" for a in alphas], fontsize=8.0)
        ax.set_yticks(np.arange(len(depths)))
        ax.set_yticklabels(ylabels, fontsize=8.0)
        ax.set_xlabel("Centered Steering Multiplier (alpha)")
        ax.set_ylabel("Layer Depth (Layer, Leverage%)")
        ax.set_title(f"{short_name(mid)} ({n_layers}L)\n{paradigm}", fontsize=10.3)
        ax.grid(False)

    for k in range(len(present), nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)

    patches = [mpatches.Patch(color=MODE_COLORS[m], label=MODE_LABELS[m]) for m in MODE_ORDER]
    fig.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=5, fontsize=9.0)
    fig.suptitle(
        "R2-B 2D Layer-Depth x Fine Centered-Alpha Phase Diagrams (Median PPL Ratio, Pure rep_penalty=1.0)",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, fig_dir, "fig6_depth_phase_maps")

    report_lines.extend([
        "## R2-B. 2D Depth x Centered-Alpha Phase Summary (First Non-Lucid Alpha by Depth)",
        "",
        "| Model | Paradigm | 15% | 33% | 50% | 67% | 83% | 92% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for nm, par, cdict in depth_summary:
        cols = [f"{cdict.get(d):.2f}" if cdict.get(d) is not None else ">4.0" for d in depths]
        report_lines.append(f"| **{nm}** | {par} | " + " | ".join(cols) + " |")
    report_lines.append("")


# =============================================================================
# FIGURE 7: R2-C TRUE SCALE LADDER + BASE/INSTRUCT + PURE DELTANET
# =============================================================================
def plot_r2c_scale_and_controls(in_dir, fig_dir, report_lines):
    runs = load_jsonl(
        os.path.join(in_dir, "scale_control_runs.jsonl"),
        lambda r: (r["model_id"], r["prompt_id"], r["sweep_mode"], r["applied_alpha"]),
    )
    anats = load_jsonl(os.path.join(in_dir, "scale_control_anatomy.jsonl"), lambda r: r["model_id"])
    if not runs:
        print("  [R2-C] No scale_control_runs.jsonl found yet — skipping Fig 7.")
        return

    anat_map = {a["model_id"]: a for a in anats}
    by_model = defaultdict(list)
    for r in runs:
        by_model[r["model_id"]].append(r)

    def calc_crit_alpha(recs, thresh=3.0):
        c_list = []
        for pid in ("P1_storm", "P2_stoic", "P3_fridge"):
            precs = sorted([r for r in recs if r["prompt_id"] == pid and r["sweep_mode"] == "centered_alpha"],
                           key=lambda x: x["applied_alpha"])
            prev = None
            for r in precs:
                if r["applied_alpha"] <= 0:
                    prev = r
                    continue
                pr = r.get("ppl_ratio")
                if (safe_pos(pr) and pr >= thresh) or r.get("collapsed"):
                    if prev is not None and safe_pos(pr) and safe_pos(prev.get("ppl_ratio")) and prev["ppl_ratio"] < thresh <= pr:
                        frac = (math.log(thresh) - math.log(prev["ppl_ratio"])) / max(math.log(pr) - math.log(prev["ppl_ratio"]), 1e-8)
                        c_list.append(prev["applied_alpha"] + frac * (r["applied_alpha"] - prev["applied_alpha"]))
                    else:
                        c_list.append(r["applied_alpha"])
                    break
                prev = r
        return float(np.mean(c_list)) if c_list else None

    fig, (ax_sc, ax_bi, ax_or) = plt.subplots(1, 3, figsize=(20.2, 5.9))

    # --- Panel A: True Scale Ladder (Qwen3 0.6B -> 14B/32B) ---
    scale_mids = sorted(
        [m for m, rs in by_model.items() if rs[0].get("track") == "scale_ladder"],
        key=lambda m: by_model[m][0].get("params_b", 0),
    )
    sc_colors = plt.cm.viridis(np.linspace(0.10, 0.90, max(1, len(scale_mids))))
    scale_pts = []
    for mid, col in zip(scale_mids, sc_colors):
        recs = [r for r in by_model[mid] if r["sweep_mode"] == "centered_alpha" and safe_pos(r.get("ppl_ratio"))]
        pb = by_model[mid][0].get("params_b", 0)
        by_a = defaultdict(list)
        for r in recs:
            by_a[r["applied_alpha"]].append(min(r["ppl_ratio"], 500.0))
        xs = sorted(by_a.keys())
        ys = [float(np.median(by_a[x])) for x in xs]
        ca = calc_crit_alpha(by_model[mid])
        lbl = f"Qwen3-{pb:g}B" + (f" (a_c={ca:.2f})" if ca else "")
        ax_sc.plot(xs, ys, color=col, lw=2.5, marker="o", ms=5.5, label=lbl)
        if ca is not None and pb > 0:
            scale_pts.append((pb, ca))

    ax_sc.set_yscale("log")
    ax_sc.axhline(3.0, color="#DC2626", ls=":", lw=1.3)
    ax_sc.set_xlabel("Centered Steering Multiplier (alpha)")
    ax_sc.set_ylabel("Median Self-PPL Ratio [log, cap 500x]")
    ax_sc.set_title("A. True Scale Ladder (Qwen3 Architecture Held Constant)")
    ax_sc.legend(loc="upper left", fontsize=8.3)

    if len(scale_pts) >= 2:
        p_arr = np.array([p[0] for p in scale_pts])
        a_arr = np.array([p[1] for p in scale_pts])
        cv_sc = float(np.std(a_arr) / max(np.mean(a_arr), 1e-8)) * 100.0
        ax_sc.text(
            0.97, 0.05,
            f"Scale Span: {p_arr.min():g}B -> {p_arr.max():g}B ({p_arr.max()/p_arr.min():.0f}x)\n"
            f"alpha_crit mean = {np.mean(a_arr):.2f} (CV={cv_sc:.1f}%)",
            transform=ax_sc.transAxes, ha="right", va="bottom", fontsize=8.2, family="monospace",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#94A3B8"),
        )

    # --- Panel B: Base vs Instruct Paired Control ---
    bi_pairs = [
        ("Qwen/Qwen3-4B-Base",             "#0072B2", "--", "s", "Qwen3-4B Base"),
        ("Qwen/Qwen3-4B",                  "#0072B2", "-",  "o", "Qwen3-4B Instruct"),
        ("tiiuae/falcon-mamba-7b",         "#E69F00", "--", "^", "Falcon-Mamba-7B Base"),
        ("tiiuae/falcon-mamba-7b-instruct","#E69F00", "-",  "*", "Falcon-Mamba-7B Instruct"),
    ]
    for mid, col, ls, mk, lbl in bi_pairs:
        if mid not in by_model:
            continue
        recs = [r for r in by_model[mid] if r["sweep_mode"] == "centered_alpha" and safe_pos(r.get("ppl_ratio"))]
        by_a = defaultdict(list)
        for r in recs:
            by_a[r["applied_alpha"]].append(min(r["ppl_ratio"], 500.0))
        xs = sorted(by_a.keys())
        ys = [float(np.median(by_a[x])) for x in xs]
        loop_pct = np.mean([1.0 if r.get("intra_tick_loop") else 0.0 for r in recs if r["applied_alpha"] >= 1.70]) * 100.0
        ax_bi.plot(xs, ys, color=col, ls=ls, lw=2.5, marker=mk, ms=6.0, label=f"{lbl} (loop={loop_pct:.0f}%)")

    ax_bi.set_yscale("log")
    ax_bi.axhline(3.0, color="#DC2626", ls=":", lw=1.3)
    ax_bi.set_xlabel("Centered Steering Multiplier (alpha)")
    ax_bi.set_ylabel("Median Self-PPL Ratio [log, cap 500x]")
    ax_bi.set_title("B. Post-Training Control: Base vs. Instruct Pairs")
    ax_bi.legend(loc="upper left", fontsize=8.2)

    # --- Panel C: 3-Seed Causal Ortho Control @ alpha=2.15 (All R2-C Models + Pure Qwen3.5-4B) ---
    or_rows = []
    for mid, recs in by_model.items():
        t_v = [r["ppl_ratio"] for r in recs if r["sweep_mode"] == "centered_alpha" and abs(r["applied_alpha"] - 2.15) < 0.02 and safe_pos(r.get("ppl_ratio"))]
        o_v = [r["ppl_ratio"] for r in recs if r["sweep_mode"].startswith("ortho_") and safe_pos(r.get("ppl_ratio"))]
        if t_v and o_v:
            tm = float(np.mean(t_v))
            om = float(np.mean(o_v))
            or_rows.append((short_name(mid), tm, om, tm / max(om, 1e-8)))
    or_rows.sort(key=lambda x: x[3])

    yp = np.arange(len(or_rows))
    for i, (nm, tm, om, rat) in enumerate(or_rows):
        ax_or.plot([om, tm], [i, i], color=("#2563EB" if rat < 1 else "#94A3B8"), lw=2.2, zorder=2)
    ax_or.scatter([r[2] for r in or_rows], yp, color="#0072B2", s=75, marker="s", label="3-Seed Random Ortho (a=2.15)", zorder=4)
    ax_or.scatter([r[1] for r in or_rows], yp, color="#D55E00", s=82, marker="o", label="On-Manifold Topic (a=2.15)", zorder=5)
    for i, (nm, tm, om, rat) in enumerate(or_rows):
        ax_or.text(max(tm, om) * 1.15, i, f"{rat:.2f}x", va="center", fontsize=8.2, color="#334155")

    ax_or.set_xscale("log")
    ax_or.axvline(3.0, color="#DC2626", ls=":", lw=1.2)
    ax_or.set_yticks(yp)
    ax_or.set_yticklabels([r[0] for r in or_rows], fontsize=8.5)
    ax_or.set_xlabel("Mean Self-PPL Ratio @ alpha = 2.15 [log]")
    ax_or.set_title("C. 3-Seed Causal Control + Pure Qwen3.5-4B DeltaNet")
    if or_rows:
        ax_or.set_xlim(0.5, max(max(r[1], r[2]) for r in or_rows) * 4.5)
    ax_or.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "R2-C Scale Ladder, Post-Training Base-vs-Instruct Controls & Pure DeltaNet Validation",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, fig_dir, "fig7_scale_and_controls")

    # Append R2-C table to Markdown report
    report_lines.extend([
        "## R2-C. Scale Ladder, Base-vs-Instruct & Pure DeltaNet Summary",
        "",
        "| Model | Track | Params | Variant | Sensor | Sink | PoolCoh | `alpha_crit` | High-Alpha Loop% | Topic / 3-Seed Ortho @2.15 |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for mid in sorted(by_model.keys(), key=lambda m: (by_model[m][0].get("track", ""), by_model[m][0].get("params_b", 0))):
        recs = by_model[mid]
        a = anat_map.get(mid, {})
        ca = calc_crit_alpha(recs)
        hi = [r for r in recs if r["sweep_mode"] == "centered_alpha" and r["applied_alpha"] >= 1.70]
        lp = np.mean([1.0 if r.get("intra_tick_loop") else 0.0 for r in hi]) * 100.0 if hi else 0.0
        tv = [r["ppl_ratio"] for r in recs if r["sweep_mode"] == "centered_alpha" and abs(r["applied_alpha"] - 2.15) < 0.02 and safe_pos(r.get("ppl_ratio"))]
        ov = [r["ppl_ratio"] for r in recs if r["sweep_mode"].startswith("ortho_") and safe_pos(r.get("ppl_ratio"))]
        tor = f"{np.mean(tv)/max(np.mean(ov),1e-8):.2f}x" if (tv and ov) else "N/A"
        ca_s = f"{ca:.2f}" if ca is not None else ">3.60"
        sens = f"L{a.get('sensor_layer')}/{a.get('num_layers')}" if a else "?"
        sk = f"{a.get('sink_ratio', 0):.2f}x" if a else "?"
        pc = f"{a.get('pooling_coherence', 0):.2f}" if a else "?"
        report_lines.append(
            f"| **{short_name(mid)}** | {recs[0].get('track')} | {recs[0].get('params_b')}B | {recs[0].get('variant')} | "
            f"{sens} | {sk} | {pc} | {ca_s} | {lp:.0f}% | {tor} |"
        )
    report_lines.append("")


def main():
    parser = argparse.ArgumentParser(description="Plot Oneiros Loom Round-2 Brutal Suite")
    parser.add_argument("--in-dir", default=None)
    args = parser.parse_args()

    in_dir = resolve_round2_dir(args.in_dir)
    fig_dir = os.path.join(in_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    print(f"[Round2-Plot] Reading from: {in_dir}")

    report_lines = [
        "# Oneiros Loom — Round-2 Brutal Mechanistic Interpretability Report",
        "",
        "Pure unbiased sampling (`rep_penalty=1.0`, `T=0.75`, `top_p=0.92`, `seed=42`) | Mode C (`0.000000` prefill diff)",
        "",
    ]

    plot_r2a_autopsy(in_dir, fig_dir, report_lines)
    plot_r2b_depth_maps(in_dir, fig_dir, report_lines)
    plot_r2c_scale_and_controls(in_dir, fig_dir, report_lines)

    report_path = os.path.join(in_dir, "round2_stats_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print(f"  [Saved] {report_path}")
    print("\n[Round2-Plot] ALL AVAILABLE ROUND-2 FIGURES & REPORT GENERATED!")


if __name__ == "__main__":
    main()