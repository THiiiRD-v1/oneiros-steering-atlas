#!/usr/bin/env python3
"""
Oneiros Loom — Fig 8: Cross-Paradigm Big-Sibling Validation Plotter
===================================================================
Compares the 4 large-scale (12B-14B) sibling checkpoints directly against their
Round-1 little siblings across 4 distinct architectural paradigms:
  1. OLMo-2-7B -> OLMo-2-13B              (Post-Norm + QK-Norm Zero-Sink Inverter)
  2. gemma-3-4b -> gemma-3-12b            (5:1 Sliding/Global Hybrid, Tight Cone)
  3. Nemotron-Nano-9B-v2 -> 12B-v2        (Mamba-2 Hybrid, Zero-Sink)
  4. Ministral-3-8B -> Ministral-3-14B    (Dense GQA, Mistral-3 VLM-wrapped)
"""

import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

SIBLING_SPECS = [
    {
        "model_id": "allenai/OLMo-2-1124-13B-Instruct",
        "big_short": "OLMo-2-13B",
        "little_short": "OLMo-2-7B",
        "family_label": "OLMo-2\n(7B -> 13B)",
        "paradigm": "Dense Post-Norm+QK-Norm",
        "little_sink": 0.28,
        "little_coh": 0.62,
        "little_ac": 1.51,
        "little_to": 0.41,
        "color": "#0072B2",
    },
    {
        "model_id": "gghfez/gemma-3-12b-novision",
        "big_short": "gemma-3-12b",
        "little_short": "gemma-3-4b",
        "family_label": "Gemma-3\n(4B -> 12B)",
        "paradigm": "5:1 Sliding/Global Hybrid",
        "little_sink": 6.91,
        "little_coh": 0.98,
        "little_ac": 0.74,
        "little_to": 2.20,
        "color": "#D55E00",
    },
    {
        "model_id": "nvidia/NVIDIA-Nemotron-Nano-12B-v2",
        "big_short": "Nemotron-12B-v2",
        "little_short": "Nemotron-9B-v2",
        "family_label": "Nemotron-v2\n(9B -> 12B)",
        "paradigm": "Mamba-2 Hybrid",
        "little_sink": 0.98,
        "little_coh": 0.75,
        "little_ac": 1.74,
        "little_to": 1.61,
        "color": "#009E73",
    },
    {
        "model_id": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "big_short": "Ministral-3-14B",
        "little_short": "Ministral-3-8B",
        "family_label": "Ministral-3\n(8B -> 14B)",
        "paradigm": "Dense GQA (Mistral-3)",
        "little_sink": 40.32,
        "little_coh": 0.68,
        "little_ac": 1.52,
        "little_to": 1.45,
        "color": "#CC79A7",
    },
]


def safe_pos(val):
    return val is not None and isinstance(val, (int, float)) and math.isfinite(val) and val > 0


def load_jsonl(path, key_fn):
    if not os.path.isfile(path):
        return []
    dedup = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    r = json.loads(line)
                    dedup[key_fn(r)] = r
                except Exception:
                    pass
    return list(dedup.values())


def calc_crit_alpha(recs, thresh=3.0):
    c_list = []
    for pid in ("P1_storm", "P2_stoic", "P3_fridge"):
        precs = sorted(
            [r for r in recs if r["prompt_id"] == pid and r["sweep_mode"] == "centered_alpha"],
            key=lambda x: x["applied_alpha"],
        )
        prev = None
        for r in precs:
            if r["applied_alpha"] <= 0:
                prev = r
                continue
            pr = r.get("ppl_ratio")
            if (safe_pos(pr) and pr >= thresh) or r.get("collapsed"):
                if prev is not None and safe_pos(pr) and safe_pos(prev.get("ppl_ratio")) and prev["ppl_ratio"] < thresh <= pr:
                    frac = (math.log(thresh) - math.log(prev["ppl_ratio"])) / max(
                        math.log(pr) - math.log(prev["ppl_ratio"]), 1e-8
                    )
                    c_list.append(prev["applied_alpha"] + frac * (r["applied_alpha"] - prev["applied_alpha"]))
                else:
                    c_list.append(r["applied_alpha"])
                break
            prev = r
    return float(np.mean(c_list)) if c_list else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", default="/content/drive/MyDrive/OneirosLoom/benchmarks/round2/big_siblings")
    parser.add_argument("--fig-dir", default="/content/drive/MyDrive/OneirosLoom/benchmarks/round2/figures")
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    runs = load_jsonl(
        os.path.join(args.in_dir, "scale_control_runs.jsonl"),
        lambda r: (r["model_id"], r["prompt_id"], r["sweep_mode"], r["applied_alpha"]),
    )
    anats = load_jsonl(os.path.join(args.in_dir, "scale_control_anatomy.jsonl"), lambda r: r["model_id"])
    anat_map = {a["model_id"]: a for a in anats}
    by_model = defaultdict(list)
    for r in runs:
        by_model[r["model_id"]].append(r)

    present = [s for s in SIBLING_SPECS if s["model_id"] in by_model]
    if not present:
        raise RuntimeError(f"No big sibling results found in {args.in_dir}")

    rows = []
    for sp in present:
        mid = sp["model_id"]
        recs = by_model[mid]
        a = anat_map.get(mid, {})
        ca = calc_crit_alpha(recs)
        hi = [r for r in recs if r["sweep_mode"] == "centered_alpha" and r["applied_alpha"] >= 1.70]
        lp = float(np.mean([1.0 if r.get("intra_tick_loop") else 0.0 for r in hi]) * 100.0) if hi else 0.0
        tv = [r["ppl_ratio"] for r in recs if r["sweep_mode"] == "centered_alpha" and abs(r["applied_alpha"] - 2.15) < 0.02 and safe_pos(r.get("ppl_ratio"))]
        ov = [r["ppl_ratio"] for r in recs if r["sweep_mode"].startswith("ortho_") and safe_pos(r.get("ppl_ratio"))]
        tm = float(np.mean(tv)) if tv else None
        om = float(np.mean(ov)) if ov else None
        tor = (tm / max(om, 1e-8)) if (tm is not None and om is not None) else None
        rows.append({
            **sp,
            "sensor": f"L{a.get('sensor_layer')}/{a.get('num_layers')}" if a else "?",
            "big_sink": a.get("sink_ratio"),
            "big_coh": a.get("pooling_coherence"),
            "big_ac": ca,
            "big_loop": lp,
            "big_tm": tm,
            "big_om": om,
            "big_to": tor,
            "recs": recs,
        })

    fig, (ax_sink, ax_ac, ax_or) = plt.subplots(1, 3, figsize=(20.4, 6.0))
    x = np.arange(len(rows))
    w = 0.35

    # Panel A: Little vs Big Attention-Sink Wall Preservation
    lit_sinks = [r["little_sink"] for r in rows]
    big_sinks = [max(r["big_sink"] or 0.05, 0.05) for r in rows]
    b1 = ax_sink.bar(x - w / 2, lit_sinks, width=w, color="#94A3B8", edgecolor="white", label="Little Sibling (Round 1)")
    b2 = ax_sink.bar(x + w / 2, big_sinks, width=w, color=[r["color"] for r in rows], edgecolor="white", label="Big Sibling (12B-14B)")
    ax_sink.axhline(1.0, color="#DC2626", ls="--", lw=1.6, label="1.0x Zero-Sink Wall")
    ax_sink.set_yscale("log")
    ax_sink.set_xticks(x)
    ax_sink.set_xticklabels([r["family_label"] for r in rows], fontsize=8.8)
    ax_sink.set_ylabel("Token-0 / Content-Token Norm Ratio [log]")
    ax_sink.set_title("A. Zero-Sink & Attention-Sink Preservation")
    for bar, v in zip(b1, lit_sinks):
        ax_sink.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"{v:.2f}x", ha="center", va="bottom", fontsize=7.8, color="#475569")
    for bar, v in zip(b2, big_sinks):
        ax_sink.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax_sink.set_ylim(0.12, max(max(lit_sinks), max(big_sinks)) * 3.8)
    ax_sink.legend(loc="upper left", fontsize=8.2)

    # Panel B: Centered-Alpha Trajectories + Little vs Big alpha_crit
    for r in rows:
        by_a = defaultdict(list)
        for rec in r["recs"]:
            if rec["sweep_mode"] == "centered_alpha" and safe_pos(rec.get("ppl_ratio")):
                by_a[rec["applied_alpha"]].append(min(rec["ppl_ratio"], 500.0))
        xs = sorted(by_a.keys())
        ys = [float(np.median(by_a[a])) for a in xs]
        ac_s = f"{r['big_ac']:.2f}" if r["big_ac"] is not None else ">3.6"
        lbl = f"{r['big_short']} (a_c={ac_s} vs {r['little_ac']:.2f})"
        ax_ac.plot(xs, ys, color=r["color"], lw=2.6, marker="o", ms=5.8, label=lbl)
    ax_ac.axhline(3.0, color="#DC2626", ls=":", lw=1.3, label="3x PPL Collapse Line")
    ax_ac.set_yscale("log")
    ax_ac.set_xlabel("Centered Steering Multiplier (alpha)")
    ax_ac.set_ylabel("Median Self-PPL Ratio [log, cap 500x]")
    ax_ac.set_title("B. Big-Sibling Trajectories & Threshold Stability")
    ax_ac.legend(loc="upper left", fontsize=8.0)

    # Panel C: 3-Seed Causal Subspace Control @ alpha=2.15 (Does OLMo-2-13B Still Invert?)
    yp = np.arange(len(rows))
    for i, r in enumerate(rows):
        if r["big_tm"] is None or r["big_om"] is None:
            continue
        inv = r["big_to"] < 1.0
        col = "#2563EB" if inv else "#94A3B8"
        ax_or.plot([r["big_om"], r["big_tm"]], [i, i], color=col, lw=2.5, zorder=2)
        ax_or.scatter([r["big_om"]], [i], color="#0072B2", s=85, marker="s", zorder=4,
                      label=("3-Seed Random Ortho (a=2.15)" if i == 0 else None))
        ax_or.scatter([r["big_tm"]], [i], color="#D55E00", s=90, marker="o", zorder=5,
                      label=("On-Manifold Topic (a=2.15)" if i == 0 else None))
        mx = max(r["big_tm"], r["big_om"])
        tag = f"{r['big_to']:.2f}x" + ("  [INVERTER!]" if inv else "")
        ax_or.text(mx * 1.16, i, tag, va="center", fontsize=8.4,
                   color=("#1D4ED8" if inv else "#334155"),
                   fontweight=("bold" if inv else "normal"))

    ax_or.axvline(3.0, color="#DC2626", ls=":", lw=1.2)
    ax_or.set_xscale("log")
    ax_or.set_yticks(yp)
    ax_or.set_yticklabels([f"{r['big_short']}\n(R1 {r['little_short']}: {r['little_to']:.2f}x)" for r in rows], fontsize=8.5)
    ax_or.invert_yaxis()
    ax_or.set_xlabel("Mean Self-PPL Ratio @ alpha = 2.15 [log]")
    ax_or.set_title("C. 3-Seed Subspace Control at 12B-14B Scale")
    valid_vals = [v for r in rows for v in (r["big_tm"], r["big_om"]) if safe_pos(v)]
    if valid_vals:
        ax_or.set_xlim(0.5, max(valid_vals) * 9.0)
    ax_or.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Fig 8: Cross-Paradigm Big-Sibling Validation (12B-14B Scale-Up Across 4 Architectures)",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    png = os.path.join(args.fig_dir, "fig8_big_siblings.png")
    svg = os.path.join(args.fig_dir, "fig8_big_siblings.svg")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {png}")

    # Write clean paired comparison Markdown report
    rep_lines = [
        "# Oneiros Loom — Cross-Paradigm Big-Sibling Validation Report (12B-14B)",
        "",
        "Pure unbiased sampling (`rep_penalty=1.0`, `T=0.75`, `top_p=0.92`, `seed=42`) | Mode C (`0.000000` prefill diff)",
        "",
        "| Family | Paradigm | Big Sensor | Sink (Little -> Big) | PoolCoh (L -> B) | `alpha_crit` (L -> B) | Big High-Alpha Loop% | Topic/Ortho (R1 -> Big 3-Seed @2.15) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        bs = f"{r['big_sink']:.2f}x" if r["big_sink"] is not None else "?"
        bc = f"{r['big_coh']:.2f}" if r["big_coh"] is not None else "?"
        ba = f"{r['big_ac']:.2f}" if r["big_ac"] is not None else ">3.60"
        bt = f"{r['big_to']:.2f}x" if r["big_to"] is not None else "N/A"
        rep_lines.append(
            f"| **{r['little_short']} -> {r['big_short']}** | {r['paradigm']} | {r['sensor']} | "
            f"{r['little_sink']:.2f}x -> **{bs}** | {r['little_coh']:.2f} -> **{bc}** | "
            f"{r['little_ac']:.2f} -> **{ba}** | {r['big_loop']:.0f}% | "
            f"{r['little_to']:.2f}x -> **{bt}** |"
        )
    rep_path = os.path.join(args.in_dir, "big_siblings_report.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(rep_lines) + "\n")
    print(f"  [Saved] {rep_path}")


if __name__ == "__main__":
    main()