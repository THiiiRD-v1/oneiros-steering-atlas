# Centered Semantic-Radius Invariance & Architectural Failure Modes Under Activation Steering

[![Preprint](https://img.shields.io/badge/Preprint-December%202026-b31b1b.svg)](paper/paper.tex)
[![Models](https://img.shields.io/badge/Checkpoints-31%20Open--Weight%20(0.6B--14B)-2563eb.svg)](#1-scope--experimental-protocol)
[![Paradigms](https://img.shields.io/badge/Architectures-10%20Paradigms-059669.svg)](#1-scope--experimental-protocol)
[![Harness](https://img.shields.io/badge/Engine-Oneiros%20Loom%20v5.6.7-7c3aed.svg)](https://github.com/THiiiRD-v1/oneiros-loom)
[![License: Code MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper%20%26%20Data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)

> **Official research repository, raw telemetry (>2.1 MB JSONL), plotting code, and ArXiv LaTeX source** for:
>
> **Centered Semantic-Radius Invariance and Architectural Failure Modes Under Activation Steering: A Cross-Paradigm Mechanistic Study Across 31 Language Models**
> *Joseph B. Tufano — Independent Research (Oneiros Loom Mechanistic Interpretability Atlas)*

*Looking for the living Wake / NREM / REM interactive runtime engine? See the companion runtime repository: [`oneiros-loom`](https://github.com/THiiiRD-v1/oneiros-loom). This repository freezes the exact **v5.6.7** harness snapshot, datasets, and figures required to reproduce every table and claim in the paper verbatim.*

---

## Hero Figure: Cross-Architecture Scaling Law (18 Baseline Models)

![Centered Semantic-Radius Invariance Across 18 Models](figures/round1/fig1_scaling_law.png)
*Figure 1: Across a 14.5x range in effective per-token leverage (4.9%–70.4%), collapse occurs at a nearly invariant centered steering multiplier ($\alpha_{\text{crit}} \approx 1.0\text{–}2.0$, power-law slope $\beta = -0.028$, $R^2 = 0.0039$, $\text{CV} = 26.1\%$), whereas raw L2-norm normalization widens cross-model dispersion by $+85.0\%$ ($\text{CV} = 48.4\%$).*

---

## Executive Summary: Five Core Empirical Discoveries

1. **Centered Semantic-Radius Invariance (Figs 1, 7A, 8B):**
   - Across an 18-model baseline atlas spanning a **14.5x** spread in per-token residual leverage (`4.9%–70.4%`), collapse occurs at a shared centered multiplier $\alpha_{\text{crit}} \approx 1.0\text{–}2.0$ ($\beta = -0.028$, $R^2 = 0.0039$, $\text{CV} = 26.1\%$), while naive L2-norm scaling worsens dispersion by **+85.0%** ($\text{CV} = 48.4\%$).
   - Holding architecture strictly constant across a **23.3x parameter ladder** (`Qwen3 0.6B -> 14B`), $\alpha_{\text{crit}}$ stays flat ($\text{mean} = 1.11$, $\text{CV} = 15.8\%$, log-log slope $= -0.011$, $R^2 = 0.006$).
   - Scaling four distinct paradigms to **12B–14B** (`OLMo-2-13B`, `gemma-3-12b`, `Nemotron-Nano-12B-v2`, `Ministral-3-14B`) tightens convergence further ($\text{mean} = 1.57$, **$\text{CV} = 10.6\%$**).

2. **The Attention-Sink Wall vs. the Zero-Sink Club (Figs 2, 8A):**
   - Softmax-attention Transformers concentrate up to **68.9x** residual norm energy on Token 0 (`Qwen3-0.6B` `68.92x`, `SmolLM3-3B` `66.56x`).
   - Four architectural families (five Round-1 models) eliminate Token-0 sinks completely ($\le 1.0\times$): **Pure SSM** (`Falcon-Mamba-7B`, `0.70x`), **Mamba-2 Hybrids** (`Nemotron-Nano-9B-v2` `0.98x` $\to$ `12B-v2` `0.90x`; `Bamba-9B-v2` `0.98x`), **Gated DeltaNet** (`Crow-4B` `0.87x`; pure non-LoRA `Qwen3.5-4B` `0.85x`), and **Post-Norm + QK-Norm Dense** (`OLMo-2-7B` `0.28x` $\to$ `OLMo-2-13B` `0.23x`).

3. **The 15-to-3 Subspace Inversion Law & Closed-Loop Autopsy (Figs 3, 5, 5B):**
   - Under norm-matched random-orthogonal controls, on-manifold topic vectors disrupt **15/18** models harder than random static of identical L2 norm, while **3/18** invert (`OLMo-2-7B` `2.4x`, `LFM2-8B-A1B` `3.4x`, `ReLU^2` `AFM-4.5B` `1,181x`).
   - **Falsifying Feedforward Norm Explosion:** Single-pass layer-by-layer Jacobian autopsies prove all six tested models damp off-manifold perturbations relative to on-manifold vectors on a single forward pass (`AFM-4.5B` final gain O/T $= 0.80\times$, 1-step KL O/T $= 0.94\times$). The **1,029.40x** 3-seed inversion is a **closed-loop autoregressive feedback bifurcation**—whereas Pure SSM acts as a step-1 off-manifold low-pass filter, suppressing **71%** of off-manifold logit shift on step 1 (`1-Step KL O/T = 0.29x`).

4. **Species-Specific Collapse Taxonomy, 2D Depth Maps & Scale-Induced Anti-Looping (Figs 4, 6, 7A, 8):**
   - Pure SSM (`Falcon-Mamba-7B`) logs **0% high-push lexical loops**, maintains an early-layer lucid shield (`>4.0` lucid at 15% depth, zero loop cells across 15%–50% depth), and occupies a high-transfer, low-PPL Goldilocks zone.
   - Across all 360 depth $\times$ alpha cells in Figure 6, **Subword Fusion** occurs *exclusively* in mid-late Sparse-MoE routing layers (`OLMoE-1B-7B`, `LFM2-8B-A1B`).
   - Scaling to **12B–14B** preserves $\alpha_{\text{crit}}$ while collapsing high-alpha lexical loop rates from `42%–50%` down to `0%–17%`.

5. **The Post-Training Semantic-Rails Law (Fig 7B–C):**
   - Across three matched Base-vs-Instruct pairs (`Qwen3-4B`, `Qwen3-14B`, and Pure SSM `Falcon-Mamba-7B`), instruction tuning consistently boosts on-manifold selectivity (`Topic / 3-Seed Ortho @ alpha=2.15`) by **1.56x–2.24x** while tightening $\alpha_{\text{crit}}$ by **1.24x–2.23x** without altering static residual anatomy.

---

## Headline Results at a Glance

### Post-Training Semantic-Rails Law (Matched Base vs. Instruct Pairs)

| Matched Pair | Paradigm & Scale | $\alpha_{\text{crit}}$ (Base $\to$ Inst) | Tightening | Topic / 3-Seed Ortho @ 2.15 | Selectivity Jump | High-Alpha Loop% |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3-4B** | Dense GQA, 4B | 2.01 $\to$ **0.90** | **2.23x tighter** | 1.21x $\to$ **2.71x** | **2.24x sharper** | 8% $\to$ 42% |
| **Qwen3-14B** | Dense GQA, 14B | 1.62 $\to$ **1.19** | **1.36x tighter** | 1.36x $\to$ **2.12x** | **1.56x sharper** | 17% $\to$ 8% |
| **Falcon-Mamba-7B** | Pure SSM, 7B | 2.67 $\to$ **2.16** | **1.24x tighter** | 0.99x $\to$ **1.91x** | **1.93x sharper** | 25% $\to$ **0%** |

### Cross-Paradigm Big-Sibling Validation (12B–14B)

| Family (Little $\to$ Big) | Paradigm | Big Sensor | Sink (L $\to$ B) | PoolCoh (L $\to$ B) | $\alpha_{\text{crit}}$ (L $\to$ B) | Big Loop% | Topic/Ortho (R1 $\to$ Big) |
|---|---|---|---:|---:|---:|---:|---:|
| **OLMo-2-7B $\to$ 13B** | Post-Norm + QK-Norm | L26/40 | 0.28x $\to$ **0.23x** | 0.63 $\to$ **0.68** | 1.51 $\to$ **1.65** | **0%** | 0.41x $\to$ **1.05x** |
| **gemma-3-4b $\to$ 12b** | 5:1 Sliding/Global | L30/48 | 6.91x $\to$ **10.22x** | 0.98 $\to$ **0.94** | 0.74 $\to$ **1.28** | **8%** | 2.20x $\to$ **0.08x** |
| **Nemotron-9B $\to$ 12B-v2** | Mamba-2 Hybrid | L44/62 | 0.98x $\to$ **0.90x** | 0.74 $\to$ **0.76** | 1.74 $\to$ **1.70** | **8%** | 1.61x $\to$ **1.40x** |
| **Ministral-3-8B $\to$ 14B** | Dense GQA (Mistral-3) | L26/40 | 40.32x $\to$ **26.04x** | 0.66 $\to$ **0.74** | 1.52 $\to$ **1.63** | **17%** | 1.45x $\to$ **0.85x** |

---

## 1. Scope & Experimental Protocol

All 31 open-weight checkpoints (`0.6B–14B`) were evaluated in **native unquantized `bfloat16`** on NVIDIA L4 (24 GB) and A100-SXM4 (40 GB) GPUs under four strict controls:

- **Mode C Generation-Only Steering (`0.000000` prefill diff):** Hooks explicitly guard Step 0 (prompt prefill) and activate strictly during autoregressive decode steps ($t \ge 1$).
- **Strictly Unbiased Sampling:** `repetition_penalty = 1.0`, `temperature = 0.75`, `top_p = 0.92`, `seed = 42`, `do_sample = True`.
- **Thinking-Trace Isolation:** CoT reasoning tokens are suppressed via native template toggles or empty thinking-tag prefill so telemetry measures answer tokens directly.
- **Centered Concept Vectors:** $v_{\text{centered}} = h_{\text{topic}} - \mu_{\text{base}}$, where $\mu_{\text{base}}$ is an 8-prompt decode-time neutral calibration baseline at ~2/3 depth (snapping to the nearest global-attention layer on sliding-window hybrids).

---

## 2. Repository Layout

```text
oneiros-steering-atlas/
├── README.md                              # Project overview & reproduction guide
├── CITATION.cff                           # One-click GitHub citation metadata
├── LICENSE                                # MIT License
├── paper/
│   ├── paper.tex                          # Compile-ready ArXiv / Overleaf LaTeX manuscript
│   ├── references.bib                     # BibTeX bibliography (10 verified references)
│   └── OVERLEAF_README.txt                # 60-second Overleaf & ArXiv upload instructions
├── figures/
│   ├── round1/                            # Figs 1–4 (.png + vector .svg)
│   └── round2/                            # Figs 5, 5B, 6, 7, 8 (.png + vector .svg)
├── data/
│   ├── round1/                            # scaling_runs.jsonl, scaling_anatomy.jsonl, scaling_summary.csv, atlas_stats_report.md
│   ├── round2/                            # autopsy_*.jsonl, depth_phase_runs.jsonl, scale_control_*.jsonl, round2_stats_report.md
│   └── big_siblings/                      # 12B–14B scale_control_*.jsonl, big_siblings_report.md
├── scripts/
│   ├── steering_scaling_bench.py # Round-1 18-model benchmark runner
│   ├── plot_scaling_atlas.py              # Regenerates Figs 1–4 + Round-1 stats report
│   ├── round2_brutal_suite.py             # R2-A autopsy, R2-B 2D depth maps, R2-C scale & controls
│   ├── plot_round2_atlas.py               # Regenerates Figs 5, 5B, 6, 7 + Round-2 stats report
│   └── plot_big_siblings.py               # Regenerates Fig 8 + Big-Sibling paired report
└── runtime/
    └── wake_loop_v5_4.py                  # Frozen Oneiros Loom v5.6.7 multi-backbone steering harness
```

---

## 3. Reproducing Figures & Benchmarks

### Environment Setup

```bash
pip install -r requirements.txt
```

### Regenerate All 9 Publication Figures Directly From Archived JSONL Logs (CPU, <15 Seconds)

```bash
# Round 1 Atlas (Figs 1–4)
python scripts/plot_scaling_atlas.py --in-dir data/round1

# Round 2 Mechanistic Follow-Ups (Figs 5, 5B, 6, 7)
python scripts/plot_round2_atlas.py --in-dir data/round2

# Cross-Paradigm 12B–14B Big-Sibling Validation (Fig 8)
python scripts/plot_big_siblings.py --in-dir data/big_siblings --fig-dir figures/round2
```

### Re-Run GPU Sweeps From Scratch (Requires CUDA GPU, 24–40 GB VRAM for Native `bfloat16`)

```bash
# Example: Round-1 Pure Mamba-1 pilot
python scripts/steering_scaling_bench.py --pilot --out-dir data/round1

# Example: R2-A Downstream Autopsy on AFM-4.5B
python scripts/round2_brutal_suite.py --exp autopsy --models arcee-ai/AFM-4.5B --out-dir data/round2

# Example: R2-B 2D Depth x Centered-Alpha Phase Map on Falcon-Mamba-7B
python scripts/round2_brutal_suite.py --exp depth --models tiiuae/falcon-mamba-7b-instruct --out-dir data/round2

# Example: R2-C Scale Ladder / Base-vs-Instruct / Big Siblings
python scripts/round2_brutal_suite.py --exp scale --models allenai/OLMo-2-1124-13B-Instruct --out-dir data/big_siblings
```

---

## 4. Citation

If you use this dataset, methodology, or codebase in your research, please cite:

```bibtex
@misc{tufano2026semanticradius,
  author       = {Tufano, Joseph B.},
  title        = {Centered Semantic-Radius Invariance and Architectural Failure Modes Under Activation Steering: A Cross-Paradigm Mechanistic Study Across 31 Language Models},
  year         = {2026},
  month        = dec,
  note         = {Preprint, Oneiros Loom Mechanistic Interpretability Atlas},
  url          = {https://github.com/THiiiRD-v1/oneiros-steering-atlas}
}
```

---

## 5. License

- **Code & Scripts (`scripts/`, `runtime/`):** Released under the [MIT License](LICENSE).
- **Manuscript, Figures & Benchmark Telemetry (`paper/`, `figures/`, `data/`):** Released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA).
- **Upstream Models:** Open-weight checkpoints remain subject to their respective licenses on Hugging Face.
