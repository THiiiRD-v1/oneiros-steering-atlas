# Oneiros Atlas

### Semantic-Radius Invariance and Steering Failure Modes: A Cross-Paradigm Mechanistic Study Across 31 Language Models

[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF%20(v1.1.1)-b31b1b.svg)](paper/paper.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24988414-steelblue.svg)](https://doi.org/10.5281/zenodo.24988414)
[![Distributed Authorship](https://img.shields.io/badge/Methodology-Distributed%20Authorship-darkgoldenrod.svg)](https://doi.org/10.5281/zenodo.25142369)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-31%20(0.6B--14B)-2563eb.svg)](#1-scope--experimental-protocol)
[![Paradigms](https://img.shields.io/badge/Paradigms-10%20Architectures-059669.svg)](#1-scope--experimental-protocol)
[![Runtime](https://img.shields.io/badge/Runtime-Oneiros%20Loom%20v5.6.7-39FF14.svg)](https://github.com/THiiiRD-v1/oneiros-loom)
[![Public Briefing](https://img.shields.io/badge/Public%20Briefing-Plain--English%20Guide-darkblue.svg)](https://doi.org/10.5281/zenodo.25313890)
[![Paper 2: Rosetta](https://img.shields.io/badge/Paper%202-Oneiros%20Rosetta-6B21A8.svg)](https://doi.org/10.5281/zenodo.25105746)
[![Paper 3: Firewall](https://img.shields.io/badge/Paper%203-Oneiros%20Firewall-581C87.svg)](https://doi.org/10.5281/zenodo.25144434)
[![Paper 4: Polygraph](https://img.shields.io/badge/Paper%204-Oneiros%20Polygraph-3B0764.svg)](https://doi.org/10.5281/zenodo.25249529)
[![Paper 5: Neuralese](https://img.shields.io/badge/Paper%205-Oneiros%20Neuralese-240046.svg)](https://doi.org/10.5281/zenodo.25513245)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Paper & Data: CC BY 4.0](https://img.shields.io/badge/Paper%20%26%20Data-CC%20BY%204.0-chocolate.svg)](https://creativecommons.org/licenses/by/4.0/)

> **Joseph B. Tufano** (`THiiiRD-v1`) · Independent Research — Oneiros Loom Mechanistic Interpretability Study · December 2026
> > **New to the Oneiros Quartet? Start Here:** Read the 8-page plain-English synthesis — ***[Inside the Oneiros Loom: How AI Models Think, Break, and Lie](https://doi.org/10.5281/zenodo.25313890)*** (Zenodo Report DOI `10.5281/zenodo.25313890`) — summarizing all four empirical studies, real verbatim transcripts, and honest limitations without the LaTeX wall.

> **Follow-Up Study — Paper 2 ([Oneiros Rosetta](https://github.com/THiiiRD-v1/oneiros-rosetta) · [DOI `10.5281/zenodo.25105746`](https://doi.org/10.5281/zenodo.25105746)):**
> Extends this 31-model single-backbone atlas to **linear cross-architecture activation steering** across 7 checkpoints, 5 paradigms, and 3 residual widths (`2048 ↔ 2560 ↔ 4096`)—showing that the **Zero-Sink** and **off-manifold denoising** physics mapped here directly govern which architectures can absorb translated steering vectors from alien models, and using Pure Mamba-1 to read out collapsed LFM2-8B vs. AFM-4.5B hidden states.

![Figure 1: Cross-Architecture Activation Steering Scaling Law](figures/round1/fig1_scaling_law.png)

*Figure 1: Across a 14.5× range in effective per-token leverage (4.9%–70.4%), collapse occurs at a nearly invariant centered steering multiplier (α<sub>crit</sub> ≈ 1.0–2.0, power-law slope β = −0.028, R² = 0.0039, CV = 26.1%), whereas raw L2-norm normalization widens cross-model dispersion by +85.0% (CV = 48.4%).*

---

## Executive Summary: Five Core Empirical Discoveries

Using **[Oneiros Loom v5.6.7](https://github.com/THiiiRD-v1/oneiros-loom)** with zero-prefill-drift **Mode C** generation-only hooks (`max_abs_diff = 0.000000` on prompt prefill) and strictly unbiased decoding (`repetition_penalty = 1.0`, `T = 0.75`, `top_p = 0.92`, `seed = 42`), we present a controlled cross-paradigm study across **31 unique open-weight checkpoints (0.6B–14B)** spanning **10 architectural paradigms**:

1. **Centered Semantic-Radius Invariance (Figs. 1, 7A, 8B):**
   * Across an 18-model baseline atlas spanning a **14.5×** spread in per-token residual leverage (`4.9%–70.4%`), collapse stays locked near **α<sub>crit</sub> ≈ 1.0–2.0** (**β = −0.028**, **R² = 0.0039**, **CV = 26.1%**). Naive L2-norm scaling (`p = α · L`) widens dispersion by **+85.0%** (**CV = 48.4%**).
   * Invariance holds across a **23.3×** constant-architecture parameter ladder (`Qwen3 0.6B → 14B`: mean **α<sub>crit</sub> = 1.11**, **CV = 15.8%**, slope **−0.011**, **R² = 0.006**) and tightens further across four **12B–14B** cross-paradigm big siblings (mean **α<sub>crit</sub> = 1.57**, **CV = 10.6%**).

2. **The Attention-Sink Wall vs. the Zero-Sink Club (Figs. 2, 8A):**
   * Softmax-attention Transformers concentrate up to **68.9×** norm energy on Token 0, whereas four architectural families exhibit **zero attention sink** (`Token-0 / content norm ≤ 1.0×`): **Pure SSM** (`Falcon-Mamba-7B`, `0.70×`), **Mamba-2 hybrids** (`Nemotron-Nano-9B-v2` `0.98×` → `12B-v2` `0.90×`; `Bamba-9B-v2` `0.98×`), **Gated DeltaNet** (`Crow-4B` `0.87×`; pure non-LoRA `Qwen3.5-4B` `0.85×`), and **Post-Norm + QK-Norm dense Transformers** (`OLMo-2-7B` `0.28×` → `OLMo-2-13B` `0.23×`).

3. **The 15-to-3 Subspace Inversion Law & Closed-Loop Autopsy (Figs. 3, 5, 5B):**
   * Under norm-matched random-orthogonal controls, on-manifold topic vectors disrupt **15 of 18** Round-1 models more strongly than random noise of identical L2 norm, while **3 architectures invert** (`OLMo-2-7B` `2.4×`, `LFM2-8B-A1B` `3.4×`, and ReLU² `AFM-4.5B` `1,181×`).
   * **Single-pass Jacobian autopsies falsify feedforward norm explosion:** every tested inverter damps off-manifold perturbations relative to on-manifold vectors on a single forward pass (`AFM-4.5B` Final Gain O/T = `0.80×`, 1-Step KL O/T = `0.94×`), proving the **1,029.40×** 3-seed inversion is a **closed-loop autoregressive feedback bifurcation** — whereas Pure SSM (`Falcon-Mamba-7B`) filters **71%** of off-manifold logit shift on step 1 (`1-Step KL O/T = 0.29×`).

4. **Species-Specific Collapse Taxonomy & 2D Depth Phase Maps (Figs. 4, 6, 8C):**
   * **Pure SSM** logs **0.0%** high-push lexical looping, an **early-layer shield** (100% lucid past `α = 4.0` at 15% depth), and high-transfer low-PPL steering (`pull = 0.6827` at `7.36×` PPL).
   * **Sparse-MoE** mid-late routing layers (`50%–67%` depth in `OLMoE-1B-7B` and `LFM2-8B-A1B`) uniquely enter a **Subword Fusion** regime absent from all dense and pure-SSM models.
   * Scaling to **12B–14B** suppresses high-alpha loop attractors across paradigms (dropping from **42%–50%** down to **0%–17%**).

5. **The Post-Training Semantic-Rails Law (Fig. 7B–C):**
   * Across three matched **Base-vs-Instruct** checkpoint pairs (`Qwen3-4B`, `Qwen3-14B`, and Pure SSM `Falcon-Mamba-7B`), instruction tuning increases on-manifold subspace selectivity (`Topic / 3-Seed Ortho @ 2.15`) by **1.56×–2.24×** while tightening **α<sub>crit</sub>** by **1.24×–2.23×** without altering static Sink Ratio or Pooling Coherence.

---

## 1. Visual Atlas Gallery (All 9 Figures)

All figures are archived in both high-resolution `.png` and publication vector `.svg` formats inside `figures/`.

| Figure | Campaign | Key Finding | Preview |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | Round 1 (18 models) | Centered Semantic-Radius Invariance (`β = −0.028`, `CV = 26.1%` vs. `48.4%`) | [`fig1_scaling_law.png`](figures/round1/fig1_scaling_law.png) |
| **Fig. 2** | Round 1 (18 models) | `1.0×` Attention-Sink Wall vs. 5-model Zero-Sink Club & anisotropy cones | [`fig2_residual_anatomy.png`](figures/round1/fig2_residual_anatomy.png) |
| **Fig. 3** | Round 1 (18 models) | 15-to-3 Subspace Inversion Law (`Topic` vs. norm-matched `Ortho` at `p = 1.25`) | [`fig3_causal_ortho_control.png`](figures/round1/fig3_causal_ortho_control.png) |
| **Fig. 4** | Round 1 (18 models) | Failure-Mode Taxonomy & Storm → Fridge Cross-Topic Transfer Goldilocks Zone | [`fig4_collapse_taxonomy.png`](figures/round1/fig4_collapse_taxonomy.png) |
| **Fig. 5** | Round 2A (6 models) | Layer-by-layer single-pass Jacobian perturbation gain `G(l)` (falsifies explosion) | [`fig5_autopsy_jacobian.png`](figures/round2/fig5_autopsy_jacobian.png) |
| **Fig. 5B** | Round 2A (6 models) | Single-pass Gain/KL damping vs. 3-seed 64-token closed-loop bifurcation (`1,029×`) | [`fig5b_autopsy_summary.png`](figures/round2/fig5b_autopsy_summary.png) |
| **Fig. 6** | Round 2B (6 models) | 2D Depth (`15%–92%`) × Centered-α (`0–4.0`) Phase Maps (360 cells) | [`fig6_depth_phase_maps.png`](figures/round2/fig6_depth_phase_maps.png) |
| **Fig. 7** | Round 2C (10 models) | `23.3×` Qwen3 Scale Ladder (`0.6B–14B`) & 3-Pair Base-vs-Instruct Semantic Rails | [`fig7_scale_and_controls.png`](figures/round2/fig7_scale_and_controls.png) |
| **Fig. 8** | Big Siblings (4 models) | 12B–14B Cross-Paradigm Validation (`CV = 10.6%`, `OLMo-2-13B` `0.23×` sink, anti-looping) | [`fig8_big_siblings.png`](figures/round2/fig8_big_siblings.png) |

---

## 2. Repository Structure

```text
oneiros-steering-atlas/
├── README.md                                 # Project overview, discoveries & reproduction guide
├── CITATION.cff                              # Machine-readable GitHub citation metadata
├── LICENSE                                   # MIT License (code & scripts)
├── LICENSE-DATA                              # CC BY 4.0 License (paper, figures & telemetry)
├── requirements.txt                          # Python dependencies for plotting & GPU sweeps
├── .gitignore
├── paper/
│   ├── paper.tex                             # Complete ArXiv/Overleaf LaTeX manuscript
│   ├── references.bib                        # Verified BibTeX bibliography
│   └── OVERLEAF_README.txt                   # 4-step Overleaf / pdfLaTeX build instructions
├── figures/
│   ├── round1/                               # fig1–fig4 (.png + .svg)
│   └── round2/                               # fig5, fig5b, fig6, fig7, fig8 (.png + .svg)
├── data/
│   ├── round1/
│   │   ├── scaling_summary.csv               # 18-model Round-1 summary table
│   │   ├── scaling_anatomy.jsonl             # Per-model residual anatomy & calibration stats
│   │   ├── scaling_runs.jsonl                # 864 full Round-1 generation telemetry records
│   │   └── atlas_stats_report.md             # Automated Round-1 statistical report
│   ├── round2/
│   │   ├── autopsy_jacobian.jsonl            # R2-A layer-by-layer single-pass gain & 1-step KL
│   │   ├── autopsy_autoregressive.jsonl      # R2-A 3-seed 64-token autoregressive verification
│   │   ├── depth_phase_runs.jsonl            # R2-B 360-cell Depth × Alpha phase sweeps
│   │   ├── scale_control_anatomy.jsonl       # R2-C 10-model scale & Base/Instruct anatomy
│   │   ├── scale_control_runs.jsonl          # R2-C full generation & 3-seed ortho telemetry
│   │   └── round2_stats_report.md            # Automated Round-2 statistical report
│   └── big_siblings/
│       ├── scale_control_anatomy.jsonl       # 4-model 12B–14B big-sibling anatomy
│       ├── scale_control_runs.jsonl          # 4-model 12B–14B generation & 3-seed ortho logs
│       └── big_siblings_report.md            # Automated Big-Siblings statistical report
├── scripts/
│   ├── steering_scaling_bench.py             # Round-1 18-model benchmark runner
│   ├── plot_scaling_atlas.py                 # Regenerates Figs. 1–4 + Round-1 stats report
│   ├── round2_brutal_suite.py                # R2-A, R2-B, R2-C & Big-Siblings GPU runner
│   ├── plot_round2_atlas.py                  # Regenerates Figs. 5–7 + Round-2 stats report
│   └── plot_big_siblings.py                  # Regenerates Fig. 8 + Big-Siblings report
└── runtime/
    └── wake_loop_v5_4.py                     # Frozen Oneiros Loom v5.6.7 steering harness
```

---

## 3. Reproducing Figures & Benchmarks

### Fast CPU Reproduction of All 9 Figures (< 15 seconds)

All plots and statistical reports can be regenerated directly from the archived JSONL logs on a standard CPU:

```bash
pip install -r requirements.txt

# Regenerate Round-1 Atlas (Figs. 1–4 + atlas_stats_report.md)
python scripts/plot_scaling_atlas.py --in-dir data/round1

# Regenerate Round-2 Atlas (Figs. 5, 5B, 6, 7 + round2_stats_report.md)
python scripts/plot_round2_atlas.py --in-dir data/round2

# Regenerate Big-Siblings Validation (Fig. 8 + big_siblings_report.md)
python scripts/plot_big_siblings.py --in-dir data/big_siblings --fig-dir figures/round2
```

### Re-Running GPU Sweeps (NVIDIA L4 24 GB or A100 40 GB)

All models run in native `bfloat16` without quantization using the frozen harness in `runtime/wake_loop_v5_4.py`:

```bash
# Example: Round-1 Pure Mamba-1 pilot
python scripts/steering_scaling_bench.py --pilot --out-dir data/round1

# Example: R2-A Downstream Autopsy on AFM-4.5B
python scripts/round2_brutal_suite.py --exp autopsy --models afm4.5b --out-dir data/round2

# Example: R2-B 2D Depth Phase Map on Pure SSM
python scripts/round2_brutal_suite.py --exp depth --models mamba7b --out-dir data/round2

# Example: R2-C Base-vs-Instruct Pair (Qwen3-4B)
python scripts/round2_brutal_suite.py --exp scale --models qwen3_4b_base,qwen3_4b --out-dir data/round2
```

### Compiling the LaTeX Preprint

See [`paper/OVERLEAF_README.txt`](paper/OVERLEAF_README.txt) for 4-step Overleaf or local `pdflatex` compilation using `paper/paper.tex`, `paper/references.bib`, and the 9 PNGs in `figures/`.

---

## 4. Citation

If you use this dataset, methodology, or codebase in your research, please cite:

```bibtex
@misc{tufano2026atlas,
  author       = {Tufano, Joseph B.},
  title        = {Oneiros Atlas: Semantic-Radius Invariance and Steering Failure Modes: A Cross-Paradigm Mechanistic Study Across 31 Language Models},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.1},
  doi          = {10.5281/zenodo.24988414},
  url          = {https://doi.org/10.5281/zenodo.24988414}
}
```

*(GitHub's **"Cite this repository"** button in the right-hand sidebar also reads [`CITATION.cff`](CITATION.cff) directly.)*

---

## 5. License

* **Code & Scripts (`scripts/`, `runtime/`):** Released under the [MIT License](LICENSE).
* **Manuscript, Figures & Benchmark Telemetry (`paper/`, `figures/`, `data/`):** Released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA).
* **Upstream Models:** Open-weight checkpoints remain subject to their respective licenses on Hugging Face.

## The Oneiros Loom Series & Contact

* **Plain-English Briefing (Start Here):** [Inside the Oneiros Loom (`10.5281/zenodo.25313890`)](https://doi.org/10.5281/zenodo.25313890)
* **Runtime Engine:** [Oneiros Loom (`THiiiRD-v1/oneiros-loom`)](https://github.com/THiiiRD-v1/oneiros-loom)
* **Paper 1:** [Oneiros Atlas (`10.5281/zenodo.24988414`)](https://doi.org/10.5281/zenodo.24988414) · [GitHub](https://github.com/THiiiRD-v1/oneiros-steering-atlas)
* **Paper 2:** [Oneiros Rosetta (`10.5281/zenodo.25105746`)](https://doi.org/10.5281/zenodo.25105746) · [GitHub](https://github.com/THiiiRD-v1/oneiros-rosetta)
* **Paper 3:** [Oneiros Firewall (`10.5281/zenodo.25144434`)](https://doi.org/10.5281/zenodo.25144434) · [GitHub](https://github.com/THiiiRD-v1/oneiros-firewall)
* **Paper 4:** [Oneiros Polygraph (`10.5281/zenodo.25249530`)](https://doi.org/10.5281/zenodo.25249529) · [GitHub](https://github.com/THiiiRD-v1/oneiros-polygraph)
* **Paper 5:** [Oneiros Neuralese (`10.5281/zenodo.25513245`)](https://doi.org/10.5281/zenodo.25513245) · [GitHub](https://github.com/THiiiRD-v1/oneiros-neuralese) · [OSF](https://doi.org/10.17605/OSF.IO/GMXPD)
* **Methodology:** [Distributed Authorship (`10.5281/zenodo.25142369`)](https://doi.org/10.5281/zenodo.25142369) · [GitHub](https://github.com/THiiiRD-v1/distributed-authorship)
* **Direct Contact:** `oneirosloom@gmail.com`
