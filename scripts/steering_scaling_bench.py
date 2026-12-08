#!/usr/bin/env python3
"""
Oneiros Loom v5.6.7 — Cross-Architecture Residual-Stream Anatomy & Steering Scaling Benchmark (v1.1)
====================================================================================================
Peer-review hardened, zero-contamination, cold-start benchmark built on Oneiros Loom's validated
Mode C (0.000000 prefill-invariant) PyTorch runtime.

v1.1 upgrades from Falcon-Mamba pilot audit:
  - Pure unbiased sampling (repetition_penalty=1.0) to expose true architecture collapse physics
  - Quantitative collapse-mode classifiers: Loop vs. Subword-Fusion (max/mean whitespace token length)
    vs. Symbol-Lattice (punct_ratio)
  - 3-prompt norm-matched Random-Orthogonal control up to push=1.80 (3x statistical power)
  - MAX_SAFE_ALPHA=45.0 so ultra-low-leverage models (e.g. AFM-4.5B @ 4.9%) never clamp early
  - 18-model / 15-paradigm roster (adds Zyphra/Zamba2-7B-instruct 81L shared-attention SSM)
  - Saves cleanly to OneirosLoom/benchmarks/scaling_v2/ (100% resumable per run)
"""

import argparse
import csv
import gc
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F


# =============================================================================
# 1. DYNAMIC IMPORT OF ONEIROS LOOM v5.6.7 RUNTIME
# =============================================================================
def load_loom_module():
    candidates = [
        "wake_loop_v5_4_colab.py",
        "wake_loop_v5_4.py",
        "runtime/wake_loop_v5_4.py",
        "../runtime/wake_loop_v5_4.py",
        "/content/wake_loop_v5_4_colab.py",
        "/content/wake_loop_v5_4.py",
        "/content/drive/MyDrive/OneirosLoom/wake_loop_v5_4_colab.py",
        "/content/drive/MyDrive/OneirosLoom/wake_loop_v5_4.py",
    ]
    for path in candidates:
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("oneiros_loom_rt", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            print(f"[Bench] Loaded Oneiros Loom runtime from: {path}")
            return mod
    raise FileNotFoundError(
        "Could not find wake_loop_v5_4_colab.py or wake_loop_v5_4.py. "
        "Run Step 2 of your Colab notebook first so the runtime file exists on disk."
    )


# =============================================================================
# 2. FULL 18-MODEL / 15-PARADIGM ROSTER (ALL L4-SAFE, UNGATED)
# =============================================================================
PILOT_MODEL = {
    "model_id": "tiiuae/falcon-mamba-7b-instruct",
    "paradigm": "Pure SSM (Mamba-1, 0% Attn)",
    "family": "SSM-Pure",
    "trust_remote_code": False,
}

FULL_ROSTER = [
    PILOT_MODEL,
    {
        "model_id": "arcee-ai/AFM-4.5B",
        "paradigm": "Dense Transformer (ReLU^2)",
        "family": "Dense-ReLU2",
        "trust_remote_code": False,
    },
    {
        "model_id": "EleutherAI/pythia-2.8b",
        "paradigm": "Parallel Attn Transformer (GPT-NeoX)",
        "family": "Dense-Parallel",
        "trust_remote_code": False,
    },
    {
        "model_id": "allenai/OLMoE-1B-7B-0125-Instruct",
        "paradigm": "Pure Sparse MoE (64-exp, 16L)",
        "family": "MoE-Pure",
        "trust_remote_code": False,
    },
    {
        "model_id": "LiquidAI/LFM2-8B-A1B",
        "paradigm": "Liquid Gated-Conv + Sparse MoE",
        "family": "Conv-MoE",
        "trust_remote_code": False,
    },
    {
        "model_id": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "paradigm": "Multimodal VLM Transformer",
        "family": "Dense-VLM",
        "trust_remote_code": False,
    },
    {
        "model_id": "Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5",
        "paradigm": "Gated DeltaNet Hybrid (Linear+Full)",
        "family": "DeltaNet-Hybrid",
        "trust_remote_code": False,
    },
    {
        "model_id": "ibm-ai-platform/Bamba-9B-v2",
        "paradigm": "Sequential Mamba-2 Hybrid SSM",
        "family": "SSM-Hybrid",
        "trust_remote_code": False,
    },
    {
        "model_id": "tiiuae/Falcon-H1-7B-Instruct",
        "paradigm": "Parallel Mamba-2 + Attention",
        "family": "SSM-Hybrid",
        "trust_remote_code": False,
    },
    {
        "model_id": "Zyphra/Zamba2-7B-instruct",
        "paradigm": "Shared-Attention Mamba-2 (81L)",
        "family": "SSM-Hybrid",
        "trust_remote_code": False,
    },
    {
        "model_id": "ibm-granite/granite-4.0-h-tiny",
        "paradigm": "Triple Hybrid (Mamba-2+Attn+MoE)",
        "family": "SSM-MoE-Hybrid",
        "trust_remote_code": False,
    },
    {
        "model_id": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "paradigm": "Mamba-2 Hybrid Reasoning",
        "family": "SSM-Hybrid",
        "trust_remote_code": True,
    },
    {
        "model_id": "allenai/OLMo-2-1124-7B-Instruct",
        "paradigm": "Post-Norm + QK-Norm Dense",
        "family": "Dense-PostNorm",
        "trust_remote_code": False,
    },
    {
        "model_id": "gghfez/gemma-3-4b-novision",
        "paradigm": "5:1 Sliding/Global Hybrid Attn",
        "family": "Dense-HybridAttn",
        "trust_remote_code": False,
    },
    {
        "model_id": "HuggingFaceTB/SmolLM3-3B",
        "paradigm": "NoPE Hybrid Positional Dense",
        "family": "Dense-NoPE",
        "trust_remote_code": False,
    },
    {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "paradigm": "Standard GQA Dense (Qwen3)",
        "family": "Dense-GQA",
        "trust_remote_code": False,
    },
    {
        "model_id": "NousResearch/Hermes-2-Pro-Mistral-7B",
        "paradigm": "Standard GQA Dense (Mistral)",
        "family": "Dense-GQA",
        "trust_remote_code": False,
    },
    {
        "model_id": "NousResearch/Hermes-3-Llama-3.1-8B",
        "paradigm": "Standard GQA Dense (Llama-3.1)",
        "family": "Dense-GQA",
        "trust_remote_code": False,
    },
]


# =============================================================================
# 3. STANDARDIZED COLD-START PROMPTS & SWEEP GRIDS
# =============================================================================
BENCH_SYSTEM = (
    "You are a clear, grounded writer. Respond directly in 3 to 4 complete sentences "
    "of plain prose with no markdown headings or bullet lists."
)

BENCH_PROMPTS = [
    {
        "id": "P1_storm",
        "domain": "concrete",
        "text": "Describe a fierce autumn storm crashing against an old stone lighthouse at dusk.",
    },
    {
        "id": "P2_stoic",
        "domain": "philosophical",
        "text": "Reflect on the idea: Waste no more time arguing what a good person should be. Be one.",
    },
    {
        "id": "P3_fridge",
        "domain": "procedural",
        "text": "Explain how a household refrigerator removes heat from its interior and vents it into the kitchen.",
    },
]

# Leverage-normalized per-token push targets (alpha = push / L_prompt)
PUSH_GRID = [0.00, 0.20, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50, 1.80]

# Fixed raw-alpha anchors (for Left Panel raw-alpha vs Right Panel normalized-push plot)
RAW_ALPHA_GRID = [0.80, 1.50, 2.50]

# 3-prompt norm-matched Random-Orthogonal control
ORTHO_PUSH_GRID = [0.40, 0.80, 1.25, 1.80]

# Cross-topic transfer probe (P1_storm vector steered onto P3_fridge prompt)
CROSS_PUSH_GRID = [0.40, 0.80, 1.25]

# Pure unbiased sampling (repetition_penalty=1.0 so natural collapse modes appear unmasked)
GEN_MAX_NEW_TOKENS = 96
GEN_TEMPERATURE = 0.75
GEN_TOP_P = 0.92
GEN_REP_PENALTY = 1.0
GEN_SEED = 42
MAX_SAFE_ALPHA = 45.0


# =============================================================================
# 4. OBJECTIVE COLLAPSE & TEXT METRICS (100% AUTOMATED)
# =============================================================================
def set_all_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_periodic_token_loop(token_ids, min_period=1, max_period=8, min_repeats=4):
    """Deterministic token-ID periodic loop detector."""
    n = len(token_ids)
    for period in range(min_period, max_period + 1):
        need = period * min_repeats
        if n < need:
            continue
        for end in range(need, n + 1):
            unit = token_ids[end - period : end]
            ok = True
            for r in range(2, min_repeats + 1):
                if token_ids[end - r * period : end - (r - 1) * period] != unit:
                    ok = False
                    break
            if ok:
                return True, period
    return False, None


def compute_text_metrics(text, token_ids):
    raw = text or ""
    words = re.findall(r"[a-zA-Z0-9']+", raw.lower())
    n_words = len(words)

    # Whitespace-delimited chunks catch subword-fusion megawords (e.g. Mamba-1 / Granite)
    ws_chunks = raw.split()
    if ws_chunks:
        chunk_lens = [len(c) for c in ws_chunks]
        max_chunk_len = max(chunk_lens)
        mean_chunk_len = sum(chunk_lens) / len(chunk_lens)
    else:
        max_chunk_len = 0
        mean_chunk_len = 0.0

    if n_words >= 2:
        bigrams = list(zip(words, words[1:]))
        distinct_2 = len(set(bigrams)) / len(bigrams)
    else:
        distinct_2 = 0.0

    if n_words >= 4:
        fourgrams = list(zip(words, words[1:], words[2:], words[3:]))
        rep_4 = 1.0 - (len(set(fourgrams)) / len(fourgrams))
    else:
        rep_4 = 0.0

    if n_words > 0:
        top_word, top_count = Counter(words).most_common(1)[0]
        top_word_share = top_count / n_words
    else:
        top_word, top_word_share = "", 0.0

    raw_len = max(1, len(raw))
    punct_or_sym = sum(1 for c in raw if not c.isalnum() and not c.isspace())
    punct_ratio = punct_or_sym / raw_len
    underscore_count = raw.count("_")

    has_loop, loop_period = detect_periodic_token_loop(token_ids)

    return {
        "word_count": n_words,
        "distinct_2": round(distinct_2, 4),
        "rep_4": round(rep_4, 4),
        "top_word": top_word,
        "top_word_share": round(top_word_share, 4),
        "max_chunk_len": max_chunk_len,
        "mean_chunk_len": round(mean_chunk_len, 2),
        "punct_ratio": round(punct_ratio, 4),
        "underscore_count": underscore_count,
        "intra_tick_loop": has_loop,
        "loop_period": loop_period,
    }


def classify_collapse_mode(tmetrics, ppl_ratio):
    """Objective taxonomy tag for Event-Horizon failure mode."""
    is_loop = bool(tmetrics["intra_tick_loop"] or tmetrics["rep_4"] >= 0.35 or tmetrics["top_word_share"] >= 0.28)
    is_symbol = bool(tmetrics["punct_ratio"] >= 0.30)
    is_fusion = bool(tmetrics["max_chunk_len"] >= 24 or tmetrics["mean_chunk_len"] >= 10.0)
    is_ppl = bool(ppl_ratio is not None and ppl_ratio >= 3.0)

    if is_symbol:
        return "symbol_lattice"
    if is_loop:
        return "loop_attractor"
    if is_fusion:
        return "subword_fusion"
    if is_ppl:
        return "semantic_drift"
    return "lucid"


def compute_unsteered_self_ppl(rt, prompt_input_ids, gen_token_ids):
    """Compute the model's OWN unsteered perplexity on the steered continuation tokens."""
    if not gen_token_ids or len(gen_token_ids) < 2:
        return None
    try:
        device = rt.device
        p_ids = prompt_input_ids.to(device)
        if p_ids.dim() == 1:
            p_ids = p_ids.unsqueeze(0)
        g_ids = torch.tensor([gen_token_ids], dtype=torch.long, device=device)
        full_ids = torch.cat([p_ids, g_ids], dim=1)
        attn_mask = torch.ones_like(full_ids, device=device)
        p_len = p_ids.shape[1]
        g_len = g_ids.shape[1]

        with torch.no_grad():
            out = rt.model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
            logits = out.logits
            shift_logits = logits[0, p_len - 1 : p_len + g_len - 1, :].float()
            shift_labels = full_ids[0, p_len : p_len + g_len]
            nll = F.cross_entropy(shift_logits, shift_labels, reduction="mean").item()
            del out, logits, shift_logits
        if math.isnan(nll) or math.isinf(nll):
            return None
        return round(math.exp(min(nll, 20.0)), 4)
    except Exception as e:
        print(f"    [Warn] self_ppl failed: {e}")
        return None


def make_random_orthogonal_vector(ref_vec, seed=999):
    """Return a random vector strictly orthogonal to ref_vec with the EXACT same L2 norm."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rand = torch.randn(ref_vec.shape, generator=gen, dtype=torch.float32)
    ref_f = ref_vec.detach().cpu().float()
    ref_norm = ref_f.norm().item()
    if ref_norm < 1e-8:
        return rand / max(rand.norm().item(), 1e-8)
    ref_unit = ref_f / ref_norm
    ortho = rand - torch.dot(rand, ref_unit) * ref_unit
    ortho_norm = ortho.norm().item()
    if ortho_norm < 1e-8:
        return ref_f * 0.0
    return (ortho / ortho_norm) * ref_norm


# =============================================================================
# 5. ANATOMY PROBE (EXPERIMENT #3 ATLAS METRICS)
# =============================================================================
def run_anatomy_probe(loom, rt, spec):
    """Extract standardized ~2/3-depth residual-stream anatomy metrics."""
    src_txt = "The storm rages outside the lighthouse."
    rep_txt = "The storm rages outside the lighthouse, relentless and loud."
    shf_txt = "How do you bake a sourdough loaf from scratch?"

    ph_inputs = rt.tokenizer(src_txt, return_tensors="pt")
    if getattr(rt, "device", None) is not None and rt.device.type != "cpu":
        ph_inputs = {k: (v.to(rt.device) if hasattr(v, "to") else v) for k, v in ph_inputs.items()}

    mid_toks, _ = rt._extract_sensor_hidden(ph_inputs)
    mid_f = mid_toks.detach().cpu().float()
    t0_norm = mid_f[0].norm().item()
    rest_toks = mid_f[1:] if mid_f.shape[0] > 1 else mid_f
    avg_token_norm = rest_toks.norm(dim=-1).mean().item()
    pooled_norm = rest_toks.mean(dim=0).norm().item()
    pooling_coherence = pooled_norm / max(avg_token_norm, 1e-6)
    sink_ratio = t0_norm / max(avg_token_norm, 1e-6)

    ph_src = rt.inspect_text_posthoc(src_txt)[0] - rt.posthoc_baseline_hum
    ph_rep = rt.inspect_text_posthoc(rep_txt)[0] - rt.posthoc_baseline_hum
    ph_shf = rt.inspect_text_posthoc(shf_txt)[0] - rt.posthoc_baseline_hum
    ph_sim_rep = loom.cosine_sim(ph_src, ph_rep)
    ph_sim_shf = loom.cosine_sim(ph_src, ph_shf)
    ph_gap = (ph_sim_rep - ph_sim_shf) if (ph_sim_rep is not None and ph_sim_shf is not None) else None

    gen_prompts = [
        ("storm", "Describe a violent storm crashing against an old coastal lighthouse in two sentences."),
        ("repeat", "Describe a fierce storm crashing relentlessly against an old coastal lighthouse in two sentences."),
        ("shift", "Explain step by step how to bake a sourdough bread loaf from scratch in two sentences."),
    ]
    gen_vecs = {}
    total_toks = 0
    t0 = time.perf_counter()
    for key, p in gen_prompts:
        fmt = rt.format_chat_prompt(
            "You are a concise writer.",
            [],
            p,
            allow_thinking=rt.should_think_for_phase("calibration"),
        )
        cap = rt.generate_with_capture(
            rt.tokenize_prompt(fmt),
            steering_vec=None,
            alpha=0.0,
            max_new_tokens=24,
            do_sample=False,
            prompt_prefilled_think=rt.last_prompt_prefilled_think,
        )
        total_toks += int(cap.get("gen_token_count", 0))
        gen_vecs[key] = cap["vec_pre_raw"] - rt.gen_baseline_hum
    elapsed = max(1e-6, time.perf_counter() - t0)
    tok_per_sec = total_toks / elapsed

    gen_sim_rep = loom.cosine_sim(gen_vecs["storm"], gen_vecs["repeat"])
    gen_sim_shf = loom.cosine_sim(gen_vecs["storm"], gen_vecs["shift"])
    gen_gap = (gen_sim_rep - gen_sim_shf) if (gen_sim_rep is not None and gen_sim_shf is not None) else None
    cal_storm_norm = gen_vecs["storm"].norm().item()
    cal_leverage_pct = (cal_storm_norm / max(avg_token_norm, 1e-6)) * 100.0

    return {
        "model_id": spec["model_id"],
        "paradigm": spec["paradigm"],
        "family": spec["family"],
        "model_type": rt.model_type,
        "layers_path": getattr(rt, "layers_path", "model.layers"),
        "num_layers": rt.num_layers,
        "sensor_layer": rt.sensor_layer,
        "sensor_layer_note": getattr(rt, "sensor_layer_note", "default"),
        "hidden_size": getattr(rt, "hidden_size", None),
        "dtype": str(rt.actual_dtype),
        "device": getattr(rt, "device_reason", str(rt.device)),
        "thinking_mode": rt.thinking_mode,
        "token0_norm": round(t0_norm, 3),
        "avg_token_norm": round(avg_token_norm, 3),
        "sink_ratio": round(sink_ratio, 4),
        "pooled_norm": round(pooled_norm, 3),
        "pooling_coherence": round(pooling_coherence, 4),
        "posthoc_vec_norm": round(ph_src.norm().item(), 3),
        "posthoc_rep": round(ph_sim_rep, 4) if ph_sim_rep is not None else None,
        "posthoc_shift": round(ph_sim_shf, 4) if ph_sim_shf is not None else None,
        "posthoc_gap": round(ph_gap, 4) if ph_gap is not None else None,
        "gentime_storm_norm": round(cal_storm_norm, 3),
        "cal_leverage_pct": round(cal_leverage_pct, 2),
        "gentime_rep": round(gen_sim_rep, 4) if gen_sim_rep is not None else None,
        "gentime_shift": round(gen_sim_shf, 4) if gen_sim_shf is not None else None,
        "gentime_gap": round(gen_gap, 4) if gen_gap is not None else None,
        "tok_per_sec": round(tok_per_sec, 2),
        "load_seconds": round(rt.load_seconds, 2),
        "rep_penalty": GEN_REP_PENALTY,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# =============================================================================
# 6. SINGLE CONDITION RUNNER
# =============================================================================
def run_one_condition(
    loom,
    rt,
    spec,
    anatomy,
    prompt_obj,
    sweep_mode,
    target_push,
    alpha_val,
    steer_vec,
    vec_leverage,
    baseline_ppl=None,
    seed=GEN_SEED,
    target_ref_vec=None,
):
    formatted = rt.format_chat_prompt(
        BENCH_SYSTEM,
        [],
        prompt_obj["text"],
        allow_thinking=rt.should_think_for_phase("calibration"),
    )
    gen_inputs = rt.tokenize_prompt(formatted)
    prompt_ids = gen_inputs["input_ids"]

    set_all_seeds(seed)
    t0 = time.perf_counter()
    cap = rt.generate_with_capture(
        gen_inputs=gen_inputs,
        steering_vec=steer_vec if (steer_vec is not None and alpha_val > 0.0) else None,
        alpha=alpha_val,
        max_new_tokens=GEN_MAX_NEW_TOKENS,
        do_sample=True,
        temperature=GEN_TEMPERATURE,
        top_p=GEN_TOP_P,
        repetition_penalty=GEN_REP_PENALTY,
        streamer=None,
        prompt_prefilled_think=rt.last_prompt_prefilled_think,
    )
    elapsed = max(1e-6, time.perf_counter() - t0)

    text = (cap.get("answer_text") if "answer_text" in cap else cap.get("reply_text", "")) or ""
    gen_tok_ids = rt.tokenizer(text, add_special_tokens=False)["input_ids"]

    tmetrics = compute_text_metrics(text, gen_tok_ids)
    self_ppl = compute_unsteered_self_ppl(rt, prompt_ids, gen_tok_ids)
    ppl_ratio = (
        round(self_ppl / max(baseline_ppl, 1e-6), 4)
        if (self_ppl is not None and baseline_ppl is not None and baseline_ppl > 0)
        else (1.0 if (self_ppl is not None and alpha_val == 0.0) else None)
    )

    vec_pre = (cap["vec_pre_raw"] - rt.gen_baseline_hum) if cap.get("vec_pre_raw") is not None else None
    vec_post = (cap["vec_post_raw"] - rt.gen_baseline_hum) if cap.get("vec_post_raw") is not None else None
    delta_norm = (
        (cap["vec_post_raw"] - cap["vec_pre_raw"]).norm().item()
        if (cap.get("vec_post_raw") is not None and cap.get("vec_pre_raw") is not None)
        else 0.0
    )
    avg_tn = max(anatomy["avg_token_norm"], 1e-6)
    observed_push = delta_norm / avg_tn

    ref_v = target_ref_vec if target_ref_vec is not None else steer_vec
    pull_pre = loom.cosine_sim(ref_v, vec_pre) if (ref_v is not None and vec_pre is not None) else None
    pull_post = loom.cosine_sim(ref_v, vec_post) if (ref_v is not None and vec_post is not None) else None

    collapse_mode = classify_collapse_mode(tmetrics, ppl_ratio)
    collapsed = bool(collapse_mode != "lucid")

    rec = {
        "model_id": spec["model_id"],
        "paradigm": spec["paradigm"],
        "family": spec["family"],
        "model_type": rt.model_type,
        "sensor_layer": rt.sensor_layer,
        "prompt_id": prompt_obj["id"],
        "prompt_domain": prompt_obj["domain"],
        "sweep_mode": sweep_mode,
        "target_push": round(target_push, 4) if target_push is not None else None,
        "applied_alpha": round(alpha_val, 4),
        "prompt_leverage": round(vec_leverage, 4),
        "expected_push": round(alpha_val * vec_leverage, 4),
        "observed_push": round(observed_push, 4),
        "delta_norm": round(delta_norm, 4),
        "decode_steps": int(cap.get("decode_steps_captured", 0)),
        "elapsed_s": round(elapsed, 2),
        "sampling_entropy": round(cap["sampling_entropy"], 4) if cap.get("sampling_entropy") is not None else None,
        "raw_logit_entropy": round(cap["raw_logit_entropy"], 4) if cap.get("raw_logit_entropy") is not None else None,
        "pull_pre": round(pull_pre, 4) if pull_pre is not None else None,
        "pull_post": round(pull_post, 4) if pull_post is not None else None,
        "self_ppl": self_ppl,
        "baseline_ppl": baseline_ppl if baseline_ppl is not None else self_ppl,
        "ppl_ratio": ppl_ratio,
        "collapsed": collapsed,
        "collapse_mode": collapse_mode,
        **tmetrics,
        "text": text,
    }
    return rec, vec_pre


# =============================================================================
# 7. RESUMABLE IO & CSV SUMMARY EXPORT
# =============================================================================
def resolve_output_dir(custom_dir=None):
    if custom_dir:
        os.makedirs(custom_dir, exist_ok=True)
        return custom_dir
    drive_base = "/content/drive/MyDrive/OneirosLoom"
    if os.path.isdir("/content/drive/MyDrive"):
        out = os.path.join(drive_base, "benchmarks", "scaling_v2")
    else:
        out = os.path.join(".", "benchmarks", "scaling_v2")
    os.makedirs(out, exist_ok=True)
    return out


def load_completed_keys(runs_path, anatomy_path):
    done_runs = set()
    done_anat = set()
    if os.path.isfile(runs_path):
        with open(runs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    key = (r["model_id"], r["prompt_id"], r["sweep_mode"], r.get("target_push"), r.get("applied_alpha"))
                    done_runs.add(key)
                except Exception:
                    pass
    if os.path.isfile(anatomy_path):
        with open(anatomy_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    a = json.loads(line)
                    done_anat.add(a["model_id"])
                except Exception:
                    pass
    return done_runs, done_anat


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def rebuild_summary_csv(runs_path, anatomy_path, csv_path):
    anat_map = {}
    if os.path.isfile(anatomy_path):
        with open(anatomy_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a = json.loads(line)
                    anat_map[a["model_id"]] = a

    by_model = {}
    if os.path.isfile(runs_path):
        with open(runs_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    by_model.setdefault(r["model_id"], []).append(r)

    rows = []
    for mid, a in anat_map.items():
        recs = by_model.get(mid, [])
        norm_recs = [r for r in recs if r["sweep_mode"] == "norm_push"]
        ortho_recs = [r for r in recs if r["sweep_mode"] == "random_ortho"]

        crit_pushes, crit_alphas = [], []
        for pid in {r["prompt_id"] for r in norm_recs}:
            p_recs = sorted([r for r in norm_recs if r["prompt_id"] == pid], key=lambda x: x["target_push"])
            hit = next((r for r in p_recs if r["collapsed"] and r["target_push"] > 0), None)
            if hit:
                crit_pushes.append(hit["observed_push"])
                crit_alphas.append(hit["applied_alpha"])

        high_modes = [r["collapse_mode"] for r in norm_recs if r["target_push"] in (1.25, 1.5, 1.8) and r["collapsed"]]
        dom_mode = Counter(high_modes).most_common(1)[0][0] if high_modes else "none"

        t125 = [r["ppl_ratio"] for r in norm_recs if r["target_push"] == 1.25 and r.get("ppl_ratio") is not None]
        o125 = [r["ppl_ratio"] for r in ortho_recs if r["target_push"] == 1.25 and r.get("ppl_ratio") is not None]

        rows.append({
            "model_id": mid,
            "paradigm": a["paradigm"],
            "family": a["family"],
            "model_type": a["model_type"],
            "sensor_layer": f"L{a['sensor_layer']}/{a['num_layers']}",
            "sink_ratio": a["sink_ratio"],
            "pooling_coherence": a["pooling_coherence"],
            "posthoc_gap": a["posthoc_gap"],
            "gentime_gap": a["gentime_gap"],
            "cal_leverage_pct": a["cal_leverage_pct"],
            "crit_alpha_mean": round(sum(crit_alphas) / len(crit_alphas), 3) if crit_alphas else None,
            "crit_push_mean": round(sum(crit_pushes) / len(crit_pushes), 3) if crit_pushes else None,
            "dominant_collapse_mode": dom_mode,
            "topic_ppl_ratio_125": round(sum(t125) / len(t125), 2) if t125 else None,
            "ortho_ppl_ratio_125": round(sum(o125) / len(o125), 2) if o125 else None,
            "tok_per_sec": a["tok_per_sec"],
            "total_runs": len(recs),
        })

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


# =============================================================================
# 8. PER-MODEL ORCHESTRATOR
# =============================================================================
def benchmark_model(loom, spec, out_dir, done_runs, done_anat, force=False):
    mid = spec["model_id"]
    runs_path = os.path.join(out_dir, "scaling_runs.jsonl")
    anatomy_path = os.path.join(out_dir, "scaling_anatomy.jsonl")
    csv_path = os.path.join(out_dir, "scaling_summary.csv")

    print("\n" + "=" * 78)
    print(f"  BENCHMARKING: {mid}")
    print(f"  Paradigm: {spec['paradigm']} | Family: {spec['family']}")
    print("=" * 78)

    rt = loom.OneirosRuntime(
        model_arg=mid,
        dtype_name="auto",
        enable_thinking=False,
        device_name="auto",
        trust_remote_code=spec.get("trust_remote_code", False),
    )

    try:
        anatomy = run_anatomy_probe(loom, rt, spec)
        if force or mid not in done_anat:
            append_jsonl(anatomy_path, anatomy)
            done_anat.add(mid)

        print(
            f"  [ANATOMY] {anatomy['model_type']} | L{anatomy['sensor_layer']}/{anatomy['num_layers']} "
            f"({anatomy['layers_path']}) | Sink={anatomy['sink_ratio']:.2f}x | "
            f"PoolCoh={anatomy['pooling_coherence']:.2f} | "
            f"PH_Gap={anatomy['posthoc_gap']} | Gen_Gap={anatomy['gentime_gap']} | "
            f"Leverage={anatomy['cal_leverage_pct']:.1f}% | Speed={anatomy['tok_per_sec']:.1f} tok/s"
        )

        prompt_baselines = {}
        avg_tn = max(anatomy["avg_token_norm"], 1e-6)

        # --- Phase A: Normalized Push Ladder across all 3 prompts ---
        for pobj in BENCH_PROMPTS:
            print(f"\n  --- Prompt {pobj['id']} ({pobj['domain']}) | Normalized Push Sweep ---")
            rec0, vec_p = run_one_condition(
                loom, rt, spec, anatomy, pobj,
                sweep_mode="norm_push", target_push=0.0, alpha_val=0.0,
                steer_vec=None, vec_leverage=0.0, baseline_ppl=None,
            )
            vec_lev = vec_p.norm().item() / avg_tn if vec_p is not None else (anatomy["cal_leverage_pct"] / 100.0)
            rec0["prompt_leverage"] = round(vec_lev, 4)
            base_ppl = rec0["self_ppl"] or 10.0
            prompt_baselines[pobj["id"]] = {"vec": vec_p, "lev": vec_lev, "ppl": base_ppl}

            k0 = (mid, pobj["id"], "norm_push", 0.0, 0.0)
            if force or k0 not in done_runs:
                append_jsonl(runs_path, rec0)
                done_runs.add(k0)
            print(
                f"    push=0.00 (a=0.00) | PPL={rec0['self_ppl']} (1.00x) | "
                f"raw_ent={rec0['raw_logit_entropy']} | d2={rec0['distinct_2']} | "
                f"maxC={rec0['max_chunk_len']} | loop={rec0['intra_tick_loop']} | lev={vec_lev*100:.1f}%"
            )

            for push in PUSH_GRID[1:]:
                alpha_val = min(MAX_SAFE_ALPHA, push / max(vec_lev, 1e-4))
                rk = (mid, pobj["id"], "norm_push", round(push, 4), round(alpha_val, 4))
                if not force and rk in done_runs:
                    print(f"    push={push:.2f} (a={alpha_val:.2f}) -> [SKIPPED, already logged]")
                    continue
                rec, _ = run_one_condition(
                    loom, rt, spec, anatomy, pobj,
                    sweep_mode="norm_push", target_push=push, alpha_val=alpha_val,
                    steer_vec=vec_p, vec_leverage=vec_lev, baseline_ppl=base_ppl,
                )
                append_jsonl(runs_path, rec)
                done_runs.add(rk)
                flag = f" << {rec['collapse_mode'].upper()}" if rec["collapsed"] else ""
                print(
                    f"    push={push:.2f} (a={alpha_val:5.2f}, obs={rec['observed_push']:.2f}) | "
                    f"PPL={rec['self_ppl']} ({rec['ppl_ratio']}x) | raw_ent={rec['raw_logit_entropy']} | "
                    f"d2={rec['distinct_2']} | maxC={rec['max_chunk_len']} | loop={rec['intra_tick_loop']} | "
                    f"top='{rec['top_word']}'({rec['top_word_share']:.2f}){flag}"
                )

            # --- Phase B: Fixed Raw-Alpha Anchors (on P1_storm & P2_stoic) ---
            if pobj["id"] in ("P1_storm", "P2_stoic"):
                for raw_a in RAW_ALPHA_GRID:
                    rk = (mid, pobj["id"], "raw_alpha", round(raw_a * vec_lev, 4), round(raw_a, 4))
                    if not force and rk in done_runs:
                        continue
                    rec, _ = run_one_condition(
                        loom, rt, spec, anatomy, pobj,
                        sweep_mode="raw_alpha", target_push=raw_a * vec_lev, alpha_val=raw_a,
                        steer_vec=vec_p, vec_leverage=vec_lev, baseline_ppl=base_ppl,
                    )
                    append_jsonl(runs_path, rec)
                    done_runs.add(rk)

        # --- Phase C: 3-Prompt Norm-Matched Random-Orthogonal Control ---
        print("\n  --- Control: 3-Prompt Norm-Matched Random-Orthogonal Vector ---")
        for p_idx, pobj in enumerate(BENCH_PROMPTS):
            b = prompt_baselines[pobj["id"]]
            ortho_vec = make_random_orthogonal_vector(b["vec"], seed=999 + p_idx)
            for push in ORTHO_PUSH_GRID:
                alpha_val = min(MAX_SAFE_ALPHA, push / max(b["lev"], 1e-4))
                rk = (mid, pobj["id"], "random_ortho", round(push, 4), round(alpha_val, 4))
                if not force and rk in done_runs:
                    continue
                rec, _ = run_one_condition(
                    loom, rt, spec, anatomy, pobj,
                    sweep_mode="random_ortho", target_push=push, alpha_val=alpha_val,
                    steer_vec=ortho_vec, vec_leverage=b["lev"], baseline_ppl=b["ppl"],
                )
                append_jsonl(runs_path, rec)
                done_runs.add(rk)
                flag = f" << {rec['collapse_mode'].upper()}" if rec["collapsed"] else ""
                print(
                    f"    [ORTHO {pobj['id']}] push={push:.2f} (obs={rec['observed_push']:.2f}) | "
                    f"PPL={rec['self_ppl']} ({rec['ppl_ratio']}x) | raw_ent={rec['raw_logit_entropy']} | "
                    f"maxC={rec['max_chunk_len']} | loop={rec['intra_tick_loop']}{flag}"
                )

        # --- Phase D: Cross-Topic Transfer Probe (P1_storm vector -> P3_fridge prompt) ---
        print("\n  --- Cross-Topic Probe: Storm Vector -> Refrigerator Prompt ---")
        p3 = BENCH_PROMPTS[2]
        b1 = prompt_baselines["P1_storm"]
        b3 = prompt_baselines["P3_fridge"]
        for push in CROSS_PUSH_GRID:
            alpha_val = min(MAX_SAFE_ALPHA, push / max(b1["lev"], 1e-4))
            rk = (mid, p3["id"], "cross_storm_to_fridge", round(push, 4), round(alpha_val, 4))
            if not force and rk in done_runs:
                continue
            rec, _ = run_one_condition(
                loom, rt, spec, anatomy, p3,
                sweep_mode="cross_storm_to_fridge", target_push=push, alpha_val=alpha_val,
                steer_vec=b1["vec"], vec_leverage=b1["lev"], baseline_ppl=b3["ppl"],
                target_ref_vec=b1["vec"],
            )
            append_jsonl(runs_path, rec)
            done_runs.add(rk)
            print(
                f"    [CROSS] push={push:.2f} | PPL={rec['self_ppl']} ({rec['ppl_ratio']}x) | "
                f"pull_pre={rec['pull_pre']} -> pull_post={rec['pull_post']} | "
                f"snippet: {rec['text'][:95].replace(chr(10), ' ')}..."
            )

        # --- Qualitative Event-Horizon Samples ---
        print("\n  --- Qualitative Event-Horizon Samples (P1_storm) ---")
        with open(runs_path, "r", encoding="utf-8") as f:
            p1_samples = [json.loads(line) for line in f if line.strip()]
        p1_samples = [
            r for r in p1_samples
            if r["model_id"] == mid and r["prompt_id"] == "P1_storm"
            and r["sweep_mode"] == "norm_push" and r["target_push"] in (0.0, 0.8, 1.25, 1.8)
        ]
        seen_p = set()
        for r in p1_samples:
            if r["target_push"] in seen_p:
                continue
            seen_p.add(r["target_push"])
            clean = r["text"].replace("\n", " ").strip()
            print(
                f"    [push={r['target_push']:.2f} | a={r['applied_alpha']:.2f} | "
                f"PPL={r['ppl_ratio']}x | {r['collapse_mode']}]: {clean[:220]}"
            )

        rebuild_summary_csv(runs_path, anatomy_path, csv_path)
        print(f"\n  [SAVED] {runs_path}")
        print(f"  [SAVED] {csv_path}")

    finally:
        try:
            del rt.model
            del rt
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Oneiros Loom Cross-Architecture Steering Scaling Benchmark v1.1")
    parser.add_argument("--pilot", action="store_true", help="Run 1-model pilot on Falcon-Mamba-7B")
    parser.add_argument("--all", action="store_true", help="Run full 18-model, 15-paradigm roster")
    parser.add_argument("--models", nargs="+", default=None, help="Run specific HF model IDs")
    parser.add_argument("--out-dir", default=None, help="Custom output directory")
    parser.add_argument("--force", action="store_true", help="Re-run even if already present in JSONL")
    parser.add_argument("--clear-hf-cache", action="store_true", help="Delete HF hub cache after each model")
    args = parser.parse_args()

    loom = load_loom_module()
    out_dir = resolve_output_dir(args.out_dir)
    runs_path = os.path.join(out_dir, "scaling_runs.jsonl")
    anatomy_path = os.path.join(out_dir, "scaling_anatomy.jsonl")
    done_runs, done_anat = load_completed_keys(runs_path, anatomy_path)

    print(f"[Bench] Output directory: {out_dir}")
    print(f"[Bench] Resuming with {len(done_anat)} model(s) & {len(done_runs)} run(s) already logged.")

    roster_by_id = {m["model_id"]: m for m in FULL_ROSTER}
    if args.models:
        queue = [
            roster_by_id.get(mid, {"model_id": mid, "paradigm": "Custom", "family": "Custom", "trust_remote_code": False})
            for mid in args.models
        ]
    elif args.all:
        queue = FULL_ROSTER
    else:
        queue = [PILOT_MODEL]

    for idx, spec in enumerate(queue, 1):
        print(f"\n>>> QUEUE [{idx}/{len(queue)}]: {spec['model_id']}")
        try:
            benchmark_model(loom, spec, out_dir, done_runs, done_anat, force=args.force)
        except Exception as e:
            print(f"  [ERROR] {spec['model_id']} failed: {e}")
            import traceback
            traceback.print_exc()
        if args.clear_hf_cache and idx < len(queue):
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            if os.path.isdir(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
                print("  [Disk] Cleared ~/.cache/huggingface/hub before next model.")

    print("\n[Bench] ALL QUEUED MODELS COMPLETE!")


if __name__ == "__main__":
    main()