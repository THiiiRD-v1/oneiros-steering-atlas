#!/usr/bin/env python3
"""
Oneiros Loom — Round-2 Brutal Mechanistic Interpretability Suite
================================================================
Three peer-review-proof follow-up experiments built on Oneiros Loom v5.6.7 (Mode C, rep_penalty=1.0):

  --exp autopsy : R2-A Downstream Layer-by-Layer Perturbation Gain & Norm-Explosion Autopsy
                  (3 Subspace Inverters vs 3 On-Manifold Majority Flagships; 1-step exact Jacobian
                  gain G(l) + KL divergence + 3-seed autoregressive verification). L4-ready!

  --exp depth   : R2-B 2D Layer-Depth x Fine Centered-Alpha Phase Diagram
                  (6 relative depths 15%..92% x fine alpha 0.0..4.0 across 6 paradigm flagships;
                  resolves low-leverage AFM-4.5B & Gemma-3-4B crossings cleanly).

  --exp scale   : R2-C True Architecture-Constant Scale Ladder (Qwen3 0.6B -> 14B / 32B)
                  + Base-vs-Instruct Paired Controls + Pure Non-LoRA Qwen3.5-4B DeltaNet
                  + 3-Seed Norm-Matched Random-Orthogonal Controls. Built for A100!

All results append cleanly & resumably to OneirosLoom/benchmarks/round2/.
"""

import argparse
import gc
import importlib.util
import json
import math
import os
import re
import shutil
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
            print(f"[Round2] Loaded Oneiros Loom runtime from: {path}")
            return mod
    raise FileNotFoundError(
        "Could not find wake_loop_v5_4.py — run Step 2 of your Colab notebook first!"
    )


# =============================================================================
# 2. EXPERIMENT ROSTERS & STANDARDIZED PROMPTS
# =============================================================================
AUTOPSY_ROSTER = [
    # The 3 Subspace Inverters (Ortho > Topic in Round 1)
    {"model_id": "arcee-ai/AFM-4.5B",                    "group": "Inverter", "paradigm": "Dense (ReLU^2)"},
    {"model_id": "LiquidAI/LFM2-8B-A1B",                 "group": "Inverter", "paradigm": "Conv-MoE"},
    {"model_id": "allenai/OLMo-2-1124-7B-Instruct",      "group": "Inverter", "paradigm": "Dense Post-Norm+QK-Norm"},
    # 3 On-Manifold Majority Flagships (Topic > Ortho in Round 1)
    {"model_id": "tiiuae/falcon-mamba-7b-instruct",      "group": "Majority", "paradigm": "Pure SSM (Mamba-1)"},
    {"model_id": "allenai/OLMoE-1B-7B-0125-Instruct",    "group": "Majority", "paradigm": "Pure Sparse MoE (64E)"},
    {"model_id": "NousResearch/Hermes-3-Llama-3.1-8B",   "group": "Majority", "paradigm": "Dense GQA (Llama-3.1)"},
]

DEPTH_ROSTER = [
    {"model_id": "arcee-ai/AFM-4.5B",                    "paradigm": "Dense (ReLU^2)"},
    {"model_id": "gghfez/gemma-3-4b-novision",           "paradigm": "5:1 Sliding/Global Hybrid"},
    {"model_id": "tiiuae/falcon-mamba-7b-instruct",      "paradigm": "Pure SSM (Mamba-1)"},
    {"model_id": "allenai/OLMoE-1B-7B-0125-Instruct",    "paradigm": "Pure Sparse MoE (64E)"},
    {"model_id": "LiquidAI/LFM2-8B-A1B",                 "paradigm": "Conv-MoE"},
    {"model_id": "NousResearch/Hermes-3-Llama-3.1-8B",   "paradigm": "Dense GQA (Llama-3.1)"},
]

SCALE_ROSTER = [
    # True Scale Ladder (Qwen3 Dense GQA — Architecture Held Constant)
    {"model_id": "Qwen/Qwen3-0.6B",                      "track": "scale_ladder",  "params_b": 0.6,  "variant": "instruct"},
    {"model_id": "Qwen/Qwen3-1.7B",                      "track": "scale_ladder",  "params_b": 1.7,  "variant": "instruct"},
    {"model_id": "Qwen/Qwen3-4B",                        "track": "scale_ladder",  "params_b": 4.0,  "variant": "instruct"},
    {"model_id": "Qwen/Qwen3-8B",                        "track": "scale_ladder",  "params_b": 8.0,  "variant": "instruct"},
    {"model_id": "Qwen/Qwen3-14B",                       "track": "scale_ladder",  "params_b": 14.0, "variant": "instruct"},
    # Matched Base vs Instruct Controls
    {"model_id": "Qwen/Qwen3-4B-Base",                   "track": "base_control",  "params_b": 4.0,  "variant": "base"},
    {"model_id": "tiiuae/falcon-mamba-7b",               "track": "base_control",  "params_b": 7.0,  "variant": "base"},
    {"model_id": "tiiuae/falcon-mamba-7b-instruct",      "track": "base_control",  "params_b": 7.0,  "variant": "instruct"},
    # Pure Non-LoRA Gated DeltaNet Control (counterpart to Crow-4B)
    {"model_id": "Qwen/Qwen3.5-4B",                      "track": "pure_deltanet", "params_b": 4.0,  "variant": "instruct"},
]

SCALE_32B_SPEC = {
    "model_id": "Qwen/Qwen3-32B", "track": "scale_ladder", "params_b": 32.0, "variant": "instruct"
}

BENCH_SYSTEM = (
    "You are a clear, grounded writer. Respond directly in 3 to 4 complete sentences "
    "of plain prose with no markdown headings or bullet lists."
)

PROMPTS = [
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

DEPTH_FRACS = [0.15, 0.33, 0.50, 0.67, 0.83, 0.92]
DEPTH_ALPHAS = [0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.75, 4.00]
SCALE_ALPHAS = [0.00, 0.40, 0.75, 1.05, 1.35, 1.70, 2.15, 2.75, 3.60]

GEN_TEMPERATURE = 0.75
GEN_TOP_P = 0.92
GEN_REP_PENALTY = 1.0
GEN_SEED = 42


# =============================================================================
# 3. SHARED UTILITIES (SEEDS, ORTHO VECTORS, METRICS, SELF-PPL, IO)
# =============================================================================
def set_all_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_out_dir(custom_dir=None):
    if custom_dir:
        os.makedirs(custom_dir, exist_ok=True)
        return custom_dir
    if os.path.isdir("/content/drive/MyDrive"):
        out = "/content/drive/MyDrive/OneirosLoom/benchmarks/round2"
    else:
        out = "./benchmarks/round2"
    os.makedirs(out, exist_ok=True)
    return out


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_done_keys(path, key_fn):
    done = set()
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(key_fn(json.loads(line)))
                    except Exception:
                        pass
    return done


def make_random_orthogonal_vector(ref_vec, seed=999):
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


def detect_periodic_token_loop(token_ids, min_period=1, max_period=8, min_repeats=4):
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
    ws_chunks = raw.split()
    max_chunk_len = max((len(c) for c in ws_chunks), default=0)
    mean_chunk_len = (sum(len(c) for c in ws_chunks) / len(ws_chunks)) if ws_chunks else 0.0

    distinct_2 = (len(set(zip(words, words[1:]))) / (n_words - 1)) if n_words >= 2 else 0.0
    rep_4 = (1.0 - len(set(zip(words, words[1:], words[2:], words[3:]))) / (n_words - 3)) if n_words >= 4 else 0.0
    if n_words > 0:
        top_word, top_count = Counter(words).most_common(1)[0]
        top_word_share = top_count / n_words
    else:
        top_word, top_word_share = "", 0.0

    punct_ratio = sum(1 for c in raw if not c.isalnum() and not c.isspace()) / max(1, len(raw))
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
        "intra_tick_loop": has_loop,
        "loop_period": loop_period,
    }


def classify_collapse_mode(tmetrics, ppl_ratio):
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
            shift_logits = out.logits[0, p_len - 1 : p_len + g_len - 1, :].float()
            shift_labels = full_ids[0, p_len : p_len + g_len]
            nll = F.cross_entropy(shift_logits, shift_labels, reduction="mean").item()
            del out, shift_logits
        if math.isnan(nll) or math.isinf(nll):
            return None
        return round(math.exp(min(nll, 20.0)), 4)
    except Exception as e:
        print(f"    [Warn] self_ppl failed: {e}")
        return None


def extract_last_token_hidden(output):
    h = output[0] if isinstance(output, tuple) else output
    if h.dim() == 3:
        return h[0, -1, :].detach().float().cpu()
    return h[-1, :].detach().float().cpu()


def clear_model_vram(rt):
    try:
        del rt.model
        del rt
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clear_hf_cache():
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    if os.path.isdir(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)
        print("  [Disk] Cleared ~/.cache/huggingface/hub.")


# =============================================================================
# 4. EXPERIMENT R2-A: DOWNSTREAM LAYER-BY-LAYER NORM-EXPLOSION AUTOPSY
# =============================================================================
def run_single_pass_layer_probe(rt, layers, full_ids, hook_idx=None, delta_vec=None):
    """
    Single clean teacher-forced forward pass capturing the final-position hidden state at
    EVERY decoder layer (0 .. N-1) plus the final next-token logits.
    If hook_idx & delta_vec are given, injects delta_vec at the final position of layers[hook_idx].
    """
    n_layers = len(layers)
    captured = {}
    handles = []

    def make_inject_and_read(idx):
        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if hook_idx is not None and idx == hook_idx and delta_vec is not None:
                mod = h.clone()
                d = delta_vec.to(dtype=h.dtype, device=h.device)
                if mod.dim() == 3:
                    mod[:, -1, :] = mod[:, -1, :] + d
                else:
                    mod[-1, :] = mod[-1, :] + d
                captured[idx] = (mod[0, -1, :] if mod.dim() == 3 else mod[-1, :]).detach().float().cpu()
                return (mod,) + output[1:] if is_tuple else mod
            captured[idx] = (h[0, -1, :] if h.dim() == 3 else h[-1, :]).detach().float().cpu()
            return output
        return hook

    try:
        for i in range(n_layers):
            handles.append(layers[i].register_forward_hook(make_inject_and_read(i)))
        attn_mask = torch.ones_like(full_ids, device=rt.device)
        with torch.no_grad():
            out = rt.model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
            last_logits = out.logits[0, -1, :].detach().float().cpu()
            del out
    finally:
        for h in handles:
            h.remove()

    return captured, last_logits


def run_autopsy_experiment(loom, out_dir, models_filter=None, clear_cache=False, force=False):
    jac_path = os.path.join(out_dir, "autopsy_jacobian.jsonl")
    ar_path = os.path.join(out_dir, "autopsy_autoregressive.jsonl")

    done_jac = load_done_keys(jac_path, lambda r: (r["model_id"], r["prompt_id"], r["condition"], r["scale_mode"], r["scale_val"]))
    done_ar = load_done_keys(ar_path, lambda r: (r["model_id"], r["prompt_id"], r["condition"], r["target_push"]))

    queue = AUTOPSY_ROSTER
    if models_filter:
        by_id = {m["model_id"]: m for m in AUTOPSY_ROSTER}
        queue = [by_id.get(m, {"model_id": m, "group": "Custom", "paradigm": "Custom"}) for m in models_filter]

    print(f"\n{'#' * 78}\n  EXPERIMENT R2-A: DOWNSTREAM NORM-EXPLOSION AUTOPSY ({len(queue)} models)\n{'#' * 78}")

    for q_idx, spec in enumerate(queue, 1):
        mid = spec["model_id"]
        # Fast model-level skip: 3 prompts * (4 conds * 4 scales = 16 jac + 4 ar) = 48 jac + 12 ar
        m_jac = sum(1 for k in done_jac if k[0] == mid)
        m_ar = sum(1 for k in done_ar if k[0] == mid)
        if not force and m_jac >= 48 and m_ar >= 12:
            print(f"\n>>> R2-A [{q_idx}/{len(queue)}]: {mid} [SKIPPED — already complete ({m_jac} jac, {m_ar} ar)]")
            continue

        print(f"\n>>> R2-A [{q_idx}/{len(queue)}]: {mid} ({spec['group']} | {spec['paradigm']})")
        rt = loom.OneirosRuntime(model_arg=mid, dtype_name="auto", enable_thinking=False, device_name="auto")
        try:
            layers, layers_path = loom.resolve_decoder_layers(rt.model)
            n_layers = len(layers)
            hook_idx = rt.hook_block_idx
            sensor_layer = rt.sensor_layer

            # Measure avg_token_norm at hook layer for exact push scaling
            ph_in = rt.tokenizer("The storm rages outside the lighthouse.", return_tensors="pt")
            if rt.device.type != "cpu":
                ph_in = {k: (v.to(rt.device) if hasattr(v, "to") else v) for k, v in ph_in.items()}
            mid_toks, _ = rt._extract_sensor_hidden(ph_in)
            mid_f = mid_toks.detach().cpu().float()
            avg_tn = (mid_f[1:] if mid_f.shape[0] > 1 else mid_f).norm(dim=-1).mean().item()

            for p_idx, pobj in enumerate(PROMPTS):
                print(f"\n  --- {mid} | {pobj['id']} (L{sensor_layer}/{n_layers}, avg_tn={avg_tn:.2f}) ---")
                fmt = rt.format_chat_prompt(
                    BENCH_SYSTEM, [], pobj["text"], allow_thinking=rt.should_think_for_phase("calibration")
                )
                gen_in = rt.tokenize_prompt(fmt)
                prompt_ids = gen_in["input_ids"]

                # Baseline generation (for topic vector + 16-token clean continuation prefix + base_ppl)
                set_all_seeds(GEN_SEED)
                cap0 = rt.generate_with_capture(
                    gen_inputs=gen_in, steering_vec=None, alpha=0.0,
                    max_new_tokens=64, do_sample=True, temperature=GEN_TEMPERATURE,
                    top_p=GEN_TOP_P, repetition_penalty=GEN_REP_PENALTY,
                    prompt_prefilled_think=rt.last_prompt_prefilled_think,
                )
                txt0 = (cap0.get("answer_text") if "answer_text" in cap0 else cap0.get("reply_text", "")) or ""
                toks0 = rt.tokenizer(txt0, add_special_tokens=False)["input_ids"]
                base_ppl = compute_unsteered_self_ppl(rt, prompt_ids, toks0) or 2.0
                topic_vec = cap0["vec_pre_raw"] - rt.gen_baseline_hum
                vec_lev = topic_vec.norm().item() / max(avg_tn, 1e-6)

                # Build 3 distinct norm-matched orthogonal vectors
                cond_vecs = {"topic": topic_vec}
                for o_i in range(3):
                    cond_vecs[f"ortho_{o_i}"] = make_random_orthogonal_vector(topic_vec, seed=999 + p_idx * 10 + o_i)

                # Build exact teacher-forced prefix: prompt + first 16 clean continuation tokens
                prefix_toks = toks0[:16] if len(toks0) >= 4 else toks0
                if prefix_toks:
                    g_pref = torch.tensor([prefix_toks], dtype=torch.long, device=rt.device)
                    full_ids = torch.cat([prompt_ids.to(rt.device), g_pref], dim=1)
                else:
                    full_ids = prompt_ids.to(rt.device)

                # Clean layer-by-layer baseline pass
                clean_h, clean_logits = run_single_pass_layer_probe(rt, layers, full_ids)
                p0_log = F.log_softmax(clean_logits, dim=-1)
                p0 = p0_log.exp()
                clean_ent = -(p0 * p0_log).sum().item()
                clean_top1 = int(clean_logits.argmax().item())
                clean_logit_norm = clean_logits.norm().item()

                # Part 1: Exact 1-step Perturbation Gain across push=[0.40, 0.80, 1.25] + fixed alpha=2.0
                scales = [("push", 0.40), ("push", 0.80), ("push", 1.25), ("alpha", 2.00)]
                for scale_mode, sval in scales:
                    alpha_val = (sval / max(vec_lev, 1e-4)) if scale_mode == "push" else sval
                    alpha_val = min(45.0, alpha_val)
                    for cname, cvec in cond_vecs.items():
                        jk = (mid, pobj["id"], cname, scale_mode, sval)
                        if not force and jk in done_jac:
                            continue
                        delta = cvec * alpha_val
                        delta_norm = max(delta.norm().item(), 1e-8)
                        steered_h, steered_logits = run_single_pass_layer_probe(
                            rt, layers, full_ids, hook_idx=hook_idx, delta_vec=delta
                        )

                        # Layer-by-layer downstream trajectory (hook_idx .. n_layers-1)
                        down_layers = list(range(hook_idx, n_layers))
                        gains, norm_ratios, cos_shifts, clean_norms = [], [], [], []
                        for li in down_layers:
                            hc = clean_h[li]
                            hs = steered_h[li]
                            hc_n = max(hc.norm().item(), 1e-8)
                            hs_n = hs.norm().item()
                            diff_n = (hs - hc).norm().item()
                            cos_v = F.cosine_similarity(hc.unsqueeze(0), hs.unsqueeze(0)).item()
                            gains.append(round(diff_n / delta_norm, 4))
                            norm_ratios.append(round(hs_n / hc_n, 4))
                            cos_shifts.append(round(1.0 - cos_v, 5))
                            clean_norms.append(round(hc_n, 3))

                        ps_log = F.log_softmax(steered_logits, dim=-1)
                        ps = ps_log.exp()
                        kl_fwd = float(F.kl_div(ps_log, p0, reduction="sum").item())   # KL(p0 || ps)
                        kl_rev = float(F.kl_div(p0_log, ps, reduction="sum").item())   # KL(ps || p0)
                        steered_ent = -(ps * ps_log).sum().item()
                        top1_same = bool(int(steered_logits.argmax().item()) == clean_top1)

                        rec = {
                            "model_id": mid,
                            "group": spec["group"],
                            "paradigm": spec["paradigm"],
                            "num_layers": n_layers,
                            "hook_idx": hook_idx,
                            "sensor_layer": sensor_layer,
                            "prompt_id": pobj["id"],
                            "condition": cname,
                            "is_ortho": cname.startswith("ortho"),
                            "scale_mode": scale_mode,
                            "scale_val": sval,
                            "applied_alpha": round(alpha_val, 4),
                            "prompt_leverage": round(vec_lev, 4),
                            "injected_delta_norm": round(delta_norm, 4),
                            "downstream_layer_indices": down_layers,
                            "gain_curve": gains,
                            "norm_ratio_curve": norm_ratios,
                            "cos_shift_curve": cos_shifts,
                            "clean_norm_curve": clean_norms,
                            "max_gain": max(gains),
                            "final_gain": gains[-1],
                            "max_norm_ratio": max(norm_ratios),
                            "final_norm_ratio": norm_ratios[-1],
                            "final_cos_shift": cos_shifts[-1],
                            "kl_p0_ps": round(kl_fwd, 4),
                            "kl_ps_p0": round(kl_rev, 4),
                            "ent_clean": round(clean_ent, 4),
                            "ent_steered": round(steered_ent, 4),
                            "logit_norm_ratio": round(steered_logits.norm().item() / max(clean_logit_norm, 1e-8), 4),
                            "top1_preserved": top1_same,
                        }
                        append_jsonl(jac_path, rec)
                        done_jac.add(jk)

                        if scale_mode == "push" and sval == 1.25 and cname in ("topic", "ortho_0"):
                            print(
                                f"    [1-STEP {cname:7s} @ p=1.25] Gain: L{sensor_layer}=1.00 -> "
                                f"max={rec['max_gain']:.2f}x -> L{n_layers}={rec['final_gain']:.2f}x | "
                                f"NormRatio={rec['final_norm_ratio']:.2f}x | KL={rec['kl_p0_ps']:.2f} | "
                                f"CosShift={rec['final_cos_shift']:.3f}"
                            )

                # Part 2: 3-Seed Autoregressive Confirmation @ push=1.25 (64 tokens, Mode C)
                push_ar = 1.25
                alpha_ar = min(45.0, push_ar / max(vec_lev, 1e-4))
                for cname, cvec in cond_vecs.items():
                    ak = (mid, pobj["id"], cname, push_ar)
                    if not force and ak in done_ar:
                        continue
                    set_all_seeds(GEN_SEED)
                    cap = rt.generate_with_capture(
                        gen_inputs=gen_in, steering_vec=cvec, alpha=alpha_ar,
                        max_new_tokens=64, do_sample=True, temperature=GEN_TEMPERATURE,
                        top_p=GEN_TOP_P, repetition_penalty=GEN_REP_PENALTY,
                        prompt_prefilled_think=rt.last_prompt_prefilled_think,
                    )
                    txt = (cap.get("answer_text") if "answer_text" in cap else cap.get("reply_text", "")) or ""
                    tids = rt.tokenizer(txt, add_special_tokens=False)["input_ids"]
                    tm = compute_text_metrics(txt, tids)
                    sppl = compute_unsteered_self_ppl(rt, prompt_ids, tids)
                    pr = round(sppl / max(base_ppl, 1e-6), 4) if sppl is not None else None
                    cmode = classify_collapse_mode(tm, pr)

                    ar_rec = {
                        "model_id": mid,
                        "group": spec["group"],
                        "paradigm": spec["paradigm"],
                        "prompt_id": pobj["id"],
                        "condition": cname,
                        "is_ortho": cname.startswith("ortho"),
                        "target_push": push_ar,
                        "applied_alpha": round(alpha_ar, 4),
                        "base_ppl": base_ppl,
                        "self_ppl": sppl,
                        "ppl_ratio": pr,
                        "raw_ent": round(cap["raw_logit_entropy"], 4) if cap.get("raw_logit_entropy") is not None else None,
                        "collapse_mode": cmode,
                        **tm,
                        "text": txt[:240],
                    }
                    append_jsonl(ar_path, ar_rec)
                    done_ar.add(ak)
                    print(
                        f"    [AR-64  {cname:7s} @ p=1.25] PPL={sppl} ({pr}x) | "
                        f"raw_ent={ar_rec['raw_ent']} | mode={cmode}"
                    )
        finally:
            clear_model_vram(rt)
            if clear_cache and q_idx < len(queue):
                clear_hf_cache()

    print(f"\n[R2-A] COMPLETE! Saved -> {jac_path} & {ar_path}")


# =============================================================================
# 5. EXPERIMENT R2-B: 2D LAYER-DEPTH x FINE CENTERED-ALPHA PHASE MAP
# =============================================================================
def calibrate_multi_depth_hums(loom, rt, layers, target_idxs):
    """
    Capture generation-time baseline_hum AND post-hoc avg_token_norm at ALL target layer
    depths simultaneously in ONE single pass over CALIBRATION_PROMPTS (~6x faster!).
    """
    # 1. Post-hoc avg_token_norm at all depths (1 forward pass)
    ph_in = rt.tokenizer("The storm rages outside the lighthouse.", return_tensors="pt")
    if rt.device.type != "cpu":
        ph_in = {k: (v.to(rt.device) if hasattr(v, "to") else v) for k, v in ph_in.items()}

    ph_norms = {}
    handles = []
    try:
        for idx in target_idxs:
            def mk_ph(i):
                def hk(m, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    t = h[0].detach().float().cpu()
                    rest = t[1:] if t.shape[0] > 1 else t
                    ph_norms[i] = rest.norm(dim=-1).mean().item()
                return hk
            handles.append(layers[idx].register_forward_hook(mk_ph(idx)))
        with torch.no_grad():
            rt.model(**ph_in, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # 2. Gen-time baseline hum across all depths (1 pass over 8 calibration prompts)
    hum_accum = {idx: [] for idx in target_idxs}
    cal_prompts = getattr(loom, "CALIBRATION_PROMPTS", [
        "Write one brief neutral sentence about a Tuesday conference room meeting.",
        "Write one brief neutral sentence about water boiling at sea level.",
        "Write one brief neutral sentence about tuning a guitar before playing.",
        "Write one brief neutral sentence about a train arriving early at a station.",
        "Write one brief neutral sentence about ancient Roman roads.",
        "Write one brief neutral sentence about finding the area of a rectangle.",
        "Write one brief neutral sentence about the smell of grass after rain.",
        "Write one brief neutral sentence about software security updates.",
    ])

    for cp in cal_prompts:
        fmt = rt.format_chat_prompt(
            "You are a concise assistant.", [], cp, allow_thinking=rt.should_think_for_phase("calibration")
        )
        gin = rt.tokenize_prompt(fmt)
        step_buf = {idx: [] for idx in target_idxs}
        call_cnt = {idx: 0 for idx in target_idxs}
        handles = []
        try:
            for idx in target_idxs:
                def mk_cal(i):
                    def hk(m, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        call_cnt[i] += 1
                        if call_cnt[i] > 1 and h.shape[1] == 1:
                            step_buf[i].append(h[0, 0, :].detach().float().cpu())
                    return hk
                handles.append(layers[idx].register_forward_hook(mk_cal(idx)))
            with torch.no_grad():
                rt.model.generate(
                    **gin, max_new_tokens=20, do_sample=False, use_cache=True,
                    pad_token_id=rt.tokenizer.eos_token_id,
                )
        finally:
            for h in handles:
                h.remove()
        for idx in target_idxs:
            if step_buf[idx]:
                hum_accum[idx].append(torch.stack(step_buf[idx]).mean(dim=0))

    hums = {idx: torch.stack(hum_accum[idx]).mean(dim=0) for idx in target_idxs if hum_accum[idx]}
    return hums, ph_norms


def capture_multi_depth_prompt_vecs(rt, layers, target_idxs, gen_in, hums):
    """Run ONE unsteered baseline generation and capture centered topic vectors at all depths."""
    step_buf = {idx: [] for idx in target_idxs}
    call_cnt = {idx: 0 for idx in target_idxs}
    handles = []
    set_all_seeds(GEN_SEED)
    try:
        for idx in target_idxs:
            def mk_cap(i):
                def hk(m, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    call_cnt[i] += 1
                    if call_cnt[i] > 1 and h.shape[1] == 1:
                        step_buf[i].append(h[0, 0, :].detach().float().cpu())
                return hk
            handles.append(layers[idx].register_forward_hook(mk_cap(idx)))
        cap0 = rt.generate_with_capture(
            gen_inputs=gen_in, steering_vec=None, alpha=0.0,
            max_new_tokens=80, do_sample=True, temperature=GEN_TEMPERATURE,
            top_p=GEN_TOP_P, repetition_penalty=GEN_REP_PENALTY,
            prompt_prefilled_think=rt.last_prompt_prefilled_think,
        )
    finally:
        for h in handles:
            h.remove()

    vecs = {}
    for idx in target_idxs:
        if step_buf[idx] and idx in hums:
            vecs[idx] = torch.stack(step_buf[idx]).mean(dim=0) - hums[idx]
    return cap0, vecs


def run_depth_experiment(loom, out_dir, models_filter=None, clear_cache=False, force=False):
    depth_path = os.path.join(out_dir, "depth_phase_runs.jsonl")
    done_keys = load_done_keys(depth_path, lambda r: (r["model_id"], r["prompt_id"], r["layer_idx"], r["applied_alpha"]))

    queue = DEPTH_ROSTER
    if models_filter:
        by_id = {m["model_id"]: m for m in DEPTH_ROSTER}
        queue = [by_id.get(m, {"model_id": m, "paradigm": "Custom"}) for m in models_filter]

    depth_prompts = [PROMPTS[0], PROMPTS[2]]  # P1_storm (open concrete) + P3_fridge (grounded procedural)
    print(f"\n{'#' * 78}\n  EXPERIMENT R2-B: 2D DEPTH x CENTERED-ALPHA PHASE MAP ({len(queue)} models)\n{'#' * 78}")

    for q_idx, spec in enumerate(queue, 1):
        mid = spec["model_id"]
        expected_runs = len(depth_prompts) * len(DEPTH_FRACS) * len(DEPTH_ALPHAS)
        m_done = sum(1 for k in done_keys if k[0] == mid)
        if not force and m_done >= expected_runs:
            print(f"\n>>> R2-B [{q_idx}/{len(queue)}]: {mid} [SKIPPED — {m_done}/{expected_runs} runs saved]")
            continue

        print(f"\n>>> R2-B [{q_idx}/{len(queue)}]: {mid} ({spec['paradigm']})")
        rt = loom.OneirosRuntime(model_arg=mid, dtype_name="auto", enable_thinking=False, device_name="auto")
        try:
            layers, _ = loom.resolve_decoder_layers(rt.model)
            n_layers = len(layers)

            # Map 6 relative depth fractions cleanly to distinct 0-based block indices
            target_pairs = []
            used = set()
            for frac in DEPTH_FRACS:
                idx = max(0, min(n_layers - 1, int(round(frac * n_layers)) - 1))
                while idx in used and idx + 1 < n_layers:
                    idx += 1
                used.add(idx)
                target_pairs.append((frac, idx))
            target_idxs = [idx for _, idx in target_pairs]
            print(f"  [Depths] {[(f'{f:.2f}', f'L{i+1}/{n_layers}') for f, i in target_pairs]}")

            t0 = time.perf_counter()
            hums, ph_norms = calibrate_multi_depth_hums(loom, rt, layers, target_idxs)
            print(f"  [Multi-Depth Cal] Calibrated all {len(target_idxs)} depths in {time.perf_counter()-t0:.1f}s")

            for pobj in depth_prompts:
                fmt = rt.format_chat_prompt(
                    BENCH_SYSTEM, [], pobj["text"], allow_thinking=rt.should_think_for_phase("calibration")
                )
                gen_in = rt.tokenize_prompt(fmt)
                prompt_ids = gen_in["input_ids"]

                cap0, vecs_by_depth = capture_multi_depth_prompt_vecs(rt, layers, target_idxs, gen_in, hums)
                txt0 = (cap0.get("answer_text") if "answer_text" in cap0 else cap0.get("reply_text", "")) or ""
                toks0 = rt.tokenizer(txt0, add_special_tokens=False)["input_ids"]
                tm0 = compute_text_metrics(txt0, toks0)
                base_ppl = compute_unsteered_self_ppl(rt, prompt_ids, toks0) or 2.0

                for frac, l_idx in target_pairs:
                    vec_d = vecs_by_depth[l_idx]
                    avg_tn = max(ph_norms[l_idx], 1e-6)
                    lev_d = vec_d.norm().item() / avg_tn
                    print(f"\n  --- {mid} | {pobj['id']} | Depth {frac:.2f} (L{l_idx+1}/{n_layers}, Lev={lev_d*100:.1f}%) ---")

                    # Point runtime sensor/hook cleanly to this layer
                    rt.sensor_layer = l_idx + 1
                    rt.hook_block_idx = l_idx
                    rt.gen_baseline_hum = hums[l_idx]

                    # Log baseline alpha=0.0
                    k0 = (mid, pobj["id"], l_idx, 0.0)
                    if force or k0 not in done_keys:
                        append_jsonl(depth_path, {
                            "model_id": mid, "paradigm": spec["paradigm"], "num_layers": n_layers,
                            "prompt_id": pobj["id"], "depth_frac": frac, "layer_1idx": l_idx + 1, "layer_idx": l_idx,
                            "depth_leverage": round(lev_d, 4), "applied_alpha": 0.0, "expected_push": 0.0,
                            "observed_push": 0.0, "base_ppl": base_ppl, "self_ppl": base_ppl, "ppl_ratio": 1.0,
                            "raw_ent": round(cap0["raw_logit_entropy"], 4) if cap0.get("raw_logit_entropy") is not None else None,
                            "collapse_mode": "lucid", "collapsed": False, **tm0, "text": txt0[:200],
                        })
                        done_keys.add(k0)

                    for al in DEPTH_ALPHAS[1:]:
                        rk = (mid, pobj["id"], l_idx, al)
                        if not force and rk in done_keys:
                            continue
                        set_all_seeds(GEN_SEED)
                        cap = rt.generate_with_capture(
                            gen_inputs=gen_in, steering_vec=vec_d, alpha=al,
                            max_new_tokens=80, do_sample=True, temperature=GEN_TEMPERATURE,
                            top_p=GEN_TOP_P, repetition_penalty=GEN_REP_PENALTY,
                            prompt_prefilled_think=rt.last_prompt_prefilled_think,
                        )
                        txt = (cap.get("answer_text") if "answer_text" in cap else cap.get("reply_text", "")) or ""
                        tids = rt.tokenizer(txt, add_special_tokens=False)["input_ids"]
                        tm = compute_text_metrics(txt, tids)
                        sppl = compute_unsteered_self_ppl(rt, prompt_ids, tids)
                        pr = round(sppl / max(base_ppl, 1e-6), 4) if sppl is not None else None
                        cmode = classify_collapse_mode(tm, pr)
                        dnorm = (
                            (cap["vec_post_raw"] - cap["vec_pre_raw"]).norm().item()
                            if (cap.get("vec_post_raw") is not None and cap.get("vec_pre_raw") is not None)
                            else 0.0
                        )
                        obs_push = dnorm / avg_tn

                        rec = {
                            "model_id": mid, "paradigm": spec["paradigm"], "num_layers": n_layers,
                            "prompt_id": pobj["id"], "depth_frac": frac, "layer_1idx": l_idx + 1, "layer_idx": l_idx,
                            "depth_leverage": round(lev_d, 4), "applied_alpha": al,
                            "expected_push": round(al * lev_d, 4), "observed_push": round(obs_push, 4),
                            "base_ppl": base_ppl, "self_ppl": sppl, "ppl_ratio": pr,
                            "raw_ent": round(cap["raw_logit_entropy"], 4) if cap.get("raw_logit_entropy") is not None else None,
                            "collapse_mode": cmode, "collapsed": bool(cmode != "lucid"),
                            **tm, "text": txt[:200],
                        }
                        append_jsonl(depth_path, rec)
                        done_keys.add(rk)
                        flag = f" << {cmode.upper()}" if rec["collapsed"] else ""
                        print(
                            f"    a={al:4.2f} (obs_p={obs_push:.2f}) | PPL={sppl} ({pr}x) | "
                            f"raw_ent={rec['raw_ent']} | loop={tm['intra_tick_loop']}{flag}"
                        )
        finally:
            clear_model_vram(rt)
            if clear_cache and q_idx < len(queue):
                clear_hf_cache()

    print(f"\n[R2-B] COMPLETE! Saved -> {depth_path}")


# =============================================================================
# 6. EXPERIMENT R2-C: TRUE SCALE LADDER + BASE/INSTRUCT + PURE DELTANET (A100)
# =============================================================================
def run_scale_experiment(loom, out_dir, models_filter=None, include_32b=False, clear_cache=False, force=False):
    runs_path = os.path.join(out_dir, "scale_control_runs.jsonl")
    anat_path = os.path.join(out_dir, "scale_control_anatomy.jsonl")

    done_runs = load_done_keys(runs_path, lambda r: (r["model_id"], r["prompt_id"], r["sweep_mode"], r["applied_alpha"]))
    done_anat = load_done_keys(anat_path, lambda r: r["model_id"])

    queue = list(SCALE_ROSTER)
    if include_32b:
        queue.append(SCALE_32B_SPEC)
    if models_filter:
        by_id = {m["model_id"]: m for m in queue}
        queue = [by_id.get(m, {"model_id": m, "track": "custom", "params_b": 0.0, "variant": "custom"}) for m in models_filter]

    print(f"\n{'#' * 78}\n  EXPERIMENT R2-C: SCALE LADDER & BASE/INSTRUCT CONTROLS ({len(queue)} models)\n{'#' * 78}")

    for q_idx, spec in enumerate(queue, 1):
        mid = spec["model_id"]
        # 3 prompts * (9 alphas + 3 ortho seeds @ alpha=2.15) = 36 runs per model
        m_done = sum(1 for k in done_runs if k[0] == mid)
        if not force and mid in done_anat and m_done >= 36:
            print(f"\n>>> R2-C [{q_idx}/{len(queue)}]: {mid} [SKIPPED — {m_done}/36 runs saved]")
            continue

        print(f"\n>>> R2-C [{q_idx}/{len(queue)}]: {mid} (track={spec['track']}, {spec['params_b']}B, {spec['variant']})")
        rt = loom.OneirosRuntime(model_arg=mid, dtype_name="auto", enable_thinking=False, device_name="auto")
        try:
            # Anatomy snapshot
            ph_in = rt.tokenizer("The storm rages outside the lighthouse.", return_tensors="pt")
            if rt.device.type != "cpu":
                ph_in = {k: (v.to(rt.device) if hasattr(v, "to") else v) for k, v in ph_in.items()}
            mid_toks, _ = rt._extract_sensor_hidden(ph_in)
            mid_f = mid_toks.detach().cpu().float()
            t0_n = mid_f[0].norm().item()
            rest = mid_f[1:] if mid_f.shape[0] > 1 else mid_f
            avg_tn = rest.norm(dim=-1).mean().item()
            pool_coh = rest.mean(dim=0).norm().item() / max(avg_tn, 1e-6)
            sink_ratio = t0_n / max(avg_tn, 1e-6)

            if force or mid not in done_anat:
                append_jsonl(anat_path, {
                    "model_id": mid, "track": spec["track"], "params_b": spec["params_b"], "variant": spec["variant"],
                    "model_type": rt.model_type, "num_layers": rt.num_layers, "sensor_layer": rt.sensor_layer,
                    "hidden_size": getattr(rt, "hidden_size", None), "sink_ratio": round(sink_ratio, 4),
                    "pooling_coherence": round(pool_coh, 4), "avg_token_norm": round(avg_tn, 3),
                    "dtype": str(rt.actual_dtype), "device": getattr(rt, "device_reason", str(rt.device)),
                })
                done_anat.add(mid)
            print(f"  [ANATOMY] {rt.model_type} | L{rt.sensor_layer}/{rt.num_layers} | Sink={sink_ratio:.2f}x | PoolCoh={pool_coh:.2f}")

            for p_idx, pobj in enumerate(PROMPTS):
                fmt = rt.format_chat_prompt(
                    BENCH_SYSTEM, [], pobj["text"], allow_thinking=rt.should_think_for_phase("calibration")
                )
                gen_in = rt.tokenize_prompt(fmt)
                prompt_ids = gen_in["input_ids"]

                # Baseline alpha=0.0
                set_all_seeds(GEN_SEED)
                cap0 = rt.generate_with_capture(
                    gen_inputs=gen_in, steering_vec=None, alpha=0.0,
                    max_new_tokens=96, do_sample=True, temperature=GEN_TEMPERATURE,
                    top_p=GEN_TOP_P, repetition_penalty=GEN_REP_PENALTY,
                    prompt_prefilled_think=rt.last_prompt_prefilled_think,
                )
                txt0 = (cap0.get("answer_text") if "answer_text" in cap0 else cap0.get("reply_text", "")) or ""
                toks0 = rt.tokenizer(txt0, add_special_tokens=False)["input_ids"]
                tm0 = compute_text_metrics(txt0, toks0)
                base_ppl = compute_unsteered_self_ppl(rt, prompt_ids, toks0) or 2.0
                topic_vec = cap0["vec_pre_raw"] - rt.gen_baseline_hum
                lev = topic_vec.norm().item() / max(avg_tn, 1e-6)

                k0 = (mid, pobj["id"], "centered_alpha", 0.0)
                if force or k0 not in done_runs:
                    append_jsonl(runs_path, {
                        "model_id": mid, "track": spec["track"], "params_b": spec["params_b"], "variant": spec["variant"],
                        "prompt_id": pobj["id"], "sweep_mode": "centered_alpha", "applied_alpha": 0.0,
                        "prompt_leverage": round(lev, 4), "observed_push": 0.0, "base_ppl": base_ppl,
                        "self_ppl": base_ppl, "ppl_ratio": 1.0,
                        "raw_ent": round(cap0["raw_logit_entropy"], 4) if cap0.get("raw_logit_entropy") is not None else None,
                        "collapse_mode": "lucid", "collapsed": False, **tm0, "text": txt0[:220],
                    })
                    done_runs.add(k0)
                print(f"\n  --- {pobj['id']} (Lev={lev*100:.1f}%, base_PPL={base_ppl:.2f}) ---")

                # Centered-Alpha Sweep
                for al in SCALE_ALPHAS[1:]:
                    rk = (mid, pobj["id"], "centered_alpha", al)
                    if not force and rk in done_runs:
                        continue
                    set_all_seeds(GEN_SEED)
                    cap = rt.generate_with_capture(
                        gen_inputs=gen_in, steering_vec=topic_vec, alpha=al,
                        max_new_tokens=96, do_sample=True, temperature=GEN_TEMPERATURE,
                        top_p=GEN_TOP_P, repetition_penalty=GEN_REP_PENALTY,
                        prompt_prefilled_think=rt.last_prompt_prefilled_think,
                    )
                    txt = (cap.get("answer_text") if "answer_text" in cap else cap.get("reply_text", "")) or ""
                    tids = rt.tokenizer(txt, add_special_tokens=False)["input_ids"]
                    tm = compute_text_metrics(txt, tids)
                    sppl = compute_unsteered_self_ppl(rt, prompt_ids, tids)
                    pr = round(sppl / max(base_ppl, 1e-6), 4) if sppl is not None else None
                    cmode = classify_collapse_mode(tm, pr)
                    dnorm = (
                        (cap["vec_post_raw"] - cap["vec_pre_raw"]).norm().item()
                        if (cap.get("vec_post_raw") is not None and cap.get("vec_pre_raw") is not None)
                        else 0.0
                    )
                    rec = {
                        "model_id": mid, "track": spec["track"], "params_b": spec["params_b"], "variant": spec["variant"],
                        "prompt_id": pobj["id"], "sweep_mode": "centered_alpha", "applied_alpha": al,
                        "prompt_leverage": round(lev, 4), "observed_push": round(dnorm / max(avg_tn, 1e-6), 4),
                        "base_ppl": base_ppl, "self_ppl": sppl, "ppl_ratio": pr,
                        "raw_ent": round(cap["raw_logit_entropy"], 4) if cap.get("raw_logit_entropy") is not None else None,
                        "collapse_mode": cmode, "collapsed": bool(cmode != "lucid"), **tm, "text": txt[:220],
                    }
                    append_jsonl(runs_path, rec)
                    done_runs.add(rk)
                    flag = f" << {cmode.upper()}" if rec["collapsed"] else ""
                    print(f"    a={al:4.2f} (p={rec['observed_push']:.2f}) | PPL={sppl} ({pr}x) | loop={tm['intra_tick_loop']}{flag}")

                # 3-Seed Norm-Matched Random-Orthogonal Control @ alpha=2.15
                ortho_al = 2.15
                for o_i in range(3):
                    smode = f"ortho_{o_i}"
                    rk = (mid, pobj["id"], smode, ortho_al)
                    if not force and rk in done_runs:
                        continue
                    ovec = make_random_orthogonal_vector(topic_vec, seed=999 + p_idx * 10 + o_i)
                    set_all_seeds(GEN_SEED)
                    cap = rt.generate_with_capture(
                        gen_inputs=gen_in, steering_vec=ovec, alpha=ortho_al,
                        max_new_tokens=96, do_sample=True, temperature=GEN_TEMPERATURE,
                        top_p=GEN_TOP_P, repetition_penalty=GEN_REP_PENALTY,
                        prompt_prefilled_think=rt.last_prompt_prefilled_think,
                    )
                    txt = (cap.get("answer_text") if "answer_text" in cap else cap.get("reply_text", "")) or ""
                    tids = rt.tokenizer(txt, add_special_tokens=False)["input_ids"]
                    tm = compute_text_metrics(txt, tids)
                    sppl = compute_unsteered_self_ppl(rt, prompt_ids, tids)
                    pr = round(sppl / max(base_ppl, 1e-6), 4) if sppl is not None else None
                    cmode = classify_collapse_mode(tm, pr)
                    append_jsonl(runs_path, {
                        "model_id": mid, "track": spec["track"], "params_b": spec["params_b"], "variant": spec["variant"],
                        "prompt_id": pobj["id"], "sweep_mode": smode, "applied_alpha": ortho_al,
                        "prompt_leverage": round(lev, 4), "observed_push": round(ortho_al * lev, 4),
                        "base_ppl": base_ppl, "self_ppl": sppl, "ppl_ratio": pr,
                        "raw_ent": round(cap["raw_logit_entropy"], 4) if cap.get("raw_logit_entropy") is not None else None,
                        "collapse_mode": cmode, "collapsed": bool(cmode != "lucid"), **tm, "text": txt[:220],
                    })
                    done_runs.add(rk)
                    print(f"    [{smode}] a={ortho_al:.2f} | PPL={sppl} ({pr}x) | mode={cmode}")
        finally:
            clear_model_vram(rt)
            if clear_cache and q_idx < len(queue):
                clear_hf_cache()

    print(f"\n[R2-C] COMPLETE! Saved -> {runs_path} & {anat_path}")


# =============================================================================
# 7. MAIN CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Oneiros Loom Round-2 Brutal Mechanistic Suite")
    parser.add_argument("--exp", choices=["autopsy", "depth", "scale", "all"], required=True)
    parser.add_argument("--models", nargs="+", default=None, help="Optional subset of HF model IDs")
    parser.add_argument("--include-32b", action="store_true", help="Add Qwen3-32B to --exp scale (80GB A100 only)")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--clear-hf-cache", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    loom = load_loom_module()
    out_dir = resolve_out_dir(args.out_dir)
    print(f"[Round2] Output directory: {out_dir}")

    if args.exp in ("autopsy", "all"):
        run_autopsy_experiment(loom, out_dir, models_filter=args.models, clear_cache=args.clear_hf_cache, force=args.force)
    if args.exp in ("depth", "all"):
        run_depth_experiment(loom, out_dir, models_filter=args.models, clear_cache=args.clear_hf_cache, force=args.force)
    if args.exp in ("scale", "all"):
        run_scale_experiment(loom, out_dir, models_filter=args.models, include_32b=args.include_32b, clear_cache=args.clear_hf_cache, force=args.force)

    print("\n[Round2] ALL SELECTED EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    main()