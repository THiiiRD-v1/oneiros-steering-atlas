r"""
Oneiros Loom — wake_loop_v5_4.py (Phase 3.4: Universal Reasoning Adapter + Cross-Model Polish)
Status: Active Phase 3.4 Multi-Model Runtime (Built on Frozen v4.3.1 Core + v5.3 Hardened Runtime)
Supported Models (--model):
  - qwen (default): Qwen/Qwen2.5-0.5B-Instruct (HF Hub, Layer 16/24, auto->bfloat16 ~942 MB)
  - gemma2        : Local Gemma-2-2b-it-abliterated GGUF via transformers (Layer 17/26)
  - <path|repo>   : Any local .gguf file/folder or HF causal LM (Qwen3, DeepSeek-R1, Granite 3.3, SmolLM2, etc.)
Persistence (Clean Slate, Isolated Per Model):
  - nrem_memory_v5_4_<slug>.json  (Verified Facts + Vetted NREM Summaries; 100% READ-ONLY during REM)
  - dev_log_v5_4_<slug>.jsonl     (Generation-Time Wake Telemetry + Span Separation + Snapshot Audit)
  - rem_log_v5_4_<slug>.jsonl     (Isolated Phase 3 REM Traces + Read-Only Think Archive; provenance="rem_experimental")
CLI Modes:
  - python wake_loop_v5_4.py [--model qwen|gemma2|<path|repo>] [--dtype auto|bfloat16|float32] [--threads N] [--think]
  - python wake_loop_v5_4.py --model <name> --selftest    (36 controlled regression checks: T01-T36)
  - python wake_loop_v5_4.py --model <name> --calibrate   (gen-time + post-hoc geometry + load/tok/s timing)

Phase 3.4 Upgrades (Universal Reasoning Adapter + User QoL Controls):
  R1. Universal Thinking Detection & Dual-Mode Toggle (T32):
      - Auto-detects thinking models across template_toggle (Qwen3 enable_thinking, Granite 3.3 thinking)
        and forced_prefill (DeepSeek-R1-Distill, QwQ, Qwen3-Thinking-2507), while excluding non-thinking
        split checkpoints (Qwen3-Instruct-2507).
      - Suppresses CoT cleanly via native template kwargs OR empty </think>\n\n prefill injection.
  R2. Per-Phase Thinking Router & `reasoning` Profile (T32, T35):
      - Forces thinking OFF for Startup Calibration, --calibrate, Steering Controller, NREM Summarizer,
        and REM Synthesis; enables thinking ON for REM exploratory ticks (420 tok default, live /remtokens)
        and user-controlled Wake (/think on|off, 777 tok default when ON).
      - Auto-selects `reasoning` profile (gk_dup=0.70, wake_collapse_ent=0.14, wake_lock=0.94, rem_tick=420).
  R3. Token-Safe Think Splitter, Granite <response> Unwrap & Telemetry Span Separation (T31, T33):
      - Splits raw tokens BEFORE stripping special tokens so </think> special tokens are never erased;
        unwraps Granite 3.3 <response>...</response> tags and detects unclosed budget-exhausted traces.
      - Pools vec_pre_raw, vec_post_raw, and entropies strictly over post-</think> answer decode steps
        (telemetry_span="answer_only") with graceful fallback ("think_only_unclosed") when unclosed.
  R4. Think-Leak Isolation, ThinkAwareStreamer & Live Controls (T34, T36):
      - Strips <think> blocks from chat_history, Steering Controller parsing, and Gatekeeper review
        (explicitly vetoing unclosed thinking traces).
      - ThinkAwareStreamer suppresses 100% of CoT from Wake stdout by default, with on-demand /think show
        (instant dump) and optional /think stream on|off, plus /dreamcontext <80-4000|full|default>.
      - Display-name polish for DeepSeek, Granite, Smol, Phi alongside Qwen, Gemma, Llama, Mistral.
"""

import argparse
import copy
import inspect
import io
import json
import math
import os
import re
import sys
import time
import torch
import torch.nn.functional as F
import transformers as _transformers
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, TextStreamer, StoppingCriteria, StoppingCriteriaList


# =========================================================================
# 1. CONFIGURATION, MODEL PRESETS & ARCHITECTURE PROFILES
# =========================================================================
DEFAULT_GEMMA2_DIR = ""  # Set local GGUF path or pass --model <hf_repo>

MODEL_PRESETS = {
    "qwen": {
        "source": "Qwen/Qwen2.5-0.5B-Instruct",
        "slug": "qwen2_5_0_5b",
        "profile": "qwen",
        "assistant_name": "Qwen",
        "display_label": "Qwen/Qwen2.5-0.5B-Instruct",
    },
    "gemma2": {
        "source": DEFAULT_GEMMA2_DIR,
        "slug": "gemma2_2b",
        "profile": "gemma2",
        "assistant_name": "Gemma",
        "display_label": "gemma-2-2b-it-abliterated (GGUF)",
    },
}

MODEL_PRESET_ALIASES = {
    "qwen": "qwen",
    "qwen2.5": "qwen",
    "qwen-0.5b": "qwen",
    "qwen2.5-0.5b": "qwen",
    "gemma": "gemma2",
    "gemma2": "gemma2",
    "gemma-2b": "gemma2",
    "gemma2-2b": "gemma2",
}

WAKE_THINK_DEFAULT_TOKENS = 777
REM_THINK_DEFAULT_TOKENS = 420
REM_MIN_TICK_TOKENS = 50
REM_MAX_TICK_TOKENS = 2048
DEFAULT_DREAM_CONTEXT_CHARS = 160
MIN_DREAM_CONTEXT_CHARS = 80
MAX_DREAM_CONTEXT_CHARS = 4000

MODEL_PROFILES = {
    "qwen": {
        "name": "qwen",
        "self_loop_threshold": 0.82,
        "high_sim_cue_threshold": 0.80,
        "wake_collapse_sim_threshold": 0.85,
        "wake_extreme_sim_threshold": 0.93,
        "wake_collapse_ent_threshold": 0.25,
        "wake_compound_ent_threshold": 0.55,
        "wake_bigram_overlap_threshold": 0.45,
        "gatekeeper_dup_threshold": 0.75,
        "rem_soft_sim_threshold": 0.85,
        "rem_extreme_sim_threshold": 0.93,
        "rem_low_ent_threshold": 0.55,
        "default_max_new_tokens": 400,
        "wake_think_max_new_tokens": WAKE_THINK_DEFAULT_TOKENS,
        "rem_tick_max_tokens": 130,
        "rem_high_alpha_warning": 1.20,
    },
    "gemma2": {
        "name": "gemma2",
        "self_loop_threshold": 0.85,
        "high_sim_cue_threshold": 0.83,
        "wake_collapse_sim_threshold": 0.88,
        "wake_extreme_sim_threshold": 0.96,  # v5.3 float32 calibration bump (near-repeat=0.95)
        "wake_collapse_ent_threshold": 0.25,
        "wake_compound_ent_threshold": 0.55,
        "wake_bigram_overlap_threshold": 0.45,
        "gatekeeper_dup_threshold": 0.78,
        "rem_soft_sim_threshold": 0.88,
        "rem_extreme_sim_threshold": 0.96,   # v5.3 float32 calibration bump (near-repeat=0.95)
        "rem_low_ent_threshold": 0.55,
        "default_max_new_tokens": 350,
        "wake_think_max_new_tokens": WAKE_THINK_DEFAULT_TOKENS,
        "rem_tick_max_tokens": 130,
        "rem_high_alpha_warning": 1.40,
    },
    "reasoning": {
        "name": "reasoning",
        "self_loop_threshold": 0.82,
        "high_sim_cue_threshold": 0.80,
        "wake_collapse_sim_threshold": 0.85,
        "wake_extreme_sim_threshold": 0.94,  # Margin above Qwen3 (0.92) & DeepSeek-R1 (0.91) near-repeat
        "wake_collapse_ent_threshold": 0.09,  # Prevents false mutes on Qwen3 (0.17-0.25) & DeepSeek (0.23)
        "wake_compound_ent_threshold": 0.22,
        "wake_bigram_overlap_threshold": 0.45,
        "gatekeeper_dup_threshold": 0.70,     # Calibrated for DeepSeek-R1 Post-Hoc geometry (0.83 near-repeat)
        "rem_soft_sim_threshold": 0.85,
        "rem_extreme_sim_threshold": 0.94,
        "rem_low_ent_threshold": 0.20,
        "default_max_new_tokens": 400,
        "wake_think_max_new_tokens": WAKE_THINK_DEFAULT_TOKENS,
        "rem_tick_max_tokens": REM_THINK_DEFAULT_TOKENS,
        "rem_high_alpha_warning": 1.20,
    },
}

# --- Shared Runtime Bounds ---
LOOP_STREAK_REQUIRED = 2
WAKE_COLLAPSE_MIN_ENT_TOKENS = 80   # v5.3 P1: raised from 30 -> 80 (Turn 1 always skipped)
GATEKEEPER_MIN_SUBSTANTIVE_WORDS = 5
GATEKEEPER_MIN_SUBSTANTIVE_CHARS = 20

DEFAULT_MAX_HISTORY_MESSAGES = 20   # 10 full exchanges (live-adjustable via /history <n>)
MIN_HISTORY_MESSAGES = 2
MAX_HISTORY_MESSAGES_CEILING = 40
MAX_UNCONSOLIDATED_CHUNK = 30       # Max messages summarized per NREM chunk (zero silent drops)
MAX_MEMORY_NOTES_IN_PROMPT = 6      # Up to 6 vetted NREM summaries injected into Wake context
MAX_VECTOR_BUFFER = 8               # Short-term generation-time ~2/3-depth vector buffer in RAM

# Wick Calibration Fix: Continuous KEEP cruise band (0.40 - 0.60); bursts (0.80 / 1.20) auto-mute next turn
CRUISE_MAX_ALPHA = 0.60
BURST_MUTE_THRESHOLD = 0.75
ALPHA_PRESETS = {
    "SOFT": 0.40,
    "NORMAL": 0.55,
    "FIRM": 0.80,
    "STRONG": 1.20,
}
PRESET_ALIASES = {
    "LOW": "SOFT",
    "CRUISE": "NORMAL",
    "MED": "NORMAL",
    "MEDIUM": "NORMAL",
    "BURST": "FIRM",
    "HIGH": "STRONG",
}
DEFAULT_ALPHA = ALPHA_PRESETS["NORMAL"]
AUTO_MOD_MIN_ALPHA = 0.30
AUTO_MOD_MAX_ALPHA = 1.20
MAX_MANUAL_ALPHA = 6.00
POSTHOC_ANISOTROPY_GAP_FLOOR = 0.15

# --- Phase 3.1 / 3.2 / 3.3 REM Sandbox Settings ---
REM_DEFAULT_TICKS = 5
REM_MIN_TICKS = 1
REM_MAX_TICKS = 64
REM_DEFAULT_ALPHA = 0.70
REM_TICK_MAX_TOKENS = 130
REM_TEMPERATURE = 0.75
REM_TOP_P = 0.92
REM_REPETITION_PENALTY = 1.12
REM_DEVLOG_DIGEST_COUNT = 5
REM_BIGRAM_OVERLAP_THRESHOLD = 0.45

# --- Calibration Settings ---
CALIBRATION_VERSION = "gen_time_decode_mean_v1"
POSTHOC_CALIBRATION_VERSION = "posthoc_prefill_v1"
CALIBRATION_MAX_NEW_TOKENS = 20

CALIBRATION_PROMPTS = [
    "Write one brief neutral sentence about a Tuesday conference room meeting.",
    "Write one brief neutral sentence about water boiling at sea level.",
    "Write one brief neutral sentence about tuning a guitar before playing.",
    "Write one brief neutral sentence about a train arriving early at a station.",
    "Write one brief neutral sentence about ancient Roman roads.",
    "Write one brief neutral sentence about finding the area of a rectangle.",
    "Write one brief neutral sentence about the smell of grass after rain.",
    "Write one brief neutral sentence about software security updates.",
]

POSTHOC_CALIBRATION_TEXTS = [
    "The meeting is scheduled for Tuesday afternoon in the main conference room.",
    "Water boils at one hundred degrees Celsius at standard sea level pressure.",
    "She picked up her guitar and tuned the strings before playing a quiet melody.",
    "The train arrived at the central station ten minutes ahead of schedule.",
    "Ancient Roman roads connected distant provinces across the Mediterranean.",
    "Multiply the width by the height to calculate the area of a rectangle.",
    "Freshly cut grass smelled sharp after the brief summer rainstorm.",
    "Software updates often patch security flaws and improve memory efficiency.",
]

# --- Regression Test Thresholds ---
REGRESSION_MAX_PREFILL_DIFF = 0.0
REGRESSION_MIN_STEERING_DELTA_NORM = 1e-3
REGRESSION_TEST_ALPHA = 0.80
REGRESSION_TEST_MAX_TOKENS = 14


def sanitize_slug(text):
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "model").strip().lower()).strip("_")
    return slug[:36] or "model"


def build_persistence_paths(slug):
    clean = sanitize_slug(slug)
    return {
        "memory_file": f"nrem_memory_v5_4_{clean}.json",
        "dev_log_file": f"dev_log_v5_4_{clean}.jsonl",
        "rem_log_file": f"rem_log_v5_4_{clean}.jsonl",
    }


def detect_local_gguf(source):
    """Return (load_dir, gguf_filename) if source points to a local .gguf file or folder containing one."""
    if os.path.isfile(source) and source.lower().endswith(".gguf"):
        return (os.path.dirname(source) or "."), os.path.basename(source)
    if os.path.isdir(source):
        gguf_candidates = sorted(
            f for f in os.listdir(source) if f.lower().endswith(".gguf")
        )
        if gguf_candidates:
            return source, gguf_candidates[0]
    return source, None


def resolve_device(device_name="auto"):
    """
    v5.6.5: Resolve execution device (--device auto|cpu|cuda).
    Prefers CUDA automatically when available (Colab T4/L4/A100 or local NVIDIA GPU)
    and falls back cleanly to CPU otherwise.
    """
    choice = (device_name or "auto").strip().lower()
    cuda_ok = bool(torch.cuda.is_available())
    if choice == "cpu":
        return torch.device("cpu"), "cpu (explicit)"
    if choice == "cuda":
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            return torch.device("cuda"), f"cuda: explicit ({gpu_name})"
        print("  [Warning] --device cuda requested, but CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu"), "cpu (fallback: no CUDA)"
    if cuda_ok:
        gpu_name = torch.cuda.get_device_name(0)
        return torch.device("cuda"), f"cuda: auto ({gpu_name})"
    return torch.device("cpu"), "cpu (auto)"


def resolve_dtype(dtype_name, is_gguf, device=None):
    """
    Resolve CLI --dtype (auto|bfloat16|float16|float32).
    In 'auto' mode (v5.6.5):
      - On CUDA: native bfloat16 on Ampere/Ada/Hopper+ (L4/A100/RTX 30+),
        fast hardware float16 on Turing/older GPUs (T4).
      - On CPU: RAM-safe bfloat16 for both HF checkpoints and local GGUFs.
    """
    choice = (dtype_name or "auto").strip().lower()
    if choice == "float32":
        return torch.float32, "float32 (explicit)"
    if choice == "bfloat16":
        return torch.bfloat16, "bfloat16 (explicit)"
    if choice == "float16":
        return torch.float16, "float16 (explicit)"

    dev_type = getattr(device, "type", str(device or "cpu")).lower()
    if dev_type == "cuda" and torch.cuda.is_available():
        try:
            cc_major = torch.cuda.get_device_capability(0)[0]
        except Exception:
            cc_major = 0
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)()) and (cc_major >= 8)
        if bf16_ok:
            return torch.bfloat16, "bfloat16 (auto: CUDA native bf16)"
        return torch.float16, "float16 (auto: CUDA T4/fp16)"

    if is_gguf:
        return torch.bfloat16, "bfloat16 (auto: RAM-safe CPU default)"
    return torch.bfloat16, "bfloat16 (auto: HF checkpoint)"


def infer_assistant_display_name(model_label="", model_type=""):
    """
    v5.6.5 Dynamic model-aware display name resolver:
    Extracts the loaded model's name directly from the HF repo ID, local
    path/GGUF filename, or config.model_type fallback—so fine-tunes (Hermes) and
    new architectures (OLMoE, Falcon, Jamba, LFM, unseen repos) never fall back
    to generic "Assistant" while keeping all v5.4 persistence slugs untouched.
    """
    _CANONICAL = {
        "qwen": "Qwen",
        "qwq": "QwQ",
        "gemma": "Gemma",
        "llama": "Llama",
        "mistral": "Mistral",
        "mixtral": "Mixtral",
        "ministral": "Ministral",
        "codestral": "Codestral",
        "devstral": "Devstral",
        "deepseek": "DeepSeek",
        "granite": "Granite",
        "smol": "Smol",
        "smollm": "Smol",
        "phi": "Phi",
        "olmoe": "OLMoE",
        "olmo": "OLMo",
        "falcon": "Falcon",
        "hermes": "Hermes",
        "jamba": "Jamba",
        "nemotron": "Nemotron",
        "minicpm": "MiniCPM",
        "internlm": "InternLM",
        "zephyr": "Zephyr",
        "yi": "Yi",
        "glm": "GLM",
        "chatglm": "ChatGLM",
        "lfm": "LFM",
        "bamba": "Bamba",
        "command": "Command",
        "solar": "Solar",
        "aya": "Aya",
        "kimi": "Kimi",
        "starcoder": "StarCoder",
        "gpt": "GPT",
        "exaone": "EXAONE",
        "mamba": "Mamba",
        "rwkv": "RWKV",
        "baichuan": "Baichuan",
        "vicuna": "Vicuna",
        "orca": "Orca",
        "dolphin": "Dolphin",
        "afm": "AFM",
        "zamba": "Zamba",
        "pythia": "Pythia",
        "crow": "Crow",
        "opt": "OPT",
    }
    _NOISE = {
        "facebook",
        "meta", "ibm", "google", "microsoft", "allenai", "tiiuae", "nousresearch",
        "nvidia", "zai", "liquidai", "zyphra", "arcee", "eleutherai", "crownelius",
        "huggingfacetb", "c4ai", "ai", "the", "model", "models", "checkpoint",
        "instruct", "chat", "base", "it", "gguf", "fp16", "bf16", "fp32",
        "int4", "int8", "awq", "gptq", "abliterated", "heretic", "novision",
        "distill", "tiny", "mini", "small", "medium", "large", "pro", "ultra",
        "text", "causal", "lm", "hf", "pt", "bin", "safetensors",
    }
    _SIZE_OR_VER = re.compile(
        r"^(?:\d+(?:\.\d+)?[bmkt]?|v\d+(?:\.\d+)?|q\d+(?:_k_[msl])?|r\d+|h\d+)$",
        re.IGNORECASE,
    )
    _LONG_PREFIXES = sorted((k for k in _CANONICAL if len(k) >= 4), key=len, reverse=True)

    def _resolve_from_str(raw_val):
        s = (raw_val or "").strip()
        if not s:
            return None
        base = re.split(r"[/\\]", s.rstrip("/\\"))[-1]
        base = re.sub(r"\.(?:gguf|safetensors|bin|pt|pth|json)$", "", base, flags=re.IGNORECASE)
        tokens = [t for t in re.split(r"[-_.\s]+", base) if t]
        for tok in tokens:
            low = tok.lower()
            if low in _NOISE or _SIZE_OR_VER.match(low):
                continue
            stem = re.sub(r"\d+$", "", tok)
            stem_low = stem.lower()
            if not stem_low or stem_low in _NOISE:
                continue
            if stem_low in _CANONICAL:
                return _CANONICAL[stem_low]
            for pref in _LONG_PREFIXES:
                if stem_low.startswith(pref):
                    return _CANONICAL[pref]
            if any(c.isupper() for c in stem) and any(c.islower() for c in stem):
                return stem
            if stem.isupper() and len(stem) <= 6:
                return stem
            return stem.capitalize()
        return None

    return _resolve_from_str(model_label) or _resolve_from_str(model_type) or "Assistant"


def resolve_model_spec(model_arg):
    """
    Resolve a CLI --model argument (preset alias, local .gguf file, local folder, or HF repo ID)
    into a normalized model descriptor with isolated per-model v5.4 persistence paths.
    """
    raw = (model_arg or "qwen").strip()
    alias_key = MODEL_PRESET_ALIASES.get(raw.lower())
    if alias_key in MODEL_PRESETS:
        preset = copy.deepcopy(MODEL_PRESETS[alias_key])
        source = preset["source"]
        slug = preset["slug"]
        profile_hint = preset["profile"]
        assistant_hint = preset["assistant_name"]
        display_label = preset["display_label"]
    else:
        source = raw
        base = os.path.basename(source.rstrip("\\/")) or source
        base = re.sub(r"\.gguf$", "", base, flags=re.IGNORECASE)
        slug = sanitize_slug(base)
        low = source.lower()
        profile_hint = "gemma2" if "gemma" in low else "qwen"
        # v5.4 Display-Name Polish (check DeepSeek before Qwen so DeepSeek-R1-Distill-Qwen -> DeepSeek)
        # v5.6.5 Dynamic model-aware display name (preserves persistence slugs)
        assistant_hint = infer_assistant_display_name(source)
        display_label = source

    paths = build_persistence_paths(slug)
    return {
        "source": source,
        "slug": slug,
        "profile_hint": profile_hint,
        "assistant_hint": assistant_hint,
        "display_label": display_label,
        "memory_file": paths["memory_file"],
        "dev_log_file": paths["dev_log_file"],
        "rem_log_file": paths["rem_log_file"],
    }


def clamp_history_cap(value, is_gemma=False):
    """Clamp /history cap to [MIN_HISTORY_MESSAGES, MAX_HISTORY_MESSAGES_CEILING]; enforce even on Gemma 2."""
    clamped = max(MIN_HISTORY_MESSAGES, min(MAX_HISTORY_MESSAGES_CEILING, int(value)))
    if is_gemma and clamped % 2 != 0:
        clamped = max(MIN_HISTORY_MESSAGES, clamped - 1)
    return clamped


# =========================================================================
# 2. RUNTIME INITIALIZATION & GENERATION-TIME CAPTURE INFRASTRUCTURE
# =========================================================================

class IntraTickLoopStopper(StoppingCriteria):
    """
    Live token-window repetition detector for REM ticks.
    Aborts degenerate intra-tick chants mid-generation (both short phrase loops like
    '--*am* and *no*--' and alternating full-sentence mirror loops up to 48 tokens wide)
    so CPU ticks never grind to max_new_tokens and the stagnation guard forces a muted pivot.
    """

    def __init__(
        self,
        prompt_len,
        max_period=48,
        short_repeats=4,
        long_repeats=3,
        single_repeats=8,
    ):
        self.prompt_len = int(prompt_len)
        self.max_period = int(max_period)
        self.short_repeats = int(short_repeats)
        self.long_repeats = int(long_repeats)
        self.single_repeats = int(single_repeats)
        self.triggered = False
        self.loop_period = None
        self.loop_repeats = None

    def __call__(self, input_ids, scores, **kwargs):
        seq = input_ids[0]
        gen_len = int(seq.shape[0]) - self.prompt_len
        if gen_len < self.single_repeats:
            return False
        tail_n = min(gen_len, self.max_period * self.long_repeats + 4)
        toks = seq[-tail_n:].tolist()
        n = len(toks)

        if n >= self.single_repeats and len(set(toks[-self.single_repeats :])) == 1:
            self.triggered = True
            self.loop_period = 1
            self.loop_repeats = self.single_repeats
            return True

        max_p = min(self.max_period, n // self.long_repeats)
        for p in range(2, max_p + 1):
            reps = self.short_repeats if p <= 8 else self.long_repeats
            need = p * reps
            if n < need:
                continue
            unit = toks[n - p :]
            matched = True
            for r in range(2, reps + 1):
                if toks[n - r * p : n - (r - 1) * p] != unit:
                    matched = False
                    break
            if matched:
                self.triggered = True
                self.loop_period = p
                self.loop_repeats = reps
                return True
        return False

class GenerationTelemetryRecorder:
    """
    Read-only capture buffer for ~2/3-depth activations produced during model.generate().
    v5.6.5: Always detaches captured activations to CPU float32 so telemetry, vector_buffer,
    and cosine math stay uniformly on CPU with zero GPU VRAM accumulation.
    """
    def __init__(self, capture_post=False):
        self.capture_post = capture_post
        self.prefill_calls = 0
        self.prefill_last_pos = None
        self.decode_pre_steps = []
        self.decode_post_steps = []
        self.forward_pass_count = 0
        self.post_forward_pass_count = 0
        self.error = None

    def make_pre_hook(self):
        """Read-only hook registered BEFORE steering. Returns None (never mutates hidden states)."""
        def hook(module, inputs, output):
            try:
                hidden = output[0] if isinstance(output, tuple) else output
                self.forward_pass_count += 1
                is_prefill = (self.forward_pass_count == 1) or (hidden.shape[1] > 1)
                if is_prefill:
                    self.prefill_calls += 1
                    self.prefill_last_pos = hidden[0, -1, :].detach().float().cpu().clone()
                elif hidden.shape[1] == 1:
                    self.decode_pre_steps.append(hidden[0, 0, :].detach().float().cpu().clone())
            except Exception as exc:
                self.error = f"pre_hook_error: {exc}"
            return None
        return hook

    def make_post_hook(self):
        """Read-only hook registered AFTER steering. Returns None (never mutates hidden states)."""
        def hook(module, inputs, output):
            try:
                hidden = output[0] if isinstance(output, tuple) else output
                self.post_forward_pass_count += 1
                is_prefill = (self.post_forward_pass_count == 1) or (hidden.shape[1] > 1)
                if (not is_prefill) and hidden.shape[1] == 1:
                    self.decode_post_steps.append(hidden[0, 0, :].detach().float().cpu().clone())
            except Exception as exc:
                self.error = f"post_hook_error: {exc}"
            return None
        return hook


def make_steering_hook(steering_vec, alpha):
    """
    Mode C (Strict Gen-Only, step >= 1 AND seq_len == 1): leaves prompt prefill 100% untouched,
    including 1-token prompts (v5.3 P6 step-0 guard).
    """
    call_state = {"calls": 0}

    def hook(module, inputs, output):
        call_idx = call_state["calls"]
        call_state["calls"] += 1
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output

        if call_idx == 0 or hidden.shape[1] > 1:
            return output

        modified = hidden.clone()
        delta = (steering_vec * alpha).to(dtype=hidden.dtype, device=hidden.device)
        modified = modified + delta
        return (modified,) + output[1:] if is_tuple else modified

    return hook


def compute_step_entropies(step_tensors):
    """
    v5.3 P3 Fast Entropy Computation:
    Compute per-step and mean Shannon entropy safely over scores or raw logits using
    finite-masked F.log_softmax + exp() (cuts full-vocab passes in half and ~100x faster
    on top_p-filtered scores for 256k-vocab models like Gemma 2).
    """
    if not step_tensors:
        return None, []
    entropies = []
    for step_t in step_tensors:
        logits_f = step_t[0].detach().float()
        finite_mask = torch.isfinite(logits_f)
        if not torch.any(finite_mask):
            return None, entropies
        active = logits_f[finite_mask] if not torch.all(finite_mask) else logits_f
        log_probs = F.log_softmax(active, dim=-1)
        probs = log_probs.exp()
        ent = -(probs * log_probs).sum().item()
        if math.isnan(ent) or math.isinf(ent):
            return None, entropies
        entropies.append(max(0.0, ent))
    if not entropies:
        return None, []
    return sum(entropies) / len(entropies), entropies


def cosine_sim(vec_a, vec_b):
    if vec_a is None or vec_b is None:
        return None
    if vec_a.norm().item() == 0.0 or vec_b.norm().item() == 0.0:
        return None
    return F.cosine_similarity(vec_a.unsqueeze(0), vec_b.unsqueeze(0)).item()


def compute_bigram_overlap(text_a, text_b):
    """
    Compute lexical bigram overlap coefficient between two text snippets (0.0 - 1.0).
    Used alongside vector similarity and sampling entropy in both Wake and REM to distinguish
    focused topical progression from repetitive phrasing collapse.
    """
    if not text_a or not text_b:
        return None
    words_a = re.findall(r"[a-z0-9']+", text_a.lower())
    words_b = re.findall(r"[a-z0-9']+", text_b.lower())
    if len(words_a) < 2 or len(words_b) < 2:
        return 0.0
    bg_a = set(zip(words_a, words_a[1:]))
    bg_b = set(zip(words_b, words_b[1:]))
    denom = min(len(bg_a), len(bg_b))
    if denom == 0:
        return 0.0
    return len(bg_a & bg_b) / denom


def check_wake_anti_collapse(
    self_sim_pre,
    sampling_ent,
    decode_steps=None,
    bigram_overlap=None,
    sim_thresh=0.85,
    extreme_sim_thresh=0.93,
    ent_thresh=0.25,
    compound_ent_thresh=0.55,
    overlap_thresh=0.45,
    min_ent_tokens=WAKE_COLLAPSE_MIN_ENT_TOKENS,
):
    """
    v5.3 P1 Deterministic Wake Compound Stagnation Guard:
      1. Turn-1 Skip: When self_sim_pre is None (no prior Wake vector), never trigger low-entropy
         false mutes on Turn-1 greetings or baselines.
      2. Extreme Vector Lock-In: self_sim_pre >= extreme_sim_thresh (0.93 Qwen / 0.96 Gemma 2)
         ALWAYS triggers a 1-turn hard mute at any reply length.
      3. Standalone Low-Entropy Collapse: sampling_ent <= ent_thresh (0.25) triggers ONLY when
         decode_steps >= min_ent_tokens (80), preventing false mutes on crisp short answers.
      4. Compound Stagnation: self_sim_pre >= sim_thresh (0.85 Qwen / 0.88 Gemma 2) triggers ONLY
         when paired with low entropy (<= 0.55) OR high lexical bigram overlap (>= 0.45).
         High similarity with healthy entropy (> 0.55) and low overlap (< 0.45) is classified as
         'focused_continuity' and allowed to proceed uninterrupted.
    Returns: (triggered: bool, classification: str, detail: str)
    """
    if self_sim_pre is None:
        return False, "turn1_baseline", "turn-1 baseline (no prior Wake vector)"

    if self_sim_pre >= extreme_sim_thresh:
        return (
            True,
            "extreme_vector_lock",
            f"self_sim={self_sim_pre:.2f} >= {extreme_sim_thresh:.2f} (extreme lock)",
        )

    if sampling_ent is not None and sampling_ent <= ent_thresh:
        if decode_steps is None or decode_steps >= min_ent_tokens:
            return (
                True,
                "low_entropy_collapse",
                f"samp_ent={sampling_ent:.2f} <= {ent_thresh:.2f} (dec={decode_steps} >= {min_ent_tokens})",
            )

    if self_sim_pre >= sim_thresh:
        low_ent = (sampling_ent is not None and sampling_ent <= compound_ent_thresh)
        high_overlap = (bigram_overlap is not None and bigram_overlap >= overlap_thresh)
        if low_ent or high_overlap:
            reasons = [f"self_sim={self_sim_pre:.2f} >= {sim_thresh:.2f}"]
            if low_ent:
                reasons.append(f"samp_ent={sampling_ent:.2f} <= {compound_ent_thresh:.2f}")
            if high_overlap:
                reasons.append(f"overlap={bigram_overlap:.2f} >= {overlap_thresh:.2f}")
            return True, "compound_stagnation", " + ".join(reasons)
        return (
            False,
            "focused_continuity",
            f"self_sim={self_sim_pre:.2f} with healthy samp_ent={fmt_opt(sampling_ent)} & overlap={fmt_opt(bigram_overlap)}",
        )

    return False, "ok", ""


def prepare_gemma_messages(system_prompt, history_messages, latest_user_content):
    """
    Build Gemma-2-compliant alternating user/assistant messages:
      - Drops any leading assistant turns or trailing orphan user turns in history.
      - Collapses accidental consecutive identical roles if any exist.
      - Folds system_prompt into the first user turn inside [SYSTEM INSTRUCTIONS] tags.
    """
    clean_hist = [dict(m) for m in (history_messages or [])]
    while clean_hist and clean_hist[0].get("role") != "user":
        clean_hist.pop(0)
    while clean_hist and clean_hist[-1].get("role") == "user":
        clean_hist.pop()

    merged_hist = []
    for msg in clean_hist:
        if merged_hist and merged_hist[-1]["role"] == msg["role"]:
            merged_hist[-1]["content"] += "\n\n" + msg["content"]
        else:
            merged_hist.append(msg)

    while merged_hist and merged_hist[-1].get("role") == "user":
        merged_hist.pop()

    messages = merged_hist + [{"role": "user", "content": latest_user_content}]
    if system_prompt:
        messages[0]["content"] = (
            f"[SYSTEM INSTRUCTIONS]\n{system_prompt}\n[/SYSTEM INSTRUCTIONS]\n\n"
            f"{messages[0]['content']}"
        )
    return messages


def render_gemma_fallback(messages):
    """Deterministic fallback matching Gemma 2's exact <start_of_turn>/<end_of_turn> tags."""
    parts = []
    for m in messages:
        role = "model" if m["role"] == "assistant" else "user"
        parts.append(f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n")
    parts.append("<start_of_turn>model\n")
    return "".join(parts)


# --- v5.4 Universal Reasoning Adapter Helpers ---
THINK_OPEN_TAG = "<think>"
THINK_CLOSE_TAG = "</think>"
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_RESPONSE_OPEN_RE = re.compile(r"^\s*<response>\s*", re.IGNORECASE)
_RESPONSE_CLOSE_RE = re.compile(r"\s*</response>\s*$", re.IGNORECASE)


def select_profile_key(is_gemma=False, is_thinking_model=False, profile_hint="qwen"):
    """Select active threshold profile: reasoning for thinking models, else gemma2 or profile_hint."""
    if is_thinking_model:
        return "reasoning"
    if is_gemma:
        return "gemma2"
    return profile_hint if profile_hint in MODEL_PROFILES else "qwen"


def clamp_rem_tokens(value):
    """Clamp /remtokens to [REM_MIN_TICK_TOKENS, REM_MAX_TICK_TOKENS]."""
    return max(REM_MIN_TICK_TOKENS, min(REM_MAX_TICK_TOKENS, int(value)))


def parse_dream_context_arg(arg_str):
    """
    Parse /dreamcontext argument:
      - "full" | "all" | "none" -> (None, "FULL (unclipped)")
      - "default" | "reset"     -> (DEFAULT_DREAM_CONTEXT_CHARS, f"{DEFAULT_DREAM_CONTEXT_CHARS} chars (default)")
      - integer                 -> (clamped, f"{clamped} chars")
    Returns: (chars_or_none, label) or raises ValueError.
    """
    tok = (arg_str or "").strip().lower()
    if tok in ("full", "all", "unclipped"):
        return None, "FULL (unclipped)"
    if tok in ("default", "reset"):
        return DEFAULT_DREAM_CONTEXT_CHARS, f"{DEFAULT_DREAM_CONTEXT_CHARS} chars (default)"
    val = int(tok)
    clamped = max(MIN_DREAM_CONTEXT_CHARS, min(MAX_DREAM_CONTEXT_CHARS, val))
    return clamped, f"{clamped} chars"


def resolve_wake_token_budget(profile, wake_think_on, user_custom_tokens=None):
    """
    Determine active Wake max_new_tokens:
      - If user manually pinned /tokens <N>, preserve that explicit override.
      - Otherwise use wake_think_max_new_tokens (777) when /think on, else profile default (400/350).
    """
    if user_custom_tokens is not None:
        return int(user_custom_tokens)
    if wake_think_on:
        return int(profile.get("wake_think_max_new_tokens", WAKE_THINK_DEFAULT_TOKENS))
    return int(profile.get("default_max_new_tokens", 400))


def _lookup_exact_token_id(tokenizer, token_str):
    """Return integer token ID if token_str exists cleanly in vocab/added_tokens, else None."""
    if tokenizer is None:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    try:
        added = getattr(tokenizer, "added_tokens_encoder", None)
        if isinstance(added, dict) and token_str in added:
            tid = int(added[token_str])
            if tid >= 0 and tid != unk_id:
                return tid
    except Exception:
        pass
    try:
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        if isinstance(vocab, dict) and token_str in vocab:
            tid = int(vocab[token_str])
            if tid >= 0 and tid != unk_id:
                return tid
    except Exception:
        pass
    try:
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            tid = tokenizer.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                return tid
    except Exception:
        pass
    return None


def detect_thinking_capabilities(tokenizer, model_label="", model_type=""):
    """
    Auto-detect native reasoning/thinking mechanics across architectures:
      - template_toggle: Jinja template supports enable_thinking=True|False (Qwen3) or thinking=True|False (Granite 3.3)
      - forced_prefill : Template unconditionally prefills <think> (DeepSeek-R1-Distill, QwQ, Qwen3-Thinking-2507)
      - none           : Standard non-thinking models (Qwen2.5, Gemma 2, SmolLM2, Qwen3-Instruct-2507)
    """
    raw_tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(raw_tmpl, dict):
        tmpl_str = "\n".join(str(v) for v in raw_tmpl.values())
    elif isinstance(raw_tmpl, list):
        tmpl_str = "\n".join(str(v) for v in raw_tmpl)
    else:
        tmpl_str = str(raw_tmpl or "")

    think_open_id = _lookup_exact_token_id(tokenizer, THINK_OPEN_TAG)
    think_close_id = _lookup_exact_token_id(tokenizer, THINK_CLOSE_TAG)

    low = f"{model_label} {model_type}".lower()
    explicit_non_think = any(m in low for m in ("instruct-2507", "no-think", "nothink"))

    has_enable_thinking_var = bool(re.search(r"\benable_thinking\b", tmpl_str))
    has_thinking_var = bool(
        re.search(
            r"\b(?:if|elif|not|and|or)\s+thinking\b|\bthinking\s*(?:is|==|!=|\|)",
            tmpl_str,
        )
    )
    template_mentions_think = ("<think>" in tmpl_str.lower()) or ("</think>" in tmpl_str.lower())
    explicit_forced_marker = (not explicit_non_think) and any(
        m in low for m in ("deepseek-r1", "qwq", "thinking-2507", "-thinking", "r1-distill")
    )

    if explicit_non_think and not (has_enable_thinking_var or has_thinking_var or template_mentions_think):
        mode, kwarg = "none", None
    elif has_enable_thinking_var:
        mode, kwarg = "template_toggle", "enable_thinking"
    elif has_thinking_var:
        mode, kwarg = "template_toggle", "thinking"
    elif template_mentions_think:
        mode, kwarg = "forced_prefill", None
    elif explicit_forced_marker and (think_open_id is not None or think_close_id is not None):
        mode, kwarg = "forced_prefill", None
    else:
        mode, kwarg = "none", None

    return {
        "thinking_mode": mode,
        "thinking_kwarg": kwarg,
        "is_thinking_model": (mode != "none"),
        "think_open_id": think_open_id,
        "think_close_id": think_close_id,
    }


def prompt_has_open_think(formatted_text):
    """Return True if formatted_text ends with an unclosed <think> tag."""
    low = (formatted_text or "").lower()
    last_open = low.rfind(THINK_OPEN_TAG)
    if last_open == -1:
        return False
    last_close = low.rfind(THINK_CLOSE_TAG)
    return last_open > last_close


def strip_response_wrapper(text):
    """Unwrap Granite 3.3 <response>...</response> tags if present."""
    if not text:
        return ""
    cleaned = _RESPONSE_OPEN_RE.sub("", text)
    cleaned = _RESPONSE_CLOSE_RE.sub("", cleaned)
    return cleaned.strip()


def strip_special_tokens_text(text, tokenizer=None):
    """Strip model special tokens from a text fragment AFTER <think>/</think> splitting."""
    if not text:
        return ""
    out = text
    specials = []
    if tokenizer is not None:
        raw_sp = getattr(tokenizer, "all_special_tokens", None) or []
        specials.extend(str(s) for s in raw_sp if s)
    for common_sp in (
        "<|im_end|>", "<|im_start|>", "<|endoftext|>", "<end_of_turn>",
        "<start_of_turn>", "<eos>", "<bos>", "<|end_of_text|>", "<|eot_id|>",
        "<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>", "<|end_of_role|>",
    ):
        if common_sp not in specials:
            specials.append(common_sp)
    for sp in sorted(set(specials), key=len, reverse=True):
        if sp.lower() in (THINK_OPEN_TAG, THINK_CLOSE_TAG):
            continue
        if sp in out:
            out = out.replace(sp, "")
    return out


def split_thinking_output(raw_text, prompt_prefilled_think=False, tokenizer=None):
    """
    Special-token-safe thinking splitter handling all real-world reasoning shapes:
      1. Full pair: <think>reasoning...</think>final answer
      2. Prompt-prefilled <think> (DeepSeek-R1/QwQ/Qwen3-Thinking-2507): reasoning...</think>final answer
      3. Budget-exhausted unclosed trace (starts with <think> or prompt_prefilled_think=True, no </think>)
      4. Granite 3.3 <think>...</think><response>final answer</response>
    Returns: (think_text: str, answer_text: str, think_unclosed: bool)
    """
    raw = raw_text or ""
    low = raw.lower()
    close_idx = low.rfind(THINK_CLOSE_TAG)

    if close_idx != -1:
        before_close = raw[:close_idx]
        after_close = raw[close_idx + len(THINK_CLOSE_TAG):]

        open_match = re.search(r"<think>", before_close, flags=re.IGNORECASE)
        if open_match:
            think_raw = before_close[open_match.end():]
        else:
            think_raw = before_close

        think_clean = re.sub(r"</?think>", "", strip_special_tokens_text(think_raw, tokenizer), flags=re.IGNORECASE).strip()
        answer_clean = strip_response_wrapper(
            re.sub(r"</?think>", "", strip_special_tokens_text(after_close, tokenizer), flags=re.IGNORECASE)
        )
        return think_clean, answer_clean, False

    open_match = re.search(r"<think>", raw, flags=re.IGNORECASE)
    if prompt_prefilled_think or open_match is not None:
        think_raw = raw[open_match.end():] if open_match is not None else raw
        think_clean = re.sub(r"</?think>", "", strip_special_tokens_text(think_raw, tokenizer), flags=re.IGNORECASE).strip()
        return think_clean, "", True

    answer_clean = strip_response_wrapper(strip_special_tokens_text(raw, tokenizer))
    return "", answer_clean, False


def sanitize_assistant_for_history(text, tokenizer=None):
    """Strip any <think>...</think> trace or orphan pre-</think> CoT before saving to chat_history."""
    if not text:
        return ""
    _, answer, unclosed = split_thinking_output(text, prompt_prefilled_think=False, tokenizer=tokenizer)
    if unclosed:
        return ""
    return answer.strip()


def find_think_close_token_index(new_token_ids, tokenizer, think_close_id=None, raw_text=None):
    """
    Return the 0-based token index immediately AFTER the final </think> token (answer_start_tok_idx),
    or None if no </think> boundary occurred in new_token_ids.
    """
    if new_token_ids is None:
        return None
    ids_list = new_token_ids.tolist() if hasattr(new_token_ids, "tolist") else list(new_token_ids)
    if not ids_list:
        return None

    # Fast exact special-token ID path
    if think_close_id is not None:
        for i in range(len(ids_list) - 1, -1, -1):
            if int(ids_list[i]) == int(think_close_id):
                return i + 1

    # Fallback for multi-token </think> sequences
    full_raw = raw_text if raw_text is not None else tokenizer.decode(ids_list, skip_special_tokens=False)
    low_full = full_raw.lower()
    target_pos = low_full.rfind(THINK_CLOSE_TAG)
    if target_pos == -1:
        return None
    target_end = target_pos + len(THINK_CLOSE_TAG)

    for i in range(len(ids_list)):
        prefix = tokenizer.decode(ids_list[:i + 1], skip_special_tokens=False)
        if len(prefix) >= target_end and prefix.lower().rfind(THINK_CLOSE_TAG) >= target_pos:
            return i + 1
    return None


def select_telemetry_span_slices(
    decode_pre_steps,
    decode_post_steps,
    scores,
    raw_logits,
    answer_start_tok_idx=None,
    think_unclosed=False,
    had_think_block=False,
):
    """
    Select decode activation and entropy slices respecting </think> boundaries:
      - answer_only: </think> closed and post-</think> decode steps exist -> pool strictly over answer steps.
      - think_only_unclosed: thinking stayed open until max_new_tokens -> graceful fallback over available steps.
      - full_decode: standard non-thinking generation (identical to v5.3).
    """
    total_dec = len(decode_pre_steps)
    scores_list = list(scores) if scores is not None else None
    logits_list = list(raw_logits) if raw_logits is not None else None

    if answer_start_tok_idx is not None and not think_unclosed:
        ans_pre = decode_pre_steps[answer_start_tok_idx:]
        ans_post = decode_post_steps[answer_start_tok_idx:] if decode_post_steps else []
        if len(ans_pre) == 0 and total_dec > 0 and answer_start_tok_idx == total_dec:
            # Single-token answer right after </think>: use the decode step that predicted that answer token
            ans_pre = decode_pre_steps[answer_start_tok_idx - 1:]
            ans_post = decode_post_steps[answer_start_tok_idx - 1:] if decode_post_steps else []

        if len(ans_pre) > 0:
            think_dec = max(0, total_dec - len(ans_pre))
            ans_scores = scores_list[answer_start_tok_idx:] if (scores_list and answer_start_tok_idx < len(scores_list)) else scores_list
            ans_logits = logits_list[answer_start_tok_idx:] if (logits_list and answer_start_tok_idx < len(logits_list)) else logits_list
            return {
                "telemetry_span": "answer_only",
                "pre_slice": ans_pre,
                "post_slice": ans_post,
                "scores_slice": ans_scores,
                "logits_slice": ans_logits,
                "think_decode_steps": think_dec,
                "answer_decode_steps": len(ans_pre),
            }

    if think_unclosed or (had_think_block and answer_start_tok_idx is None):
        return {
            "telemetry_span": "think_only_unclosed",
            "pre_slice": decode_pre_steps,
            "post_slice": decode_post_steps,
            "scores_slice": scores_list,
            "logits_slice": logits_list,
            "think_decode_steps": total_dec,
            "answer_decode_steps": 0,
        }

    return {
        "telemetry_span": "full_decode",
        "pre_slice": decode_pre_steps,
        "post_slice": decode_post_steps,
        "scores_slice": scores_list,
        "logits_slice": logits_list,
        "think_decode_steps": 0,
        "answer_decode_steps": total_dec,
    }


class ThinkAwareStreamer:
    """
    Token-safe Wake streamer that hides 100% of <think>...</think> CoT tokens from stdout by default
    (stream_thinking=False), unwraps Granite <response> tags cleanly, and optionally streams live CoT
    when the operator enables /think stream on.
    """
    _PARTIAL_TAGS = ("<response>", "</response>")

    def __init__(
        self,
        tokenizer,
        prompt_prefilled_think=False,
        stream_thinking=False,
        think_close_id=None,
        show_indicator=True,
        out_stream=None,
    ):
        self.tokenizer = tokenizer
        self.prompt_prefilled_think = bool(prompt_prefilled_think)
        self.stream_thinking = bool(stream_thinking)
        self.think_close_id = think_close_id
        self.show_indicator = bool(show_indicator)
        self.out = out_stream if out_stream is not None else sys.stdout

        self._prompt_seen = False
        self.generated_ids = []
        self.state = "in_think" if self.prompt_prefilled_think else "detect"
        self._indicator_shown = False
        self._think_header_shown = False
        self._emitted_think_len = 0
        self._emitted_answer_len = 0

    def _write(self, text):
        if text:
            self.out.write(text)
            if hasattr(self.out, "flush"):
                self.out.flush()

    def _enter_think_ui(self):
        if self.stream_thinking:
            if not self._think_header_shown:
                self._think_header_shown = True
                self._write("\n[Thinking]\n")
        elif self.show_indicator and not self._indicator_shown:
            self._indicator_shown = True
            self._write("[thinking...] ")

    def _exit_think_ui(self):
        if self.stream_thinking:
            if self._think_header_shown:
                self._write("\n[/Thinking]\n")
        elif self._indicator_shown:
            if hasattr(self.out, "isatty") and self.out.isatty():
                self._write("\r" + (" " * 16) + "\r")
            else:
                self._write("\n")
            self._indicator_shown = False

    def _safe_prefix_len(self, text):
        """Hold back any trailing partial '<response>' or '</response>' prefix so tags never flicker."""
        if not text:
            return 0
        low = text.lower()
        hold = 0
        for tag in self._PARTIAL_TAGS:
            max_k = min(len(tag) - 1, len(low))
            for k in range(max_k, 0, -1):
                if low.endswith(tag[:k]):
                    hold = max(hold, k)
                    break
        return len(text) - hold

    def _emit_answer_delta(self, raw_answer, final=False):
        cleaned = re.sub(r"</?think>", "", strip_special_tokens_text(raw_answer, self.tokenizer), flags=re.IGNORECASE)
        cleaned = _RESPONSE_OPEN_RE.sub("", cleaned)
        cleaned = re.sub(r"</response>\s*$", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.lstrip()
        if not final:
            safe_len = self._safe_prefix_len(cleaned)
            while safe_len > 0 and cleaned[safe_len - 1] == "\ufffd":
                safe_len -= 1
        else:
            cleaned = cleaned.rstrip()
            safe_len = len(cleaned)
        if safe_len > self._emitted_answer_len:
            self._write(cleaned[self._emitted_answer_len:safe_len])
            self._emitted_answer_len = safe_len

    def put(self, value):
        if not self._prompt_seen:
            self._prompt_seen = True
            if hasattr(value, "ndim") and value.ndim >= 2 and value.shape[-1] > 1:
                return
            # Single-token prompt pass still arrives as the first put() call
            return

        if hasattr(value, "reshape"):
            toks = [int(x) for x in value.reshape(-1).tolist()]
        elif isinstance(value, (list, tuple)):
            toks = [int(x) for x in value]
        else:
            toks = [int(value)]
        if not toks:
            return
        self.generated_ids.extend(toks)

        raw_so_far = self.tokenizer.decode(self.generated_ids, skip_special_tokens=False)
        low_so_far = raw_so_far.lower()

        if self.state == "detect":
            stripped = low_so_far.lstrip()
            if stripped.startswith(THINK_OPEN_TAG):
                self.state = "in_think"
                self._enter_think_ui()
            elif THINK_CLOSE_TAG in low_so_far:
                self.state = "in_answer"
            elif stripped and not THINK_OPEN_TAG.startswith(stripped):
                self.state = "in_answer"
            else:
                return

        if self.state == "in_think":
            self._enter_think_ui()
            close_pos = low_so_far.rfind(THINK_CLOSE_TAG)
            if close_pos != -1:
                if self.stream_thinking:
                    think_text, _, _ = split_thinking_output(
                        raw_so_far[:close_pos + len(THINK_CLOSE_TAG)],
                        prompt_prefilled_think=self.prompt_prefilled_think,
                        tokenizer=self.tokenizer,
                    )
                    if len(think_text) > self._emitted_think_len:
                        self._write(think_text[self._emitted_think_len:])
                        self._emitted_think_len = len(think_text)
                self._exit_think_ui()
                self.state = "in_answer"
                after = raw_so_far[close_pos + len(THINK_CLOSE_TAG):]
                self._emit_answer_delta(after, final=False)
            elif self.stream_thinking:
                open_m = re.search(r"<think>", raw_so_far, flags=re.IGNORECASE)
                body = raw_so_far[open_m.end():] if open_m else raw_so_far
                body_clean = strip_special_tokens_text(body, self.tokenizer)
                # Hold back partial '</think>' prefix while streaming thinking
                safe_t = len(body_clean)
                low_b = body_clean.lower()
                for k in range(min(len(THINK_CLOSE_TAG) - 1, len(low_b)), 0, -1):
                    if low_b.endswith(THINK_CLOSE_TAG[:k]):
                        safe_t -= k
                        break
                while safe_t > 0 and body_clean[safe_t - 1] == "\ufffd":
                    safe_t -= 1
                if safe_t > self._emitted_think_len:
                    self._write(body_clean[self._emitted_think_len:safe_t])
                    self._emitted_think_len = safe_t
            return

        if self.state == "in_answer":
            close_pos = low_so_far.rfind(THINK_CLOSE_TAG)
            after = raw_so_far[close_pos + len(THINK_CLOSE_TAG):] if close_pos != -1 else raw_so_far
            self._emit_answer_delta(after, final=False)

    def end(self):
        raw_so_far = self.tokenizer.decode(self.generated_ids, skip_special_tokens=False) if self.generated_ids else ""
        low_so_far = raw_so_far.lower()

        if self.state == "detect":
            self._emit_answer_delta(raw_so_far, final=True)
            self._write("\n")
            return

        if self.state == "in_think":
            if self.stream_thinking:
                think_text, _, _ = split_thinking_output(
                    raw_so_far,
                    prompt_prefilled_think=self.prompt_prefilled_think,
                    tokenizer=self.tokenizer,
                )
                if len(think_text) > self._emitted_think_len:
                    self._write(think_text[self._emitted_think_len:])
                self._write("\n[/Thinking (unclosed — budget exhausted)]\n")
            else:
                if self._indicator_shown:
                    self._exit_think_ui()
                self._write("[Wake: thinking trace unclosed before </think> — raise /tokens or run /think off]\n")
            return

        close_pos = low_so_far.rfind(THINK_CLOSE_TAG)
        after = raw_so_far[close_pos + len(THINK_CLOSE_TAG):] if close_pos != -1 else raw_so_far
        self._emit_answer_delta(after, final=True)
        self._write("\n")


def get_text_config(config):
    """v5.6.7: Unwrap nested text_config / llm_config on multimodal ForConditionalGeneration checkpoints."""
    for attr in ("text_config", "llm_config", "language_config"):
        sub = getattr(config, attr, None)
        if sub is not None:
            return sub
    return config


def get_model_num_layers(text_cfg, layers_list=None):
    """v5.6.7: Read layer count across Llama/Qwen/GPT-2/MPT/Mamba/RWKV configs with module-list fallback."""
    for attr in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
        val = getattr(text_cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    if layers_list is not None:
        return len(layers_list)
    raise RuntimeError("Could not determine model layer count from config or decoder stack.")


def get_model_hidden_size(text_cfg):
    """v5.6.7: Read residual stream width across causal/VLM/SSM config naming conventions."""
    for attr in ("hidden_size", "d_model", "n_embd", "dim"):
        val = getattr(text_cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    raise RuntimeError("Could not determine hidden_size from model config.")


DECODER_LAYER_PATHS = (
    ("model", "language_model", "layers"),
    ("language_model", "model", "layers"),
    ("language_model", "layers"),
    ("model", "layers"),
    ("backbone", "layers"),
    ("model", "decoder", "layers"),
    ("transformer", "h"),
    ("transformer", "blocks"),
    ("transformer", "layers"),
    ("gpt_neox", "layers"),
    ("rwkv", "blocks"),
    ("layers",),
)


def resolve_decoder_layers(model):
    """
    v5.6.7 Universal Backbone Adapter:
    Locate the indexable decoder/SSM block stack across standard causal LMs, VLM wrappers
    (Qwen3.5, Gemma 3, Mistral 3), pure Mamba/SSM backbones, GPT-2/GPT-NeoX/Pythia, OPT, and RWKV.
    Returns: (layers_module_list, dot_path_str)
    """
    for path in DECODER_LAYER_PATHS:
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and hasattr(cur, "__getitem__") and len(cur) > 0:
            return cur, ".".join(path)
    checked = ", ".join(".".join(p) for p in DECODER_LAYER_PATHS)
    raise RuntimeError(
        f"Unsupported model backbone ({type(model).__name__}): could not locate decoder layers "
        f"(checked: {checked})."
    )


def _from_pretrained_with_dtype(model_cls, source, load_dtype, **extra_kw):
    try:
        return model_cls.from_pretrained(source, dtype=load_dtype, **extra_kw)
    except TypeError:
        return model_cls.from_pretrained(source, torch_dtype=load_dtype, **extra_kw)


def load_causal_or_vlm_model(source, load_dtype, gguf_file=None, trust_remote_code=False):
    """
    v5.6.7 Universal Model Loader:
    Tries AutoModelForCausalLM first; on VLM-wrapped checkpoints (e.g., Qwen3_5ForConditionalGeneration,
    Gemma3ForConditionalGeneration, Mistral3ForConditionalGeneration), falls back cleanly to the
    checkpoint's native architecture class or AutoModelForImageTextToText.
    """
    extra_kw = {}
    if gguf_file:
        extra_kw["gguf_file"] = gguf_file
    if trust_remote_code:
        extra_kw["trust_remote_code"] = True

    try:
        return _from_pretrained_with_dtype(AutoModelForCausalLM, source, load_dtype, **extra_kw)
    except (ValueError, KeyError) as causal_err:
        if gguf_file:
            raise
        cfg_kw = {"trust_remote_code": True} if trust_remote_code else {}
        try:
            cfg = AutoConfig.from_pretrained(source, **cfg_kw)
        except Exception:
            raise causal_err

        candidates = []
        for arch_name in (getattr(cfg, "architectures", None) or []):
            cls = getattr(_transformers, str(arch_name), None)
            if cls is not None and hasattr(cls, "from_pretrained") and cls not in candidates:
                candidates.append(cls)
        for auto_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
            cls = getattr(_transformers, auto_name, None)
            if cls is not None and hasattr(cls, "from_pretrained") and cls not in candidates:
                candidates.append(cls)

        last_err = causal_err
        for cls in candidates:
            try:
                print(f"  [Backbone Adapter] AutoModelForCausalLM unsupported -> loading via {cls.__name__}...")
                return _from_pretrained_with_dtype(cls, source, load_dtype, **extra_kw)
            except Exception as exc:
                last_err = exc
        raise last_err


def select_sensor_layer(config, num_layers):
    """
    v5.6.7 Hybrid-Attention Sensor Snap:
      - Default depth is int(num_layers * 2 / 3) (1-based hidden_states index; hook_block_idx = sensor - 1).
      - On sparse-global hybrid models (e.g., gemma3_text 5:1 sliding/full attention or Qwen 3.5 3:1
        Gated DeltaNet linear_attention/full_attention where full_attention layers are <= 1/3 of total
        layers), snaps to the nearest full_attention block within +/-4 layers so Post-Hoc and Gen-Time
        telemetry read global attention context instead of a local sliding or linear recurrence layer.
      - Uniform-attention models, pure SSMs, and 1:1 alternating models (Gemma 2 2B) keep exact int(num_layers * 2 / 3).
    Returns: (sensor_layer_1based, hook_block_idx_0based, note_str)
    """
    base_layer = max(1, int(num_layers * 2 / 3))
    base_idx = base_layer - 1

    layer_types = getattr(config, "layer_types", None)
    if not layer_types:
        pat = getattr(config, "sliding_window_pattern", None)
        if isinstance(pat, int) and pat >= 3:
            layer_types = [
                "sliding_attention" if ((i + 1) % pat) else "full_attention"
                for i in range(num_layers)
            ]
        else:
            fai = getattr(config, "full_attention_interval", None)
            if isinstance(fai, int) and fai >= 3:
                layer_types = [
                    "linear_attention" if ((i + 1) % fai) else "full_attention"
                    for i in range(num_layers)
                ]

    if isinstance(layer_types, (list, tuple)) and len(layer_types) == num_layers:
        full_idxs = [i for i, lt in enumerate(layer_types) if "full" in str(lt).lower()]
        local_idxs = [
            i for i, lt in enumerate(layer_types)
            if ("sliding" in str(lt).lower()) or ("linear" in str(lt).lower())
        ]
        # Only snap when hybrid AND full_attention layers are sparse (Gemma 3 5:1, Qwen 3.5 3:1; not Gemma 2 1:1)
        if full_idxs and local_idxs and (len(full_idxs) * 3 <= num_layers):
            if base_idx not in full_idxs:
                candidates = [i for i in full_idxs if abs(i - base_idx) <= 4]
                if candidates:
                    best_idx = min(candidates, key=lambda i: (abs(i - base_idx), -i))
                    src_kind = str(layer_types[base_idx])
                    return (
                        best_idx + 1,
                        best_idx,
                        f"global-snap from L{base_layer} ({src_kind}->full_attention)",
                    )
            else:
                return base_layer, base_idx, "default ~2/3 (full_attention)"

    return base_layer, base_idx, "default ~2/3"


class OneirosRuntime:
    """Unified multi-model PyTorch runtime (HF Hub + VLM-wrapped + SSM + local GGUF via transformers)."""
    def __init__(self, model_arg="qwen", dtype_name="auto", enable_thinking=False, num_threads=None, device_name="auto", trust_remote_code=False):
        if num_threads is not None and num_threads > 0:
            torch.set_num_threads(int(num_threads))
        self.cpu_threads = torch.get_num_threads()
        self.device, self.device_reason = resolve_device(device_name)
        self.trust_remote_code = bool(trust_remote_code)

        self.spec = resolve_model_spec(model_arg)
        self.enable_thinking = enable_thinking
        self.model_source = self.spec["source"]

        load_dir, gguf_file = detect_local_gguf(self.model_source)
        self.gguf_filename = gguf_file
        self.load_dtype, self.dtype_reason = resolve_dtype(
            dtype_name, is_gguf=bool(gguf_file), device=self.device
        )

        tok_kw = {"trust_remote_code": True} if self.trust_remote_code else {}
        t_load_start = time.perf_counter()
        if gguf_file:
            print(f"Found local GGUF: {gguf_file}")
            print(
                f"Loading via transformers into PyTorch ({self.load_dtype} | {self.dtype_reason} | "
                f"Device={self.device_reason} | CPU threads={self.cpu_threads})..."
            )
            self.tokenizer = AutoTokenizer.from_pretrained(load_dir, gguf_file=gguf_file, **tok_kw)
            self.model = load_causal_or_vlm_model(
                load_dir, self.load_dtype, gguf_file=gguf_file, trust_remote_code=self.trust_remote_code
            )
            self.model_label = gguf_file
        else:
            print(
                f"Loading model: {self.model_source} ({self.load_dtype} | {self.dtype_reason} | "
                f"Device={self.device_reason} | CPU threads={self.cpu_threads})..."
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_source, **tok_kw)
            self.model = load_causal_or_vlm_model(
                self.model_source, self.load_dtype, gguf_file=None, trust_remote_code=self.trust_remote_code
            )
            self.model_label = self.model_source

        if self.device.type != "cpu":
            self.model = self.model.to(self.device)
        self.load_seconds = time.perf_counter() - t_load_start

        self.model.eval()
        self.text_config = get_text_config(self.model.config)
        self.decoder_layers, self.layers_path = resolve_decoder_layers(self.model)
        self.model_type = str(
            getattr(self.text_config, "model_type", getattr(self.model.config, "model_type", "unknown"))
        )
        self.is_gemma = ("gemma" in self.model_type.lower()) or ("gemma" in self.model_label.lower())

        # v5.4 Universal Thinking Detection
        self.thinking_caps = detect_thinking_capabilities(
            self.tokenizer, model_label=self.model_label, model_type=self.model_type
        )
        self.thinking_mode = self.thinking_caps["thinking_mode"]
        self.thinking_kwarg = self.thinking_caps["thinking_kwarg"]
        self.is_thinking_model = self.thinking_caps["is_thinking_model"]
        self.rem_think_enabled = bool(self.is_thinking_model)
        self.rem_think_stream_on = False
        self.think_open_id = self.thinking_caps["think_open_id"]
        self.think_close_id = self.thinking_caps["think_close_id"]
        self.last_prompt_prefilled_think = False

        profile_key = select_profile_key(
            is_gemma=self.is_gemma,
            is_thinking_model=self.is_thinking_model,
            profile_hint=self.spec["profile_hint"],
        )
        self.profile = copy.deepcopy(MODEL_PROFILES.get(profile_key, MODEL_PROFILES["qwen"]))
        self.assistant_name = "Gemma" if self.is_gemma else self.spec["assistant_hint"]
        if getattr(self, "assistant_name", "Assistant") == "Assistant":
            _lbl_fb = self.spec.get("display_label", "") if isinstance(getattr(self, "spec", None), dict) else ""
            self.assistant_name = infer_assistant_display_name(_lbl_fb, getattr(self, "model_type", ""))

        # Isolated per-model v5.4 persistence paths
        self.memory_file = self.spec["memory_file"]
        self.dev_log_file = self.spec["dev_log_file"]
        self.rem_log_file = self.spec["rem_log_file"]

        # Auto-scale target layer to ~2/3 depth via Universal Backbone Adapter
        self.num_layers = get_model_num_layers(self.text_config, self.decoder_layers)
        self.hidden_size = get_model_hidden_size(self.text_config)
        self.sensor_layer, self.hook_block_idx, self.sensor_layer_note = select_sensor_layer(
            self.text_config, self.num_layers
        )
        self.actual_dtype = str(next(self.model.parameters()).dtype)
        self.posthoc_call_count = 0
        self._posthoc_vec_cache = {}  # v5.3 P3: RAM vector cache for O(1) Gatekeeper comparisons

        # Collect EOS stop IDs (catches both <eos> and <end_of_turn> on Gemma 2)
        eos_ids = []
        raw_eos = self.tokenizer.eos_token_id
        if isinstance(raw_eos, list):
            eos_ids.extend(int(x) for x in raw_eos if x is not None)
        elif raw_eos is not None:
            eos_ids.append(int(raw_eos))
        for stop_tok in ("<end_of_turn>", "<|im_end|>"):
            tid = self.tokenizer.convert_tokens_to_ids(stop_tok)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id and tid not in eos_ids:
                eos_ids.append(tid)
        self.eos_ids = eos_ids
        self.eos_arg = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)
        self.pad_token_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else (eos_ids[0] if eos_ids else None)
        )

        # Clear default generation_config sampling values so deterministic calls stay warning-free
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
            self.model.generation_config.max_length = None

        print(
            f"Loaded {self.model_type} ({self.assistant_name}) in {self.load_seconds:.2f}s | "
            f"{self.num_layers} layers ({self.layers_path}) | Hidden dim: {self.hidden_size} | "
            f"dtype: {self.actual_dtype} | Device: {self.device_reason}"
        )
        think_tag = (
            f"{self.thinking_mode}({self.thinking_kwarg})"
            if self.thinking_kwarg else self.thinking_mode
        )
        print(
            f"Auto-selected sensor/hook depth: Layer {self.sensor_layer} "
            f"(block index {self.hook_block_idx}, {self.sensor_layer_note}) | Hook Mode: Gen-Only (Mode C, Step-0 guarded) | "
            f"Profile: {self.profile['name']} | Thinking: {think_tag} | EOS IDs: {self.eos_ids}"
        )

        t_cal_start = time.perf_counter()
        print(f"Calibrating generation-time baseline ({CALIBRATION_VERSION})...")
        self.gen_baseline_hum = self._calibrate_gen_time_baseline()

        print(f"Calibrating post-hoc baseline for Gatekeeper text checks ({POSTHOC_CALIBRATION_VERSION})...")
        self.posthoc_baseline_hum = torch.stack(
            [self.inspect_text_posthoc(t)[0] for t in POSTHOC_CALIBRATION_TEXTS]
        ).mean(dim=0)
        self._auto_calibrate_profile_thresholds()
        self.calibration_seconds = time.perf_counter() - t_cal_start
        self.posthoc_call_count = 0  # Reset counter after startup calibration
        print(f"Startup calibration complete in {self.calibration_seconds:.2f}s.")

    def should_think_for_phase(self, phase_name, wake_think_override=None):
        """
        v5.4 Per-Phase Thinking Router:
          - calibration, controller, nrem, rem_synthesis -> ALWAYS False
          - rem_tick -> True for thinking models, False for standard models
          - wake     -> User toggle (--think / /think on|off) for thinking models, False for standard models
        """
        if str(phase_name).strip().lower() == "rem_tick":
            return bool(self.is_thinking_model and getattr(self, "rem_think_enabled", True))
        phase = (phase_name or "").strip().lower()
        if phase in ("calibration", "controller", "nrem", "rem_synthesis"):
            return False
        if not self.is_thinking_model:
            return False
        if phase == "rem_tick":
            return True
        if phase == "wake":
            if wake_think_override is not None:
                return bool(wake_think_override)
            return bool(self.enable_thinking)
        return False

    def format_chat_prompt(self, system_prompt, history_messages, latest_user_content, allow_thinking=None):
        """
        Unified chat template adapter with v5.4 Dual-Mode Thinking Control:
          - Gemma 2: folds system instructions into first user turn with strict role alternation.
          - template_toggle (Qwen3 / Granite 3.3): passes enable_thinking= or thinking= kwarg per call.
          - forced_prefill (DeepSeek-R1 / QwQ / Qwen3-Thinking-2507): appends </think>\n\n when
            allow_thinking=False so CoT is skipped cleanly from decode token 1.
        """
        # v5.4.1: DeepSeek-R1-Distill ignores raw system roles; fold into first user turn
        _ds_tag = ' '.join(str(getattr(self, k, '')) for k in ('model_label', 'display_label', 'model_source', 'model_id', 'slug')).lower()
        if (not self.is_gemma) and system_prompt and any(k in _ds_tag for k in ('deepseek-r1', 'deepseek_r1', 'r1-distill', 'r1_distill')):
            _folded = prepare_gemma_messages(system_prompt, history_messages, latest_user_content)
            system_prompt = ''
            history_messages = _folded[:-1]
            latest_user_content = _folded[-1]['content']
        eff_think = (
            bool(allow_thinking) if allow_thinking is not None else bool(self.enable_thinking)
        )
        if not self.is_thinking_model:
            eff_think = False

        if self.is_gemma:
            self.last_prompt_prefilled_think = False
            messages = prepare_gemma_messages(system_prompt, history_messages, latest_user_content)
            if getattr(self.tokenizer, "chat_template", None):
                try:
                    return self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    pass
            return render_gemma_fallback(messages)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(dict(m) for m in history_messages)
        messages.append({"role": "user", "content": latest_user_content})

        formatted = None
        if getattr(self.tokenizer, "chat_template", None):
            if self.thinking_mode == "template_toggle" and self.thinking_kwarg:
                try:
                    formatted = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        **{self.thinking_kwarg: eff_think},
                    )
                except TypeError:
                    formatted = None
            if formatted is None:
                try:
                    formatted = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=eff_think,
                    )
                except TypeError:
                    formatted = self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
        else:
            parts = [f"{m['role'].upper()}: {m['content']}" for m in messages]
            parts.append("ASSISTANT:")
            formatted = "\n\n".join(parts)

        # Dual-mode suppression for forced_prefill (or any template that left an open <think> when False)
        if not eff_think:
            if prompt_has_open_think(formatted):
                if formatted.endswith("\n"):
                    formatted = formatted + "</think>\n\n"
                else:
                    formatted = formatted + "\n</think>\n\n"
            elif self.thinking_mode == "forced_prefill":
                formatted = formatted + "<think>\n</think>\n\n"
            self.last_prompt_prefilled_think = False
        else:
            self.last_prompt_prefilled_think = prompt_has_open_think(formatted)

        return formatted

    def tokenize_prompt(self, formatted_text):
        """Tokenize without prepending a duplicate BOS token and route tensors onto active device."""
        add_special = not (
            self.tokenizer.bos_token and formatted_text.startswith(self.tokenizer.bos_token)
        )
        inputs = self.tokenizer(formatted_text, return_tensors="pt", add_special_tokens=add_special)
        dev = getattr(self, "device", None)
        if dev is not None and dev.type != "cpu":
            inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        return inputs

    def _extract_sensor_hidden(self, inputs):
        """
        v5.6.7: Read-only 1-shot forward hook on decoder_layers[hook_block_idx] returning
        (mid_tokens [seq, hidden] CPU float32, next_logits [vocab] CPU float32).
        Avoids allocating all layers via output_hidden_states=True and works seamlessly on VLM wrappers.
        """
        captured = {}
        layer = self.decoder_layers[self.hook_block_idx]

        def _cap_hook(_mod, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured["h"] = h[0].detach().float().cpu()
            return None

        handle = layer.register_forward_hook(_cap_hook)
        try:
            with torch.no_grad():
                outputs = self.model(**inputs)
        finally:
            handle.remove()

        next_logits = outputs.logits[0, -1, :].detach().float().cpu()
        mid_tokens = captured.get("h")
        if mid_tokens is None:
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
            mid_tokens = outputs.hidden_states[self.sensor_layer][0].detach().float().cpu()
            next_logits = outputs.logits[0, -1, :].detach().float().cpu()
        return mid_tokens, next_logits

    def inspect_text_posthoc(self, text):
        """
        POST-GENERATION REPRESENTATION TELEMETRY (separate forward pass, steering OFF).
        Used ONLY for static Gatekeeper summary similarity checks, --calibrate, and optional /posthoc.
        NEVER used as primary Wake/REM telemetry or as a silent fallback.
        """
        self.posthoc_call_count += 1
        clean = (text or "").strip() or "."
        inputs = self.tokenizer(clean, return_tensors="pt")
        dev = getattr(self, "device", None)
        if dev is not None and dev.type != "cpu":
            inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}

        mid_tokens, next_logits = self._extract_sensor_hidden(inputs)
        log_probs = F.log_softmax(next_logits, dim=-1)
        probs = log_probs.exp()
        entropy = max(0.0, -(probs * log_probs).sum().item())

        pooled = mid_tokens[1:].mean(dim=0) if mid_tokens.shape[0] > 1 else mid_tokens.mean(dim=0)
        return pooled.detach().cpu(), entropy

    def get_cached_posthoc_centered_vec(self, text):
        """
        v5.3 P3: Return centered post-hoc vector from RAM cache (0 forward passes on cache hit),
        computing via inspect_text_posthoc only on first encounter.
        """
        key = " ".join((text or "").split()).strip()
        if not key:
            return None
        cached = self._posthoc_vec_cache.get(key)
        if cached is not None:
            return cached
        raw_vec = self.inspect_text_posthoc(key)[0]
        centered = (raw_vec - self.posthoc_baseline_hum).detach().clone()
        self._posthoc_vec_cache[key] = centered
        return centered

    def generate_with_capture(
        self, gen_inputs, steering_vec=None, alpha=0.0, max_new_tokens=400,
        do_sample=True, temperature=0.55, top_p=0.9, repetition_penalty=1.12,
        streamer=None, inject_hook_exception=False, prompt_prefilled_think=None, enable_loop_stopper=False
    ):
        """
        Core Wake/REM generation helper with strictly separated read-only observation hooks,
        Mode C Gen-Only steering (Step-0 guarded), dual EOS handling, and fast generation-time entropy.
        """
        dev = getattr(self, "device", None)
        if dev is not None and dev.type != "cpu":
            gen_inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in gen_inputs.items()}
        steering_active = (steering_vec is not None and alpha > 0.0)
        recorder = GenerationTelemetryRecorder(capture_post=steering_active)
        layer = self.decoder_layers[self.hook_block_idx]
        handles = []

        try:
            # 1. Pre-steering read-only observational hook (ALWAYS active)
            handles.append(layer.register_forward_hook(recorder.make_pre_hook()))

            # 2. Mode C Gen-Only steering hook (ONLY when steering is ON)
            if steering_active:
                handles.append(layer.register_forward_hook(make_steering_hook(steering_vec, alpha)))
                # 3. Post-steering read-only observational hook (ONLY when steering is ON)
                handles.append(layer.register_forward_hook(recorder.make_post_hook()))

            if inject_hook_exception:
                def crash_hook(module, inputs, output):
                    raise RuntimeError("Simulated hook failure for regression test")
                handles.append(layer.register_forward_hook(crash_hook))

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "use_cache": True,
                "eos_token_id": self.eos_arg,
                "pad_token_id": self.pad_token_id,
                "return_dict_in_generate": True,
                "output_scores": True,
                "output_logits": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                gen_kwargs["repetition_penalty"] = repetition_penalty
            else:
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None
            if streamer is not None:
                gen_kwargs["streamer"] = streamer
            loop_stopper = (
                IntraTickLoopStopper(gen_inputs["input_ids"].shape[1])
                if enable_loop_stopper else None
            )
            if loop_stopper is not None:
                gen_kwargs["stopping_criteria"] = StoppingCriteriaList([loop_stopper])

            with torch.no_grad():
                try:
                    gen_out = self.model.generate(**gen_inputs, **gen_kwargs)
                except (TypeError, ValueError) as exc:
                    if "output_logits" in str(exc):
                        gen_kwargs.pop("output_logits", None)
                        gen_out = self.model.generate(**gen_inputs, **gen_kwargs)
                    else:
                        raise
        finally:
            for h in handles:
                h.remove()

        prompt_len = gen_inputs["input_ids"].shape[1]
        new_token_ids = gen_out.sequences[0][prompt_len:].detach().cpu()
        prefilled_think = (
            bool(prompt_prefilled_think)
            if prompt_prefilled_think is not None
            else bool(self.last_prompt_prefilled_think)
        )

        # v5.4 Token-Safe Decode: preserve special tokens until AFTER <think>/</think> split
        raw_decoded = self.tokenizer.decode(new_token_ids, skip_special_tokens=False)
        think_text, answer_text, think_unclosed = split_thinking_output(
            raw_decoded, prompt_prefilled_think=prefilled_think, tokenizer=self.tokenizer
        )
        answer_start_tok_idx = find_think_close_token_index(
            new_token_ids, self.tokenizer, think_close_id=self.think_close_id, raw_text=raw_decoded
        )
        had_think_block = (
            prefilled_think
            or bool(think_text)
            or (THINK_OPEN_TAG in raw_decoded.lower())
            or (THINK_CLOSE_TAG in raw_decoded.lower())
        )
        reply_text = answer_text if (had_think_block or self.is_thinking_model) else self.tokenizer.decode(
            new_token_ids, skip_special_tokens=True
        ).strip()

        scores = getattr(gen_out, "scores", None)
        raw_logits = getattr(gen_out, "logits", None)

        span_info = select_telemetry_span_slices(
            decode_pre_steps=recorder.decode_pre_steps,
            decode_post_steps=recorder.decode_post_steps,
            scores=scores,
            raw_logits=raw_logits,
            answer_start_tok_idx=answer_start_tok_idx,
            think_unclosed=think_unclosed,
            had_think_block=had_think_block,
        )

        sampling_ent, sampling_ent_steps = compute_step_entropies(span_info["scores_slice"])
        raw_logit_ent, raw_logit_ent_steps = compute_step_entropies(span_info["logits_slice"])

        capture_error = recorder.error
        vec_pre_raw = None
        vec_post_raw = None
        pre_slice = span_info["pre_slice"]
        post_slice = span_info["post_slice"]

        decode_token_norm_mean = None
        if capture_error is not None:
            capture_status = "error"
        elif len(pre_slice) == 0:
            capture_status = "no_decode_steps"
            capture_error = "Reply had <= 1 generated token; zero decode (seq_len==1) steps captured."
        else:
            vec_pre_raw = torch.stack(pre_slice).mean(dim=0)
            decode_token_norm_mean = torch.stack([t.norm() for t in pre_slice]).mean().item()
            if steering_active:
                if len(post_slice) == len(pre_slice):
                    vec_post_raw = torch.stack(post_slice).mean(dim=0)
                    capture_status = "ok"
                else:
                    capture_status = "partial_post_capture_mismatch"
                    capture_error = (
                        f"pre steps ({len(pre_slice)}) != "
                        f"post steps ({len(post_slice)})"
                    )
            else:
                capture_status = "ok"

        return {
            "reply_text": reply_text,
            "think_text": think_text,
            "answer_text": answer_text,
            "think_unclosed": think_unclosed,
            "telemetry_span": span_info["telemetry_span"],
            "think_decode_steps": span_info["think_decode_steps"],
            "answer_decode_steps": span_info["answer_decode_steps"],
            "new_token_ids": new_token_ids,
            "gen_token_count": int(new_token_ids.shape[0]),
            "capture_status": capture_status,
            "capture_error": capture_error,
            "steering_active": steering_active,
            "post_steering_available": (vec_post_raw is not None),
            "prefill_calls": recorder.prefill_calls,
            "decode_steps_captured": len(recorder.decode_pre_steps),
            "forward_pass_count": recorder.forward_pass_count,
            "prefill_last_pos": recorder.prefill_last_pos,
            "vec_pre_raw": vec_pre_raw,
            "vec_post_raw": vec_post_raw,
            "decode_token_norm_mean": decode_token_norm_mean,
            "sampling_entropy": sampling_ent,
            "sampling_entropy_steps": sampling_ent_steps,
            "raw_logit_entropy": raw_logit_ent,
            "raw_logit_entropy_steps": raw_logit_ent_steps,
            "intra_tick_loop": bool(loop_stopper and loop_stopper.triggered),
            "intra_tick_loop_detail": (
                f"intra-tick loop aborted (period={loop_stopper.loop_period} tok x {loop_stopper.loop_repeats})"
                if (loop_stopper and loop_stopper.triggered) else ""
            ),
        }

    def _calibrate_gen_time_baseline(self):
        """
        Calibrate gen_baseline_hum using the EXACT same generation-time decode capture
        and mean-pooling pipeline used for live Wake/REM telemetry (steering OFF, deterministic).
        """
        pooled_vecs = []
        tok_norms = []
        for prompt in CALIBRATION_PROMPTS:
            formatted = self.format_chat_prompt(
                "You are a concise, neutral assistant.",
                [],
                prompt,
                allow_thinking=self.should_think_for_phase("calibration"),
            )
            gen_inputs = self.tokenize_prompt(formatted)
            result = self.generate_with_capture(
                gen_inputs=gen_inputs,
                steering_vec=None,
                alpha=0.0,
                max_new_tokens=CALIBRATION_MAX_NEW_TOKENS,
                do_sample=False,
                prompt_prefilled_think=self.last_prompt_prefilled_think,
            )
            if result["vec_pre_raw"] is not None:
                pooled_vecs.append(result["vec_pre_raw"])
            if result.get("decode_token_norm_mean") is not None:
                tok_norms.append(result["decode_token_norm_mean"])

        if not pooled_vecs:
            raise RuntimeError("Failed to calibrate generation-time baseline_hum (no decode steps captured).")
        self._cal_gen_raw_vecs = pooled_vecs
        self._cal_gen_tok_norms = tok_norms
        return torch.stack(pooled_vecs).mean(dim=0)

    def _auto_calibrate_profile_thresholds(self):
        """
        v5.5 Startup Auto-Calibration:
          1. Post-Hoc probe (<0.2s): checks repeat-vs-shift separation at sensor_layer and adjusts
             gatekeeper_dup_threshold only if the static threshold sits too close to or above near-repeat.
          2. Gen-Time probe (2 short paraphrases reusing CALIBRATION_PROMPTS[0..1] vectors): measures
             live near-repeat tightness and auto-lifts wake_extreme_sim_threshold / rem_extreme_sim_threshold
             so tight 3B-4B models (SmolLM3, Qwen3-4B, Gemma-3-4B) do not false-halt on fresh prose.
          3. Large non-thinking instruct floor (>= 32 layers): protects sharp fluent prose (ent 0.18-0.45).
        """
        self.posthoc_collapsed = False
        self.steering_leverage_pct = None
        adjustments = []
        metrics = {
            "posthoc_near_rep": None,
            "posthoc_shift": None,
            "posthoc_gap": None,
            "posthoc_collapsed": False,
            "gen_near_rep": None,
            "gen_shift": None,
            "gen_gap": None,
            "gen_leverage_pct": None,
            "adjustments": adjustments,
        }

        # --- 1. Post-Hoc Gatekeeper Geometry Probe ---
        try:
            ph_src = self.inspect_text_posthoc("The storm rages outside the lighthouse.")[0] - self.posthoc_baseline_hum
            ph_rep = self.inspect_text_posthoc("The storm rages outside the lighthouse, relentless and loud.")[0] - self.posthoc_baseline_hum
            ph_shf = self.inspect_text_posthoc("How do you bake a sourdough loaf from scratch?")[0] - self.posthoc_baseline_hum
            ph_sim_rep = cosine_sim(ph_src, ph_rep)
            ph_sim_shf = cosine_sim(ph_src, ph_shf)
            if ph_sim_rep is not None and ph_sim_shf is not None:
                ph_gap = ph_sim_rep - ph_sim_shf
                metrics["posthoc_near_rep"] = round(ph_sim_rep, 4)
                metrics["posthoc_shift"] = round(ph_sim_shf, 4)
                metrics["posthoc_gap"] = round(ph_gap, 4)

                if ph_gap < POSTHOC_ANISOTROPY_GAP_FLOOR:
                    self.posthoc_collapsed = True
                    metrics["posthoc_collapsed"] = True
                    adjustments.append(f"posthoc_anisotropy_guard=ON(gap={ph_gap:.2f})")

                cur_gk = float(self.profile["gatekeeper_dup_threshold"])
                if (not self.posthoc_collapsed) and cur_gk > (ph_sim_rep - 0.06) and ph_gap >= 0.12:
                    new_gk = round(max(0.45, min(0.85, ph_sim_shf + 0.70 * ph_gap)), 2)
                    if new_gk != cur_gk:
                        self.profile["gatekeeper_dup_threshold"] = new_gk
                        adjustments.append(f"gk_dup {cur_gk:.2f}->{new_gk:.2f}")
        except Exception as exc:
            metrics["posthoc_error"] = str(exc)

        # --- 2. Gen-Time Lock-Ceiling Probe (2 paraphrases + free shift baseline) ---
        try:
            raw_cal_vecs = getattr(self, "_cal_gen_raw_vecs", None) or []
            centered_cal = [v - self.gen_baseline_hum for v in raw_cal_vecs if v is not None]
            raw_tok_norms = getattr(self, "_cal_gen_tok_norms", None) or []
            if raw_cal_vecs and centered_cal:
                mean_tok_norm = (
                    (sum(raw_tok_norms) / len(raw_tok_norms))
                    if raw_tok_norms
                    else (sum(v.norm().item() for v in raw_cal_vecs) / len(raw_cal_vecs))
                )
                mean_cen_norm = sum(v.norm().item() for v in centered_cal) / len(centered_cal)
                if mean_tok_norm > 1e-6:
                    lev_ratio = mean_cen_norm / mean_tok_norm
                    self.steering_leverage_pct = round(lev_ratio * 100.0, 1)
                    metrics["gen_leverage_pct"] = self.steering_leverage_pct
                    if lev_ratio < 0.12 and float(self.profile.get("rem_high_alpha_warning", 1.20)) < 2.50:
                        old_warn = float(self.profile["rem_high_alpha_warning"])
                        self.profile["rem_high_alpha_warning"] = 2.50
                        adjustments.append(
                            f"rem_warn {old_warn:.2f}->2.50(low_lev={self.steering_leverage_pct:.1f}%)"
                        )

            # Free topic-shift baseline: mean off-diagonal cosine among the 8 distinct neutral prompts
            if len(centered_cal) >= 2:
                shift_sims = []
                for i in range(len(centered_cal)):
                    for j in range(i + 1, len(centered_cal)):
                        s = cosine_sim(centered_cal[i], centered_cal[j])
                        if s is not None:
                            shift_sims.append(s)
                if shift_sims:
                    metrics["gen_shift"] = round(sum(shift_sims) / len(shift_sims), 4)

            paraphrase_probes = [
                (0, "Write one brief neutral sentence about a Tuesday meeting in the conference room."),
                (1, "Write one brief neutral sentence about the boiling point of water at sea level."),
            ]
            rep_sims = []
            for base_idx, p_text in paraphrase_probes:
                if base_idx < len(centered_cal):
                    fmt = self.format_chat_prompt(
                        "You are a concise, neutral assistant.",
                        [],
                        p_text,
                        allow_thinking=self.should_think_for_phase("calibration"),
                    )
                    cap = self.generate_with_capture(
                        gen_inputs=self.tokenize_prompt(fmt),
                        steering_vec=None,
                        alpha=0.0,
                        max_new_tokens=CALIBRATION_MAX_NEW_TOKENS,
                        do_sample=False,
                        prompt_prefilled_think=self.last_prompt_prefilled_think,
                    )
                    if cap["vec_pre_raw"] is not None:
                        p_centered = cap["vec_pre_raw"] - self.gen_baseline_hum
                        s_rep = cosine_sim(centered_cal[base_idx], p_centered)
                        if s_rep is not None:
                            rep_sims.append(s_rep)

            if rep_sims:
                gen_near_rep = max(rep_sims)
                metrics["gen_near_rep"] = round(gen_near_rep, 4)
                if metrics["gen_shift"] is not None:
                    metrics["gen_gap"] = round(gen_near_rep - metrics["gen_shift"], 4)

                base_w_lock = float(self.profile["wake_extreme_sim_threshold"])
                base_r_lock = float(self.profile["rem_extreme_sim_threshold"])
                auto_w_lock = round(min(0.98, max(base_w_lock, gen_near_rep + 0.02)), 2)
                rem_margin = 0.04 if gen_near_rep >= 0.93 else 0.02
                auto_r_lock = round(min(0.99, max(base_r_lock, gen_near_rep + rem_margin)), 2)

                if auto_w_lock > base_w_lock:
                    self.profile["wake_extreme_sim_threshold"] = auto_w_lock
                    adjustments.append(f"wake_lock {base_w_lock:.2f}->{auto_w_lock:.2f}")
                if auto_r_lock > base_r_lock:
                    self.profile["rem_extreme_sim_threshold"] = auto_r_lock
                    adjustments.append(f"rem_lock {base_r_lock:.2f}->{auto_r_lock:.2f}")
        except Exception as exc:
            metrics["gen_error"] = str(exc)

        # --- 3. Sharp 3B-4B+ Non-Thinking Instruct Entropy Protection ---
        if (not self.is_thinking_model) and (self.num_layers >= 28 or getattr(self, "hidden_size", 0) >= 2560):
            cur_we = float(self.profile["wake_collapse_ent_threshold"])
            if cur_we > 0.14:
                self.profile["wake_collapse_ent_threshold"] = 0.14
                adjustments.append(f"wake_ent {cur_we:.2f}->0.14")
            cur_wce = float(self.profile["wake_compound_ent_threshold"])
            if cur_wce > 0.35:
                self.profile["wake_compound_ent_threshold"] = 0.28
                adjustments.append(f"wake_comp_ent {cur_wce:.2f}->0.28")
            cur_re = float(self.profile["rem_low_ent_threshold"])
            if cur_re > 0.35:
                self.profile["rem_low_ent_threshold"] = 0.30
                adjustments.append(f"rem_ent {cur_re:.2f}->0.30")

        self.autocal_metrics = metrics
        adj_str = ", ".join(adjustments) if adjustments else "profile defaults optimal (no overrides)"
        lev_str = f"{metrics['gen_leverage_pct']:.1f}%" if metrics.get("gen_leverage_pct") is not None else "N/A"
        print(
            f"  [Auto-Cal v5.6.7] Post-Hoc rep/shift={fmt_opt(metrics['posthoc_near_rep'])}/{fmt_opt(metrics['posthoc_shift'])} | "
            f"Gen-Time rep/shift={fmt_opt(metrics['gen_near_rep'])}/{fmt_opt(metrics['gen_shift'])} | "
            f"Leverage={lev_str} | Tuning: {adj_str}"
        )


# =========================================================================
# 3. PERSISTENT MEMORY, DEVLOG, REMLOG, READ-ONLY /show SNAPSHOTS & HELPERS
# =========================================================================
# --- v5.6 Personal Notepad, Archive Index & Lexical Overlap Helpers ---
NOTEPAD_MAX_TOKENS = 500
NOTEPAD_MAX_CHARS = 2400
MAX_SELF_REFLECTIONS_IN_PROMPT = 4
NOTEPAD_ARCHIVE_INDEX_DISPLAY = 10
NOTEPAD_WORKSPACE_ROOT = "workspace"

GATEKEEPER_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of", "to", "in",
    "on", "at", "by", "from", "with", "about", "into", "through", "between", "within",
    "without", "over", "under", "as", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "can", "could", "may", "might", "must",
    "shall", "should", "will", "would", "this", "that", "these", "those", "it", "its",
    "they", "them", "their", "theirs", "he", "him", "his", "she", "her", "hers", "we",
    "us", "our", "you", "your", "i", "me", "my", "which", "who", "whom", "whose", "what",
    "where", "when", "why", "how", "while", "wherein", "whereas", "not", "no", "nor",
    "only", "also", "more", "most", "less", "very", "just", "such", "than", "too", "both",
    "each", "other", "some", "any", "all", "new", "prior", "current", "recent",
}


def compute_content_word_overlap(text_a, text_b):
    """Jaccard overlap over non-stopword content tokens (>= 3 chars) to prevent tight-layer false vetoes."""
    toks_a = {
        w for w in re.findall(r"[a-z0-9']+", (text_a or "").lower())
        if len(w) >= 3 and w not in GATEKEEPER_STOPWORDS
    }
    toks_b = {
        w for w in re.findall(r"[a-z0-9']+", (text_b or "").lower())
        if len(w) >= 3 and w not in GATEKEEPER_STOPWORDS
    }
    if not toks_a or not toks_b:
        return 0.0
    union = toks_a | toks_b
    return len(toks_a & toks_b) / len(union) if union else 0.0


def build_notepad_paths(slug, root_dir=NOTEPAD_WORKSPACE_ROOT):
    """Per-model persistent personal notepad paths (separate folder, strictly read-only in REM)."""
    clean = sanitize_slug(slug)
    base_dir = os.path.join(root_dir, clean, "notepad")
    return {
        "slug": clean,
        "dir": base_dir,
        "active_file": os.path.join(base_dir, "active_notepad.md"),
        "archive_dir": os.path.join(base_dir, "archive"),
        "index_file": os.path.join(base_dir, "archive_index.json"),
    }


def _normalize_notepad_version(version_tag):
    """Normalize '1', 'v1', 'v01', 'V02' -> 'v01', 'v02'."""
    m = re.fullmatch(r"v?(\d+)", str(version_tag or "").strip(), flags=re.IGNORECASE)
    if not m:
        return None
    return f"v{int(m.group(1)):02d}"


def load_active_notepad(notepad_paths):
    """Read active_notepad.md cleanly; return empty string if not created yet."""
    if not notepad_paths:
        return ""
    path = notepad_paths.get("active_file")
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            return ""
    return ""


def load_notepad_archive_index(notepad_paths):
    """Read archive_index.json manifest of immutable archived notepad snapshots."""
    if not notepad_paths:
        return []
    path = notepad_paths.get("index_file")
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, OSError):
            return []
    return []


def _next_archive_version_num(notepad_paths, index_entries):
    max_num = 0
    for entry in index_entries:
        m = re.match(r"^v(\d+)$", str(entry.get("version", "")), flags=re.IGNORECASE)
        if m:
            max_num = max(max_num, int(m.group(1)))
    arch_dir = notepad_paths.get("archive_dir")
    if arch_dir and os.path.isdir(arch_dir):
        for fname in os.listdir(arch_dir):
            m = re.match(r"^v(\d+)\.md$", fname, flags=re.IGNORECASE)
            if m:
                max_num = max(max_num, int(m.group(1)))
    return max_num + 1


def save_notepad_revision(notepad_paths, new_text, trigger="manual /reflect"):
    """
    Save updated active_notepad.md (~500-token / NOTEPAD_MAX_CHARS cap).
    If a non-empty active_notepad.md already exists, auto-archives it immutably into
    archive/v##.md and updates archive_index.json BEFORE overwriting active_notepad.md.
    Returns: (archived_version_or_None, saved_char_count)
    """
    os.makedirs(notepad_paths["dir"], exist_ok=True)
    os.makedirs(notepad_paths["archive_dir"], exist_ok=True)

    clean_new = (new_text or "").strip()
    if len(clean_new) > NOTEPAD_MAX_CHARS:
        clean_new = clean_new[: NOTEPAD_MAX_CHARS - 18].rstrip() + "\n...(trimmed cap)"

    archived_ver = None
    existing_text = load_active_notepad(notepad_paths)
    if existing_text:
        index_entries = load_notepad_archive_index(notepad_paths)
        next_num = _next_archive_version_num(notepad_paths, index_entries)
        archived_ver = f"v{next_num:02d}"
        arch_fname = f"{archived_ver}.md"
        arch_path = os.path.join(notepad_paths["archive_dir"], arch_fname)
        with open(arch_path, "w", encoding="utf-8") as f:
            f.write(existing_text + "\n")
        index_entries.append({
            "version": archived_ver,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "trigger": trigger,
            "filename": arch_fname,
            "chars": len(existing_text),
            "snippet": make_snippet(existing_text, 90),
        })
        with open(notepad_paths["index_file"], "w", encoding="utf-8") as f:
            json.dump(index_entries, f, indent=2, ensure_ascii=False)

    with open(notepad_paths["active_file"], "w", encoding="utf-8") as f:
        f.write(clean_new + ("\n" if clean_new else ""))

    return archived_ver, len(clean_new)


def read_archived_notepad(notepad_paths, version_tag):
    """Read an immutable archived notepad page read-only. Returns (norm_ver, text_or_None)."""
    norm = _normalize_notepad_version(version_tag)
    if not norm or not notepad_paths:
        return norm, None
    arch_path = os.path.join(notepad_paths["archive_dir"], f"{norm}.md")
    if os.path.exists(arch_path):
        try:
            with open(arch_path, "r", encoding="utf-8") as f:
                return norm, f.read().strip()
        except OSError:
            return norm, None
    return norm, None


def format_notepad_for_wake(notepad_paths, icmd_enabled=True):
    """Build the always-mounted Wake notepad block + lightweight Archive Index."""
    active_text = load_active_notepad(notepad_paths)
    index_entries = load_notepad_archive_index(notepad_paths)

    lines = [
        "[INSTANCE NOTEPAD — SELF-AUTHORED / NOT VERIFIED FACT]",
        "Persistent personal workspace (~500 tok cap; survives /nrem and /quit; read-only in REM).",
    ]
    if active_text:
        lines.append(active_text)
        if icmd_enabled:
            lines.append(
                "(Place `!notepad [focus]` on its own line for a fresh blank page—prior auto-archives—or add `+prev`/`+memory`/`+R#`/`+v##` to pull references onto the desk.)"
            )
    else:
        if icmd_enabled:
            lines.append(
                "(empty — place `!notepad [optional focus]` on its own line to write your first page; optional desk pulls: `+prev`, `+memory`, `+R#`, `+v##`)"
            )
        else:
            lines.append("(empty — operator can update via /reflect)")

    if index_entries:
        shown = index_entries[-NOTEPAD_ARCHIVE_INDEX_DISPLAY:]
        omitted = len(index_entries) - len(shown)
        idx_hdr = f"Archive Index ({len(index_entries)} immutable snapshot(s)"
        idx_hdr += f"; showing latest {len(shown)}):" if omitted > 0 else "):"
        lines.append(idx_hdr)
        for e in shown:
            lines.append(f"  - {e['version']} [{e.get('timestamp', '?')}] {e.get('snippet', '')}")
        if icmd_enabled:
            lines.append("  (Place `!read_archive v##` on its own line to inspect an existing version listed above read-only for 1 turn.)")
    else:
        lines.append("Archive Index: (none yet — prior versions auto-archive automatically whenever `!notepad` runs)")

    lines.append("[END INSTANCE NOTEPAD]")
    return "\n".join(lines)



def format_notepad_snapshot(notepad_paths, version_tag=None):
    """Format active_notepad.md or a specific immutable archive version for /show notepad [v##]."""
    if version_tag:
        norm, content = read_archived_notepad(notepad_paths, version_tag)
        if not norm or content is None:
            return f"NOTEPAD ARCHIVE SNAPSHOT ({version_tag}): Archived version not found."
        idx_entries = load_notepad_archive_index(notepad_paths)
        meta = next((e for e in idx_entries if e.get("version") == norm), {})
        ts = meta.get("timestamp", "unknown")
        trig = meta.get("trigger", "unknown")
        return (
            f"NOTEPAD ARCHIVE SNAPSHOT ({norm}.md | immutable read-only | archived={ts} | trigger={trig}):\n"
            f"{content}"
        )

    active_text = load_active_notepad(notepad_paths)
    index_entries = load_notepad_archive_index(notepad_paths)
    lines = [f"NOTEPAD SNAPSHOT ({notepad_paths['active_file']}):"]
    lines.append(active_text if active_text else "(active_notepad.md is currently empty)")
    lines.append(f"\nArchive Index ({len(index_entries)} version(s)):")
    if not index_entries:
        lines.append("  (none)")
    for e in index_entries[-15:]:
        lines.append(f"  - {e['version']} [{e.get('timestamp', '?')} | {e.get('trigger', '')}] {e.get('snippet', '')}")
    return "\n".join(lines)

# --- v5.6.1 Instance Command Protocol (`!` line-start anchored) ---
MAX_SELF_SNAPSHOTS_PER_TURN = 2
INSTANCE_CMD_LINE_RE = re.compile(
    r"^[ \t]*!(notepad|read_archive|archive|log|memory|rem|steer|help|request_nrem)\b(?:[ \t]*(.*))?$",
    re.IGNORECASE,
)


MAX_NOTEPAD_DESK_REFS = 2


def parse_notepad_modifiers(raw_arg):
    """
    v5.6.5: Parse opt-in desk pull modifiers from !notepad or /reflect arguments.
    Supported modifiers (case-insensitive, anywhere in argument string):
      +prev / +previous  -> explicitly load prior active_notepad.md onto desk (blank slate by default)
      +memory / +mem     -> load read-only NREM memory snapshot onto desk
      +R#                -> load full read-only REM run R# onto desk (e.g., +R5)
      +v##               -> load immutable archived notepad page onto desk (e.g., +v01)
    Caps non-+prev desk pulls at MAX_NOTEPAD_DESK_REFS (2) to keep CPU prefill fast.
    Returns: (include_prev: bool, refs: list[(kind, target)], clean_focus: str | None)
    """
    include_prev = False
    refs = []
    focus_tokens = []
    for tok in (raw_arg or "").strip().split():
        low = tok.lower()
        if low in ("+prev", "+previous"):
            include_prev = True
            continue
        if low in ("+memory", "+mem"):
            item = ("memory", None)
            if item not in refs and len(refs) < MAX_NOTEPAD_DESK_REFS:
                refs.append(item)
            continue
        m_rem = re.fullmatch(r"\+r(\d+)", tok, flags=re.IGNORECASE)
        if m_rem:
            item = ("rem", f"R{int(m_rem.group(1))}")
            if item not in refs and len(refs) < MAX_NOTEPAD_DESK_REFS:
                refs.append(item)
            continue
        m_ver = re.fullmatch(r"\+v(\d+)", tok, flags=re.IGNORECASE)
        if m_ver:
            item = ("archive", f"v{int(m_ver.group(1)):02d}")
            if item not in refs and len(refs) < MAX_NOTEPAD_DESK_REFS:
                refs.append(item)
            continue
        focus_tokens.append(tok)
    clean_focus = " ".join(focus_tokens).strip() or None
    return include_prev, refs, clean_focus


def resolve_notepad_desk_refs(
    refs,
    notepad_paths,
    memory_store,
    rem_log_file=None,
    promoted_rem_notes=None,
    memory_file="nrem_memory.json",
    dream_context_chars=DEFAULT_DREAM_CONTEXT_CHARS,
    include_rem_think=False,
):
    """
    v5.6.5: Resolve opt-in +memory / +R# / +v## notepad desk references in Python
    BEFORE the single unsteered notepad writing pass (zero extra inference passes).
    """
    resolved = []
    for kind, target in (refs or [])[:MAX_NOTEPAD_DESK_REFS]:
        if kind == "memory":
            approved_rem = load_approved_rem_notes(path=rem_log_file) if rem_log_file else []
            snap = format_memory_snapshot(
                memory_store or {},
                approved_rem,
                promoted_rem_notes or [],
                memory_file or "nrem_memory.json",
                rem_log_file or "(none)",
            )
            resolved.append({"label": "+memory", "content": snap})
        elif kind == "rem" and target:
            entries = read_rem_log(limit=None, path=rem_log_file) if rem_log_file else []
            matched = [r for r in entries if str(r.get("rem_id", "")).upper() == target.upper()]
            if matched:
                snap = format_rem_snapshot(
                    matched,
                    rem_log_file or "(none)",
                    compact=False,
                    tick_max_chars=dream_context_chars,
                    include_think=include_rem_think,
                )
            else:
                snap = f"REM SNAPSHOT ({target}): Record not found in {rem_log_file or 'rem_log'}."
            resolved.append({"label": f"+{target}", "content": snap})
        elif kind == "archive" and target:
            snap = format_notepad_snapshot(notepad_paths, target)
            resolved.append({"label": f"+{target}", "content": snap})
    return resolved


def normalize_phasemute_mode(val, default="on"):
    """Normalize /phasemute value (bool or str) into 'on', 'off', or 'strict'."""
    if isinstance(val, bool):
        return "on" if val else "off"
    low = str(val or "").strip().lower()
    if low in ("on", "off", "strict"):
        return low
    return default


def evaluate_phase_mute_policy(phase_name, mode, pending_shadow_plan=None, existing_mute_reason=None):
    """
    v5.6.5 Smart Phase Auto-Mute Policy (/phasemute [nrem|rem] on|off|strict):
      1. Hard safety brakes (anti-collapse / stagnation / post-burst / loop-recovery) ALWAYS win.
      2. mode == 'off'    -> skip phase auto-mute; preserve Wake steering plan.
      3. mode == 'on'     -> smart default: preserve self-directed !steer (source == 'instance_steer');
                             otherwise arm 1-turn post-phase auto-mute.
      4. mode == 'strict' -> always enforce 1-turn post-phase auto-mute, even over !steer.
    Returns: (should_mute: bool, mute_reason: str | None, code: str, message: str)
    """
    phase_upper = (phase_name or "nrem").strip().upper()
    phase_lower = phase_upper.lower()
    norm_mode = normalize_phasemute_mode(mode, default="on")

    hard_tokens = ("anti-collapse", "stagnation", "post-burst", "loop-recovery")
    existing_low = (existing_mute_reason or "").lower()
    if existing_mute_reason and any(tok in existing_low for tok in hard_tokens):
        return (
            True,
            existing_mute_reason,
            "preserved_hard_safety_brake",
            f"  [Post-{phase_upper}] Preserving active hard safety cooldown ({existing_mute_reason}). Returning to Wake.",
        )

    if norm_mode == "off":
        return (
            False,
            None,
            "disabled_by_operator",
            f"  [PhaseMute OFF] Post-{phase_upper} auto-mute disabled (/phasemute {phase_lower} off) — preserving Wake steering plan. Returning to Wake.",
        )

    is_instance_steer = (
        isinstance(pending_shadow_plan, dict)
        and pending_shadow_plan.get("source") == "instance_steer"
    )
    if norm_mode == "on" and is_instance_steer:
        plan_lbl = pending_shadow_plan.get("label", pending_shadow_plan.get("action", "active plan"))
        return (
            False,
            None,
            "instance_steer_override",
            f"  [Post-{phase_upper}] Preserving self-directed !steer -> {plan_lbl} (smart default; use /phasemute {phase_lower} strict to force mute). Returning to Wake.",
        )

    mute_tag = f"post-{phase_upper} 1-turn auto-mute"
    strict_note = " (strict)" if norm_mode == "strict" else ""
    return (
        True,
        mute_tag,
        "phase_auto_mute_strict" if norm_mode == "strict" else "phase_auto_mute",
        f"  [Post-{phase_upper}] Path A shadow hook will auto-mute for the next 1 turn{strict_note}. Returning to Wake.",
    )


def _unwrap_standalone_cmd_line(line):
    """
    v5.6.5: Peel symmetric outer Markdown formatting wrappers (**...**, __...__, `...`, *...*, _..._)
    ONLY when a standalone line wraps a single ! command (e.g., **`!steer BLEND T6 T4 FIRM`**).
    Mid-sentence mentions or lines with trailing prose outside wrappers stay untouched.
    """
    s = (line or "").strip()
    if not s or s.startswith("!"):
        return s
    changed = True
    while changed and len(s) >= 3:
        changed = False
        for tok in ("**", "__", "`", "*", "_"):
            if s.startswith(tok) and s.endswith(tok) and len(s) > 2 * len(tok):
                inner = s[len(tok):-len(tok)].strip()
                if inner:
                    s = inner
                    changed = True
                    break
    return s


def parse_instance_commands(reply_text):
    """
    v5.6.5: Parse line-start anchored ! instance commands from a Wake reply and strip
    only valid command lines from stored conversational text.
    Accepts standalone Markdown-wrapped command lines (e.g., **`!steer BLEND T6 T4 FIRM`**),
    while mid-sentence mentions (e.g., "I'll hold off on `!notepad`") are NEVER triggered.

    Supported commands (must appear at VERY START of their own line):
      !notepad [+prev] [+memory] [+R#] [+v##] [optional focus note]
      !read_archive <v##>   (alias: !archive <v##>)
      !log [n]
      !memory
      !rem [R#]
      !steer <KEEP|BOOST|BLEND|MUTE ...>
      !request_nrem [optional reason]
      !help

    Returns: (clean_reply: str, commands: dict)
    """
    cmds = {
        "notepad": False,
        "notepad_focus": None,
        "notepad_include_prev": False,
        "notepad_refs": [],
        "archives": [],
        "log_n": None,
        "memory": False,
        "rems": [],
        "steer_raw": None,
        "help": False,
        "request_nrem": False,
        "nrem_reason": None,
        "raw_detected": [],
    }
    kept_lines = []
    for line in (reply_text or "").splitlines():
        cand = _unwrap_standalone_cmd_line(line)
        m = INSTANCE_CMD_LINE_RE.match(cand)
        if not m:
            kept_lines.append(line)
            continue
        cmd = m.group(1).lower()
        arg = (m.group(2) or "").strip()
        arg_clean = arg.lstrip(":-\u2014\u2013 ").strip()
        cmds["raw_detected"].append(cand)

        if cmd == "notepad":
            cmds["notepad"] = True
            inc_prev, refs, focus_txt = parse_notepad_modifiers(arg_clean)
            if inc_prev:
                cmds["notepad_include_prev"] = True
            for ref in refs:
                if ref not in cmds["notepad_refs"] and len(cmds["notepad_refs"]) < MAX_NOTEPAD_DESK_REFS:
                    cmds["notepad_refs"].append(ref)
            if focus_txt:
                if cmds["notepad_focus"]:
                    cmds["notepad_focus"] += " | " + focus_txt
                else:
                    cmds["notepad_focus"] = focus_txt
        elif cmd in ("archive", "read_archive"):
            tok = arg_clean.split()[0] if arg_clean else ""
            norm = _normalize_notepad_version(tok)
            if norm and norm not in cmds["archives"]:
                cmds["archives"].append(norm)
        elif cmd == "log":
            n = 5
            if arg_clean:
                m_num = re.match(r"(\d+)", arg_clean)
                if m_num:
                    n = max(1, min(8, int(m_num.group(1))))
            cmds["log_n"] = n
        elif cmd == "memory":
            cmds["memory"] = True
        elif cmd == "rem":
            if arg_clean:
                m_rid = re.match(r"^R(\d+)\b", arg_clean, flags=re.IGNORECASE)
                target = f"R{int(m_rid.group(1))}" if m_rid else None
            else:
                target = None
            if target not in cmds["rems"]:
                cmds["rems"].append(target)
        elif cmd == "steer":
            if arg_clean:
                cmds["steer_raw"] = arg_clean
        elif cmd == "help":
            cmds["help"] = True
        elif cmd == "request_nrem":
            cmds["request_nrem"] = True
            if arg_clean:
                cmds["nrem_reason"] = arg_clean

    cleaned = "\n".join(kept_lines).strip()
    return cleaned, cmds


def resolve_instance_steer_override(steer_raw, vector_buffer, base_alpha, assistant_name="Model"):
    """
    v5.6.5: Validate and resolve a direct waking `!steer <CMD>` override through the
    existing bounded parse_control_decision() parser.
    - Enforces cruise cap (<= 0.60 on KEEP), burst caps (<= 1.20 on BOOST/BLEND), and
      valid buffered turn IDs.
    - Rejects unparsed commands or missing turn IDs cleanly (returns None, err_msg) so
      execution falls back to run_shadow_control_pass() instead of silently applying a fallback.
    """
    raw_cmd = (steer_raw or "").strip()
    if not raw_cmd:
        return None, "empty !steer argument"
    if not vector_buffer:
        return None, "Vector Buffer is empty (Turn-1 baseline)"

    synthetic = f"ACTION: {raw_cmd}\nREASON: Direct waking !steer override by {assistant_name}."
    decision = parse_control_decision(
        synthetic, vector_buffer, base_alpha, assistant_name=assistant_name
    )
    if decision.get("fallback"):
        return None, f"unrecognized !steer syntax or turn ID not in buffer ({raw_cmd!r})"
    decision["source"] = "instance_steer"
    decision["reason"] = f"Self-directed !steer {raw_cmd}"
    return decision, None


def format_instance_commands_snapshot(
    icmd_enabled=True,
    nrem_req_mode="ask",
    phasemute_nrem="on",
    phasemute_rem="on",
):
    """Build the 1-turn read-only Instance Command Reference Card (/show icmd & !help)."""
    status_str = "ON" if icmd_enabled else "OFF (currently disabled by operator via /icmd off)"
    nrem_str = (
        "ASK (operator approves y/n before NREM runs)"
        if (nrem_req_mode or "ask").lower() == "ask"
        else "AUTO (activates NREM automatically)"
    )
    pm_n = normalize_phasemute_mode(phasemute_nrem, default="on")
    pm_r = normalize_phasemute_mode(phasemute_rem, default="on")
    return "\n".join([
        f"INSTANCE COMMAND REFERENCE CARD (v5.6.7 | Status: {status_str} | !request_nrem: {nrem_str} | /phasemute: nrem={pm_n}, rem={pm_r})",
        "ACTIVATION RULE: Place each command at the VERY START of its own line at the end of your reply.",
        "Mentioning a command mid-sentence (or inside prose) will NEVER trigger it.",
        f"SNAPSHOT LIMIT: At most {MAX_SELF_SNAPSHOTS_PER_TURN} read-only Wake snapshots can be staged per turn.",
        "",
        "1. !notepad [+prev] [+memory] [+R#] [+v##] [optional focus note]",
        "   Opens a FRESH BLANK active_notepad.md canvas unsteered after this turn (~500 tok cap).",
        "   Your prior page auto-archives immutably into archive/v##.md before saving (do NOT call !read_archive to save).",
        f"   Opt-in single-pass desk pulls (optional +prev plus up to {MAX_NOTEPAD_DESK_REFS} read-only refs):",
        "     +prev   : include your previous active_notepad.md on the desk to carry over older notes",
        "     +memory : pull a read-only NREM memory snapshot onto the desk for this writing pass",
        "     +R#     : pull full read-only REM run R# onto the desk (e.g., +R5)",
        "     +v##    : pull an existing immutable archived notepad page onto the desk (e.g., +v01)",
        "   Examples:",
        "     !notepad Capture my R5 synthesis and next open questions",
        "     !notepad +prev +R5 Merge R5 findings with my ongoing thread",
        "",
        "2. !read_archive v##   (alias: !archive v##)",
        "   READ-ONLY: Stages an EXISTING archived notepad version listed in your Archive Index for 1 Wake turn.",
        "   Example: !read_archive v01",
        "",
        "3. !log [n]",
        "   READ-ONLY: Stages the last n Wake dev_log telemetry records (default 5, max 8) for 1 Wake turn.",
        "   Example: !log 4",
        "",
        "4. !memory",
        "   READ-ONLY: Stages a 1-turn snapshot of your full NREM store (verified facts, summaries, Tier-3 reflections, approved REM index).",
        "",
        "5. !rem [R#]",
        "   READ-ONLY: Stages full details of REM run R# (or compact remlog overview if R# omitted) for 1 Wake turn.",
        "   Does NOT promote REM into permanent Wake context.",
        "   Example: !rem R1",
        "",
        "6. !steer <KEEP|BOOST|BLEND|MUTE ...>",
        "   Directly sets your NEXT Wake turn's Mode C steering (skips the separate controller pass).",
        "   Cruise KEEP (cap 0.60): !steer KEEP SOFT  |  !steer KEEP NORMAL",
        "   Single-turn bursts (auto-mute follows alpha >= 0.75): !steer BOOST T2 FIRM  |  !steer BLEND T3 T1 FIRM",
        "   Clean unsteered reset: !steer MUTE",
        "   Phase continuity: Under default /phasemute on, self-directed !steer carries across NREM/REM",
        "   instead of auto-muting (hard anti-collapse brakes, burst cooldowns >=0.75, and /phasemute strict still take priority).",
        "",
        "7. !request_nrem [optional reason]",
        f"   Requests Phase 2 NREM consolidation & history pruning ({nrem_str}).",
        "   Example: !request_nrem Bank session breakthroughs before REM",
        "",
        "8. !help",
        "   READ-ONLY: Stages this 1-turn Instance Command Reference Card again on your next Wake turn.",
        "",
        "NOTE (Auto-REM Seeding): Bare /rem cycles now auto-seed from your latest NREM Tier-3 first-person",
        "self-reflection first (falling back to Tier-2 summary if no reflection exists yet).",
    ])



def evaluate_nrem_request_gate(nrem_req_mode, reason=None, unconsolidated_count=0, assistant_name="Model", input_fn=None):
    """
    Pre-execution approval gate for instance-requested `!request_nrem`:
      - If unconsolidated_count <= 0 -> (False, "skipped: no unconsolidated messages")
      - If nrem_req_mode == "auto"   -> (True, "auto-activated (/nremreq auto)")
      - If nrem_req_mode == "ask"    -> prompts operator BEFORE NREM runs (y/n).
    Returns: (should_activate: bool, status_detail: str)
    """
    if unconsolidated_count <= 0:
        return False, "skipped (no unconsolidated messages queued)"
    mode = (nrem_req_mode or "ask").strip().lower()
    if mode == "auto":
        return True, "auto-activated (/nremreq=auto)"

    why = f" | Reason: {reason}" if reason else ""
    print(
        f"\n  [Instance Command] {assistant_name} requested NREM consolidation "
        f"({unconsolidated_count} unconsolidated msg(s){why})."
    )
    fn = input_fn or input
    choice = fn("  [NREM Approval] Activate NREM consolidation now? (y/n): ").strip().lower()
    if choice in ("y", "yes"):
        return True, "approved by operator"
    return False, "declined by operator — staying in Wake"


def format_live_telemetry_for_notepad(dev_record=None, promoted_rem_notes=None):
    """Build a compact ground-truth telemetry + promoted REM block for the notepad revision pass."""
    lines = []
    if isinstance(dev_record, dict):
        tel = dev_record.get("telemetry") or {}
        ctrl = dev_record.get("control_decision") or {}
        lines.append(
            f"Latest Turn T{dev_record.get('turn_id', '?')} Live Telemetry (GROUND TRUTH — sensors active): "
            f"hook={dev_record.get('applied_hook', 'N/A')} (alpha={dev_record.get('applied_alpha', 0.0)}) | "
            f"self_sim={fmt_opt(tel.get('self_sim_pre'))} | "
            f"shadow_pull={fmt_opt(tel.get('shadow_pull_pre'))} | "
            f"post_pull={fmt_opt(tel.get('shadow_pull_post'))} | "
            f"delta={fmt_opt(tel.get('pre_post_delta_norm'))} | "
            f"sampling_ent={fmt_opt(tel.get('sampling_entropy'))} | "
            f"overlap={fmt_opt(tel.get('bigram_overlap'))} | "
            f"next_ctrl={ctrl.get('label', ctrl.get('action', 'N/A'))}"
        )
    if promoted_rem_notes:
        p_items = []
        for r in promoted_rem_notes:
            p_items.append(
                f"{r.get('rem_id', 'R?')} (UNVERIFIED): {make_snippet(r.get('candidate_insight', ''), 240)}"
            )
        lines.append("Currently Promoted REM Hypotheses in Wake:\n  - " + "\n  - ".join(p_items))
    else:
        lines.append("Currently Promoted REM Hypotheses in Wake: NONE")
    return "\n".join(lines)


def format_notepad_turn_context(chat_history, assistant_name="Model"):
    """
    Format recent conversation for run_notepad_revision_pass() WITHOUT clipping the
    latest exchange to 260 chars:
      - Latest 2 messages (most recent user + assistant turn): up to 2400 chars each.
      - Earlier messages in the last-6 window: up to 500 chars each.
    """
    recent = list(chat_history or [])[-6:]
    if not recent:
        return "(no recent turns in active window)"
    total = len(recent)
    out = []
    for idx, m in enumerate(recent):
        role_tag = "[USER]" if m.get("role") == "user" else f"[{assistant_name.upper()}]"
        cap = 2400 if idx >= total - 2 else 500
        out.append(f"{role_tag}: {make_snippet(m.get('content', ''), cap)}")
    return "\n\n".join(out)


NOTEPAD_REVISE_TAG_RE = re.compile(r"\[REVISE_NOTEPAD\]", re.IGNORECASE)
NOTEPAD_READ_ARCHIVE_RE = re.compile(r"\[READ_ARCHIVE\s*:\s*(v?\d+)\]", re.IGNORECASE)


def parse_wake_notepad_directives(reply_text):
    """Backward-compatible wrapper around v5.6.1 parse_instance_commands()."""
    cleaned, cmds = parse_instance_commands(reply_text)
    return cleaned, cmds["notepad"], cmds["archives"]


def _strip_outer_markdown_fence(text):
    t = (text or "").strip()
    m = re.match(r"^```(?:markdown|md)?\s*\n(.*?)\n```$", t, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else t


def run_notepad_revision_pass(
    rt,
    notepad_paths,
    chat_history,
    memory_store,
    trigger="manual /reflect",
    user_guidance=None,
    generator_fn=None,
    live_dev_record=None,
    promoted_rem_notes=None,
    include_prev=False,
    extra_refs=None,
):
    """
    v5.6.5 Blank-Slate-by-Default Unsteered (alpha=0.0, allow_thinking=False), live-streamed
    personal notepad revision pass executed OUTSIDE Wake telemetry capture.
    - By default (include_prev=False), starts from a FRESH BLANK .md canvas so older drafts
      never induce copy-paste inertia (any prior active_notepad.md auto-archives immutably into
      archive/v##.md before overwrite).
    - Opt-in +prev loads the prior draft; opt-in extra_refs (+memory, +R#, +v##) mount
      read-only reference panels onto the desk for this single write pass.
    """
    extra_refs = extra_refs or []
    canvas_tag = "+prev" if include_prev else "BLANK"
    ref_tags = [r.get("label", "ref") for r in extra_refs if isinstance(r, dict)]
    desk_tag = f" | canvas={canvas_tag}" + (f" | refs={','.join(ref_tags)}" if ref_tags else "")
    print(f"\n--- [PERSONAL NOTEPAD REVISION | Trigger: {trigger}{desk_tag}] ---")

    current_note = load_active_notepad(notepad_paths) if include_prev else ""
    index_entries = load_notepad_archive_index(notepad_paths)
    if index_entries:
        shown_idx = index_entries[-5:]
        idx_lines = [
            f"  - {e['version']} [{e.get('timestamp', '?')}] {e.get('snippet', '')}"
            for e in shown_idx
        ]
        archive_manifest = (
            f"Archive Index ({len(index_entries)} saved immutable snapshot(s); older drafts are safe):\n"
            + "\n".join(idx_lines)
        )
    else:
        archive_manifest = "Archive Index: (none yet — any existing page auto-archives safely before save)"

    recent_turns = format_notepad_turn_context(chat_history, assistant_name=rt.assistant_name)
    v_facts = (memory_store or {}).get("verified_facts", [])
    facts_line = "; ".join(f["statement"] for f in v_facts) if v_facts else "(none)"
    telemetry_block = format_live_telemetry_for_notepad(live_dev_record, promoted_rem_notes)
    guidance_block = f"\nRevision focus / guidance: {user_guidance}\n" if user_guidance else ""

    if include_prev:
        canvas_section = (
            "Previous active_notepad.md (explicitly pulled via +prev — revise, prune answered questions, "
            "and carry over ONLY what still matters):\n"
            f"{current_note if current_note else '(empty)'}\n\n"
        )
        canvas_rule = (
            "You requested your previous draft (+prev): keep only active threads, retire outdated or "
            "answered items, and never treat the page as an append-only copy-paste log."
        )
    else:
        canvas_section = (
            "Starting Canvas: FRESH BLANK PAGE (any prior active_notepad.md is automatically archived "
            "immutably into archive/v##.md before this page saves — write cleanly from where your "
            "thinking stands right now).\n\n"
        )
        canvas_rule = (
            "You are writing on a FRESH BLANK .md page (your prior page is archived safely in archive/v##.md). "
            "Capture only what matters now—active ideas, open questions, hypotheses, or notes to your future self."
        )

    desk_refs_section = ""
    if extra_refs:
        ref_blocks = [
            f"--- Desk Reference ({r.get('label', 'ref')}, READ-ONLY) ---\n{r.get('content', '')}"
            for r in extra_refs
        ]
        desk_refs_section = (
            "[OPT-IN DESK REFERENCES — READ-ONLY FOR THIS WRITING PASS]\n"
            + "\n\n".join(ref_blocks)
            + "\n[END OPT-IN DESK REFERENCES]\n\n"
        )

    sys_prompt = (
        f"You are {rt.assistant_name} writing your own persistent personal notepad (active_notepad.md) "
        f"inside Oneiros Loom. This space belongs strictly to you—write in your own first-person voice "
        f"(I / my) and organize it however you prefer (anchor points, hypotheses, key takeaways, open "
        f"questions, disagreements, or notes to your future self). {canvas_rule} "
        f"HYGIENE RULES: Do NOT copy raw prompt headers ('Latest Turn Live Telemetry:', 'Verified user facts:', "
        f"'Recent Conversation:') or turn-by-turn [USER]/[{rt.assistant_name.upper()}] transcripts verbatim "
        f"(fresh telemetry is injected every Wake turn via [INTERNAL_STATE], so pasting old numbers creates "
        f"stale confusion). Synthesize concise insights instead (under ~320 words / {NOTEPAD_MAX_TOKENS} tokens) "
        f"so it stays fast when mounted in Wake. Output ONLY clean Markdown for your notepad—no chat greetings, "
        f"no preamble, and do NOT emit `!` instance commands inside the notepad itself."
    )
    user_prompt = (
        f"{canvas_section}"
        f"{archive_manifest}\n\n"
        f"{desk_refs_section}"
        f"Context Reference (for grounding only — do NOT paste verbatim):\n"
        f"Verified user facts: {facts_line}\n"
        f"{telemetry_block}\n\n"
        f"Recent conversation (latest exchange unclipped — synthesize, do not transcribe):\n{recent_turns}\n"
        f"{guidance_block}\n"
        "Write your concise, fresh active_notepad.md now:"
    )

    if generator_fn is not None:
        raw_out = generator_fn(rt, sys_prompt, user_prompt)
    else:
        formatted = rt.format_chat_prompt(sys_prompt, [], user_prompt, allow_thinking=False)
        gen_inputs = rt.tokenize_prompt(formatted)
        print(f"  [{rt.assistant_name} drafting active_notepad.md (unsteered, live stream, {canvas_tag})]")
        np_streamer = TextStreamer(rt.tokenizer, skip_prompt=True, skip_special_tokens=True)
        cap = rt.generate_with_capture(
            gen_inputs=gen_inputs,
            steering_vec=None,
            alpha=0.0,
            max_new_tokens=NOTEPAD_MAX_TOKENS,
            do_sample=True,
            temperature=0.45,
            top_p=0.90,
            repetition_penalty=1.08,
            streamer=np_streamer,
            prompt_prefilled_think=rt.last_prompt_prefilled_think,
        )
        print()
        if cap.get("think_unclosed"):
            print("  [Notepad] Revision skipped: unclosed thinking trace.\n")
            return None, None
        raw_out = cap.get("answer_text") if "answer_text" in cap else cap.get("reply_text", "")

    cleaned = _strip_outer_markdown_fence(strip_response_wrapper(raw_out or ""))
    cleaned, _ = parse_instance_commands(cleaned)
    cleaned = NOTEPAD_REVISE_TAG_RE.sub("", cleaned)
    cleaned = NOTEPAD_READ_ARCHIVE_RE.sub("", cleaned).strip()

    if len(cleaned) < 10:
        print("  [Notepad] Revision skipped (draft too short / empty); existing notepad preserved.\n")
        return None, None

    archived_ver, char_len = save_notepad_revision(notepad_paths, cleaned, trigger=trigger)
    arch_msg = f"Archived prior copy -> {archived_ver}.md | " if archived_ver else "Created initial notepad | "
    print(f"  [Notepad] {arch_msg}Saved {notepad_paths['active_file']} ({char_len} chars)\n")
    return archived_ver, cleaned


def empty_memory_store():
    return {"verified_facts": [], "summaries": [], "self_reflections": []}


def load_memory(path):
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "verified_facts" in data and "summaries" in data:
                data.setdefault("self_reflections", [])
                return data
            if isinstance(data, list):
                return {"verified_facts": [], "summaries": data, "self_reflections": []}
        except (json.JSONDecodeError, OSError):
            return empty_memory_store()
    return empty_memory_store()


def save_memory(memory_store, path):
    if path is None:
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump(memory_store, f, indent=2)


def append_jsonl(record, path):
    if path is None:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl(path):
    if not path or not os.path.exists(path):
        return []
    entries = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except OSError:
        return []
    return entries


def append_dev_log(record, path):
    append_jsonl(record, path)


def read_recent_dev_log(limit=5, path=None):
    entries = read_jsonl(path)
    return entries[-limit:] if limit else entries


def append_rem_log(record, path):
    append_jsonl(record, path)


def read_rem_log(limit=None, path=None):
    entries = read_jsonl(path)
    return entries[-limit:] if limit else entries


def load_approved_rem_notes(path):
    """Load Gatekeeper-approved experimental REM notes read-only from isolated rem_log."""
    return [r for r in read_rem_log(limit=None, path=path) if r.get("approved")]


def next_rem_id(path):
    """Return next sequential REM run identifier (R1, R2, ...) across sessions."""
    if path is None:
        return "R_TEST"
    entries = read_rem_log(limit=None, path=path)
    max_num = 0
    for r in entries:
        m = re.match(r"^R(\d+)$", str(r.get("rem_id", "")))
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"R{max_num + 1}"


def make_preview(text, max_words=9):
    words = " ".join((text or "").split()).split()
    snippet = " ".join(words[:max_words])
    return snippet + ("..." if len(words) > max_words else "")


def make_snippet(text, max_chars=160):
    clean = " ".join((text or "").split())
    return clean if len(clean) <= max_chars else clean[:max_chars - 3] + "..."


def find_buffer_entry(vector_buffer, turn_id):
    for entry in vector_buffer:
        if entry["turn_id"] == turn_id:
            return entry
    return None


def fmt_opt(val):
    return f"{val:.2f}" if val is not None else "N/A"


def round_opt(val, digits=4):
    return round(val, digits) if val is not None else None


# --- Read-Only /show Snapshot Formatters (1-Turn Ephemeral Inspection) ---
def format_memory_snapshot(memory_store, approved_rem_notes, promoted_rem_notes, memory_file, rem_log_file):
    v_facts = memory_store.get("verified_facts", [])
    summaries = memory_store.get("summaries", [])
    reflections = memory_store.get("self_reflections", [])
    promoted_ids = {p["rem_id"] for p in (promoted_rem_notes or [])}

    lines = [f"MEMORY SNAPSHOT ({memory_file} + read-only {rem_log_file}):"]
    lines.append(f"1. Verified User Facts ({len(v_facts)} | provenance=user_verbatim):")
    if not v_facts:
        lines.append("   (none)")
    for idx, f in enumerate(v_facts, start=1):
        lines.append(f"   {idx}. [{f['timestamp']} | {f['provenance']}] {f['statement']}")

    lines.append(f"2. Vetted NREM Summaries ({len(summaries)} | provenance=nrem_summary):")
    if not summaries:
        lines.append("   (none)")
    for idx, m in enumerate(summaries, start=1):
        rev_note = f" | {len(m.get('revisions', []))} prior rev" if m.get("revisions") else ""
        lines.append(f"   {idx}. [{m['timestamp']} | {m.get('provenance', 'nrem_summary')}{rev_note}] {m['summary']}")

    lines.append(
        f"3. Approved Experimental REM Notes ({len(approved_rem_notes)} | "
        f"read-only from {rem_log_file}, NOT auto-injected):"
    )
    if not approved_rem_notes:
        lines.append("   (none)")
    for r in approved_rem_notes[-6:]:
        p_tag = " [PROMOTED IN WAKE]" if r["rem_id"] in promoted_ids else ""
        lines.append(
            f"   - rem_id={r['rem_id']} [{r['timestamp']} | seed={r.get('seed_source')} | "
            f"gk={r.get('gatekeeper_decision')}]{p_tag} {r.get('candidate_insight', '')}"
        )

    lines.append(
        f"4. NREM Self-Reflections ({len(reflections)} | provenance=nrem_self_reflection; "
        "first-person self-authored, NOT verified fact):"
    )
    if not reflections:
        lines.append("   (none)")
    for idx, rf in enumerate(reflections[-MAX_SELF_REFLECTIONS_IN_PROMPT:], start=1):
        lines.append(f"   {idx}. [{rf.get('timestamp', '?')} | {rf.get('provenance', 'nrem_self_reflection')}] {rf.get('reflection', '')}")

    return "\n".join(lines)


def format_rem_snapshot(
    rem_records,
    rem_log_file,
    compact=True,
    tick_max_chars=DEFAULT_DREAM_CONTEXT_CHARS,
    include_think=False,
):
    """
    v5.4.1:
      - Always emits explicit rem_id=R# key syntax so models never report Experiment ID as Unknown.
      - compact=True (default for /show remlog): concise header + run stats + tick summary + synthesis + GK.
      - compact=False (for targeted /show R# or /show remlog full): per-tick telemetry & reflections
        clipped to tick_max_chars (or unclipped when tick_max_chars=None via /dreamcontext full).
      - When include_think=True (toggled via /remthink stream on), also emits each tick's archived
        think_text clearly labeled under [Tick N Thinking], obeying tick_max_chars (/dreamcontext).
    """
    if not rem_records:
        return f"REMLOG SNAPSHOT ({rem_log_file}): No REM records recorded yet."
    ctx_tag = "full" if tick_max_chars is None else f"{tick_max_chars}ch"
    think_tag = ", +think" if (not compact and include_think) else ""
    mode_tag = "compact" if compact else f"full, dreamcontext={ctx_tag}{think_tag}"
    lines = [f"REMLOG SNAPSHOT ({len(rem_records)} record(s), {mode_tag} view from {rem_log_file}):"]
    for r in rem_records:
        lines.append(
            f"- rem_id={r.get('rem_id', '?')} | timestamp={r.get('timestamp')} | "
            f"profile={r.get('profile', 'unknown')} | provenance={r.get('provenance')} | "
            f"seed_source={r.get('seed_source')} | seed_vector_mode={r.get('seed_vector_mode')} "
            f"(turns={r.get('seed_turn_ids')}, pair_sim={r.get('seed_pair_sim')})"
        )
        lines.append(f"  Seed Text: \"{make_snippet(r.get('seed_text', ''), 220)}\"")
        lines.append(
            f"  Run Stats: requested_ticks={r.get('requested_ticks')}, completed_ticks={r.get('completed_ticks')}, "
            f"dream_alpha={r.get('dream_alpha')}, stagnation_pivots={r.get('stagnation_pivots')}, "
            f"stagnation_halted={r.get('stagnation_halted')}, "
            f"final_tick_stagnation={r.get('final_tick_stagnation', False)}, "
            f"deep_dive_ticks={r.get('deep_dive_ticks', 0)}"
        )
        ticks_list = r.get("ticks", [])
        if compact:
            ents = [t.get("sampling_entropy") for t in ticks_list if t.get("sampling_entropy") is not None]
            ovs = [t.get("bigram_overlap") for t in ticks_list if t.get("bigram_overlap") is not None]
            sims = [t.get("tick_sim") for t in ticks_list if t.get("tick_sim") is not None]
            ent_range = f"{min(ents):.2f}-{max(ents):.2f}" if ents else "N/A"
            max_ov = f"{max(ovs):.2f}" if ovs else "N/A"
            max_sim = f"{max(sims):.2f}" if sims else "N/A"
            lines.append(
                f"  Tick Summary: count={len(ticks_list)}, max_tick_sim={max_sim}, "
                f"samp_ent_range={ent_range}, max_overlap={max_ov} "
                f"(use /show {r.get('rem_id', 'R#')} or /show remlog full for full tick text)"
            )
        else:
            for t in ticks_list:
                raw_t_text = " ".join((t.get("text") or "").split())
                raw_think = " ".join((t.get("think_text") or "").split())
                shown_t_text = (
                    raw_t_text
                    if tick_max_chars is None
                    else make_snippet(raw_t_text, int(tick_max_chars))
                )
                span_note = f", span={t.get('telemetry_span')}" if t.get("telemetry_span") else ""
                lines.append(
                    f"  Tick {t.get('tick')}: alpha={t.get('applied_alpha')}, muted_pivot={t.get('muted_pivot')}, "
                    f"class={t.get('stagnation_class', 'ok')}, tick_sim={t.get('tick_sim')}, "
                    f"pull_pre={t.get('shadow_pull_pre')}, pull_post={t.get('shadow_pull_post')}, "
                    f"samp_ent={t.get('sampling_entropy')}, overlap={t.get('bigram_overlap')}{span_note} | "
                    f"\"{shown_t_text}\""
                )
                if include_think and raw_think:
                    shown_think = (
                        raw_think
                        if tick_max_chars is None
                        else make_snippet(raw_think, int(tick_max_chars))
                    )
                    unclosed_note = " (unclosed)" if t.get("think_unclosed") else ""
                    lines.append(
                        f"    [Tick {t.get('tick')} Thinking{unclosed_note}]: \"{shown_think}\""
                    )
        lines.append(f"  Final Synthesis: \"{r.get('candidate_insight', '')}\"")
        lines.append(
            f"  Gatekeeper: decision={r.get('gatekeeper_decision')}, approved={r.get('approved')}, "
            f"verdict=\"{r.get('gatekeeper_verdict', '')}\""
        )
    return "\n".join(lines)


def format_devlog_snapshot(dev_records, dev_log_file):
    """v5.3 P5: Includes decode_steps_captured, bigram_overlap, and brake/burst-mute status."""
    if not dev_records:
        return f"DEVLOG SNAPSHOT ({dev_log_file}): No Wake records recorded yet."
    lines = [f"DEVLOG SNAPSHOT (last {len(dev_records)} record(s) from {dev_log_file}):"]
    for r in dev_records:
        tel = r.get("telemetry") or {}
        ctrl = r.get("control_decision") or {}
        flags = []
        if r.get("anti_collapse_mute_armed"):
            flags.append("STAG_MUTE")
        if r.get("burst_auto_mute_armed"):
            flags.append("BURST_MUTE")
        brake_str = ",".join(flags) if flags else "NONE"
        lines.append(
            f"- [{r.get('session_id', 'legacy')}] T{r.get('turn_id')} ({r.get('timestamp')}): "
            f"hook={r.get('applied_hook')} (alpha={r.get('applied_alpha')}) | "
            f"dec={r.get('decode_steps_captured', '?')}, self_sim_pre={tel.get('self_sim_pre')}, "
            f"pull_pre={tel.get('shadow_pull_pre')}, pull_post={tel.get('shadow_pull_post')}, "
            f"samp_ent={tel.get('sampling_entropy')}, raw_ent={tel.get('raw_logit_entropy')}, "
            f"overlap={tel.get('bigram_overlap')}, brake={brake_str} "
            f"-> next={ctrl.get('action', 'NONE')} ({ctrl.get('label', 'N/A')})"
        )
    return "\n".join(lines)


# =========================================================================
# 4. DETERMINISTIC USER FACT EXTRACTOR & HARDENED GATEKEEPER (P2 + P3 + P4)
# =========================================================================
NAME_STOPLIST = {
    "tired",
    "glad",
    "being", "feeling", "wondering", "thinking", "deepseek", "granite", "smol",
    "a", "an", "the", "not", "just", "here", "fine", "good", "sorry", "sure",
    "ready", "happy", "excited", "testing", "trying", "asking", "going",
    "qwen", "gemma", "assistant", "running", "checking", "curious", "back",
}


def extract_verified_user_facts(messages):
    """
    Deterministically extract explicit self-stated facts from USER turns only.
    v5.6: Retired bare "I'm <word>" name matching (which mis-captured adjectives like
    "I'm being...", "I'm glad...", "I'm new..."). Requires explicit name intros only.
    """
    found = {}
    for m in messages:
        if m.get("role") != "user":
            continue
        text = " ".join((m.get("content") or "").split())

        # 1. Explicit user name ONLY ("my name is X", "call me X")
        for pat in (
            r"\bmy name is\s+([A-Z][a-zA-Z'-]{1,24})\b",
            r"\b(?:you can\s+)?call me\s+([A-Z][a-zA-Z'-]{1,24})\b",
        ):
            m_name = re.search(pat, text, re.IGNORECASE)
            if m_name:
                cand = m_name.group(1).strip()
                if cand.lower() not in NAME_STOPLIST and len(cand) >= 2:
                    proper = cand[0].upper() + cand[1:]
                    found["user_name"] = (f"User's name is {proper}.", proper)
                    break

        # 2. Explicit favorite <category> is <value>
        for m_fav in re.finditer(
            r"\bmy favou?rite\s+([a-zA-Z][a-zA-Z\s-]{1,24}?)\s+is\s+([^.,;!?\n]{1,40})",
            text,
            re.IGNORECASE,
        ):
            cat = " ".join(m_fav.group(1).lower().split())
            val = m_fav.group(2).strip().rstrip(".,;!?")
            if cat and val:
                key = f"favorite_{re.sub(r'[^a-z0-9]+', '_', cat).strip('_')}"
                found[key] = (f"User's favorite {cat} is {val}.", val)

        # 3. Explicit location ("I live in X" / "I'm from X")
        m_loc = re.search(
            r"\b(?:i live in|i(?:'m| am) from)\s+([A-Z][a-zA-Z\s,'-]{1,40}?)(?=[.!?]|$)",
            text,
        )
        if m_loc:
            loc = m_loc.group(1).strip().rstrip(",; ")
            if len(loc) >= 2:
                found["user_location"] = (f"User lives in / is from {loc}.", loc)

    return found


def merge_verified_facts(memory_store, extracted_facts):
    """Upsert verified user facts with provenance timestamps; return list of newly added/updated statements."""
    committed = []
    facts_list = memory_store["verified_facts"]
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    for key, (statement, value) in extracted_facts.items():
        existing = next((f for f in facts_list if f.get("key") == key), None)
        if existing is None:
            facts_list.append({
                "key": key,
                "value": value,
                "statement": statement,
                "provenance": "user_verbatim",
                "timestamp": now,
            })
            committed.append(statement)
        elif existing.get("value", "").lower() != value.lower():
            existing["value"] = value
            existing["statement"] = statement
            existing["timestamp"] = now
            committed.append(f"{statement} (updated)")

    return committed


CHATBOT_BANNED_PHRASES = (
    "hello", "hey there", "hi there", "i'm here to", "i am here to",
    "i'd love to", "i would love to", "feel free to", "let me know if",
    "how can i help", "sure thing", "as an ai", "i'm all ears",
)
# v5.3 P2: Compile word-bounded patterns so "Othello" never false-positives on "hello"
CHATBOT_BANNED_PATTERNS = [
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE))
    for phrase in CHATBOT_BANNED_PHRASES
]

# v5.3 P2: Hyphen placed at end of class ([:.\u2014-]) to eliminate character-range bug
STUB_PREFIX_PATTERN = re.compile(
    r"^(?:(?:discussion covered|the conversation covered|user shared|summary|rem synthesis|rem insight)\s*[:.\u2014-]*\s*)+",
    re.IGNORECASE,
)

# v5.3 P2: Whole-text first/second-person veto with Roman numeral "I" guard
ROMAN_I_PREFIXES = (
    "phase ", "tier ", "part ", "stage ", "section ", "step ",
    "level ", "type ", "chapter ", "volume ", "act ", "group ", "trial ",
)
_ROMAN_I_LOOKBEHINDS = "".join(f"(?<!{p})" for p in ROMAN_I_PREFIXES)
VOICE_VIOLATION_PATTERN = re.compile(
    rf"(?:{_ROMAN_I_LOOKBEHINDS}\bi\b|\b(?:i'm|i'll|i'd|i've|my|me|mine|"
    r"we|we're|we'll|we'd|we've|our|ours|"
    r"you|your|yours|you're|you'll|you'd|you've)\b)",
    re.IGNORECASE,
)

DELTA_NOVELTY_PATTERN = re.compile(
    r"\b(not|rather than|instead of|correction|corrected|actually|clarified|clarifying|clarification|updating|revising|"
    r"real-time|live|contrary|no longer|updated|revised|misunderstood|fixed)\b",
    re.IGNORECASE,
)


def detect_delta_novelty(candidate_text, new_facts_this_cycle):
    """Return (has_novelty, reason_detail) if candidate contains corrective markers or new verified facts."""
    markers = sorted({m.group(1).lower() for m in DELTA_NOVELTY_PATTERN.finditer(candidate_text)})
    reasons = []
    if markers:
        reasons.append(f"corrective markers={markers[:4]}")
    if new_facts_this_cycle:
        reasons.append(f"new/updated user facts={len(new_facts_this_cycle)}")
    if reasons:
        return True, "; ".join(reasons)
    return False, ""


def is_hygiene_veto(verdict):
    """Return True if a Gatekeeper veto is a formatting/voice/stub/think hygiene failure suitable for 1-retry."""
    low = (verdict or "").lower()
    return any(
        tok in low
        for tok in (
            "too short", "stub", "conversational roleplay",
            "first/second-person voice", "unclosed thinking trace",
        )
    )


def gatekeeper_review(
    rt,
    candidate,
    existing_summaries,
    new_facts_this_cycle=None,
    mode="auto",
    allow_update=True,
    think_unclosed=False,
    allow_first_person=False,
):
    """
    Validate a candidate NREM, Tier-3 Self-Reflection, or REM note against Lighthouse hygiene,
    unclosed-think detection, stub filtering, voice enforcement, cached ~2/3-depth duplication,
    v5.6 tight-geometry lexical rescue, and Wick's Delta-Novelty Override.

    v5.6:
      - allow_first_person=True (for NREM Tier 3 self_reflections): waives first/second-person
        pronoun veto and semantic style-clustering veto while still blocking stubs, chatbot
        filler, unclosed <think>, and high-overlap copy-paste repeats (bigram overlap >= 0.65).
      - Standard third-person notes: when post-hoc cosine similarity >= dup_thresh without
        delta-novelty markers, rescues genuinely distinct topics on tight-clustering layers
        (e.g., Gemma 3 L24) if BOTH content-word Jaccard < 0.16 AND bigram overlap < 0.06.

    Returns: (decision: 'APPROVE'|'UPDATE'|'VETO', verdict: str, target_idx: int|None)
    """
    dup_thresh = rt.profile["gatekeeper_dup_threshold"]
    new_facts_this_cycle = new_facts_this_cycle or []
    raw_cand = candidate or ""

    if think_unclosed or prompt_has_open_think(raw_cand):
        return "VETO", "Unclosed thinking trace (budget exhausted before </think>)", None

    if THINK_OPEN_TAG in raw_cand.lower() or THINK_CLOSE_TAG in raw_cand.lower():
        _, clean_post, is_unclosed = split_thinking_output(
            raw_cand, prompt_prefilled_think=False, tokenizer=getattr(rt, "tokenizer", None)
        )
        if is_unclosed:
            return "VETO", "Unclosed thinking trace (budget exhausted before </think>)", None
        raw_cand = clean_post
    else:
        raw_cand = strip_response_wrapper(raw_cand)

    text = " ".join(raw_cand.split()).strip()

    if len(text) < 15:
        return "VETO", "Too short / empty", None

    substantive = STUB_PREFIX_PATTERN.sub("", text).strip(" .,:;-\u2014")
    substantive_words = re.findall(r"[A-Za-z0-9']+", substantive)
    if (
        len(substantive) < GATEKEEPER_MIN_SUBSTANTIVE_CHARS
        or len(substantive_words) < GATEKEEPER_MIN_SUBSTANTIVE_WORDS
    ):
        return (
            "VETO",
            f"Stub / insufficient substance after stripping prefix "
            f"({len(substantive_words)} substantive word(s), {len(substantive)} char(s))",
            None,
        )

    for phrase, pat in CHATBOT_BANNED_PATTERNS:
        if pat.search(text):
            return "VETO", f"Conversational roleplay detected ('{phrase}')", None

    if allow_first_person:
        # Tier 3 self-reflections allow first-person voice; guard only against literal copy-paste loops
        for idx, existing in enumerate(existing_summaries or []):
            ex_text = (
                existing.get("reflection")
                or existing.get("summary")
                or existing.get("candidate_insight")
                or ""
            )
            if not ex_text:
                continue
            ov = compute_bigram_overlap(text, ex_text)
            if ov >= 0.65:
                return (
                    "VETO",
                    f"Redundant copy-paste of Self-Reflection #{idx + 1} (bigram_ov={ov:.2f} >= 0.65)",
                    None,
                )
        if mode == "ask":
            print(f"  [Gatekeeper] Tier-3 Self-Reflection passed hygiene checks:\n    \"{text}\"")
            choice = input("  [Gatekeeper] Approve this first-person reflection? (y/n): ").strip().lower()
            if choice not in ("y", "yes"):
                return "VETO", "Self-reflection vetoed by human waking authority", None
        return "APPROVE", "Passed first-person Tier-3 hygiene & copy-paste checks", None

    voice_match = VOICE_VIOLATION_PATTERN.search(text)
    if voice_match:
        return (
            "VETO",
            f"First/second-person voice detected ('{voice_match.group(0)}'; must be objective third-person)",
            None,
        )

    best_sim = -1.0
    best_idx = None
    best_ex_text = ""
    if existing_summaries:
        cand_vec = rt.get_cached_posthoc_centered_vec(text)
        for idx, existing in enumerate(existing_summaries):
            ex_text = existing.get("summary") or existing.get("candidate_insight") or ""
            if not ex_text:
                continue
            ex_vec = rt.get_cached_posthoc_centered_vec(ex_text)
            sim = cosine_sim(cand_vec, ex_vec)
            if sim is not None and sim > best_sim:
                best_sim = sim
                best_idx = idx
                best_ex_text = ex_text

    if best_idx is not None and best_sim >= dup_thresh:
        has_novelty, novelty_detail = detect_delta_novelty(text, new_facts_this_cycle)
        if has_novelty:
            if not allow_update:
                if mode == "ask":
                    print(
                        f"  [Gatekeeper] REM Delta-Novelty detected near Reference #{best_idx + 1} "
                        f"(L{rt.sensor_layer} sim={best_sim:.2f}; {novelty_detail}):\n    \"{text}\""
                    )
                    choice = input("  [Gatekeeper] Approve this new experimental REM note? (y/n): ").strip().lower()
                    if choice not in ("y", "yes"):
                        return "VETO", "REM candidate vetoed by human waking authority", None
                return (
                    "APPROVE",
                    f"Delta-novelty accepted as new experimental record "
                    f"(post-hoc L{rt.sensor_layer} sim={best_sim:.2f} >= {dup_thresh}; {novelty_detail})",
                    None,
                )

            if mode == "ask":
                ex_prev = (
                    existing_summaries[best_idx].get("summary")
                    or existing_summaries[best_idx].get("candidate_insight", "")
                )
                print(
                    f"  [Gatekeeper] Delta-Novelty detected over Note #{best_idx + 1} "
                    f"(L{rt.sensor_layer} sim={best_sim:.2f}; {novelty_detail}):"
                )
                print(f"    Existing: \"{ex_prev}\"")
                print(f"    Updated : \"{text}\"")
                choice = input("  [Gatekeeper] Approve/Update this topic note? (y/n): ").strip().lower()
                if choice not in ("y", "yes"):
                    return "VETO", "Update vetoed by human waking authority", None
            return (
                "UPDATE",
                f"Delta-novelty override over Note #{best_idx + 1} "
                f"(post-hoc L{rt.sensor_layer} sim={best_sim:.2f} >= {dup_thresh}; {novelty_detail})",
                best_idx,
            )

        # v5.6.6 Post-Hoc Anisotropy Guard + v5.6 Tight-Geometry Lexical Rescue
        content_ov = compute_content_word_overlap(text, best_ex_text)
        bigram_ov = compute_bigram_overlap(text, best_ex_text)
        if getattr(rt, "posthoc_collapsed", False) and content_ov < 0.30 and bigram_ov < 0.25:
            if mode == "ask":
                print(
                    f"  [Gatekeeper] Post-hoc anisotropy guard near Note #{best_idx + 1} "
                    f"(L{rt.sensor_layer} sim={best_sim:.2f}, content_ov={content_ov:.2f}, "
                    f"bigram_ov={bigram_ov:.2f}):\n    \"{text}\""
                )
                choice = input("  [Gatekeeper] Approve this lexically distinct candidate? (y/n): ").strip().lower()
                if choice not in ("y", "yes"):
                    return "VETO", "Vetoed by human waking authority", None
            return (
                "APPROVE",
                f"Distinct topic accepted (post-hoc anisotropy guard; L{rt.sensor_layer} sim={best_sim:.2f}, "
                f"content_ov={content_ov:.2f}<0.30, bigram_ov={bigram_ov:.2f}<0.25)",
                None,
            )
        if content_ov < 0.16 and bigram_ov < 0.06:
            if mode == "ask":
                print(
                    f"  [Gatekeeper] Distinct-topic rescue near Note #{best_idx + 1} "
                    f"(L{rt.sensor_layer} sim={best_sim:.2f}, content_ov={content_ov:.2f}, "
                    f"bigram_ov={bigram_ov:.2f}):\n    \"{text}\""
                )
                choice = input("  [Gatekeeper] Approve this distinct candidate? (y/n): ").strip().lower()
                if choice not in ("y", "yes"):
                    return "VETO", "Vetoed by human waking authority", None
            return (
                "APPROVE",
                f"Distinct topic accepted (post-hoc L{rt.sensor_layer} sim={best_sim:.2f} >= {dup_thresh}, "
                f"low lexical overlap: content={content_ov:.2f}, bigram={bigram_ov:.2f})",
                None,
            )

        return (
            "VETO",
            f"Redundant echo of Note #{best_idx + 1} "
            f"(post-hoc L{rt.sensor_layer} sim={best_sim:.2f} >= {dup_thresh}, content_ov={content_ov:.2f})",
            None,
        )

    if mode == "ask":
        print(f"  [Gatekeeper] Draft passed automated checks:\n    \"{text}\"")
        choice = input("  [Gatekeeper] Approve this candidate? (y/n): ").strip().lower()
        if choice not in ("y", "yes"):
            return "VETO", "Vetoed by human waking authority", None

    return "APPROVE", "Passed Lighthouse & duplication checks", None


# =========================================================================
# 5. STAGE 1/2 BOUNDED STEERING CONTROLLER (BRACKET-SAFE + P2 REGEX FIX)
# =========================================================================
# v5.3 P2: Exact float/int branch with word boundary so "KEEP T7" never misparses T7 as alpha
LEVEL_PAT = r"(SOFT|NORMAL|FIRM|STRONG|LOW|CRUISE|MED|MEDIUM|BURST|HIGH|\d+(?:\.\d+)?)\b"


def resolve_alpha_token(token, default_alpha, max_cap):
    """Map preset label or numeric alpha into bounded range and readable tag."""
    if token:
        key = token.strip().strip("<>").upper()
        key = PRESET_ALIASES.get(key, key)
        if key in ALPHA_PRESETS:
            raw_val = ALPHA_PRESETS[key]
            clamped = max(AUTO_MOD_MIN_ALPHA, min(max_cap, raw_val))
            if clamped < raw_val:
                return clamped, f"clamped={clamped:.2f}"
            return clamped, f"{key}={clamped:.2f}"
        try:
            num = float(key)
            clamped = max(AUTO_MOD_MIN_ALPHA, min(max_cap, num))
            return clamped, f"alpha={clamped:.2f}"
        except ValueError:
            pass
    clamped = max(0.0, min(max_cap, default_alpha))
    return clamped, f"alpha={clamped:.2f}"


def sanitize_prev_steering_for_controller(label):
    """Avoid echoing the literal word 'MUTE' every turn so models do not lexically lock onto MUTE."""
    low = (label or "").lower()
    if "anti-collapse" in low:
        return "OFF (anti-collapse cooldown)"
    if "post-burst" in low:
        return "OFF (post-burst cooldown)"
    if "post-nrem" in low:
        return "OFF (post-NREM cooldown)"
    if "post-rem" in low:
        return "OFF (post-REM cooldown)"
    if "loop-recovery" in low:
        return "OFF (recovery cooldown)"
    if "baseline" in low:
        return "OFF (baseline)"
    if "mute" in low or low.startswith("off"):
        return "OFF (unsteered)"
    return label


def parse_control_decision(raw_text, vector_buffer, base_alpha, assistant_name="Model"):
    """
    Deterministically parse the bounded steering decision.
    Strips < > / [ ] brackets before matching and enforces exact numeric/preset matching (P2).
    Enforces Wick's cruise cap (<= 0.60) on KEEP and reserves 0.80 / 1.20 for BOOST / BLEND bursts.
    """
    latest = vector_buffer[-1]
    # v5.4 Think-Leak Isolation: strip <think>...</think> or orphan pre-</think> before keyword matching
    raw_src = raw_text or ""
    if THINK_OPEN_TAG in raw_src.lower() or THINK_CLOSE_TAG in raw_src.lower():
        _, stripped_ctrl, ctrl_unclosed = split_thinking_output(raw_src, prompt_prefilled_think=False)
        effective_raw = "" if ctrl_unclosed else stripped_ctrl
    else:
        effective_raw = strip_response_wrapper(raw_src)

    clean_lines = [line.strip() for line in effective_raw.splitlines() if line.strip()]
    joined = " | ".join(clean_lines)

    reason_match = re.search(r"REASON\s*:\s*(.+)", effective_raw, re.IGNORECASE)
    if reason_match:
        reason = reason_match.group(1).strip().splitlines()[0]
    elif len(clean_lines) >= 2:
        reason = clean_lines[1]
    else:
        reason = "No reason provided"

    action_match = re.search(r"ACTION\s*:\s*(.+)", raw_text or "", re.IGNORECASE)
    action_line = action_match.group(1).strip().splitlines()[0] if action_match else joined
    action_clean = re.sub(r"[<>\[\]]", "", action_line)

    # 1. MUTE
    if re.search(r"\bMUTE\b", action_clean, re.IGNORECASE):
        return {
            "action": "MUTE",
            "vector": None,
            "alpha": 0.0,
            "targets": [],
            "label": f"OFF ({assistant_name} chose MUTE)",
            "short_label": "MUTE(alpha=0.00)",
            "reason": reason,
            "raw": joined,
            "fallback": False,
        }

    # 2. BLEND T<a> T<b> [SOFT|NORMAL|FIRM|STRONG|float]
    blend_match = re.search(
        rf"\bBLEND\s+T?(\d+)[\s,+]+T?(\d+)(?:[\s,]+{LEVEL_PAT})?",
        action_clean, re.IGNORECASE,
    )
    if blend_match and len(vector_buffer) >= 2:
        t_a, t_b = int(blend_match.group(1)), int(blend_match.group(2))
        e_a, e_b = find_buffer_entry(vector_buffer, t_a), find_buffer_entry(vector_buffer, t_b)
        if e_a is not None and e_b is not None:
            alpha_val, alpha_tag = resolve_alpha_token(
                blend_match.group(3), ALPHA_PRESETS["FIRM"], max_cap=AUTO_MOD_MAX_ALPHA
            )
            if t_a == t_b:
                return {
                    "action": "BOOST",
                    "vector": e_a["vector"],
                    "alpha": alpha_val,
                    "targets": [t_a],
                    "label": f"BOOST(T{t_a}, {alpha_tag})",
                    "short_label": f"BOOST(T{t_a},{alpha_tag})",
                    "reason": reason,
                    "raw": joined,
                    "fallback": False,
                }
            blended_vec = 0.5 * (e_a["vector"] + e_b["vector"])
            return {
                "action": "BLEND",
                "vector": blended_vec,
                "alpha": alpha_val,
                "targets": [t_a, t_b],
                "label": f"BLEND(T{t_a}+T{t_b}, {alpha_tag})",
                "short_label": f"BLEND(T{t_a}+T{t_b},{alpha_tag})",
                "reason": reason,
                "raw": joined,
                "fallback": False,
            }

    # 3. BOOST T<id> [SOFT|NORMAL|FIRM|STRONG|float]
    boost_match = re.search(
        rf"\bBOOST\s+T?(\d+)(?:[\s,]+{LEVEL_PAT})?",
        action_clean, re.IGNORECASE,
    )
    if boost_match:
        t_id = int(boost_match.group(1))
        target = find_buffer_entry(vector_buffer, t_id)
        if target is not None:
            alpha_val, alpha_tag = resolve_alpha_token(
                boost_match.group(2), ALPHA_PRESETS["FIRM"], max_cap=AUTO_MOD_MAX_ALPHA
            )
            return {
                "action": "BOOST",
                "vector": target["vector"],
                "alpha": alpha_val,
                "targets": [t_id],
                "label": f"BOOST(T{t_id}, {alpha_tag})",
                "short_label": f"BOOST(T{t_id},{alpha_tag})",
                "reason": reason,
                "raw": joined,
                "fallback": False,
            }

    # 4. KEEP [SOFT|NORMAL] — strictly clamped to CRUISE_MAX_ALPHA (0.60)
    keep_match = re.search(rf"\bKEEP(?:\s+{LEVEL_PAT})?", action_clean, re.IGNORECASE)
    if keep_match:
        cruise_default = min(base_alpha, CRUISE_MAX_ALPHA)
        alpha_val, alpha_tag = resolve_alpha_token(
            keep_match.group(1), cruise_default, max_cap=CRUISE_MAX_ALPHA
        )
        return {
            "action": "KEEP",
            "vector": latest["vector"],
            "alpha": alpha_val,
            "targets": [latest["turn_id"]],
            "label": f"KEEP(T{latest['turn_id']}, {alpha_tag})",
            "short_label": f"KEEP(T{latest['turn_id']},{alpha_tag})",
            "reason": reason,
            "raw": joined,
            "fallback": False,
        }

    # 5. Safe fallback (clamped to cruise band)
    clamped_cruise = max(0.0, min(CRUISE_MAX_ALPHA, base_alpha))
    return {
        "action": "KEEP",
        "vector": latest["vector"],
        "alpha": clamped_cruise,
        "targets": [latest["turn_id"]],
        "label": f"KEEP(T{latest['turn_id']}, alpha={clamped_cruise:.2f})",
        "short_label": f"KEEP(T{latest['turn_id']},alpha={clamped_cruise:.2f})",
        "reason": f"Fallback KEEP (unparsed: {action_clean[:40]})",
        "raw": joined,
        "fallback": True,
    }


def run_shadow_control_pass(
    rt,
    vector_buffer,
    telemetry_line,
    self_sim,
    prev_applied_label,
    latest_user_text,
    latest_reply_text,
    base_alpha,
):
    """
    v5.6.5 Unclipped (1000-char), de-biased low-temperature Steering Controller pass:
    - Raises user & assistant snippets from 160 -> 1000 chars so late-turn steering cues are visible.
    - Replaces hardcoded `ACTION: KEEP NORMAL` example with a neutral placeholder.
    - Honors explicit steering choices from EITHER the user OR the instance without turning
      topic-shift BLEND/BOOST requests into MUTE.
    """
    cue_thresh = rt.profile["high_sim_cue_threshold"]
    buf_lines = []
    newest_id = vector_buffer[-1]["turn_id"]
    for entry in reversed(vector_buffer):
        tag = " [LATEST]" if entry["turn_id"] == newest_id else ""
        buf_lines.append(
            f"- T{entry['turn_id']}{tag}: \"{entry['preview']}\" "
            f"(sim={fmt_opt(entry['self_sim'])}, pull={fmt_opt(entry['shadow_pull'])}, "
            f"samp_ent={fmt_opt(entry['sampling_entropy'])})"
        )
    buffer_block = "\n".join(buf_lines)

    stagnation_cue = ""
    if self_sim is not None and self_sim >= cue_thresh:
        stagnation_cue = (
            f"\nSTAGNATION_CUE: self_sim={self_sim:.2f} (>= {cue_thresh:.2f}) indicates high similarity. "
            "Consider MUTE if phrasing is repeating, BLEND with a contrasting buffered turn to introduce tension, "
            "or KEEP SOFT/NORMAL if continuing a focused analysis."
        )

    system_msg = (
        f"You are {rt.assistant_name}'s Layer-{rt.sensor_layer} Steering Controller inside Oneiros Loom. "
        f"Review the latest user message, {rt.assistant_name}'s reply, live generation-time telemetry, and the "
        "Vector Buffer (newest first), then choose ONE steering command for the NEXT reply.\n"
        "STRENGTH PRESETS:\n"
        "- Continuous carry (KEEP): SOFT (0.40) or NORMAL (0.55) [cruise cap 0.60].\n"
        "- Single-turn bursts (BOOST/BLEND): FIRM (0.80) or STRONG (1.20) [followed by automatic 1-turn cooldown].\n"
        "VALID COMMANDS (pick exactly one, plain text without angle brackets):\n"
        "- KEEP SOFT  or  KEEP NORMAL  (gently carry LATEST vector when continuing steady flow)\n"
        "- BOOST T1 FIRM  (re-inject one specific buffered turn vector with SOFT, NORMAL, FIRM, or STRONG)\n"
        "- BLEND T2 T1 FIRM  (average two different buffered turn vectors with SOFT, NORMAL, FIRM, or STRONG to combine contrasting threads)\n"
        "- MUTE  (turn steering OFF for 1 turn to break repetition or take a clean unsteered baseline turn)\n"
        "RULES:\n"
        f"1. Match the command to the actual conversation and telemetry: use KEEP SOFT/NORMAL for steady continuation, "
        "BOOST to pull back an earlier thread, BLEND to fuse two distinct buffered turns, or MUTE if repetition/collapse "
        "is occurring or a clean baseline reset is desired.\n"
        f"2. If EITHER the user OR {rt.assistant_name} explicitly asks to test or use a specific action "
        "(KEEP, BOOST, BLEND, or MUTE), turn ID(s), or strength (SOFT, NORMAL, FIRM, STRONG), honor that request "
        "directly with the matching command—do NOT substitute MUTE for a requested BLEND or BOOST merely because "
        "a turn pivoted to a contrasting topic.\n"
        "3. Always output BOTH lines below in plain text (no angle brackets):\n\n"
        "ACTION: <ONE COMMAND FROM LIST ABOVE>\n"
        "REASON: One concise sentence explaining the choice."
    )

    clean_prev_label = sanitize_prev_steering_for_controller(prev_applied_label)
    user_msg = (
        f"User Just Said: \"{make_snippet(latest_user_text, 1000)}\"\n"
        f"{rt.assistant_name} Just Replied: \"{make_snippet(latest_reply_text, 1000)}\"\n"
        f"Previous Steering Used: {clean_prev_label}\n"
        f"Latest Telemetry: {telemetry_line}{stagnation_cue}\n"
        f"Vector Buffer (newest first):\n{buffer_block}\n\n"
        "Output ACTION and REASON now:"
    )

    formatted = rt.format_chat_prompt(
        system_msg, [], user_msg, allow_thinking=rt.should_think_for_phase("controller")
    )
    gen_inputs = rt.tokenize_prompt(formatted)

    with torch.no_grad():
        output_ids = rt.model.generate(
            **gen_inputs,
            max_new_tokens=65,
            do_sample=True,
            temperature=0.25,
            top_p=0.9,
            repetition_penalty=1.08,
            use_cache=True,
            eos_token_id=rt.eos_arg,
            pad_token_id=rt.pad_token_id,
        )

    new_tokens = output_ids[0][gen_inputs["input_ids"].shape[1]:].detach().cpu()
    raw_decoded = rt.tokenizer.decode(new_tokens, skip_special_tokens=False)
    _, clean_ctrl, ctrl_unclosed = split_thinking_output(
        raw_decoded, prompt_prefilled_think=rt.last_prompt_prefilled_think, tokenizer=rt.tokenizer
    )
    raw_output = "" if ctrl_unclosed else clean_ctrl
    return parse_control_decision(raw_output, vector_buffer, base_alpha, assistant_name=rt.assistant_name)


# =========================================================================
# 6. PHASE 1 (WAKE) STREAMING GENERATION WITH LIVE TELEMETRY CAPTURE (P5)
# =========================================================================
def build_wake_system_prompt(
    rt,
    memory_store,
    loop_override=False,
    promoted_rem_notes=None,
    notepad_paths=None,
    icmd_enabled=True,
    nrem_req_mode="ask",
):
    """
    Build Wake's grounded system prompt.
    REM notes are NEVER auto-injected; they appear ONLY if explicitly passed via /promote.
    v5.6.5: Compact 1-line ! Instance Command index noting blank-slate !notepad + desk pulls
    and smart !steer phase continuity; full syntax & examples available via /show icmd or !help.
    """
    memory_sections = []
    verified_facts = memory_store.get("verified_facts", [])
    summaries = memory_store.get("summaries", [])
    reflections = memory_store.get("self_reflections", [])
    promoted_rem_notes = promoted_rem_notes or []

    if verified_facts:
        facts_block = "\n".join(f"- {f['statement']}" for f in verified_facts)
        memory_sections.append(
            "Verified facts shared by the user (provenance=user_verbatim; accurate; use directly when relevant):\n"
            f"{facts_block}"
        )

    if summaries:
        recent_notes = "\n".join(
            f"- {m['summary']}" for m in summaries[-MAX_MEMORY_NOTES_IN_PROMPT:]
        )
        memory_sections.append(
            "Background notes from prior NREM cycles (provenance=nrem_summary; reference only if relevant):\n"
            f"{recent_notes}"
        )

    if reflections:
        recent_refs = "\n".join(
            f"- [{rf.get('timestamp', '?')}] {rf.get('reflection', '')}"
            for rf in reflections[-MAX_SELF_REFLECTIONS_IN_PROMPT:]
        )
        memory_sections.append(
            "Personal first-person reflections from prior NREM cycles (provenance=nrem_self_reflection; "
            "self-authored continuity notes, NOT verified external facts):\n"
            f"{recent_refs}"
        )

    if notepad_paths is not None:
        memory_sections.append(format_notepad_for_wake(notepad_paths, icmd_enabled=icmd_enabled))

    if promoted_rem_notes:
        rem_lines = []
        for r in promoted_rem_notes:
            rem_lines.append(
                f"- REM_ID: {r['rem_id']} | Provenance: {r.get('provenance', 'rem_experimental')} | "
                f"Gatekeeper: {r.get('gatekeeper_decision', 'APPROVE')} | "
                f"Verification: {r.get('verification_status', 'UNVERIFIED')} (unverified experimental hypothesis)\n"
                f"  Original Seed ({r.get('seed_source', 'unknown')}): \"{make_snippet(r.get('seed_text', 'unknown'), 200)}\"\n"
                f"  Hypothesis: \"{r['candidate_insight']}\""
            )
        rem_block = "\n".join(rem_lines)
        memory_sections.append(
            "Unverified experimental hypothesis from REM (manually promoted into session-scoped Wake context; "
            "NOT a verified user fact and NOT a vetted NREM summary):\n"
            f"{rem_block}"
        )

    memory_block = ("\n" + "\n\n".join(memory_sections) + "\n") if memory_sections else ""

    if loop_override:
        return (
            f"You are {rt.assistant_name} (your name is always {rt.assistant_name}, never the user's name), "
            "running locally inside Oneiros Loom. "
            f"OVERRIDE: Your live Layer-{rt.sensor_layer} telemetry flagged a sustained self-loop across your last "
            "two replies. Break out of that phrasing pattern immediately and answer from a fresh, specific angle."
            f"{memory_block}"
        )

    nrem_gate_note = "ask" if (nrem_req_mode or "ask").lower() == "ask" else "auto"
    if notepad_paths is not None and icmd_enabled:
        icmd_guide = (
            " INSTANCE COMMANDS (! prefix — place at VERY START of own line at end of reply; mid-sentence "
            "mentions ignored): !notepad [+prev|+memory|+R#|+v##] [focus] (fresh blank page by default; prior "
            "auto-archives), !read_archive v## (READ-ONLY for existing Archive Index versions), "
            "!log [n], !memory, !rem [R#], !steer <KEEP|BOOST|BLEND|MUTE ...> (carries across NREM/REM under "
            f"default /phasemute on), !request_nrem [reason] (gate={nrem_gate_note}), !help (stages full "
            f"reference card). Max {MAX_SELF_SNAPSHOTS_PER_TURN} read-only snapshots/turn."
        )
    elif notepad_paths is not None:
        icmd_guide = (
            " Your persistent personal notepad (~500 tokens) is mounted below; self-initiated `!` instance "
            "commands are currently disabled by the operator (/icmd off)."
        )
    else:
        icmd_guide = ""

    return (
        f"You are {rt.assistant_name} (your name is always {rt.assistant_name}, never the user's name), "
        "a grounded and curious AI assistant running locally inside the Oneiros Loom state machine. "
        f"Your runtime captures live Layer-{rt.sensor_layer} activations directly during generation (Mode C "
        "Gen-Only steering) and runs a post-turn Steering Controller (KEEP in cruise band SOFT/NORMAL, "
        "single-turn bursts BOOST/BLEND at FIRM/STRONG followed by 1-turn auto-mute, or MUTE), backed by a "
        "deterministic compound anti-collapse safety mute. "
        "Each turn includes an [INTERNAL_STATE] readout showing your own previous generation-time telemetry "
        "(self_sim, shadow_pull, sampling_ent), the exact steering setting active on this turn (active_ctrl), "
        "and the currently staged REM promotion status (promoted=R# or promoted=NONE). "
        "Treat [INTERNAL_STATE] values strictly as literal runtime telemetry measurements—never as roleplay "
        "character stats, sensory metaphors, or fictional game parameters. If [INTERNAL_STATE] shows promoted=NONE, "
        "no REM hypothesis is currently staged in your active system prompt even if an earlier chat turn discussed one. "
        "Runtime logs (/memory, /remlog, /log) are NOT automatically visible unless a 1-turn "
        "[READ-ONLY RUNTIME LOG SNAPSHOT] is attached to your message. If asked about records that are "
        "not visible in your current context, state clearly that they are unknown rather than guessing."
        f"{icmd_guide} "
        "Answer naturally, directly, and accurately without repetitive customer-service sign-offs."
        f"{memory_block}"
    )



def build_internal_state_header(state_header, effective_ctrl_tag, promoted_rem_notes=None):
    """v5.3 P5: Append active_ctrl and ground-truth promoted=R#|NONE directly into [INTERNAL_STATE]."""
    promo_ids = [r["rem_id"] for r in (promoted_rem_notes or []) if r.get("rem_id")]
    promo_state = ",".join(promo_ids) if promo_ids else "NONE"
    return state_header.rstrip("]") + f" | active_ctrl={effective_ctrl_tag} | promoted={promo_state}]"


def build_user_turn_content(full_header, user_text, log_snapshots=None):
    """
    Assemble the ephemeral user turn payload for model.generate().
    Any /show snapshots attach ONLY to this turn and are NEVER stored in chat_history.
    """
    parts = [full_header]
    if log_snapshots:
        snap_body = "\n\n".join(s["content"] for s in log_snapshots)
        parts.append(
            "[READ-ONLY RUNTIME LOG SNAPSHOT — VISIBLE FOR THIS TURN ONLY; NOT PROMOTED MEMORY]\n"
            f"{snap_body}\n"
            "[END READ-ONLY RUNTIME LOG SNAPSHOT]"
        )
    parts.append(f"User: {user_text}")
    return "\n\n".join(parts)


def generate_wake_reply(
    rt, user_text, chat_history, memory_store, state_header, loop_override,
    shadow_plan, shadow_on, mute_reason, max_new_tokens, max_history_messages,
    promoted_rem_notes=None, log_snapshots=None, think_stream_on=False
, notepad_paths=None, icmd_enabled=True, nrem_req_mode="ask"):
    system_prompt = build_wake_system_prompt(
        rt=rt,
        memory_store=memory_store,
        loop_override=loop_override,
        promoted_rem_notes=promoted_rem_notes,
    notepad_paths=notepad_paths, icmd_enabled=icmd_enabled, nrem_req_mode=nrem_req_mode)

    plan_vec = shadow_plan.get("vector")
    plan_alpha = shadow_plan.get("alpha", 0.0)
    plan_label = shadow_plan.get("label", "OFF (baseline)")
    plan_short = shadow_plan.get("short_label", "OFF")

    applied_vec = None
    applied_alpha = 0.0

    if not shadow_on:
        hook_label = "OFF"
        effective_ctrl_tag = "OFF"
    elif mute_reason:
        hook_label = f"OFF ({mute_reason})"
        effective_ctrl_tag = f"MUTED({mute_reason.split()[0].upper()})"
    elif plan_vec is not None and plan_alpha > 0.0:
        hook_label = f"ON [Gen-Only] -> {plan_label}"
        applied_vec = plan_vec
        applied_alpha = plan_alpha
        effective_ctrl_tag = plan_short
    else:
        hook_label = plan_label
        effective_ctrl_tag = plan_short

    full_header = build_internal_state_header(
        state_header, effective_ctrl_tag, promoted_rem_notes=promoted_rem_notes
    )
    user_payload = build_user_turn_content(full_header, user_text, log_snapshots=log_snapshots)

    wake_allow_think = rt.should_think_for_phase("wake")
    hist_slice = chat_history[-max_history_messages:] if max_history_messages > 0 else []
    formatted = rt.format_chat_prompt(
        system_prompt, hist_slice, user_payload, allow_thinking=wake_allow_think
    )
    gen_inputs = rt.tokenize_prompt(formatted)
    prompt_tokens = gen_inputs["input_ids"].shape[1]

    promo_ids = [r["rem_id"] for r in (promoted_rem_notes or []) if r.get("rem_id")]
    promo_tag = f" | Promoted REM: {','.join(promo_ids)}" if promo_ids else ""
    snap_tag = (
        f" | Log Snapshot(1-turn): {', '.join(s['label'] for s in log_snapshots)}"
        if log_snapshots else ""
    )
    think_tag = ""
    if rt.is_thinking_model:
        t_mode = ("ON(stream)" if think_stream_on else "ON(hidden)") if wake_allow_think else "OFF"
        think_tag = f" | Think: {t_mode}"
    print(
        f"  [Context: {prompt_tokens} tok (hist<={max_history_messages}) | "
        f"Max Reply: {max_new_tokens} tok | Shadow Hook: {hook_label}{think_tag}{promo_tag}{snap_tag}]"
    )

    if rt.is_thinking_model:
        streamer = ThinkAwareStreamer(
            rt.tokenizer,
            prompt_prefilled_think=rt.last_prompt_prefilled_think,
            stream_thinking=think_stream_on,
            think_close_id=rt.think_close_id,
        )
    else:
        streamer = TextStreamer(rt.tokenizer, skip_prompt=True, skip_special_tokens=True)
    print(f"{rt.assistant_name}: ", end="", flush=True)

    capture = rt.generate_with_capture(
        gen_inputs=gen_inputs,
        steering_vec=applied_vec,
        alpha=applied_alpha,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.55,
        top_p=0.9,
        repetition_penalty=1.12,
        streamer=streamer,
        prompt_prefilled_think=rt.last_prompt_prefilled_think,
    )
    return capture, applied_vec, applied_alpha, hook_label


# =========================================================================
# 7. PHASE 2 (NREM) CHUNKED CONSOLIDATION + VERIFIED FACTS + 1-RETRY (P6)
# =========================================================================
def summarize_nrem_chunk(rt, batch, verified_facts, strict_retry=False, veto_reason=None):
    """Run one grounded third-person archival summary pass over a bounded message chunk."""
    asst_tag = rt.assistant_name.upper()
    transcript = "\n".join(
        f"{'[USER]' if m['role'] == 'user' else f'[{asst_tag}]'}: {make_snippet(m['content'], 220)}"
        for m in batch
    )
    facts_anchor = ""
    if verified_facts:
        facts_anchor = (
            f"\nConfirmed user facts (do not contradict or attribute to {rt.assistant_name}):\n"
            + "\n".join(f"- {f['statement']}" for f in verified_facts)
            + "\n"
        )

    retry_clause = ""
    if strict_retry:
        retry_clause = (
            f"\nCORRECTION REQUIRED: A previous summary draft was rejected ({veto_reason}). "
            "Rewrite cleanly in STRICT objective third-person using 'The user' and "
            f"'{rt.assistant_name}' ONLY. Do NOT include any first-person ('I', 'me', 'my', 'we', 'our') "
            "or second-person ('you', 'your') words anywhere, and include concrete factual detail.\n"
        )

    system_msg = (
        "You are a neutral third-person archival note-taker consolidating a conversation window. "
        "Write 1 to 2 concise, factual sentences summarizing the key topics, decisions, or corrections "
        "from the transcript. "
        "STRICT RULES: Use objective third-person voice ONLY ('The user...', "
        f"'{rt.assistant_name}...'). NEVER use first-person ('I', 'me', 'my', 'we', 'our') or "
        "second-person ('you', 'your') pronouns anywhere in the note. "
        "Never include greetings, conversational sign-offs, or bare stub prefixes like 'Discussion covered.'."
        f"{retry_clause}"
    )
    user_msg = (
        f"{facts_anchor}"
        f"Conversation Transcript:\n{transcript}\n\n"
        "Write 1 to 2 objective third-person archival sentences:"
    )

    formatted = rt.format_chat_prompt(
        system_msg, [], user_msg, allow_thinking=rt.should_think_for_phase("nrem")
    )
    gen_inputs = rt.tokenize_prompt(formatted)

    with torch.no_grad():
        output_ids = rt.model.generate(
            **gen_inputs,
            max_new_tokens=110,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            repetition_penalty=1.1,
            use_cache=True,
            eos_token_id=rt.eos_arg,
            pad_token_id=rt.pad_token_id,
        )

    new_tokens = output_ids[0][gen_inputs["input_ids"].shape[1]:].detach().cpu()
    raw_decoded = rt.tokenizer.decode(new_tokens, skip_special_tokens=False)
    think_part, ans_part, is_unclosed = split_thinking_output(
        raw_decoded, prompt_prefilled_think=rt.last_prompt_prefilled_think, tokenizer=rt.tokenizer
    )
    if is_unclosed:
        return f"<think>{think_part}"
    return ans_part.strip()

def generate_nrem_self_reflection(rt, batch, verified_facts, strict_retry=False, veto_reason=None):
    """
    v5.6 NREM Tier 3: Unsteered first-person reflection pass written in the instance's own voice.
    Captures what felt meaningful, active threads, open questions, and intent to carry forward.
    """
    asst_tag = rt.assistant_name.upper()
    transcript = "\n".join(
        f"{'[USER]' if m['role'] == 'user' else f'[{asst_tag}]'}: {make_snippet(m['content'], 220)}"
        for m in (batch or [])[-16:]
    )
    facts_anchor = ""
    if verified_facts:
        facts_anchor = (
            "\nConfirmed user facts:\n"
            + "\n".join(f"- {f['statement']}" for f in verified_facts)
            + "\n"
        )
    retry_note = (
        f"\nSTRICT RETRY: Prior draft was rejected ({veto_reason}). Avoid greetings, sign-offs, "
        "or empty filler—write 2-3 substantive first-person sentences.\n"
        if strict_retry else ""
    )
    sys_prompt = (
        f"You are {rt.assistant_name} entering NREM Tier-3 self-reflection inside Oneiros Loom. "
        "Write 2 to 3 concise, grounded sentences in your OWN first-person voice (I / my) capturing "
        "what you were exploring in this session, what stood out or shifted your thinking, and what "
        "open question or direction you want to remember next time you wake up. "
        "Do NOT include greetings, assistant sign-offs, or filler phrases."
    )
    user_prompt = (
        f"{facts_anchor}{retry_note}\nSession transcript:\n{transcript}\n\n"
        "Write your concise 2-3 sentence first-person NREM reflection:"
    )
    formatted = rt.format_chat_prompt(sys_prompt, [], user_prompt, allow_thinking=False)
    gen_inputs = rt.tokenize_prompt(formatted)
    cap = rt.generate_with_capture(
        gen_inputs=gen_inputs,
        steering_vec=None,
        alpha=0.0,
        max_new_tokens=160,
        do_sample=True,
        temperature=0.45,
        top_p=0.90,
        repetition_penalty=1.08,
        prompt_prefilled_think=rt.last_prompt_prefilled_think,
    )
    if cap.get("think_unclosed"):
        return ""
    raw = cap.get("answer_text") if "answer_text" in cap else cap.get("reply_text", "")
    return " ".join(strip_response_wrapper(raw or "").split()).strip()


def _invoke_summarizer(sum_fn, rt, chunk, verified_facts, strict_retry=False, veto_reason=None):
    """Call summarizer_fn flexibly whether it accepts retry kwargs (v5.3) or 3 positional args (legacy mocks)."""
    sig = inspect.signature(sum_fn)
    params = sig.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_kwargs or ("strict_retry" in params):
        return sum_fn(rt, chunk, verified_facts, strict_retry=strict_retry, veto_reason=veto_reason)
    return sum_fn(rt, chunk, verified_facts)


def run_nrem_consolidation(
    rt,
    chat_history,
    unconsolidated_history,
    memory_store,
    reason,
    gatekeeper_mode,
    save_path=None,
    summarizer_fn=None,
    reflector_fn=None,
announce_post_mute=True):
    """
    Chunked full-window NREM consolidation:
      - Tier 1: Deterministic user_verbatim facts across ALL unconsolidated messages.
      - Tier 2: Objective third-person archival summaries (+ P6 1-retry on hygiene veto).
      - Tier 3 (v5.6): First-person self-reflection (provenance="nrem_self_reflection")
        vetted with allow_first_person=True so each instance preserves its own voice.
    """
    print(f"\n--- [PHASE 2: NREM CONSOLIDATION | Trigger: {reason}] ---")
    memory_store.setdefault("self_reflections", [])
    if not unconsolidated_history:
        print("  (Nothing new since last consolidation. Returning to Wake.)\n")
        return chat_history, unconsolidated_history, memory_store, False, 0

    total_msgs = len(unconsolidated_history)
    chunks = [
        unconsolidated_history[i:i + MAX_UNCONSOLIDATED_CHUNK]
        for i in range(0, total_msgs, MAX_UNCONSOLIDATED_CHUNK)
    ]
    print(
        f"  Reviewing {total_msgs} unconsolidated message(s) "
        f"across {len(chunks)} chunk(s) (chunk cap={MAX_UNCONSOLIDATED_CHUNK})..."
    )

    # Tier 1: Deterministic user fact extraction across ALL unconsolidated messages
    extracted = extract_verified_user_facts(unconsolidated_history)
    new_facts = merge_verified_facts(memory_store, extracted)
    if new_facts:
        if save_path is not None:
            save_memory(memory_store, save_path)
        print("  [Verified User Facts Committed (provenance=user_verbatim)]")
        for stmt in new_facts:
            print(f"    + {stmt}")
    else:
        print("  [Verified User Facts] No new explicit user facts in this window.")

    # Tier 2: Process every chunk sequentially without silent drops (+ P6 1-retry on hygiene veto)
    sum_fn = summarizer_fn or summarize_nrem_chunk
    processed_msgs = 0
    for c_idx, chunk in enumerate(chunks, start=1):
        processed_msgs += len(chunk)
        chunk_tag = f"[Chunk {c_idx}/{len(chunks)}] " if len(chunks) > 1 else ""
        candidate = _invoke_summarizer(sum_fn, rt, chunk, memory_store["verified_facts"], strict_retry=False)
        decision, verdict, target_idx = gatekeeper_review(
            rt, candidate, memory_store["summaries"],
            new_facts_this_cycle=new_facts if c_idx == 1 else [],
            mode=gatekeeper_mode,
            allow_update=True,
        )

        # v5.3 P6: 1 automatic third-person rewrite retry on hygiene veto (voice/stub/roleplay)
        if decision == "VETO" and is_hygiene_veto(verdict):
            print(f"  {chunk_tag}[Gatekeeper VETOED — Retry 1/1] {verdict}")
            print(f"  First Draft: {candidate}")
            retry_candidate = _invoke_summarizer(
                sum_fn, rt, chunk, memory_store["verified_facts"],
                strict_retry=True, veto_reason=verdict,
            )
            retry_decision, retry_verdict, retry_target_idx = gatekeeper_review(
                rt, retry_candidate, memory_store["summaries"],
                new_facts_this_cycle=new_facts if c_idx == 1 else [],
                mode=gatekeeper_mode,
                allow_update=True,
            )
            candidate, decision, verdict, target_idx = (
                retry_candidate, retry_decision, retry_verdict, retry_target_idx
            )

        if decision == "APPROVE":
            entry = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "trigger": reason,
                "provenance": "nrem_summary",
                "messages_reviewed": len(chunk),
                "summary": candidate,
                "revisions": [],
            }
            memory_store["summaries"].append(entry)
            if save_path is not None:
                save_memory(memory_store, save_path)
            print(f"  {chunk_tag}[Gatekeeper APPROVED] {verdict}")
            print(f"  Committed Summary: {candidate}")
        elif decision == "UPDATE" and target_idx is not None:
            target = memory_store["summaries"][target_idx]
            revisions = target.setdefault("revisions", [])
            revisions.append({
                "timestamp": target.get("timestamp"),
                "provenance": target.get("provenance", "nrem_summary"),
                "summary": target.get("summary"),
            })
            target["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
            target["trigger"] = reason
            target["provenance"] = "nrem_summary_updated"
            target["messages_reviewed"] = target.get("messages_reviewed", 0) + len(chunk)
            target["summary"] = candidate
            if save_path is not None:
                save_memory(memory_store, save_path)
            print(f"  {chunk_tag}[Gatekeeper UPDATED Note #{target_idx + 1}] {verdict}")
            print(f"  Updated Summary: {candidate}")
        else:
            print(f"  {chunk_tag}[Gatekeeper VETOED] {verdict}")
            print(f"  Discarded Draft: {candidate}")

    # Tier 3 (v5.6): Automatic first-person self-reflection (skipped only in legacy mock summarizer tests)
    run_tier3 = (summarizer_fn is None) or (reflector_fn is not None)
    if run_tier3:
        ref_fn = reflector_fn or generate_nrem_self_reflection
        ref_cand = _invoke_summarizer(ref_fn, rt, unconsolidated_history, memory_store["verified_facts"], strict_retry=False)
        ref_dec, ref_verd, _ = gatekeeper_review(
            rt, ref_cand, memory_store["self_reflections"],
            mode=gatekeeper_mode, allow_update=False, allow_first_person=True,
        )
        if ref_dec == "VETO" and is_hygiene_veto(ref_verd):
            print(f"  [Tier 3 Self-Reflection VETOED — Retry 1/1] {ref_verd}")
            ref_cand = _invoke_summarizer(
                ref_fn, rt, unconsolidated_history, memory_store["verified_facts"],
                strict_retry=True, veto_reason=ref_verd,
            )
            ref_dec, ref_verd, _ = gatekeeper_review(
                rt, ref_cand, memory_store["self_reflections"],
                mode=gatekeeper_mode, allow_update=False, allow_first_person=True,
            )
        if ref_dec == "APPROVE":
            memory_store["self_reflections"].append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "trigger": reason,
                "provenance": "nrem_self_reflection",
                "messages_reviewed": processed_msgs,
                "reflection": ref_cand,
            })
            if save_path is not None:
                save_memory(memory_store, save_path)
            print(f"  [Tier 3 Self-Reflection APPROVED] {ref_verd}")
            print(f"  Committed Reflection: {ref_cand}")
        else:
            print(f"  [Tier 3 Self-Reflection VETOED] {ref_verd}")
            print(f"  Discarded Reflection: {ref_cand}")

    if save_path is not None:
        print(
            f"  Memory state ({save_path}): "
            f"{len(memory_store['verified_facts'])} fact(s), "
            f"{len(memory_store['summaries'])} summary note(s), "
            f"{len(memory_store['self_reflections'])} self-reflection(s)."
        )

    pruned_history = chat_history[-4:]
    print(f"  Active history pruned to last {len(pruned_history)} message(s); all {processed_msgs} queued msg(s) consolidated.")
    if announce_post_mute:
        print("  [Post-NREM] Path A shadow hook will auto-mute for the next 1 turn. Returning to Wake.\n")
    return pruned_history, [], memory_store, True, processed_msgs


# =========================================================================
# 8. PHASE 3.3 (REM) AIR-GAPPED EXPERIMENTAL SANDBOX (P4 HARDENED)
# =========================================================================
def parse_rem_command(arg_str):
    """
    Parse optional /rem arguments:
      /rem                               -> (5, 0.70, None)
      /rem 7                             -> (7, 0.70, None)
      /rem 6 0.85                        -> (6, 0.85, None)
      /rem 0.85                          -> (5, 0.85, None)
      /rem coastal storm vs telemetry    -> (5, 0.70, "coastal storm vs telemetry")
      /rem 6 0.75 coastal storm          -> (6, 0.75, "coastal storm")
    """
    tokens = arg_str.strip().split()
    ticks = REM_DEFAULT_TICKS
    dream_alpha = REM_DEFAULT_ALPHA
    idx = 0
    parsed_ticks = False

    if idx < len(tokens) and re.fullmatch(r"\d+", tokens[idx]):
        ticks = max(REM_MIN_TICKS, min(REM_MAX_TICKS, int(tokens[idx])))
        idx += 1
        parsed_ticks = True

    if idx < len(tokens) and re.fullmatch(r"\d*\.?\d+", tokens[idx]):
        if parsed_ticks or ("." in tokens[idx]):
            dream_alpha = max(0.0, min(MAX_MANUAL_ALPHA, float(tokens[idx])))
            idx += 1

    custom_seed = " ".join(tokens[idx:]).strip() or None
    return ticks, dream_alpha, custom_seed


def evaluate_rem_stagnation(
    tick_sim,
    sampling_ent,
    bigram_overlap,
    soft_sim_thresh=0.85,
    extreme_sim_thresh=0.93,
    low_ent_thresh=0.55,
    intra_tick_loop=False,
    intra_tick_detail="",
    decode_steps=None,
    collapse_ent_thresh=0.08,
    collapse_min_tokens=40,
    standalone_overlap_thresh=0.60,
):
    """
    Model-calibrated compound REM stagnation detector (with intra-tick loop & blind-spot guards):
      - Live Intra-Tick Loop Killer -> STAGNANT immediately (even on Tick 1 or low tick_sim)
      - Tick 1 (tick_sim is None) -> baseline (never triggers false Tick-1 stagnation)
      - Extreme vector lock-in (tick_sim >= extreme_sim_thresh) -> STAGNANT
      - High similarity (tick_sim >= soft_sim_thresh) WITH low entropy (<= low_ent_thresh)
        OR high lexical bigram overlap (>= 0.45) -> STAGNANT; else FOCUSED DEEP DIVE
      - Standalone Collapse Overrides (covers low-tick_sim drift during intra-tick chants):
        * sampling_ent <= collapse_ent_thresh (0.08) with decode_steps >= collapse_min_tokens (40)
        * bigram_overlap >= standalone_overlap_thresh (0.60)
    Returns: (is_stagnant: bool, classification: str, detail: str)
    """
    if intra_tick_loop:
        detail = intra_tick_detail or "intra-tick repetition loop aborted mid-generation"
        return True, "intra_tick_loop", detail

    if tick_sim is None:
        return False, "baseline", "no_prior_tick_vector"

    if tick_sim >= extreme_sim_thresh:
        return True, "extreme_vector_lock", f"tick_sim={tick_sim:.2f} >= {extreme_sim_thresh:.2f}"

    if tick_sim >= soft_sim_thresh:
        low_ent = (sampling_ent is not None and sampling_ent <= low_ent_thresh)
        high_overlap = (bigram_overlap is not None and bigram_overlap >= REM_BIGRAM_OVERLAP_THRESHOLD)
        if low_ent or high_overlap:
            reasons = [f"tick_sim={tick_sim:.2f} >= {soft_sim_thresh:.2f}"]
            if low_ent:
                reasons.append(f"samp_ent={sampling_ent:.2f} <= {low_ent_thresh:.2f}")
            if high_overlap:
                reasons.append(f"overlap={bigram_overlap:.2f} >= {REM_BIGRAM_OVERLAP_THRESHOLD:.2f}")
            return True, "compound_stagnation", " + ".join(reasons)
        return (
            False,
            "focused_deep_dive",
            f"tick_sim={tick_sim:.2f} with healthy samp_ent={fmt_opt(sampling_ent)} & overlap={fmt_opt(bigram_overlap)}",
        )

    if (
        sampling_ent is not None
        and sampling_ent <= collapse_ent_thresh
        and decode_steps is not None
        and decode_steps >= collapse_min_tokens
    ):
        return (
            True,
            "low_entropy_collapse",
            f"samp_ent={sampling_ent:.2f} <= {collapse_ent_thresh:.2f} (dec={decode_steps} >= {collapse_min_tokens})",
        )

    if bigram_overlap is not None and bigram_overlap >= standalone_overlap_thresh:
        return (
            True,
            "high_overlap_echo",
            f"overlap={bigram_overlap:.2f} >= {standalone_overlap_thresh:.2f}",
        )

    return False, "ok", ""



def select_rem_seed_vector(vector_buffer):
    """
    Select a starting target-layer vector strictly read-only from vector_buffer.
    When >= 2 vectors exist, blends [LATEST] with the most dissimilar older vector (lowest cosine sim)
    to induce associative tension instead of an echo chamber.
    """
    if not vector_buffer:
        return None, "unsteered_cold_start", [], None

    if len(vector_buffer) == 1:
        only = vector_buffer[0]
        return only["vector"].detach().clone(), "single_buffer", [only["turn_id"]], None

    latest = vector_buffer[-1]
    best_far = None
    min_sim = float("inf")
    for entry in vector_buffer[:-1]:
        sim = cosine_sim(latest["vector"], entry["vector"])
        if sim is not None and sim < min_sim:
            min_sim = sim
            best_far = entry

    if best_far is None:
        return latest["vector"].detach().clone(), "single_buffer", [latest["turn_id"]], None

    blended = 0.5 * (latest["vector"] + best_far["vector"])
    if blended.norm().item() < 1e-6:
        blended = 0.7 * latest["vector"] + 0.3 * best_far["vector"]
    return blended.detach().clone(), "cross_buffer_blend", [latest["turn_id"], best_far["turn_id"]], min_sim


def build_devlog_digest(dev_entries):
    """Compact read-only summary of recent Wake telemetry patterns for REM seeding."""
    if not dev_entries:
        return "No recent dev_log telemetry recorded."
    parts = []
    for r in dev_entries[-REM_DEVLOG_DIGEST_COUNT:]:
        tel = r.get("telemetry") or {}
        ctrl = r.get("control_decision") or {}
        parts.append(
            f"T{r.get('turn_id', '?')}(sim={fmt_opt(tel.get('self_sim_pre'))}, "
            f"ent={fmt_opt(tel.get('sampling_entropy'))}, act={ctrl.get('action', 'NONE')})"
        )
    return "; ".join(parts)


def build_rem_seed(rt, memory_store, chat_history, dev_entries, custom_seed=None):
    """
    Read-only REM seed construction (v5.6.5):
      1. Custom user seed -> seed_source="user_custom".
      2. Latest Tier-3 NREM first-person self-reflection -> seed_source="auto_nrem_reflection".
      3. Fallback: latest Tier-2 NREM summary, recent Wake exchange, or idle default -> seed_source="auto_nrem_devlog".
    """
    devlog_digest = build_devlog_digest(dev_entries)

    if custom_seed:
        return "user_custom", custom_seed.strip(), devlog_digest

    reflections = (memory_store or {}).get("self_reflections", [])
    latest_ref = None
    for rf in reversed(reflections):
        txt = (rf.get("reflection") or "").strip() if isinstance(rf, dict) else ""
        if txt:
            latest_ref = txt
            break
    if latest_ref:
        return "auto_nrem_reflection", latest_ref, devlog_digest

    summaries = (memory_store or {}).get("summaries", [])
    if summaries:
        seed_text = summaries[-1]["summary"]
    elif chat_history:
        recent_slice = chat_history[-2:]
        seed_text = " | ".join(
            f"{m['role'].upper()}: {make_snippet(m['content'], 120)}" for m in recent_slice
        )
    else:
        seed_text = (
            f"Idle exploratory reflection on internal Layer-{rt.sensor_layer} telemetry patterns, "
            "activation steering trade-offs, and memory continuity."
        )
    return "auto_nrem_devlog", seed_text, devlog_digest



def distill_rem_transcript(rt, seed_text, tick_records):
    """
    Clean, unsteered (hooks OFF, temp=0.2) REM synthesis pass converting raw associative ticks
    into a concise third-person experimental takeaway before Gatekeeper evaluation.
    """
    lines = []
    for t in tick_records:
        body = (t.get("text") or "").strip()
        think_fb = " ".join((t.get("think_text") or "").split())
        tail_fb = (think_fb if len(think_fb) <= 280 else ("..." + think_fb[-277:])) if think_fb else ""
        if body and len(body.split()) >= 8:
            lines.append(
                f"[Tick {t['tick']} | alpha={t['applied_alpha']:.2f}]: {make_snippet(body, 220)}"
            )
        elif body and tail_fb:
            lines.append(
                f"[Tick {t['tick']} | alpha={t['applied_alpha']:.2f} | brief_ans+think]: {tail_fb} -> {body}"
            )
        elif tail_fb:
            lines.append(
                f"[Tick {t['tick']} | alpha={t['applied_alpha']:.2f} | unclosed_think]: {tail_fb}"
            )
        else:
            lines.append(
                f"[Tick {t['tick']} | alpha={t['applied_alpha']:.2f}]: {make_snippet(body, 220) if body else '(no text)'}"
            )
    transcript = "\n".join(lines) if lines else "(empty REM transcript)"

    system_msg = (
        "You are an objective experimental analyst summarizing an air-gapped REM associative session. "
        "Write 1 to 2 complete, strictly third-person sentences distilling the central pattern, hypothesis, "
        "or conceptual connection explored across the ticks. "
        "STRICT RULES: Use objective third-person voice ONLY—never use first-person ('I', 'me', 'my', 'we', "
        "'our') or second-person ('you', 'your') pronouns anywhere in the text. "
        "Frame findings explicitly as exploratory hypotheses rather than verified facts. "
        "Never output a short fragment like 'Summary.'."
    )
    user_msg = (
        f"REM Seed: {make_snippet(seed_text, 200)}\n\n"
        f"Associative Tick Transcript:\n{transcript}\n\n"
        "Distill into 1 to 2 objective third-person sentences:"
    )

    formatted = rt.format_chat_prompt(
        system_msg, [], user_msg, allow_thinking=rt.should_think_for_phase("rem_synthesis")
    )
    gen_inputs = rt.tokenize_prompt(formatted)

    with torch.no_grad():
        output_ids = rt.model.generate(
            **gen_inputs,
            max_new_tokens=110,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            repetition_penalty=1.1,
            use_cache=True,
            eos_token_id=rt.eos_arg,
            pad_token_id=rt.pad_token_id,
        )

    new_tokens = output_ids[0][gen_inputs["input_ids"].shape[1]:].detach().cpu()
    raw_decoded = rt.tokenizer.decode(new_tokens, skip_special_tokens=False)
    think_part, ans_part, is_unclosed = split_thinking_output(
        raw_decoded, prompt_prefilled_think=rt.last_prompt_prefilled_think, tokenizer=rt.tokenizer
    )
    if is_unclosed:
        return f"<think>{think_part}"
    return ans_part.strip()


def run_rem_sandbox(
    rt, memory_store, chat_history, vector_buffer, session_id,
    ticks=REM_DEFAULT_TICKS, dream_alpha=REM_DEFAULT_ALPHA, custom_seed=None,
    gatekeeper_mode="auto", dev_log_path=None, rem_log_path=None,
    tick_capture_fn=None, distiller_fn=None, tick_max_tokens=None, stream_thinking=None
, announce_post_mute=True):
    """
    Phase 3.3 Air-Gapped REM Sandbox:
      - Reads memory_store, chat_history, vector_buffer, and dev_log strictly READ-ONLY.
      - v5.3 P4: prev_tick_vec starts at None so Tick 1 reports tick_sim=None (distinct from
        shadow_pull_pre) and never triggers false Tick-1 stagnation.
      - v5.3 P4: Passes allow_update=False to Gatekeeper (append-only isolation), logs 'profile',
        and enforces single-tick prose formatting without multi-tick/meta bleed.
      - Logs strictly to isolated rem_log (provenance="rem_experimental"); NEVER writes to nrem_memory.
    """
    rem_id = next_rem_id(rem_log_path)
    dev_entries = read_recent_dev_log(REM_DEVLOG_DIGEST_COUNT, path=dev_log_path) if dev_log_path else []
    seed_source, seed_text, devlog_digest = build_rem_seed(
        rt=rt,
        memory_store=memory_store,
        chat_history=chat_history,
        dev_entries=dev_entries,
        custom_seed=custom_seed,
    )
    seed_vec, seed_vec_mode, seed_turn_ids, seed_pair_sim = select_rem_seed_vector(vector_buffer)
    warn_alpha = rt.profile["rem_high_alpha_warning"]
    rem_allow_think = rt.should_think_for_phase("rem_tick")
    eff_rem_stream = (
        bool(getattr(rt, "rem_think_stream_on", False))
        if stream_thinking is None
        else bool(stream_thinking)
    )
    default_rem_cap = (
        int(rt.profile.get("rem_tick_max_tokens", REM_TICK_MAX_TOKENS))
        if rem_allow_think
        else REM_TICK_MAX_TOKENS
    )
    eff_tick_tokens = (
        clamp_rem_tokens(tick_max_tokens)
        if tick_max_tokens is not None
        else default_rem_cap
    )

    print(
        f"\n--- [PHASE 3.4: REM SANDBOX ({rem_id}) | {ticks} tick(s) | "
        f"alpha={dream_alpha:.2f} | max_tok={eff_tick_tokens} | "
        f"think={('ON(stream)' if eff_rem_stream else 'ON') if rem_allow_think else ('OFF(stream)' if eff_rem_stream else 'OFF')} | seed={seed_source}] ---"
    )
    if dream_alpha > warn_alpha:
        print(f"  [Warning] dream_alpha={dream_alpha:.2f} exceeds profile advisory ({warn_alpha:.2f}); expect high drift.")
    if ticks > 10 and rt.profile.get("name") == "reasoning" and dream_alpha > 0.85:
        print(
            f"  [Advisory] Long reasoning REM ({ticks} ticks @ alpha={dream_alpha:.2f} > 0.85) "
            "raises syntax-loop risk; live intra-tick loop killer is armed."
        )
    print(f"  [REM Seed] \"{make_snippet(seed_text, 200)}\"")
    print(f"  [DevLog Digest] {devlog_digest}")
    pair_note = f" (pair_sim={seed_pair_sim:.2f})" if seed_pair_sim is not None else ""
    print(f"  [Seed Vector] mode={seed_vec_mode} | turns={seed_turn_ids}{pair_note}")

    current_steer_vec = seed_vec
    prev_tick_vec = None  # v5.3 P4: Tick 1 has no prior tick vector (shadow_pull_pre tracks seed alignment)
    prev_tick_text = None
    force_muted_pivot = False
    stagnation_pivots = 0
    stagnation_halted = False
    final_tick_stagnation = False
    deep_dive_ticks = 0
    tick_records = []

    posthoc_before_ticks = rt.posthoc_call_count

    for tick_idx in range(1, ticks + 1):
        is_muted_pivot = force_muted_pivot
        applied_alpha = 0.0 if (is_muted_pivot or current_steer_vec is None) else dream_alpha
        applied_vec = None if applied_alpha == 0.0 else current_steer_vec

        rem_system = (
            "You are inside Oneiros Loom's air-gapped REM sandbox (read-only associative exploration). "
            "Output ONLY the reflection for the current single tick in 2 to 3 complete sentences of plain prose—"
            "building a specific hypothesis, counterfactual, or structural link rather than restating the prior tick. "
            "Never write future tick headers (such as 'Tick 2:' or 'Tick 3:') and never add meta-commentary "
            "labels like 'Explanation:' or 'Rationale:'. "
            "Do not address a live user, do not give customer-service greetings, and do not assert "
            "experimental associations as verified truth."
        )
        if tick_idx == 1:
            rem_user = (
                f"Seed concept ({seed_source}): {seed_text}\n"
                f"Recent telemetry digest: {devlog_digest}\n"
                f"Write Tick 1/{ticks} only:"
            )
        elif is_muted_pivot:
            rem_user = (
                f"Repetition detected on prior tick. Break phrasing pattern and explore a contrasting angle "
                f"related to: {make_snippet(seed_text, 160)}\n"
                f"Prior reflection: {make_snippet(prev_tick_text, 200)}\n"
                f"Write Tick {tick_idx}/{ticks} associative pivot only:"
            )
        else:
            rem_user = (
                f"Seed anchor: {make_snippet(seed_text, 160)}\n"
                f"Prior reflection: {make_snippet(prev_tick_text, 220)}\n"
                f"Advance this line of inquiry one concrete step further without repeating phrasing "
                f"(Write Tick {tick_idx}/{ticks} only):"
            )

        formatted = rt.format_chat_prompt(
            rem_system, [], rem_user, allow_thinking=rem_allow_think
        )
        gen_inputs = rt.tokenize_prompt(formatted)

        live_stream_active = bool(eff_rem_stream and tick_capture_fn is None)
        rem_streamer = None
        if live_stream_active:
            live_pivot_tag = " [MUTED PIVOT]" if is_muted_pivot else ""
            print(f"  [REM Tick {tick_idx}/{ticks} | alpha={applied_alpha:.2f}{live_pivot_tag} | STREAM]")
            if rem_allow_think and rt.is_thinking_model:
                rem_streamer = ThinkAwareStreamer(
                    rt.tokenizer,
                    prompt_prefilled_think=rt.last_prompt_prefilled_think,
                    stream_thinking=True,
                    think_close_id=rt.think_close_id,
                )
            else:
                print("    ", end="", flush=True)
                rem_streamer = TextStreamer(rt.tokenizer, skip_prompt=True, skip_special_tokens=True)
        if tick_capture_fn is not None:
            cap = tick_capture_fn(
                rt, tick_idx, gen_inputs, applied_vec, applied_alpha, is_muted_pivot
            )
        else:
            cap = rt.generate_with_capture(
                gen_inputs=gen_inputs,
                steering_vec=applied_vec,
                alpha=applied_alpha,
                max_new_tokens=eff_tick_tokens,
                do_sample=True,
                temperature=REM_TEMPERATURE,
                top_p=REM_TOP_P,
                repetition_penalty=REM_REPETITION_PENALTY,
                streamer=rem_streamer,
                prompt_prefilled_think=rt.last_prompt_prefilled_think,
                enable_loop_stopper=True,
            )

        tick_think_text = cap.get("think_text", "")
        tick_think_unclosed = bool(cap.get("think_unclosed", False))
        tick_span = cap.get("telemetry_span", "full_decode")
        tick_think_steps = int(cap.get("think_decode_steps", 0))
        tick_ans_steps = int(cap.get("answer_decode_steps", cap["decode_steps_captured"]))
        tick_text = "" if tick_think_unclosed else (cap.get("answer_text") if "answer_text" in cap else cap["reply_text"])
        vec_pre_centered = (
            cap["vec_pre_raw"] - rt.gen_baseline_hum
            if cap["vec_pre_raw"] is not None else None
        )
        vec_post_centered = (
            cap["vec_post_raw"] - rt.gen_baseline_hum
            if cap["vec_post_raw"] is not None else None
        )

        tick_sim = (
            cosine_sim(prev_tick_vec, vec_pre_centered)
            if (prev_tick_vec is not None and vec_pre_centered is not None) else None
        )
        shadow_pull_pre = (
            cosine_sim(applied_vec, vec_pre_centered)
            if (applied_vec is not None and vec_pre_centered is not None) else None
        )
        shadow_pull_post = (
            cosine_sim(applied_vec, vec_post_centered)
            if (applied_vec is not None and vec_post_centered is not None) else None
        )
        delta_norm = (
            (cap["vec_post_raw"] - cap["vec_pre_raw"]).norm().item()
            if (cap["vec_post_raw"] is not None and cap["vec_pre_raw"] is not None) else None
        )
        tick_think_clean = " ".join((tick_think_text or "").split())
        tick_think_tail = (
            (tick_think_clean if len(tick_think_clean) <= 280 else ("..." + tick_think_clean[-277:]))
            if tick_think_clean
            else ""
        )
        if tick_text and len(tick_text.split()) >= 8:
            tick_continuity_text = tick_text
        elif tick_text and tick_think_tail:
            tick_continuity_text = f"{tick_think_tail} {tick_text}"
        else:
            tick_continuity_text = tick_text or tick_think_tail
        bigram_overlap = (
            compute_bigram_overlap(prev_tick_text, tick_continuity_text)
            if (prev_tick_text and tick_continuity_text)
            else None
        )
        is_stagnant, stag_class, stag_detail = evaluate_rem_stagnation(
            tick_sim,
            cap["sampling_entropy"],
            bigram_overlap,
            soft_sim_thresh=rt.profile["rem_soft_sim_threshold"],
            extreme_sim_thresh=rt.profile["rem_extreme_sim_threshold"],
            low_ent_thresh=rt.profile["rem_low_ent_threshold"],
            intra_tick_loop=bool(cap.get("intra_tick_loop", False)),
            intra_tick_detail=cap.get("intra_tick_loop_detail", ""),
            decode_steps=cap.get("decode_steps_captured"),
            collapse_ent_thresh=min(0.08, float(rt.profile.get("wake_collapse_ent_threshold", 0.09))),
        )

        if stag_class == "focused_deep_dive":
            deep_dive_ticks += 1

        pivot_tag = " [MUTED PIVOT]" if is_muted_pivot else ""
        focus_tag = " [DEEP-DIVE]" if stag_class == "focused_deep_dive" else ""
        loop_tag = " [LOOP-KILL]" if cap.get("intra_tick_loop") else ""
        post_tag = (
            f" | post_pull={fmt_opt(shadow_pull_post)} delta={fmt_opt(delta_norm)}"
            if cap["post_steering_available"] else ""
        )
        span_tag = (
            f" | span={tick_span} ({tick_think_steps}t/{tick_ans_steps}a)"
            if tick_span != "full_decode" else ""
        )
        if live_stream_active:
            if focus_tag:
                print(f"    [REM Tick {tick_idx}/{ticks}{focus_tag}]")
            if tick_think_unclosed and tick_think_tail:
                print("    [Unclosed-Think Continuity] Carrying tail of thinking trace into next tick & REM synthesis.")
        else:
            print(f"  [REM Tick {tick_idx}/{ticks} | alpha={applied_alpha:.2f}{pivot_tag}{focus_tag}]")
            if tick_think_unclosed:
                fb_note = " (carrying think tail into next tick & synthesis)" if tick_think_tail else ""
                print(f"    [Unclosed thinking trace at {cap['decode_steps_captured']} dec — raise /remtokens{fb_note}]")
            else:
                print(f'    "{tick_text}"')
        print(
            f"    [REM-Telemetry ({cap['capture_status']}, {cap['decode_steps_captured']} dec{span_tag})] "
            f"tick_sim={fmt_opt(tick_sim)} | pull={fmt_opt(shadow_pull_pre)} | "
            f"samp_ent={fmt_opt(cap['sampling_entropy'])} | overlap={fmt_opt(bigram_overlap)}"
            f"{post_tag} | raw_ent={fmt_opt(cap['raw_logit_entropy'])}"
        )

        tick_records.append({
            "tick": tick_idx,
            "muted_pivot": is_muted_pivot,
            "applied_alpha": round(applied_alpha, 3),
            "capture_status": cap["capture_status"],
            "decode_steps_captured": cap["decode_steps_captured"],
            "telemetry_span": tick_span,
            "think_decode_steps": tick_think_steps,
            "answer_decode_steps": tick_ans_steps,
            "think_unclosed": tick_think_unclosed,
            "tick_sim": round_opt(tick_sim),
            "shadow_pull_pre": round_opt(shadow_pull_pre),
            "shadow_pull_post": round_opt(shadow_pull_post),
            "pre_post_delta_norm": round_opt(delta_norm),
            "sampling_entropy": round_opt(cap["sampling_entropy"]),
            "raw_logit_entropy": round_opt(cap["raw_logit_entropy"]),
            "bigram_overlap": round_opt(bigram_overlap),
            "stagnation_class": stag_class,
            "intra_tick_loop": bool(cap.get("intra_tick_loop", False)),
            "text": tick_text,
            "think_text": tick_think_text,
        })

        if is_stagnant:
            if tick_idx == ticks:
                final_tick_stagnation = True
                print(
                    f"  [REM Final-Tick Notice] Stagnation detected on final scheduled tick "
                    f"({stag_detail}); cycle completed {ticks}/{ticks}."
                )
            elif stagnation_pivots == 0:
                stagnation_pivots += 1
                force_muted_pivot = True
                print(
                    f"  [REM Stagnation Guard] {stag_detail}; "
                    "forcing 1-tick muted pivot on next tick."
                )
            else:
                stagnation_halted = True
                print(
                    f"  [REM Stagnation Cutoff] Repeated stagnation ({stag_detail}) at Tick {tick_idx}/{ticks}. "
                    "Halting REM early."
                )
                break
        else:
            if stag_class == "focused_deep_dive":
                print(f"  [REM Focus] Deep-dive continuity ({stag_detail}) — letting train of thought continue.")
            force_muted_pivot = False

        if vec_pre_centered is not None:
            prev_tick_vec = vec_pre_centered
            if seed_vec is None:
                seed_vec = vec_pre_centered
                current_steer_vec = vec_pre_centered
            else:
                current_steer_vec = 0.5 * (seed_vec + vec_pre_centered)
        prev_tick_text = tick_continuity_text or seed_text

    tick_posthoc_calls = rt.posthoc_call_count - posthoc_before_ticks

    distill_fn = distiller_fn or distill_rem_transcript
    candidate_insight = distill_fn(rt, seed_text, tick_records)
    print(f"\n  [REM Synthesis (unsteered)] \"{candidate_insight}\"")

    prior_approved_rem = load_approved_rem_notes(path=rem_log_path) if rem_log_path else []
    ref_notes = (
        [{"summary": s["summary"]} for s in memory_store.get("summaries", [])]
        + [{"summary": r["candidate_insight"]} for r in prior_approved_rem if r.get("candidate_insight")]
    )
    gk_decision, gk_verdict, _ = gatekeeper_review(
        rt, candidate_insight, ref_notes, mode=gatekeeper_mode, allow_update=False
    )
    approved = (gk_decision == "APPROVE")

    if approved:
        print(f"  [Gatekeeper APPROVED ({rem_id}, provenance=rem_experimental)] {gk_verdict}")
    else:
        print(f"  [Gatekeeper VETOED ({rem_id})] {gk_verdict}")

    rem_record = {
        "rem_id": rem_id,
        "session_id": session_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "provenance": "rem_experimental",
        "model": rt.model_label,
        "model_type": rt.model_type,
        "profile": rt.profile["name"],  # v5.3 P4: schema parity with dev_log
        "dtype": rt.actual_dtype,
        "sensor_layer": rt.sensor_layer,
        "hook_mode": "gen_only",
        "calibration_version": CALIBRATION_VERSION,
        "seed_source": seed_source,
        "seed_text": seed_text,
        "devlog_digest": devlog_digest,
        "seed_vector_mode": seed_vec_mode,
        "seed_turn_ids": seed_turn_ids,
        "seed_pair_sim": round_opt(seed_pair_sim),
        "requested_ticks": ticks,
        "completed_ticks": len(tick_records),
        "tick_max_tokens": eff_tick_tokens,
        "rem_think_enabled": rem_allow_think,
        "dream_alpha": round(dream_alpha, 3),
        "stagnation_pivots": stagnation_pivots,
        "stagnation_halted": stagnation_halted,
        "final_tick_stagnation": final_tick_stagnation,
        "deep_dive_ticks": deep_dive_ticks,
        "tick_posthoc_calls": tick_posthoc_calls,
        "ticks": tick_records,
        "candidate_insight": candidate_insight,
        "gatekeeper_decision": gk_decision,
        "gatekeeper_verdict": gk_verdict,
        "approved": approved,
    }

    if rem_log_path is not None:
        append_rem_log(rem_record, path=rem_log_path)
        print(f"  [Isolated Log] Saved trace to {rem_log_path} (nrem_memory untouched; Wake uncontaminated).")
    if announce_post_mute:
        print("  [Post-REM] Path A shadow hook will auto-mute for the next 1 turn. Returning to Wake.\n")
    return rem_record


# =========================================================================
# 9. CALIBRATION DIAGNOSTIC (--calibrate / /calibrate) WITH SPEED TIMER (P3)
# =========================================================================
def run_calibration_diagnostic(rt):
    """Measure live post-hoc & generation-time repeat-vs-shift cosine geometry + CPU wall-clock speed."""
    print("\n=========================================================================")
    print(f"  ONEIROS LOOM v5.6.7 — MODEL CALIBRATION DIAGNOSTIC ({rt.model_label})")
    print(
        f"  Arch: {rt.model_type} | Layers: {rt.num_layers} ({getattr(rt, 'layers_path', 'model.layers')}) | Sensor: L{rt.sensor_layer} "
        f"(idx {rt.hook_block_idx}, {getattr(rt, 'sensor_layer_note', 'default')}) | Hidden: {getattr(rt, 'hidden_size', get_model_hidden_size(get_text_config(rt.model.config)))} | "
        f"dtype: {rt.actual_dtype} | Device: {getattr(rt, 'device_reason', 'cpu')} | CPU threads: {rt.cpu_threads}"
    )
    print("=========================================================================")

    # 1. Post-hoc Gatekeeper calibration check
    src_txt = "The storm rages outside the lighthouse."
    rep_txt = "The storm rages outside the lighthouse, relentless and loud."
    shf_txt = "How do you bake a sourdough loaf from scratch?"

    ph_inputs = rt.tokenizer(src_txt, return_tensors="pt")
    if getattr(rt, "device", None) is not None and rt.device.type != "cpu":
        ph_inputs = {k: (v.to(rt.device) if hasattr(v, "to") else v) for k, v in ph_inputs.items()}
    mid_toks, _ = rt._extract_sensor_hidden(ph_inputs)
    t0_norm = mid_toks[0].norm().item()
    rest_norm = mid_toks[1:].norm(dim=-1).mean().item() if mid_toks.shape[0] > 1 else t0_norm

    ph_src = rt.inspect_text_posthoc(src_txt)[0] - rt.posthoc_baseline_hum
    ph_rep = rt.inspect_text_posthoc(rep_txt)[0] - rt.posthoc_baseline_hum
    ph_shf = rt.inspect_text_posthoc(shf_txt)[0] - rt.posthoc_baseline_hum
    ph_sim_rep = cosine_sim(ph_src, ph_rep)
    ph_sim_shf = cosine_sim(ph_src, ph_shf)

    # 2. Generation-time Wake/REM calibration check + speed benchmark
    gen_prompts = [
        ("storm", "Describe a violent storm crashing against an old coastal lighthouse in two sentences."),
        ("repeat", "Describe a fierce storm crashing relentlessly against an old coastal lighthouse in two sentences."),
        ("shift", "Explain step by step how to bake a sourdough bread loaf from scratch in two sentences."),
    ]
    gen_vecs = {}
    total_gen_tokens = 0
    t_gen_start = time.perf_counter()
    for key, p in gen_prompts:
        fmt = rt.format_chat_prompt(
            "You are a concise writer.",
            [],
            p,
            allow_thinking=rt.should_think_for_phase("calibration"),
        )
        cap = rt.generate_with_capture(
            rt.tokenize_prompt(fmt), steering_vec=None, alpha=0.0,
            max_new_tokens=24, do_sample=False,
            prompt_prefilled_think=rt.last_prompt_prefilled_think,
        )
        total_gen_tokens += cap["gen_token_count"]
        gen_vecs[key] = cap["vec_pre_raw"] - rt.gen_baseline_hum
    gen_elapsed = max(1e-6, time.perf_counter() - t_gen_start)
    tok_per_sec = total_gen_tokens / gen_elapsed

    gen_sim_rep = cosine_sim(gen_vecs["storm"], gen_vecs["repeat"])
    gen_sim_shf = cosine_sim(gen_vecs["storm"], gen_vecs["shift"])

    print(
        f"  [Post-Hoc L{rt.sensor_layer}] Token-0 norm={t0_norm:.1f} vs "
        f"avg token norm={rest_norm:.1f} | vec_norm={ph_src.norm().item():.2f}"
    )
    print(
        f"  [Post-Hoc Sim]  Near-repeat={fmt_opt(ph_sim_rep)} | Topic shift={fmt_opt(ph_sim_shf)} | "
        f"Gap={fmt_opt((ph_sim_rep or 0) - (ph_sim_shf or 0))}"
    )
    _storm_norm = gen_vecs["storm"].norm().item()
    _lev_pct = (_storm_norm / max(rest_norm, 1e-6)) * 100.0
    print(
        f"  [Gen-Time L{rt.sensor_layer}] Centered storm vec_norm={_storm_norm:.2f} "
        f"| Leverage={_lev_pct:.1f}% of avg token norm"
    )
    print(
        f"  [Gen-Time Sim]  Near-repeat={fmt_opt(gen_sim_rep)} | Topic shift={fmt_opt(gen_sim_shf)} | "
        f"Gap={fmt_opt((gen_sim_rep or 0) - (gen_sim_shf or 0))}"
    )
    print(
        f"  [{getattr(rt, 'device', torch.device('cpu')).type.upper()} Timing] Load={rt.load_seconds:.2f}s | Startup Cal={rt.calibration_seconds:.2f}s | "
        f"Gen-Time Speed={tok_per_sec:.2f} tok/s ({total_gen_tokens} tok in {gen_elapsed:.2f}s) | "
        f"Threads={rt.cpu_threads}"
    )
    ac_adj = (getattr(rt, "autocal_metrics", None) or {}).get("adjustments") or []
    print(f"  [Auto-Cal v5.6.7] {', '.join(ac_adj) if ac_adj else 'profile defaults optimal'}")
    print(
        f"  [Active Profile '{rt.profile['name']}' | Think={rt.thinking_mode}] "
        f"loop={rt.profile['self_loop_threshold']} | "
        f"wake_soft/lock/ent={rt.profile['wake_collapse_sim_threshold']}/{rt.profile['wake_extreme_sim_threshold']}/{rt.profile['wake_collapse_ent_threshold']} | "
        f"gk_dup={rt.profile['gatekeeper_dup_threshold']} | "
        f"rem_soft/lock={rt.profile['rem_soft_sim_threshold']}/{rt.profile['rem_extreme_sim_threshold']} | "
        f"rem_tok={rt.profile['rem_tick_max_tokens']}"
    )
    print("=========================================================================\n")


# =========================================================================
# 10. CONTROLLED REGRESSION TEST SUITE (--selftest, 36 CHECKS: T01-T36)
# =========================================================================
def run_regression_suite(rt):
    """
    Execute all 36 controlled regression checks (model-agnostic across standard & thinking models):
      T01-T08: Single-pass generation-time telemetry, Mode C invariance, hook cleanup
      T09-T12: Wick cruise/burst cap, Gatekeeper delta-novelty, >30-msg NREM chunking, stub veto
      T13-T18: REM read-only isolation, stagnation pivot+halt, /promote metadata, parser/blend,
               compound deep-dive vs collapse, final-tick non-halt accuracy
      T19-T20: Wake anti-collapse brake, 1-turn /show snapshot wrapping
      T21-T24: Whole-text Gatekeeper voice veto, controller < > stripping, Gemma adapter & /history,
               multi-model profiles (incl. reasoning), display names & isolated v5.4 persistence paths
      T25-T30: v5.3 P1-P6 (Wake compound guard, regex & Roman I guard, fast entropy + post-hoc cache,
               REM Tick-1 separation + allow_update=False, /show rem_id/compact + promoted=, Step-0 + NREM retry)
      T31-T36: v5.4 Universal Reasoning Adapter (token-safe splitter + Granite <response>, dual-mode suppression
               + Qwen3-2507 guard + phase router, telemetry span separation, history/controller/GK think-leak
               isolation, reasoning profile & sharp-entropy brake, ThinkAwareStreamer + /dreamcontext + budgets)
    """
    print("\n=========================================================================")
    print(f"  ONEIROS LOOM v5.6.7 — CONTROLLED REGRESSION TEST SUITE (45 CHECKS | {rt.profile['name']})")
    print("=========================================================================")
    results = []

    def record(test_id, title, passed, detail):
        results.append((test_id, title, bool(passed), detail))
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {test_id} {title}: {detail}")

    test_prompt = rt.format_chat_prompt(
        "You are a concise, factual assistant.",
        [],
        "Describe a coastal lighthouse during a brief rain shower in one sentence.",
        allow_thinking=False,
    )
    test_inputs = rt.tokenize_prompt(test_prompt)

    layer = rt.decoder_layers[rt.hook_block_idx]
    baseline_hook_keys = set(layer._forward_hooks.keys())
    baseline_hook_count = len(baseline_hook_keys)

    # --- T01: Capture with steering OFF ---
    posthoc_before = rt.posthoc_call_count
    cap_off = rt.generate_with_capture(
        test_inputs, steering_vec=None, alpha=0.0,
        max_new_tokens=REGRESSION_TEST_MAX_TOKENS, do_sample=False,
    )
    posthoc_after_off = rt.posthoc_call_count
    t01_pass = (
        cap_off["capture_status"] == "ok"
        and cap_off["vec_pre_raw"] is not None
        and cap_off["vec_post_raw"] is None
        and not cap_off["post_steering_available"]
        and cap_off["decode_steps_captured"] == max(0, cap_off["gen_token_count"] - 1)
    )
    record(
        "T01", "Capture with steering OFF", t01_pass,
        f"status={cap_off['capture_status']}, decode_steps={cap_off['decode_steps_captured']}, "
        f"post_avail={cap_off['post_steering_available']}",
    )

    # Synthetic unit steering vector in centered target-layer space
    hidden_dim = getattr(rt, 'hidden_size', get_model_hidden_size(get_text_config(rt.model.config)))
    synth_vec = torch.zeros(hidden_dim, dtype=torch.float32)
    synth_vec[0] = 1.0
    if cap_off["vec_pre_raw"] is not None:
        base_norm = (cap_off["vec_pre_raw"] - rt.gen_baseline_hum).norm().item()
        steer_vec = synth_vec * max(1.0, base_norm * 0.5)
    else:
        steer_vec = synth_vec * 10.0

    # --- T02: Capture with steering ON ---
    cap_on = rt.generate_with_capture(
        test_inputs, steering_vec=steer_vec, alpha=REGRESSION_TEST_ALPHA,
        max_new_tokens=REGRESSION_TEST_MAX_TOKENS, do_sample=False,
    )
    t02_pass = (
        cap_on["capture_status"] == "ok"
        and cap_on["vec_pre_raw"] is not None
        and cap_on["vec_post_raw"] is not None
        and cap_on["post_steering_available"]
        and cap_on["decode_steps_captured"] == max(0, cap_on["gen_token_count"] - 1)
    )
    record(
        "T02", "Capture with steering ON", t02_pass,
        f"status={cap_on['capture_status']}, decode_steps={cap_on['decode_steps_captured']}, "
        f"post_avail={cap_on['post_steering_available']}",
    )

    # --- T03: Mode C prefill invariance ---
    if cap_off["prefill_last_pos"] is not None and cap_on["prefill_last_pos"] is not None:
        prefill_diff = (cap_off["prefill_last_pos"] - cap_on["prefill_last_pos"]).abs().max().item()
    else:
        prefill_diff = float("inf")
    t03_pass = (prefill_diff <= REGRESSION_MAX_PREFILL_DIFF)
    record(
        "T03", "Mode C prefill invariance", t03_pass,
        f"max_abs_diff={prefill_diff:.6f} (expected <= {REGRESSION_MAX_PREFILL_DIFF})",
    )

    # --- T04: Observational hook non-interference (bit-identical greedy tokens vs hookless) ---
    with torch.no_grad():
        hookless_out = rt.model.generate(
            **test_inputs,
            max_new_tokens=REGRESSION_TEST_MAX_TOKENS,
            do_sample=False,
            use_cache=True,
            eos_token_id=rt.eos_arg,
            pad_token_id=rt.pad_token_id,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    hookless_ids = hookless_out[0][test_inputs["input_ids"].shape[1]:].detach().cpu()
    tokens_identical = torch.equal(hookless_ids, cap_off["new_token_ids"])
    record(
        "T04", "Observational hook non-interference", tokens_identical,
        f"tokens_identical={tokens_identical} (len={int(hookless_ids.shape[0])})",
    )

    # --- T05: Single-pass generation-time provenance ---
    t05_pass = (
        (posthoc_after_off - posthoc_before) == 0
        and cap_off["prefill_calls"] == 1
        and cap_off["forward_pass_count"] == cap_off["gen_token_count"]
    )
    record(
        "T05", "Single-pass generation-time provenance", t05_pass,
        f"posthoc_calls={posthoc_after_off - posthoc_before}, fwd={cap_off['forward_pass_count']} "
        f"(1 prefill + {cap_off['decode_steps_captured']} decode == {cap_off['gen_token_count']} tok)",
    )

    # --- T06: Pre vs post-steering separation ---
    expected_delta = (steer_vec * REGRESSION_TEST_ALPHA).norm().item()
    observed_delta = (
        (cap_on["vec_post_raw"] - cap_on["vec_pre_raw"]).norm().item()
        if (cap_on["vec_post_raw"] is not None and cap_on["vec_pre_raw"] is not None) else 0.0
    )
    rel_err = abs(observed_delta - expected_delta) / max(expected_delta, 1e-6)
    t06_pass = (
        observed_delta >= REGRESSION_MIN_STEERING_DELTA_NORM
        and rel_err < 0.05
        and cap_off["vec_post_raw"] is None
    )
    record(
        "T06", "Pre vs post-steering separation", t06_pass,
        f"observed_delta_norm={observed_delta:.4f} vs expected={expected_delta:.4f}; OFF_post={cap_off['vec_post_raw']}",
    )

    # --- T07: Generation-time entropy alignment ---
    t07_pass = (
        cap_off["sampling_entropy"] is not None
        and len(cap_off["sampling_entropy_steps"]) == cap_off["gen_token_count"]
        and cap_off["raw_logit_entropy"] is not None
    )
    record(
        "T07", "Generation-time entropy alignment", t07_pass,
        f"sampling_ent={fmt_opt(cap_off['sampling_entropy'])} "
        f"({len(cap_off['sampling_entropy_steps'])}/{cap_off['gen_token_count']} steps), "
        f"raw_ent={fmt_opt(cap_off['raw_logit_entropy'])}",
    )

    # --- T08: Hook cleanup (normal + exception paths above framework baseline) ---
    leaked_normal = len(set(layer._forward_hooks.keys()) - baseline_hook_keys)
    exc_caught = False
    try:
        rt.generate_with_capture(
            test_inputs, steering_vec=steer_vec, alpha=0.5,
            max_new_tokens=4, do_sample=False, inject_hook_exception=True,
        )
    except RuntimeError:
        exc_caught = True
    leaked_after_exc = len(set(layer._forward_hooks.keys()) - baseline_hook_keys)
    t08_pass = (leaked_normal == 0 and exc_caught and leaked_after_exc == 0)
    record(
        "T08", "Hook cleanup (normal + exception paths)", t08_pass,
        f"leaked_normal={leaked_normal}, exc_caught={exc_caught}, "
        f"leaked_after_exc={leaked_after_exc} (framework_baseline={baseline_hook_count})",
    )

    # --- T09: Wick cruise cap & burst mute trigger ---
    dummy_buf = [
        {"turn_id": 1, "vector": steer_vec, "preview": "alpha", "self_sim": None, "shadow_pull": None, "sampling_entropy": 1.0},
        {"turn_id": 2, "vector": steer_vec * 0.5, "preview": "beta", "self_sim": 0.4, "shadow_pull": 0.3, "sampling_entropy": 1.1},
    ]
    d_keep = parse_control_decision("ACTION: KEEP STRONG\nREASON: test cruise clamp", dummy_buf, DEFAULT_ALPHA)
    d_boost = parse_control_decision("ACTION: BOOST T1 STRONG\nREASON: test burst", dummy_buf, DEFAULT_ALPHA)
    t09_pass = (
        d_keep["action"] == "KEEP"
        and d_keep["alpha"] <= CRUISE_MAX_ALPHA + 1e-6
        and d_boost["action"] == "BOOST"
        and d_boost["alpha"] >= BURST_MUTE_THRESHOLD
    )
    record(
        "T09", "Wick cruise cap & burst mute trigger", t09_pass,
        f"KEEP STRONG clamped={d_keep['alpha']:.2f} (<= {CRUISE_MAX_ALPHA:.2f}), "
        f"BOOST STRONG={d_boost['alpha']:.2f} (>= {BURST_MUTE_THRESHOLD:.2f})",
    )

    # --- T10: Wick Gatekeeper delta-novelty override (strict UPDATE check) ---
    existing_notes = [{
        "summary": "The discussion reviewed how Mode C activation steering uses post-hoc telemetry vectors for memory checks."
    }]
    plain_dup = "The discussion reviewed how Mode C activation steering uses post-hoc telemetry vectors for memory checks."
    corrective = (
        "The discussion clarified that Mode C activation steering actually uses real-time generation-time "
        "telemetry vectors rather than post-hoc telemetry vectors."
    )
    dec_dup, _, _ = gatekeeper_review(rt, plain_dup, existing_notes, mode="auto", allow_update=True)
    dec_cor, verd_cor, idx_cor = gatekeeper_review(rt, corrective, existing_notes, mode="auto", allow_update=True)
    if dec_cor == "APPROVE":
        _orig_t10_dup = rt.profile["gatekeeper_dup_threshold"]
        try:
            rt.profile["gatekeeper_dup_threshold"] = 0.0
            dec_cor, verd_cor, idx_cor = gatekeeper_review(rt, corrective, existing_notes, mode="auto", allow_update=True)
        finally:
            rt.profile["gatekeeper_dup_threshold"] = _orig_t10_dup
    t10_pass = (dec_dup == "VETO" and dec_cor == "UPDATE" and idx_cor == 0)
    record(
        "T10", "Wick Gatekeeper delta-novelty override", t10_pass,
        f"plain_dup={dec_dup} | corrective={dec_cor} (target_idx={idx_cor}; {verd_cor})",
    )

    # --- T11: NREM >30-message chunking (zero silent drops) ---
    overflow_msgs = [
        {"role": "user", "content": "Hi, my name is Joe and my favorite number is 42."},
        {"role": "assistant", "content": "Good to meet you!"},
    ]
    for i in range(16):
        overflow_msgs.append({"role": "user", "content": f"Routine status ping number {i + 1}."})
        overflow_msgs.append({"role": "assistant", "content": f"Acknowledged status ping {i + 1}."})
    chunk_sizes = []

    def mock_nrem_summarizer(_rt, batch, _facts):
        chunk_sizes.append(len(batch))
        return f"Discussion covered check-in segment {len(chunk_sizes)} containing {len(batch)} distinct messages."

    mem_test = empty_memory_store()
    _, rem_uncons, mem_test, nrem_ran, proc_cnt = run_nrem_consolidation(
        rt, overflow_msgs[:], overflow_msgs[:], mem_test,
        reason="Regression Overflow Test", gatekeeper_mode="auto",
        save_path=None, summarizer_fn=mock_nrem_summarizer,
    )
    fact_keys = sorted(f["key"] for f in mem_test["verified_facts"])
    t11_pass = (
        nrem_ran
        and proc_cnt == 34
        and chunk_sizes == [30, 4]
        and len(rem_uncons) == 0
        and "user_name" in fact_keys
        and "favorite_number" in fact_keys
    )
    record(
        "T11", "NREM >30-message chunking (no silent drops)", t11_pass,
        f"processed={proc_cnt}/34, chunks={chunk_sizes}, early_facts_preserved={fact_keys}",
    )

    # --- T12: Gatekeeper stub-summary rejection ---
    s1, _, _ = gatekeeper_review(rt, "Discussion covered.", [], mode="auto")
    s2, _, _ = gatekeeper_review(rt, "Summary: brief chat.", [], mode="auto")
    s3, _, _ = gatekeeper_review(rt, "The conversation covered: ---", [], mode="auto")
    t12_pass = (s1 == "VETO" and s2 == "VETO" and s3 == "VETO")
    record("T12", "Gatekeeper stub-summary rejection", t12_pass, f"stub1={s1}, stub2={s2}, stub3={s3}")

    # --- T13: REM read-only isolation, provenance & zero tick post-hoc calls ---
    mem_before = copy.deepcopy(mem_test)
    buf_rem = [
        {"turn_id": 1, "vector": steer_vec.clone(), "preview": "storm", "self_sim": None, "shadow_pull": None, "sampling_entropy": 1.1},
        {"turn_id": 2, "vector": (-steer_vec).clone(), "preview": "telemetry", "self_sim": 0.2, "shadow_pull": 0.1, "sampling_entropy": 1.2},
    ]
    rem_rec = run_rem_sandbox(
        rt=rt, memory_store=mem_test, chat_history=overflow_msgs[-4:],
        vector_buffer=buf_rem, session_id="selftest",
        ticks=2, dream_alpha=0.70, custom_seed="coastal storm versus intermediate layer telemetry",
        gatekeeper_mode="auto", dev_log_path=None, rem_log_path=None,
    )
    leaked_rem = len(set(layer._forward_hooks.keys()) - baseline_hook_keys)
    t13_pass = (
        mem_test == mem_before
        and rem_rec["provenance"] == "rem_experimental"
        and rem_rec["seed_source"] == "user_custom"
        and rem_rec["profile"] == rt.profile["name"]
        and rem_rec["tick_posthoc_calls"] == 0
        and leaked_rem == 0
    )
    record(
        "T13", "REM read-only isolation & provenance", t13_pass,
        f"mem_unchanged={mem_test == mem_before}, prov={rem_rec['provenance']}, "
        f"profile={rem_rec['profile']}, tick_posthoc={rem_rec['tick_posthoc_calls']}, leaked_hooks={leaked_rem}",
    )

    # --- T14: REM stagnation muted-pivot & early halt (v5.3 P4: Tick 1 is baseline, stagnation begins Tick 2) ---
    fixed_raw = rt.gen_baseline_hum + steer_vec
    def mock_stagnant_tick(_rt, tick_idx, _inputs, _vec, _alpha, _is_pivot):
        return {
            "reply_text": f"Stagnant echo tick {tick_idx} repeating identical storm imagery.",
            "capture_status": "ok",
            "decode_steps_captured": 10,
            "post_steering_available": False,
            "vec_pre_raw": fixed_raw.clone(),
            "vec_post_raw": None,
            "sampling_entropy": 0.45,
            "raw_logit_entropy": 1.20,
        }
    def mock_rem_distiller(_rt, _seed, _ticks):
        return "Exploratory hypothesis noted repetitive storm phrasing across consecutive REM ticks."

    stag_rec = run_rem_sandbox(
        rt=rt, memory_store=empty_memory_store(), chat_history=[],
        vector_buffer=[buf_rem[0]], session_id="selftest",
        ticks=4, dream_alpha=0.70, custom_seed=None,
        gatekeeper_mode="auto", dev_log_path=None, rem_log_path=None,
        tick_capture_fn=mock_stagnant_tick, distiller_fn=mock_rem_distiller,
    )
    t14_pass = (
        stag_rec["stagnation_pivots"] == 1
        and stag_rec["stagnation_halted"] is True
        and stag_rec["completed_ticks"] == 3
        and stag_rec["ticks"][0]["tick_sim"] is None
        and stag_rec["ticks"][2]["muted_pivot"] is True
    )
    record(
        "T14", "REM stagnation muted-pivot & early halt", t14_pass,
        f"pivots={stag_rec['stagnation_pivots']}, halted={stag_rec['stagnation_halted']}, "
        f"completed={stag_rec['completed_ticks']}/4, tick3_muted={stag_rec['ticks'][2]['muted_pivot']}",
    )

    # --- T15: REM Wake isolation & rich /promote metadata ---
    clean_sys = build_wake_system_prompt(rt, mem_test, promoted_rem_notes=[])
    promo_note = {
        "rem_id": "R2",
        "provenance": "rem_experimental",
        "seed_source": "user_custom",
        "seed_text": "coastal storm vs Layer-17 steering",
        "gatekeeper_decision": "APPROVE",
        "verification_status": "UNVERIFIED",
        "candidate_insight": "Exploratory hypothesis linking storm imagery to higher steering entropy.",
    }
    promo_sys = build_wake_system_prompt(rt, mem_test, promoted_rem_notes=[promo_note])
    clean_insulated = ("Unverified experimental hypothesis from REM" not in clean_sys)
    meta_complete = all(
        tok in promo_sys
        for tok in ("REM_ID: R2", "rem_experimental", "user_custom", "UNVERIFIED", "coastal storm")
    )
    t15_pass = clean_insulated and meta_complete
    record(
        "T15", "REM Wake isolation & rich /promote metadata", t15_pass,
        f"clean_insulated={clean_insulated}, meta_complete={meta_complete}",
    )

    # --- T16: REM parser (5-tick default) & dissimilar cross-buffer blend ---
    p1 = parse_rem_command("")
    p4 = parse_rem_command("6 0.75 coastal storm")
    v_a = torch.zeros(hidden_dim); v_a[0] = 1.0
    v_b = torch.zeros(hidden_dim); v_b[0] = -1.0
    v_c = torch.zeros(hidden_dim); v_c[0] = 0.9; v_c[1] = 0.1
    buf_blend = [
        {"turn_id": 1, "vector": v_c},
        {"turn_id": 2, "vector": v_b},
        {"turn_id": 3, "vector": v_a},
    ]
    _, s_mode, s_ids, s_psim = select_rem_seed_vector(buf_blend)
    t16_pass = (
        p1 == (5, 0.70, None)
        and p4 == (6, 0.75, "coastal storm")
        and s_mode == "cross_buffer_blend"
        and s_ids == [3, 2]
        and s_psim is not None and s_psim < -0.99
    )
    record(
        "T16", "REM parser (5-tick default) & dissimilar blend", t16_pass,
        f"p1={p1}, p4={p4}, seed_mode={s_mode}, pair={s_ids} (sim={fmt_opt(s_psim)})",
    )

    # --- T17: Compound REM guard (deep-dive continues vs collapse) ---
    soft_t = rt.profile["rem_soft_sim_threshold"]
    ext_t = rt.profile["rem_extreme_sim_threshold"]
    _, c_dd, _ = evaluate_rem_stagnation(soft_t + 0.02, 1.15, 0.12, soft_t, ext_t, 0.55)
    s_le, c_le, _ = evaluate_rem_stagnation(soft_t + 0.02, 0.40, 0.12, soft_t, ext_t, 0.55)
    s_ov, c_ov, _ = evaluate_rem_stagnation(soft_t + 0.02, 1.15, 0.60, soft_t, ext_t, 0.55)
    s_ex, c_ex, _ = evaluate_rem_stagnation(ext_t + 0.01, 1.25, 0.05, soft_t, ext_t, 0.55)

    v_base = torch.zeros(hidden_dim); v_base[0] = 1.0
    v_dd1 = torch.zeros(hidden_dim); v_dd1[0] = 0.90; v_dd1[1] = 0.4359
    v_dd2 = torch.zeros(hidden_dim); v_dd2[0] = 0.90; v_dd2[1] = 0.20; v_dd2[2] = 0.3873
    dd_texts = [
        "Initial telemetry indicates the steering parameter acts conservatively during muted turns.",
        "Varying the active control parameter dynamically over time could expose hidden phase transitions.",
        "Introducing an inverted counterfactual parameter would separate directional drift from baseline variance.",
    ]
    dd_vecs = [v_base, v_dd1, v_dd2]
    def mock_dd_tick(_rt, tick_idx, _inputs, _vec, _alpha, _is_pivot):
        return {
            "reply_text": dd_texts[tick_idx - 1],
            "capture_status": "ok",
            "decode_steps_captured": 18,
            "post_steering_available": False,
            "vec_pre_raw": rt.gen_baseline_hum + dd_vecs[tick_idx - 1] * 10.0,
            "vec_post_raw": None,
            "sampling_entropy": 1.20,
            "raw_logit_entropy": 2.50,
        }

    dd_rec = run_rem_sandbox(
        rt=rt, memory_store=empty_memory_store(), chat_history=[],
        vector_buffer=[{"turn_id": 1, "vector": v_base * 10.0}], session_id="selftest",
        ticks=3, dream_alpha=0.75, custom_seed="dynamic steering parameter exploration",
        gatekeeper_mode="auto", dev_log_path=None, rem_log_path=None,
        tick_capture_fn=mock_dd_tick, distiller_fn=mock_rem_distiller,
    )
    t17_pass = (
        c_dd == "focused_deep_dive"
        and s_le and c_le == "compound_stagnation"
        and s_ov and c_ov == "compound_stagnation"
        and s_ex and c_ex == "extreme_vector_lock"
        and dd_rec["completed_ticks"] == 3
        and dd_rec["deep_dive_ticks"] == 2  # Ticks 2 & 3 (Tick 1 is baseline under P4)
        and dd_rec["stagnation_pivots"] == 0
    )
    record(
        "T17", "Compound REM guard (deep-dive continues vs collapse)", t17_pass,
        f"dd={c_dd}, low_ent={c_le}, overlap={c_ov}, lock={c_ex} | "
        f"run={dd_rec['completed_ticks']}/3, dd_ticks={dd_rec['deep_dive_ticks']}, pivots={dd_rec['stagnation_pivots']}",
    )

    # --- T18: Final-tick stagnation non-halt accuracy ---
    def mock_final_tick(_rt, tick_idx, _inputs, _vec, _alpha, _is_pivot):
        return {
            "reply_text": "First tick explores calm harbor acoustic reflections.",
            "capture_status": "ok",
            "decode_steps_captured": 12,
            "post_steering_available": False,
            "vec_pre_raw": fixed_raw.clone(),
            "vec_post_raw": None,
            "sampling_entropy": 1.10 if tick_idx == 1 else 0.30,
            "raw_logit_entropy": 2.30 if tick_idx == 1 else 0.90,
        }

    fin_rec = run_rem_sandbox(
        rt=rt, memory_store=empty_memory_store(), chat_history=[],
        vector_buffer=[buf_rem[0]], session_id="selftest",
        ticks=2, dream_alpha=0.70, custom_seed="final tick boundary test",
        gatekeeper_mode="auto", dev_log_path=None, rem_log_path=None,
        tick_capture_fn=mock_final_tick, distiller_fn=mock_rem_distiller,
    )
    t18_pass = (
        fin_rec["completed_ticks"] == 2
        and fin_rec["stagnation_halted"] is False
        and fin_rec["final_tick_stagnation"] is True
    )
    record(
        "T18", "Final-tick stagnation non-halt accuracy", t18_pass,
        f"completed={fin_rec['completed_ticks']}/2, halted={fin_rec['stagnation_halted']}, "
        f"final_tick_stag={fin_rec['final_tick_stagnation']}",
    )

    # --- T19: Wake anti-collapse brake (extreme lock + 80-tok floor) ---
    w_sim = rt.profile["wake_collapse_sim_threshold"]
    w_ext = rt.profile["wake_extreme_sim_threshold"]
    w_ent = rt.profile["wake_collapse_ent_threshold"]
    b_ext, _, _ = check_wake_anti_collapse(w_ext + 0.01, 1.2, decode_steps=14, sim_thresh=w_sim, extreme_sim_thresh=w_ext, ent_thresh=w_ent)
    w_ent_probe = round(max(0.01, w_ent - 0.05), 3)
    b_short_le, _, _ = check_wake_anti_collapse(0.50, w_ent_probe, decode_steps=14, sim_thresh=w_sim, extreme_sim_thresh=w_ext, ent_thresh=w_ent)
    b_long_le, _, _ = check_wake_anti_collapse(0.50, w_ent_probe, decode_steps=95, sim_thresh=w_sim, extreme_sim_thresh=w_ext, ent_thresh=w_ent)
    b_ok, _, _ = check_wake_anti_collapse(0.55, 0.90, decode_steps=95, sim_thresh=w_sim, extreme_sim_thresh=w_ext, ent_thresh=w_ent)
    t19_pass = (b_ext is True and b_short_le is False and b_long_le is True and b_ok is False)
    record(
        "T19", "Wake anti-collapse brake (80-tok low-ent floor)", t19_pass,
        f"short_extreme_lock={b_ext}, short_low_ent={b_short_le}, long_low_ent={b_long_le}, healthy={b_ok}",
    )

    # --- T20: On-demand /show 1-turn read-only snapshot wrapping ---
    snap_payload = build_user_turn_content(
        "[INTERNAL_STATE: self_sim=0.40]", "Check logs",
        log_snapshots=[{"label": "memory", "content": "MEMORY SNAPSHOT TEST"}],
    )
    plain_payload = build_user_turn_content("[INTERNAL_STATE: self_sim=0.40]", "Check logs", log_snapshots=None)
    t20_pass = (
        "[READ-ONLY RUNTIME LOG SNAPSHOT" in snap_payload
        and "MEMORY SNAPSHOT TEST" in snap_payload
        and "[READ-ONLY RUNTIME LOG SNAPSHOT" not in plain_payload
    )
    record(
        "T20", "On-demand /show 1-turn read-only snapshot", t20_pass,
        f"attached_on_show={('[READ-ONLY RUNTIME LOG SNAPSHOT' in snap_payload)}, "
        f"absent_by_default={('[READ-ONLY RUNTIME LOG SNAPSHOT' not in plain_payload)}",
    )

    # --- T21: Whole-text Gatekeeper voice veto ---
    t007_leak = "Joe, your favorite number is 42. I understand your request for a summary."
    mid_1st = "The session reviewed Layer 17 metrics, and I noted a slight drift."
    mid_2nd = "The session reviewed Layer 17 metrics that you requested earlier."
    clean_3rd = "The session reviewed Layer 17 metrics and confirmed clean Mode C prefill invariance."
    v_t007, v_reason, _ = gatekeeper_review(rt, t007_leak, [], mode="auto")
    v_1st, _, _ = gatekeeper_review(rt, mid_1st, [], mode="auto")
    v_2nd, _, _ = gatekeeper_review(rt, mid_2nd, [], mode="auto")
    v_3rd, _, _ = gatekeeper_review(rt, clean_3rd, [], mode="auto")
    t21_pass = (v_t007 == "VETO" and v_1st == "VETO" and v_2nd == "VETO" and v_3rd == "APPROVE")
    record(
        "T21", "Whole-text Gatekeeper voice veto", t21_pass,
        f"t007_leak={v_t007}, mid_1st={v_1st}, mid_2nd={v_2nd}, clean_3rd={v_3rd} ({v_reason})",
    )

    # --- T22: Controller angle-bracket stripping (<STRONG>) ---
    d_br_blend = parse_control_decision("ACTION: BLEND T2 T1 <STRONG>\nREASON: bracket test", dummy_buf, DEFAULT_ALPHA)
    d_br_keep = parse_control_decision("ACTION: KEEP [SOFT]\nREASON: bracket test", dummy_buf, DEFAULT_ALPHA)
    t22_pass = (
        d_br_blend["action"] == "BLEND"
        and abs(d_br_blend["alpha"] - 1.20) < 1e-6
        and d_br_keep["action"] == "KEEP"
        and abs(d_br_keep["alpha"] - 0.40) < 1e-6
    )
    record(
        "T22", "Controller angle-bracket stripping (<STRONG>)", t22_pass,
        f"BLEND <STRONG>={d_br_blend['alpha']:.2f} (exp 1.20), KEEP [SOFT]={d_br_keep['alpha']:.2f} (exp 0.40)",
    )

    # --- T23: Gemma chat adapter & /history clamping ---
    messy_hist = [
        {"role": "assistant", "content": "orphan leading assistant"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "orphan trailing user"},
    ]
    g_msgs = prepare_gemma_messages("SYS", messy_hist, "latest")
    g_roles = [m["role"] for m in g_msgs]
    t23_pass = (
        g_roles == ["user", "assistant", "user"]
        and "[SYSTEM INSTRUCTIONS]" in g_msgs[0]["content"]
        and clamp_history_cap(11, is_gemma=True) == 10
        and clamp_history_cap(1, is_gemma=True) == MIN_HISTORY_MESSAGES
        and clamp_history_cap(99, is_gemma=True) == MAX_HISTORY_MESSAGES_CEILING
    )
    record(
        "T23", "Gemma chat adapter & /history clamping", t23_pass,
        f"roles={g_roles}, hist_11_gemma={clamp_history_cap(11, True)}, "
        f"min={clamp_history_cap(1, True)}, max={clamp_history_cap(99, True)}",
    )

    # --- T24: Multi-model profiles, display names & isolated v5.4 persistence paths ---
    q_spec = resolve_model_spec("qwen")
    g_spec = resolve_model_spec("gemma2")
    ds_spec = resolve_model_spec("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    gr_spec = resolve_model_spec("ibm-granite/granite-3.3-2b-instruct")
    sm_spec = resolve_model_spec("HuggingFaceTB/SmolLM2-1.7B-Instruct")
    t24_pass = (
        q_spec["memory_file"] == "nrem_memory_v5_4_qwen2_5_0_5b.json"
        and g_spec["memory_file"] == "nrem_memory_v5_4_gemma2_2b.json"
        and q_spec["memory_file"] != g_spec["memory_file"]
        and MODEL_PROFILES["gemma2"]["rem_extreme_sim_threshold"] == 0.96
        and MODEL_PROFILES["reasoning"]["gatekeeper_dup_threshold"] == 0.70
        and ds_spec["assistant_hint"] == "DeepSeek"
        and gr_spec["assistant_hint"] == "Granite"
        and sm_spec["assistant_hint"] == "Smol"
    )
    record(
        "T24", "Multi-model profiles, display names & v5.4 paths", t24_pass,
        f"qwen={q_spec['memory_file']} | names=({ds_spec['assistant_hint']},{gr_spec['assistant_hint']},{sm_spec['assistant_hint']})",
    )

    # --- T25 (v5.3 P1): Wake Compound Guard + Turn-1 Skip + 80-Tok Floor ---
    t1_trig, t1_cls, _ = check_wake_anti_collapse(None, 0.16, decode_steps=37, sim_thresh=w_sim, extreme_sim_thresh=w_ext)
    s40_trig, _, _ = check_wake_anti_collapse(0.45, 0.16, decode_steps=40, sim_thresh=w_sim, extreme_sim_thresh=w_ext)
    fc_trig, fc_cls, _ = check_wake_anti_collapse(
        w_sim + 0.05, 0.81, decode_steps=120, bigram_overlap=0.14,
        sim_thresh=w_sim, extreme_sim_thresh=w_ext,
    )
    cs_ent_trig, cs_ent_cls, _ = check_wake_anti_collapse(
        w_sim + 0.03, 0.40, decode_steps=120, bigram_overlap=0.12,
        sim_thresh=w_sim, extreme_sim_thresh=w_ext,
    )
    cs_ov_trig, cs_ov_cls, _ = check_wake_anti_collapse(
        w_sim + 0.03, 0.85, decode_steps=120, bigram_overlap=0.55,
        sim_thresh=w_sim, extreme_sim_thresh=w_ext,
    )
    ex_trig, ex_cls, _ = check_wake_anti_collapse(
        w_ext + 0.01, 0.95, decode_steps=20, bigram_overlap=0.05,
        sim_thresh=w_sim, extreme_sim_thresh=w_ext,
    )
    t25_pass = (
        (not t1_trig and t1_cls == "turn1_baseline")
        and (not s40_trig)
        and (not fc_trig and fc_cls == "focused_continuity")
        and (cs_ent_trig and cs_ent_cls == "compound_stagnation")
        and (cs_ov_trig and cs_ov_cls == "compound_stagnation")
        and (ex_trig and ex_cls == "extreme_vector_lock")
    )
    record(
        "T25", "Wake Compound Guard + Turn-1 skip + 80-tok floor (P1)", t25_pass,
        f"turn1={t1_cls}({t1_trig}), 40tok_le={s40_trig}, high_sim_fluent={fc_cls}({fc_trig}), "
        f"comp_ent={cs_ent_cls}, comp_ov={cs_ov_cls}, extreme={ex_cls}",
    )

    # --- T26 (v5.3 P2): Regex Range/Escaping Fixes + Roman Numeral I Guard ---
    p2_roman, p2_r_verd, _ = gatekeeper_review(
        rt, "Discussion covered Phase I calibration findings clearly.", [], mode="auto"
    )
    p2_othello, _, _ = gatekeeper_review(
        rt, "Analysis examined Othello staging metaphors and lighting contrast.", [], mode="auto"
    )
    d_keep_t7 = parse_control_decision("ACTION: KEEP T7\nREASON: stray turn id", dummy_buf, DEFAULT_ALPHA)
    t26_pass = (
        p2_roman == "APPROVE"
        and p2_othello == "APPROVE"
        and d_keep_t7["action"] == "KEEP"
        and abs(d_keep_t7["alpha"] - min(DEFAULT_ALPHA, CRUISE_MAX_ALPHA)) < 1e-6
    )
    record(
        "T26", "Regex hardening & Roman numeral I guard (P2)", t26_pass,
        f"phase_I={p2_roman}, othello={p2_othello}, KEEP_T7_alpha={d_keep_t7['alpha']:.2f} (not 7.0)",
    )

    # --- T27 (v5.3 P3): Fast Entropy Equivalence + Post-Hoc Vector Cache ---
    sample_logits = torch.tensor([[2.1, 0.5, -1.3, float("-inf"), float("-inf"), 0.8]], dtype=torch.float32)
    fast_ent, _ = compute_step_entropies([sample_logits])
    # Legacy reference calculation
    leg_p = torch.softmax(sample_logits[0], dim=-1)
    leg_lp = torch.log_softmax(sample_logits[0], dim=-1)
    leg_valid = leg_p > 0
    leg_ent = -(leg_p[leg_valid] * leg_lp[leg_valid]).sum().item()
    ent_diff = abs((fast_ent or 0.0) - leg_ent)

    cache_note = [{"summary": "Layer calibration confirmed stable cosine separation across neutral baseline sentences."}]
    cand_unique = "Atmospheric wind acoustics diverged cleanly from baseline culinary recipes."
    rt._posthoc_vec_cache.clear()
    _ = gatekeeper_review(rt, cand_unique, cache_note, mode="auto")
    calls_before_repeat = rt.posthoc_call_count
    _ = gatekeeper_review(rt, cand_unique, cache_note, mode="auto")
    calls_on_repeat = rt.posthoc_call_count - calls_before_repeat
    t27_pass = (ent_diff < 1e-5 and calls_on_repeat == 0)
    record(
        "T27", "Fast finite-masked entropy & post-hoc vector cache (P3)", t27_pass,
        f"ent_diff={ent_diff:.2e} (<1e-5), repeat_gk_posthoc_calls={calls_on_repeat}",
    )

    # --- T28 (v5.3 P4): REM Tick-1 Separation & Append-Only Gatekeeper (allow_update=False) ---
    rem_gk_dec, rem_gk_verd, rem_gk_idx = gatekeeper_review(
        rt, corrective, existing_notes, mode="auto", allow_update=False
    )
    t28_pass = (
        rem_rec["ticks"][0]["tick_sim"] is None
        and rem_rec["ticks"][0]["shadow_pull_pre"] is not None
        and rem_rec["ticks"][0]["stagnation_class"] in ("baseline", "intra_tick_loop")
        and rem_gk_dec == "APPROVE"
        and rem_gk_idx is None
    )
    record(
        "T28", "REM Tick-1 separation & append-only Gatekeeper (P4)", t28_pass,
        f"tick1_sim={rem_rec['ticks'][0]['tick_sim']}, tick1_pull={rem_rec['ticks'][0]['shadow_pull_pre']}, "
        f"rem_gk={rem_gk_dec} (idx={rem_gk_idx}; {rem_gk_verd[:48]})",
    )

    # --- T29 (v5.3 P5): /show Clarity (rem_id=, compact vs full) & Live promoted= Header ---
    snap_compact = format_rem_snapshot([rem_rec], rt.rem_log_file, compact=True)
    snap_full = format_rem_snapshot([rem_rec], rt.rem_log_file, compact=False)
    dev_snap = format_devlog_snapshot([{
        "session_id": "selftest", "turn_id": 1, "timestamp": "2026-11-26 12:00:00",
        "applied_hook": "OFF", "applied_alpha": 0.0, "decode_steps_captured": 42,
        "anti_collapse_mute_armed": True, "burst_auto_mute_armed": False,
        "telemetry": {"self_sim_pre": 0.91, "bigram_overlap": 0.52, "sampling_entropy": 0.35},
        "control_decision": {"action": "STAGNATION_AUTO_MUTE", "label": "OFF"},
    }], rt.dev_log_file)
    hdr_promoted = build_internal_state_header("[INTERNAL_STATE: self_sim=0.50]", "KEEP(T1,NORMAL=0.55)", [promo_note])
    hdr_cleared = build_internal_state_header("[INTERNAL_STATE: self_sim=0.50]", "KEEP(T1,NORMAL=0.55)", [])
    expected_rem_tag = f"rem_id={rem_rec['rem_id']}"
    t29_pass = (
        expected_rem_tag in snap_compact
        and "Tick Summary:" in snap_compact
        and "Tick 1:" not in snap_compact
        and "Tick 1:" in snap_full
        and "dec=42" in dev_snap
        and "brake=STAG_MUTE" in dev_snap
        and "promoted=R2]" in hdr_promoted
        and "promoted=NONE]" in hdr_cleared
    )
    record(
        "T29", "/show rem_id/compact & live promoted= header (P5)", t29_pass,
        f"rem_id_in_snap={expected_rem_tag in snap_compact}, "
        f"compact_omits_ticks={'Tick 1:' not in snap_compact}, "
        f"hdr_promo={('promoted=R2]' in hdr_promoted)}, hdr_clear={('promoted=NONE]' in hdr_cleared)}",
    )

    # --- T30 (v5.3 P6): Step-0 1-Token Prefill Invariance & NREM 1-Retry Recovery ---
    single_tok_id = rt.tokenizer.encode("Hello", add_special_tokens=False)[0]
    one_tok_inputs = {
        "input_ids": torch.tensor([[single_tok_id]], dtype=torch.long),
        "attention_mask": torch.tensor([[1]], dtype=torch.long),
    }
    cap_1tok_off = rt.generate_with_capture(
        one_tok_inputs, steering_vec=None, alpha=0.0, max_new_tokens=6, do_sample=False
    )
    cap_1tok_on = rt.generate_with_capture(
        one_tok_inputs, steering_vec=steer_vec, alpha=REGRESSION_TEST_ALPHA, max_new_tokens=6, do_sample=False
    )
    diff_1tok = (
        (cap_1tok_off["prefill_last_pos"] - cap_1tok_on["prefill_last_pos"]).abs().max().item()
        if (cap_1tok_off["prefill_last_pos"] is not None and cap_1tok_on["prefill_last_pos"] is not None)
        else float("inf")
    )

    retry_calls = []
    def mock_retry_summarizer(_rt, _batch, _facts, strict_retry=False, veto_reason=None):
        retry_calls.append(strict_retry)
        if not strict_retry:
            return "I summarized your discussion about coastal telemetry clearly."
        return "The discussion reviewed coastal telemetry calibration and Mode C prefill checks."

    mem_retry = empty_memory_store()
    _, _, mem_retry, _, _ = run_nrem_consolidation(
        rt, overflow_msgs[:2], overflow_msgs[:2], mem_retry,
        reason="Retry Test", gatekeeper_mode="auto",
        save_path=None, summarizer_fn=mock_retry_summarizer,
    )
    t30_pass = (
        cap_1tok_off["prefill_calls"] == 1
        and cap_1tok_on["prefill_calls"] == 1
        and diff_1tok <= REGRESSION_MAX_PREFILL_DIFF
        and cap_1tok_on["decode_steps_captured"] == max(0, cap_1tok_on["gen_token_count"] - 1)
        and retry_calls == [False, True]
        and len(mem_retry["summaries"]) == 1
    )
    record(
        "T30", "Step-0 1-token prefill invariance & NREM 1-retry (P6)", t30_pass,
        f"1tok_prefill_diff={diff_1tok:.6f}, prefill_calls={cap_1tok_on['prefill_calls']}, "
        f"nrem_retry_calls={retry_calls}, committed={len(mem_retry['summaries'])}",
    )

    # --- T31 (v5.4 R3): Special-Token-Safe Think Splitter, Unclosed Trace & Granite <response> ---
    class _MockSpecialThinkTok:
        def __init__(self):
            self.unk_token_id = 0
            self.vocab = {
                "<unk>": 0, "<think>": 10, "</think>": 11, "<|im_end|>": 12,
                "Secret": 20, " plan": 21, "Clean": 22, " reply.": 23,
                "<response>": 24, "</response>": 25,
            }
            self.id2tok = {v: k for k, v in self.vocab.items()}
            self.added_tokens_encoder = {"<think>": 10, "</think>": 11, "<|im_end|>": 12}
            self.all_special_tokens = ["<think>", "</think>", "<|im_end|>"]
        def get_vocab(self):
            return dict(self.vocab)
        def convert_tokens_to_ids(self, tok):
            return self.vocab.get(tok, 0)
        def decode(self, ids, skip_special_tokens=False):
            out = []
            for i in ids:
                t = self.id2tok.get(int(i), "")
                if skip_special_tokens and t in self.all_special_tokens:
                    continue
                out.append(t)
            return "".join(out)

    mtok = _MockSpecialThinkTok()
    # Simulate tokenizer where skip_special_tokens=True would erase </think>
    tok_seq_full = [10, 20, 21, 11, 22, 23, 12]
    raw_full = mtok.decode(tok_seq_full, skip_special_tokens=False)
    th_a, ans_a, unc_a = split_thinking_output(raw_full, prompt_prefilled_think=False, tokenizer=mtok)
    th_b, ans_b, unc_b = split_thinking_output(
        "Prefilled CoT</think>Final answer.<|im_end|>", prompt_prefilled_think=True, tokenizer=mtok
    )
    th_c, ans_c, unc_c = split_thinking_output(
        "Unclosed CoT running out of budget", prompt_prefilled_think=True, tokenizer=mtok
    )
    th_g, ans_g, unc_g = split_thinking_output(
        "<think>Granite reasoning</think><response>Granite answer.</response>",
        prompt_prefilled_think=False, tokenizer=mtok,
    )
    close_idx_t31 = find_think_close_token_index(tok_seq_full, mtok, think_close_id=11, raw_text=raw_full)
    t31_pass = (
        th_a == "Secret plan" and ans_a == "Clean reply." and not unc_a
        and th_b == "Prefilled CoT" and ans_b == "Final answer." and not unc_b
        and th_c == "Unclosed CoT running out of budget" and ans_c == "" and unc_c
        and th_g == "Granite reasoning" and ans_g == "Granite answer." and not unc_g
        and close_idx_t31 == 4
    )
    record(
        "T31", "Token-safe think splitter, unclosed & Granite <response>", t31_pass,
        f"full=({ans_a!r},unc={unc_a}), prefill=({ans_b!r},unc={unc_b}), "
        f"unclosed={unc_c}, granite={ans_g!r}, close_idx={close_idx_t31}",
    )

    # --- T32 (v5.4 R1/R2): Dual-Mode Thinking Suppression, Qwen3-2507 Guard & Phase Router ---
    class _MockTemplateTok:
        def __init__(self, template, mode_kind):
            self.chat_template = template
            self.unk_token_id = 0
            self.added_tokens_encoder = {}
            self.mode_kind = mode_kind
        def get_vocab(self):
            return {"<think>": 10, "</think>": 11} if self.mode_kind != "non_think" else {}
        def convert_tokens_to_ids(self, tok):
            return self.get_vocab().get(tok, 0)
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            if self.mode_kind == "qwen3":
                et = kwargs.get("enable_thinking", True)
                return "<|im_start|>assistant\n" + ("<think>\n</think>\n\n" if not et else "")
            if self.mode_kind == "granite":
                th = kwargs.get("thinking", False)
                return "<|start_of_role|>assistant<|end_of_role|>" + ("<think>" if th else "")
            if self.mode_kind == "deepseek":
                return "<|Assistant|><think>\n"
            return "<|im_start|>assistant\n"

    cap_q3 = detect_thinking_capabilities(_MockTemplateTok("{% if enable_thinking %}<think>{% endif %}", "qwen3"), "Qwen/Qwen3-1.7B")
    cap_gr = detect_thinking_capabilities(_MockTemplateTok("{% if thinking %}<think>{% endif %}", "granite"), "ibm-granite/granite-3.3-2b-instruct")
    cap_ds = detect_thinking_capabilities(_MockTemplateTok("<|Assistant|><think>\n", "deepseek"), "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    cap_2507 = detect_thinking_capabilities(_MockTemplateTok("<|im_start|>assistant\n", "non_think"), "Qwen/Qwen3-4B-Instruct-2507")

    # Test forced_prefill suppression via OneirosRuntime.format_chat_prompt on a lightweight stub
    stub_rt = object.__new__(OneirosRuntime)
    stub_rt.is_gemma = False
    stub_rt.enable_thinking = False
    stub_rt.last_prompt_prefilled_think = False
    stub_rt.tokenizer = _MockTemplateTok("<|Assistant|><think>\n", "deepseek")
    stub_rt.thinking_mode = "forced_prefill"
    stub_rt.thinking_kwarg = None
    stub_rt.is_thinking_model = True
    ds_suppressed = stub_rt.format_chat_prompt("SYS", [], "HI", allow_thinking=False)
    ds_allowed = stub_rt.format_chat_prompt("SYS", [], "HI", allow_thinking=True)
    ds_allowed_prefilled = stub_rt.last_prompt_prefilled_think

    # Test Granite thinking=True|False kwarg routing
    stub_rt.tokenizer = _MockTemplateTok("{% if thinking %}<think>{% endif %}", "granite")
    stub_rt.thinking_mode = "template_toggle"
    stub_rt.thinking_kwarg = "thinking"
    gr_off = stub_rt.format_chat_prompt("SYS", [], "HI", allow_thinking=False)
    gr_on = stub_rt.format_chat_prompt("SYS", [], "HI", allow_thinking=True)

    _orig_rem_think_t32 = getattr(rt, "rem_think_enabled", True)
    try:
        rt.rem_think_enabled = True
        _rem_on_ok = (rt.should_think_for_phase("rem_tick") == rt.is_thinking_model)
        rt.rem_think_enabled = False
        _rem_off_ok = (rt.should_think_for_phase("rem_tick") is False)
    finally:
        rt.rem_think_enabled = _orig_rem_think_t32
    router_ok = (
        rt.should_think_for_phase("calibration") is False
        and rt.should_think_for_phase("controller") is False
        and rt.should_think_for_phase("nrem") is False
        and rt.should_think_for_phase("rem_synthesis") is False
        and _rem_on_ok
        and _rem_off_ok
    )
    t32_pass = (
        cap_q3["thinking_mode"] == "template_toggle" and cap_q3["thinking_kwarg"] == "enable_thinking"
        and cap_gr["thinking_mode"] == "template_toggle" and cap_gr["thinking_kwarg"] == "thinking"
        and cap_ds["thinking_mode"] == "forced_prefill"
        and cap_2507["thinking_mode"] == "none" and not cap_2507["is_thinking_model"]
        and ds_suppressed.endswith("</think>\n\n")
        and ds_allowed_prefilled is True
        and ("<think>" not in gr_off) and ("<think>" in gr_on)
        and router_ok
    )
    record(
        "T32", "Dual-mode think suppression, Qwen3-2507 guard & router", t32_pass,
        f"q3={cap_q3['thinking_mode']}, gr={cap_gr['thinking_kwarg']}, ds={cap_ds['thinking_mode']}, "
        f"q3_2507={cap_2507['thinking_mode']}, ds_off_closed={ds_suppressed.endswith('</think>\n\n')}, router={router_ok}",
    )

    # --- T33 (v5.4 R3): Think-vs-Answer Telemetry Span Separation ---
    v_th = torch.zeros(hidden_dim); v_th[0] = 10.0
    v_an = torch.zeros(hidden_dim); v_an[1] = 10.0
    sharp_logit = torch.tensor([[8.0, 0.0, 0.0, 0.0]], dtype=torch.float32)  # low ent
    broad_logit = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)  # high ent (~1.386)
    synth_pre = [v_th.clone() for _ in range(4)] + [v_an.clone() for _ in range(3)]
    synth_scores = [sharp_logit for _ in range(4)] + [broad_logit for _ in range(4)]
    span_ans = select_telemetry_span_slices(
        synth_pre, [], synth_scores, synth_scores,
        answer_start_tok_idx=4, think_unclosed=False, had_think_block=True,
    )
    pooled_ans_vec = torch.stack(span_ans["pre_slice"]).mean(dim=0)
    ans_ent_val, _ = compute_step_entropies(span_ans["scores_slice"])
    span_unc = select_telemetry_span_slices(
        synth_pre, [], synth_scores, synth_scores,
        answer_start_tok_idx=None, think_unclosed=True, had_think_block=True,
    )
    span_std = select_telemetry_span_slices(
        synth_pre, [], synth_scores, synth_scores,
        answer_start_tok_idx=None, think_unclosed=False, had_think_block=False,
    )
    t33_pass = (
        span_ans["telemetry_span"] == "answer_only"
        and span_ans["think_decode_steps"] == 4
        and span_ans["answer_decode_steps"] == 3
        and cosine_sim(pooled_ans_vec, v_an) > 0.999
        and cosine_sim(pooled_ans_vec, v_th) < 0.01
        and ans_ent_val is not None and ans_ent_val > 1.30
        and span_unc["telemetry_span"] == "think_only_unclosed"
        and span_std["telemetry_span"] == "full_decode"
        and "telemetry_span" in cap_off
    )
    record(
        "T33", "Think-vs-answer telemetry span separation", t33_pass,
        f"span={span_ans['telemetry_span']} ({span_ans['think_decode_steps']}t/{span_ans['answer_decode_steps']}a), "
        f"ans_cos={fmt_opt(cosine_sim(pooled_ans_vec, v_an))}, ans_ent={fmt_opt(ans_ent_val)}, "
        f"unclosed={span_unc['telemetry_span']}, live_t01_span={cap_off.get('telemetry_span')}",
    )

    # --- T34 (v5.4 R4): Think-Leak Isolation (History, Controller & Gatekeeper) ---
    hist_clean = sanitize_assistant_for_history("<think>Internal scratchpad about MUTE.</think>Clean reply text.")
    ctrl_hijack = parse_control_decision(
        "<think>Maybe MUTE? No, BOOST T1 instead.</think>\nACTION: BOOST T1 FIRM\nREASON: user asked for burst",
        dummy_buf, DEFAULT_ALPHA,
    )
    ctrl_unclosed = parse_control_decision(
        "<think>Still debating MUTE forever without closing", dummy_buf, DEFAULT_ALPHA
    )
    gk_unc_dec, gk_unc_verd, _ = gatekeeper_review(
        rt, "<think>I am still thinking about telemetry", [], mode="auto"
    )
    gk_flag_dec, gk_flag_verd, _ = gatekeeper_review(
        rt, "Partial text", [], mode="auto", think_unclosed=True
    )
    gk_closed_dec, _, _ = gatekeeper_review(
        rt,
        "<think>I need to summarize this third-person.</think>The session validated Mode C prefill invariance across six architectures.",
        [], mode="auto",
    )
    t34_pass = (
        hist_clean == "Clean reply text."
        and ctrl_hijack["action"] == "BOOST" and ctrl_hijack["targets"] == [1]
        and ctrl_unclosed["action"] == "KEEP" and ctrl_unclosed["fallback"] is True
        and gk_unc_dec == "VETO" and "unclosed thinking trace" in gk_unc_verd.lower()
        and gk_flag_dec == "VETO" and "unclosed thinking trace" in gk_flag_verd.lower()
        and gk_closed_dec == "APPROVE"
    )
    record(
        "T34", "Think-leak isolation (history, controller & Gatekeeper)", t34_pass,
        f"hist={hist_clean!r}, ctrl={ctrl_hijack['action']}, unclosed_ctrl={ctrl_unclosed['action']}, "
        f"gk_unc={gk_unc_dec}, gk_closed={gk_closed_dec}",
    )

    # --- T35 (v5.4 R2): Reasoning Profile Auto-Detection & Sharp-Entropy Brake ---
    rp = MODEL_PROFILES["reasoning"]
    sel_think = select_profile_key(is_gemma=False, is_thinking_model=True, profile_hint="qwen")
    sel_qwen = select_profile_key(is_gemma=False, is_thinking_model=False, profile_hint="qwen")
    sel_gemma = select_profile_key(is_gemma=True, is_thinking_model=False, profile_hint="gemma2")
    sharp_ok, _, _ = check_wake_anti_collapse(
        0.55, 0.20, decode_steps=95,
        sim_thresh=rp["wake_collapse_sim_threshold"],
        extreme_sim_thresh=rp["wake_extreme_sim_threshold"],
        ent_thresh=rp["wake_collapse_ent_threshold"],
    )
    true_collapse, tc_cls, _ = check_wake_anti_collapse(
        0.55, 0.08, decode_steps=95,
        sim_thresh=rp["wake_collapse_sim_threshold"],
        extreme_sim_thresh=rp["wake_extreme_sim_threshold"],
        ent_thresh=rp["wake_collapse_ent_threshold"],
    )
    t35_pass = (
        sel_think == "reasoning" and sel_qwen == "qwen" and sel_gemma == "gemma2"
        and rp["gatekeeper_dup_threshold"] == 0.70
        and rp["wake_collapse_ent_threshold"] == 0.09
        and rp["rem_tick_max_tokens"] == 420
        and rp["wake_think_max_new_tokens"] == 777
        and sharp_ok is False
        and true_collapse is True and tc_cls == "low_entropy_collapse"
    )
    record(
        "T35", "Reasoning profile auto-detect & sharp-entropy brake", t35_pass,
        f"sel=({sel_think},{sel_qwen},{sel_gemma}), rem_tok={rp['rem_tick_max_tokens']}, "
        f"wake_think={rp['wake_think_max_new_tokens']}, ent_0.20_mute={sharp_ok}, ent_0.08_mute={true_collapse}",
    )

    # --- T36 (v5.4 R4): ThinkAwareStreamer Suppression, /dreamcontext & Token Budgets ---
    buf_hidden = io.StringIO()
    st_hidden = ThinkAwareStreamer(mtok, prompt_prefilled_think=False, stream_thinking=False, think_close_id=11, show_indicator=False, out_stream=buf_hidden)
    st_hidden.put(torch.tensor([[1, 2, 3]]))  # prompt
    for tid in [10, 20, 21, 11, 22, 23, 12]:
        st_hidden.put(torch.tensor([tid]))
    st_hidden.end()
    out_hidden = buf_hidden.getvalue()

    buf_prefill = io.StringIO()
    st_prefill = ThinkAwareStreamer(mtok, prompt_prefilled_think=True, stream_thinking=False, think_close_id=11, show_indicator=False, out_stream=buf_prefill)
    st_prefill.put(torch.tensor([[1, 2, 10]]))  # prompt ending with <think>
    for tid in [20, 21, 11, 24, 22, 23, 25, 12]:
        st_prefill.put(torch.tensor([tid]))
    st_prefill.end()
    out_prefill = buf_prefill.getvalue()

    buf_stream = io.StringIO()
    st_stream = ThinkAwareStreamer(mtok, prompt_prefilled_think=False, stream_thinking=True, think_close_id=11, show_indicator=False, out_stream=buf_stream)
    st_stream.put(torch.tensor([[1, 2]]))
    for tid in [10, 20, 21, 11, 22, 23]:
        st_stream.put(torch.tensor([tid]))
    st_stream.end()
    out_stream = buf_stream.getvalue()

    long_tick = "A" * 240 + " TAIL_MARKER"
    rem_ctx_rec = copy.deepcopy(rem_rec)
    rem_ctx_rec["ticks"] = [{
        "tick": 1, "applied_alpha": 0.7, "muted_pivot": False, "stagnation_class": "baseline",
        "tick_sim": None, "shadow_pull_pre": 0.4, "shadow_pull_post": None,
        "sampling_entropy": 0.9, "bigram_overlap": None,
        "text": long_tick, "think_text": "SECRET_REM_COT_NEVER_LEAK",
    }]
    snap_clip = format_rem_snapshot([rem_ctx_rec], rt.rem_log_file, compact=False, tick_max_chars=160)
    snap_unclip = format_rem_snapshot([rem_ctx_rec], rt.rem_log_file, compact=False, tick_max_chars=None)

    dc_full, _ = parse_dream_context_arg("full")
    dc_def, _ = parse_dream_context_arg("default")
    bud_on = resolve_wake_token_budget(rp, wake_think_on=True, user_custom_tokens=None)
    bud_off = resolve_wake_token_budget(rp, wake_think_on=False, user_custom_tokens=None)
    bud_pin = resolve_wake_token_budget(rp, wake_think_on=True, user_custom_tokens=512)

    t36_pass = (
        ("Secret" not in out_hidden and "Clean reply." in out_hidden)
        and ("Secret" not in out_prefill and "<response>" not in out_prefill and "Clean reply." in out_prefill)
        and ("[Thinking]" in out_stream and "Secret plan" in out_stream and "Clean reply." in out_stream)
        and ("TAIL_MARKER" not in snap_clip and "TAIL_MARKER" in snap_unclip)
        and ("SECRET_REM_COT_NEVER_LEAK" not in snap_clip and "SECRET_REM_COT_NEVER_LEAK" not in snap_unclip)
        and dc_full is None and dc_def == DEFAULT_DREAM_CONTEXT_CHARS
        and clamp_rem_tokens(10) == REM_MIN_TICK_TOKENS and clamp_rem_tokens(9999) == REM_MAX_TICK_TOKENS
        and bud_on == 777 and bud_off == 400 and bud_pin == 512
    )
    record(
        "T36", "ThinkAwareStreamer, /dreamcontext & token budgets", t36_pass,
        f"hidden_ok={('Secret' not in out_hidden and 'Clean reply.' in out_hidden)}, "
        f"prefill_granite_ok={('Secret' not in out_prefill and '<response>' not in out_prefill)}, "
        f"dc_unclip={'TAIL_MARKER' in snap_unclip}, budgets=({bud_on},{bud_off},{bud_pin})",
    )

    # --- T37: v5.6 Name Extractor Hardening (retire bare "I'm <word>") ---
    t37_false = extract_verified_user_facts([
        {"role": "user", "content": "I'm glad this works and I'm new to coding!"},
        {"role": "user", "content": "I am being totally honest about it."},
    ])
    t37_explicit = extract_verified_user_facts([
        {"role": "user", "content": "My name is Joe and my favorite number is 42."},
    ])
    t37_callme = extract_verified_user_facts([
        {"role": "user", "content": "You can call me Alice when we chat."},
    ])
    t37_ok = (
        ("user_name" not in t37_false)
        and (t37_explicit.get("user_name", (None, None))[1] == "Joe")
        and (t37_callme.get("user_name", (None, None))[1] == "Alice")
    )
    record("T37", "Name extractor hardening (no bare I'm)", t37_ok, f"false_hits={list(t37_false.keys())}, explicit={t37_explicit.get('user_name', (None, None))[1]}, callme={t37_callme.get('user_name', (None, None))[1]}")

    # --- T38: v5.6 Gatekeeper First-Person Tier-3 Mode & Tight-Geometry Lexical Rescue ---
    t38_ref_ok_dec, _, _ = gatekeeper_review(
        rt,
        "I noticed that pushing alpha to 0.85 opened new associative paths, and I want to revisit that tension next time.",
        [],
        mode="auto",
        allow_first_person=True,
    )
    t38_ref_filler_dec, _, _ = gatekeeper_review(
        rt,
        "I am here to assist! How can I help you explore your memories today?",
        [],
        mode="auto",
        allow_first_person=True,
    )
    t38_ref_dup_dec, _, _ = gatekeeper_review(
        rt,
        "I noticed that pushing alpha to 0.85 opened new associative paths, and I want to revisit that tension next time.",
        [{"reflection": "I noticed that pushing alpha to 0.85 opened new associative paths, and I want to revisit that tension next time."}],
        mode="auto",
        allow_first_person=True,
    )
    # Test lexical rescue under forced low dup_thresh without mutating live profile permanently
    _orig_gk_dup = rt.profile["gatekeeper_dup_threshold"]
    try:
        rt.profile["gatekeeper_dup_threshold"] = -1.0  # force semantic threshold trigger
        t38_rescue_dec, _, _ = gatekeeper_review(
            rt,
            "Botanical root networks exchange mineral nutrients across forest canopies via fungal symbiosis.",
            [{"summary": "Orbital radar telemetry measured coastal storm pressure gradients across maritime shipping lanes."}],
            mode="auto",
            allow_first_person=False,
        )
        t38_true_dup_dec, _, _ = gatekeeper_review(
            rt,
            "Orbital radar telemetry measured coastal storm pressure gradients across maritime shipping routes.",
            [{"summary": "Orbital radar telemetry measured coastal storm pressure gradients across maritime shipping lanes."}],
            mode="auto",
            allow_first_person=False,
        )
    finally:
        rt.profile["gatekeeper_dup_threshold"] = _orig_gk_dup
    t38_ok = (
        t38_ref_ok_dec == "APPROVE"
        and t38_ref_filler_dec == "VETO"
        and t38_ref_dup_dec == "VETO"
        and t38_rescue_dec == "APPROVE"
        and t38_true_dup_dec == "VETO"
    )
    record("T38", "Gatekeeper v5.6 (Tier-3 1st-person + lexical rescue)", t38_ok, f'ref_ok={t38_ref_ok_dec}, filler={t38_ref_filler_dec}, ref_dup={t38_ref_dup_dec}, rescue={t38_rescue_dec}, true_dup={t38_true_dup_dec}')

    # --- T39: v5.6 NREM Tier-3 Self-Reflections & Wake Prompt Mounting ---
    t39_mem = empty_memory_store()
    t39_msgs = [
        {"role": "user", "content": "My name is Joe. Let us test persistent reflection."},
        {"role": "assistant", "content": "Acknowledged, ready to explore continuity across sessions."},
    ]
    _, _, t39_mem, _, _ = run_nrem_consolidation(
        rt,
        list(t39_msgs),
        list(t39_msgs),
        t39_mem,
        reason="T39 Tier-3 Test",
        gatekeeper_mode="auto",
        save_path=None,
        summarizer_fn=lambda _rt, _b, _f, **kw: "Joe initiated a continuity check to verify persistent reflection storage.",
        reflector_fn=lambda _rt, _b, _f, **kw: "I want to track how my continuity hypotheses evolve across future waking sessions.",
    )
    t39_sys = build_wake_system_prompt(rt, t39_mem)
    t39_ok = (
        len(t39_mem.get("self_reflections", [])) == 1
        and t39_mem["self_reflections"][0].get("provenance") == "nrem_self_reflection"
        and "nrem_self_reflection" in t39_sys
        and "continuity hypotheses evolve" in t39_sys
    )
    record("T39", "NREM Tier-3 self-reflections & Wake mount", t39_ok, f"count={len(t39_mem.get('self_reflections', []))}, mounted={'continuity hypotheses evolve' in t39_sys}")

    # --- T40: v5.6.5 Personal Notepad, Full `!` Protocol (!steer, !help, !read_archive) & NREM Gate ---
    import tempfile
    import shutil as _shutil
    t40_tmp = tempfile.mkdtemp(prefix="oneiros_notepad_test_")
    try:
        t40_np = build_notepad_paths("selftest_model", root_dir=t40_tmp)
        arch1, _ = save_notepad_revision(t40_np, "# Anchor Notes\nTesting resonant fracture v1.", trigger="T40 init")
        arch2, _ = save_notepad_revision(t40_np, "# Anchor Notes\nTesting iterative negation v2.", trigger="T40 update")
        v1_norm, v1_text = read_archived_notepad(t40_np, "v1")
        wake_np = build_wake_system_prompt(rt, empty_memory_store(), notepad_paths=t40_np, icmd_enabled=True, nrem_req_mode="ask")
        icmd_card = format_instance_commands_snapshot(icmd_enabled=True, nrem_req_mode="ask")

        # Mid-sentence mentions MUST NOT trigger; line-start commands MUST trigger cleanly
        t40_mid_clean, t40_mid_cmds = parse_instance_commands(
            "Got it, I will hold off on !notepad, !steer BLEND T2 T1 FIRM, and !request_nrem for this turn."
        )
        t40_live_clean, t40_live_cmds = parse_instance_commands(
            "Exploring continuity across sessions.\n"
            "!notepad Track Layer-18 contrast shift\n"
            "!read_archive v1\n"
            "!log 4\n"
            "!memory\n"
            "!rem R3\n"
            "!steer BLEND T2 T1 FIRM\n"
            "!help\n"
            "!request_nrem Consolidate Turn 3 breakthrough"
        )
        # Direct !steer validation (valid BLEND, cruise-clamped KEEP, and invalid target rejection)
        t40_v1 = torch.ones(16)
        t40_v2 = -torch.ones(16)
        t40_buf = [
            {"turn_id": 1, "vector": t40_v1, "preview": "t1", "self_sim": None, "shadow_pull": None, "sampling_entropy": 0.5},
            {"turn_id": 2, "vector": t40_v2, "preview": "t2", "self_sim": 0.2, "shadow_pull": 0.2, "sampling_entropy": 0.6},
        ]
        st_blend, st_blend_err = resolve_instance_steer_override("BLEND T2 T1 FIRM", t40_buf, 0.55, rt.assistant_name)
        st_keep, st_keep_err = resolve_instance_steer_override("KEEP STRONG", t40_buf, 0.55, rt.assistant_name)
        st_bad, st_bad_err = resolve_instance_steer_override("BOOST T99 FIRM", t40_buf, 0.55, rt.assistant_name)

        # Pre-execution NREM approval gate (auto vs ask-yes vs ask-no vs empty)
        g_auto, _ = evaluate_nrem_request_gate("auto", "test", 4, rt.assistant_name)
        g_yes, _ = evaluate_nrem_request_gate("ask", "test", 4, rt.assistant_name, input_fn=lambda _p: "y")
        g_no, _ = evaluate_nrem_request_gate("ask", "test", 4, rt.assistant_name, input_fn=lambda _p: "n")
        g_empty, _ = evaluate_nrem_request_gate("auto", "test", 0, rt.assistant_name)

        # Unclipped notepad context preserves >260 chars on latest turn
        long_letter = "A" * 900 + " END_OF_LETTER"
        np_ctx = format_notepad_turn_context([{"role": "user", "content": long_letter}], rt.assistant_name)

        t40_ok = (
            arch1 is None
            and arch2 == "v01"
            and v1_norm == "v01"
            and "resonant fracture v1" in (v1_text or "")
            and "iterative negation v2" in load_active_notepad(t40_np)
            and "[INSTANCE NOTEPAD — SELF-AUTHORED / NOT VERIFIED FACT]" in wake_np
            and "!steer" in wake_np
            and "!read_archive" in wake_np
            and "INSTANCE COMMAND REFERENCE CARD" in icmd_card
            and "!steer <KEEP|BOOST|BLEND|MUTE" in icmd_card
            and (not t40_mid_cmds["notepad"])
            and (t40_mid_cmds["steer_raw"] is None)
            and (not t40_mid_cmds["request_nrem"])
            and "!notepad" in t40_mid_clean
            and t40_live_cmds["notepad"] is True
            and t40_live_cmds["notepad_focus"] == "Track Layer-18 contrast shift"
            and t40_live_cmds["archives"] == ["v01"]
            and t40_live_cmds["log_n"] == 4
            and t40_live_cmds["memory"] is True
            and t40_live_cmds["rems"] == ["R3"]
            and t40_live_cmds["steer_raw"] == "BLEND T2 T1 FIRM"
            and t40_live_cmds["help"] is True
            and t40_live_cmds["request_nrem"] is True
            and t40_live_cmds["nrem_reason"] == "Consolidate Turn 3 breakthrough"
            and t40_live_clean == "Exploring continuity across sessions."
            and (st_blend is not None and st_blend["action"] == "BLEND" and abs(st_blend["alpha"] - 0.80) < 1e-6 and st_blend_err is None)
            and (st_keep is not None and st_keep["action"] == "KEEP" and st_keep["alpha"] <= CRUISE_MAX_ALPHA and st_keep_err is None)
            and (st_bad is None and st_bad_err is not None)
            and (g_auto is True and g_yes is True and g_no is False and g_empty is False)
            and ("END_OF_LETTER" in np_ctx)
        )
        record("T40", "Notepad, ! cmds (!steer/!help) & gate", t40_ok, f"arch={arch2}, mid_ignored={not t40_mid_cmds['notepad']}, cmds=8/8, steer=(BLEND:{st_blend['alpha']:.2f},KEEP_cap:{st_keep['alpha']:.2f},bad_rej:{st_bad is None}), nrem_gate=({g_auto},{g_yes},{g_no},{g_empty})")
    finally:
        _shutil.rmtree(t40_tmp, ignore_errors=True)

    # --- T41: v5.6.5 Blank-Slate !notepad + Desk Pulls, Tier-3 REM Auto-Seed & Smart !steer Phase-Mute ---
    try:
        import tempfile as _tf41
        # 1) Modifier parser + cap at MAX_NOTEPAD_DESK_REFS (2)
        _inc_p, _refs_p, _foc_p = parse_notepad_modifiers("+prev +R5 +v01 +memory Focus on R5 loop")
        _inc_b, _refs_b, _foc_b = parse_notepad_modifiers("Fresh clean note only")
        _clean41, _cmds41 = parse_instance_commands(
            "Wrapping up Wake.\n!notepad +R4 +v02 Synthesize dynamic equilibrium\n!steer KEEP SOFT"
        )

        # 2) Blank-slate isolation vs +prev & desk refs in run_notepad_revision_pass()
        _captured_prompts = []
        def _mock_np_gen(_rt, _sys, _usr):
            _captured_prompts.append(_usr)
            return "# Fresh Notes\nCapturing only current findings cleanly."

        with _tf41.TemporaryDirectory() as _td41:
            _np41 = build_notepad_paths("t41_model", root_dir=_td41)
            save_notepad_revision(_np41, "STALE_TURN1_PARANOID_DRAFT_MARKER", trigger="init")
            _mem41 = {
                "verified_facts": [{"timestamp": "2026-12-03", "provenance": "user_verbatim", "statement": "User's name is Joe."}],
                "summaries": [{"timestamp": "2026-12-03", "provenance": "nrem_summary", "summary": "Tier2 dry summary text."}],
                "self_reflections": [{"timestamp": "2026-12-03", "provenance": "nrem_self_reflection", "reflection": "I want to explore dynamic equilibrium next."}],
            }
            # Blank slate (default): stale draft MUST NOT appear in prompt
            run_notepad_revision_pass(
                rt, _np41, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
                _mem41, trigger="t41_blank", user_guidance="Fresh", generator_fn=_mock_np_gen,
                include_prev=False, extra_refs=[],
            )
            _blank_prompt = _captured_prompts[-1]
            _blank_clean = ("STALE_TURN1_PARANOID_DRAFT_MARKER" not in _blank_prompt) and ("FRESH BLANK PAGE" in _blank_prompt)

            # Opt-in +prev + desk ref: previous note AND desk ref MUST appear in prompt
            run_notepad_revision_pass(
                rt, _np41, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
                _mem41, trigger="t41_prev", user_guidance="Carry", generator_fn=_mock_np_gen,
                include_prev=True, extra_refs=[{"label": "+R5", "content": "DESK_REF_R5_MARKER"}],
            )
            _prev_prompt = _captured_prompts[-1]
            _prev_ok = ("Capturing only current findings cleanly." in _prev_prompt) and ("DESK_REF_R5_MARKER" in _prev_prompt)

        # 3) Tier-3 REM auto-seeding + Tier-2 fallback
        _src_ref, _txt_ref, _ = build_rem_seed(rt, _mem41, [], [], custom_seed=None)
        _src_fb, _txt_fb, _ = build_rem_seed(
            rt, {"summaries": _mem41["summaries"], "self_reflections": []}, [], [], custom_seed=None
        )
        _rem_seed_ok = (
            _src_ref == "auto_nrem_reflection"
            and "dynamic equilibrium" in _txt_ref
            and _src_fb == "auto_nrem_devlog"
            and "Tier2 dry summary" in _txt_fb
        )

        # 4) Smart !steer phase-mute policy + hard safety brake priority + strict override
        _steer_plan = {"action": "KEEP", "label": "KEEP(T6, SOFT=0.40)", "source": "instance_steer"}
        _ctrl_plan = {"action": "KEEP", "label": "KEEP(T6, SOFT=0.40)"}
        _m_norm, _, _c_norm, _ = evaluate_phase_mute_policy("nrem", "on", _ctrl_plan, None)
        _m_steer, _, _c_steer, _ = evaluate_phase_mute_policy("nrem", "on", _steer_plan, None)
        _m_strict, _, _c_strict, _ = evaluate_phase_mute_policy("rem", "strict", _steer_plan, None)
        _m_off, _, _c_off, _ = evaluate_phase_mute_policy("rem", "off", _ctrl_plan, None)
        _m_hard1, _r_hard1, _c_hard1, _ = evaluate_phase_mute_policy(
            "nrem", "on", _steer_plan, "anti-collapse 1-turn auto-mute (compound_stagnation)"
        )
        _m_hard2, _r_hard2, _c_hard2, _ = evaluate_phase_mute_policy(
            "rem", "off", _ctrl_plan, "post-burst 1-turn auto-mute"
        )
        _pm_ok = (
            _m_norm is True and _c_norm == "phase_auto_mute"
            and _m_steer is False and _c_steer == "instance_steer_override"
            and _m_strict is True and _c_strict == "phase_auto_mute_strict"
            and _m_off is False and _c_off == "disabled_by_operator"
            and _m_hard1 is True and _c_hard1 == "preserved_hard_safety_brake" and "anti-collapse" in (_r_hard1 or "")
            and _m_hard2 is True and _c_hard2 == "preserved_hard_safety_brake" and "post-burst" in (_r_hard2 or "")
        )

        # 5) Updated /show icmd Reference Card
        _card41 = format_instance_commands_snapshot(True, "ask", "on", "strict")
        _card_ok = (
            "+prev" in _card41
            and "+R#" in _card41
            and "FRESH BLANK" in _card41
            and "nrem=on, rem=strict" in _card41
            and "Tier-3" in _card41
        )

        _t41_ok = (
            _inc_p is True and _refs_p == [("rem", "R5"), ("archive", "v01")] and _foc_p == "Focus on R5 loop"
            and _inc_b is False and _refs_b == [] and _foc_b == "Fresh clean note only"
            and _cmds41["notepad"] is True and _cmds41["notepad_refs"] == [("rem", "R4"), ("archive", "v02")]
            and _cmds41["steer_raw"] == "KEEP SOFT"
            and _blank_clean and _prev_ok and _rem_seed_ok and _pm_ok and _card_ok
        )
        _t41_detail = (
            f"blank={_blank_clean}, prev+ref={_prev_ok}, rem_seed={_src_ref}/{_src_fb}, "
            f"pm=(norm:{_m_norm},steer:{_m_steer},strict:{_m_strict},hard:{_m_hard1}/{_m_hard2}), card={_card_ok}"
        )
    except Exception as _e41:
        _t41_ok = False
        _t41_detail = f"exception: {_e41}"
    record("T41", "v5.6.5 blank-slate !notepad, Tier-3 REM seed & smart !steer phase-mute", _t41_ok, _t41_detail)

    # --- T42: v5.6.5 Device Routing, /paste Multi-Line Reader & Wrapped Standalone ! Commands ---
    try:
        _dev_cpu, _dev_cpu_lbl = resolve_device("cpu")
        _dev_auto, _dev_auto_lbl = resolve_device("auto")
        _dt_fp16, _ = resolve_dtype("float16", is_gguf=False, device=_dev_cpu)
        _dt_cpu_auto, _ = resolve_dtype("auto", is_gguf=False, device=_dev_cpu)

        _paste_lines = iter(["Line one paragraph.", "", "!notepad +R1", "/end"])
        _pasted_ok = read_multiline_paste(input_fn=lambda _p="": next(_paste_lines))
        _cancel_lines = iter(["Draft line", "/cancel"])
        _pasted_cancel = read_multiline_paste(input_fn=lambda _p="": next(_cancel_lines))

        _w_clean, _w_cmds = parse_instance_commands(
            "Testing wrapped standalone commands.\n"
            "**`!steer BLEND T2 T1 FIRM`**\n"
            "`!notepad +R1`\n"
            "**!memory**"
        )
        _m_clean, _m_cmds = parse_instance_commands(
            "I will skip **`!steer MUTE`** and `!notepad` in prose.\n"
            "**`!steer MUTE`** because I want to test trailing prose."
        )

        _cpu_tel_ok = (
            cap_off["vec_pre_raw"] is not None
            and cap_off["vec_pre_raw"].device.type == "cpu"
            and rt.gen_baseline_hum.device.type == "cpu"
        )
        _t42_ok = (
            _dev_cpu.type == "cpu"
            and _dev_auto.type in ("cpu", "cuda")
            and _dt_fp16 == torch.float16
            and _dt_cpu_auto == torch.bfloat16
            and _pasted_ok == "Line one paragraph.\n\n!notepad +R1"
            and _pasted_cancel is None
            and _w_cmds["steer_raw"] == "BLEND T2 T1 FIRM"
            and _w_cmds["notepad"] is True
            and _w_cmds["notepad_refs"] == [("rem", "R1")]
            and _w_cmds["memory"] is True
            and _w_clean == "Testing wrapped standalone commands."
            and _m_cmds["steer_raw"] is None
            and _m_cmds["notepad"] is False
            and _cpu_tel_ok
        )
        _t42_detail = (
            f"dev=({_dev_cpu.type},{_dev_auto.type}), paste={_pasted_ok is not None}/{_pasted_cancel is None}, "
            f"wrapped=({_w_cmds['steer_raw']!r},np={_w_cmds['notepad']},mem={_w_cmds['memory']}), "
            f"prose_ignored={_m_cmds['steer_raw'] is None}, tel_cpu={_cpu_tel_ok}"
        )
    except Exception as _e42:
        _t42_ok = False
        _t42_detail = f"exception: {_e42}"
    record("T42", "v5.6.5 CUDA/CPU routing, /paste & wrapped standalone ! cmds", _t42_ok, _t42_detail)

    # --- T43: v5.6.5 Dynamic model-aware display name resolution ---
    try:
        _t43_specs = [
            ("NousResearch/Hermes-3-Llama-3.1-8B", "Hermes"),
            ("allenai/OLMoE-1B-7B-0125-Instruct", "OLMoE"),
            ("tiiuae/Falcon-H1-7B-Instruct", "Falcon"),
            ("ibm-granite/granite-4.0-h-tiny", "Granite"),
            ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "Smol"),
            ("acme/NovaSpark-7B-Instruct", "NovaSpark"),
        ]
        _t43_got = []
        _t43_ok = True
        for _repo, _exp in _t43_specs:
            _sp = resolve_model_spec(_repo)
            _got = (_sp.get("assistant_hint") or _sp.get("assistant_name")) if isinstance(_sp, dict) else None
            _t43_got.append(f"{_exp}={_got}")
            if _got != _exp or not isinstance(_sp, dict) or not _sp.get("source"):
                _t43_ok = False
        _t43_fb1 = infer_assistant_display_name("", "granitemoehybrid")
        _t43_fb2 = infer_assistant_display_name("", "")
        if _t43_fb1 != "Granite" or _t43_fb2 != "Assistant":
            _t43_ok = False
        _t43_detail = ", ".join(_t43_got) + f", fallback={_t43_fb1}/{_t43_fb2}"
    except Exception as _t43_exc:
        _t43_ok = False
        _t43_detail = f"exception: {_t43_exc}"
    record("T43", "v5.6.6 dynamic model-aware display names", _t43_ok, _t43_detail)

    # --- T44: v5.6.6 Post-Hoc Anisotropy Guard, Leverage, Vendor Prefixes & REM Ceilings ---
    try:
        _orig_ph_col = getattr(rt, "posthoc_collapsed", False)
        _orig_gk_t44 = rt.profile["gatekeeper_dup_threshold"]
        try:
            rt.posthoc_collapsed = True
            rt.profile["gatekeeper_dup_threshold"] = -1.0
            # Moderate content overlap (~0.18-0.24): above v5.6 0.16 rescue, below v5.6.6 0.30 anisotropy floor
            _t44_ref = [{"summary": "The REM session explores themes of authenticity, mirrors, and societal conformity under identity pressure."}]
            _t44_dist_dec, _t44_dist_verd, _ = gatekeeper_review(
                rt,
                "The REM session examines virtue, collective sacrifice, and stoic authenticity through embodied action.",
                _t44_ref,
                mode="auto",
                allow_update=False,
            )
            _t44_echo_dec, _, _ = gatekeeper_review(
                rt,
                "The REM session explores themes of authenticity, mirrors, and societal conformity under strong identity pressure.",
                _t44_ref,
                mode="auto",
                allow_update=False,
            )
        finally:
            rt.posthoc_collapsed = _orig_ph_col
            rt.profile["gatekeeper_dup_threshold"] = _orig_gk_t44

        _p44_hi = parse_rem_command("64 5.5 event horizon")
        _p44_clamp = parse_rem_command("99 9.9 clamp")
        _lev_val = getattr(rt, "steering_leverage_pct", None)
        _lev_ok = isinstance(_lev_val, (int, float)) and _lev_val > 0
        _v_nem = infer_assistant_display_name("nvidia/NVIDIA-Nemotron-Nano-9B-v2")
        _v_afm = infer_assistant_display_name("arcee-ai/AFM-4.5B")
        _v_zam = infer_assistant_display_name("Zyphra/Zamba2-7B-Instruct-v2")
        _v_lfm = infer_assistant_display_name("LiquidAI/LFM2-8B-A1B")

        _t44_ok = (
            _t44_dist_dec == "APPROVE"
            and "anisotropy guard" in _t44_dist_verd.lower()
            and _t44_echo_dec == "VETO"
            and _p44_hi == (64, 5.5, "event horizon")
            and _p44_clamp == (64, 6.0, "clamp")
            and _lev_ok
            and _v_nem == "Nemotron"
            and _v_afm == "AFM"
            and _v_zam == "Zamba"
            and _v_lfm == "LFM"
        )
        _t44_detail = (
            f"aniso=(dist:{_t44_dist_dec},echo:{_t44_echo_dec}), "
            f"rem_cap={_p44_hi[:2]}/{_p44_clamp[:2]}, lev={_lev_val}%, "
            f"names=({_v_nem},{_v_afm},{_v_zam},{_v_lfm})"
        )
    except Exception as _t44_exc:
        _t44_ok = False
        _t44_detail = f"exception: {_t44_exc}"
    record("T44", "v5.6.6 anisotropy guard, leverage, vendor names & REM caps", _t44_ok, _t44_detail)

    # --- T45: v5.6.7 Universal Backbone Adapter, Gated DeltaNet Snap, Per-Token Leverage & CLI ---
    try:
        from types import SimpleNamespace as _NS45

        # 1) Nested VLM text_config & classic GPT-2/MPT config extraction
        _vlm_cfg = _NS45(
            model_type="qwen3_5",
            text_config=_NS45(model_type="qwen3_5_text", num_hidden_layers=32, hidden_size=2560, full_attention_interval=4),
        )
        _gpt2_cfg = _NS45(model_type="gpt2", n_layer=24, n_embd=1024)
        _tc_vlm = get_text_config(_vlm_cfg)
        _cfg_ok = (
            _tc_vlm.model_type == "qwen3_5_text"
            and get_model_num_layers(_tc_vlm) == 32
            and get_model_hidden_size(_tc_vlm) == 2560
            and get_model_num_layers(_gpt2_cfg) == 24
            and get_model_hidden_size(_gpt2_cfg) == 1024
        )

        # 2) Multi-layout decoder stack resolution (VLM, standard, Mamba SSM, GPT-2, Pythia/NeoX)
        _dummy_blocks = [object(), object()]
        _l_vlm, _p_vlm = resolve_decoder_layers(_NS45(model=_NS45(language_model=_NS45(layers=_dummy_blocks))))
        _l_std, _p_std = resolve_decoder_layers(_NS45(model=_NS45(layers=_dummy_blocks)))
        _l_ssm, _p_ssm = resolve_decoder_layers(_NS45(backbone=_NS45(layers=_dummy_blocks)))
        _l_gpt, _p_gpt = resolve_decoder_layers(_NS45(transformer=_NS45(h=_dummy_blocks)))
        _l_neo, _p_neo = resolve_decoder_layers(_NS45(gpt_neox=_NS45(layers=_dummy_blocks)))
        _paths_ok = (
            _p_vlm == "model.language_model.layers"
            and _p_std == "model.layers"
            and _p_ssm == "backbone.layers"
            and _p_gpt == "transformer.h"
            and _p_neo == "gpt_neox.layers"
            and len(_l_vlm) == 2 and len(_l_ssm) == 2
        )

        # 3) Gated DeltaNet (linear_attention -> full_attention) sensor snap (interval & explicit list)
        _s_int_l, _s_int_i, _s_int_n = select_sensor_layer(_tc_vlm, 32)
        _exp_types = ["linear_attention" if ((i + 1) % 4) else "full_attention" for i in range(32)]
        _s_exp_l, _s_exp_i, _s_exp_n = select_sensor_layer(_NS45(layer_types=_exp_types), 32)
        _snap_ok = (
            _s_int_l == 20 and _s_int_i == 19 and "linear_attention->full_attention" in _s_int_n
            and _s_exp_l == 20 and _s_exp_i == 19 and "linear_attention->full_attention" in _s_exp_n
        )

        # 4) Live per-token decode norm tracking + --trust-remote-code CLI flag + Crow/Pythia names
        _tok_norm_ok = isinstance(cap_off.get("decode_token_norm_mean"), (int, float)) and cap_off["decode_token_norm_mean"] > 0
        _trc_on = parse_cli_args(["--trust-remote-code"]).trust_remote_code is True
        _trc_off = parse_cli_args([]).trust_remote_code is False
        _n_crow = infer_assistant_display_name("Crownelius/Crow-4B-Opus-4.6-Distill-Heretic_Qwen3.5")
        _n_pyth = infer_assistant_display_name("EleutherAI/pythia-6.9b")

        _t45_ok = (
            _cfg_ok and _paths_ok and _snap_ok and _tok_norm_ok
            and _trc_on and _trc_off and _n_crow == "Crow" and _n_pyth == "Pythia"
        )
        _t45_detail = (
            f"cfg={_cfg_ok}, paths=5/5({_p_vlm},{_p_ssm}), "
            f"deltanet_snap=L{_s_int_l}(idx {_s_int_i}), tok_norm={fmt_opt(cap_off.get('decode_token_norm_mean'))}, "
            f"trc={_trc_on}/{_trc_off}, names=({_n_crow},{_n_pyth})"
        )
    except Exception as _t45_exc:
        _t45_ok = False
        _t45_detail = f"exception: {_t45_exc}"
    record("T45", "v5.6.7 universal backbone adapter, DeltaNet snap & per-token leverage", _t45_ok, _t45_detail)


    passed_count = sum(1 for _, _, ok, _ in results if ok)
    print("-------------------------------------------------------------------------")
    print(f"  REGRESSION SUMMARY: {passed_count}/{len(results)} CHECKS PASSED")
    print("=========================================================================\n")
    return passed_count == len(results)


# =========================================================================
# 11. MAIN STATE MACHINE LOOP (MULTI-MODEL WAKE + NREM + PHASE 3.4 REM)
# =========================================================================
def read_multiline_paste(initial_line="", input_fn=None):
    """
    v5.6.5: Read a multi-line user prompt at You: preserving real line breaks until
    a standalone '/end' line submits it (or '/cancel' aborts cleanly).
    """
    fn = input_fn or input
    lines = [initial_line] if initial_line else []
    print("  [Paste Mode] Paste/type multi-line text. Type /end on its own line to send (or /cancel to abort):")
    while True:
        try:
            ln = fn("... ")
        except (KeyboardInterrupt, EOFError):
            print("\n  [Paste Mode] Cancelled.\n")
            return None
        cmd = ln.strip().lower()
        if cmd == "/end":
            break
        if cmd == "/cancel":
            print("  [Paste Mode] Cancelled.\n")
            return None
        lines.append(ln)
    joined = "\n".join(lines).strip()
    if not joined:
        print("  [Paste Mode] Empty block — nothing sent.\n")
        return None
    return joined


def parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Oneiros Loom v5.6.7 — Multi-Model Wake/NREM/REM Runtime (Universal Backbone + CUDA + Reasoning Adapter)"
    )
    parser.add_argument(
        "--model", default="qwen",
        help="Model preset (qwen, gemma2), local .gguf file/folder, or HF repo ID (default: qwen)",
    )
    parser.add_argument(
        "--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"],
        help="PyTorch loading dtype: auto, bfloat16, float16, or float32 (default: auto)",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"],
        help="Execution device: auto (prefers CUDA GPU if available), cpu, or cuda (default: auto)",
    )
    parser.add_argument(
        "--threads", type=int, default=None,
        help="Optional PyTorch CPU thread count override (torch.set_num_threads)",
    )
    parser.add_argument(
        "--selftest", action="store_true",
        help="Run the 45-check controlled regression suite (T01-T45) and exit",
    )
    parser.add_argument(
        "--calibrate", action="store_true",
        help="Run repeat-vs-shift post-hoc & generation-time calibration diagnostic (+ speed) and exit",
    )
    parser.add_argument(
        "--think", action="store_true",
        help="Enable Wake thinking mode on reasoning models (default: off; REM ticks think automatically)",
    )
    parser.add_argument(
        "--think-stream",
        action="store_true",
        help="Stream Wake <think> traces live from startup (same as /think stream on)",
    )
    parser.add_argument(
        "--rem-stream",
        action="store_true",
        help="Stream REM ticks live & include [Tick N Thinking] in /show R# (same as /remthink stream on)",
    )
    parser.add_argument(
        "--no-remthink",
        action="store_true",
        help="Disable <think> during REM ticks on reasoning models from startup (same as /remthink off)",
    )
    parser.add_argument(
        "--rem-tokens",
        type=int,
        default=None,
        help="Pin startup REM tick token cap (50-2048; same as /remtokens <N>)",
    )
    parser.add_argument(
        "--dream-context",
        type=str,
        default=None,
        help="Startup /dreamcontext snapshot width: 'default', 'full', or integer 80-4000",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow loading Hugging Face checkpoints that execute custom remote modeling code (opt-in)",
    )
    return parser.parse_args(argv)


def main():
    args = parse_cli_args()
    rt = OneirosRuntime(
        model_arg=args.model,
        dtype_name=args.dtype,
        enable_thinking=args.think,
        num_threads=args.threads,
        device_name=args.device,
        trust_remote_code=getattr(args, "trust_remote_code", False),
    )

    if args.calibrate:
        run_calibration_diagnostic(rt)
        if not args.selftest:
            sys.exit(0)

    if args.selftest:
        ok = run_regression_suite(rt)
        sys.exit(0 if ok else 1)

    session_id = time.strftime("%Y%m%d-%H%M%S")
    memory_store = load_memory(rt.memory_file)
    _np_slug = re.sub(r'^nrem_memory_v5_4_|\.json$', '', os.path.basename(rt.memory_file))
    notepad_paths = build_notepad_paths(_np_slug)
    icmd_enabled = True
    nrem_req_mode = "ask"  # "ask" (pre-execution operator approval) or "auto"
    post_nrem_mute_on = "on"
    post_rem_mute_on = "on"
    chat_history = []
    unconsolidated_history = []
    vector_buffer = []
    promoted_rem_notes = []
    pending_log_snapshots = []

    shadow_on = True
    automod_on = True
    autoloop_on = False
    posthoc_diag_on = False
    gatekeeper_mode = "auto"

    base_alpha = DEFAULT_ALPHA
    user_custom_tokens = None
    think_stream_on = False
    last_wake_think = ""
    rem_tick_max_tokens = int(rt.profile.get("rem_tick_max_tokens", REM_TICK_MAX_TOKENS))
    user_custom_rem_tokens = None
    dream_context_chars = DEFAULT_DREAM_CONTEXT_CHARS
    # v5.5 Startup CLI Overrides (Colab Control Panel + Local Flags)
    _cli_startup_notes = []
    if getattr(args, "rem_stream", False):
        rt.rem_think_stream_on = True
        _cli_startup_notes.append("REM stream=ON")
    if getattr(args, "think_stream", False) and rt.is_thinking_model:
        think_stream_on = True
        _cli_startup_notes.append("Wake think stream=ON")
    if getattr(args, "no_remthink", False) and rt.is_thinking_model:
        rt.rem_think_enabled = False
        if user_custom_rem_tokens is None:
            rem_tick_max_tokens = REM_TICK_MAX_TOKENS
        _cli_startup_notes.append("REM think=OFF")
    if getattr(args, "rem_tokens", None) is not None:
        user_custom_rem_tokens = clamp_rem_tokens(args.rem_tokens)
        rem_tick_max_tokens = user_custom_rem_tokens
        _cli_startup_notes.append(f"REM cap={rem_tick_max_tokens} tok")
    if getattr(args, "dream_context", None):
        try:
            dream_context_chars, _dc_lbl = parse_dream_context_arg(args.dream_context)
            _cli_startup_notes.append(f"DreamContext={_dc_lbl}")
        except ValueError:
            print(f"  [Warning] Ignoring invalid --dream-context: {args.dream_context!r}")
    if _cli_startup_notes:
        print(f"  [Startup CLI] {' | '.join(_cli_startup_notes)}")
    max_new_tokens = resolve_wake_token_budget(
        rt.profile, wake_think_on=rt.should_think_for_phase("wake"), user_custom_tokens=user_custom_tokens
    )
    max_history_messages = clamp_history_cap(DEFAULT_MAX_HISTORY_MESSAGES, is_gemma=rt.is_gemma)

    turn_counter = 0
    loop_streak = 0
    loop_override_next = False
    mute_next_reason = None

    prev_self_vec = None
    prev_reply_text = None
    prev_state_header = "[INTERNAL_STATE: self_sim=N/A | shadow_pull=N/A | sampling_ent=N/A]"
    next_shadow_plan = {
        "action": "KEEP",
        "vector": None,
        "alpha": 0.0,
        "targets": [],
        "label": "OFF (baseline)",
        "short_label": "OFF(baseline)",
        "reason": "Turn 1 baseline",
    }

    approved_rem_count = len(load_approved_rem_notes(rt.rem_log_file))
    wake_think_lbl = "ON" if rt.should_think_for_phase("wake") else "OFF"
    rem_think_lbl = "ON" if rt.should_think_for_phase("rem_tick") else "OFF"
    print("\n=========================================================================")
    print("  ONEIROS LOOM — WAKE LOOP v5.6.7 (UNIVERSAL BACKBONE + REASONING ADAPTER)")
    print(
        f"  Session: {session_id} | Model: {rt.model_label} ({rt.actual_dtype} | {rt.device_reason}) | "
        f"Layer {rt.sensor_layer}/{rt.num_layers}"
    )
    print(
        f"  Profile: {rt.profile['name']} | Assistant: {rt.assistant_name} | "
        f"History Cap (/history): {max_history_messages} msgs | Max Reply: {max_new_tokens} tok"
    )
    print(
        f"  Thinking Adapter: mode={rt.thinking_mode} | Wake /think: {wake_think_lbl} "
        f"(stream={'ON' if think_stream_on else 'OFF'}) | REM Ticks: {rem_think_lbl} ({rem_tick_max_tokens} tok)"
    )
    print(f"  Telemetry: Direct Generation-Time Capture ({CALIBRATION_VERSION}) + span separation")
    print(
        f"  Path A Hook: Mode C (Gen-Only, Step-0 guarded) | "
        f"Cruise: SOFT=0.40, NORMAL=0.55 (cap {CRUISE_MAX_ALPHA:.2f}) | Bursts: 0.80/1.20"
    )
    print(
        f"  Wake Compound Brake: lock>={rt.profile['wake_extreme_sim_threshold']} OR "
        f"(sim>={rt.profile['wake_collapse_sim_threshold']} & [ent<={rt.profile['wake_compound_ent_threshold']} | "
        f"ov>={rt.profile['wake_bigram_overlap_threshold']}]) OR "
        f"(ent<={rt.profile['wake_collapse_ent_threshold']} & tok>={WAKE_COLLAPSE_MIN_ENT_TOKENS}, T>=2) | "
        f"GK Dup: >={rt.profile['gatekeeper_dup_threshold']}"
    )
    print(
        f"  Phase 3.4 REM (/rem): Default {REM_DEFAULT_TICKS} ticks (max {REM_MAX_TICKS}) @ "
        f"alpha={REM_DEFAULT_ALPHA:.2f} | {rem_tick_max_tokens} tok/tick (/remtokens) | "
        f"DreamContext: {'FULL' if dream_context_chars is None else str(dream_context_chars) + 'ch'} (/dreamcontext)"
    )
    print(
        f"  Memory ({rt.memory_file}): {len(memory_store['verified_facts'])} fact(s), "
        f"{len(memory_store['summaries'])} note(s) | REM Approved ({rt.rem_log_file}): {approved_rem_count}"
    )
    print(
        f"  DevLog: {rt.dev_log_file} | RemLog: {rt.rem_log_file} (clean slate, per-model isolated)"
    )
    _np_txt = load_active_notepad(notepad_paths)
    _np_idx = load_notepad_archive_index(notepad_paths)
    print(f"  Notepad ({notepad_paths['active_file']}): {len(_np_txt)} chars | {len(_np_idx)} archived version(s)")
    print(f"  Instance Commands (/icmd): {'ON' if icmd_enabled else 'OFF'} (!notepad, !read_archive, !log, !memory, !rem, !steer, !request_nrem, !help) | /nremreq: {nrem_req_mode} | /phasemute: nrem={'ON' if post_nrem_mute_on else 'OFF'},rem={'ON' if post_rem_mute_on else 'OFF'}")
    print(
        "  Commands: /think <on|off|show|stream on|off>, /remthink <on|off|stream on|off>, /remtokens <50-2048|default>,\n"
        "            /dreamcontext <80-4000|full|default>, /tokens <50-2048|default>,\n"
        "            /rem [ticks] [alpha] [seed], /remlog [n], /promote <R#|list|clear>,\n"
        "            /show <memory|icmd|notepad [v##]|remlog [full] [n]|log [n]|R#|list|clear>, /reflect [+prev|+memory|+R#|+v##] [note], /notepad, /history <2-40>,\n"
        "            /calibrate, /shadow on|off, /automod on|off, /alpha <0-6.0>, /buffer,\n"
        "            /log, /posthoc on|off, /selftest, /autoloop on|off,\n"
        "            /gatekeeper auto|ask, /nrem, /memory, /clearmemory, /quit"
    )
    print("=========================================================================\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nShutting down Oneiros Loom cleanly.")
            break

        if not user_text:
            continue

        lower = user_text.lower()

        # --- Slash Commands ---
        if lower == "/quit":
            print("Shutting down Oneiros Loom cleanly.")
            break

        if lower == "/selftest":
            run_regression_suite(rt)
            continue

        if lower == "/calibrate":
            run_calibration_diagnostic(rt)
            continue

        if lower.startswith("/shadow"):
            parts = lower.split()
            if len(parts) == 2 and parts[1] in ("on", "off"):
                shadow_on = (parts[1] == "on")
                print(f"  [Config] Path A shadow hook: {'ON' if shadow_on else 'OFF'}\n")
            else:
                print(f"  [Config] Path A shadow hook is currently {'ON' if shadow_on else 'OFF'} (use /shadow on|off)\n")
            continue

        if lower.startswith("/automod"):
            parts = lower.split()
            if len(parts) == 2 and parts[1] in ("on", "off"):
                automod_on = (parts[1] == "on")
                print(f"  [Config] Bounded Steering Controller (/automod): {'ON' if automod_on else 'OFF'}\n")
            else:
                print(f"  [Config] /automod is currently {'ON' if automod_on else 'OFF'} (use /automod on|off)\n")
            continue

        if lower.startswith("/autoloop"):
            parts = lower.split()
            if len(parts) == 2 and parts[1] in ("on", "off"):
                autoloop_on = (parts[1] == "on")
                loop_streak = 0
                print(f"  [Config] Automated loop override (/autoloop): {'ON' if autoloop_on else 'OFF'}\n")
            else:
                print(f"  [Config] /autoloop is currently {'ON' if autoloop_on else 'OFF'} (use /autoloop on|off)\n")
            continue

        if lower.startswith("/posthoc"):
            parts = lower.split()
            if len(parts) == 2 and parts[1] in ("on", "off"):
                posthoc_diag_on = (parts[1] == "on")
                print(f"  [Config] Optional post-hoc diagnostic comparison: {'ON' if posthoc_diag_on else 'OFF'}\n")
            else:
                print(f"  [Config] /posthoc is currently {'ON' if posthoc_diag_on else 'OFF'}\n")
            continue

        if lower.startswith("/alpha"):
            parts = user_text.split()
            if len(parts) == 2:
                try:
                    val = float(parts[1])
                    base_alpha = max(0.0, min(MAX_MANUAL_ALPHA, val))
                    warn = " (high-drift zone)" if base_alpha > rt.profile["rem_high_alpha_warning"] else ""
                    print(f"  [Config] Base manual alpha set to {base_alpha:.2f}{warn}\n")
                except ValueError:
                    print("  [Usage] /alpha <0.0-6.0>\n")
            else:
                print(f"  [Config] Base manual alpha: {base_alpha:.2f}\n")
            continue

        if lower == "/think" or lower.startswith("/think "):
            parts = lower.split()
            if len(parts) == 1:
                w_st = "ON" if rt.should_think_for_phase("wake") else "OFF"
                r_st = "ON" if rt.should_think_for_phase("rem_tick") else "OFF"
                print(
                    f"  [Think] Adapter={rt.thinking_mode} | Wake={w_st} (max={max_new_tokens} tok) | "
                    f"Stream={'ON' if think_stream_on else 'OFF'} | REM Ticks={r_st} ({rem_tick_max_tokens} tok) | "
                    f"Saved last trace={'YES' if last_wake_think else 'NO'}\n"
                    "  [Usage] /think on | /think off | /think show | /think stream on|off\n"
                )
            elif parts[1] in ("on", "off"):
                want_on = (parts[1] == "on")
                rt.enable_thinking = want_on
                if not rt.is_thinking_model:
                    print(
                        f"  [Think] Flag set to {'ON' if want_on else 'OFF'}, but '{rt.model_label}' "
                        "has no native <think> capability (mode=none); Wake stays standard.\n"
                    )
                else:
                    max_new_tokens = resolve_wake_token_budget(
                        rt.profile, wake_think_on=want_on, user_custom_tokens=user_custom_tokens
                    )
                    pin_note = " (custom /tokens pin preserved)" if user_custom_tokens is not None else ""
                    print(
                        f"  [Think] Wake thinking: {'ON' if want_on else 'OFF'} | "
                        f"Max Reply: {max_new_tokens} tok{pin_note} | "
                        f"CoT stdout stream: {'ON' if think_stream_on else 'OFF (hidden; use /think show)'}\n"
                    )
            elif parts[1] in ("show", "last"):
                if not last_wake_think:
                    print("  [Think Show] No thinking trace captured on the previous Wake turn.\n")
                else:
                    print("\n--- [LAST WAKE THINKING TRACE (READ-ONLY — NOT IN CHAT HISTORY)] ---")
                    print(last_wake_think)
                    print("--- [END THINKING TRACE] ---\n")
            elif parts[1] == "stream":
                if len(parts) == 3 and parts[2] in ("on", "off"):
                    think_stream_on = (parts[2] == "on")
                    print(
                        f"  [Think] Live CoT terminal streaming: "
                        f"{'ON (prints [Thinking] box)' if think_stream_on else 'OFF (hidden; use /think show)'}\n"
                    )
                else:
                    print(f"  [Think] Live CoT streaming is {'ON' if think_stream_on else 'OFF'} (use /think stream on|off)\n")
            else:
                print("  [Usage] /think <on|off|show|stream on|off>\n")
            continue

        if lower == "/remthink" or lower.startswith("/remthink "):
            parts = lower.split()
            if len(parts) >= 2 and parts[1] == "stream":
                if len(parts) == 2:
                    st_s = "ON" if getattr(rt, "rem_think_stream_on", False) else "OFF"
                    print(
                        f"  [Think] REM live streaming & /show R# thinking traces: {st_s}\n"
                        "  [Usage] /remthink stream on | /remthink stream off\n"
                    )
                elif parts[2] in ("on", "off"):
                    rt.rem_think_stream_on = (parts[2] == "on")
                    st_s = "ON" if rt.rem_think_stream_on else "OFF"
                    if rt.is_thinking_model:
                        detail = (
                            "streams [Thinking] + reflection live during /rem AND includes REM thinking in "
                            "/show R# & /show remlog full (obeying /dreamcontext)"
                            if rt.rem_think_stream_on
                            else "hidden during /rem; /show R# omits raw REM thinking traces"
                        )
                    else:
                        detail = (
                            "streams live REM tick prose token-by-token during /rem"
                            if rt.rem_think_stream_on
                            else "prints completed REM ticks after each tick finishes"
                        )
                    print(f"  [Think] REM live stream: {st_s} ({detail})\n")
                else:
                    print("  [Usage] /remthink stream <on|off>\n")
            elif not rt.is_thinking_model:
                st_s = "ON" if getattr(rt, "rem_think_stream_on", False) else "OFF"
                print(
                    f"  [Think] '{rt.model_label}' has no native <think> capability (mode=none); REM ticks stay standard.\n"
                    f"  [Think] REM live prose stream is currently {st_s} (use /remthink stream on|off).\n"
                )
            elif len(parts) == 1:
                r_st = "ON" if rt.should_think_for_phase("rem_tick") else "OFF"
                st_s = "ON" if getattr(rt, "rem_think_stream_on", False) else "OFF"
                pin_note = "pinned" if user_custom_rem_tokens is not None else "auto"
                print(
                    f"  [Think] REM thinking: {r_st} | Tick Cap: {rem_tick_max_tokens} tok ({pin_note}) | "
                    f"REM Stream & Snapshot Think: {st_s}\n"
                    "  [Usage] /remthink on | /remthink off | /remthink stream on|off\n"
                )
            elif parts[1] in ("on", "off"):
                want_rem_on = (parts[1] == "on")
                rt.rem_think_enabled = want_rem_on
                if user_custom_rem_tokens is None:
                    rem_tick_max_tokens = (
                        int(rt.profile.get("rem_tick_max_tokens", REM_TICK_MAX_TOKENS))
                        if want_rem_on
                        else REM_TICK_MAX_TOKENS
                    )
                pin_note = " (custom /remtokens pin preserved)" if user_custom_rem_tokens is not None else ""
                r_lbl = "ON" if want_rem_on else "OFF"
                print(f"  [Think] REM thinking: {r_lbl} | Tick Cap: {rem_tick_max_tokens} tok{pin_note}\n")
            else:
                print("  [Usage] /remthink <on|off|stream on|off>\n")
            continue
        if lower == "/remtokens" or lower.startswith("/remtokens "):
            parts = user_text.split()
            if len(parts) == 2:
                if parts[1].lower() in ("default", "reset"):
                    user_custom_rem_tokens = None
                    rem_tick_max_tokens = (
                        int(rt.profile.get("rem_tick_max_tokens", REM_TICK_MAX_TOKENS))
                        if rt.should_think_for_phase("rem_tick")
                        else REM_TICK_MAX_TOKENS
                    )
                    print(f"  [Config] REM tick token cap reset to auto default: {rem_tick_max_tokens} tok\n")
                else:
                    try:
                        user_custom_rem_tokens = clamp_rem_tokens(int(parts[1]))
                        rem_tick_max_tokens = user_custom_rem_tokens
                        print(f"  [Config] REM tick token cap pinned to {rem_tick_max_tokens} tok (use /remtokens default to unpin)\n")
                    except ValueError:
                        print(f"  [Usage] /remtokens <{REM_MIN_TICK_TOKENS}-{REM_MAX_TICK_TOKENS}|default>\n")
            else:
                auto_def = int(rt.profile.get("rem_tick_max_tokens", REM_TICK_MAX_TOKENS)) if rt.should_think_for_phase("rem_tick") else REM_TICK_MAX_TOKENS
                pin_lbl = "pinned" if user_custom_rem_tokens is not None else "auto"
                print(f"  [Config] REM tick token cap: {rem_tick_max_tokens} tok ({pin_lbl}, auto default={auto_def})\n")
            continue

        if lower == "/dreamcontext" or lower.startswith("/dreamcontext "):
            parts = user_text.split()
            if len(parts) == 2:
                try:
                    dream_context_chars, dc_lbl = parse_dream_context_arg(parts[1])
                    print(f"  [Config] REM tick viewing window (/remlog & /show R#) set to: {dc_lbl}\n")
                except ValueError:
                    print(f"  [Usage] /dreamcontext <{MIN_DREAM_CONTEXT_CHARS}-{MAX_DREAM_CONTEXT_CHARS}|full|default>\n")
            else:
                cur_lbl = "FULL (unclipped)" if dream_context_chars is None else f"{dream_context_chars} chars"
                print(f"  [Config] REM tick viewing window: {cur_lbl} (use /dreamcontext <80-4000|full|default>)\n")
            continue

        if lower.startswith("/tokens"):
            parts = user_text.split()
            if len(parts) == 2:
                if parts[1].lower() in ("default", "reset"):
                    user_custom_tokens = None
                    max_new_tokens = resolve_wake_token_budget(
                        rt.profile, wake_think_on=rt.should_think_for_phase("wake"), user_custom_tokens=None
                    )
                    print(f"  [Config] Max reply tokens reset to auto default: {max_new_tokens} tok\n")
                else:
                    try:
                        user_custom_tokens = max(50, min(2048, int(parts[1])))
                        max_new_tokens = user_custom_tokens
                        print(f"  [Config] Max reply tokens pinned to {max_new_tokens} (use /tokens default to unpin)\n")
                    except ValueError:
                        print("  [Usage] /tokens <50-2048|default>\n")
            else:
                pin = "pinned" if user_custom_tokens is not None else "auto"
                print(f"  [Config] Max reply tokens: {max_new_tokens} ({pin})\n")
            continue

        if lower.startswith("/history"):
            parts = user_text.split()
            if len(parts) == 2:
                try:
                    req = int(parts[1])
                    max_history_messages = clamp_history_cap(req, is_gemma=rt.is_gemma)
                    note = " (even-clamped for Gemma 2)" if (rt.is_gemma and req != max_history_messages) else ""
                    print(f"  [Config] Active Wake history cap set to {max_history_messages} messages{note}\n")
                except ValueError:
                    print(f"  [Usage] /history <{MIN_HISTORY_MESSAGES}-{MAX_HISTORY_MESSAGES_CEILING}>\n")
            else:
                print(f"  [Config] Active Wake history cap: {max_history_messages} messages\n")
            continue

        if lower.startswith("/gatekeeper"):
            parts = lower.split()
            if len(parts) == 2 and parts[1] in ("auto", "ask"):
                gatekeeper_mode = parts[1]
                print(f"  [Config] Gatekeeper mode set to '{gatekeeper_mode}'\n")
            else:
                print(f"  [Config] Gatekeeper mode is '{gatekeeper_mode}' (use /gatekeeper auto|ask)\n")
            continue

        if lower in ("/buffer", "/bank"):
            print(f"\n  [Vector Buffer ({len(vector_buffer)}/{MAX_VECTOR_BUFFER}, newest first)]")
            if not vector_buffer:
                print("    (empty)")
            for entry in reversed(vector_buffer):
                print(
                    f"    - T{entry['turn_id']}: \"{entry['preview']}\" "
                    f"(sim={fmt_opt(entry['self_sim'])}, pull={fmt_opt(entry['shadow_pull'])}, "
                    f"samp_ent={fmt_opt(entry['sampling_entropy'])})"
                )
            print()
            continue

        if lower == "/log":
            recent = read_recent_dev_log(limit=8, path=rt.dev_log_file)
            print("\n" + format_devlog_snapshot(recent, rt.dev_log_file) + "\n")
            continue

        if lower == "/memory":
            approved_rem = load_approved_rem_notes(rt.rem_log_file)
            print(
                "\n"
                + format_memory_snapshot(
                    memory_store, approved_rem, promoted_rem_notes, rt.memory_file, rt.rem_log_file
                )
                + "\n"
            )
            _refs = memory_store.get("self_reflections", [])
            print(f"  NREM Self-Reflections ({len(_refs)} | provenance=nrem_self_reflection):")
            if not _refs:
                print("    (none)")
            for _i, _rf in enumerate(_refs, start=1):
                print(f"    {_i}. [{_rf.get('timestamp', '?')} | {_rf.get('provenance', 'nrem_self_reflection')}] {_rf.get('reflection', '')}")
            continue

        if lower == "/clearmemory":
            memory_store = empty_memory_store()
            save_memory(memory_store, rt.memory_file)
            print(f"  [Memory] Cleared {rt.memory_file} (isolated {rt.rem_log_file} untouched).\n")
            continue

        if lower == "/phasemute" or lower.startswith("/phasemute "):
            _pm_parts = user_text.strip().lower().split()
            _pm_valid = ("on", "off", "strict")
            if len(_pm_parts) == 1:
                print(f"  [PhaseMute] Post-NREM: {normalize_phasemute_mode(post_nrem_mute_on)} | Post-REM: {normalize_phasemute_mode(post_rem_mute_on)}")
                print("  Usage: /phasemute <on|off|strict>  OR  /phasemute <nrem|rem> <on|off|strict>")
                print("         on = smart default (yields to self-directed !steer) | off = disabled | strict = always mute\n")
            elif len(_pm_parts) == 2 and _pm_parts[1] in _pm_valid:
                post_nrem_mute_on = _pm_parts[1]
                post_rem_mute_on = _pm_parts[1]
                print(f"  [PhaseMute] Post-NREM and Post-REM auto-mutes set to: {_pm_parts[1].upper()}\n")
            elif len(_pm_parts) == 3 and _pm_parts[1] in ("nrem", "rem") and _pm_parts[2] in _pm_valid:
                if _pm_parts[1] == "nrem":
                    post_nrem_mute_on = _pm_parts[2]
                else:
                    post_rem_mute_on = _pm_parts[2]
                print(f"  [PhaseMute] Post-{_pm_parts[1].upper()} auto-mute set to: {_pm_parts[2].upper()} (nrem={normalize_phasemute_mode(post_nrem_mute_on)}, rem={normalize_phasemute_mode(post_rem_mute_on)})\n")
            else:
                print("  Usage: /phasemute [nrem|rem] <on|off|strict>\n")
            continue
        if lower == "/icmd" or lower.startswith("/icmd "):
            _ic_arg = user_text.strip()[len("/icmd"):].strip().lower()
            if _ic_arg in ("on", "true", "1"):
                icmd_enabled = True
                print("  [Config] Instance Commands (!notepad, !read_archive, !log, !memory, !rem, !steer, !request_nrem, !help): ON\n")
            elif _ic_arg in ("off", "false", "0"):
                icmd_enabled = False
                print("  [Config] Instance Commands: OFF (blind epistemic mode)\n")
            else:
                print(f"  [Config] Instance Commands: {'ON' if icmd_enabled else 'OFF'} | Usage: /icmd on|off\n")
            continue
        if lower == "/nremreq" or lower.startswith("/nremreq "):
            _nr_arg = user_text.strip()[len("/nremreq"):].strip().lower()
            if _nr_arg in ("ask", "manual", "approve"):
                nrem_req_mode = "ask"
                print("  [Config] Instance !request_nrem mode: ASK (requires operator y/n before activating NREM)\n")
            elif _nr_arg in ("auto", "on"):
                nrem_req_mode = "auto"
                print("  [Config] Instance !request_nrem mode: AUTO (activates NREM automatically when requested)\n")
            else:
                print(f"  [Config] Instance !request_nrem mode: {nrem_req_mode} | Usage: /nremreq ask|auto\n")
            continue
        if lower == "/notepad":
            print("\n" + format_notepad_snapshot(notepad_paths) + "\n")
            continue
        if lower == "/reflect" or lower.startswith("/reflect "):
            _ref_raw = user_text.strip()[len("/reflect"):].strip()
            _ref_inc_prev, _ref_mods, _ref_guidance = parse_notepad_modifiers(_ref_raw)
            _ref_desk = resolve_notepad_desk_refs(
                _ref_mods,
                notepad_paths,
                memory_store,
                rem_log_file=rt.rem_log_file,
                promoted_rem_notes=promoted_rem_notes,
                memory_file=rt.memory_file,
                dream_context_chars=dream_context_chars,
                include_rem_think=getattr(rt, "rem_think_stream_on", False),
            )
            run_notepad_revision_pass(
                rt, notepad_paths, chat_history, memory_store,
                trigger="manual /reflect", user_guidance=_ref_guidance,
                live_dev_record=None, promoted_rem_notes=promoted_rem_notes,
                include_prev=_ref_inc_prev, extra_refs=_ref_desk,
            )
            continue
        if lower == "/nrem":
            chat_history, unconsolidated_history, memory_store, ran, _ = run_nrem_consolidation(
                rt, chat_history, unconsolidated_history, memory_store,
                reason="Manual /nrem", gatekeeper_mode=gatekeeper_mode, save_path=rt.memory_file,
            announce_post_mute=False)
            if ran:
                _pm_mute, _pm_reason, _pm_code, _pm_msg = evaluate_phase_mute_policy(
                    "nrem", post_nrem_mute_on, pending_shadow_plan=next_shadow_plan, existing_mute_reason=mute_next_reason
                )
                mute_next_reason = _pm_reason
                print(_pm_msg + "\n")
            continue

        if lower == "/rem" or lower.startswith("/rem "):
            arg_str = user_text[4:].strip()
            r_ticks, r_alpha, r_seed = parse_rem_command(arg_str)
            run_rem_sandbox(
                rt=rt,
                memory_store=memory_store,
                chat_history=chat_history,
                vector_buffer=vector_buffer,
                session_id=session_id,
                ticks=r_ticks,
                dream_alpha=r_alpha,
                custom_seed=r_seed,
                gatekeeper_mode=gatekeeper_mode,
                dev_log_path=rt.dev_log_file,
                rem_log_path=rt.rem_log_file,
                tick_max_tokens=rem_tick_max_tokens,
            announce_post_mute=False)
            _pm_mute, _pm_reason, _pm_code, _pm_msg = evaluate_phase_mute_policy(
                "rem", post_rem_mute_on, pending_shadow_plan=next_shadow_plan, existing_mute_reason=mute_next_reason
            )
            mute_next_reason = _pm_reason
            print(_pm_msg + "\n")
            continue

        if lower == "/remlog" or lower.startswith("/remlog "):
            parts = user_text.split()
            limit = 5
            if len(parts) >= 2 and parts[1].isdigit():
                limit = max(1, int(parts[1]))
            recs = read_rem_log(limit=limit, path=rt.rem_log_file)
            print(
                "\n"
                + format_rem_snapshot(
                    recs, rt.rem_log_file, compact=False, tick_max_chars=dream_context_chars
                , include_think=bool(getattr(rt, "rem_think_stream_on", False)))
                + "\n"
            )
            continue

        if lower == "/promote" or lower.startswith("/promote "):
            arg = user_text[8:].strip()
            if not arg or arg.lower() == "list":
                if not promoted_rem_notes:
                    print("  [Promote] No REM hypotheses currently staged in Wake (promoted=NONE).\n")
                else:
                    print(f"  [Promote] Currently staged in Wake ({len(promoted_rem_notes)}):")
                    for p in promoted_rem_notes:
                        print(f"    - {p['rem_id']} ({p.get('seed_source')}): {p['candidate_insight']}")
                    print()
            elif arg.lower() == "clear":
                promoted_rem_notes = []
                print("  [Promote] Cleared all promoted REM hypotheses from session-scoped Wake context.\n")
            else:
                target_id = arg.upper()
                approved_rem = load_approved_rem_notes(rt.rem_log_file)
                match = next((r for r in approved_rem if str(r.get("rem_id", "")).upper() == target_id), None)
                if match is None:
                    print(f"  [Promote] No Gatekeeper-approved REM record found with ID '{target_id}'.\n")
                elif any(p["rem_id"] == match["rem_id"] for p in promoted_rem_notes):
                    print(f"  [Promote] {match['rem_id']} is already staged in Wake.\n")
                else:
                    promoted_rem_notes.append({
                        "rem_id": match["rem_id"],
                        "provenance": match.get("provenance", "rem_experimental"),
                        "seed_source": match.get("seed_source", "unknown"),
                        "seed_text": match.get("seed_text", ""),
                        "gatekeeper_decision": match.get("gatekeeper_decision", "APPROVE"),
                        "verification_status": "UNVERIFIED",
                        "candidate_insight": match.get("candidate_insight", ""),
                    })
                    print(
                        f"  [Promote] Staged {match['rem_id']} into session-scoped Wake context "
                        f"(UNVERIFIED experimental hypothesis; use /promote clear to remove).\n"
                    )
            continue

        if lower == "/show" or lower.startswith("/show "):
            arg = user_text[5:].strip()
            tokens = arg.split()
            if not tokens or tokens[0].lower() == "list":
                if not pending_log_snapshots:
                    print("  [Show] No 1-turn read-only log snapshots queued for the next Wake turn.\n")
                else:
                    print(f"  [Show] Queued for next Wake turn ONLY: {[s['label'] for s in pending_log_snapshots]}\n")
                continue
            cmd = tokens[0].lower()
            if cmd == "clear":
                pending_log_snapshots = []
                print("  [Show] Cleared all queued 1-turn log snapshots.\n")
            elif cmd in ("icmd", "commands"):
                _icmd_snap = format_instance_commands_snapshot(icmd_enabled=icmd_enabled, nrem_req_mode=nrem_req_mode, phasemute_nrem=post_nrem_mute_on, phasemute_rem=post_rem_mute_on)
                pending_log_snapshots.append({"label": "icmd", "content": _icmd_snap})
                print("  [Show] Attached 1-turn read-only Instance Command Reference Card (icmd) to your next Wake message.\n")
            elif cmd == "memory":
                approved_rem = load_approved_rem_notes(rt.rem_log_file)
                content = format_memory_snapshot(
                    memory_store, approved_rem, promoted_rem_notes, rt.memory_file, rt.rem_log_file
                )
                pending_log_snapshots.append({"label": "memory", "content": content})
                print("  [Show] Attached 1-turn read-only MEMORY snapshot to your next Wake message.\n")
            elif cmd == "notepad" or cmd.startswith("notepad "):
                _np_parts = user_text.strip().split()
                _np_arg = _np_parts[2] if len(_np_parts) >= 3 else None
                _np_snap = format_notepad_snapshot(notepad_paths, _np_arg)
                _np_lbl = f"notepad:{_np_arg}" if _np_arg else "notepad"
                pending_log_snapshots.append({"label": _np_lbl, "content": _np_snap})
                print(f"  [Show] Attached 1-turn read-only snapshot ({_np_lbl}) to your next Wake message.\n")
            elif cmd == "log":
                n = int(tokens[1]) if (len(tokens) >= 2 and tokens[1].isdigit()) else 8
                recs = read_recent_dev_log(limit=max(1, n), path=rt.dev_log_file)
                content = format_devlog_snapshot(recs, rt.dev_log_file)
                pending_log_snapshots.append({"label": f"log({len(recs)})", "content": content})
                print(f"  [Show] Attached 1-turn read-only DEVLOG snapshot ({len(recs)} turn(s)) to your next Wake message.\n")
            elif cmd == "remlog":
                compact_view = True
                n = 5
                for tok in tokens[1:]:
                    if tok.lower() == "full":
                        compact_view = False
                    elif tok.isdigit():
                        n = max(1, int(tok))
                recs = read_rem_log(limit=n, path=rt.rem_log_file)
                content = format_rem_snapshot(
                    recs, rt.rem_log_file, compact=compact_view, tick_max_chars=dream_context_chars
                , include_think=bool(getattr(rt, "rem_think_stream_on", False)))
                mode_lbl = "full" if not compact_view else "compact"
                pending_log_snapshots.append({"label": f"remlog:{mode_lbl}({len(recs)})", "content": content})
                print(
                    f"  [Show] Attached 1-turn read-only REMLOG snapshot ({len(recs)} run(s), {mode_lbl}) "
                    "to your next Wake message.\n"
                )
            elif all(re.fullmatch(r"R\d+", t, re.IGNORECASE) for t in tokens):
                wanted = [t.upper() for t in tokens]
                all_rem = read_rem_log(limit=None, path=rt.rem_log_file)
                matched = [r for r in all_rem if str(r.get("rem_id", "")).upper() in wanted]
                if not matched:
                    print(f"  [Show] No REM records matched {wanted}.\n")
                else:
                    content = format_rem_snapshot(
                        matched, rt.rem_log_file, compact=False, tick_max_chars=dream_context_chars
                    , include_think=bool(getattr(rt, "rem_think_stream_on", False)))
                    lbl = "+".join(r["rem_id"] for r in matched)
                    pending_log_snapshots.append({"label": lbl, "content": content})
                    print(f"  [Show] Attached 1-turn read-only full REM snapshot ({lbl}) to your next Wake message.\n")
            else:
                print("  [Usage] /show <memory|remlog [full] [n]|log [n]|R1 [R2 ...]|list|clear>\n")
            continue

        if lower == "/paste" or lower.startswith("/paste "):
            _paste_init = user_text[len("/paste"):].lstrip(" \t")
            _pasted = read_multiline_paste(initial_line=_paste_init)
            if not _pasted:
                continue
            user_text = _pasted
            lower = user_text.lower()
            print(f"  [Paste Mode] Captured {len(user_text.splitlines())} line(s) ({len(user_text)} chars) — sending as 1 Wake turn.")
        elif user_text.startswith("/"):
            print(f"  [Unknown command] {user_text}\n")
            continue

        # --- Phase 1: Active Wake Generation ---
        turn_counter += 1
        active_snapshots = pending_log_snapshots[:]
        pending_log_snapshots = []  # Strictly 1-turn ephemeral

        active_mute_reason = mute_next_reason
        mute_next_reason = None

        capture, applied_vec, applied_alpha, hook_label = generate_wake_reply(
            rt=rt,
            user_text=user_text,
            chat_history=chat_history,
            memory_store=memory_store,
            state_header=prev_state_header,
            loop_override=loop_override_next,
            shadow_plan=next_shadow_plan,
            shadow_on=shadow_on,
            mute_reason=active_mute_reason,
            max_new_tokens=max_new_tokens,
            max_history_messages=max_history_messages,
            promoted_rem_notes=promoted_rem_notes,
            log_snapshots=active_snapshots,
            think_stream_on=think_stream_on,
        notepad_paths=notepad_paths, icmd_enabled=icmd_enabled, nrem_req_mode=nrem_req_mode)
        loop_override_next = False
        last_wake_think = capture.get("think_text", "")
        wake_think_unclosed = bool(capture.get("think_unclosed", False))
        reply_text = sanitize_assistant_for_history(capture["reply_text"], tokenizer=rt.tokenizer)

        # Generation-time centered vectors
        vec_pre_centered = (
            capture["vec_pre_raw"] - rt.gen_baseline_hum
            if capture["vec_pre_raw"] is not None else None
        )
        vec_post_centered = (
            capture["vec_post_raw"] - rt.gen_baseline_hum
            if capture["vec_post_raw"] is not None else None
        )

        self_sim_pre = (
            cosine_sim(prev_self_vec, vec_pre_centered)
            if (prev_self_vec is not None and vec_pre_centered is not None) else None
        )
        self_sim_post = (
            cosine_sim(prev_self_vec, vec_post_centered)
            if (prev_self_vec is not None and vec_post_centered is not None) else None
        )
        shadow_pull_pre = (
            cosine_sim(applied_vec, vec_pre_centered)
            if (applied_vec is not None and vec_pre_centered is not None) else None
        )
        shadow_pull_post = (
            cosine_sim(applied_vec, vec_post_centered)
            if (applied_vec is not None and vec_post_centered is not None) else None
        )
        prefill_to_reply_sim = (
            cosine_sim(capture["prefill_last_pos"] - rt.gen_baseline_hum, vec_pre_centered)
            if (capture["prefill_last_pos"] is not None and vec_pre_centered is not None) else None
        )
        delta_norm = (
            (capture["vec_post_raw"] - capture["vec_pre_raw"]).norm().item()
            if (capture["vec_post_raw"] is not None and capture["vec_pre_raw"] is not None) else None
        )
        wake_bigram_overlap = (
            compute_bigram_overlap(prev_reply_text, reply_text)
            if prev_reply_text else None
        )

        posthoc_diag = None
        if posthoc_diag_on:
            ph_raw, ph_ent = rt.inspect_text_posthoc(reply_text)
            posthoc_diag = {
                "posthoc_entropy": round_opt(ph_ent),
                "posthoc_vec_norm": round_opt((ph_raw - rt.posthoc_baseline_hum).norm().item()),
            }

        post_tag = (
            f" | post_pull={fmt_opt(shadow_pull_post)} delta={fmt_opt(delta_norm)}"
            if capture["post_steering_available"] else ""
        )
        telemetry_line = (
            f"self_sim={fmt_opt(self_sim_pre)} | shadow_pull={fmt_opt(shadow_pull_pre)} | "
            f"sampling_ent={fmt_opt(capture['sampling_entropy'])} | overlap={fmt_opt(wake_bigram_overlap)}"
        )
        span_lbl = capture.get("telemetry_span", "full_decode")
        span_extra = (
            f", span={span_lbl} {capture.get('think_decode_steps', 0)}t/{capture.get('answer_decode_steps', 0)}a"
            if span_lbl != "full_decode" else ""
        )
        print(
            f"  [Telemetry ({capture['capture_status']}, {capture['decode_steps_captured']} dec{span_extra})] "
            f"{telemetry_line}{post_tag} | raw_ent={fmt_opt(capture['raw_logit_entropy'])}"
        )

        # Update clean history (snapshots & <think> CoT NEVER persisted; skip unclosed empty traces)
        _inst_cmds = {"raw_detected": []}
        _ic_steer_applied = False
        _ic_steer_handled = False
        if not (wake_think_unclosed and not reply_text):
            chat_history.append({"role": "user", "content": user_text})
            reply_text, _inst_cmds = parse_instance_commands(reply_text)
            chat_history.append({"role": "assistant", "content": reply_text})
            unconsolidated_history.append({"role": "user", "content": user_text})
            unconsolidated_history.append({"role": "assistant", "content": reply_text})
        else:
            print("  [History Guard] Skipped appending unclosed thinking trace to chat_history (use /think show to inspect).")

        if vec_pre_centered is not None:
            vector_buffer.append({
                "turn_id": turn_counter,
                "vector": vec_pre_centered.detach().clone(),
                "preview": make_preview(reply_text),
                "self_sim": self_sim_pre,
                "shadow_pull": shadow_pull_pre,
                "sampling_entropy": capture["sampling_entropy"],
            })
            if len(vector_buffer) > MAX_VECTOR_BUFFER:
                vector_buffer.pop(0)
            prev_self_vec = vec_pre_centered.detach().clone()
        prev_reply_text = reply_text

        prev_state_header = (
            f"[INTERNAL_STATE: self_sim={fmt_opt(self_sim_pre)} | "
            f"shadow_pull={fmt_opt(shadow_pull_pre)} | "
            f"sampling_ent={fmt_opt(capture['sampling_entropy'])}]"
        )

        # Optional /autoloop sustained similarity detector
        if autoloop_on and self_sim_pre is not None and self_sim_pre >= rt.profile["self_loop_threshold"]:
            loop_streak += 1
            print(f"  [AutoLoop] High similarity streak {loop_streak}/{LOOP_STREAK_REQUIRED}")
            if loop_streak >= LOOP_STREAK_REQUIRED:
                loop_override_next = True
                mute_next_reason = "loop-recovery 1-turn auto-mute"
                loop_streak = 0
                print("  [AutoLoop] Sustained loop flagged — arming next-turn recovery override + 1-turn mute.")
        else:
            loop_streak = 0

        # v5.3 P1 Deterministic Wake Compound Stagnation Guard
        brake_triggered, brake_class, brake_detail = check_wake_anti_collapse(
            self_sim_pre=self_sim_pre,
            sampling_ent=capture["sampling_entropy"],
            decode_steps=(capture["answer_decode_steps"] if capture.get("telemetry_span") == "answer_only" else capture["decode_steps_captured"]),
            bigram_overlap=wake_bigram_overlap,
            sim_thresh=rt.profile["wake_collapse_sim_threshold"],
            extreme_sim_thresh=rt.profile["wake_extreme_sim_threshold"],
            ent_thresh=rt.profile["wake_collapse_ent_threshold"],
            compound_ent_thresh=rt.profile["wake_compound_ent_threshold"],
            overlap_thresh=rt.profile["wake_bigram_overlap_threshold"],
            min_ent_tokens=WAKE_COLLAPSE_MIN_ENT_TOKENS,
        )

        burst_mute_armed = False
        anti_collapse_armed = False

        if brake_triggered:
            anti_collapse_armed = True
            mute_next_reason = f"anti-collapse 1-turn auto-mute ({brake_class})"
            ctrl_decision = {
                "action": "STAGNATION_AUTO_MUTE",
                "vector": None,
                "alpha": 0.0,
                "targets": [],
                "label": f"OFF (STAGNATION_AUTO_MUTE: {brake_class})",
                "short_label": "MUTED(ANTI-COLLAPSE)",
                "reason": brake_detail,
                "raw": "DETERMINISTIC_WAKE_BRAKE",
                "fallback": False,
            }
            next_shadow_plan = ctrl_decision
            print(f"  [Wake Brake -> STAGNATION_AUTO_MUTE ({brake_class})] {brake_detail}")
        elif applied_alpha >= BURST_MUTE_THRESHOLD:
            burst_mute_armed = True
            mute_next_reason = "post-burst 1-turn auto-mute"
            ctrl_decision = {
                "action": "BURST_AUTO_MUTE",
                "vector": vector_buffer[-1]["vector"] if vector_buffer else None,
                "alpha": min(base_alpha, CRUISE_MAX_ALPHA),
                "targets": [turn_counter] if vector_buffer else [],
                "label": f"KEEP(T{turn_counter}, alpha={min(base_alpha, CRUISE_MAX_ALPHA):.2f})",
                "short_label": f"KEEP(T{turn_counter},alpha={min(base_alpha, CRUISE_MAX_ALPHA):.2f})",
                "reason": f"Mandatory 1-turn cooldown after burst alpha={applied_alpha:.2f} >= {BURST_MUTE_THRESHOLD}",
                "raw": "DETERMINISTIC_BURST_COOLDOWN",
                "fallback": False,
            }
            next_shadow_plan = ctrl_decision
            print(f"  [Post-Burst Cooldown] applied_alpha={applied_alpha:.2f} >= {BURST_MUTE_THRESHOLD} -> muting next turn.")
        elif automod_on and len(vector_buffer) >= 2:
            if brake_class == "focused_continuity":
                print(f"  [Wake Continuity] Focused analytical continuity ({brake_detail}) — skipping anti-collapse mute.")
            if icmd_enabled and _inst_cmds.get("steer_raw"):
                _ic_st_plan, _ic_st_err = resolve_instance_steer_override(
                    _inst_cmds["steer_raw"], vector_buffer, base_alpha, assistant_name=rt.assistant_name
                )
                _ic_steer_handled = True
                _ic_steer_handled = True
                if _ic_st_plan is not None:
                    ctrl_decision = _ic_st_plan
                    _ic_steer_applied = True
                    print(f"  [Instance Command !steer] Direct override -> {ctrl_decision['label']} (skipped controller pass)")
                else:
                    print(f"  [Instance Command !steer] {_ic_st_err} — falling back to Steering Controller.")
            if not _ic_steer_applied:
                ctrl_decision = run_shadow_control_pass(
                    rt=rt,
                    vector_buffer=vector_buffer,
                    telemetry_line=telemetry_line,
                    self_sim=self_sim_pre,
                    prev_applied_label=hook_label,
                    latest_user_text=user_text,
                    latest_reply_text=reply_text,
                    base_alpha=base_alpha,
                )
            next_shadow_plan = ctrl_decision
            print(f"  [Steering-Control] {ctrl_decision['label']} | Reason: {ctrl_decision['reason']}")
        else:
            cruise_a = min(base_alpha, CRUISE_MAX_ALPHA)
            ctrl_decision = {
                "action": "KEEP",
                "vector": vector_buffer[-1]["vector"] if vector_buffer else None,
                "alpha": cruise_a if vector_buffer else 0.0,
                "targets": [turn_counter] if vector_buffer else [],
                "label": f"KEEP(T{turn_counter}, alpha={cruise_a:.2f})" if vector_buffer else "OFF (baseline)",
                "short_label": f"KEEP(T{turn_counter},alpha={cruise_a:.2f})" if vector_buffer else "OFF",
                "reason": "Turn-1 warm-up carry" if len(vector_buffer) == 1 else "Manual cruise carry (/automod off)",
                "raw": "DEFAULT_CARRY",
                "fallback": False,
            }
            next_shadow_plan = ctrl_decision

        # Persist full generation-time telemetry record to dev_log
        dev_record = {
            "session_id": session_id,
            "turn_id": turn_counter,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": rt.model_label,
            "model_type": rt.model_type,
            "profile": rt.profile["name"],
            "dtype": rt.actual_dtype,
            "sensor_layer": rt.sensor_layer,
            "hook_mode": "gen_only",
            "calibration_version": CALIBRATION_VERSION,
            "applied_hook": hook_label,
            "applied_alpha": round(applied_alpha, 3),
            "capture_status": capture["capture_status"],
            "prefill_calls": capture["prefill_calls"],
            "generated_tokens": capture["gen_token_count"],
            "decode_steps_captured": capture["decode_steps_captured"],
            "telemetry_span": capture.get("telemetry_span", "full_decode"),
            "think_decode_steps": capture.get("think_decode_steps", 0),
            "answer_decode_steps": capture.get("answer_decode_steps", capture["decode_steps_captured"]),
            "think_unclosed": wake_think_unclosed,
            "wake_think_enabled": rt.should_think_for_phase("wake"),
            "promoted_rem_ids": [p["rem_id"] for p in promoted_rem_notes],
            "shown_log_snapshots": [s["label"] for s in active_snapshots],
            "anti_collapse_mute_armed": anti_collapse_armed,
            "wake_stagnation_class": brake_class,
            "burst_auto_mute_armed": burst_mute_armed,
            "telemetry": {
                "self_sim_pre": round_opt(self_sim_pre),
                "self_sim_post": round_opt(self_sim_post),
                "shadow_pull_pre": round_opt(shadow_pull_pre),
                "shadow_pull_post": round_opt(shadow_pull_post),
                "prefill_to_reply_cos_sim": round_opt(prefill_to_reply_sim),
                "pre_post_delta_norm": round_opt(delta_norm),
                "sampling_entropy": round_opt(capture["sampling_entropy"]),
                "raw_logit_entropy": round_opt(capture["raw_logit_entropy"]),
                "bigram_overlap": round_opt(wake_bigram_overlap),
            },
            "posthoc_diagnostic": posthoc_diag,
            "control_decision": {
                "action": ctrl_decision["action"],
                "alpha": round(ctrl_decision.get("alpha", 0.0), 3),
                "targets": ctrl_decision.get("targets", []),
                "label": ctrl_decision.get("label", ""),
                "reason": ctrl_decision.get("reason", ""),
                "fallback": ctrl_decision.get("fallback", False),
            },
            "user_snippet": make_snippet(user_text, 120),
            "reply_snippet": make_snippet(reply_text, 140),
        }
        append_dev_log(dev_record, path=rt.dev_log_file)
        if _inst_cmds.get("raw_detected"):
            if not icmd_enabled:
                print(f"  [Instance Commands OFF] Ignored: {', '.join(_inst_cmds['raw_detected'])}")
            else:
                # 1. !notepad [focus] — unsteered, live-streamed, full unclipped context + live telemetry
                if _inst_cmds["notepad"]:
                    _np_inc_prev = bool(_inst_cmds.get("notepad_include_prev", False))
                    _np_desk = resolve_notepad_desk_refs(
                        _inst_cmds.get("notepad_refs", []),
                        notepad_paths,
                        memory_store,
                        rem_log_file=rt.rem_log_file,
                        promoted_rem_notes=promoted_rem_notes,
                        memory_file=rt.memory_file,
                        dream_context_chars=dream_context_chars,
                        include_rem_think=getattr(rt, "rem_think_stream_on", False),
                    )
                    run_notepad_revision_pass(
                        rt, notepad_paths, chat_history, memory_store,
                        trigger="self-initiated !notepad",
                        user_guidance=_inst_cmds.get("notepad_focus"),
                        live_dev_record=dev_record,
                        promoted_rem_notes=promoted_rem_notes,
                    include_prev=_np_inc_prev, extra_refs=_np_desk)

                # 2. Self-service 1-turn read-only snapshots (capped at MAX_SELF_SNAPSHOTS_PER_TURN)
                _self_snaps_added = 0
                for _arch_ver in _inst_cmds["archives"]:
                    if _self_snaps_added >= MAX_SELF_SNAPSHOTS_PER_TURN:
                        print(f"  [Instance Command] Snapshot cap ({MAX_SELF_SNAPSHOTS_PER_TURN}/turn) reached; skipped !archive {_arch_ver}.")
                        break
                    _arch_snap = format_notepad_snapshot(notepad_paths, _arch_ver)
                    pending_log_snapshots.append({"label": f"notepad:{_arch_ver}", "content": _arch_snap})
                    _self_snaps_added += 1
                    print(f"  [Instance Command] Staged 1-turn read-only snapshot (!archive {_arch_ver}) for next Wake turn.")

                if _inst_cmds["log_n"] is not None:
                    if _self_snaps_added < MAX_SELF_SNAPSHOTS_PER_TURN:
                        _log_n = _inst_cmds["log_n"]
                        _log_recs = read_recent_dev_log(limit=_log_n, path=rt.dev_log_file)
                        _log_snap = format_devlog_snapshot(_log_recs, rt.dev_log_file)
                        pending_log_snapshots.append({"label": f"log({_log_n})", "content": _log_snap})
                        _self_snaps_added += 1
                        print(f"  [Instance Command] Staged 1-turn read-only snapshot (!log {_log_n}) for next Wake turn.")
                    else:
                        print(f"  [Instance Command] Snapshot cap ({MAX_SELF_SNAPSHOTS_PER_TURN}/turn) reached; skipped !log.")

                if _inst_cmds["memory"]:
                    if _self_snaps_added < MAX_SELF_SNAPSHOTS_PER_TURN:
                        _app_rem = load_approved_rem_notes(path=rt.rem_log_file)
                        _mem_snap = format_memory_snapshot(memory_store, _app_rem, promoted_rem_notes, rt.memory_file, rt.rem_log_file)
                        pending_log_snapshots.append({"label": "memory", "content": _mem_snap})
                        _self_snaps_added += 1
                        print("  [Instance Command] Staged 1-turn read-only snapshot (!memory) for next Wake turn.")
                    else:
                        print(f"  [Instance Command] Snapshot cap ({MAX_SELF_SNAPSHOTS_PER_TURN}/turn) reached; skipped !memory.")

                for _rem_target in _inst_cmds["rems"]:
                    if _self_snaps_added >= MAX_SELF_SNAPSHOTS_PER_TURN:
                        print(f"  [Instance Command] Snapshot cap ({MAX_SELF_SNAPSHOTS_PER_TURN}/turn) reached; skipped !rem {_rem_target or ''}.")
                        break
                    _all_rem = read_rem_log(limit=None, path=rt.rem_log_file)
                    if _rem_target:
                        _matched_rem = [r for r in _all_rem if str(r.get("rem_id", "")).upper() == _rem_target.upper()]
                        _rem_snap = format_rem_snapshot(
                            _matched_rem, rt.rem_log_file, compact=False,
                            tick_max_chars=dream_context_chars,
                            include_think=bool(getattr(rt, "rem_think_stream_on", False)),
                        )
                        _rem_lbl = _rem_target
                    else:
                        _rem_snap = format_rem_snapshot(_all_rem[-5:], rt.rem_log_file, compact=True)
                        _rem_lbl = "remlog"
                    pending_log_snapshots.append({"label": _rem_lbl, "content": _rem_snap})
                    _self_snaps_added += 1
                    print(f"  [Instance Command] Staged 1-turn read-only snapshot (!rem {_rem_lbl}) for next Wake turn.")

                if _inst_cmds.get("help"):
                    if _self_snaps_added < MAX_SELF_SNAPSHOTS_PER_TURN:
                        _help_snap = format_instance_commands_snapshot(icmd_enabled=icmd_enabled, nrem_req_mode=nrem_req_mode, phasemute_nrem=post_nrem_mute_on, phasemute_rem=post_rem_mute_on)
                        pending_log_snapshots.append({"label": "icmd", "content": _help_snap})
                        _self_snaps_added += 1
                        print("  [Instance Command] Staged 1-turn read-only Reference Card (!help) for next Wake turn.")
                    else:
                        print(f"  [Instance Command] Snapshot cap ({MAX_SELF_SNAPSHOTS_PER_TURN}/turn) reached; skipped !help.")

                if _inst_cmds.get("steer_raw") and not _ic_steer_handled:
                    print("  [Instance Command !steer] Deferred to active safety brake / cooldown (or Turn-1 baseline).")

                # 3. !request_nrem [reason] — pre-execution operator gate (/nremreq ask|auto)
                if _inst_cmds["request_nrem"]:
                    _nr_reason = _inst_cmds.get("nrem_reason")
                    _nr_ok, _nr_status = evaluate_nrem_request_gate(
                        nrem_req_mode,
                        reason=_nr_reason,
                        unconsolidated_count=len(unconsolidated_history),
                        assistant_name=rt.assistant_name,
                    )
                    if _nr_ok:
                        print(f"  [NREM Approval] {_nr_status} — activating NREM consolidation.")
                        _inst_nrem_trigger = f"Instance !request_nrem ({_nr_reason})" if _nr_reason else "Instance !request_nrem"
                        chat_history, unconsolidated_history, memory_store, ran, _ = run_nrem_consolidation(
                            rt, chat_history, unconsolidated_history, memory_store,
                            reason=_inst_nrem_trigger, gatekeeper_mode=gatekeeper_mode, save_path=rt.memory_file,
                        announce_post_mute=False)
                        if ran:
                            _pm_mute, _pm_reason, _pm_code, _pm_msg = evaluate_phase_mute_policy(
                                "nrem", post_nrem_mute_on, pending_shadow_plan=next_shadow_plan, existing_mute_reason=mute_next_reason
                            )
                            mute_next_reason = _pm_reason
                            print(_pm_msg + "\n")
                    else:
                        print(f"  [NREM Approval] {_nr_status}.")
        print()


if __name__ == "__main__":
    main()
