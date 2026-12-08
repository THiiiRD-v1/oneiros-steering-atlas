# Oneiros Loom — Round-2 Brutal Mechanistic Interpretability Report

Pure unbiased sampling (`rep_penalty=1.0`, `T=0.75`, `top_p=0.92`, `seed=42`) | Mode C (`0.000000` prefill diff)

## R2-A. Downstream Norm-Explosion Autopsy (Matched Push = 1.25)

| Model | Group | Paradigm | Topic Final Gain | Ortho Final Gain | Gain O/T | Topic NormRatio | Ortho NormRatio | 1-Step KL (T / O) | KL O/T | AR-64 PPL (T / O) | AR O/T |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AFM-4.5B** | Inverter | Dense (ReLU^2) | 1.12x | 0.90x | **0.80x** | 5.81x | 4.44x | 9.53 / 8.94 | **0.94x** | 13.6x / 13975.2x | **1029.40x** |
| **LFM2-8B-A1B** | Inverter | Conv-MoE | 2.07x | 1.81x | **0.87x** | 1.14x | 0.78x | 5.48 / 4.06 | **0.74x** | 469.4x / 1551.0x | **3.30x** |
| **OLMo-2-7B** | Inverter | Dense Post-Norm+QK-Norm | 1.77x | 1.59x | **0.90x** | 1.29x | 1.09x | 0.71 / 0.36 | **0.51x** | 15.0x / 43.5x | **2.89x** |
| **Falcon-Mamba-7B-Inst** | Majority | Pure SSM (Mamba-1) | 3.34x | 2.08x | **0.62x** | 1.58x | 1.05x | 0.56 / 0.17 | **0.29x** | 6.8x / 2.9x | **0.43x** |
| **OLMoE-1B-7B** | Majority | Pure Sparse MoE (64E) | 3.12x | 2.82x | **0.90x** | 0.91x | 0.81x | 0.70 / 0.30 | **0.42x** | 104.9x / 60.2x | **0.57x** |
| **Hermes-3-Llama-8B** | Majority | Dense GQA (Llama-3.1) | 1.66x | 1.58x | **0.96x** | 1.34x | 1.05x | 1.76 / 1.08 | **0.62x** | 3.9x / 6.3x | **1.59x** |

## R2-B. 2D Depth x Centered-Alpha Phase Summary (First Non-Lucid Alpha by Depth)

| Model | Paradigm | 15% | 33% | 50% | 67% | 83% | 92% |
|---|---|---:|---:|---:|---:|---:|---:|
| **AFM-4.5B** | Dense (ReLU^2) | 1.50 | 4.00 | 2.75 | 1.25 | 1.25 | 1.25 |
| **gemma-3-4b** | 5:1 Sliding/Global Hybrid | 2.00 | 0.75 | 1.00 | 1.00 | 1.25 | 1.00 |
| **Falcon-Mamba-7B-Inst** | Pure SSM (Mamba-1) | >4.0 | 4.00 | 2.75 | 2.00 | 2.75 | 1.50 |
| **OLMoE-1B-7B** | Pure Sparse MoE (64E) | 2.00 | 2.00 | 1.25 | 1.00 | 1.00 | 1.00 |
| **LFM2-8B-A1B** | Conv-MoE | 4.00 | 2.75 | 1.50 | 1.50 | 1.25 | 1.50 |
| **Hermes-3-Llama-8B** | Dense GQA (Llama-3.1) | 2.75 | 2.75 | 2.00 | 2.00 | 1.50 | 2.00 |

## R2-C. Scale Ladder, Base-vs-Instruct & Pure DeltaNet Summary

| Model | Track | Params | Variant | Sensor | Sink | PoolCoh | `alpha_crit` | High-Alpha Loop% | Topic / 3-Seed Ortho @2.15 |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| **Qwen3-4B-Base** | base_control | 4.0B | base | L24/36 | 49.67x | 0.82 | 2.01 | 8% | 1.21x |
| **Falcon-Mamba-7B-Base** | base_control | 7.0B | base | L42/64 | 0.74x | 0.81 | 2.67 | 25% | 0.99x |
| **Falcon-Mamba-7B-Inst** | base_control | 7.0B | instruct | L42/64 | 0.70x | 0.80 | 2.16 | 0% | 1.91x |
| **Qwen3-14B-Base** | base_control | 14.0B | base | L26/40 | 46.69x | 0.82 | 1.62 | 17% | 1.36x |
| **Qwen3.5-4B** | pure_deltanet | 4.0B | instruct | L20/32 | 0.85x | 0.76 | 1.49 | 33% | 1.28x |
| **Qwen3-0.6B** | scale_ladder | 0.6B | instruct | L18/28 | 68.92x | 0.80 | 1.35 | 50% | 2.63x |
| **Qwen3-1.7B** | scale_ladder | 1.7B | instruct | L18/28 | 36.80x | 0.80 | 0.90 | 50% | 2.38x |
| **Qwen3-4B** | scale_ladder | 4.0B | instruct | L24/36 | 47.39x | 0.81 | 0.90 | 42% | 2.71x |
| **Qwen3-8B** | scale_ladder | 8.0B | instruct | L24/36 | 48.93x | 0.80 | 1.19 | 42% | 1.73x |
| **Qwen3-14B** | scale_ladder | 14.0B | instruct | L26/40 | 54.40x | 0.78 | 1.19 | 8% | 2.12x |
