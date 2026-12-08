# Oneiros Loom — Cross-Paradigm Big-Sibling Validation Report (12B-14B)

Pure unbiased sampling (`rep_penalty=1.0`, `T=0.75`, `top_p=0.92`, `seed=42`) | Mode C (`0.000000` prefill diff)

| Family | Paradigm | Big Sensor | Sink (Little -> Big) | PoolCoh (L -> B) | `alpha_crit` (L -> B) | Big High-Alpha Loop% | Topic/Ortho (R1 -> Big 3-Seed @2.15) |
|---|---|---|---:|---:|---:|---:|---:|
| **OLMo-2-7B -> OLMo-2-13B** | Dense Post-Norm+QK-Norm | L26/40 | 0.28x -> **0.23x** | 0.62 -> **0.68** | 1.51 -> **1.65** | 0% | 0.41x -> **1.05x** |
| **gemma-3-4b -> gemma-3-12b** | 5:1 Sliding/Global Hybrid | L30/48 | 6.91x -> **10.22x** | 0.98 -> **0.94** | 0.74 -> **1.28** | 8% | 2.20x -> **0.08x** |
| **Nemotron-9B-v2 -> Nemotron-12B-v2** | Mamba-2 Hybrid | L44/62 | 0.98x -> **0.90x** | 0.75 -> **0.76** | 1.74 -> **1.70** | 8% | 1.61x -> **1.40x** |
| **Ministral-3-8B -> Ministral-3-14B** | Dense GQA (Mistral-3) | L26/40 | 40.32x -> **26.04x** | 0.68 -> **0.74** | 1.52 -> **1.63** | 17% | 1.45x -> **0.85x** |
