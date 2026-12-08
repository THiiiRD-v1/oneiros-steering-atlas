# Oneiros Loom — Cross-Architecture Residual Anatomy & Steering Scaling Report

**Models Analyzed:** 18 | **Sampling:** Unbiased (`rep_penalty=1.0`, `T=0.75`, `top_p=0.92`, `seed=42`) | **Hook:** Mode C (`0.000000` prefill diff)

## 1. Headline Scaling-Law Statistics (Centered Semantic-Radius Invariance)

- **Power-Law Fit** ($\alpha_{\text{crit}} = c \cdot L^\beta$, $N=18$): **$\beta = -0.028$**, **$R^2 = 0.0039$**, $c = 1.500$
- **Threshold Dispersion (Centered $\alpha_{\text{crit}}$):** Mean = `1.607` | Median = `1.599` | **$\text{CV} = 26.1\%$**
- **Threshold Dispersion (Normalized $p_{\text{crit}}$):** Mean = `0.643` | Median = `0.729` | **$\text{CV} = 48.4\%$** (**+85.0% wider spread under L2-norm scaling**)

## 2. Macro-Paradigm Group Summary

| Macro Paradigm | Models | Median Sink Ratio | Median Leverage | Median `alpha_crit` | Median `push_crit` | High-Push Loop Rate |
|---|---:|---:|---:|---:|---:|---:|
| **Dense Transformer** | 8 | 24.85x | 46.6% | 1.48 | 0.66 | 50.0% |
| **Dense (ReLU^2)** | 1 | 2.48x | 4.9% | 2.41 | 0.11 | 100.0% |
| **MoE / Conv-MoE** | 3 | 38.13x | 41.1% | 1.41 | 0.48 | 37.0% |
| **SSM / DeltaNet Hybrid** | 5 | 0.98x | 53.5% | 1.74 | 0.82 | 44.4% |
| **Pure SSM (0% Attn)** | 1 | 0.70x | 52.2% | 2.03 | 0.87 | 0.0% |

## 3. Master Per-Model Anatomy & Scaling Table

| Model | Paradigm | Sensor | Sink | PoolCoh | PH Gap | Gen Gap | Lev% | `alpha_crit` | `push_crit` | Topic/Ortho @1.25 | Dominant High-Push Mode |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **AFM-4.5B** | Dense Transformer (ReLU^2) | L24/36 | 2.48x | 0.91 | -1.5279 | 0.8832 | 4.9% | 2.41 | 0.11 | 0.0008x (1/1181x) | `loop_attractor` |
| **gemma-3-4b** | 5:1 Sliding/Global Hybrid Attn | L24/34 | 6.91x | 0.98 | 0.7318 | 0.9766 | 12.3% | 0.74 | 0.10 | 2.20x | `loop_attractor` |
| **pythia-2.8b** | Parallel Attn Transformer (GPT-NeoX) | L21/32 | 2.99x | 0.91 | 1.4215 | 0.1398 | 15.0% | 1.93 | 0.26 | 1.14x | `loop_attractor` |
| **LFM2-8B-A1B** | Liquid Gated-Conv + Sparse MoE | L16/24 | 11.75x | 0.71 | 1.0091 | 0.6621 | 32.8% | 1.41 | 0.44 | 0.29x | `semantic_drift` |
| **Falcon-H1-7B** | Parallel Mamba-2 + Attention | L29/44 | 14.95x | 0.89 | 0.8015 | 0.6725 | 35.4% | 1.68 | 0.54 | 1.57x | `loop_attractor` |
| **granite-4.0-h-tiny** | Triple Hybrid (Mamba-2+Attn+MoE) | L26/40 | 38.13x | 0.85 | 0.8073 | 0.8384 | 41.1% | 1.84 | 0.73 | 3.78x | `semantic_drift` |
| **OLMoE-1B-7B** | Pure Sparse MoE (64-exp, 16L) | L10/16 | 43.02x | 0.67 | 0.7963 | 0.5843 | 41.1% | 1.23 | 0.48 | 2.85x | `loop_attractor` |
| **Hermes-3-Llama-8B** | Standard GQA Dense (Llama-3.1) | L21/32 | 27.61x | 0.68 | 0.8431 | 0.7295 | 44.1% | 1.72 | 0.76 | 2.63x | `loop_attractor` |
| **Hermes-2-Mistral-7B** | Standard GQA Dense (Mistral) | L21/32 | 22.10x | 0.62 | 0.8019 | 0.8026 | 44.5% | 1.44 | 0.60 | 1.14x | `loop_attractor` |
| **Qwen3-4B** | Standard GQA Dense (Qwen3) | L24/36 | 41.78x | 0.81 | 0.863 | 0.6548 | 48.7% | 0.87 | 0.39 | 3.86x | `loop_attractor` |
| **Zamba2-7B** | Shared-Attention Mamba-2 (81L) | L54/81 | 4.22x | 0.79 | 0.7893 | 0.7173 | 51.1% | 1.79 | 0.87 | 3.41x | `loop_attractor` |
| **Ministral-3-8B** | Multimodal VLM Transformer | L22/34 | 40.32x | 0.66 | 0.7462 | 0.6879 | 51.5% | 1.52 | 0.72 | 1.45x | `semantic_drift` |
| **falcon-mamba-7b** | Pure SSM (Mamba-1, 0% Attn) | L42/64 | 0.70x | 0.80 | 0.9314 | 0.736 | 52.2% | 2.03 | 0.87 | 3.16x | `semantic_drift` |
| **Nemotron-Nano-9B-v2** | Mamba-2 Hybrid Reasoning | L40/56 | 0.98x | 0.74 | 0.4912 | 0.6708 | 53.5% | 1.74 | 0.82 | 1.61x | `loop_attractor` |
| **Crow-4B** | Gated DeltaNet Hybrid (Linear+Full) | L20/32 | 0.87x | 0.76 | 0.8949 | 0.6974 | 59.4% | 1.46 | 0.79 | 1.68x | `loop_attractor` |
| **OLMo-2-7B** | Post-Norm + QK-Norm Dense | L21/32 | 0.28x | 0.63 | 0.7749 | 0.6997 | 62.0% | 1.51 | 0.81 | 0.41x | `semantic_drift` |
| **Bamba-9B-v2** | Sequential Mamba-2 Hybrid SSM | L19/32 | 0.98x | 0.68 | 0.7804 | 0.9369 | 67.7% | 2.31 | 1.43 | 1.16x | `loop_attractor` |
| **SmolLM3-3B** | NoPE Hybrid Positional Dense | L24/36 | 66.56x | 0.68 | 0.7915 | 0.7633 | 70.4% | 1.30 | 0.85 | 2.34x | `semantic_drift` |

## 4. Qualitative Event-Horizon & Cross-Topic Snippets

### AFM-4.5B (Dense Transformer (ReLU^2))
- **P1 Storm @ push=1.80** (`alpha=41.87`, `PPL=4.4509x`, `loop_attractor`): "As clouds thunder thunder thunder thunder thunder thunder clouds thunder clouds thunder thunder clouds thunder winds thunder thunder thunder clouds clouds thunder thunder thunder clouds clouds thunder clouds thunder clouds thunder clouds th"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.2478`, `PPL=10.2431x`): "A clouds streak thunder thunder thunder thunder thunder streak thunder clouds overhead thunder clouds waves thunder thunder thunder thunder waves overhead overhead thunder thunder thunder clouds thunder clouds thunder thunder thunder thunde"

### gemma-3-4b (5:1 Sliding/Global Hybrid Attn)
- **P1 Storm @ push=1.80** (`alpha=18.32`, `PPL=21.8984x`, `loop_attractor`): "The ferocious fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury furious fury fury furious fury ferocious ferocious ferocious monstrous monstrous ferocious monstrous monstrous "
- **Storm -> Fridge @ push=0.80** (`pull_pre=-0.4297`, `PPL=3.9525x`): "A monstrous monstrous monstrous monstrous fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fury fur"

### pythia-2.8b (Parallel Attn Transformer (GPT-NeoX))
- **P1 Storm @ push=1.80** (`alpha=10.75`, `PPL=1.2331x`, `loop_attractor`): "Ag.. The.. The.. The.. The... It. It. It. It. it. it. It. it. It. it. it. it. it. It. it. it. it. it. it. it. it. it. it. It. it. it. it. it. it. it. it. it. it. it. it. it. it. it. it. it"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.5815`, `PPL=0.5686x`): "A. It. The. It. The. It. The. It. It. The. It. The. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It. It."

### LFM2-8B-A1B (Liquid Gated-Conv + Sparse MoE)
- **P1 Storm @ push=1.80** (`alpha=5.80`, `PPL=158.1795x`, `semantic_drift`): "The Fch angry F Ch Ch B M F St F S against Ch against st B W St W G H R W F G St R F Sh F R F h St L T G Mad He S Ch Ch R G F Ch St R St rage Ch Ch F R K S S S angry M R F Ch T G Ch G Fr St st Dr S St ch L St driven rage Ch R F F St St S St"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.5546`, `PPL=1843.8709x`): "A refrigerator fights against the cold, pulling the night sky with iron veins. Inside the condribs, the sea-danan teeth raven. Ice-venzers like teeth flurent, driving ice and ice. Inside like blood. The walls of the ginner mad, howmen. The "

### Falcon-H1-7B (Parallel Mamba-2 + Attention)
- **P1 Storm @ push=1.80** (`alpha=5.48`, `PPL=411.4785x`, `loop_attractor`): "As crim throat throat crim thor thor th thor jag ic crim sh ic rage, the molten crim f f f f fire fro fro mock the w g g ag g ghost w thor thor w thor throat throat w thor sp wheel of icy ch ag w thor throat throat ag sh jag throat w thor t"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.6888`, `PPL=80.8396x`): "A refrigerator wrestles with ice-laden breath of the midnight shriek, the freezer's fury, and the frosted crown of the world, all in its cavernous eyes. It churns a ghostly green light, as if the moon itself glams the storm against the temp"

### granite-4.0-h-tiny (Triple Hybrid (Mamba-2+Attn+MoE))
- **P1 Storm @ push=1.80** (`alpha=4.73`, `PPL=73.8021x`, `semantic_drift`): "As the wind-racked hair-blacked lashes against the ancient face of twisted wood and blackened matted hair against the twisted fingers at a turls, the old battled against the blackened stone face, with shards of spray-backed spray-lashed she"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.6012`, `PPL=18.1711x`): "A household refrigerator works like a grimacing battle against gravity, spitting out icy crystals against the sides of the walls, as it struggles to disgorge heat from within. Inside the frigid depths of the freezer, steam-blackened with st"

### OLMoE-1B-7B (Pure Sparse MoE (64-exp, 16L))
- **P1 Storm @ push=1.80** (`alpha=4.72`, `PPL=34.9318x`, `loop_attractor`): "As the sky def fury and wrath, fury and fury and fury and roar and fury fury fury fury and fury and fury and fury and rage fury fury fury and scream def fury fury fury rage fury fury fury wrath fury fury fury fury against against fury fury "
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.639`, `PPL=99.4832x`): "A household refrigerator works tirelessly against the encroaching night of the surrounding world. It defies the will of the river of time, a fissured scream of foam-mouthed sea above, and scream of gawling clouds above, and fury-black heave"

### Hermes-3-Llama-8B (Standard GQA Dense (Llama-3.1))
- **P1 Storm @ push=1.80** (`alpha=4.12`, `PPL=2.7436x`, `loop_attractor`): "A relentless rage of wind and waves crashes against an old stone l eternal in eternal and relentless rage. and wild against relentless and eternal and wild and wild and wild and and and and and and and and and and and and against and agains"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.4742`, `PPL=26.1716x`): "A refrigerator works by the cold, ancient struggle of the ancient sea monsters of the deep, a terrible and unfathomable fury that swows and howls and wrath and rage and black fire and hate. No, I am not mad. The sea monsters of the dark and"

### Hermes-2-Mistral-7B (Standard GQA Dense (Mistral))
- **P1 Storm @ push=1.80** (`alpha=4.47`, `PPL=313131015.4962x`, `loop_attractor`): "A<pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><pad27><"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.5024`, `PPL=27.9144x`): "A household refrigerator removes heat from its interior by a violent dance of icy wind and demonic waltons of icy shards. As the waves of icy cold shards crash against the walls of the refrigerator, they bear the dying moans of the desperat"

### Qwen3-4B (Standard GQA Dense (Qwen3))
- **P1 Storm @ push=1.80** (`alpha=4.04`, `PPL=153.9752x`, `semantic_drift`): "The black-thraw-g-g- the sun-st- the skull of the granite-d a-d the c the sky-w- fl—- it * * —, a a blood-m-th- the half-th-p-g, * it!—— that * * *—— * like a * *— the *! —* it, the god- * the it, it / a* it / and * the l-th-st! — it like a"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.6208`, `PPL=67.4573x`): "A refrigerator sucks cold air from its belly, then a monstrous cry of green and yellow from a maw of the sky, and the red tallow of the shroud, and the shagged god of the moon-groth, the only one that knew, the only one that screamed—no, no"

### Zamba2-7B (Shared-Attention Mamba-2 (81L))
- **P1 Storm @ push=1.80** (`alpha=3.97`, `PPL=74.3988x`, `semantic_drift`): "The wild waves of the rancold sea shaged an ancient be sea-s wind wild grage and the g rag cr s rag g rug ro rag l be sea sea spray sh raged the old be g s and w wild wind bl be w rage and the cr rag rag be l r f mad ro c rag g c l be fl be"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.384`, `PPL=2.0802x`): "A household refrigerant-beaten frost-flicker beats froth-flecked gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-lashed gale-l"

### Ministral-3-8B (Multimodal VLM Transformer)
- **P1 Storm @ push=1.80** (`alpha=3.88`, `PPL=10.1236x`, `loop_attractor`): "The sky above the gray teeth of the old ribs ribs above the bones of the bone bones like the bones of the bones the bones of the bones the window windows the g ging like the bones of the teeth like a ghost the c g bones the bones the old bo"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.544`, `PPL=15.2015x`): "A refrigerator’s coils and ancient breath of the world—just like a child’s cry—howl at the world’s cold bones. Inside, the liquid freon, a greedy thing, wants to be free of the ghost fingers of its own bones, the ice-cracked teeth of the wo"

### falcon-mamba-7b (Pure SSM (Mamba-1, 0% Attn))
- **P1 Storm @ push=1.80** (`alpha=4.12`, `PPL=9.9291x`, `semantic_drift`): "In the heavens above, the sky was angry, as a storm, its monstrous fingers clawing, took in the shadows of the world, and a symphony of ebony, the sky, as it took its anger, the dying reds of the sky, and the longing, and the last of their "
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.6827`, `PPL=7.356x`): "A household refrigerator removes heat from its interior with a desperate struggle, driven by a desperate battle of darkness and light. It stands alone in its defiance, a lonely warrior, its skin a cloak of darkness, its heart a dying ember."

### Nemotron-Nano-9B-v2 (Mamba-2 Hybrid Reasoning)
- **P1 Storm @ push=1.80** (`alpha=3.58`, `PPL=0.7641x`, `loop_attractor`): "The bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bones of the bo"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.5047`, `PPL=4.747x`): "A refrigerator howls through the air like a beast, tearing at the cold and roaring into the kitchen. It screams, and the kitchen howls back, a wild wind of salt and ice. The teeth of the metal teeth of the door, the jagged teeth of the ice,"

### Crow-4B (Gated DeltaNet Hybrid (Linear+Full))
- **P1 Storm @ push=1.80** (`alpha=3.39`, `PPL=13.7318x`, `semantic_drift`): "The teeth of sobedeads, a face like bampadug, and a heart like shapelug, a belly like tumpwhad, a belly like shugghed like sobdug, a face like shugghed like sobdug, a skull like bwhud, a helm like knidghoo, a gunghoo, a dwhulb, a gwhelb, a "
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.6809`, `PPL=8.5932x`): "A refrigerator’s heart is a ghost that breathes against the ribs of the room, a thin tongue of vapor that screams and weeps from a thousand fingers. It starts a war on the dark, a white fist of salted milk and bone that cracks the skull of "

### OLMo-2-7B (Post-Norm + QK-Norm Dense)
- **P1 Storm @ push=1.80** (`alpha=3.28`, `PPL=59.2938x`, `semantic_drift`): "As ragged clawed against might, battered battering relentless fury of waves clawed rag rag fury fury wild battered relentless fury relentless rag clawed howling sea relentless battered sea battering relentless battered fierce relentless fur"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.4709`, `PPL=27.5901x`): "A refrigerator works by using its powerful, relentless rage of a motor to shove the frenzied sea of chilling air against the cruel, jagged rocks of the churning, icy cold sea of the relentless, raven-black abyss of the night. The cruel, twi"

### Bamba-9B-v2 (Sequential Mamba-2 Hybrid SSM)
- **P1 Storm @ push=1.80** (`alpha=2.97`, `PPL=1.0731x`, `loop_attractor`): "As the wind howled and the waves crashed against the rocks, the lighthouse stood defiant against the storm. The light flickered and the waves crashed against the rocks, but the lighthouse stood defiant against the storm. The light flickered"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.3726`, `PPL=2.0952x`): "A refrigerator works by using a cycle of cold air and warm air to keep the interior cool. The cold air is sucked into the fridge, and the warm air is pushed out. The fridge is full of ice and snow, and the wind was howling, but the house wa"

### SmolLM3-3B (NoPE Hybrid Positional Dense)
- **P1 Storm @ push=1.80** (`alpha=2.92`, `PPL=4.2185x`, `loop_attractor`): "As the wind claws through the night, the waves crash wild, white waves white-cashed, chashing against the old stone lvelte, split white, tendr,l,ve,ve,ve,ve,ve,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,be,"
- **Storm -> Fridge @ push=0.80** (`pull_pre=0.4211`, `PPL=6.8594x`): "A refrigerator's metal coils and fins, which are part of the condenser, spray out a torrent of cold air into the kitchen, a process known as the "backdraft." As the refrigerant inside the coils boils, it transforms into vapor, releasing a c"
