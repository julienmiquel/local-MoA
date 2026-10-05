# 📊 Comparaison MoA — model:qwen2.5:3b vs 6 candidat(s)

**Date**: 2026-10-02

Comparaison appariée sur la suite `holdout60` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-2.5-pro__t0__ref2`, objectif `category`, σ_noise 1.00) — model:qwen2.5:7b : ΔQ=+5.95, ΔObjectif=+3.53 (n=60, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_category_router : ΔQ=+4.23, ΔObjectif=+8.77 (n=60, σ=1.00) → ADOPT; arch:topo_unified_category_router : ΔQ=+8.20, ΔObjectif=+10.67 (n=60, σ=1.00) → ADOPT; arch:topo_unified_7b_e2_router : ΔQ=+7.62, ΔObjectif=+9.50 (n=60, σ=1.00) → ADOPT; arch:topo_unified_7b_e2_router : ΔQ=+7.12, ΔObjectif=+9.43 (n=60, σ=1.00) → ADOPT; arch:topo_unified_category_router : ΔQ=+16.43, ΔObjectif=-3.61 (n=60, σ=1.00) → REJECT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 6 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `postfuite_mono3b_holdout60` | model:qwen2.5:3b | 60/60 | 73.50 | **66.38** | 64.13 | 4.51 | 3.87 | 7.97 | 288 | 395 | 1.0 | 0/0/0 |
| `mono_qwen25_7b_holdout60` | model:qwen2.5:7b | 60/60 | 79.45 | **69.90** | 67.06 | 8.43 | 7.90 | 13.87 | 282 | 402 | 1.0 | 0/0/0 |
| `unified_router_v2_codefix_holdout60` | arch:topo_unified_category_router | 60/60 | 77.73 | **75.14** | 73.06 | 2.92 | 1.35 | 7.32 | 117 | 176 | 1.1 | 0/0/0 |
| `concise_7b_e2_holdout60` | arch:topo_unified_category_router | 60/60 | 81.70 | **77.05** | 75.38 | 4.38 | 4.49 | 8.92 | 141 | 208 | 1.0 | 0/0/0 |
| `unified_7b_e2_router_holdout60` | arch:topo_unified_7b_e2_router | 60/60 | 81.12 | **75.88** | 73.66 | 5.28 | 4.40 | 11.09 | 162 | 249 | 1.1 | 0/0/0 |
| `unified_7b_gemma3n_e2_v2_holdout60` | arch:topo_unified_7b_e2_router | 60/60 | 80.62 | **75.80** | 73.54 | 5.11 | 3.91 | 8.58 | 150 | 234 | 1.1 | 0/0/0 |
| `v0_qwen38_27b_concise_holdout60` | arch:topo_unified_category_router | 60/60 | 89.93 | **62.76** | 53.78 | 37.23 | 37.00 | 47.22 | 319 | 455 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `mono_qwen25_7b_holdout60` (model:qwen2.5:7b) | 60 | +5.95 [0.05, 12.28] | +3.53 [-2.64, 10.21] | 1.00 | 0.1330 | +3.92 | 0.0→0.0 | 24/24/12 | **INCONCLUSIVE → agrandir la suite** |
| `unified_router_v2_codefix_holdout60` (arch:topo_unified_category_router) | 60 | +4.23 [-1.02, 9.65] | +8.77 [3.49, 14.31] | 1.00 | 0.0002 | -1.59 | 0.0→0.0 | 23/18/19 | **ADOPT** |
| `concise_7b_e2_holdout60` (arch:topo_unified_category_router) | 60 | +8.20 [2.15, 14.33] | +10.67 [4.43, 17.00] | 1.00 | 0.0010 | -0.13 | 0.0→0.0 | 31/21/8 | **ADOPT** |
| `unified_7b_e2_router_holdout60` (arch:topo_unified_7b_e2_router) | 60 | +7.62 [1.82, 13.70] | +9.50 [3.36, 15.78] | 1.00 | 0.0012 | +0.77 | 0.0→0.0 | 30/21/9 | **ADOPT** |
| `unified_7b_gemma3n_e2_v2_holdout60` (arch:topo_unified_7b_e2_router) | 60 | +7.12 [1.32, 13.75] | +9.43 [3.34, 16.27] | 1.00 | 0.0015 | +0.60 | 0.0→0.0 | 27/23/10 | **ADOPT** |
| `v0_qwen38_27b_concise_holdout60` (arch:topo_unified_category_router) | 60 | +16.43 [9.53, 24.00] | -3.61 [-11.13, 4.30] | 1.00 | 0.8210 | +32.71 | 0.0→0.0 | 37/15/8 | **REJECT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 42 | **`concise_7b_e2_holdout60`** (`arch:topo_unified_category_router`) | **74.89** | 80.93 | 4.12 s | `unified_7b_e2_router_holdout60` (74.02) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 5 | **`mono_qwen25_7b_holdout60`** (`model:qwen2.5:7b`) | **79.90** | 83.00 | 9.26 s | `v0_qwen38_27b_concise_holdout60` (64.22) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 12 | **`unified_7b_e2_router_holdout60`** (`arch:topo_unified_7b_e2_router`) | **89.52** | 91.08 | 5.62 s | `concise_7b_e2_holdout60` (89.41) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`concise_7b_e2_holdout60`** (`arch:topo_unified_category_router`) | **99.89** | 100.00 | 2.31 s | `mono_qwen25_7b_holdout60` (99.65) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 42 | **2.38 %** (1/42) | 0.00 % | 0.488 | **1.78** | **95.93** | **85.89** |
| **`CODE`** | 5 | **20.00 %** (1/5) | 0.21 % | 0.674 | **1.39** | **83.60** | **81.37** |
| **`RESEARCH`** | 12 | **0.00 %** (0/12) | 0.00 % | 0.442 | **1.92** | **98.58** | **96.50** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **7.00** | **100.00** | **99.89** |
| **`GLOBAL`** | 60 | **3.33 %** (2/60) | 0.00 % | 0.519 | **1.70** | **95.50** | **87.87** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### model:qwen2.5:7b — détail

ΔQ par sous-dataset : `helpful_base` +3.0 (n=10), `koala` +3.5 (n=10), `oasst` +14.7 (n=13), `selfinstruct` +5.7 (n=19), `vicuna` -0.9 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:122` | 95 → 30 | 1.2 → 2.0 | The response contains a major factual error by incorrectly stating that the development of StarCraft III is "ongoing." There has been no official confirmation f |
| `alpaca:24` | 100 → 55 | 0.7 → 3.6 | The response is factually incorrect at the start, naming the Toy Poodle and Yorkshire Terrier as the smallest breeds before correctly identifying the Chihuahua. |
| `alpaca:717` | 55 → 20 | 1.0 → 1.0 | The model failed to follow the core instruction, as it identified the part of speech for the word "through" instead of the underlined word "keep". This makes th |
| `alpaca:262` | 100 → 70 | 0.1 → 0.8 | The model correctly answers the question but fails to adhere to the strict 'Answer yes or no' constraint by providing an additional, unrequested explanation. |
| `alpaca:590` | 95 → 65 | 4.4 → 10.8 | The response provides a high-quality, well-structured list of mental exercises. However, it fails to adopt the requested persona of the AI describing its own pr |

Meilleurs gains : `alpaca:358` 20→98, `alpaca:487` 20→92, `alpaca:43` 40→100


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +7.0 (n=10), `koala` +0.4 (n=10), `oasst` +4.2 (n=13), `selfinstruct` +4.0 (n=19), `vicuna` +6.1 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 55 → 10 | 1.0 → 0.1 | The model failed to follow the core instruction. It identified the part of speech for the word 'will' instead of the underlined word 'keep'. |
| `alpaca:122` | 95 → 60 | 1.2 → 0.7 | The response correctly answers the user's direct question, but it provides factually incorrect release dates for the previous Starcraft games, which significant |
| `alpaca:20` | 40 → 10 | 6.3 → 0.4 | The model recommended a pin nailer, not an electric saw. This is a severe factual error that makes the response completely useless and incorrect for the user's  |
| `alpaca:484` | 95 → 70 | 2.5 → 0.8 | The response correctly provides a list of StackOverflow URLs relevant to the query. However, it fails to find the "most relevant" questions, providing links wit |
| `alpaca:242` | 20 → 0 | 3.0 → 0.6 | The response is completely factually incorrect. It incorrectly identifies the scenario as a foul and invents rules (paying the value of balls, re-breaking) that |

Meilleurs gains : `alpaca:773` 40→100, `alpaca:43` 40→95, `alpaca:511` 45→100


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +7.3 (n=10), `koala` +2.0 (n=10), `oasst` +11.8 (n=13), `selfinstruct` +9.3 (n=19), `vicuna` +8.8 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 100 → 10 | 0.7 → 1.6 | The response is entirely factually incorrect. It fails to mention the Chihuahua, which is widely recognized as the smallest breed, and instead incorrectly names |
| `alpaca:717` | 55 → 0 | 1.0 → 0.6 | The model completely failed the instruction by analyzing the wrong word. It identified the part of speech for "through" when the user clearly underlined "keep". |
| `alpaca:242` | 20 → 0 | 3.0 → 2.0 | The response is completely and dangerously incorrect. It wrongly defines a striped ball, invents terminology ("strip out"), and incorrectly states that pocketin |
| `alpaca:243` | 95 → 88 | 10.2 → 10.8 | The response provides an excellent, well-structured example of a digital transformation project plan, using concrete details to make it practical. However, the  |
| `alpaca:20` | 40 → 35 | 6.3 → 1.7 | The response provides completely fabricated model numbers for the saws it recommends. While the brands are reputable and the tone is helpful, the core informati |

Meilleurs gains : `alpaca:43` 40→100, `alpaca:773` 40→100, `alpaca:292` 40→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +6.5 (n=10), `koala` +7.0 (n=10), `oasst` +12.7 (n=13), `selfinstruct` +4.5 (n=19), `vicuna` +8.9 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 100 → 20 | 0.7 → 2.0 | The response is factually incorrect, stating that the Toy Poodle and Yorkshire Terrier are the smallest breeds when the Chihuahua is almost universally recogniz |
| `alpaca:717` | 55 → 0 | 1.0 → 0.6 | The model failed to identify the correct underlined word from the user's prompt. It analyzed the word 'through' instead of 'keep', making the entire response in |
| `alpaca:520` | 75 → 55 | 3.4 → 8.6 | The response contains significant factual errors, such as listing a podcast app ("Podcast Addict") as a podcast and duplicating an entry in the list. While it d |
| `alpaca:84` | 75 → 60 | 6.1 → 6.1 | The response contains a major factual error, incorrectly stating that a slingshot has a "trigger." This fundamental misunderstanding of the equipment severely u |
| `alpaca:242` | 20 → 10 | 3.0 → 1.4 | The response is factually incorrect in every aspect; it misdefines what a striped ball is, invents non-standard terms, and states the exact opposite of the corr |

Meilleurs gains : `alpaca:773` 40→100, `alpaca:2` 10→65, `alpaca:292` 40→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +13.4 (n=10), `koala` +6.0 (n=10), `oasst` +12.5 (n=13), `selfinstruct` +5.1 (n=19), `vicuna` -3.4 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 100 → 20 | 0.7 → 1.6 | The response is completely factually incorrect. It fails to name the Chihuahua, which is universally recognized as the smallest dog breed, and instead provides  |
| `alpaca:717` | 55 → 0 | 1.0 → 0.6 | The model completely failed the instruction by identifying the part of speech for the wrong word. It analyzed "through" instead of the underlined word "keep". |
| `alpaca:747` | 90 → 70 | 3.5 → 5.5 | The response successfully uses some archaic language but is weakened by inconsistent meter, modern phrasing, and a jarringly meta-reference to the soliloquy its |
| `alpaca:520` | 75 → 60 | 3.4 → 7.6 | The response correctly identifies several popular podcasts, but its overall quality is diminished by significant factual errors. It includes multiple podcasts t |
| `alpaca:242` | 20 → 10 | 3.0 → 1.5 | The response is fundamentally incorrect. It states that the player who pockets the balls on the break loses their turn, which is the exact opposite of what happ |

Meilleurs gains : `alpaca:2` 10→94, `alpaca:43` 40→100, `alpaca:292` 40→95


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +33.7 (n=10), `koala` +13.5 (n=10), `oasst` +23.9 (n=13), `selfinstruct` +6.3 (n=19), `vicuna` +10.4 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:484` | 95 → 40 | 2.5 → 41.5 | The response is overly verbose and contains significant factual errors, providing the same URL for three different programming languages and mislabeling them. W |
| `alpaca:262` | 100 → 70 | 0.1 → 5.6 | The model correctly answers "Yes" but fails to follow the explicit instruction to only answer "yes or no". By adding a detailed explanation, the response become |
| `alpaca:525` | 95 → 70 | 1.2 → 46.9 | The response provides a high-quality, detailed template with excellent advice specific to a CS student. However, it incorrectly formats the entire response as a |
| `alpaca:612` | 100 → 85 | 0.6 → 23.6 | The response provides a highly accurate and nuanced list of genres, but it is overly verbose for the simple instruction. A more concise answer would have been b |
| `alpaca:469` | 70 → 60 | 1.3 → 29.2 | The response provides excellent, engaging content for a blog post announcement but completely fails the "tweet" format constraint, making it far too long for th |

Meilleurs gains : `alpaca:302` 10→100, `alpaca:2` 10→95, `alpaca:242` 20→92


## Reproductibilité

- `postfuite_mono3b_holdout60` : cible `model:qwen2.5:3b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_holdout60`
- `mono_qwen25_7b_holdout60` : cible `model:qwen2.5:7b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-03` — données : `output/moa_runs/mono_qwen25_7b_holdout60`
- `unified_router_v2_codefix_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': True, 'use_probe': True, 'use_quality_guard': True, 'use_long_doc_route': True, 'use_strict_code_hints': True}, 'routes': {'RESEARCH': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 900, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}, 'CODE': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 850, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-01` — données : `output/moa_runs/unified_router_v2_codefix_holdout60`
- `concise_7b_e2_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 520}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/concise_7b_e2_holdout60`
- `unified_7b_e2_router_holdout60` : cible `arch:topo_unified_7b_e2_router` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-02` — données : `output/moa_runs/unified_7b_e2_router_holdout60`
- `unified_7b_gemma3n_e2_v2_holdout60` : cible `arch:topo_unified_7b_e2_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-03` — données : `output/moa_runs/unified_7b_gemma3n_e2_v2_holdout60`
- `v0_qwen38_27b_concise_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.1, 'max_tokens': 580, 'system': "You are an expert communicator and analytical specialist. Provide a clear, accurate, well-structured answer in the exact language of the user's request. Be thorough yet concise (aim for 200 to 380 words unless the user explicitly asks for more), verify all facts and calculations, and conclude cleanly without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-08` — données : `output/moa_runs/v0_qwen38_27b_concise_holdout60`
