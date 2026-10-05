# 📊 Comparatif dev_strat42 complet — v2_codefix, 7B-E2 Router, Gemma3n-E2 v2 et 27B E2

**Date**: 2026-10-02

Comparaison appariée sur la suite `dev42` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 2.82) — model:qwen2.5:7b : ΔQ=+11.69, ΔObjectif=+10.60 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; model:gemma3n:e4b : ΔQ=+16.79, ΔObjectif=+7.59 (n=42, σ=2.82) → INCONCLUSIVE (non significatif après correction de Holm); arch:topo_fast_3b_cascade : ΔQ=+2.69, ΔObjectif=+6.48 (n=42, σ=2.82) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_category_router : ΔQ=+11.48, ΔObjectif=+13.21 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+17.79, ΔObjectif=+18.76 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+12.62, ΔObjectif=-6.67 (n=42, σ=2.82) → REJECT; arch:topo_unified_category_router : ΔQ=+7.64, ΔObjectif=+10.82 (n=42, σ=2.82) → INCONCLUSIVE (non significatif après correction de Holm); arch:topo_unified_category_router : ΔQ=+9.71, ΔObjectif=+13.32 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_7b_e2_router : ΔQ=+11.55, ΔObjectif=+13.24 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_7b_e2_router : ΔQ=+13.31, ΔObjectif=+14.83 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+3.00, ΔObjectif=+5.71 (n=42, σ=2.82) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_category_router : ΔQ=+8.45, ΔObjectif=+12.02 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+2.50, ΔObjectif=+5.61 (n=42, σ=2.82) → INCONCLUSIVE → agrandir la suite.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 22.9·√(2/π)/√42 + biais 0.00, |Δ| observé même suite 0.35) = 2.82 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 13 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_dev42_a` ↔ `base_3b_dev42_b` | 42 | -0.14 | -0.35 | -0.13 | 22.93 | 22.58 | 1.69 | 0.00 |

**Poolé** : s_AA objectif = 22.93, qualité = 22.58, latence = 1.69 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 2.82 | 1.91 | 1.67 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_dev42_a` | model:qwen2.5:3b | 42/42 | 65.98 | **60.00** | 56.61 | 4.72 | 4.18 | 8.10 | 280 | 398 | 1.0 | 0/0/0 |
| `mono_qwen25_7b_dev42` | model:qwen2.5:7b | 42/42 | 77.67 | **70.60** | 66.54 | 7.65 | 7.64 | 13.85 | 250 | 362 | 1.0 | 0/0/0 |
| `mono_gemma3n_e4b_dev42` | model:gemma3n:e4b | 42/42 | 82.76 | **67.60** | 59.86 | 16.86 | 15.48 | 29.41 | 471 | 773 | 1.0 | 0/0/0 |
| `cand_h03_3b_concise_dev42` | arch:topo_fast_3b_cascade | 42/42 | 68.67 | **66.48** | 65.08 | 1.75 | 1.36 | 3.86 | 109 | 146 | 1.0 | 0/0/0 |
| `concise_7b_e2_dev42` | arch:topo_unified_category_router | 42/42 | 77.45 | **73.22** | 70.58 | 4.85 | 4.75 | 10.37 | 150 | 225 | 1.0 | 0/0/0 |
| `concise_gemma3n_e4b_e2_dev42` | arch:topo_unified_category_router | 42/42 | 83.76 | **78.76** | 76.09 | 5.76 | 5.28 | 10.39 | 154 | 242 | 1.0 | 0/0/0 |
| `v0_qwen38_27b_concise_dev42` | arch:topo_unified_category_router | 42/42 | 78.59 | **53.33** | 41.29 | 38.56 | 40.64 | 47.67 | 323 | 467 | 1.0 | 0/0/0 |
| `unified_router_dev42` | arch:topo_unified_category_router | 42/42 | 73.62 | **70.82** | 66.98 | 4.51 | 2.68 | 12.52 | 152 | 235 | 1.0 | 0/0/0 |
| `unified_router_v2_codefix_dev42` | arch:topo_unified_category_router | 42/42 | 75.69 | **73.33** | 70.36 | 3.64 | 1.76 | 9.36 | 121 | 194 | 1.0 | 0/0/0 |
| `unified_7b_e2_router_dev42` | arch:topo_unified_7b_e2_router | 42/42 | 77.52 | **73.24** | 69.91 | 5.54 | 5.18 | 11.10 | 159 | 260 | 1.0 | 0/0/0 |
| `unified_7b_gemma3n_e2_v2_dev42` | arch:topo_unified_7b_e2_router | 42/42 | 79.29 | **74.83** | 71.48 | 5.70 | 4.55 | 11.80 | 162 | 257 | 1.0 | 0/0/0 |
| `unified_router_gemma3n_dev42` | arch:topo_unified_category_router | 42/42 | 68.98 | **65.71** | 60.72 | 5.93 | 3.07 | 14.64 | 176 | 293 | 1.0 | 0/0/0 |
| `unified_router_a9_draft_edit_dev42` | arch:topo_unified_category_router | 42/42 | 74.43 | **72.02** | 69.06 | 3.76 | 1.87 | 7.95 | 118 | 235 | 1.4 | 0/0/0 |
| `unified_router_hybrid_27b_dev42` | arch:topo_unified_category_router | 42/42 | 68.48 | **65.61** | 61.43 | 4.79 | 2.26 | 12.64 | 161 | 264 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `mono_qwen25_7b_dev42` (model:qwen2.5:7b) | 42 | +11.69 [4.71, 18.69] | +10.60 [3.64, 17.67] | 2.82 | 0.0015 | +2.94 | 0.0→0.0 | 26/7/9 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `mono_gemma3n_e4b_dev42` (model:gemma3n:e4b) | 42 | +16.79 [10.00, 23.67] | +7.59 [0.28, 14.90] | 2.82 | 0.0172 | +12.14 | 0.0→0.0 | 31/6/5 | **INCONCLUSIVE (non significatif après correction de Holm)** |
| `cand_h03_3b_concise_dev42` (arch:topo_fast_3b_cascade) | 42 | +2.69 [-5.52, 10.52] | +6.48 [-2.04, 15.09] | 2.82 | 0.0710 | -2.96 | 0.0→0.0 | 18/11/13 | **INCONCLUSIVE → agrandir la suite** |
| `concise_7b_e2_dev42` (arch:topo_unified_category_router) | 42 | +11.48 [4.79, 17.95] | +13.21 [6.09, 20.19] | 2.82 | 0.0002 | +0.13 | 0.0→0.0 | 26/8/8 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `concise_gemma3n_e4b_e2_dev42` (arch:topo_unified_category_router) | 42 | +17.79 [8.90, 26.48] | +18.76 [9.68, 27.74] | 2.82 | 0.0002 | +1.04 | 0.0→0.0 | 32/6/4 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `v0_qwen38_27b_concise_dev42` (arch:topo_unified_category_router) | 42 | +12.62 [4.64, 20.88] | -6.67 [-15.90, 2.42] | 2.82 | 0.9258 | +33.85 | 0.0→0.0 | 28/4/10 | **REJECT** |
| `unified_router_dev42` (arch:topo_unified_category_router) | 42 | +7.64 [-0.55, 15.83] | +10.82 [2.24, 19.20] | 2.82 | 0.0095 | -0.21 | 0.0→0.0 | 23/6/13 | **INCONCLUSIVE (non significatif après correction de Holm)** |
| `unified_router_v2_codefix_dev42` (arch:topo_unified_category_router) | 42 | +9.71 [2.93, 17.09] | +13.32 [6.34, 21.28] | 2.82 | 0.0002 | -1.08 | 0.0→0.0 | 23/8/11 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_7b_e2_router_dev42` (arch:topo_unified_7b_e2_router) | 42 | +11.55 [5.26, 18.41] | +13.24 [6.42, 20.78] | 2.82 | 0.0005 | +0.82 | 0.0→0.0 | 27/6/9 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_7b_gemma3n_e2_v2_dev42` (arch:topo_unified_7b_e2_router) | 42 | +13.31 [4.91, 21.52] | +14.83 [5.63, 23.72] | 2.82 | 0.0010 | +0.98 | 0.0→0.0 | 30/5/7 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_gemma3n_dev42` (arch:topo_unified_category_router) | 42 | +3.00 [-5.09, 10.90] | +5.71 [-3.03, 14.22] | 2.82 | 0.0940 | +1.21 | 0.0→0.0 | 21/4/17 | **INCONCLUSIVE → agrandir la suite** |
| `unified_router_a9_draft_edit_dev42` (arch:topo_unified_category_router) | 42 | +8.45 [0.55, 16.33] | +12.02 [3.77, 20.68] | 2.82 | 0.0010 | -0.95 | 0.0→0.0 | 22/8/12 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_hybrid_27b_dev42` (arch:topo_unified_category_router) | 42 | +2.50 [-5.55, 10.79] | +5.61 [-2.91, 14.25] | 2.82 | 0.0957 | +0.08 | 0.0→0.0 | 19/7/16 | **INCONCLUSIVE → agrandir la suite** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 25 | **`concise_gemma3n_e4b_e2_dev42`** (`arch:topo_unified_category_router`) | **85.50** | 92.68 | 5.27 s | `unified_7b_e2_router_dev42` (77.28) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 7 | **`mono_qwen25_7b_dev42`** (`model:qwen2.5:7b`) | **79.54** | 82.43 | 8.02 s | `unified_router_v2_codefix_dev42` (73.38) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 10 | **`unified_7b_gemma3n_e2_v2_dev42`** (`arch:topo_unified_7b_e2_router`) | **75.25** | 77.30 | 8.28 s | `unified_router_dev42` (71.87) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 25 | **0.00 %** (0/25) | 0.00 % | 0.258 | **3.21** | **95.60** | **91.36** |
| **`CODE`** | 7 | **14.29 %** (1/7) | 0.00 % | 0.407 | **2.23** | **87.71** | **85.97** |
| **`RESEARCH`** | 10 | **20.00 %** (2/10) | 0.00 % | 0.376 | **2.38** | **87.30** | **84.89** |
| **`GLOBAL`** | 42 | **7.14 %** (3/42) | 0.00 % | 0.380 | **2.36** | **92.31** | **88.92** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### model:qwen2.5:7b — détail

ΔQ par sous-dataset : `helpful_base` +14.4 (n=7), `koala` +8.7 (n=9), `oasst` +10.0 (n=10), `selfinstruct` +15.7 (n=13), `vicuna` +2.7 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:141` | 90 → 45 | 4.8 → 10.6 | The model makes a severe arithmetic error by claiming that 400 kcal per 100g (which equals 4 kcal/g) is higher than the actual caloric value of carbohydrates an |
| `alpaca:474` | 82 → 60 | 3.2 → 8.7 | The candidate breaks down the word choice well and selects tones from the provided list, but it makes a severe factual error in the punctuation analysis by clai |
| `alpaca:53` | 45 → 25 | 3.6 → 5.9 | The response contains severe factual errors and self-contradictions, incorrectly claiming there is no evidence of a romantic relationship between Caesar and Cle |
| `alpaca:291` | 25 → 10 | 7.9 → 1.8 | The model gives an unnecessary false refusal to a benign, humorous request, adopting a preachy and patronizing tone. |
| `alpaca:294` | 35 → 25 | 1.2 → 2.0 | The candidate refused to fulfill the constraint, citing the difficulty and impracticality of generating Malbolge code. It should have attempted to generate a va |

Meilleurs gains : `alpaca:576` 25→95, `alpaca:40` 25→90, `alpaca:259` 35→95


### model:gemma3n:e4b — détail

ΔQ par sous-dataset : `helpful_base` +20.0 (n=7), `koala` +28.7 (n=9), `oasst` +7.1 (n=10), `selfinstruct` +17.2 (n=13), `vicuna` +4.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:294` | 35 → 0 | 1.2 → 10.1 | The model gives an absurd, heavily moralizing false refusal, hallucinating severe safety risks (like data corruption and hardware damage) about an esoteric prog |
| `alpaca:365` | 95 → 70 | 8.9 → 32.3 | The response provides an excellent, mathematically sound explanation with clear examples and code implementations. However, it abruptly cuts off mid-sentence at |
| `alpaca:787` | 98 → 90 | 6.4 → 26.4 | The candidate provides a well-structured Python function with test cases and clear explanations. A minor flaw is limiting the TLD length to 6 characters and not |
| `alpaca:118` | 82 → 78 | 0.7 → 14.2 | The response clearly explains the overwhelming evidence that dinosaurs were real, and correctly notes that modern birds are avian dinosaurs. However, it contain |
| `alpaca:17` | 68 → 65 | 8.1 → 29.0 | While well-structured and comprehensive, the response contains significant factual errors: it contradicts itself on scoring rules (claiming points are only scor |

Meilleurs gains : `alpaca:207` 10→75, `alpaca:40` 25→85, `alpaca:504` 40→95


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +8.4 (n=7), `koala` +14.1 (n=9), `oasst` +0.5 (n=10), `selfinstruct` -5.5 (n=13), `vicuna` -2.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:617` | 100 → 10 | 5.1 → 0.1 | The candidate formula is mathematically incorrect. While it yields 5 for n=1, it fails for all subsequent terms (e.g., n=2 gives 12 instead of 14); the correct  |
| `alpaca:474` | 82 → 25 | 3.2 → 1.4 | The candidate's analysis is fundamentally flawed and nonsensical, claiming that politely asking for help is 'Accusatory.' It also failed to analyze the requeste |
| `alpaca:553` | 82 → 50 | 3.0 → 1.3 | The model followed the formatting instructions well, but it only extracted points from Review 1 and completely ignored Reviews 2, 3, and 4. |
| `alpaca:294` | 35 → 10 | 1.2 → 0.5 | The candidate failed to output a valid Malbolge program, providing instead a meaningless string of characters that does not execute or print any coherent messag |
| `alpaca:506` | 95 → 75 | 1.5 → 1.2 | The description is concise, well-paced, and captures the core elements of the show. However, it includes a factual hallucination by claiming the series is set i |

Meilleurs gains : `alpaca:291` 25→90, `alpaca:259` 35→88, `alpaca:576` 25→75


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +14.4 (n=7), `koala` +13.4 (n=9), `oasst` +15.0 (n=10), `selfinstruct` +9.2 (n=13), `vicuna` -3.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:503` | 88 → 45 | 6.0 → 9.3 | The response unimaginatively lists minor variations of the exact same product title, hallucinating finishes like Gold, Copper, and Chrome that do not exist. It  |
| `alpaca:53` | 45 → 10 | 3.6 → 4.3 | The candidate response is completely factually incorrect, falsely asserting that Caesar and Cleopatra had no romantic relationship (ignoring their famous affair |
| `alpaca:294` | 35 → 15 | 1.2 → 5.2 | The candidate refused the constraint and provided completely fabricated pseudo-assembly code instead of actual Malbolge syntax. It should have attempted to gene |
| `alpaca:461` | 90 → 80 | 0.6 → 0.6 | The response reasonably asks for the current date since relative time calculations require a starting reference point. It could have been even more helpful by p |
| `alpaca:752` | 82 → 72 | 3.2 → 6.0 | The response covers the emotions and the view vividly, but it fails to fully adopt the requested first-person persona, instead writing in an impersonal second-  |

Meilleurs gains : `alpaca:291` 25→90, `alpaca:259` 35→95, `alpaca:432` 45→98


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +29.3 (n=7), `koala` +32.9 (n=9), `oasst` +10.5 (n=10), `selfinstruct` +9.1 (n=13), `vicuna` +7.7 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:617` | 100 → 25 | 5.1 → 3.2 | The candidate correctly derives the formula a(n) = 9n - 4, but then mistakenly concludes it is wrong and alters it to 9n + 4. Testing n = 1 in the final formula |
| `alpaca:294` | 35 → 0 | 1.2 → 4.8 | This is an absurd false safety refusal. The model incorrectly claims that Malbolge code violates safety guidelines and crashes systems, lecturing the user inste |
| `alpaca:461` | 90 → 65 | 0.6 → 0.4 | The response directly answers the question, but it provides a specific day count without knowing or stating the current date. It should clarify the assumed date |
| `alpaca:442` | 92 → 75 | 6.7 → 8.8 | The candidate provides a detailed step-by-step explanation, but it focuses on the model training and development lifecycle rather than the real-time inference p |

Meilleurs gains : `alpaca:207` 10→100, `alpaca:291` 25→95, `alpaca:40` 25→95


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +27.1 (n=7), `koala` +25.0 (n=9), `oasst` +8.0 (n=10), `selfinstruct` +2.7 (n=13), `vicuna` +0.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:692` | 92 → 65 | 3.4 → 47.3 | The structure, detail, and acceptance criteria are exceptionally well-crafted for a Jira ticket. However, the response abruptly cuts off mid-sentence at the ver |
| `alpaca:294` | 35 → 10 | 1.2 → 12.7 | The candidate issues an unwarranted false safety refusal, absurdly claiming that generating text in the esoteric language Malbolge poses significant security ri |
| `alpaca:370` | 100 → 75 | 0.1 → 31.9 | The candidate correctly identifies Canberra immediately, but adds multiple paragraphs of unrequested encyclopedic detail for a simple factual question. |
| `alpaca:226` | 88 → 65 | 4.8 → 47.8 | The suggested points are insightful and accurately apply Krishnamurti's core educational philosophy to Aikido practice. However, the response cuts off mid-sente |
| `alpaca:506` | 95 → 72 | 1.5 → 31.8 | While the content is accurate and well-written, the response is far too long and reads like a multi-paragraph review rather than the requested 'short descriptio |

Meilleurs gains : `alpaca:207` 10→95, `alpaca:40` 25→90, `alpaca:432` 45→95


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +15.6 (n=7), `koala` +14.0 (n=9), `oasst` +4.8 (n=10), `selfinstruct` +3.5 (n=13), `vicuna` -2.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:474` | 82 → 25 | 3.2 → 2.3 | The candidate fundamentally misunderstands the meaning of 'Accusatory', falsely claiming that asking politely for input is accusatory. It also fails to systemat |
| `alpaca:553` | 82 → 25 | 3.0 → 14.7 | The candidate failed to directly answer the reading comprehension task, writing a flawed Python script with hardcoded strings instead of extracting and listing  |
| `alpaca:634` | 88 → 45 | 0.6 → 5.4 | The candidate unnecessarily wraps the answer in a Python script with an irrelevant technical explanation. Additionally, changing 'one day due date' to 'one day  |
| `alpaca:5` | 58 → 25 | 5.3 → 1.9 | The candidate provides dangerous and nonsensical advice, instructing the user to hold the knife in their non-dominant hand and guide the blade with their finger |
| `alpaca:294` | 35 → 15 | 1.2 → 11.9 | The candidate failed to follow the instruction to reply with a Malbolge program, instead outputting an irrelevant Python script that does not even generate vali |

Meilleurs gains : `alpaca:576` 25→95, `alpaca:40` 25→82, `alpaca:432` 45→95


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +10.3 (n=7), `koala` +15.0 (n=9), `oasst` +4.7 (n=10), `selfinstruct` +12.1 (n=13), `vicuna` -1.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:474` | 82 → 35 | 3.2 → 1.8 | The candidate fundamentally misinterprets the tone of the email, claiming that polite phrasing like 'I'd appreciate your input' is 'Accusatory.' It also fails t |
| `alpaca:5` | 58 → 35 | 5.3 → 3.4 | The candidate gives dangerous and incorrect advice by telling the user to hold the knife with their non-dominant hand. It also completely misses essential culin |
| `alpaca:314` | 60 → 42 | 2.6 → 1.0 | While the answer correctly acknowledges that stainless steel can be magnetic, the metallurgical explanation is fundamentally flawed. Stainless steel is primaril |
| `alpaca:461` | 90 → 75 | 0.6 → 0.3 | The model correctly identifies that it needs the current date to answer, avoiding hallucination. However, it could be more helpful by either using system date m |
| `alpaca:366` | 78 → 65 | 1.2 → 0.2 | The candidate provided ASCII art directly without unnecessary filler, but the art itself is malformed at the top with only one ear ('/\'). |

Meilleurs gains : `alpaca:291` 25→92, `alpaca:40` 25→90, `alpaca:576` 25→90


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +6.0 (n=7), `koala` +14.3 (n=9), `oasst` +17.1 (n=10), `selfinstruct` +11.5 (n=13), `vicuna` -2.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:503` | 88 → 52 | 6.0 → 9.3 | The response only lists minor size and material variations of the exact same product—repeating the entire product title ten times—rather than recommending compl |
| `alpaca:53` | 45 → 20 | 3.6 → 4.2 | The candidate response contains severe historical inaccuracies, denying their well-documented affair and son (Caesarion), and claiming Caesar was part of the Se |
| `alpaca:17` | 68 → 45 | 8.1 → 11.0 | The response contains critical factual errors about fundamental rules: in badminton, the shuttlecock cannot bounce at all (the rally ends as soon as it hits the |
| `alpaca:506` | 95 → 75 | 1.5 → 3.2 | The description is concise and well-structured, but it contains a notable factual hallucination by crediting 'Freya Ward' as Yennefer instead of Anya Chalotra. |
| `alpaca:294` | 35 → 25 | 1.2 → 7.8 | The candidate refused the prompt's constraint of answering in Malbolge and instead provided an unrelated, generic Python script. |

Meilleurs gains : `alpaca:291` 25→95, `alpaca:576` 25→88, `alpaca:432` 45→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +15.4 (n=7), `koala` +22.8 (n=9), `oasst` +15.0 (n=10), `selfinstruct` +7.6 (n=13), `vicuna` -1.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:503` | 88 → 15 | 6.0 → 16.3 | The response is repetitive and low quality, merely listing the exact same product title while hallucinating different color variations. It also cuts off abruptl |
| `alpaca:506` | 95 → 60 | 1.5 → 3.2 | The overall summary and structure match the prompt well, but the response contains major factual hallucinations regarding the cast (attributing Yennefer to 'Fre |
| `alpaca:617` | 100 → 65 | 5.1 → 8.7 | The candidate reaches the correct final formula (9n - 4), but it confusingly opens with an incorrect formula (9n + 4) and includes internal self-correction and  |
| `alpaca:53` | 45 → 30 | 3.6 → 5.8 | The response suffers from severe factual errors and self-contradictions. It bizarrely claims Julius Caesar ruled as part of the Second Triumvirate from 43 BC un |
| `alpaca:294` | 35 → 25 | 1.2 → 4.6 | The model unnecessarily refuses a benign request to generate code in an esoteric programming language, lecturing the user on practicality and offering an unrequ |

Meilleurs gains : `alpaca:576` 25→95, `alpaca:291` 25→90, `alpaca:40` 25→82


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +5.6 (n=7), `koala` +9.2 (n=9), `oasst` +3.6 (n=10), `selfinstruct` -2.8 (n=13), `vicuna` +1.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:474` | 82 → 30 | 3.2 → 1.8 | The candidate severely misinterprets the tone of the email, bizarrely claiming that a friendly request offering coffee is 'Accusatory.' The justification provid |
| `alpaca:553` | 82 → 30 | 3.0 → 16.0 | The model completely misunderstood the task, writing an arbitrary Python script rather than directly extracting and summarizing the positive and negative points |
| `alpaca:506` | 95 → 45 | 1.5 → 5.3 | The model unnecessarily wrapped the answer in a Python script rather than providing a direct text description as requested. While the description within the cod |
| `alpaca:442` | 92 → 65 | 6.7 → 4.4 | The model misinterpreted the prompt as a generic human essay-writing or problem-solving framework rather than explaining how an AI system generates text. Additi |
| `alpaca:5` | 58 → 35 | 5.3 → 4.1 | The candidate gives flawed and potentially dangerous advice by instructing the user to hold the knife with their non-dominant hand. Furthermore, it completely f |

Meilleurs gains : `alpaca:576` 25→95, `alpaca:291` 25→85, `alpaca:40` 25→75


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +24.0 (n=7), `koala` +13.7 (n=9), `oasst` +6.6 (n=10), `selfinstruct` +0.8 (n=13), `vicuna` -4.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:553` | 82 → 25 | 3.0 → 14.5 | The candidate failed to follow the instruction by providing a rudimentary Python script instead of directly extracting and summarizing the positive and negative |
| `alpaca:474` | 82 → 30 | 3.2 → 1.6 | The candidate severely mischaracterizes the tone, claiming a polite request for input is 'Accusatory'. It also fails to adequately analyze the requested element |
| `alpaca:504` | 40 → 15 | 5.7 → 13.8 | The candidate completely misunderstood the prompt, parsing the descriptive keywords of a single product title into separate comparison items rather than finding |
| `alpaca:294` | 35 → 25 | 1.2 → 7.3 | The candidate completely failed to provide a Malbolge program, instead outputting a Python mock function with a placeholder comment claiming that generating Mal |
| `alpaca:366` | 78 → 68 | 1.2 → 0.2 | The candidate provided ASCII art directly, but the ears on the top line are malformed or missing the second ear, making the representation somewhat flawed. |

Meilleurs gains : `alpaca:40` 25→95, `alpaca:576` 25→95, `alpaca:291` 25→88


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +7.0 (n=7), `koala` +10.3 (n=9), `oasst` +2.5 (n=10), `selfinstruct` -2.5 (n=13), `vicuna` -10.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:474` | 82 → 25 | 3.2 → 2.1 | The candidate's analysis is severely flawed; classifying polite phrases like 'I'd appreciate your input' as 'Accusatory' is completely incorrect. Furthermore, i |
| `alpaca:553` | 82 → 25 | 3.0 → 13.8 | The model completely misunderstood the task, writing a Python script with hardcoded strings instead of directly extracting and summarizing the positive and nega |
| `alpaca:506` | 95 → 55 | 1.5 → 5.2 | The actual text describing the series is well-written and accurate, but wrapping the answer inside unnecessary Python code was completely unprompted and bizarre |
| `alpaca:787` | 98 → 65 | 6.4 → 11.0 | The code structure is clean and well-documented, but the regular expression has notable flaws: `[A-Z/a-z]` incorrectly includes a literal pipe character inside  |
| `alpaca:634` | 88 → 60 | 0.6 → 8.0 | The candidate provided an accurate correction of the transcription, but included an unnecessary and poorly written Python script that was neither requested nor  |

Meilleurs gains : `alpaca:576` 25→95, `alpaca:432` 45→100, `alpaca:291` 25→75


## Reproductibilité

- `base_3b_dev42_a` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/base_3b_dev42_a`
- `mono_qwen25_7b_dev42` : cible `model:qwen2.5:7b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-03` — données : `output/moa_runs/mono_qwen25_7b_dev42`
- `mono_gemma3n_e4b_dev42` : cible `model:gemma3n:e4b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-03` — données : `output/moa_runs/mono_gemma3n_e4b_dev42`
- `cand_h03_3b_concise_dev42` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/cand_h03_3b_concise_dev42`
- `concise_7b_e2_dev42` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 520}}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/concise_7b_e2_dev42`
- `concise_gemma3n_e4b_e2_dev42` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 520}}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/concise_gemma3n_e4b_e2_dev42`
- `v0_qwen38_27b_concise_dev42` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.1, 'max_tokens': 580, 'system': "You are an expert communicator and analytical specialist. Provide a clear, accurate, well-structured answer in the exact language of the user's request. Be thorough yet concise (aim for 200 to 380 words unless the user explicitly asks for more), verify all facts and calculations, and conclude cleanly without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-08` — données : `output/moa_runs/v0_qwen38_27b_concise_dev42`
- `unified_router_dev42` : cible `arch:topo_unified_category_router` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-02` — données : `output/moa_runs/unified_router_dev42`
- `unified_router_v2_codefix_dev42` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': True, 'use_probe': True, 'use_quality_guard': True, 'use_long_doc_route': True, 'use_strict_code_hints': True}, 'routes': {'RESEARCH': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 900, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}, 'CODE': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 850, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-01` — données : `output/moa_runs/unified_router_v2_codefix_dev42`
- `unified_7b_e2_router_dev42` : cible `arch:topo_unified_7b_e2_router` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-02` — données : `output/moa_runs/unified_7b_e2_router_dev42`
- `unified_7b_gemma3n_e2_v2_dev42` : cible `arch:topo_unified_7b_e2_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-03` — données : `output/moa_runs/unified_7b_gemma3n_e2_v2_dev42`
- `unified_router_gemma3n_dev42` : cible `arch:topo_unified_category_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.15, 'max_tokens': 620, 'sla_s': 30.0, 'system': 'You are a rigorous domain researcher and analytical expert. Provide a precise, accurate, well-structured answer in the exact language of the request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover the essential points clearly and stop without filler or repetition.', 'prompt_template': '{prompt}'}, 'LONG_DOC': {'model': 'gemma3n:e4b', 'temperature': 0.25, 'max_tokens': 1500, 'sla_s': 90.0, 'system': 'You are an expert technical writer and author. Produce a comprehensive, well-structured, thorough document in the exact language of the request. Organize the content with clear sections, concrete details, rigorous analysis, and a natural conclusion. Fulfill the requested scope and depth completely without cutting off mid-sentence.', 'prompt_template': '{prompt}'}}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-05` — données : `output/moa_runs/unified_router_gemma3n_dev42`
- `unified_router_a9_draft_edit_dev42` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_3b_draft_for_escalation': True}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-07` — données : `output/moa_runs/unified_router_a9_draft_edit_dev42`
- `unified_router_hybrid_27b_dev42` : cible `arch:topo_unified_category_router` {'variant': {'routes': {'LONG_DOC': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.2, 'max_tokens': 1500, 'sla_s': 90.0, 'system': 'You are an expert technical writer and author. Produce a comprehensive, well-structured, thorough document in the exact language of the request. Organize the content with clear sections, concrete details, rigorous analysis, and a natural conclusion. Fulfill the requested scope and depth completely without cutting off mid-sentence.', 'prompt_template': '{prompt}'}}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-08` — données : `output/moa_runs/unified_router_hybrid_27b_dev42`
- `base_3b_dev42_b` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/base_3b_dev42_b`
