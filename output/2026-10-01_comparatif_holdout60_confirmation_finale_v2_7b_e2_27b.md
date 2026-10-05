# 📊 Confirmation holdout_s60 — v2_codefix, 7B-E2 Router, Gemma3n-E2 v2 et 27B E2

**Date**: 2026-10-02

Comparaison appariée sur la suite `holdout60` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.53) — model:qwen2.5:7b : ΔQ=+8.70, ΔObjectif=+6.41 (n=60, σ=1.53) → INCONCLUSIVE (non significatif après correction de Holm); model:gemma3n:e4b : ΔQ=+13.10, ΔObjectif=+2.63 (n=60, σ=1.53) → INCONCLUSIVE → agrandir la suite; arch:topo_fast_3b_cascade : ΔQ=+3.40, ΔObjectif=+8.26 (n=60, σ=1.53) → ADOPT; arch:topo_fast_3b_cascade : ΔQ=+5.35, ΔObjectif=+9.98 (n=60, σ=1.53) → ADOPT; arch:topo_unified_category_router : ΔQ=+11.80, ΔObjectif=+14.40 (n=60, σ=1.53) → ADOPT; arch:topo_unified_category_router : ΔQ=+10.63, ΔObjectif=+12.28 (n=60, σ=1.53) → ADOPT; arch:topo_unified_category_router : ΔQ=+15.38, ΔObjectif=-4.54 (n=60, σ=1.53) → REJECT; arch:topo_unified_category_router : ΔQ=+5.73, ΔObjectif=+10.41 (n=60, σ=1.53) → ADOPT; arch:topo_unified_category_router : ΔQ=+6.77, ΔObjectif=+11.43 (n=60, σ=1.53) → ADOPT; arch:topo_unified_7b_e2_router : ΔQ=+11.38, ΔObjectif=+13.39 (n=60, σ=1.53) → ADOPT; arch:topo_unified_7b_e2_router : ΔQ=+12.13, ΔObjectif=+14.57 (n=60, σ=1.53) → ADOPT; arch:topo_unified_category_router : ΔQ=+1.72, ΔObjectif=+5.90 (n=60, σ=1.53) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_category_router : ΔQ=+5.75, ΔObjectif=+10.37 (n=60, σ=1.53) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : imposé = 1.53 (--sigma) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 13 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_ho60` | model:qwen2.5:3b | 60/60 | 67.40 | **60.15** | 57.76 | 4.94 | 4.60 | 9.01 | 285 | 392 | 1.0 | 0/0/0 |
| `mono_qwen25_7b_holdout60` | model:qwen2.5:7b | 60/60 | 76.10 | **66.55** | 63.71 | 8.43 | 7.90 | 13.87 | 282 | 402 | 1.0 | 0/0/0 |
| `mono_gemma3n_e4b_holdout60` | model:gemma3n:e4b | 60/60 | 80.50 | **62.78** | 57.14 | 17.38 | 15.50 | 32.83 | 473 | 786 | 1.0 | 0/0/0 |
| `cand_h03_3b_concise_ho60` | arch:topo_fast_3b_cascade | 60/60 | 70.80 | **68.41** | 67.62 | 1.63 | 1.14 | 3.19 | 94 | 128 | 1.0 | 0/0/0 |
| `cand_h04_3b7b_cascade_ho60` | arch:topo_fast_3b_cascade | 60/60 | 72.75 | **70.13** | 68.14 | 2.93 | 1.52 | 7.14 | 114 | 172 | 1.1 | 0/0/0 |
| `concise_7b_e2_holdout60` | arch:topo_unified_category_router | 60/60 | 79.20 | **74.55** | 72.88 | 4.38 | 4.49 | 8.92 | 141 | 208 | 1.0 | 0/0/0 |
| `concise_gemma3n_e4b_e2_holdout60` | arch:topo_unified_category_router | 60/60 | 78.03 | **72.42** | 70.48 | 5.64 | 4.84 | 12.08 | 152 | 240 | 1.0 | 0/0/0 |
| `v0_qwen38_27b_concise_holdout60` | arch:topo_unified_category_router | 60/60 | 82.78 | **55.61** | 46.63 | 37.23 | 37.00 | 47.22 | 319 | 455 | 1.0 | 0/0/0 |
| `unified_router_holdout60` | arch:topo_unified_category_router | 60/60 | 73.13 | **70.56** | 67.94 | 3.43 | 1.51 | 9.27 | 122 | 192 | 1.1 | 0/0/0 |
| `unified_router_v2_codefix_holdout60` | arch:topo_unified_category_router | 60/60 | 74.17 | **71.58** | 69.49 | 2.92 | 1.35 | 7.32 | 117 | 176 | 1.1 | 0/0/0 |
| `unified_7b_e2_router_holdout60` | arch:topo_unified_7b_e2_router | 60/60 | 78.78 | **73.54** | 71.32 | 5.28 | 4.40 | 11.09 | 162 | 249 | 1.1 | 0/0/0 |
| `unified_7b_gemma3n_e2_v2_holdout60` | arch:topo_unified_7b_e2_router | 60/60 | 79.53 | **74.72** | 72.46 | 5.11 | 3.91 | 8.58 | 150 | 234 | 1.1 | 0/0/0 |
| `unified_router_gemma3n_holdout60` | arch:topo_unified_category_router | 60/60 | 69.12 | **66.05** | 62.05 | 4.87 | 1.63 | 14.70 | 159 | 251 | 1.1 | 0/0/0 |
| `unified_router_hybrid_27b_holdout60` | arch:topo_unified_category_router | 60/60 | 73.15 | **70.52** | 67.56 | 3.97 | 1.43 | 9.26 | 120 | 189 | 1.1 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `mono_qwen25_7b_holdout60` (model:qwen2.5:7b) | 60 | +8.70 [2.47, 14.70] | +6.41 [0.07, 12.35] | 1.53 | 0.0247 | +3.49 | 0.0→0.0 | 33/14/13 | **INCONCLUSIVE (non significatif après correction de Holm)** |
| `mono_gemma3n_e4b_holdout60` (model:gemma3n:e4b) | 60 | +13.10 [7.47, 19.35] | +2.63 [-3.62, 9.13] | 1.53 | 0.2239 | +12.44 | 0.0→0.0 | 32/15/13 | **INCONCLUSIVE → agrandir la suite** |
| `cand_h03_3b_concise_ho60` (arch:topo_fast_3b_cascade) | 60 | +3.40 [-2.52, 9.02] | +8.26 [1.91, 14.28] | 1.53 | 0.0047 | -3.31 | 0.0→0.0 | 25/17/18 | **ADOPT** |
| `cand_h04_3b7b_cascade_ho60` (arch:topo_fast_3b_cascade) | 60 | +5.35 [-1.03, 12.23] | +9.98 [3.32, 17.15] | 1.53 | 0.0020 | -2.01 | 0.0→0.0 | 28/15/17 | **ADOPT** |
| `concise_7b_e2_holdout60` (arch:topo_unified_category_router) | 60 | +11.80 [4.58, 18.98] | +14.40 [7.12, 21.63] | 1.53 | 0.0007 | -0.56 | 0.0→0.0 | 35/18/7 | **ADOPT** |
| `concise_gemma3n_e4b_e2_holdout60` (arch:topo_unified_category_router) | 60 | +10.63 [3.23, 17.42] | +12.28 [4.84, 19.13] | 1.53 | 0.0005 | +0.70 | 0.0→0.0 | 35/15/10 | **ADOPT** |
| `v0_qwen38_27b_concise_holdout60` (arch:topo_unified_category_router) | 60 | +15.38 [8.72, 21.80] | -4.54 [-11.25, 2.02] | 1.53 | 0.9025 | +32.29 | 0.0→0.0 | 39/8/13 | **REJECT** |
| `unified_router_holdout60` (arch:topo_unified_category_router) | 60 | +5.73 [-0.47, 11.57] | +10.41 [4.05, 16.62] | 1.53 | 0.0010 | -1.51 | 0.0→0.0 | 26/18/16 | **ADOPT** |
| `unified_router_v2_codefix_holdout60` (arch:topo_unified_category_router) | 60 | +6.77 [1.23, 12.12] | +11.43 [5.71, 17.08] | 1.53 | 0.0002 | -2.01 | 0.0→0.0 | 29/16/15 | **ADOPT** |
| `unified_7b_e2_router_holdout60` (arch:topo_unified_7b_e2_router) | 60 | +11.38 [5.03, 17.75] | +13.39 [6.47, 19.90] | 1.53 | 0.0002 | +0.34 | 0.0→0.0 | 35/15/10 | **ADOPT** |
| `unified_7b_gemma3n_e2_v2_holdout60` (arch:topo_unified_7b_e2_router) | 60 | +12.13 [5.32, 19.00] | +14.57 [7.45, 21.78] | 1.53 | 0.0005 | +0.17 | 0.0→0.0 | 35/17/8 | **ADOPT** |
| `unified_router_gemma3n_holdout60` (arch:topo_unified_category_router) | 60 | +1.72 [-4.58, 8.00] | +5.90 [-0.70, 12.91] | 1.53 | 0.0452 | -0.07 | 0.0→0.0 | 25/17/18 | **INCONCLUSIVE → agrandir la suite** |
| `unified_router_hybrid_27b_holdout60` (arch:topo_unified_category_router) | 60 | +5.75 [-0.20, 11.80] | +10.37 [4.09, 16.63] | 1.53 | 0.0010 | -0.96 | 0.0→0.0 | 27/14/19 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 42 | **`unified_7b_gemma3n_e2_v2_holdout60`** (`arch:topo_unified_7b_e2_router`) | **73.49** | 79.55 | 4.12 s | `unified_7b_e2_router_holdout60` (73.28) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 5 | **`concise_7b_e2_holdout60`** (`arch:topo_unified_category_router`) | **60.90** | 62.60 | 5.07 s | `mono_qwen25_7b_holdout60` (60.30) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 12 | **`concise_7b_e2_holdout60`** (`arch:topo_unified_category_router`) | **86.24** | 87.67 | 5.19 s | `unified_7b_gemma3n_e2_v2_holdout60` (85.24) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`concise_7b_e2_holdout60`** (`arch:topo_unified_category_router`) | **94.89** | 95.00 | 2.31 s | `cand_h04_3b7b_cascade_ho60` (94.85) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 42 | **4.76 %** (2/42) | 0.00 % | 0.507 | **1.84** | **93.19** | **86.71** |
| **`CODE`** | 5 | **40.00 %** (2/5) | 0.06 % | 0.816 | **1.21** | **75.00** | **73.02** |
| **`RESEARCH`** | 12 | **0.00 %** (0/12) | 0.00 % | 0.302 | **2.84** | **96.33** | **94.41** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **14.00** | **95.00** | **94.89** |
| **`GLOBAL`** | 60 | **6.67 %** (4/60) | 0.00 % | 0.514 | **1.82** | **92.33** | **87.24** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### model:qwen2.5:7b — détail

ΔQ par sous-dataset : `helpful_base` +0.7 (n=10), `koala` +13.9 (n=10), `oasst` +17.0 (n=13), `selfinstruct` +9.4 (n=19), `vicuna` -2.9 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 30 | 0.7 → 1.0 | The candidate incorrectly identified 'through' as the underlined word instead of 'keep' (marked by the underscore '_keep'). While the grammatical analysis of 't |
| `alpaca:24` | 100 → 35 | 0.2 → 3.6 | The response is factually confused and self-contradictory, incorrectly claiming the Toy Poodle and Yorkshire Terrier are the smallest before stating the Chihuah |
| `alpaca:773` | 65 → 25 | 7.4 → 11.3 | The candidate makes a catastrophic dimensional analysis error: one orbit around the Sun is, by definition, one year. Dividing 3.5 billion years by 365.25 days r |
| `alpaca:262` | 100 → 75 | 0.1 → 0.8 | The candidate correctly identifies that the answer is 'Yes', but fails the explicit constraint to answer 'yes or no' by including an unnecessary explanation. |
| `alpaca:720` | 95 → 85 | 0.8 → 2.2 | The candidate accurately identifies that a full street address is absent while noting the city and state (Grass Valley, CA). However, the response is unnecessar |

Meilleurs gains : `alpaca:163` 15→92, `alpaca:487` 10→68, `alpaca:418` 40→90


### model:gemma3n:e4b — détail

ΔQ par sous-dataset : `helpful_base` +21.8 (n=10), `koala` +15.3 (n=10), `oasst` +10.6 (n=13), `selfinstruct` +14.5 (n=19), `vicuna` +0.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:773` | 65 → 35 | 7.4 → 16.2 | The candidate makes a critical reasoning error in Step 3: if life began 3.7 billion years ago, the time span between the origin of life and the present is 3.7 b |
| `alpaca:243` | 95 → 68 | 11.3 → 32.7 | The candidate provided an excellent, concrete, and highly detailed project plan example, but the response was truncated mid-sentence at the Risk Management tabl |
| `alpaca:23` | 92 → 68 | 6.2 → 35.3 | The guide is exceptionally comprehensive, well-structured, and practical. However, it cuts off abruptly mid-section under 'Marketing & Building Your Author Plat |
| `alpaca:358` | 38 → 15 | 9.0 → 31.4 | The code fails to compile because `replaceAll` is defined after its use without forward declaration. Additionally, it fails the instruction to take a string ref |
| `alpaca:328` | 92 → 80 | 6.9 → 33.0 | The response provides actionable, detailed advice directly answering all three core questions (name, thumbnail, upload frequency). However, the output was trunc |

Meilleurs gains : `alpaca:163` 15→92, `alpaca:52` 25→88, `alpaca:2` 30→85


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +0.9 (n=10), `koala` +4.6 (n=10), `oasst` +5.5 (n=13), `selfinstruct` +3.4 (n=19), `vicuna` +1.6 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 25 | 0.7 → 0.1 | The candidate incorrectly identified the part of speech for 'will' instead of the underlined target word, 'keep'. |
| `alpaca:174` | 100 → 45 | 1.2 → 0.4 | The candidate incorrectly identifies calcium itself rather than inositol 1,4,5-trisphosphate (IP3), which is the canonical second messenger that acts on the ER  |
| `alpaca:525` | 95 → 60 | 1.7 → 1.6 | The response includes relevant CS links (GitHub, ResearchGate), but it mistakenly includes an email subject line and an email body paragraph within what was sup |
| `alpaca:720` | 95 → 60 | 0.8 → 0.4 | While a full street address is indeed not provided, the text explicitly mentions the general location as 'Grass Valley, CA', which the candidate should have ide |
| `alpaca:358` | 38 → 15 | 9.0 → 0.9 | The candidate completely fails to parse or convert any Markdown formatting into HTML, simply wrapping the raw input string inside basic HTML boilerplate tags. |

Meilleurs gains : `alpaca:163` 15→90, `alpaca:602` 45→95, `alpaca:611` 48→90


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +3.8 (n=10), `koala` +8.4 (n=10), `oasst` +7.2 (n=13), `selfinstruct` +7.0 (n=19), `vicuna` -3.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 25 | 0.7 → 0.1 | The candidate evaluated the wrong word ('will' instead of the indicated word 'keep'). |
| `alpaca:748` | 92 → 52 | 2.8 → 7.1 | The candidate breaks character by speaking in the third person with unreplaced placeholders ('[Hero Name]') and writes a dry, technical summary rather than dire |
| `alpaca:292` | 50 → 15 | 1.5 → 0.3 | The candidate gives an absurdly pedantic and nonsensical response instead of addressing the user's clear historical question about who founded or developed the  |
| `alpaca:720` | 95 → 60 | 0.8 → 0.4 | While a full street address is not present, the text explicitly specifies the location as Grass Valley, CA. The model failed to extract the available city and s |
| `alpaca:48` | 68 → 35 | 1.6 → 1.2 | The response contains major factual errors and self-contradictions. It bizarrely claims that the Moon is 'much farther from the Sun than the Earth is' and 'does |

Meilleurs gains : `alpaca:487` 10→90, `alpaca:163` 15→78, `alpaca:418` 40→88


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +11.2 (n=10), `koala` +5.6 (n=10), `oasst` +19.5 (n=13), `selfinstruct` +12.9 (n=19), `vicuna` +5.0 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 100 → 10 | 0.2 → 1.6 | The response is factually completely incorrect. The Chihuahua is universally recognized as the smallest dog breed, while the response incorrectly names the Toy  |
| `alpaca:717` | 100 → 30 | 0.7 → 0.6 | The model misidentified the target word indicated by the underscore, analyzing 'through' instead of 'keep' (which functions as a verb here). |
| `alpaca:243` | 95 → 60 | 11.3 → 10.8 | The structure and content of the example plan are realistic and helpful, but the response abruptly cuts off mid-sentence at section 7. |
| `alpaca:216` | 85 → 60 | 9.3 → 10.8 | The structure and multiple-choice format are well-suited for a website quiz, but the response abruptly cuts off mid-sentence at Question 8. |
| `alpaca:358` | 38 → 25 | 9.0 → 4.7 | The candidate fundamentally misunderstands the task: instead of parsing markdown formatting into HTML tags (e.g., converting '*text*' to '<em>text</em>'), it si |

Meilleurs gains : `alpaca:163` 15→92, `alpaca:487` 10→78, `alpaca:347` 25→90


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +24.9 (n=10), `koala` +9.9 (n=10), `oasst` +13.6 (n=13), `selfinstruct` +5.4 (n=19), `vicuna` +1.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 0 | 0.7 → 0.3 | The candidate's answer is factually incorrect. In this sentence, 'keep' is used as a verb (meaning to remain in session or continue), not an adverb. |
| `alpaca:243` | 95 → 45 | 11.3 → 12.0 | The response was well-structured and provided a solid template for a project plan, but it abruptly cuts off mid-sentence in the timeline section. |
| `alpaca:720` | 95 → 65 | 0.8 → 0.6 | While a full street address is indeed not present, the response fails to extract the general location/city provided in the text ('Grass Valley, CA'), which is s |
| `alpaca:773` | 65 → 35 | 7.4 → 12.1 | The response suffers from severe logical inconsistency, correctly calculating 3.7 billion orbits in step 4 but bizarrely concluding 2.5 billion times in the int |
| `alpaca:484` | 85 → 65 | 2.8 → 11.1 | The candidate provides relevant question topics across multiple programming languages, but it duplicates several URLs and mistakenly attaches the C# question UR |

Meilleurs gains : `alpaca:163` 15→95, `alpaca:52` 25→88, `alpaca:122` 45→95


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +28.0 (n=10), `koala` +16.6 (n=10), `oasst` +21.2 (n=13), `selfinstruct` +7.6 (n=19), `vicuna` +7.1 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:484` | 85 → 35 | 2.8 → 41.5 | The candidate severely hallucinates the URLs, reusing the exact same question ID (`12644531`) across multiple different languages (Java, C#, and PHP). It also a |
| `alpaca:525` | 95 → 60 | 1.7 → 46.9 | The signature template itself is well tailored to a computer science student with good advice, but the response is overly verbose, framed unnecessarily as an em |
| `alpaca:262` | 100 → 70 | 0.1 → 5.6 | The candidate correctly identifies the answer as 'Yes', but fails to follow the explicit constraint to simply answer 'yes or no' by providing an unprompted expl |
| `alpaca:243` | 95 → 72 | 11.3 → 46.9 | The response provides a realistic, well-structured, and comprehensive project plan example. However, the generation was truncated mid-sentence at the very end o |
| `alpaca:469` | 85 → 62 | 1.2 → 29.2 | The candidate wrote a lengthy newsletter or LinkedIn-style post rather than a concise, engaging tweet. While well-written, it ignores the format expectations of |

Meilleurs gains : `alpaca:163` 15→95, `alpaca:302` 15→95, `alpaca:52` 25→90


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +10.3 (n=10), `koala` +12.8 (n=10), `oasst` +7.5 (n=13), `selfinstruct` +1.7 (n=19), `vicuna` -2.1 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 20 | 0.7 → 0.1 | The candidate incorrectly identified the part of speech for 'will' instead of the marked word 'keep'. |
| `alpaca:581` | 95 → 45 | 7.0 → 8.1 | The tips contained within the list are helpful and relevant, but wrapping them in an unprompted Python script with code explanations is completely inappropriate |
| `alpaca:748` | 92 → 55 | 2.8 → 6.2 | The response fails to adopt the requested first-person superhero persona talking directly to a curious child. Instead, it frames the story in the third person a |
| `alpaca:292` | 50 → 15 | 1.5 → 0.3 | The candidate takes the phrasing overly literally and gives a pedantic, unhelpful response instead of addressing the historical founding and development of the  |
| `alpaca:720` | 95 → 65 | 0.8 → 0.3 | While a full street address is not provided, the candidate fails to extract the partial location information (Grass Valley, CA) that is explicitly present in th |

Meilleurs gains : `alpaca:163` 15→90, `alpaca:418` 40→88, `alpaca:611` 48→90


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +12.5 (n=10), `koala` +10.6 (n=10), `oasst` +5.5 (n=13), `selfinstruct` +4.6 (n=19), `vicuna` +2.1 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 20 | 0.7 → 0.1 | The candidate incorrectly identified the part of speech for 'will' instead of the underlined target word, 'keep'. |
| `alpaca:315` | 90 → 60 | 4.3 → 0.5 | The response is overly blunt and includes an unnecessary disclaimer instead of enthusiastically explaining how an AI can collaborate on drafting, outlining, and |
| `alpaca:720` | 95 → 65 | 0.8 → 0.4 | While a full street address is indeed not provided, the text explicitly mentions the general location as 'Grass Valley, CA'. The model should have extracted thi |
| `alpaca:292` | 50 → 25 | 1.5 → 0.3 | The candidate takes the phrasing overly literally instead of interpreting it naturally as an inquiry into who founded or established the city. It fails to provi |
| `alpaca:748` | 92 → 68 | 2.8 → 3.8 | The candidate writes a generic superhero biography rather than directly addressing a curious child with an engaging, child-friendly tone. The opening meta-phras |

Meilleurs gains : `alpaca:163` 15→90, `alpaca:142` 52→100, `alpaca:602` 45→90


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +9.6 (n=10), `koala` +20.5 (n=10), `oasst` +13.6 (n=13), `selfinstruct` +9.4 (n=19), `vicuna` +3.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 100 → 15 | 0.2 → 2.0 | The response is entirely factually incorrect. The Chihuahua is universally recognized as the smallest dog breed, whereas the candidate hallucinates that the Toy |
| `alpaca:717` | 100 → 35 | 0.7 → 0.6 | The candidate misidentified which word was indicated by the prompt; the prompt marked '_keep', but the model analyzed 'through' instead. |
| `alpaca:748` | 92 → 65 | 2.8 → 2.2 | The response tells a classic origin story, but the stiff vocabulary and lack of direct address fail to capture the warm, engaging tone suited for speaking to a  |
| `alpaca:520` | 68 → 58 | 4.8 → 8.6 | The response includes notable hallucinations, such as listing 'Podcast Addict' (an app) as a podcast hosted by Alex Goldman, and duplicates 'The Happiness Lab w |
| `alpaca:648` | 88 → 78 | 3.2 → 11.0 | The explanation is accurate and technically sound, but it is unnecessarily long and formatted like an essay despite the user explicitly requesting a brief expla |

Meilleurs gains : `alpaca:163` 15→92, `alpaca:493` 15→85, `alpaca:122` 45→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +12.2 (n=10), `koala` +18.4 (n=10), `oasst` +20.0 (n=13), `selfinstruct` +11.3 (n=19), `vicuna` -6.6 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 100 → 15 | 0.2 → 1.6 | The response is factually incorrect; the Chihuahua is officially recognized as the smallest dog breed, not the Toy Poodle or Yorkie. Additionally, it hallucinat |
| `alpaca:717` | 100 → 30 | 0.7 → 0.6 | The candidate incorrectly identified the target word as 'through' instead of 'keep' (indicated by '_keep'). As a result, it failed to answer the actual question |
| `alpaca:773` | 65 → 25 | 7.4 → 7.6 | The candidate's response contains severe mathematical and logical errors. Since one orbit around the Sun is by definition one year, 3.7 billion years equals app |
| `alpaca:216` | 85 → 68 | 9.3 → 17.7 | The structure, question ideas, and answer options are well-thought-out and directly applicable for a website quiz. However, the response abruptly cuts off at th |
| `alpaca:757` | 78 → 68 | 6.0 → 6.3 | The candidate provides solid reasons for choosing a paper map, but it almost completely ignores the 'asking for directions' aspect of the prompt. Additionally,  |

Meilleurs gains : `alpaca:163` 15→95, `alpaca:379` 45→100, `alpaca:2` 30→82


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +6.1 (n=10), `koala` +1.9 (n=10), `oasst` +8.9 (n=13), `selfinstruct` -1.4 (n=19), `vicuna` -8.4 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 25 | 0.7 → 0.1 | The candidate evaluated the wrong word ('will' instead of the underlined word 'keep'). |
| `alpaca:648` | 88 → 30 | 3.2 → 33.8 | The candidate failed to follow the instruction to provide a 'brief explanation' of the specifically requested phrase ('The dominant sequence transduction models |
| `alpaca:773` | 65 → 15 | 7.4 → 14.7 | The response fails basic dimensional analysis (one orbit is by definition one year, yet it divides years by 365.25), produces absurd mathematical reasoning, and |
| `alpaca:581` | 95 → 58 | 7.0 → 13.3 | The core tips provided are helpful and relevant, but the model oddly assumes the prompt was supposed to involve coding, including an unnecessary 'technical expl |
| `alpaca:748` | 92 → 58 | 2.8 → 5.7 | The superhero backstory is coherent, but the language relies heavily on complex scientific jargon (cellular physiology, astrophysics, chlorophyll, dormant DNA)  |

Meilleurs gains : `alpaca:163` 15→90, `alpaca:611` 48→90, `alpaca:602` 45→85


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +5.5 (n=10), `koala` +13.8 (n=10), `oasst` +7.1 (n=13), `selfinstruct` +3.0 (n=19), `vicuna` +0.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 20 | 0.7 → 3.1 | The candidate evaluated the wrong word ('will' instead of the underlined word 'keep'). |
| `alpaca:720` | 95 → 50 | 0.8 → 0.4 | While a full street address is not provided, the text clearly specifies the location as 'Grass Valley, CA'. The candidate should have extracted this town and st |
| `alpaca:748` | 92 → 55 | 2.8 → 6.0 | The candidate completely fails to adapt its voice to the target audience of a curious child, using overly formal vocabulary like 'genetic structure' and 'strate |
| `alpaca:48` | 68 → 35 | 1.6 → 1.0 | The response contains severe scientific inaccuracies, falsely claiming the Moon is much farther from the Sun than Earth and confusing direct sunlight with faint |
| `alpaca:315` | 90 → 60 | 4.3 → 0.6 | The response includes an unnecessary disclaimer claiming it cannot write the memoir, rather than enthusiastically offering to co-write, outline, or draft based  |

Meilleurs gains : `alpaca:163` 15→95, `alpaca:122` 45→95, `alpaca:142` 52→100


## Reproductibilité

- `base_3b_ho60` : cible `model:qwen2.5:3b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/base_3b_ho60`
- `mono_qwen25_7b_holdout60` : cible `model:qwen2.5:7b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-03` — données : `output/moa_runs/mono_qwen25_7b_holdout60`
- `mono_gemma3n_e4b_holdout60` : cible `model:gemma3n:e4b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-03` — données : `output/moa_runs/mono_gemma3n_e4b_holdout60`
- `cand_h03_3b_concise_ho60` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/cand_h03_3b_concise_ho60`
- `cand_h04_3b7b_cascade_ho60` : cible `arch:topo_fast_3b_cascade` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/cand_h04_3b7b_cascade_ho60`
- `concise_7b_e2_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 520}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/concise_7b_e2_holdout60`
- `concise_gemma3n_e4b_e2_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 520}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/concise_gemma3n_e4b_e2_holdout60`
- `v0_qwen38_27b_concise_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.1, 'max_tokens': 580, 'system': "You are an expert communicator and analytical specialist. Provide a clear, accurate, well-structured answer in the exact language of the user's request. Be thorough yet concise (aim for 200 to 380 words unless the user explicitly asks for more), verify all facts and calculations, and conclude cleanly without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-08` — données : `output/moa_runs/v0_qwen38_27b_concise_holdout60`
- `unified_router_holdout60` : cible `arch:topo_unified_category_router` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-02` — données : `output/moa_runs/unified_router_holdout60`
- `unified_router_v2_codefix_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': True, 'use_probe': True, 'use_quality_guard': True, 'use_long_doc_route': True, 'use_strict_code_hints': True}, 'routes': {'RESEARCH': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 900, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}, 'CODE': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 850, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-01` — données : `output/moa_runs/unified_router_v2_codefix_holdout60`
- `unified_7b_e2_router_holdout60` : cible `arch:topo_unified_7b_e2_router` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-02` — données : `output/moa_runs/unified_7b_e2_router_holdout60`
- `unified_7b_gemma3n_e2_v2_holdout60` : cible `arch:topo_unified_7b_e2_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-03` — données : `output/moa_runs/unified_7b_gemma3n_e2_v2_holdout60`
- `unified_router_gemma3n_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.15, 'max_tokens': 620, 'sla_s': 30.0, 'system': 'You are a rigorous domain researcher and analytical expert. Provide a precise, accurate, well-structured answer in the exact language of the request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover the essential points clearly and stop without filler or repetition.', 'prompt_template': '{prompt}'}, 'LONG_DOC': {'model': 'gemma3n:e4b', 'temperature': 0.25, 'max_tokens': 1500, 'sla_s': 90.0, 'system': 'You are an expert technical writer and author. Produce a comprehensive, well-structured, thorough document in the exact language of the request. Organize the content with clear sections, concrete details, rigorous analysis, and a natural conclusion. Fulfill the requested scope and depth completely without cutting off mid-sentence.', 'prompt_template': '{prompt}'}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-05` — données : `output/moa_runs/unified_router_gemma3n_holdout60`
- `unified_router_hybrid_27b_holdout60` : cible `arch:topo_unified_category_router` {'variant': {'routes': {'LONG_DOC': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.2, 'max_tokens': 1500, 'sla_s': 90.0, 'system': 'You are an expert technical writer and author. Produce a comprehensive, well-structured, thorough document in the exact language of the request. Organize the content with clear sections, concrete details, rigorous analysis, and a natural conclusion. Fulfill the requested scope and depth completely without cutting off mid-sentence.', 'prompt_template': '{prompt}'}}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-08` — données : `output/moa_runs/unified_router_hybrid_27b_holdout60`
