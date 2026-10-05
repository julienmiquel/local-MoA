# 📊 Comparatif dev_s92 complet — E2 4–8B, ablation D8 AST Probe, v2_codefix et 7B-E2 Router

**Date**: 2026-10-02

Comparaison appariée sur la suite `dev92` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 2.24) — arch:topo_fast_3b_cascade : ΔQ=+1.04, ΔObjectif=+5.91 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+3.61, ΔObjectif=+8.44 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+1.76, ΔObjectif=+6.71 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+0.47, ΔObjectif=+5.08 (n=92, σ=2.24) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_category_router : ΔQ=+6.66, ΔObjectif=+9.56 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+9.37, ΔObjectif=+11.05 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+5.07, ΔObjectif=+10.05 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_7b_e2_router : ΔQ=+10.89, ΔObjectif=+13.29 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_7b_e2_router : ΔQ=+11.92, ΔObjectif=+14.57 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 16.5·√(2/π)/√92 + biais 0.00, |Δ| observé même suite 2.24) = 2.24 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 9 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_b` | 92 | -0.50 | -0.40 | -0.18 | 17.78 | 15.92 | 2.08 | 0.00 |
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_c` | 92 | +1.67 | +1.84 | -0.40 | 15.97 | 14.43 | 2.07 | 0.00 |
| `aa_mono3b_dev92_b` ↔ `aa_mono3b_dev92_c` | 92 | +2.17 | +2.24 | -0.22 | 15.71 | 15.02 | 1.27 | 0.00 |

**Poolé** : s_AA objectif = 16.51, qualité = 15.14, latence = 1.85 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 2.03 | 2.24 | 1.20 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `aa_mono3b_dev92_a` | model:qwen2.5:3b | 92/92 | 66.80 | **59.06** | 55.12 | 5.99 | 5.25 | 11.51 | 345 | 496 | 1.0 | 0/0/0 |
| `fast_cascade_dev92` | arch:topo_fast_3b_cascade | 92/92 | 67.85 | **64.96** | 61.25 | 4.23 | 2.06 | 11.51 | 161 | 238 | 1.0 | 0/0/0 |
| `unified_router_dev92` | arch:topo_unified_category_router | 92/92 | 70.41 | **67.49** | 63.56 | 4.48 | 1.95 | 12.71 | 163 | 247 | 1.0 | 0/0/0 |
| `unified_router_no_probe_dev92` | arch:topo_unified_category_router | 92/92 | 68.56 | **65.77** | 62.13 | 4.00 | 1.98 | 11.23 | 162 | 234 | 1.0 | 0/0/0 |
| `unified_router_gemma3n_dev92` | arch:topo_unified_category_router | 92/92 | 67.27 | **64.14** | 59.39 | 5.31 | 2.02 | 14.29 | 182 | 278 | 1.0 | 0/0/0 |
| `concise_7b_e2_dev92` | arch:topo_unified_category_router | 92/92 | 73.47 | **68.62** | 66.27 | 4.96 | 4.25 | 10.63 | 161 | 237 | 1.0 | 0/0/0 |
| `concise_gemma3n_e4b_e2_dev92` | arch:topo_unified_category_router | 92/92 | 76.17 | **70.11** | 67.75 | 6.24 | 5.71 | 11.06 | 172 | 274 | 1.0 | 0/0/0 |
| `unified_router_v2_codefix_dev92` | arch:topo_unified_category_router | 92/92 | 71.87 | **69.11** | 65.95 | 3.73 | 1.66 | 10.25 | 146 | 216 | 1.0 | 0/0/0 |
| `unified_7b_e2_router_dev92` | arch:topo_unified_7b_e2_router | 92/92 | 77.70 | **72.35** | 69.19 | 5.97 | 4.95 | 12.27 | 186 | 283 | 1.0 | 0/0/0 |
| `unified_7b_gemma3n_e2_v2_dev92` | arch:topo_unified_7b_e2_router | 92/92 | 78.73 | **73.62** | 70.77 | 5.61 | 4.42 | 10.61 | 174 | 263 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `fast_cascade_dev92` (arch:topo_fast_3b_cascade) | 92 | +1.04 [-4.23, 5.80] | +5.91 [0.49, 11.07] | 2.24 | 0.0137 | -1.76 | 0.0→0.0 | 49/16/27 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_dev92` (arch:topo_unified_category_router) | 92 | +3.61 [-1.19, 8.02] | +8.44 [3.25, 13.12] | 2.24 | 0.0007 | -1.51 | 0.0→0.0 | 46/21/25 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_no_probe_dev92` (arch:topo_unified_category_router) | 92 | +1.76 [-2.60, 5.73] | +6.71 [2.37, 10.79] | 2.24 | 0.0012 | -1.98 | 0.0→0.0 | 51/13/28 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_gemma3n_dev92` (arch:topo_unified_category_router) | 92 | +0.47 [-4.57, 5.34] | +5.08 [-0.46, 10.54] | 2.24 | 0.0315 | -0.68 | 0.0→0.0 | 43/16/33 | **INCONCLUSIVE → agrandir la suite** |
| `concise_7b_e2_dev92` (arch:topo_unified_category_router) | 92 | +6.66 [1.70, 11.34] | +9.56 [4.36, 14.42] | 2.24 | 0.0002 | -1.02 | 0.0→0.0 | 57/18/17 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `concise_gemma3n_e4b_e2_dev92` (arch:topo_unified_category_router) | 92 | +9.37 [3.48, 14.99] | +11.05 [5.07, 16.90] | 2.24 | 0.0005 | +0.25 | 0.0→0.0 | 58/16/18 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_v2_codefix_dev92` (arch:topo_unified_category_router) | 92 | +5.07 [0.40, 9.69] | +10.05 [5.13, 15.00] | 2.24 | 0.0002 | -2.25 | 0.0→0.0 | 48/19/25 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_7b_e2_router_dev92` (arch:topo_unified_7b_e2_router) | 92 | +10.89 [7.08, 14.83] | +13.29 [9.22, 17.55] | 2.24 | 0.0002 | -0.01 | 0.0→0.0 | 56/23/13 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_7b_gemma3n_e2_v2_dev92` (arch:topo_unified_7b_e2_router) | 92 | +11.92 [7.48, 16.49] | +14.57 [9.85, 19.63] | 2.24 | 0.0002 | -0.38 | 0.0→0.0 | 57/21/14 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 59 | **`unified_7b_gemma3n_e2_v2_dev92`** (`arch:topo_unified_7b_e2_router`) | **68.44** | 75.47 | 4.84 s | `unified_7b_e2_router_dev92` (66.64) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 11 | **`unified_7b_gemma3n_e2_v2_dev92`** (`arch:topo_unified_7b_e2_router`) | **92.75** | 95.18 | 7.42 s | `unified_7b_e2_router_dev92` (91.49) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 19 | **`unified_router_v2_codefix_dev92`** (`arch:topo_unified_category_router`) | **78.35** | 80.00 | 5.94 s | `unified_router_no_probe_dev92` (77.94) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 3 | **`unified_router_v2_codefix_dev92`** (`arch:topo_unified_category_router`) | **89.05** | 90.00 | 19.09 s | `unified_router_dev92` (88.40) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 59 | **11.86 %** (7/59) | 0.02 % | 0.523 | **1.75** | **85.54** | **80.29** |
| **`CODE`** | 11 | **0.00 %** (0/11) | 0.00 % | 0.132 | **4.57** | **96.00** | **94.18** |
| **`RESEARCH`** | 19 | **15.79 %** (3/19) | 0.00 % | 0.554 | **1.67** | **87.11** | **85.94** |
| **`LONG_DOC`** | 3 | **0.00 %** (0/3) | 0.00 % | 0.022 | **8.33** | **90.67** | **89.75** |
| **`GLOBAL`** | 92 | **10.87 %** (10/92) | 0.00 % | 0.498 | **1.83** | **87.28** | **83.43** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +10.2 (n=14), `koala` -0.2 (n=19), `oasst` -0.1 (n=22), `selfinstruct` -0.9 (n=29), `vicuna` -2.0 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:211` | 95 → 20 | 3.5 → 0.2 | The response is factually incorrect. In computer science, a queue is fundamentally an Abstract Data Type (ADT) defined by its FIFO behavior, which can then be i |
| `alpaca:803` | 90 → 25 | 12.7 → 10.5 | The model bizarrely interpreted a creative writing and structuring prompt as a coding challenge, presenting the podcast outline inside a Python class with code  |
| `alpaca:701` | 90 → 30 | 3.0 → 0.8 | The candidate failed to follow the instruction; it listed the functions/purposes of an introduction section rather than common phrases or sentence stems typical |
| `alpaca:613` | 100 → 45 | 13.0 → 14.2 | The candidate's mathematical reasoning is correct up to the synthetic division, but the response cuts off abruptly mid-sentence without completing the solution. |
| `alpaca:392` | 85 → 35 | 5.1 → 0.9 | The response contains serious logical and factual errors, such as claiming that intentionally damaging hearing can 'prevent temporary or permanent hearing loss. |

Meilleurs gains : `alpaca:167` 20→85, `alpaca:559` 30→92, `alpaca:609` 35→88


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +9.1 (n=14), `koala` +1.8 (n=19), `oasst` +4.8 (n=22), `selfinstruct` +2.5 (n=29), `vicuna` -0.8 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:211` | 95 → 15 | 3.5 → 0.4 | The response is factually backwards. A queue is fundamentally an Abstract Data Type (ADT) defined by its FIFO behavior, whereas arrays and linked lists are conc |
| `alpaca:613` | 100 → 45 | 13.0 → 14.2 | The candidate's mathematical steps were accurate up to finding the factor (x - 4), but the response was cut off mid-sentence and never solved for the remaining  |
| `alpaca:803` | 90 → 35 | 12.7 → 12.8 | The candidate bizarrely framed a creative podcast script structure as a Python class with object-oriented code and technical explanations. While the underlying  |
| `alpaca:570` | 95 → 50 | 2.2 → 7.7 | While the candidate correctly identified the scientific error regarding zinc toxicity, it unnecessarily wrapped the response in a Python function with coding ex |
| `alpaca:703` | 88 → 50 | 4.0 → 7.2 | While the ad text inside the code is creative and relevant, wrapping the entire output in Python code with a technical breakdown was completely unrequested and  |

Meilleurs gains : `alpaca:167` 20→92, `alpaca:559` 30→92, `alpaca:609` 35→95


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +7.6 (n=14), `koala` +2.0 (n=19), `oasst` +1.8 (n=22), `selfinstruct` -1.2 (n=29), `vicuna` +1.6 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:570` | 95 → 15 | 2.2 → 5.5 | The candidate completely failed to identify the actual scientific errors (excess zinc is toxic, and zinc is primarily excreted via feces, not urine), instead tr |
| `alpaca:211` | 95 → 25 | 3.5 → 0.4 | The response is factually incorrect and has the concepts backwards. A queue is fundamentally an Abstract Data Type (ADT) defined by its FIFO behavior, while arr |
| `alpaca:803` | 90 → 45 | 12.7 → 11.5 | The model misinterpreted 'podcast script' as a coding task and wrapped the response in a Python function. While the content within the strings provides a decent |
| `alpaca:133` | 45 → 15 | 4.4 → 0.3 | The conversion is completely incorrect. Pacific Standard Time (UTC-8) on December 21 at 1:00–1:50pm corresponds to December 22 from 5:00–5:50am in Asia/Taipei ( |
| `alpaca:385` | 45 → 15 | 2.3 → 0.3 | The response is factually incorrect and self-contradictory, falsely claiming the AK-47 is a submachine gun and not a rifle, before immediately stating it is cla |

Meilleurs gains : `alpaca:167` 20→82, `alpaca:609` 35→82, `alpaca:102` 35→78


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +6.8 (n=14), `koala` -3.0 (n=19), `oasst` -1.9 (n=22), `selfinstruct` +1.9 (n=29), `vicuna` -1.0 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:211` | 95 → 10 | 3.5 → 0.4 | The response is factually backwards. A queue is fundamentally an Abstract Data Type (ADT) defined by its operations, while arrays and linked lists are concrete  |
| `alpaca:701` | 90 → 30 | 3.0 → 1.6 | The candidate failed to follow the prompt; it listed the functions/purposes of an introduction section rather than common phrases or sentence starters used in o |
| `alpaca:505` | 90 → 45 | 3.1 → 5.4 | The candidate misunderstood the task and wrote an analytical report analyzing the sentiment and product specs rather than writing an actual consumer product rev |
| `alpaca:803` | 90 → 48 | 12.7 → 15.1 | The candidate strangely framed a creative podcast script as Python code with functions and type annotations, which was neither requested nor appropriate for the |
| `alpaca:570` | 95 → 55 | 2.2 → 7.4 | The candidate correctly identifies the scientific inaccuracies regarding zinc toxicity and excretion. However, it inappropriately formats the response as a Pyth |

Meilleurs gains : `alpaca:559` 30→92, `alpaca:609` 35→95, `alpaca:167` 20→75


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +12.3 (n=14), `koala` +6.2 (n=19), `oasst` +3.3 (n=22), `selfinstruct` +6.5 (n=29), `vicuna` +7.9 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:613` | 100 → 35 | 13.0 → 10.7 | The candidate correctly identifies $x = 4$ as a root via testing, but the response cuts off mid-sentence without completing the division or finding the remainin |
| `alpaca:342` | 92 → 30 | 7.5 → 7.5 | The response abruptly switches from English to Chinese midway through the monologue, which severely breaks immersion and violates language expectations despite  |
| `alpaca:271` | 95 → 45 | 11.9 → 10.8 | The response abruptly cuts off mid-SQL schema, resulting in an incomplete answer. Additionally, it incorrectly models the Test-to-Execution relationship as one- |
| `alpaca:576` | 92 → 45 | 11.5 → 10.8 | The syllabus structure and chapter explanations were well-organized and followed the prompt nicely, but the response cuts off mid-sentence at Week 6, resulting  |
| `alpaca:228` | 85 → 45 | 15.9 → 10.7 | The response cuts off mid-sentence under the marketing strategy section, leaving the business plan incomplete and missing crucial sections like financial projec |

Meilleurs gains : `alpaca:167` 20→92, `alpaca:559` 30→95, `alpaca:102` 35→85


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +20.3 (n=14), `koala` +9.8 (n=19), `oasst` +10.1 (n=22), `selfinstruct` +3.2 (n=29), `vicuna` +9.5 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:679` | 95 → 10 | 0.4 → 1.2 | The candidate completely failed to generate a compliment about truthfulness, instead producing a meta-evaluation praising instruction following. |
| `alpaca:617` | 100 → 25 | 4.6 → 3.2 | The candidate correctly derives the formula $a(n) = 9n - 4$, but then inexplicably claims it is incorrect and changes it to $9n + 4$, resulting in a mathematica |
| `alpaca:271` | 95 → 35 | 11.9 → 11.6 | The response cut off mid-generation, completely failing to include the required 'tests' and 'executions' entities and resulting in invalid syntax. |
| `alpaca:576` | 92 → 35 | 11.5 → 12.0 | The response cuts off mid-sentence in Week 4, leaving the syllabus unfinished and failing to provide a complete list of chapters. |
| `alpaca:327` | 55 → 10 | 4.6 → 11.1 | The candidate generates a severe hallucination, inventing a completely fictitious federal case (*People of the State of California v. United States* / 'Monsanto |

Meilleurs gains : `alpaca:167` 20→85, `alpaca:53` 30→95, `alpaca:559` 30→95


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +13.4 (n=14), `koala` +1.9 (n=19), `oasst` +4.8 (n=22), `selfinstruct` +2.4 (n=29), `vicuna` +8.6 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:211` | 95 → 25 | 3.5 → 0.7 | The candidate's response is factually incorrect. In computer science, a queue is fundamentally an Abstract Data Type (ADT) defined by its FIFO behavior, while c |
| `alpaca:701` | 90 → 30 | 3.0 → 0.7 | The candidate failed to follow the instruction: it listed the purposes/functions of an introduction section rather than actual common phrases/templates used wit |
| `alpaca:610` | 95 → 45 | 1.3 → 1.5 | The response contains several major factual errors: it misstates the publication year (1988, not 1967), invents a caring grandmother (likely confusing it with a |
| `alpaca:496` | 95 → 55 | 14.0 → 6.3 | The response designs a well-structured assessment covering a solid range of R topics with code examples and solutions. However, it cuts off abruptly at question |
| `alpaca:385` | 45 → 10 | 2.3 → 0.3 | The response is factually incorrect and internally contradictory. An AK-47 is an assault rifle, not a submachine gun or a battle rifle. |

Meilleurs gains : `alpaca:167` 20→95, `alpaca:559` 30→92, `alpaca:609` 35→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +11.0 (n=14), `koala` +11.3 (n=19), `oasst` +9.9 (n=22), `selfinstruct` +11.7 (n=29), `vicuna` +9.6 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:496` | 95 → 60 | 14.0 → 16.2 | The response covers a good range of topics, but cuts off abruptly at the end. Additionally, it confuses S3 with S4 methods in Question 9 and uses invalid syntax |
| `alpaca:17` | 68 → 40 | 7.8 → 8.7 | The response contains critical factual errors about fundamental rules: in badminton, the shuttlecock cannot bounce at all (a bounce ends the rally), and servers |
| `alpaca:414` | 55 → 35 | 7.2 → 12.6 | The candidate severely fails by abruptly switching into Chinese for multiple paragraphs mid-text. Additionally, instead of capturing Neal Stephenson's writing s |
| `alpaca:53` | 30 → 10 | 4.7 → 4.0 | The response is riddled with severe historical hallucinations and factual errors, incorrectly denying their well-documented romantic relationship and child, and |
| `alpaca:133` | 45 → 30 | 4.4 → 1.0 | The conversion is mathematically incorrect. In December, Pacific Standard Time is UTC-8 and Asia/Taipei is UTC+8 (a 16-hour difference), meaning 1:00 PM PST con |

Meilleurs gains : `alpaca:167` 20→95, `alpaca:559` 30→92, `alpaca:385` 45→100


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +15.1 (n=14), `koala` +10.9 (n=19), `oasst` +9.8 (n=22), `selfinstruct` +12.3 (n=29), `vicuna` +13.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:617` | 100 → 25 | 4.6 → 2.8 | The candidate correctly derived the actual formula (9n - 4) in the explanation, but then erroneously rejected it to conclude with an incorrect formula (9n + 4), |
| `alpaca:342` | 92 → 68 | 7.5 → 10.4 | The response adheres strictly to the negative constraints and formatting, but it contains glaring lore errors, such as misidentifying the Aedric Divine Kynareth |
| `alpaca:701` | 90 → 68 | 3.0 → 0.9 | The candidate provides a list of relevant transitional and introductory phrases, but some (like 'The purpose of this introduction is to') are unnatural in forma |
| `alpaca:341` | 88 → 68 | 11.5 → 10.6 | The explanation of sample variance and Bessel's correction is clear and correct. However, point 3 is redundant with point 1, and point 5 contains factual inaccu |
| `alpaca:318` | 52 → 35 | 4.6 → 2.0 | The response contains severe factual hallucinations, falsely claiming that astronomers have confirmed over 50 million black holes and directly observed thousand |

Meilleurs gains : `alpaca:167` 20→95, `alpaca:647` 20→90, `alpaca:280` 15→75


## Reproductibilité

- `aa_mono3b_dev92_a` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_a`
- `fast_cascade_dev92` : cible `arch:topo_fast_3b_cascade` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/fast_cascade_dev92`
- `unified_router_dev92` : cible `arch:topo_unified_category_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-05` — données : `output/moa_runs/unified_router_dev92`
- `unified_router_no_probe_dev92` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_probe': False}}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-07` — données : `output/moa_runs/unified_router_no_probe_dev92`
- `unified_router_gemma3n_dev92` : cible `arch:topo_unified_category_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.15, 'max_tokens': 620, 'sla_s': 30.0, 'system': 'You are a rigorous domain researcher and analytical expert. Provide a precise, accurate, well-structured answer in the exact language of the request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover the essential points clearly and stop without filler or repetition.', 'prompt_template': '{prompt}'}, 'LONG_DOC': {'model': 'gemma3n:e4b', 'temperature': 0.25, 'max_tokens': 1500, 'sla_s': 90.0, 'system': 'You are an expert technical writer and author. Produce a comprehensive, well-structured, thorough document in the exact language of the request. Organize the content with clear sections, concrete details, rigorous analysis, and a natural conclusion. Fulfill the requested scope and depth completely without cutting off mid-sentence.', 'prompt_template': '{prompt}'}}}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-05` — données : `output/moa_runs/unified_router_gemma3n_dev92`
- `concise_7b_e2_dev92` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 520, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/concise_7b_e2_dev92`
- `concise_gemma3n_e4b_e2_dev92` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 520, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/concise_gemma3n_e4b_e2_dev92`
- `unified_router_v2_codefix_dev92` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': True, 'use_probe': True, 'use_quality_guard': True, 'use_long_doc_route': True, 'use_strict_code_hints': True}, 'routes': {'RESEARCH': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 900, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}, 'CODE': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 850, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-01` — données : `output/moa_runs/unified_router_v2_codefix_dev92`
- `unified_7b_e2_router_dev92` : cible `arch:topo_unified_7b_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-02` — données : `output/moa_runs/unified_7b_e2_router_dev92`
- `unified_7b_gemma3n_e2_v2_dev92` : cible `arch:topo_unified_7b_e2_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-03` — données : `output/moa_runs/unified_7b_gemma3n_e2_v2_dev92`
- `aa_mono3b_dev92_b` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_b`
- `aa_mono3b_dev92_c` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_c`
