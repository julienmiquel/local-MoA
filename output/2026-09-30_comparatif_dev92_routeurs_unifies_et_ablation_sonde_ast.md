# 📊 Comparatif dev92 Routeurs Unifiés et Ablation Sonde AST (SafeProbeHarness)

**Date**: 2026-09-30

Comparaison appariée sur la suite `dev92` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 2.24) — arch:topo_dynamic_persona_moa : ΔQ=+2.61, ΔObjectif=+7.64 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_fast_3b_cascade : ΔQ=+1.04, ΔObjectif=+5.91 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+3.61, ΔObjectif=+8.44 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+0.47, ΔObjectif=+5.08 (n=92, σ=2.24) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_category_router : ΔQ=+1.76, ΔObjectif=+6.71 (n=92, σ=2.24) → ADOPT (provisoire, dev) → confirmer sur holdout*.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 16.5·√(2/π)/√92 + biais 0.00, |Δ| observé même suite 2.24) = 2.24 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 5 candidats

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
| `persona_b0c_dev92` | arch:topo_dynamic_persona_moa | 92/92 | 69.41 | **66.69** | 65.13 | 2.06 | 1.51 | 4.52 | 132 | 183 | 1.0 | 0/0/0 |
| `fast_cascade_dev92` | arch:topo_fast_3b_cascade | 92/92 | 67.85 | **64.96** | 61.25 | 4.23 | 2.06 | 11.51 | 161 | 238 | 1.0 | 0/0/0 |
| `unified_router_dev92` | arch:topo_unified_category_router | 92/92 | 70.41 | **67.49** | 63.56 | 4.48 | 1.95 | 12.71 | 163 | 247 | 1.0 | 0/0/0 |
| `unified_router_gemma3n_dev92` | arch:topo_unified_category_router | 92/92 | 67.27 | **64.14** | 59.39 | 5.31 | 2.02 | 14.29 | 182 | 278 | 1.0 | 0/0/0 |
| `unified_router_no_probe_dev92` | arch:topo_unified_category_router | 92/92 | 68.56 | **65.77** | 62.13 | 4.00 | 1.98 | 11.23 | 162 | 234 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `persona_b0c_dev92` (arch:topo_dynamic_persona_moa) | 92 | +2.61 [-1.50, 6.46] | +7.64 [3.28, 11.82] | 2.24 | 0.0002 | -3.93 | 0.0→0.0 | 43/20/29 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `fast_cascade_dev92` (arch:topo_fast_3b_cascade) | 92 | +1.04 [-4.23, 5.80] | +5.91 [0.49, 11.07] | 2.24 | 0.0137 | -1.76 | 0.0→0.0 | 49/16/27 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_dev92` (arch:topo_unified_category_router) | 92 | +3.61 [-1.19, 8.02] | +8.44 [3.25, 13.12] | 2.24 | 0.0007 | -1.51 | 0.0→0.0 | 46/21/25 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_gemma3n_dev92` (arch:topo_unified_category_router) | 92 | +0.47 [-4.57, 5.34] | +5.08 [-0.46, 10.54] | 2.24 | 0.0315 | -0.68 | 0.0→0.0 | 43/16/33 | **INCONCLUSIVE → agrandir la suite** |
| `unified_router_no_probe_dev92` (arch:topo_unified_category_router) | 92 | +1.76 [-2.60, 5.73] | +6.71 [2.37, 10.79] | 2.24 | 0.0012 | -1.98 | 0.0→0.0 | 51/13/28 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 59 | **`unified_router_dev92`** (`arch:topo_unified_category_router`) | **63.92** | 67.12 | 1.61 s | `persona_b0c_dev92` (63.83) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 11 | **`persona_b0c_dev92`** (`arch:topo_dynamic_persona_moa`) | **81.67** | 83.09 | 2.79 s | `aa_mono3b_dev92_a` (80.49) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 19 | **`unified_router_no_probe_dev92`** (`arch:topo_unified_category_router`) | **77.94** | 80.11 | 7.72 s | `unified_router_dev92` (71.32) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 3 | **`unified_router_dev92`** (`arch:topo_unified_category_router`) | **88.40** | 89.33 | 18.64 s | `fast_cascade_dev92` (86.80) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 59 | **27.12 %** (16/59) | 1.03 % | 0.636 | **1.44** | **77.59** | **73.65** |
| **`CODE`** | 11 | **0.00 %** (0/11) | 0.05 % | 0.369 | **2.11** | **94.00** | **91.91** |
| **`RESEARCH`** | 19 | **15.79 %** (3/19) | 0.22 % | 0.434 | **1.89** | **84.84** | **83.31** |
| **`LONG_DOC`** | 3 | **0.00 %** (0/3) | 0.00 % | 0.000 | **6.00** | **89.33** | **88.42** |
| **`GLOBAL`** | 92 | **20.65 %** (19/92) | 0.56 % | 0.547 | **1.61** | **81.43** | **78.31** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_dynamic_persona_moa` | `local_llm_adk/architectures/dynamic_persona_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_dynamic_persona_moa — détail

ΔQ par sous-dataset : `helpful_base` +3.8 (n=14), `koala` -0.5 (n=19), `oasst` +0.5 (n=22), `selfinstruct` +6.5 (n=29), `vicuna` -0.5 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:211` | 95 → 30 | 3.5 → 0.5 | The candidate's answer is factually incorrect. In computer science, a queue is fundamentally an Abstract Data Type (ADT) defined by its FIFO behavior, while arr |
| `alpaca:228` | 85 → 40 | 15.9 → 5.8 | The candidate failed to write an actual business plan, providing only a generic outline of instructions for each section. Furthermore, it did not integrate any  |
| `alpaca:385` | 45 → 10 | 2.3 → 0.4 | The response is factually incorrect; the AK-47 is an assault rifle firing an intermediate rifle cartridge, not a submachine gun. |
| `alpaca:133` | 45 → 15 | 4.4 → 1.5 | The conversion is completely incorrect. Adding 16 hours to 1:00 PM PST on December 21 results in 5:00 AM on December 22 in Taipei, not 7:00 PM on December 21, a |
| `alpaca:6` | 75 → 45 | 1.1 → 1.6 | The candidate fundamentally misunderstands how crossword puzzles work, incorrectly claiming that black squares are numbered and contain letters. While the welco |

Meilleurs gains : `alpaca:169` 15→75, `alpaca:280` 15→75, `alpaca:559` 30→85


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


## Reproductibilité

- `aa_mono3b_dev92_a` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_a`
- `persona_b0c_dev92` : cible `arch:topo_dynamic_persona_moa` {'variant': {'persona_mode': 'none', 'n_persona': 0, 'n_neutral': 1}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260927-01` — données : `output/moa_runs/persona_b0c_dev92`
- `fast_cascade_dev92` : cible `arch:topo_fast_3b_cascade` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/fast_cascade_dev92`
- `unified_router_dev92` : cible `arch:topo_unified_category_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-05` — données : `output/moa_runs/unified_router_dev92`
- `unified_router_gemma3n_dev92` : cible `arch:topo_unified_category_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.15, 'max_tokens': 620, 'sla_s': 30.0, 'system': 'You are a rigorous domain researcher and analytical expert. Provide a precise, accurate, well-structured answer in the exact language of the request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover the essential points clearly and stop without filler or repetition.', 'prompt_template': '{prompt}'}, 'LONG_DOC': {'model': 'gemma3n:e4b', 'temperature': 0.25, 'max_tokens': 1500, 'sla_s': 90.0, 'system': 'You are an expert technical writer and author. Produce a comprehensive, well-structured, thorough document in the exact language of the request. Organize the content with clear sections, concrete details, rigorous analysis, and a natural conclusion. Fulfill the requested scope and depth completely without cutting off mid-sentence.', 'prompt_template': '{prompt}'}}}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-05` — données : `output/moa_runs/unified_router_gemma3n_dev92`
- `unified_router_no_probe_dev92` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_probe': False}}}, suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-07` — données : `output/moa_runs/unified_router_no_probe_dev92`
- `aa_mono3b_dev92_b` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_b`
- `aa_mono3b_dev92_c` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_c`
