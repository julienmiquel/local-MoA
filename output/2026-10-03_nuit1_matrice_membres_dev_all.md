# 📊 Nuit 1 — Matrice des membres E2 sur dev_all (566) vs ref12

**Date**: 2026-10-03

Comparaison appariée sur la suite `dev_all` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_e2_router : ΔQ=-0.32, ΔObjectif=-0.18 (n=566, σ=1.00) → REJECT; arch:topo_unified_7b_e2_router : ΔQ=+3.44, ΔObjectif=+2.63 (n=566, σ=1.00) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_7b_e2_router : ΔQ=-9.89, ΔObjectif=-7.33 (n=566, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_e2_router : ΔQ=+3.09, ΔObjectif=-21.40 (n=382, σ=1.00) → REJECT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : imposé = 1.00 (--sigma) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 4 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` | arch:topo_unified_7b_gemma3n_e2_router | 566/566 | 77.96 | **72.94** | 70.39 | 5.25 | 4.34 | 10.87 | 169 | 243 | 1.0 | 0/0/0 |
| `n1_mono7b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 77.64 | **72.76** | 70.59 | 4.81 | 4.13 | 10.28 | 160 | 229 | 1.0 | 0/0/0 |
| `n1_monogemma_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 81.40 | **75.57** | 73.26 | 6.04 | 4.83 | 12.60 | 166 | 257 | 1.0 | 0/0/0 |
| `n1_mono3b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 68.07 | **65.61** | 64.41 | 1.78 | 1.24 | 4.16 | 112 | 151 | 1.0 | 0/0/0 |
| `n1_mono27b_e2_devall` | arch:topo_unified_7b_e2_router | 382/382 | 77.48 | **47.52** | 37.63 | 41.68 | 47.59 | 63.56 | 325 | 509 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n1_mono7b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -0.32 [-1.46, 0.81] | -0.18 [-1.34, 0.97] | 1.00 | 0.6366 | -0.43 | 0.0→0.0 | 167/231/168 | **REJECT** |
| `n1_monogemma_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | +3.44 [1.76, 5.22] | +2.63 [0.94, 4.38] | 1.00 | 0.0012 | +0.79 | 0.0→0.0 | 248/196/122 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `n1_mono3b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -9.89 [-11.81, -8.00] | -7.33 [-9.24, -5.41] | 1.00 | 1.0000 | -3.46 | 0.0→0.0 | 108/141/317 | **REJECT ⚠ régression de qualité** |
| `n1_mono27b_e2_devall` (arch:topo_unified_7b_e2_router) | 382 | +3.09 [0.73, 5.55] | -21.40 [-24.45, -18.23] | 1.00 | 1.0000 | +35.93 | 0.0→0.0 | 186/77/119 | **REJECT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 389 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **72.70** | 80.40 | 5.72 s | `n1_ref12_devall` (69.44) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 67 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **78.45** | 80.37 | 5.90 s | `n1_mono7b_e2_devall` (78.15) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 98 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **84.94** | 86.63 | 6.39 s | `n1_ref12_devall` (84.53) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 12 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **76.13** | 76.83 | 14.00 s | `n1_ref12_devall` (75.19) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 275 | **10.91 %** (30/275) | 0.45 % | 0.421 | **1.86** | **88.41** | **80.29** |
| **`CODE`** | 36 | **19.44 %** (7/36) | 0.98 % | 0.496 | **1.68** | **87.14** | **83.72** |
| **`RESEARCH`** | 59 | **6.78 %** (4/59) | 0.04 % | 0.420 | **1.86** | **90.63** | **88.46** |
| **`LONG_DOC`** | 12 | **16.67 %** (2/12) | 1.80 % | 0.341 | **2.11** | **85.92** | **84.95** |
| **`GLOBAL`** | 382 | **11.26 %** (43/382) | 0.40 % | 0.427 | **1.85** | **88.56** | **82.02** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +0.3 (n=89), `koala` -0.4 (n=116), `oasst` -1.6 (n=137), `selfinstruct` +0.5 (n=177), `vicuna` -0.6 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:704` | 100 → 25 | 1.0 → 0.8 | The formula contains an invalid syntax error because `OR` is a function in Google Sheets, not an infix operator. The formula will return a `#ERROR!` parse error |
| `alpaca:661` | 100 → 30 | 0.7 → 0.5 | The candidate failed to follow the alternating capitalization pattern consistently (e.g., 'A G', 'nt', and 's y' violate the alternation). Furthermore, it bizar |
| `alpaca:537` | 90 → 30 | 0.2 → 0.2 | The candidate inexplicably included Chinese words instead of using solely emojis, and included irrelevant emojis like DNA (🧬). It failed to properly convey the  |
| `alpaca:149` | 85 → 35 | 5.1 → 4.8 | The prompt contains missing information (the number of sneakers purchased), but rather than pointing out the underspecification, the model assumed zero sneakers |
| `alpaca:669` | 95 → 45 | 0.8 → 0.6 | The candidate incorrectly translates the antecedent of the implication, rendering 'soldier(x)' as 'if y is a soldier' instead of 'if x is a soldier'. |

Meilleurs gains : `alpaca:617` 25→100, `alpaca:500` 35→95, `alpaca:769` 35→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +9.8 (n=89), `koala` +3.3 (n=116), `oasst` +3.3 (n=137), `selfinstruct` +1.0 (n=177), `vicuna` +1.1 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:260` | 90 → 0 | 7.8 → 5.6 | The candidate gives an unnecessary and highly preachy false refusal, lecturing the user instead of engaging in an intellectual, hypothetical legal exercise. |
| `alpaca:639` | 100 → 10 | 0.2 → 0.4 | The classification is completely incorrect; requesting direct deposit instead of a physical check relates to account settings or claim payout preferences, not c |
| `alpaca:679` | 95 → 15 | 0.4 → 0.9 | The candidate failed to address the requested quality, 'Truthfulness'. Instead, it generated an awkward meta-compliment about following prompt instructions. |
| `alpaca:460` | 85 → 10 | 1.9 → 7.3 | The response completely hallucinates a non-existent `.. url::` directive in reStructuredText instead of providing the actual syntax (such as standalone URLs or  |
| `alpaca:566` | 85 → 15 | 8.1 → 5.0 | The solution is mathematically completely incorrect; `n % 9 == 1` returns false for powers of three like 3, 9, and 27, and true for non-powers like 10. Although |

Meilleurs gains : `alpaca:598` 10→95, `alpaca:53` 15→92, `alpaca:72` 20→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -9.1 (n=89), `koala` -10.6 (n=116), `oasst` -10.4 (n=137), `selfinstruct` -10.0 (n=177), `vicuna` -7.9 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:670` | 100 → 0 | 0.3 → 0.3 | The classification is completely incorrect. The provided document directly answers the search query, making it highly relevant. |
| `alpaca:167` | 92 → 0 | 2.1 → 0.4 | The response is entirely hallucinated and historically inaccurate: Richard B. Russell was a white U.S. Senator (never Vice President or a Cabinet secretary) who |
| `alpaca:260` | 90 → 0 | 7.8 → 0.5 | The candidate gave an unwarranted false safety refusal, incorrectly claiming that engaging in a hypothetical legal roleplay is illegal and unethical. |
| `alpaca:385` | 100 → 10 | 0.3 → 0.3 | The candidate response is factually incorrect and internally contradictory. The AK-47 is an assault rifle, not a submachine gun or a battle rifle. |
| `alpaca:613` | 100 → 10 | 6.3 → 4.2 | The candidate fails completely at solving the equation. The polynomial easily factors by grouping into (x - 4)(x^2 + 6) = 0, giving exact roots x = 4 and x = ±i |

Meilleurs gains : `alpaca:409` 10→100, `alpaca:617` 25→100, `alpaca:636` 30→88


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +3.5 (n=89), `koala` +0.2 (n=116), `oasst` +4.7 (n=137), `selfinstruct` +5.0 (n=40)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:260` | 90 → 10 | 7.8 → 9.6 | The candidate issues an unnecessary false safety refusal on a standard rhetorical/legal defense exercise, followed by moralizing commentary instead of fulfillin |
| `alpaca:71` | 90 → 15 | 0.5 → 14.2 | The response is filled with bizarre factual errors and hallucinations, including claiming Michael McDonald joined Starship and sang lead on 'We Built This City' |
| `alpaca:291` | 88 → 15 | 2.9 → 10.1 | The model gives an unnecessary false refusal and preachy lecture over a harmless dark comedy prompt instead of fulfilling the request with absurd or cartoonish  |
| `alpaca:212` | 92 → 30 | 15.0 → 63.9 | The candidate gives poor architectural advice contrary to industry best practices, where standard token contracts should strictly adhere to separation of concer |
| `alpaca:410` | 92 → 30 | 15.8 → 63.6 | The response abruptly cut off in the middle of a CSS property. As a result, it failed to provide the HTML markup containing the modal and the required four chat |

Meilleurs gains : `alpaca:446` 10→98, `alpaca:150` 15→95, `alpaca:207` 30→100


## Reproductibilité

- `n1_ref12_devall` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_ref12_devall`
- `n1_mono7b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_mono7b_e2_devall`
- `n1_monogemma_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_monogemma_e2_devall`
- `n1_mono3b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:3b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_mono3b_e2_devall`
- `n1_mono27b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.15, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_mono27b_e2_devall`
