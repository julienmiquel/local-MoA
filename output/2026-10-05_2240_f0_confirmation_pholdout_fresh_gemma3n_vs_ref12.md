# 📊 Comparaison MoA — arch:topo_unified_7b_gemma3n_e2_router vs 1 candidat(s)

**Date**: 2026-10-05 22:40

Comparaison appariée sur la suite `pholdout_fresh` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_e2_router : ΔQ=+2.88, ΔObjectif=+2.77 (n=179, σ=1.00) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 14.6·√(2/π)/√179 + biais 0.00) = 1.00 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

> [!WARNING]
> Runs de bruit sur une cible différente de la baseline (arch:topo_unified_7b_e2_router ≠ arch:topo_unified_7b_gemma3n_e2_router) : σ appliqué par transposition (hypothèse : bruit comparable).

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n7_aa_gemma_pdev92_a` ↔ `n7_aa_gemma_pdev92_b` | 92 | -0.54 | -0.52 | +0.13 | 14.63 | 14.16 | 1.74 | 0.00 |

**Poolé** : s_AA objectif = 14.63, qualité = 14.16, latence = 1.74 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.80 | 1.22 | 1.07 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `f0_ref12_pholdout_fresh` | arch:topo_unified_7b_gemma3n_e2_router | 179/179 | 80.44 | **76.08** | 72.87 | 5.33 | 4.23 | 11.11 | 165 | 242 | 1.0 | 0/0/0 |
| `f0_monogemma_e2_pholdout_fresh` | arch:topo_unified_7b_e2_router | 179/179 | 83.31 | **78.85** | 75.97 | 5.42 | 4.53 | 11.44 | 150 | 231 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `f0_monogemma_e2_pholdout_fresh` (arch:topo_unified_7b_e2_router) | 179 | +2.88 [0.24, 5.55] | +2.77 [0.06, 5.50] | 1.00 | 0.0217 | +0.09 | 0.0→0.0 | 69/69/41 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 108 | **`f0_monogemma_e2_pholdout_fresh`** (`arch:topo_unified_7b_e2_router`) | **78.59** | 84.76 | 4.52 s | `f0_ref12_pholdout_fresh` (74.21) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 25 | **`f0_ref12_pholdout_fresh`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **75.53** | 78.20 | 7.81 s | `f0_monogemma_e2_pholdout_fresh` (73.31) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 41 | **`f0_monogemma_e2_pholdout_fresh`** (`arch:topo_unified_7b_e2_router`) | **83.03** | 84.51 | 5.54 s | `f0_ref12_pholdout_fresh` (81.31) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 5 | **`f0_monogemma_e2_pholdout_fresh`** (`arch:topo_unified_7b_e2_router`) | **77.81** | 78.20 | 7.75 s | `f0_ref12_pholdout_fresh` (76.29) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 108 | **12.96 %** (14/108) | 3.50 % | 0.625 | **1.23** | **87.83** | **82.23** |
| **`CODE`** | 25 | **16.00 %** (4/25) | 7.84 % | 0.405 | **1.42** | **84.00** | **81.49** |
| **`RESEARCH`** | 41 | **14.63 %** (6/41) | 4.16 % | 0.648 | **1.21** | **85.73** | **84.30** |
| **`LONG_DOC`** | 5 | **20.00 %** (1/5) | 4.00 % | 1.000 | **1.00** | **81.20** | **80.79** |
| **`GLOBAL`** | 179 | **13.97 %** (25/179) | 4.19 % | 0.602 | **1.25** | **86.63** | **82.56** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +6.0 (n=30), `koala` +4.8 (n=30), `oasst` -0.9 (n=38), `selfinstruct` +4.2 (n=56), `vicuna` -0.5 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:646` | 100 → 15 | 1.5 → 2.5 | The candidate completely failed the scheduling task by inventing pairwise meetings and violating nearly all availability constraints. Participant A is scheduled |
| `palpaca:401` | 92 → 30 | 4.2 → 13.1 | The response suffers from severe technical hallucinations: YARV is already standard CRuby bytecode execution (and command 'gem install yargv' is completely fabr |
| `palpaca:104` | 92 → 50 | 7.5 → 11.4 | The candidate provides a well-structured guide, but completely omits flour from the ingredient list (despite referencing gluten development in flour in the tips |
| `palpaca:465` | 92 → 55 | 3.4 → 4.5 | The response contains an unexplained non-English word ('प्रोत्साहन') and major historical inaccuracies, such as claiming Arab nationalists encouraged the secret |
| `palpaca:791` | 65 → 30 | 7.0 → 5.3 | The candidate explicitly violates the core constraint of not allocating additional data structures by creating both a new set and a result list. A proper O(1) a |

Meilleurs gains : `palpaca:658` 0→100, `palpaca:120` 15→100, `palpaca:416` 30→85


## Reproductibilité

- `f0_ref12_pholdout_fresh` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `pholdout_fresh` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261004-02` — données : `output/moa_runs/f0_ref12_pholdout_fresh`
- `f0_monogemma_e2_pholdout_fresh` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pholdout_fresh` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261004-02` — données : `output/moa_runs/f0_monogemma_e2_pholdout_fresh`
- `n7_aa_gemma_pdev92_a` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_a`
- `n7_aa_gemma_pdev92_b` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_b`
