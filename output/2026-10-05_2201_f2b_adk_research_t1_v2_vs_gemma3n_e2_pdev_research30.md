# 📊 Comparaison MoA — arch:topo_unified_7b_e2_router vs 1 candidat(s)

**Date**: 2026-10-05 22:01

Comparaison appariée sur la suite `pdev_all` contre la baseline `arch:topo_unified_7b_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 1.89) — arch:topo_adk_research_t1 : ΔQ=+1.50, ΔObjectif=+1.28 (n=30, σ=1.89) → INCONCLUSIVE → agrandir la suite.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 13.0·√(2/π)/√30 + biais 0.00) = 1.89 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

> [!WARNING]
> Suite différente pour f2b_adk_research_t1_v2_pdev_research30 (pids:work/slices/dev_research.ids ≠ pdev_all) : seules les paires communes comptent.

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n7_monogemma_e2_pdevall` ↔ `n7_aa_gemma_pdev92_a` | 92 | -1.22 | -0.71 | -0.77 | 12.15 | 11.36 | 2.01 | 0.00 |
| `n7_monogemma_e2_pdevall` ↔ `n7_aa_gemma_pdev92_b` | 92 | -1.76 | -1.23 | -0.64 | 12.02 | 11.65 | 2.27 | 0.00 |
| `n7_aa_gemma_pdev92_a` ↔ `n7_aa_gemma_pdev92_b` | 92 | -0.54 | -0.52 | +0.13 | 14.63 | 14.16 | 1.74 | 0.00 |

**Poolé** : s_AA objectif = 12.99, qualité = 12.46, latence = 2.02 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.60 | 1.08 | 1.00 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n7_monogemma_e2_pdevall` | arch:topo_unified_7b_e2_router | 565/565 | 79.45 | **73.90** | 70.80 | 6.47 | 4.88 | 15.21 | 174 | 271 | 1.0 | 0/0/0 |
| `f2b_adk_research_t1_v2_pdev_research30` | arch:topo_adk_research_t1 | 30/30 | 75.33 | **72.12** | 63.55 | 8.88 | 7.49 | 16.40 | 234 | 377 | 1.3 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `f2b_adk_research_t1_v2_pdev_research30` (arch:topo_adk_research_t1) | 30 | +1.50 [-4.37, 8.33] | +1.28 [-4.51, 8.07] | 1.89 | 0.3547 | +1.43 | 0.0→0.0 | 8/12/10 | **INCONCLUSIVE → agrandir la suite** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 4 | **`f2b_adk_research_t1_v2_pdev_research30`** (`arch:topo_adk_research_t1`) | **80.64** | 89.00 | 6.14 s | `n7_monogemma_e2_pdevall` (72.64) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 1 | **`f2b_adk_research_t1_v2_pdev_research30`** (`arch:topo_adk_research_t1`) | **87.99** | 100.00 | 34.66 s | `n7_monogemma_e2_pdevall` (76.65) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 131 | **`n7_monogemma_e2_pdevall`** (`arch:topo_unified_7b_e2_router`) | **75.95** | 77.86 | 7.32 s | `f2b_adk_research_t1_v2_pdev_research30` (69.22) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`f2b_adk_research_t1_v2_pdev_research30`** (`arch:topo_adk_research_t1`) | **91.69** | 92.00 | 6.24 s | `n7_monogemma_e2_pdevall` (73.38) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 4 | **0.00 %** (0/4) | 0.00 % | 0.000 | **2.00** | **93.25** | **84.67** |
| **`CODE`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **2.00** | **100.00** | **87.99** |
| **`RESEARCH`** | 24 | **29.17 %** (7/24) | 14.06 % | 0.644 | **1.22** | **76.08** | **74.22** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **2.00** | **92.00** | **91.69** |
| **`GLOBAL`** | 30 | **23.33 %** (7/30) | 11.11 % | 0.550 | **1.29** | **79.70** | **76.65** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_research_t1` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_research_t1 — détail

ΔQ par sous-dataset : `helpful_base` +6.7 (n=7), `koala` -0.1 (n=23)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:194` | 95 → 72 | 9.9 → 14.2 | The qualitative overview of the Finite Volume Method is clear and covers the essential principles and trade-offs well. However, the provided mathematical formul |
| `palpaca:236` | 90 → 68 | 9.8 → 9.7 | While the broad themes (infrastructure investments, liberalization, and PPPs) are accurate, the response hallucinates specific entities like 'UNASEL' and 'CALCA |
| `palpaca:25` | 45 → 25 | 4.6 → 9.4 | The response is riddled with severe factual errors: it includes non-felines (Tasmanian tiger, fossa, cave hyena), claims extant species are extinct (Eurasian ly |
| `palpaca:234` | 85 → 68 | 2.6 → 1.9 | The response condenses the text rather than truly simplifying the vocabulary and syntax for easier reading. Additionally, it introduces a factual error by sugge |
| `palpaca:138` | 85 → 74 | 16.9 → 16.4 | The interview fulfills all thematic requirements with elevated vocabulary and insightful dialogue, but the response abruptly cuts off mid-sentence at the very e |

Meilleurs gains : `palpaca:248` 35→100, `palpaca:60` 45→85, `palpaca:137` 72→95


## Reproductibilité

- `n7_monogemma_e2_pdevall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_monogemma_e2_pdevall`
- `f2b_adk_research_t1_v2_pdev_research30` : cible `arch:topo_adk_research_t1` , suite `pids:work/slices/dev_research.ids` (seed 42, limit 30), git `3c5c6cd`, hypothèse `H-20261004-08` — données : `output/moa_runs/f2b_adk_research_t1_v2_pdev_research30`
- `n7_aa_gemma_pdev92_a` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_a`
- `n7_aa_gemma_pdev92_b` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_b`
