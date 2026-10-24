# 📊 Comparaison MoA — arch:topo_adk_gemma3n_e2 vs 1 candidat(s)

**Date**: 2026-10-18 19:58

Comparaison appariée sur la suite `pdev42` contre la baseline `arch:topo_adk_gemma3n_e2` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 1.00) — arch:topo_adk_uspace_guarded : ΔQ=+6.07, ΔObjectif=+4.64 (n=42, σ=1.00) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `f1_adk_gemma3n_e2_pdev42` | arch:topo_adk_gemma3n_e2 | 42/42 | 83.91 | **79.34** | 75.92 | 6.00 | 5.52 | 11.73 | 159 | 251 | 1.0 | 0/0/0 |
| `uspace_guarded_v4_pdev42` | arch:topo_adk_uspace_guarded | 42/42 | 89.98 | **83.98** | 78.92 | 9.82 | 7.97 | 19.34 | 160 | 279 | 1.2 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `uspace_guarded_v4_pdev42` (arch:topo_adk_uspace_guarded) | 42 | +6.07 [1.88, 11.14] | +4.64 [0.44, 9.57] | 1.00 | 0.0140 | +3.82 | 0.0→0.0 | 14/25/3 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 23 | **`uspace_guarded_v4_pdev42`** (`arch:topo_adk_uspace_guarded`) | **83.69** | 92.39 | 7.18 s | `f1_adk_gemma3n_e2_pdev42` (81.65) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 6 | **`uspace_guarded_v4_pdev42`** (`arch:topo_adk_uspace_guarded`) | **77.96** | 80.50 | 10.05 s | `f1_adk_gemma3n_e2_pdev42` (77.29) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 12 | **`uspace_guarded_v4_pdev42`** (`arch:topo_adk_uspace_guarded`) | **86.71** | 89.67 | 14.27 s | `f1_adk_gemma3n_e2_pdev42` (74.92) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`uspace_guarded_v4_pdev42`** (`arch:topo_adk_uspace_guarded`) | **94.20** | 95.00 | 15.91 s | `f1_adk_gemma3n_e2_pdev42` (91.66) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 23 | **4.35 %** (1/23) | 0.57 % | 0.550 | **1.29** | **92.74** | **85.24** |
| **`CODE`** | 6 | **16.67 %** (1/6) | 5.56 % | 0.632 | **1.23** | **84.83** | **82.69** |
| **`RESEARCH`** | 12 | **8.33 %** (1/12) | 2.08 % | 0.522 | **1.31** | **89.67** | **86.95** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **2.00** | **95.00** | **94.20** |
| **`GLOBAL`** | 42 | **7.14 %** (3/42) | 1.59 % | 0.508 | **1.33** | **90.79** | **85.58** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_gemma3n_e2` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_adk_uspace_guarded` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_uspace_guarded — détail

ΔQ par sous-dataset : `helpful_base` +8.0 (n=7), `koala` +3.0 (n=9), `oasst` +9.1 (n=10), `selfinstruct` +6.2 (n=13), `vicuna` +0.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:354` | 88 → 62 | 12.4 → 20.6 | While the response provides a well-structured list of popular trails, it contains significant factual hallucinations: Spray Falls is in Mount Rainier National P |
| `palpaca:207` | 100 → 95 | 1.4 → 3.2 | The response accurately identifies Luiz Inácio Lula da Silva and provides relevant contextual details about his inauguration and election victory. |
| `palpaca:314` | 95 → 92 | 3.9 → 12.2 | The response clearly and accurately answers the prompt by addressing both specific grades (ferritic, martensitic, austenitic) and conditions (cold working). The |

Meilleurs gains : `palpaca:432` 45→95, `palpaca:576` 45→95, `palpaca:25` 42→90


## Reproductibilité

- `f1_adk_gemma3n_e2_pdev42` : cible `arch:topo_adk_gemma3n_e2` , suite `pdev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-06` — données : `output/moa_runs/f1_adk_gemma3n_e2_pdev42`
- `uspace_guarded_v4_pdev42` : cible `arch:topo_adk_uspace_guarded` , suite `pdev42` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_v4_pdev42`
