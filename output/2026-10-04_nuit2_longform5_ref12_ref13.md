# 📊 Nuit 2 — LONG_DOC 7B (ref12) vs 27B (ref13) sur longform5

**Date**: 2026-10-04

Comparaison appariée sur la suite `longform5` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_gemma3n_27b_router : ΔQ=-2.20, ΔObjectif=-4.41 (n=5, σ=1.00) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : imposé = 1.00 (--sigma) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n2_ref12_longform5` | arch:topo_unified_7b_gemma3n_e2_router | 5/5 | 47.80 | **46.34** | 5.96 | 29.22 | 31.77 | 31.85 | 923 | 1378 | 1.0 | 0/0/0 |
| `n2_ref13_longform5` | arch:topo_unified_7b_gemma3n_27b_router | 5/5 | 45.60 | **41.92** | -26.19 | 73.50 | 73.47 | 73.75 | 650 | 900 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n2_ref13_longform5` (arch:topo_unified_7b_gemma3n_27b_router) | 5 | -2.20 [-9.80, 6.40] | -4.41 [-12.15, 4.28] | 1.00 | 0.8585 | +44.28 | 0.0→0.0 | 1/2/2 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 5 | **`n2_ref12_longform5`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **46.34** | 47.80 | 29.22 s | `n2_ref13_longform5` (41.92) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`LONG_DOC`** | 5 | **100.00 %** (5/5) | 100.00 % | 0.000 | **2.00** | **50.40** | **48.52** |
| **`GLOBAL`** | 5 | **100.00 %** (5/5) | 100.00 % | 0.000 | **2.00** | **50.40** | **48.52** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_gemma3n_27b_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_gemma3n_27b_router — détail

ΔQ par sous-dataset : `long_form_5` -2.2 (n=5)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `lf5:long_04_philosophical_treatise` | 60 → 45 | 23.0 → 73.5 | The response attempts to address the prompt's themes across four sections, but each section is reduced to a single brief paragraph rather than a rigorous analyt |
| `lf5:long_01_tech_whitepaper` | 50 → 45 | 27.6 → 73.3 | The response is far too high-level and brief for an 'exhaustive, production-grade whitepaper', lacking technical depth, code, and concrete specifications. Worse |
| `lf5:long_03_software_handbook` | 32 → 30 | 31.8 → 73.5 | The response cuts off abruptly mid-script in Chapter 3, failing to provide the requested 5 deep technical chapters, observability patterns, or distributed locki |
| `lf5:long_05_macroeconomics_report` | 52 → 50 | 31.9 → 73.9 | The response cuts off mid-sentence at the end of Section 5 and fails to provide the requested exhaustive depth. Furthermore, it only mentions macroeconomic mode |

Meilleurs gains : `lf5:long_02_history_chronicle` 45→58


## Reproductibilité

- `n2_ref12_longform5` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `longform5` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_ref12_longform5`
- `n2_ref13_longform5` : cible `arch:topo_unified_7b_gemma3n_27b_router` , suite `longform5` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_ref13_longform5`
