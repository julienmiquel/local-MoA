# 📊 Comparaison MoA — arch:topo_adk_gemma3n_e2 vs 1 candidat(s)

**Date**: 2026-10-05 23:09

Comparaison appariée sur la suite `family_holdout` contre la baseline `arch:topo_adk_gemma3n_e2` (juge `family_bench_v1`, objectif `category`, σ_noise 1.00) — arch:topo_adk_family_agent : ΔQ=+76.78, ΔObjectif=+74.02 (n=64, σ=1.00) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `f8_gemma3n_e2_family_holdout` | arch:topo_adk_gemma3n_e2 | 64/64 | 23.23 | **20.37** | 19.30 | 3.22 | 4.81 | 4.90 | 68 | 139 | 1.0 | 0/0/0 |
| `f8_adk_family_agent_family_holdout` | arch:topo_adk_family_agent | 64/64 | 100.00 | **94.39** | 92.82 | 6.10 | 5.94 | 7.16 | 115 | 233 | 1.2 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `f8_adk_family_agent_family_holdout` (arch:topo_adk_family_agent) | 64 | +76.78 [70.19, 83.28] | +74.02 [67.35, 80.56] | 1.00 | 0.0002 | +2.88 | 0.0→0.0 | 64/0/0 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 48 | **`f8_adk_family_agent_family_holdout`** (`arch:topo_adk_family_agent`) | **93.20** | 100.00 | 5.77 s | `f8_gemma3n_e2_family_holdout` (8.67) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 14 | **`f8_adk_family_agent_family_holdout`** (`arch:topo_adk_family_agent`) | **97.87** | 100.00 | 7.29 s | `f8_gemma3n_e2_family_holdout` (63.46) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 2 | **`f8_adk_family_agent_family_holdout`** (`arch:topo_adk_family_agent`) | **98.66** | 100.00 | 5.69 s | `f8_gemma3n_e2_family_holdout` (-0.46) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 48 | **0.00 %** (0/48) | 0.00 % | 0.000 | **2.00** | **100.00** | **93.20** |
| **`CODE`** | 14 | **0.00 %** (0/14) | 0.00 % | 0.000 | **2.00** | **100.00** | **97.87** |
| **`RESEARCH`** | 2 | **0.00 %** (0/2) | 0.00 % | 0.000 | **2.00** | **100.00** | **98.66** |
| **`GLOBAL`** | 64 | **0.00 %** (0/64) | 0.00 % | 0.000 | **2.00** | **100.00** | **94.39** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_family_agent` | `local_llm_adk/architectures/adk_family_agent.py` | CRITICAL=0 · HIGH=0 |
| `topo_adk_gemma3n_e2` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_family_agent — détail

ΔQ par sous-dataset : `family_bench_aide_devoirs` +35.0 (n=14), `family_bench_liste_courses` +64.0 (n=16), `family_bench_optimisation_panier` +100.0 (n=8), `family_bench_priorites_taches` +100.0 (n=14), `family_bench_vacances` +100.0 (n=12)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| — | aucune régression | | |

Meilleurs gains : `fbench:panier_13` 0→100, `fbench:panier_14` 0→100, `fbench:panier_15` 0→100


## Reproductibilité

- `f8_gemma3n_e2_family_holdout` : cible `arch:topo_adk_gemma3n_e2` {'variant': {'routes': {'GENERAL': {'max_tokens': 220}}}}, suite `family_holdout` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261005-01` — données : `output/moa_runs/f8_gemma3n_e2_family_holdout`
- `f8_adk_family_agent_family_holdout` : cible `arch:topo_adk_family_agent` , suite `family_holdout` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261005-01` — données : `output/moa_runs/f8_adk_family_agent_family_holdout`
