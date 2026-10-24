# 📊 Comparaison MoA — arch:topo_adk_gemma3n_e2 vs 1 candidat(s)

**Date**: 2026-10-05 22:59

Comparaison appariée sur la suite `family_dev` contre la baseline `arch:topo_adk_gemma3n_e2` (juge `family_bench_v1`, objectif `category`, σ_noise 1.00) — arch:topo_adk_family_agent : ΔQ=+76.96, ΔObjectif=+74.34 (n=96, σ=1.00) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `f4_gemma3n_e2_family_dev` | arch:topo_adk_gemma3n_e2 | 96/96 | 23.04 | **20.09** | 18.98 | 3.38 | 4.99 | 5.46 | 67 | 137 | 1.0 | 0/0/0 |
| `f4_adk_family_agent_family_dev` | arch:topo_adk_family_agent | 96/96 | 100.00 | **94.43** | 92.86 | 6.06 | 5.92 | 7.18 | 115 | 230 | 1.2 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `f4_adk_family_agent_family_dev` (arch:topo_adk_family_agent) | 96 | +76.96 [71.25, 82.39] | +74.34 [68.65, 79.67] | 1.00 | 0.0002 | +2.67 | 0.0→0.0 | 96/0/0 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 72 | **`f4_adk_family_agent_family_dev`** (`arch:topo_adk_family_agent`) | **93.25** | 100.00 | 5.71 s | `f4_gemma3n_e2_family_dev` (8.32) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 21 | **`f4_adk_family_agent_family_dev`** (`arch:topo_adk_family_agent`) | **97.87** | 100.00 | 7.28 s | `f4_gemma3n_e2_family_dev` (63.38) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 3 | **`f4_adk_family_agent_family_dev`** (`arch:topo_adk_family_agent`) | **98.67** | 100.00 | 5.82 s | `f4_gemma3n_e2_family_dev` (-0.36) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 72 | **0.00 %** (0/72) | 0.00 % | 0.000 | **2.00** | **100.00** | **93.25** |
| **`CODE`** | 21 | **0.00 %** (0/21) | 0.00 % | 0.000 | **2.00** | **100.00** | **97.87** |
| **`RESEARCH`** | 3 | **0.00 %** (0/3) | 0.00 % | 0.000 | **2.00** | **100.00** | **98.67** |
| **`GLOBAL`** | 96 | **0.00 %** (0/96) | 0.00 % | 0.000 | **2.00** | **100.00** | **94.43** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_family_agent` | `local_llm_adk/architectures/adk_family_agent.py` | CRITICAL=0 · HIGH=0 |
| `topo_adk_gemma3n_e2` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_family_agent — détail

ΔQ par sous-dataset : `family_bench_aide_devoirs` +35.0 (n=21), `family_bench_liste_courses` +64.7 (n=24), `family_bench_optimisation_panier` +100.0 (n=12), `family_bench_priorites_taches` +100.0 (n=21), `family_bench_vacances` +100.0 (n=18)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| — | aucune régression | | |

Meilleurs gains : `fbench:panier_01` 0→100, `fbench:panier_02` 0→100, `fbench:panier_03` 0→100


## Reproductibilité

- `f4_gemma3n_e2_family_dev` : cible `arch:topo_adk_gemma3n_e2` {'variant': {'routes': {'GENERAL': {'max_tokens': 220}}}}, suite `family_dev` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261005-01` — données : `output/moa_runs/f4_gemma3n_e2_family_dev`
- `f4_adk_family_agent_family_dev` : cible `arch:topo_adk_family_agent` , suite `family_dev` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261005-01` — données : `output/moa_runs/f4_adk_family_agent_family_dev`
