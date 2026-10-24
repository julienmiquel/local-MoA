# 📊 Intégration U-Space & U-Lens (Braun et al., 2026) dans Google ADK (topo_adk_uspace_guarded) sur pdev42

**Date**: 2026-10-18 18:10

Comparaison appariée sur la suite `pdev42` contre la baseline `arch:topo_adk_gemma3n_e2` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 1.00) — arch:topo_adk_uspace_guarded : ΔQ=+2.64, ΔObjectif=+2.46 (n=42, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_adk_uspace_guarded : ΔQ=+1.02, ΔObjectif=-0.30 (n=42, σ=1.00) → REJECT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `f1_adk_gemma3n_e2_pdev42` | arch:topo_adk_gemma3n_e2 | 42/42 | 83.91 | **79.34** | 75.92 | 6.00 | 5.52 | 11.73 | 159 | 251 | 1.0 | 0/0/0 |
| `uspace_guarded_v2_pdev42` | arch:topo_adk_uspace_guarded | 42/42 | 86.55 | **81.80** | 78.17 | 6.35 | 5.11 | 11.40 | 165 | 276 | 1.1 | 0/0/0 |
| `uspace_guarded_pdev42` | arch:topo_adk_uspace_guarded | 42/42 | 84.93 | **79.04** | 74.68 | 8.53 | 6.20 | 17.29 | 171 | 281 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `uspace_guarded_v2_pdev42` (arch:topo_adk_uspace_guarded) | 42 | +2.64 [-0.31, 6.14] | +2.46 [-0.24, 5.71] | 1.00 | 0.0350 | +0.35 | 0.0→0.0 | 11/23/8 | **INCONCLUSIVE → agrandir la suite** |
| `uspace_guarded_pdev42` (arch:topo_adk_uspace_guarded) | 42 | +1.02 [-2.38, 5.12] | -0.30 [-3.64, 3.08] | 1.00 | 0.5819 | +2.53 | 0.0→0.0 | 11/24/7 | **REJECT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 23 | **`uspace_guarded_v2_pdev42`** (`arch:topo_adk_uspace_guarded`) | **84.22** | 91.30 | 5.28 s | `uspace_guarded_pdev42` (81.93) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 6 | **`f1_adk_gemma3n_e2_pdev42`** (`arch:topo_adk_gemma3n_e2`) | **77.29** | 79.00 | 5.39 s | `uspace_guarded_v2_pdev42` (76.91) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 12 | **`uspace_guarded_v2_pdev42`** (`arch:topo_adk_uspace_guarded`) | **78.81** | 81.00 | 8.61 s | `uspace_guarded_pdev42` (76.14) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`f1_adk_gemma3n_e2_pdev42`** (`arch:topo_adk_gemma3n_e2`) | **91.66** | 92.00 | 6.81 s | `uspace_guarded_v2_pdev42` (91.49) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 23 | **4.35 %** (1/23) | 0.05 % | 0.679 | **1.27** | **93.48** | **86.20** |
| **`CODE`** | 6 | **16.67 %** (1/6) | 0.93 % | 0.755 | **1.20** | **81.50** | **79.84** |
| **`RESEARCH`** | 12 | **25.00 %** (3/12) | 2.08 % | 0.878 | **1.09** | **84.33** | **82.31** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **3.00** | **92.00** | **91.66** |
| **`GLOBAL`** | 42 | **11.90 %** (5/42) | 0.38 % | 0.780 | **1.17** | **89.12** | **84.31** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_gemma3n_e2` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_adk_uspace_guarded` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_uspace_guarded — détail

ΔQ par sous-dataset : `helpful_base` -1.0 (n=7), `koala` +3.0 (n=9), `oasst` +4.5 (n=10), `selfinstruct` +3.9 (n=13), `vicuna` -1.7 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:25` | 42 → 25 | 5.2 → 5.4 | The response suffers from severe factual inaccuracies and outright hallucinations. It invents nonexistent taxa (e.g., 'Erasinotherium', 'Puma condor', 'Prionail |
| `palpaca:354` | 88 → 75 | 12.4 → 11.5 | The response provides a good selection of famous trails with helpful descriptions and statistics. However, it contains notable factual errors regarding location |
| `palpaca:474` | 92 → 88 | 3.2 → 4.2 | The candidate effectively analyzes the text's linguistic elements and maps them to the provided tone options. While labeling the tone as 'Concerned' is slightly |
| `palpaca:141` | 95 → 92 | 5.4 → 3.8 | The response provides a clear, scientifically accurate explanation of why macronutrients yield ATP while micronutrients do not. It directly addresses the prompt |
| `palpaca:259` | 98 → 95 | 4.6 → 4.0 | The response is accurate, concise, and directly answers the question by explaining Wien's Displacement Law both conceptually and mathematically. |

Meilleurs gains : `palpaca:461` 45→85, `palpaca:576` 45→75, `palpaca:283` 30→58


### arch:topo_adk_uspace_guarded — détail

ΔQ par sous-dataset : `helpful_base` +3.3 (n=7), `koala` +2.3 (n=9), `oasst` -3.7 (n=10), `selfinstruct` +2.9 (n=13), `vicuna` -0.7 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:354` | 88 → 60 | 12.4 → 12.2 | While the format and trail selections are good, the response contains severe geographic hallucinations: Hurricane Hill is in Olympic National Park (not Mount Ra |
| `palpaca:432` | 45 → 25 | 2.4 → 25.0 | The response contains massive factual errors: M87* is approximately 53.5 million light-years away (not 537 trillion), and Andromeda is about 2.5 million light-y |
| `palpaca:617` | 75 → 58 | 8.0 → 34.7 | The candidate eventually arrives at the correct formula (7n - 3), but bizarrely hallucinates that the prompt requested 'n² + 3', leading to a messy, self-contra |
| `palpaca:259` | 98 → 88 | 4.6 → 8.2 | The explanation clearly and accurately details Wien's displacement law and the inverse relationship between temperature and peak wavelength. However, it slightl |
| `palpaca:314` | 95 → 88 | 3.9 → 6.4 | The response clearly and accurately identifies which grades (ferritic/martensitic) are magnetic and explains how cold working induces magnetism in austenitic gr |

Meilleurs gains : `palpaca:576` 45→98, `palpaca:283` 30→62, `palpaca:25` 42→55


## Reproductibilité

- `f1_adk_gemma3n_e2_pdev42` : cible `arch:topo_adk_gemma3n_e2` , suite `pdev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-06` — données : `output/moa_runs/f1_adk_gemma3n_e2_pdev42`
- `uspace_guarded_v2_pdev42` : cible `arch:topo_adk_uspace_guarded` , suite `pdev42` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_v2_pdev42`
- `uspace_guarded_pdev42` : cible `arch:topo_adk_uspace_guarded` , suite `pdev42` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_pdev42`
