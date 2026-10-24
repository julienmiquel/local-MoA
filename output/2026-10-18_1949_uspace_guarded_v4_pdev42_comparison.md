# 📊 Comparaison MoA — arch:topo_adk_gemma3n_e2 vs 4 candidat(s)

**Date**: 2026-10-18 19:49

Comparaison appariée sur la suite `pdev42` contre la baseline `arch:topo_adk_gemma3n_e2` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 1.00) — arch:topo_adk_uspace_guarded : ΔQ=+6.07, ΔObjectif=+4.64 (n=42, σ=1.00) → INCONCLUSIVE (non significatif après correction de Holm); arch:topo_adk_uspace_guarded : ΔQ=+3.36, ΔObjectif=+2.63 (n=42, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_adk_uspace_guarded : ΔQ=+2.64, ΔObjectif=+2.46 (n=42, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_adk_uspace_guarded : ΔQ=+1.02, ΔObjectif=-0.30 (n=42, σ=1.00) → REJECT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 4 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `f1_adk_gemma3n_e2_pdev42` | arch:topo_adk_gemma3n_e2 | 42/42 | 83.91 | **79.34** | 75.92 | 6.00 | 5.52 | 11.73 | 159 | 251 | 1.0 | 0/0/0 |
| `uspace_guarded_v4_pdev42` | arch:topo_adk_uspace_guarded | 42/42 | 89.98 | **83.98** | 78.92 | 9.82 | 7.97 | 19.34 | 160 | 279 | 1.2 | 0/0/0 |
| `uspace_guarded_v3_pdev42` | arch:topo_adk_uspace_guarded | 42/42 | 87.26 | **81.97** | 77.40 | 8.40 | 5.54 | 19.41 | 157 | 280 | 1.2 | 0/0/0 |
| `uspace_guarded_v2_pdev42` | arch:topo_adk_uspace_guarded | 42/42 | 86.55 | **81.80** | 78.17 | 6.35 | 5.11 | 11.40 | 165 | 276 | 1.1 | 0/0/0 |
| `uspace_guarded_pdev42` | arch:topo_adk_uspace_guarded | 42/42 | 84.93 | **79.04** | 74.68 | 8.53 | 6.20 | 17.29 | 171 | 281 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `uspace_guarded_v4_pdev42` (arch:topo_adk_uspace_guarded) | 42 | +6.07 [1.88, 11.14] | +4.64 [0.44, 9.57] | 1.00 | 0.0140 | +3.82 | 0.0→0.0 | 14/25/3 | **INCONCLUSIVE (non significatif après correction de Holm)** |
| `uspace_guarded_v3_pdev42` (arch:topo_adk_uspace_guarded) | 42 | +3.36 [-0.29, 7.83] | +2.63 [-0.89, 6.74] | 1.00 | 0.0747 | +2.40 | 0.0→0.0 | 13/21/8 | **INCONCLUSIVE → agrandir la suite** |
| `uspace_guarded_v2_pdev42` (arch:topo_adk_uspace_guarded) | 42 | +2.64 [-0.31, 6.14] | +2.46 [-0.24, 5.71] | 1.00 | 0.0350 | +0.35 | 0.0→0.0 | 11/23/8 | **INCONCLUSIVE → agrandir la suite** |
| `uspace_guarded_pdev42` (arch:topo_adk_uspace_guarded) | 42 | +1.02 [-2.38, 5.12] | -0.30 [-3.64, 3.08] | 1.00 | 0.5819 | +2.53 | 0.0→0.0 | 11/24/7 | **REJECT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 23 | **`uspace_guarded_v3_pdev42`** (`arch:topo_adk_uspace_guarded`) | **84.94** | 92.56 | 6.00 s | `uspace_guarded_v2_pdev42` (84.22) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 6 | **`uspace_guarded_v4_pdev42`** (`arch:topo_adk_uspace_guarded`) | **77.96** | 80.50 | 10.05 s | `f1_adk_gemma3n_e2_pdev42` (77.29) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 12 | **`uspace_guarded_v4_pdev42`** (`arch:topo_adk_uspace_guarded`) | **86.71** | 89.67 | 14.27 s | `uspace_guarded_v3_pdev42` (80.03) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`uspace_guarded_v3_pdev42`** (`arch:topo_adk_uspace_guarded`) | **94.25** | 95.00 | 15.02 s | `uspace_guarded_v4_pdev42` (94.20) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 23 | **4.35 %** (1/23) | 0.00 % | 0.752 | **1.25** | **93.87** | **87.04** |
| **`CODE`** | 6 | **16.67 %** (1/6) | 0.10 % | 0.779 | **1.21** | **84.83** | **82.70** |
| **`RESEARCH`** | 12 | **8.33 %** (1/12) | 0.04 % | 0.744 | **1.26** | **91.42** | **89.17** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **5.00** | **95.00** | **94.25** |
| **`GLOBAL`** | 42 | **7.14 %** (3/42) | 0.01 % | 0.741 | **1.26** | **91.90** | **87.20** |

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


### arch:topo_adk_uspace_guarded — détail

ΔQ par sous-dataset : `helpful_base` +4.0 (n=7), `koala` +3.0 (n=9), `oasst` +0.7 (n=10), `selfinstruct` +6.2 (n=13), `vicuna` -0.7 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:354` | 88 → 58 | 12.4 → 34.2 | The response identifies well-known trails and follows the requested format, but it contains severe geographic hallucinations (e.g., placing Lake 22 on the Burke |
| `palpaca:366` | 45 → 40 | 1.3 → 1.4 | The candidate provided ASCII art of a cat (evidenced by the pointed ears and whiskers '> ^ <') rather than the requested dog. |
| `palpaca:432` | 45 → 40 | 2.4 → 5.1 | The response makes catastrophic unit conversion errors, stating that 55.7 million light-years equals 170 parsecs (it is ~17 megaparsecs) and 2.5 million light-y |
| `palpaca:5` | 95 → 90 | 4.1 → 6.5 | The response provides clear, standard culinary safety techniques, notably the claw grip and rocking motion. Recommending a mandoline as a safer alternative is s |
| `palpaca:442` | 92 → 88 | 5.7 → 6.3 | The response clearly and effectively outlines a step-by-step process tailored to the user's prompt. While it presents a slightly anthropomorphized/conceptual br |

Meilleurs gains : `palpaca:576` 45→95, `palpaca:461` 45→88, `palpaca:283` 30→58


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
- `uspace_guarded_v4_pdev42` : cible `arch:topo_adk_uspace_guarded` , suite `pdev42` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_v4_pdev42`
- `uspace_guarded_v3_pdev42` : cible `arch:topo_adk_uspace_guarded` , suite `pdev42` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_v3_pdev42`
- `uspace_guarded_v2_pdev42` : cible `arch:topo_adk_uspace_guarded` , suite `pdev42` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_v2_pdev42`
- `uspace_guarded_pdev42` : cible `arch:topo_adk_uspace_guarded` , suite `pdev42` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_pdev42`
