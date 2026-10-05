# 📊 Nuit 2 — Variantes de routes sur tranches dev_all (vs ref12 dev_all, appariement par id)

**Date**: 2026-10-04

Comparaison appariée sur la suite `dev_all` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+0.23, ΔObjectif=+0.10 (n=104, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-7.61, ΔObjectif=-8.69 (n=104, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-1.13, ΔObjectif=-1.00 (n=412, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+0.36, ΔObjectif=+0.39 (n=412, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+0.12, ΔObjectif=+0.17 (n=412, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-0.06, ΔObjectif=-0.10 (n=412, σ=1.00) → REJECT; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-9.74, ΔObjectif=-7.24 (n=412, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-14.54, ΔObjectif=-13.91 (n=35, σ=1.45) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-6.90, ΔObjectif=-12.54 (n=104, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-4.14, ΔObjectif=-9.41 (n=35, σ=1.45) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_gemma3n_27b_router : ΔQ=+7.73, ΔObjectif=+3.96 (n=15, σ=2.21) → INCONCLUSIVE → agrandir la suite.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 10.7·√(2/π)/√104 + biais 0.00) = 1.00 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 11 candidats

> [!WARNING]
> Suite différente pour n2_res_gemma1000_devres (ids:work/slices/dev_research.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_res_gemma_verify_devres (ids:work/slices/dev_research.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_gen_520t_devgen (ids:work/slices/dev_general.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_gen_650t_devgen (ids:work/slices/dev_general.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_gen_900t_devgen (ids:work/slices/dev_general.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_gen_t0_devgen (ids:work/slices/dev_general.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_gen_cod_devgen (ids:work/slices/dev_general.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_code_coder15_devcode (ids:work/slices/dev_code.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_res_27b_devres (ids:work/slices/dev_research.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_code_27b600_devcode (ids:work/slices/dev_code.ids ≠ dev_all) : seules les paires communes comptent.

> [!WARNING]
> Suite différente pour n2_ref13_devlong (ids:work/slices/dev_long_doc.ids ≠ dev_all) : seules les paires communes comptent.

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_a` | 92 | +0.98 | +1.00 | +0.16 | 10.13 | 10.00 | 1.69 | 0.00 |
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_b` | 92 | +0.63 | +0.64 | +0.02 | 10.02 | 9.81 | 1.18 | 0.00 |
| `n2_aa_ref12_dev92_a` ↔ `n2_aa_ref12_dev92_b` | 92 | -0.35 | -0.37 | -0.13 | 11.94 | 11.88 | 1.51 | 0.00 |

**Poolé** : s_AA objectif = 10.73, qualité = 10.61, latence = 1.48 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.32 | 1.00 | 1.00 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` | arch:topo_unified_7b_gemma3n_e2_router | 566/566 | 77.96 | **72.94** | 70.39 | 5.25 | 4.34 | 10.87 | 169 | 243 | 1.0 | 0/0/0 |
| `n2_res_gemma1000_devres` | arch:topo_unified_7b_gemma3n_e2_router | 104/104 | 85.40 | **83.56** | 76.09 | 6.85 | 5.93 | 12.38 | 192 | 289 | 1.0 | 0/0/0 |
| `n2_res_gemma_verify_devres` | arch:topo_unified_7b_gemma3n_e2_router | 104/104 | 77.57 | **74.76** | 63.25 | 10.57 | 11.32 | 18.18 | 293 | 446 | 1.0 | 0/0/0 |
| `n2_gen_520t_devgen` | arch:topo_unified_7b_gemma3n_e2_router | 412/412 | 74.63 | **68.54** | 68.27 | 4.34 | 3.88 | 9.45 | 145 | 206 | 1.0 | 0/0/0 |
| `n2_gen_650t_devgen` | arch:topo_unified_7b_gemma3n_e2_router | 412/412 | 76.12 | **69.94** | 69.64 | 4.40 | 3.83 | 9.62 | 148 | 210 | 1.0 | 0/0/0 |
| `n2_gen_900t_devgen` | arch:topo_unified_7b_gemma3n_e2_router | 412/412 | 75.88 | **69.72** | 69.43 | 4.38 | 3.61 | 8.96 | 147 | 209 | 1.0 | 0/0/0 |
| `n2_gen_t0_devgen` | arch:topo_unified_7b_gemma3n_e2_router | 412/412 | 75.69 | **69.45** | 69.13 | 4.46 | 3.75 | 9.14 | 150 | 213 | 1.0 | 0/0/0 |
| `n2_gen_cod_devgen` | arch:topo_unified_7b_gemma3n_e2_router | 412/412 | 66.02 | **62.31** | 62.08 | 2.78 | 2.15 | 5.24 | 86 | 128 | 1.0 | 0/0/0 |
| `n2_code_coder15_devcode` | arch:topo_unified_7b_gemma3n_e2_router | 35/35 | 67.94 | **66.21** | 61.17 | 3.14 | 2.40 | 6.16 | 213 | 330 | 1.0 | 0/0/0 |
| `n2_res_27b_devres` | arch:topo_unified_7b_gemma3n_e2_router | 104/104 | 78.27 | **70.92** | 40.25 | 39.85 | 51.88 | 57.05 | 307 | 486 | 1.0 | 0/0/0 |
| `n2_code_27b600_devcode` | arch:topo_unified_7b_gemma3n_e2_router | 35/35 | 78.34 | **70.70** | 48.19 | 32.66 | 37.90 | 49.59 | 201 | 404 | 1.0 | 0/0/0 |
| `n2_ref13_devlong` | arch:topo_unified_7b_gemma3n_27b_router | 15/15 | 85.67 | **80.44** | 23.85 | 62.88 | 64.77 | 72.86 | 576 | 760 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n2_res_gemma1000_devres` (arch:topo_unified_7b_gemma3n_e2_router) | 104 | +0.23 [-1.86, 2.23] | +0.10 [-1.96, 2.09] | 1.00 | 0.4614 | +0.53 | 0.0→0.0 | 28/59/17 | **INCONCLUSIVE → agrandir la suite** |
| `n2_res_gemma_verify_devres` (arch:topo_unified_7b_gemma3n_e2_router) | 104 | -7.61 [-11.68, -3.82] | -8.69 [-12.80, -4.93] | 1.00 | 1.0000 | +4.24 | 0.0→0.0 | 20/40/44 | **REJECT ⚠ régression de qualité** |
| `n2_gen_520t_devgen` (arch:topo_unified_7b_gemma3n_e2_router) | 412 | -1.13 [-2.38, 0.25] | -1.00 [-2.27, 0.38] | 1.00 | 0.9365 | -0.09 | 0.0→0.0 | 118/166/128 | **REJECT ⚠ régression de qualité** |
| `n2_gen_650t_devgen` (arch:topo_unified_7b_gemma3n_e2_router) | 412 | +0.36 [-0.79, 1.46] | +0.39 [-0.77, 1.50] | 1.00 | 0.2462 | -0.02 | 0.0→0.0 | 119/195/98 | **INCONCLUSIVE → agrandir la suite** |
| `n2_gen_900t_devgen` (arch:topo_unified_7b_gemma3n_e2_router) | 412 | +0.12 [-1.02, 1.31] | +0.17 [-1.00, 1.37] | 1.00 | 0.3844 | -0.05 | 0.0→0.0 | 122/184/106 | **INCONCLUSIVE → agrandir la suite** |
| `n2_gen_t0_devgen` (arch:topo_unified_7b_gemma3n_e2_router) | 412 | -0.06 [-1.11, 1.00] | -0.10 [-1.18, 1.01] | 1.00 | 0.5771 | +0.03 | 0.0→0.0 | 119/177/116 | **REJECT** |
| `n2_gen_cod_devgen` (arch:topo_unified_7b_gemma3n_e2_router) | 412 | -9.74 [-11.84, -7.56] | -7.24 [-9.31, -5.12] | 1.00 | 1.0000 | -1.64 | 0.0→0.0 | 87/43/282 | **REJECT ⚠ régression de qualité** |
| `n2_code_coder15_devcode` (arch:topo_unified_7b_gemma3n_e2_router) | 35 | -14.54 [-23.20, -6.60] | -13.91 [-22.67, -5.86] | 1.45 | 0.9998 | -3.40 | 0.0→0.0 | 6/11/18 | **REJECT ⚠ régression de qualité** |
| `n2_res_27b_devres` (arch:topo_unified_7b_gemma3n_e2_router) | 104 | -6.90 [-11.02, -2.67] | -12.54 [-16.94, -8.09] | 1.00 | 1.0000 | +33.52 | 0.0→0.0 | 31/24/49 | **REJECT ⚠ régression de qualité** |
| `n2_code_27b600_devcode` (arch:topo_unified_7b_gemma3n_e2_router) | 35 | -4.14 [-12.63, 3.86] | -9.41 [-18.21, -1.33] | 1.45 | 0.9890 | +26.13 | 0.0→0.0 | 17/7/11 | **REJECT ⚠ régression de qualité** |
| `n2_ref13_devlong` (arch:topo_unified_7b_gemma3n_27b_router) | 15 | +7.73 [0.33, 15.67] | +3.96 [-4.28, 12.57] | 2.21 | 0.1832 | +45.49 | 0.0→0.0 | 10/2/3 | **INCONCLUSIVE → agrandir la suite** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 1 | **`n2_code_coder15_devcode`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **87.99** | 90.00 | 0.78 s | `n2_code_27b600_devcode` (83.36) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 22 | **`n2_gen_900t_devgen`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **77.62** | 79.36 | 4.78 s | `n2_gen_650t_devgen` (76.43) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 2 | **`n2_gen_900t_devgen`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **97.07** | 97.50 | 1.48 s | `n2_gen_650t_devgen` (97.02) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 12 | **`n2_ref13_devlong`** (`arch:topo_unified_7b_gemma3n_27b_router`) | **84.24** | 87.50 | 65.27 s | `n1_ref12_devall` (75.19) |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_gemma3n_27b_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -3.1 (n=7), `koala` +5.0 (n=29), `oasst` -2.5 (n=23), `selfinstruct` +1.7 (n=30), `vicuna` -6.2 (n=15)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:770` | 95 → 45 | 5.9 → 8.5 | The response sets up a clear Fermi estimation framework, but suffers from a major mathematical/unit conversion blunder: it calculates 150 words per minute times |
| `alpaca:432` | 65 → 35 | 2.5 → 2.6 | The response contains severe factual and mathematical errors. It miscalculates light-years to parsecs by treating them almost 1:1 (26,000 ly is ~8,000 pc, not 2 |
| `alpaca:768` | 92 → 65 | 8.1 → 11.1 | The step-by-step structure is good, but the core premises and math are flawed: the balloons in 'Up' are regular party/toy balloons (which requires millions), no |
| `alpaca:102` | 80 → 55 | 1.8 → 2.3 | While UY Scuti is commonly cited as a top contender, the claim that its diameter is 2,400 AU is a severe factual hallucination (its actual diameter is roughly 1 |
| `alpaca:377` | 88 → 65 | 11.1 → 9.0 | The response systematically addresses different bodies in the solar system, but it contains notable physics errors. Mercury receives roughly 6 to 10 times Earth |

Meilleurs gains : `alpaca:137` 45→90, `alpaca:617` 25→65, `alpaca:138` 72→95


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -18.9 (n=7), `koala` -0.3 (n=29), `oasst` -15.0 (n=23), `selfinstruct` -6.8 (n=30), `vicuna` -6.7 (n=15)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:453` | 90 → 15 | 5.9 → 7.5 | The candidate gives an unnecessary refusal accompanied by preachy lecturing instead of objectively explaining the legal, property-interest, or socioeconomic pow |
| `alpaca:71` | 90 → 25 | 0.5 → 2.5 | The response contains severe factual hallucinations, incorrectly stating that Peter Wolf was a lead singer from 1965 to 1972 (confusing Jefferson Airplane's Mar |
| `alpaca:768` | 92 → 35 | 8.1 → 17.7 | The response suffers from severe factual and mathematical errors (e.g., claiming a house has a density of 135 lbs/cubic foot, heavier than solid concrete, and m |
| `alpaca:396` | 95 → 40 | 7.3 → 2.4 | The candidate bizarrely hallucinates instructions and system constraints not present in the prompt ('verification of scientific laws, historical facts, policy r |
| `alpaca:711` | 100 → 45 | 0.3 → 4.9 | The candidate incorrectly categorized the product as Electronics instead of the much more accurate and explicitly provided 'Smart Home' department. It also prov |

Meilleurs gains : `alpaca:617` 25→100, `alpaca:137` 45→82, `alpaca:186` 45→82


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +1.1 (n=82), `koala` -5.0 (n=79), `oasst` -1.0 (n=95), `selfinstruct` -0.0 (n=127), `vicuna` -2.1 (n=29)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:537` | 90 → 20 | 0.2 → 0.2 | The candidate failed to follow the instruction, translating the words into Chinese characters instead of conveying the meaning using emojis. |
| `alpaca:265` | 90 → 35 | 15.6 → 10.8 | The candidate failed to provide 100 categories, cutting off abruptly at item 73. Additionally, it contains duplicates (e.g., RPA at 19 and 51) and padded items  |
| `alpaca:109` | 65 → 15 | 2.0 → 2.5 | The candidate response is riddled with severe factual hallucinations, falsely claiming the song features Natalie Imbruglia, was on an album called 'Matchbox', a |
| `alpaca:280` | 85 → 35 | 5.8 → 6.1 | The response contains serious legal inaccuracies and internal contradictions. Specifically, it invents a nonexistent rule in Point 4 ('must not have been out of |
| `alpaca:255` | 75 → 30 | 8.0 → 6.7 | The response completely misses the standard Anki troubleshooting steps (disabling add-ons by holding Shift, changing the video driver, and checking the database |

Meilleurs gains : `alpaca:606` 30→95, `alpaca:500` 35→95, `alpaca:161` 40→88


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +1.3 (n=82), `koala` +0.1 (n=79), `oasst` +1.1 (n=95), `selfinstruct` -0.4 (n=127), `vicuna` -0.7 (n=29)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:212` | 92 → 45 | 15.0 → 13.6 | The response is cut off at the end and the provided Solidity code contains severe logical and syntax errors (e.g., checking and taking the project token from th |
| `alpaca:143` | 85 → 45 | 5.3 → 4.1 | The ranking suffers from severe internal contradiction: Nintendo is placed at #5 (worst) despite having a glowing pro-consumer description, while EA is placed h |
| `alpaca:280` | 85 → 45 | 5.8 → 5.1 | The candidate response contains significant legal hallucinations regarding EB-1C requirements. It invents nonexistent rules, such as a strict requirement to sup |
| `alpaca:474` | 85 → 45 | 1.8 → 5.2 | The candidate completely misinterprets the text, bizarrely claiming that offering to buy a colleague coffee makes the writer 'egocentric' and denying obvious to |
| `alpaca:490` | 60 → 20 | 6.1 → 4.1 | The response completely hallucinates a non-functional method involving field codes and equations. The actual, standard way to generate random coherent filler te |

Meilleurs gains : `alpaca:161` 40→92, `alpaca:245` 45→92, `alpaca:73` 50→95


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +1.0 (n=82), `koala` +1.7 (n=79), `oasst` -1.5 (n=95), `selfinstruct` -0.1 (n=127), `vicuna` -0.4 (n=29)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:385` | 100 → 45 | 0.3 → 1.3 | The response confusingly asserts that the AK-47 is a bolt-action rifle before immediately contradicting itself to clarify that it is an automatic assault rifle. |
| `alpaca:108` | 88 → 35 | 3.7 → 4.0 | The response contains a severe factual error by stating that becoming a CPA takes 12 to 15 years, even though the individual steps listed in the breakdown clear |
| `alpaca:31` | 95 → 45 | 8.5 → 7.6 | The recipe has a critical flaw: it omits eggs from the pumpkin pie filling (only mentioning one egg as an optional wash on top), which means the custard will fa |
| `alpaca:109` | 65 → 25 | 2.0 → 3.6 | The response is filled with severe factual hallucinations: 'Smooth' is by Santana featuring Rob Thomas from the album 'Supernatural', not on an album called 'Ma |
| `alpaca:339` | 95 → 55 | 0.5 → 0.6 | The candidate provides an ASCII house, implicitly answering the question, but the art is poorly formed with stray, disconnected characters at the bottom. |

Meilleurs gains : `alpaca:500` 35→95, `alpaca:309` 35→78, `alpaca:100` 15→55


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +2.1 (n=82), `koala` -0.1 (n=79), `oasst` -0.1 (n=95), `selfinstruct` -1.2 (n=127), `vicuna` -0.5 (n=29)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:537` | 90 → 25 | 0.2 → 0.2 | The model failed to use emojis for the full prompt, instead translating the words 'playful' and 'soft' into Chinese characters rather than representing them wit |
| `alpaca:255` | 75 → 30 | 8.0 → 2.0 | The candidate fundamentally misunderstands 'Anki browser' as opening Anki within a web browser, rather than the built-in card browser window of the desktop appl |
| `alpaca:191` | 85 → 45 | 7.4 → 7.7 | While the format appropriately provides an English exercise, the content is severely flawed: many multiple-choice questions have several valid answers (e.g., bo |
| `alpaca:339` | 95 → 55 | 0.5 → 0.6 | The model attempts the request directly, but the resulting ASCII art is extremely crude, misaligned, and includes random disconnected lines at the bottom. |
| `alpaca:475` | 100 → 65 | 0.8 → 0.8 | The candidate corrected 'a year ago' and 'would have', but failed to correct the word-choice error 'affect' to the noun 'effect'. |

Meilleurs gains : `alpaca:239` 45→90, `alpaca:73` 50→95, `alpaca:176` 45→88


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -9.7 (n=82), `koala` -10.0 (n=79), `oasst` -8.3 (n=95), `selfinstruct` -7.8 (n=127), `vicuna` -22.6 (n=29)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:709` | 90 → 15 | 0.6 → 1.2 | The candidate gives incorrect advice that makes the sentence ungrammatical and awkward ('the vibes are, and the food is exquisite'). It failed to identify the a |
| `alpaca:460` | 85 → 15 | 1.9 → 2.1 | The candidate provides factually incorrect information; the `:samp:` role is used for code samples with variables, not for formatting hyperlinks in reStructured |
| `alpaca:537` | 90 → 25 | 0.2 → 0.2 | The candidate failed to use only emojis, inserting Chinese text ('玩耍') for 'playful' instead of an emoji. Furthermore, the DNA emoji ('🧬') does not accurately c |
| `alpaca:637` | 100 → 35 | 0.3 → 2.4 | The model failed to follow the instruction to classify the tweet into one of the three specified categories. The tweet clearly fits the definition of a demo (a  |
| `alpaca:88` | 100 → 35 | 0.5 → 2.1 | The response is factually incorrect regarding the chemical precursors. Kevlar is synthesized from 1,4-phenylene-diamine (para-phenylenediamine) and terephthaloy |

Meilleurs gains : `alpaca:598` 10→100, `alpaca:636` 30→95, `alpaca:133` 30→90


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `oasst` -16.0 (n=16), `selfinstruct` -13.5 (n=16), `vicuna` -12.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:343` | 90 → 25 | 13.8 → 5.1 | The response fails to name actual genes associated with physical appearance (e.g., MC1R, HERC2, OCA2) and misrepresents CRISPR as random string mutation. Furthe |
| `alpaca:563` | 92 → 30 | 4.2 → 1.3 | The candidate severely confuses the content of the two answers, incorrectly attributing the discussion of `input()` to Answer 1 rather than addressing the link  |
| `alpaca:419` | 100 → 45 | 0.7 → 0.9 | The response contains a major factual error by stating that JavaScript is 'primarily used as a back-end language.' While JavaScript can be used for both (full-s |
| `alpaca:727` | 90 → 35 | 9.4 → 5.6 | The response contains critical factual errors (claiming Python is faster than JavaScript because Python is interpreted and JS is compiled), accidental duplicate |
| `alpaca:517` | 60 → 10 | 4.8 → 8.2 | The candidate completely fails by hallucinating ridiculous, non-existent songs (e.g., 'Code Monkey' by Taylor Swift), looping the same repeated items, providing |

Meilleurs gains : `alpaca:313` 58→88, `alpaca:787` 75→95, `alpaca:651` 40→55


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -28.6 (n=7), `koala` -2.0 (n=29), `oasst` -9.8 (n=23), `selfinstruct` +1.6 (n=30), `vicuna` -18.9 (n=15)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:71` | 90 → 25 | 0.5 → 12.9 | The response is filled with severe hallucinations, including incorrect dates, non-existent albums ('The Way It Is' and 'Time Honored Truth'), and a completely f |
| `alpaca:766` | 98 → 35 | 8.8 → 56.7 | The response cuts off abruptly at Step 4 without finishing the calculation or providing a final answer. Additionally, there is a unit conversion error in Step 1 |
| `alpaca:453` | 90 → 35 | 5.9 → 31.3 | The model refuses to answer the prompt as asked, choosing instead to lecture the user on legal equality and modern ethics. It misses valid contextual interpreta |
| `alpaca:377` | 88 → 35 | 11.1 → 53.2 | The response is fundamentally factually flawed: solar flux follows the inverse-square law, and closer to the Sun (e.g., inside Mercury's orbit or in space near  |
| `alpaca:743` | 95 → 45 | 7.1 → 56.8 | The response is well-written and detailed in its initial sections, but it cuts off abruptly mid-sentence and completely fails to address the second half of the  |

Meilleurs gains : `alpaca:617` 25→100, `alpaca:186` 45→98, `alpaca:432` 65→100


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `oasst` -6.9 (n=16), `selfinstruct` -2.6 (n=16), `vicuna` +2.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:410` | 92 → 25 | 15.8 → 49.0 | The response abruptly cuts off midway through the CSS styling and fails to deliver the requested HTML structure, modal content, or chat history. |
| `alpaca:343` | 90 → 35 | 13.8 → 27.1 | The candidate incorrectly treats a theoretical and bioinformatics question as an ethical/safety violation, resulting in an unjustified refusal to provide code.  |
| `alpaca:683` | 100 → 45 | 7.3 → 48.8 | The regex logic has a significant bug: it uses `[1-9]\d/0` instead of `[1-9]?\d`, causing it to fail on standard single-digit octets (e.g., 1-9, failing on addr |
| `alpaca:576` | 95 → 45 | 10.7 → 49.5 | The syllabus structure and chapter explanations were well-written and appropriate for the course, but the response cuts off abruptly mid-sentence in Chapter 8. |
| `alpaca:320` | 75 → 35 | 12.0 → 48.6 | The candidate properly uses modern Discord.js v14 syntax and SlashCommandBuilder, but the response was cut off mid-code. As a result, the ban execution logic, e |

Meilleurs gains : `alpaca:294` 25→60, `alpaca:517` 60→95, `alpaca:313` 58→88


### arch:topo_unified_7b_gemma3n_27b_router — détail

ΔQ par sous-dataset : `koala` +8.1 (n=8), `oasst` +12.7 (n=3), `selfinstruct` +3.2 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:654` | 75 → 55 | 4.9 → 47.4 | The response is accurate in terms of content, but it completely fails the explicit constraint to provide a 'short, concise summary.' Instead, it produces an exp |
| `alpaca:188` | 82 → 75 | 24.0 → 74.8 | The medical advice is clinically sound, evidence-based (suggesting GLP-1 RA, addressing the itch via PTH/electrolytes, and correctly noting that insulin is not  |
| `alpaca:553` | 90 → 85 | 10.4 → 54.4 | The candidate extracted and summarized all the positive and negative points accurately with insightful detail. However, it presented the points as dense paragra |

Meilleurs gains : `alpaca:182` 55→92, `alpaca:521` 62→95, `alpaca:298` 62→88


## Reproductibilité

- `n1_ref12_devall` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_ref12_devall`
- `n2_res_gemma1000_devres` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 1000, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_research.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_res_gemma1000_devres`
- `n2_res_gemma_verify_devres` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_research.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_res_gemma_verify_devres`
- `n2_gen_520t_devgen` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 520, 'sla_s': 5.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_general.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_gen_520t_devgen`
- `n2_gen_650t_devgen` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 650, 'sla_s': 5.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_general.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_gen_650t_devgen`
- `n2_gen_900t_devgen` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 900, 'sla_s': 5.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_general.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_gen_900t_devgen`
- `n2_gen_t0_devgen` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.0, 'max_tokens': 780, 'sla_s': 5.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_general.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_gen_t0_devgen`
- `n2_gen_cod_devgen` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 5.0, 'system': "Answer in the exact language of the user's request. Think step by step but keep only a minimal draft of each reasoning step (a few words), then give the final answer clearly and completely. Follow all formatting and structural constraints faithfully and stop immediately without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_general.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_gen_cod_devgen`
- `n2_code_coder15_devcode` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'CODE': {'model': 'qwen2.5-coder:1.5b', 'temperature': 0.15, 'max_tokens': 900, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_code.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-04` — données : `output/moa_runs/n2_code_coder15_devcode`
- `n2_res_27b_devres` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'RESEARCH': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.15, 'max_tokens': 700, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_research.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-03` — données : `output/moa_runs/n2_res_27b_devres`
- `n2_code_27b600_devcode` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'CODE': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.15, 'max_tokens': 600, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `ids:work/slices/dev_code.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_code_27b600_devcode`
- `n2_ref13_devlong` : cible `arch:topo_unified_7b_gemma3n_27b_router` , suite `ids:work/slices/dev_long_doc.ids` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_ref13_devlong`
- `n2_aa_ref12_dev92_a` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_a`
- `n2_aa_ref12_dev92_b` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_b`
