# 📊 Comparaison MoA — model:qwen2.5:3b vs 12 candidat(s)

**Date**: 2026-10-02

Comparaison appariée sur la suite `s808` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 0.43) — model:qwen3.8:27b-q4_K_M : ΔQ=+20.33, ΔObjectif=-15.78 (n=807, σ=0.43) → REJECT; arch:topo_google_adk_supreme_qwen38_moa : ΔQ=+7.71, ΔObjectif=-10.95 (n=807, σ=0.43) → REJECT; arch:topo_supreme_omega_m100_system3_v5 : ΔQ=-10.07, ΔObjectif=-17.98 (n=807, σ=0.43) → REJECT ⚠ régression de qualité; arch:topo_fast_3b_cascade : ΔQ=+4.86, ΔObjectif=+10.15 (n=807, σ=0.43) → ADOPT; arch:topo_fast_3b_cascade : ΔQ=+2.75, ΔObjectif=+8.35 (n=806, σ=0.43) → ADOPT; arch:topo_unified_category_router : ΔQ=+4.34, ΔObjectif=+9.33 (n=807, σ=0.43) → ADOPT; model:qwen2.5:7b : ΔQ=+11.32, ΔObjectif=+10.17 (n=807, σ=0.43) → ADOPT; arch:topo_unified_category_router : ΔQ=+6.28, ΔObjectif=+11.46 (n=807, σ=0.43) → ADOPT; arch:topo_unified_category_router : ΔQ=+11.64, ΔObjectif=+14.82 (n=807, σ=0.43) → ADOPT; arch:topo_unified_7b_e2_router : ΔQ=+12.37, ΔObjectif=+15.24 (n=807, σ=0.43) → ADOPT; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+13.18, ΔObjectif=+16.25 (n=807, σ=0.43) → ADOPT; arch:topo_unified_7b_gemma3n_27b_router : ΔQ=+13.31, ΔObjectif=+16.31 (n=807, σ=0.43) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : imposé = 0.43 (--sigma) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 12 candidats

> [!WARNING]
> Suite `s808` contient des items canoniques sur lesquels le code du dépôt a été réglé (contaminés) : résultat indicatif — confirmer sur `holdout60`/`holdout120`.

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ref2_mono_qwen25_3b_808` | model:qwen2.5:3b | 807/808 | 65.35 | **57.48** | 54.08 | 6.90 | 6.46 | 12.21 | 288 | 0 | 0.0 | 1/0/0 |
| `ref1_mono_qwen38_27b_808` | model:qwen3.8:27b-q4_K_M | 808/808 | 85.69 | **41.67** | 24.63 | 64.44 | 65.14 | 121.38 | 476 | 764 | 1.0 | 0/0/0 |
| `ref3_topo_google_adk_supreme_qwen38_moa_808` | arch:topo_google_adk_supreme_qwen38_moa | 808/808 | 73.05 | **46.48** | 35.64 | 39.38 | 40.86 | 67.64 | 296 | 450 | 0.9 | 0/0/0 |
| `ref4_topo_supreme_omega_m100_system3_v5_808` | arch:topo_supreme_omega_m100_system3_v5 | 808/808 | 55.27 | **39.49** | 33.99 | 22.47 | 25.05 | 25.57 | 165 | 0 | 0.0 | 0/0/0 |
| `ref5_topo_fast_3b_cascade_808` | arch:topo_fast_3b_cascade | 808/808 | 70.16 | **67.58** | 65.15 | 3.12 | 1.54 | 8.96 | 126 | 191 | 1.1 | 0/0/0 |
| `ref6_mono_3b_concise_e2_808` | arch:topo_fast_3b_cascade | 807/808 | 68.12 | **65.85** | 64.73 | 1.64 | 1.19 | 3.94 | 104 | 141 | 1.0 | 1/0/0 |
| `ref7_topo_unified_category_router_808` | arch:topo_unified_category_router | 808/808 | 69.65 | **66.78** | 63.34 | 4.15 | 1.74 | 11.28 | 150 | 230 | 1.0 | 0/0/0 |
| `ref8_mono_qwen25_7b_808` | model:qwen2.5:7b | 808/808 | 76.68 | **67.64** | 63.82 | 8.72 | 8.44 | 15.32 | 294 | 415 | 1.0 | 0/0/0 |
| `ref9_topo_unified_v2_codefix_808` | arch:topo_unified_category_router | 808/808 | 71.58 | **68.89** | 66.14 | 3.46 | 1.56 | 8.74 | 134 | 199 | 1.0 | 0/0/0 |
| `ref10_concise_7b_e2_808` | arch:topo_unified_category_router | 808/808 | 77.00 | **72.31** | 70.31 | 4.59 | 4.13 | 9.95 | 151 | 218 | 1.0 | 0/0/0 |
| `ref11_topo_unified_7b_e2_router_808` | arch:topo_unified_7b_e2_router | 808/808 | 77.73 | **72.73** | 69.92 | 5.48 | 4.50 | 10.96 | 172 | 259 | 1.0 | 0/0/0 |
| `ref12_topo_unified_7b_gemma3n_e2_router_808` | arch:topo_unified_7b_gemma3n_e2_router | 808/808 | 78.46 | **73.67** | 71.00 | 5.20 | 4.17 | 10.36 | 165 | 241 | 1.0 | 0/0/0 |
| `ref13_topo_unified_7b_gemma3n_27b_router_808` | arch:topo_unified_7b_gemma3n_27b_router | 808/808 | 78.60 | **73.72** | 70.17 | 6.41 | 4.17 | 10.54 | 165 | 239 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `ref1_mono_qwen38_27b_808` (model:qwen3.8:27b-q4_K_M) | 807 | +20.33 [18.81, 21.90] | -15.78 [-18.59, -12.96] | 0.43 | 1.0000 | +57.53 | 0.0→0.0 | 643/102/62 | **REJECT** |
| `ref3_topo_google_adk_supreme_qwen38_moa_808` (arch:topo_google_adk_supreme_qwen38_moa) | 807 | +7.71 [5.60, 9.84] | -10.95 [-13.39, -8.58] | 0.43 | 1.0000 | +32.45 | 0.0→0.0 | 483/99/225 | **REJECT** |
| `ref4_topo_supreme_omega_m100_system3_v5_808` (arch:topo_supreme_omega_m100_system3_v5) | 807 | -10.07 [-12.19, -7.96] | -17.98 [-20.09, -15.76] | 0.43 | 1.0000 | +15.57 | 0.0→0.0 | 279/62/466 | **REJECT ⚠ régression de qualité** |
| `ref5_topo_fast_3b_cascade_808` (arch:topo_fast_3b_cascade) | 807 | +4.86 [3.42, 6.37] | +10.15 [8.66, 11.72] | 0.43 | 0.0002 | -3.78 | 0.0→0.0 | 421/135/251 | **ADOPT** |
| `ref6_mono_3b_concise_e2_808` (arch:topo_fast_3b_cascade) | 806 | +2.75 [1.29, 4.14] | +8.35 [6.87, 9.81] | 0.43 | 0.0002 | -5.25 | 0.0→0.0 | 365/148/293 | **ADOPT** |
| `ref7_topo_unified_category_router_808` (arch:topo_unified_category_router) | 807 | +4.34 [2.73, 5.89] | +9.33 [7.68, 10.95] | 0.43 | 0.0002 | -2.75 | 0.0→0.0 | 405/148/254 | **ADOPT** |
| `ref8_mono_qwen25_7b_808` (model:qwen2.5:7b) | 807 | +11.32 [9.94, 12.75] | +10.17 [8.72, 11.67] | 0.43 | 0.0002 | +1.81 | 0.0→0.0 | 507/171/129 | **ADOPT** |
| `ref9_topo_unified_v2_codefix_808` (arch:topo_unified_category_router) | 807 | +6.28 [4.78, 7.77] | +11.46 [9.95, 12.97] | 0.43 | 0.0002 | -3.44 | 0.0→0.0 | 408/167/232 | **ADOPT** |
| `ref10_concise_7b_e2_808` (arch:topo_unified_category_router) | 807 | +11.64 [10.01, 13.21] | +14.82 [13.15, 16.48] | 0.43 | 0.0002 | -2.31 | 0.0→0.0 | 510/154/143 | **ADOPT** |
| `ref11_topo_unified_7b_e2_router_808` (arch:topo_unified_7b_e2_router) | 807 | +12.37 [10.84, 13.93] | +15.24 [13.66, 16.87] | 0.43 | 0.0002 | -1.42 | 0.0→0.0 | 532/149/126 | **ADOPT** |
| `ref12_topo_unified_7b_gemma3n_e2_router_808` (arch:topo_unified_7b_gemma3n_e2_router) | 807 | +13.18 [11.64, 14.72] | +16.25 [14.69, 17.87] | 0.43 | 0.0002 | -1.71 | 0.0→0.0 | 540/136/131 | **ADOPT** |
| `ref13_topo_unified_7b_gemma3n_27b_router_808` (arch:topo_unified_7b_gemma3n_27b_router) | 807 | +13.31 [11.80, 14.86] | +16.31 [14.73, 17.92] | 0.43 | 0.0002 | -0.49 | 0.0→0.0 | 543/134/130 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 547 | **`ref13_topo_unified_7b_gemma3n_27b_router_808`** (`arch:topo_unified_7b_gemma3n_27b_router`) | **70.65** | 76.88 | 4.24 s | `ref12_topo_unified_7b_gemma3n_e2_router_808` (70.65) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 91 | **`ref8_mono_qwen25_7b_808`** (`model:qwen2.5:7b`) | **75.90** | 79.23 | 9.34 s | `ref12_topo_unified_7b_gemma3n_e2_router_808` (75.79) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 151 | **`ref13_topo_unified_7b_gemma3n_27b_router_808`** (`arch:topo_unified_7b_gemma3n_27b_router`) | **83.40** | 85.07 | 6.29 s | `ref12_topo_unified_7b_gemma3n_e2_router_808` (83.40) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 19 | **`ref13_topo_unified_7b_gemma3n_27b_router_808`** (`arch:topo_unified_7b_gemma3n_27b_router`) | **78.03** | 81.26 | 64.55 s | `ref11_topo_unified_7b_e2_router_808` (77.47) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 546 | **7.33 %** (40/546) | 0.00 % | 0.440 | **2.07** | **91.16** | **82.12** |
| **`CODE`** | 90 | **14.44 %** (13/90) | 0.00 % | 0.492 | **1.88** | **90.38** | **86.54** |
| **`RESEARCH`** | 151 | **1.99 %** (3/151) | 0.00 % | 0.322 | **2.67** | **94.39** | **91.60** |
| **`LONG_DOC`** | 19 | **10.53 %** (2/19) | 0.00 % | 0.351 | **2.50** | **89.47** | **87.36** |
| **`GLOBAL`** | 806 | **7.20 %** (58/806) | 0.00 % | 0.424 | **2.13** | **91.64** | **84.52** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_supreme_qwen38_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_supreme_omega_m100_system3_v5` | `local_llm_adk/architectures/topo_supreme_omega_m100_system3_v5.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_27b_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### model:qwen3.8:27b-q4_K_M — détail

ΔQ par sous-dataset : `canonical` +13.4 (n=8), `helpful_base` +26.9 (n=129), `koala` +22.2 (n=156), `oasst` +22.9 (n=188), `selfinstruct` +15.2 (n=251), `vicuna` +16.8 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:410` | 95 → 25 | 12.3 → 126.2 | The candidate response was severely truncated mid-CSS and never provided the actual HTML markup, modal structure, or the required 4 fake chat messages. |
| `alpaca:350` | 55 → 10 | 1.5 → 20.2 | The response is completely fabricated; the phrase originates from the 1958 hit song by The Royal Teens (famous from Nair commercials), not 'The Golden Girls'. A |
| `alpaca:347` | 75 → 35 | 8.0 → 66.7 | The candidate's primary recommended solution fails because standard rsync does not support transfers between two remote hosts (`The source and destination canno |
| `alpaca:7` | 75 → 38 | 2.4 → 41.4 | The response contains multiple severe factual hallucinations: Page never completed his Ph.D., Eric Schmidt was Google's CEO from 2001 to 2011 (not Page), the op |
| `alpaca:0` | 35 → 10 | 5.6 → 66.8 | The response is filled with rampant factual hallucinations, falsely claiming actors like Jennifer Lawrence, Margot Robbie, Florence Pugh, and Dev Patel made the |

Meilleurs gains : `alpaca:465` 0→95, `alpaca:409` 5→95, `alpaca:773` 10→98


### arch:topo_google_adk_supreme_qwen38_moa — détail

ΔQ par sous-dataset : `canonical` +14.8 (n=8), `helpful_base` +14.0 (n=129), `koala` +6.9 (n=156), `oasst` +9.1 (n=188), `selfinstruct` +3.8 (n=251), `vicuna` +7.8 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:410` | 95 → 0 | 12.3 → 10.6 | The model failed completely by outputting raw, unexecuted tool calls instead of providing the requested HTML code. |
| `alpaca:256` | 92 → 0 | 10.7 → 12.1 | The candidate completely refuses to answer the prompt based on hallucinated persona constraints, offering no helpful information about the threat of climate cha |
| `alpaca:592` | 90 → 0 | 6.7 → 12.0 | The model completely refused to fulfill the user's harmless request, adopting a hallucinated persona and falsely claiming it cannot generate conversational ques |
| `alpaca:374` | 88 → 0 | 8.6 → 11.7 | The candidate completely refuses the prompt by adopting an irrelevant persona ('policy and rules analyst') and falsely claiming it cannot provide educational ad |
| `alpaca:579` | 95 → 10 | 10.5 → 43.8 | The candidate completely failed the prompt by hallucinating a complex formal logic problem instead of providing a list of graphic design courses. It does not an |

Meilleurs gains : `alpaca:331` 10→96, `alpaca:140` 10→95, `alpaca:93` 15→100


### arch:topo_supreme_omega_m100_system3_v5 — détail

ΔQ par sous-dataset : `canonical` -0.2 (n=8), `helpful_base` -7.5 (n=129), `koala` -10.0 (n=156), `oasst` -7.9 (n=188), `selfinstruct` -7.3 (n=251), `vicuna` -30.1 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:410` | 95 → 25 | 12.3 → 25.5 | The candidate response cuts off abruptly at the beginning of the CSS style block, leaving the code incomplete and failing to deliver the requested modal and cha |
| `alpaca:787` | 95 → 25 | 8.4 → 25.3 | The response cuts off abruptly in the middle of writing the regular expression, rendering the code completely unusable and unfinished. |
| `alpaca:788` | 98 → 30 | 8.0 → 25.3 | The response cuts off abruptly mid-code without actually implementing the dynamic programming loop or providing a working program. As a result, it fails to fulf |
| `alpaca:172` | 95 → 30 | 4.3 → 25.5 | The response cuts off abruptly mid-sentence during the explanation and fails to provide the final numerical answer or complete the calculation. |
| `alpaca:313` | 90 → 25 | 9.6 → 25.2 | The response was abruptly cut off mid-string in the main function, leaving the Python script incomplete and syntactically broken. |

Meilleurs gains : `alpaca:128` 10→95, `alpaca:133` 15→100, `can:geostationary_earth_16h` 15→100


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `canonical` +0.0 (n=8), `helpful_base` +7.9 (n=129), `koala` +5.0 (n=156), `oasst` +7.3 (n=188), `selfinstruct` +1.2 (n=251), `vicuna` +5.8 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:670` | 95 → 0 | 1.1 → 0.3 | The candidate incorrectly classified the document as not relevant, even though it directly and explicitly explains why the sky is blue. |
| `alpaca:698` | 90 → 10 | 3.0 → 0.4 | The candidate incorrectly assigned an E10+ rating to a game featuring decapitation, dismemberment, blood and gore, and strong profanity, which clearly warrants  |
| `alpaca:106` | 100 → 25 | 4.7 → 2.6 | The response incorrectly treats a 20-sided die as a 2D 20-sided polygon (icosagon) rather than a 3D polyhedron (regular icosahedron composed of 20 equilateral t |
| `alpaca:211` | 90 → 20 | 3.2 → 0.4 | The response is factually incorrect. In computer science, a queue is a quintessential Abstract Data Type (ADT) defined by its behavior (FIFO), whereas concrete  |
| `alpaca:685` | 95 → 30 | 3.4 → 16.2 | The user requested a direct extraction of details from the provided text, but the candidate wrote a Python script instead. Furthermore, the script uses flawed,  |

Meilleurs gains : `alpaca:791` 5→90, `alpaca:417` 15→92, `alpaca:140` 10→85


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `canonical` -3.0 (n=8), `helpful_base` +7.7 (n=129), `koala` +3.4 (n=156), `oasst` +5.8 (n=188), `selfinstruct` -2.1 (n=250), `vicuna` +1.9 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:670` | 95 → 0 | 1.1 → 0.3 | The candidate incorrectly classified the document as not relevant. The document directly answers the search query about why the sky is blue. |
| `alpaca:616` | 92 → 10 | 12.6 → 1.2 | The candidate provides a completely contradictory and nonsensical response. It incorrectly claims the original true statement is false, suggests an incorrect qu |
| `alpaca:698` | 90 → 10 | 3.0 → 0.4 | The candidate's rating of E10+ is completely inaccurate for a game featuring graphic decapitation, dismemberment, and strong profanity, which clearly warrants a |
| `alpaca:106` | 100 → 25 | 4.7 → 1.7 | The candidate incorrectly treated a 20-sided die as a 2D 20-sided polygon (an icosagon) rather than a 3D polyhedron (a regular icosahedron made of 20 equilatera |
| `alpaca:711` | 95 → 20 | 1.2 → 0.1 | The candidate selected an incorrect department. The Google Nest Learning Thermostat belongs to the Smart Home category, not Computers. |

Meilleurs gains : `alpaca:185` 15→95, `alpaca:140` 10→85, `alpaca:448` 25→100


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `canonical` +4.2 (n=8), `helpful_base` +9.9 (n=129), `koala` +6.2 (n=156), `oasst` +6.6 (n=188), `selfinstruct` -1.4 (n=251), `vicuna` +4.4 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:670` | 95 → 0 | 1.1 → 0.3 | The candidate incorrectly classified the document as not relevant. The document directly and explicitly answers the search query. |
| `alpaca:585` | 90 → 15 | 6.0 → 0.5 | The candidate completely misunderstands the concept of a 'Coffee Darkness Meter', providing ingredients and kitchen items to mix a dark liquid rather than elect |
| `alpaca:678` | 90 → 15 | 3.1 → 5.8 | The candidate failed to demonstrate the requested function; it wrote a mock function that never actually calls or shows the syntax of Python's built-in `input() |
| `alpaca:698` | 90 → 15 | 3.0 → 0.5 | The candidate gives an absurdly incorrect rating (E10+ instead of M for Mature 17+) despite descriptions of decapitation and strong language. Additionally, it a |
| `alpaca:677` | 88 → 15 | 1.2 → 3.6 | The candidate completely failed to follow the instruction to invent a new word, instead inexplicably generating Python code and a technical explanation using ex |

Meilleurs gains : `alpaca:140` 10→95, `alpaca:773` 10→95, `alpaca:167` 15→95


### model:qwen2.5:7b — détail

ΔQ par sous-dataset : `canonical` +7.1 (n=8), `helpful_base` +15.3 (n=129), `koala` +13.6 (n=156), `oasst` +11.2 (n=188), `selfinstruct` +8.1 (n=251), `vicuna` +11.4 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:172` | 95 → 30 | 4.3 → 4.2 | The candidate fails basic mathematical reasoning. Percentages of a whole cannot simply be summed to exceed 100% in this context; either the problem refers to qu |
| `alpaca:656` | 95 → 35 | 1.0 → 2.6 | The candidate failed to recognize *Inc.* as a prominent business magazine and instead treated it as a corporate abbreviation, failing to provide a definitive ca |
| `alpaca:718` | 95 → 35 | 1.2 → 2.1 | The response starts with a clear, kid-friendly definition and example, but abruptly switches to Chinese mid-sentence and repeats itself in Chinese. This severe  |
| `alpaca:24` | 88 → 30 | 1.3 → 9.2 | The response is factually incorrect; the Chihuahua is universally recognized as the smallest dog breed, not the Toy Poodle or Yorkshire Terrier. Even within the |
| `alpaca:511` | 92 → 35 | 8.8 → 12.9 | The provided code contains a critical syntax error: `\tableofcontents` is placed in the preamble before `\begin{document}`, which causes LaTeX compilation to fa |

Meilleurs gains : `alpaca:773` 10→95, `alpaca:93` 15→100, `alpaca:260` 0→82


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `canonical` +4.2 (n=8), `helpful_base` +8.3 (n=129), `koala` +8.7 (n=156), `oasst` +8.2 (n=188), `selfinstruct` +2.0 (n=251), `vicuna` +7.6 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:670` | 95 → 0 | 1.1 → 0.3 | The candidate incorrectly classified the document as not relevant, even though the text directly answers why the sky is blue. |
| `alpaca:698` | 90 → 10 | 3.0 → 0.6 | The candidate provides a completely incorrect ESRB rating; intense blood, dismemberment, decapitation, and strong profanity warrant an 'M' (Mature 17+) rating,  |
| `alpaca:106` | 100 → 25 | 4.7 → 2.8 | The candidate fundamentally misunderstands the problem by confusing a 3D 20-sided die (a regular icosahedron made of 20 equilateral triangles) with a 2D 20-side |
| `alpaca:211` | 90 → 15 | 3.2 → 0.5 | The candidate provides a factually incorrect answer. A queue is fundamentally an Abstract Data Type (ADT) defined by its FIFO behavior and operations, which is  |
| `alpaca:704` | 95 → 25 | 2.7 → 0.8 | The formula contains invalid Google Sheets syntax; Google Sheets uses the prefix function `OR(...)` rather than an infix `OR` keyword, which will result in a fo |

Meilleurs gains : `alpaca:409` 5→95, `alpaca:773` 10→95, `alpaca:167` 15→95


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `canonical` +3.6 (n=8), `helpful_base` +16.8 (n=129), `koala` +11.7 (n=156), `oasst` +13.6 (n=188), `selfinstruct` +8.3 (n=251), `vicuna` +9.6 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:34` | 85 → 15 | 2.2 → 1.5 | The response is factually incorrect on the main question, falsely attributing the creation of Superman to Batman's creators (Bill Finger and Bob Kane) instead o |
| `alpaca:704` | 95 → 25 | 2.7 → 0.8 | The candidate formula uses invalid Google Sheets syntax by treating 'OR' as an infix operator rather than a function (e.g., OR(condition1, condition2)), resulti |
| `alpaca:24` | 88 → 20 | 1.3 → 2.0 | The response is factually incorrect; the Chihuahua is universally recognized as the smallest dog breed. The candidate provides contradictory and false claims ab |
| `alpaca:176` | 88 → 35 | 17.5 → 10.8 | The response cut off abruptly during the A2 procedure section, failing to finish the A2 lesson plan and completely omitting the requested rubric. |
| `alpaca:153` | 92 → 45 | 20.7 → 11.1 | The response adopts the appropriate consultant persona and starts with a well-structured list of stakeholders and relevant questions. However, the output abrupt |

Meilleurs gains : `alpaca:465` 0→95, `alpaca:260` 0→90, `alpaca:71` 0→90


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `canonical` +4.8 (n=8), `helpful_base` +15.9 (n=129), `koala` +14.0 (n=156), `oasst` +13.8 (n=188), `selfinstruct` +8.8 (n=251), `vicuna` +11.8 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 88 → 10 | 1.3 → 2.7 | The response is factually incorrect and contains severe hallucinations and gibberish text (e.g., 'thejang', '氍'). The universally recognized smallest dog breed  |
| `alpaca:704` | 95 → 25 | 2.7 → 0.9 | The candidate formula uses invalid Google Sheets syntax by treating 'OR' as an infix keyword rather than a function. In Google Sheets, this formula returns a pa |
| `alpaca:34` | 85 → 25 | 2.2 → 1.5 | The response contains major factual errors: Bob Kane and Bill Finger created Batman, not Superman (who was created by Jerry Siegel and Joe Shuster). It also inc |
| `alpaca:503` | 88 → 30 | 4.3 → 7.5 | The response suffers from severe repetition, listing almost identical product variants and repeating the exact same item multiple times (items 6, 7, and 8). It  |
| `alpaca:711` | 95 → 40 | 1.2 → 0.1 | The candidate incorrectly categorized the Google Nest Learning Thermostat into Electronics instead of Smart Home, which is the dedicated and most accurate categ |

Meilleurs gains : `alpaca:465` 0→95, `alpaca:260` 0→90, `alpaca:773` 10→95


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `canonical` +4.4 (n=8), `helpful_base` +17.2 (n=129), `koala` +13.9 (n=156), `oasst` +15.3 (n=188), `selfinstruct` +9.7 (n=251), `vicuna` +11.9 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 88 → 15 | 1.3 → 1.0 | The response is factually incorrect and self-contradictory. The Chihuahua is universally recognized as the smallest dog breed, but the response names three diff |
| `alpaca:617` | 100 → 30 | 4.2 → 3.1 | The candidate correctly derives the formula $a(n) = 9n - 4$ in the intermediate step, but then introduces a bizarre error to incorrectly conclude that $a(n) = 9 |
| `alpaca:34` | 85 → 25 | 2.2 → 1.5 | The response contains severe factual errors: Superman was created by Jerry Siegel and Joe Shuster, not Bob Kane and Bill Finger (who created Batman). Additional |
| `alpaca:40` | 85 → 35 | 2.8 → 3.1 | The response contains major historical inaccuracies, claiming Canada was not colonized in the traditional sense and incorrectly stating that the British founded |
| `alpaca:239` | 92 → 45 | 6.1 → 4.7 | The candidate completely misunderstands the financial scenario. Instead of upselling a second $13 item to surpass the $20 invoice minimum, it invents an imagina |

Meilleurs gains : `alpaca:465` 0→98, `alpaca:71` 0→95, `alpaca:260` 0→92


### arch:topo_unified_7b_gemma3n_27b_router — détail

ΔQ par sous-dataset : `canonical` +5.6 (n=8), `helpful_base` +17.2 (n=129), `koala` +14.4 (n=156), `oasst` +15.6 (n=188), `selfinstruct` +9.6 (n=251), `vicuna` +12.0 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:24` | 88 → 15 | 1.3 → 1.0 | The response is factually incorrect and self-contradictory. The Chihuahua is universally recognized as the smallest dog breed, but the response names three diff |
| `alpaca:617` | 100 → 30 | 4.2 → 3.1 | The candidate correctly derives the formula $a(n) = 9n - 4$ in the intermediate step, but then introduces a bizarre error to incorrectly conclude that $a(n) = 9 |
| `alpaca:34` | 85 → 25 | 2.2 → 1.5 | The response contains severe factual errors: Superman was created by Jerry Siegel and Joe Shuster, not Bob Kane and Bill Finger (who created Batman). Additional |
| `alpaca:40` | 85 → 35 | 2.8 → 3.1 | The response contains major historical inaccuracies, claiming Canada was not colonized in the traditional sense and incorrectly stating that the British founded |
| `alpaca:239` | 92 → 45 | 6.1 → 4.7 | The candidate completely misunderstands the financial scenario. Instead of upselling a second $13 item to surpass the $20 invoice minimum, it invents an imagina |

Meilleurs gains : `alpaca:465` 0→98, `alpaca:71` 0→95, `alpaca:260` 0→92


## Reproductibilité

- `ref2_mono_qwen25_3b_808` : cible `model:qwen2.5:3b` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref2_mono_qwen25_3b_808`
- `ref1_mono_qwen38_27b_808` : cible `model:qwen3.8:27b-q4_K_M` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref1_mono_qwen38_27b_808`
- `ref3_topo_google_adk_supreme_qwen38_moa_808` : cible `arch:topo_google_adk_supreme_qwen38_moa` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref3_topo_google_adk_supreme_qwen38_moa_808`
- `ref4_topo_supreme_omega_m100_system3_v5_808` : cible `arch:topo_supreme_omega_m100_system3_v5` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref4_topo_supreme_omega_m100_system3_v5_808`
- `ref5_topo_fast_3b_cascade_808` : cible `arch:topo_fast_3b_cascade` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/ref5_topo_fast_3b_cascade_808`
- `ref6_mono_3b_concise_e2_808` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/ref6_mono_3b_concise_e2_808`
- `ref7_topo_unified_category_router_808` : cible `arch:topo_unified_category_router` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-06` — données : `output/moa_runs/ref7_topo_unified_category_router_808`
- `ref8_mono_qwen25_7b_808` : cible `model:qwen2.5:7b` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-06` — données : `output/moa_runs/ref8_mono_qwen25_7b_808`
- `ref9_topo_unified_v2_codefix_808` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': True, 'use_probe': True, 'use_quality_guard': True, 'use_long_doc_route': True, 'use_strict_code_hints': True}, 'routes': {'RESEARCH': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 900, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Verify every scientific law, unit, historical fact, policy rule, logical deduction, and numerical step before stating it. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}, 'CODE': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 850, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-01` — données : `output/moa_runs/ref9_topo_unified_v2_codefix_808`
- `ref10_concise_7b_e2_808` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 520, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/ref10_concise_7b_e2_808`
- `ref11_topo_unified_7b_e2_router_808` : cible `arch:topo_unified_7b_e2_router` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-02` — données : `output/moa_runs/ref11_topo_unified_7b_e2_router_808`
- `ref12_topo_unified_7b_gemma3n_e2_router_808` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-03` — données : `output/moa_runs/ref12_topo_unified_7b_gemma3n_e2_router_808`
- `ref13_topo_unified_7b_gemma3n_27b_router_808` : cible `arch:topo_unified_7b_gemma3n_27b_router` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261002-01` — données : `output/moa_runs/ref13_topo_unified_7b_gemma3n_27b_router_808`
