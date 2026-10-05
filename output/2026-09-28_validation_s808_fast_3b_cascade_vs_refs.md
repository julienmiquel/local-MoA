# 📊 Validation S808 (808 prompts) — Objectif par Catégorie de Complexité, Co-Défaillance & Routeur Unifié

**Date**: 2026-09-29

Comparaison appariée sur la suite `s808` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.83) — arch:topo_fast_3b_cascade : ΔQ=+2.75, ΔObjectif=+8.35 (n=806, σ=1.83) → ADOPT; arch:topo_fast_3b_cascade : ΔQ=+4.86, ΔObjectif=+10.15 (n=807, σ=1.83) → ADOPT; arch:topo_google_adk_supreme_qwen38_moa : ΔQ=+7.71, ΔObjectif=-10.95 (n=807, σ=1.83) → REJECT; arch:topo_supreme_omega_m100_system3_v5 : ΔQ=-10.07, ΔObjectif=-17.98 (n=807, σ=1.83) → REJECT ⚠ régression de qualité; model:qwen3.8:27b-q4_K_M : ΔQ=+20.33, ΔObjectif=-15.78 (n=807, σ=1.83) → REJECT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 17.3·√(2/π)/√806 + biais 1.34) = 1.83 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 5 candidats

> [!WARNING]
> Suite `s808` contient des items canoniques sur lesquels le code du dépôt a été réglé (contaminés) : résultat indicatif — confirmer sur `holdout60`/`holdout120`.

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ref2_mono_qwen25_3b_808` ↔ `aa_mono3b_dev92_a` | 91 | +2.13 | +2.85 | -1.80 | 19.29 | 17.07 | 2.91 | 0.00 |
| `ref2_mono_qwen25_3b_808` ↔ `aa_mono3b_dev92_b` | 91 | +1.68 | +2.51 | -1.98 | 18.35 | 17.38 | 2.26 | 0.00 |
| `ref2_mono_qwen25_3b_808` ↔ `aa_mono3b_dev92_c` | 91 | +3.80 | +4.69 | -2.17 | 16.26 | 15.33 | 2.37 | 1.34 |
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_b` | 92 | -0.50 | -0.40 | -0.18 | 17.78 | 15.92 | 2.08 | 0.00 |
| `aa_mono3b_dev92_a` ↔ `aa_mono3b_dev92_c` | 92 | +1.67 | +1.84 | -0.40 | 15.97 | 14.43 | 2.07 | 0.00 |
| `aa_mono3b_dev92_b` ↔ `aa_mono3b_dev92_c` | 92 | +2.17 | +2.24 | -0.22 | 15.71 | 15.02 | 1.27 | 0.00 |

**Poolé** : s_AA objectif = 17.27, qualité = 15.89, latence = 2.21 s ; biais systématique max = 1.34.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 3.47 | 2.78 | 2.60 | 2.03 | 1.83 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `ref2_mono_qwen25_3b_808` | model:qwen2.5:3b | 807/808 | 65.35 | **57.48** | 54.08 | 6.90 | 6.46 | 12.21 | 288 | 0 | 0.0 | 1/0/0 |
| `ref6_mono_3b_concise_e2_808` | arch:topo_fast_3b_cascade | 807/808 | 68.12 | **65.85** | 64.73 | 1.64 | 1.19 | 3.94 | 104 | 141 | 1.0 | 1/0/0 |
| `ref5_topo_fast_3b_cascade_808` | arch:topo_fast_3b_cascade | 808/808 | 70.16 | **67.58** | 65.15 | 3.12 | 1.54 | 8.96 | 126 | 191 | 1.1 | 0/0/0 |
| `ref3_topo_google_adk_supreme_qwen38_moa_808` | arch:topo_google_adk_supreme_qwen38_moa | 808/808 | 73.05 | **46.48** | 35.64 | 39.38 | 40.86 | 67.64 | 296 | 450 | 0.9 | 0/0/0 |
| `ref4_topo_supreme_omega_m100_system3_v5_808` | arch:topo_supreme_omega_m100_system3_v5 | 808/808 | 55.27 | **39.49** | 33.99 | 22.47 | 25.05 | 25.57 | 165 | 0 | 0.0 | 0/0/0 |
| `ref1_mono_qwen38_27b_808` | model:qwen3.8:27b-q4_K_M | 808/808 | 85.69 | **41.67** | 24.63 | 64.44 | 65.14 | 121.38 | 476 | 764 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `ref6_mono_3b_concise_e2_808` (arch:topo_fast_3b_cascade) | 806 | +2.75 [1.29, 4.14] | +8.35 [6.87, 9.81] | 1.83 | 0.0002 | -5.25 | 0.0→0.0 | 365/148/293 | **ADOPT** |
| `ref5_topo_fast_3b_cascade_808` (arch:topo_fast_3b_cascade) | 807 | +4.86 [3.42, 6.37] | +10.15 [8.66, 11.72] | 1.83 | 0.0002 | -3.78 | 0.0→0.0 | 421/135/251 | **ADOPT** |
| `ref3_topo_google_adk_supreme_qwen38_moa_808` (arch:topo_google_adk_supreme_qwen38_moa) | 807 | +7.71 [5.60, 9.84] | -10.95 [-13.39, -8.58] | 1.83 | 1.0000 | +32.45 | 0.0→0.0 | 483/99/225 | **REJECT** |
| `ref4_topo_supreme_omega_m100_system3_v5_808` (arch:topo_supreme_omega_m100_system3_v5) | 807 | -10.07 [-12.19, -7.96] | -17.98 [-20.09, -15.76] | 1.83 | 1.0000 | +15.57 | 0.0→0.0 | 279/62/466 | **REJECT ⚠ régression de qualité** |
| `ref1_mono_qwen38_27b_808` (model:qwen3.8:27b-q4_K_M) | 807 | +20.33 [18.81, 21.90] | -15.78 [-18.59, -12.96] | 1.83 | 1.0000 | +57.53 | 0.0→0.0 | 643/102/62 | **REJECT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 547 | **`ref6_mono_3b_concise_e2_808`** (`arch:topo_fast_3b_cascade`) | **64.79** | 67.75 | 1.42 s | `ref5_topo_fast_3b_cascade_808` (64.73) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 91 | **`ref5_topo_fast_3b_cascade_808`** (`arch:topo_fast_3b_cascade`) | **73.39** | 75.43 | 6.54 s | `ref1_mono_qwen38_27b_808` (71.78) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 151 | **`ref5_topo_fast_3b_cascade_808`** (`arch:topo_fast_3b_cascade`) | **74.90** | 76.81 | 6.76 s | `ref1_mono_qwen38_27b_808` (74.60) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 19 | **`ref1_mono_qwen38_27b_808`** (`model:qwen3.8:27b-q4_K_M`) | **76.65** | 81.26 | 92.17 s | `ref3_topo_google_adk_supreme_qwen38_moa_808` (66.48) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 546 | **10.07 %** (55/546) | 0.36 % | 0.316 | **2.32** | **89.51** | **75.54** |
| **`CODE`** | 90 | **14.44 %** (13/90) | 0.21 % | 0.390 | **2.03** | **89.80** | **84.92** |
| **`RESEARCH`** | 151 | **5.30 %** (8/151) | 0.23 % | 0.226 | **2.82** | **92.37** | **87.36** |
| **`LONG_DOC`** | 19 | **21.05 %** (4/19) | 1.38 % | 0.351 | **2.18** | **84.42** | **81.94** |
| **`GLOBAL`** | 806 | **9.93 %** (80/806) | 0.33 % | 0.309 | **2.36** | **89.96** | **78.95** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_supreme_qwen38_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_supreme_omega_m100_system3_v5` | `local_llm_adk/architectures/topo_supreme_omega_m100_system3_v5.py` | CRITICAL=0 · HIGH=0 |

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


## Reproductibilité

- `ref2_mono_qwen25_3b_808` : cible `model:qwen2.5:3b` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref2_mono_qwen25_3b_808`
- `ref6_mono_3b_concise_e2_808` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/ref6_mono_3b_concise_e2_808`
- `ref5_topo_fast_3b_cascade_808` : cible `arch:topo_fast_3b_cascade` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/ref5_topo_fast_3b_cascade_808`
- `ref3_topo_google_adk_supreme_qwen38_moa_808` : cible `arch:topo_google_adk_supreme_qwen38_moa` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref3_topo_google_adk_supreme_qwen38_moa_808`
- `ref4_topo_supreme_omega_m100_system3_v5_808` : cible `arch:topo_supreme_omega_m100_system3_v5` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref4_topo_supreme_omega_m100_system3_v5_808`
- `ref1_mono_qwen38_27b_808` : cible `model:qwen3.8:27b-q4_K_M` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref1_mono_qwen38_27b_808`
- `aa_mono3b_dev92_a` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_a`
- `aa_mono3b_dev92_b` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_b`
- `aa_mono3b_dev92_c` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_c`
