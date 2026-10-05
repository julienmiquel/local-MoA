# 📊 Marathon s808 Références 7 (Routeur Unifié) et 8 (Mono 7B) vs Références 2, 5 et 6

**Date**: 2026-09-30

Comparaison appariée sur la suite `s808` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.83) — arch:topo_fast_3b_cascade : ΔQ=+4.86, ΔObjectif=+10.15 (n=807, σ=1.83) → ADOPT; arch:topo_fast_3b_cascade : ΔQ=+2.75, ΔObjectif=+8.35 (n=806, σ=1.83) → ADOPT; arch:topo_unified_category_router : ΔQ=+4.34, ΔObjectif=+9.33 (n=807, σ=1.83) → ADOPT; model:qwen2.5:7b : ΔQ=+11.82, ΔObjectif=+10.60 (n=667, σ=1.88) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 17.3·√(2/π)/√807 + biais 1.34) = 1.83 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 4 candidats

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
| `ref5_topo_fast_3b_cascade_808` | arch:topo_fast_3b_cascade | 808/808 | 70.16 | **67.58** | 65.15 | 3.12 | 1.54 | 8.96 | 126 | 191 | 1.1 | 0/0/0 |
| `ref6_mono_3b_concise_e2_808` | arch:topo_fast_3b_cascade | 807/808 | 68.12 | **65.85** | 64.73 | 1.64 | 1.19 | 3.94 | 104 | 141 | 1.0 | 1/0/0 |
| `ref7_topo_unified_category_router_808` | arch:topo_unified_category_router | 808/808 | 69.65 | **66.78** | 63.34 | 4.15 | 1.74 | 11.28 | 150 | 230 | 1.0 | 0/0/0 |
| `ref8_mono_qwen25_7b_808` | model:qwen2.5:7b | 667/667 | 76.92 | **67.57** | 63.70 | 8.93 | 8.70 | 15.75 | 304 | 427 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `ref5_topo_fast_3b_cascade_808` (arch:topo_fast_3b_cascade) | 807 | +4.86 [3.42, 6.37] | +10.15 [8.66, 11.72] | 1.83 | 0.0002 | -3.78 | 0.0→0.0 | 421/135/251 | **ADOPT** |
| `ref6_mono_3b_concise_e2_808` (arch:topo_fast_3b_cascade) | 806 | +2.75 [1.29, 4.14] | +8.35 [6.87, 9.81] | 1.83 | 0.0002 | -5.25 | 0.0→0.0 | 365/148/293 | **ADOPT** |
| `ref7_topo_unified_category_router_808` (arch:topo_unified_category_router) | 807 | +4.34 [2.73, 5.89] | +9.33 [7.68, 10.95] | 1.83 | 0.0002 | -2.75 | 0.0→0.0 | 405/148/254 | **ADOPT** |
| `ref8_mono_qwen25_7b_808` (model:qwen2.5:7b) | 667 | +11.82 [10.18, 13.44] | +10.60 [8.87, 12.31] | 1.88 | 0.0002 | +1.87 | 0.0→0.0 | 416/147/104 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 547 | **`ref7_topo_unified_category_router_808`** (`arch:topo_unified_category_router`) | **65.31** | 68.37 | 1.52 s | `ref6_mono_3b_concise_e2_808` (64.79) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 64 | **`ref8_mono_qwen25_7b_808`** (`model:qwen2.5:7b`) | **77.13** | 80.58 | 9.61 s | `ref5_topo_fast_3b_cascade_808` (73.39) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 132 | **`ref8_mono_qwen25_7b_808`** (`model:qwen2.5:7b`) | **80.28** | 83.14 | 10.00 s | `ref7_topo_unified_category_router_808` (77.24) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 15 | **`ref8_mono_qwen25_7b_808`** (`model:qwen2.5:7b`) | **76.65** | 77.47 | 16.37 s | `ref7_topo_unified_category_router_808` (71.81) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 456 | **21.27 %** (97/456) | 1.27 % | 0.586 | **1.50** | **81.86** | **76.21** |
| **`CODE`** | 64 | **17.19 %** (11/64) | 0.68 % | 0.439 | **1.81** | **86.08** | **83.84** |
| **`RESEARCH`** | 132 | **12.12 %** (16/132) | 0.29 % | 0.463 | **1.75** | **87.80** | **85.70** |
| **`LONG_DOC`** | 15 | **20.00 %** (3/15) | 1.06 % | 0.504 | **1.66** | **82.40** | **81.68** |
| **`GLOBAL`** | 667 | **19.04 %** (127/667) | 0.96 % | 0.541 | **1.58** | **83.45** | **78.95** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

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

ΔQ par sous-dataset : `canonical` +7.1 (n=8), `helpful_base` +15.3 (n=129), `koala` +13.6 (n=154), `oasst` +10.8 (n=130), `selfinstruct` +8.7 (n=171), `vicuna` +11.4 (n=75)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:172` | 95 → 30 | 4.3 → 4.2 | The candidate fails basic mathematical reasoning. Percentages of a whole cannot simply be summed to exceed 100% in this context; either the problem refers to qu |
| `alpaca:656` | 95 → 35 | 1.0 → 2.6 | The candidate failed to recognize *Inc.* as a prominent business magazine and instead treated it as a corporate abbreviation, failing to provide a definitive ca |
| `alpaca:718` | 95 → 35 | 1.2 → 2.1 | The response starts with a clear, kid-friendly definition and example, but abruptly switches to Chinese mid-sentence and repeats itself in Chinese. This severe  |
| `alpaca:24` | 88 → 30 | 1.3 → 9.2 | The response is factually incorrect; the Chihuahua is universally recognized as the smallest dog breed, not the Toy Poodle or Yorkshire Terrier. Even within the |
| `alpaca:646` | 60 → 15 | 2.4 → 3.3 | The candidate completely fails the scheduling logic. It schedules Person 1 at 2:00 PM (despite their availability being 9:00–11:00 AM) and shortens Person 3's r |

Meilleurs gains : `alpaca:773` 10→95, `alpaca:93` 15→100, `alpaca:260` 0→82


## Reproductibilité

- `ref2_mono_qwen25_3b_808` : cible `model:qwen2.5:3b` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/ref2_mono_qwen25_3b_808`
- `ref5_topo_fast_3b_cascade_808` : cible `arch:topo_fast_3b_cascade` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/ref5_topo_fast_3b_cascade_808`
- `ref6_mono_3b_concise_e2_808` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/ref6_mono_3b_concise_e2_808`
- `ref7_topo_unified_category_router_808` : cible `arch:topo_unified_category_router` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-06` — données : `output/moa_runs/ref7_topo_unified_category_router_808`
- `ref8_mono_qwen25_7b_808` : cible `model:qwen2.5:7b` , suite `s808` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-06` — données : `output/moa_runs/ref8_mono_qwen25_7b_808`
- `aa_mono3b_dev92_a` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_a`
- `aa_mono3b_dev92_b` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_b`
- `aa_mono3b_dev92_c` : cible `model:qwen2.5:3b` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/aa_mono3b_dev92_c`
