# 📊 Comparaison MoA — model:qwen2.5:3b vs 8 candidat(s)

**Date**: 2026-10-02

Comparaison appariée sur la suite `holdout_fresh` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 0.43) — arch:topo_fast_3b_cascade : ΔQ=+3.77, ΔObjectif=+9.12 (n=179, σ=0.43) → ADOPT; arch:topo_unified_category_router : ΔQ=+4.76, ΔObjectif=+9.55 (n=179, σ=0.43) → ADOPT; model:qwen2.5:7b : ΔQ=+12.16, ΔObjectif=+10.93 (n=179, σ=0.43) → ADOPT; arch:topo_unified_v2_codefix_router : ΔQ=+8.24, ΔObjectif=+13.07 (n=179, σ=0.43) → ADOPT; arch:topo_unified_category_router : ΔQ=+13.12, ΔObjectif=+16.07 (n=179, σ=0.43) → ADOPT; arch:topo_unified_7b_e2_router : ΔQ=+13.77, ΔObjectif=+16.57 (n=179, σ=0.43) → ADOPT; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+13.14, ΔObjectif=+16.14 (n=179, σ=0.43) → ADOPT; arch:topo_unified_7b_gemma3n_27b_router : ΔQ=+13.43, ΔObjectif=+16.36 (n=179, σ=0.43) → ADOPT.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : imposé = 0.43 (--sigma) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 8 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `baseline_qwen25_3b_holdout_fresh` | model:qwen2.5:3b | 179/179 | 67.20 | **59.72** | 56.05 | 6.80 | 6.89 | 11.48 | 286 | 10 | 0.0 | 0/0/0 |
| `concise_3b_e2_holdout_fresh` | arch:topo_fast_3b_cascade | 179/179 | 70.97 | **68.84** | 67.70 | 1.59 | 1.21 | 3.76 | 100 | 137 | 1.0 | 0/0/0 |
| `topo_unified_v1_holdout_fresh` | arch:topo_unified_category_router | 179/179 | 71.96 | **69.27** | 65.81 | 4.03 | 1.53 | 11.29 | 147 | 222 | 1.0 | 0/0/0 |
| `mono_qwen25_7b_holdout_fresh` | model:qwen2.5:7b | 179/179 | 79.36 | **70.64** | 66.54 | 8.69 | 8.14 | 15.94 | 293 | 413 | 1.0 | 0/0/0 |
| `topo_unified_v2_codefix_holdout_fresh` | arch:topo_unified_v2_codefix_router | 179/179 | 75.44 | **72.79** | 70.06 | 3.47 | 1.47 | 8.78 | 130 | 194 | 1.0 | 0/0/0 |
| `concise_7b_e2_holdout_fresh` | arch:topo_unified_category_router | 179/179 | 80.32 | **75.79** | 73.62 | 4.59 | 4.25 | 9.19 | 152 | 218 | 1.0 | 0/0/0 |
| `topo_unified_7b_e2_router_holdout_fresh` | arch:topo_unified_7b_e2_router | 179/179 | 80.97 | **76.28** | 73.37 | 5.36 | 4.77 | 10.32 | 166 | 253 | 1.0 | 0/0/0 |
| `topo_unified_7b_gemma3n_e2_router_holdout_fresh` | arch:topo_unified_7b_gemma3n_e2_router | 179/179 | 80.34 | **75.86** | 73.23 | 4.98 | 4.47 | 9.99 | 156 | 231 | 1.0 | 0/0/0 |
| `topo_unified_7b_gemma3n_27b_router_holdout_fresh` | arch:topo_unified_7b_gemma3n_27b_router | 179/179 | 80.63 | **76.08** | 72.45 | 6.25 | 4.47 | 10.35 | 159 | 234 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `concise_3b_e2_holdout_fresh` (arch:topo_fast_3b_cascade) | 179 | +3.77 [0.82, 6.88] | +9.12 [6.02, 12.32] | 0.43 | 0.0002 | -5.21 | 0.0→0.0 | 87/26/66 | **ADOPT** |
| `topo_unified_v1_holdout_fresh` (arch:topo_unified_category_router) | 179 | +4.76 [1.41, 8.27] | +9.55 [6.06, 13.10] | 0.43 | 0.0002 | -2.77 | 0.0→0.0 | 100/20/59 | **ADOPT** |
| `mono_qwen25_7b_holdout_fresh` (model:qwen2.5:7b) | 179 | +12.16 [9.15, 15.25] | +10.93 [7.96, 14.12] | 0.43 | 0.0002 | +1.89 | 0.0→0.0 | 125/26/28 | **ADOPT** |
| `topo_unified_v2_codefix_holdout_fresh` (arch:topo_unified_v2_codefix_router) | 179 | +8.24 [4.94, 11.84] | +13.07 [9.76, 16.61] | 0.43 | 0.0002 | -3.33 | 0.0→0.0 | 106/26/47 | **ADOPT** |
| `concise_7b_e2_holdout_fresh` (arch:topo_unified_category_router) | 179 | +13.12 [9.65, 16.78] | +16.07 [12.50, 19.83] | 0.43 | 0.0002 | -2.21 | 0.0→0.0 | 119/29/31 | **ADOPT** |
| `topo_unified_7b_e2_router_holdout_fresh` (arch:topo_unified_7b_e2_router) | 179 | +13.77 [10.61, 17.26] | +16.57 [13.23, 20.09] | 0.43 | 0.0002 | -1.44 | 0.0→0.0 | 120/32/27 | **ADOPT** |
| `topo_unified_7b_gemma3n_e2_router_holdout_fresh` (arch:topo_unified_7b_gemma3n_e2_router) | 179 | +13.14 [9.95, 16.63] | +16.14 [12.81, 19.72] | 0.43 | 0.0002 | -1.82 | 0.0→0.0 | 120/27/32 | **ADOPT** |
| `topo_unified_7b_gemma3n_27b_router_holdout_fresh` (arch:topo_unified_7b_gemma3n_27b_router) | 179 | +13.43 [10.15, 17.05] | +16.36 [12.97, 20.00] | 0.43 | 0.0002 | -0.56 | 0.0→0.0 | 121/27/31 | **ADOPT** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 119 | **`concise_7b_e2_holdout_fresh`** (`arch:topo_unified_category_router`) | **74.11** | 80.15 | 4.12 s | `topo_unified_7b_e2_router_holdout_fresh` (73.81) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 19 | **`topo_unified_v2_codefix_holdout_fresh`** (`arch:topo_unified_v2_codefix_router`) | **81.52** | 84.05 | 7.91 s | `topo_unified_7b_e2_router_holdout_fresh` (80.07) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 36 | **`topo_unified_7b_gemma3n_e2_router_holdout_fresh`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **84.94** | 86.58 | 6.12 s | `topo_unified_7b_gemma3n_27b_router_holdout_fresh` (84.94) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 5 | **`mono_qwen25_7b_holdout_fresh`** (`model:qwen2.5:7b`) | **85.82** | 86.40 | 11.63 s | `topo_unified_7b_gemma3n_27b_router_holdout_fresh` (83.07) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 119 | **13.45 %** (16/119) | 0.00 % | 0.564 | **1.63** | **87.39** | **82.46** |
| **`CODE`** | 19 | **15.79 %** (3/19) | 0.00 % | 0.558 | **1.65** | **89.32** | **87.07** |
| **`RESEARCH`** | 36 | **2.78 %** (1/36) | 0.00 % | 0.508 | **1.78** | **92.50** | **90.84** |
| **`LONG_DOC`** | 5 | **0.00 %** (0/5) | 0.00 % | 0.311 | **2.58** | **94.60** | **92.81** |
| **`GLOBAL`** | 179 | **11.17 %** (20/179) | 0.00 % | 0.543 | **1.68** | **88.83** | **84.93** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_27b_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_v2_codefix_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +4.9 (n=30), `koala` +6.0 (n=30), `oasst` +9.4 (n=38), `selfinstruct` -3.1 (n=56), `vicuna` +6.5 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:106` | 100 → 25 | 4.7 → 1.7 | The candidate incorrectly treated a 20-sided die as a 2D 20-sided polygon (an icosagon) rather than a 3D polyhedron (a regular icosahedron made of 20 equilatera |
| `alpaca:131` | 98 → 50 | 3.9 → 1.3 | The candidate confused the 7-layer OSI model with the TCP/IP model, which consists of 4 (or 5) layers. While it correctly identified protocols for the relevant  |
| `alpaca:38` | 88 → 40 | 6.5 → 1.2 | The recipe is culinarily incorrect; tahini is an oily paste made by grinding toasted sesame seeds (sometimes with oil), whereas blending wet raw sesame seeds wi |
| `alpaca:153` | 92 → 45 | 20.7 → 5.9 | The candidate adopts an appropriate consulting persona and relevant stakeholders, but the response cuts off mid-sentence under the fourth stakeholder, leaving t |
| `alpaca:529` | 95 → 55 | 8.9 → 2.2 | The candidate essentially copied and pasted the provided bullet points without writing an attractive job description or conveying the appeal of the company as r |

Meilleurs gains : `alpaca:185` 15→95, `alpaca:786` 35→90, `alpaca:69` 35→88


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +6.2 (n=30), `koala` +9.3 (n=30), `oasst` +9.9 (n=38), `selfinstruct` -2.0 (n=56), `vicuna` +4.9 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:677` | 88 → 15 | 1.2 → 3.6 | The candidate completely failed to follow the instruction to invent a new word, instead inexplicably generating Python code and a technical explanation using ex |
| `alpaca:106` | 100 → 30 | 4.7 → 2.7 | The candidate fundamentally misunderstands the object, treating a 20-sided die as a 2D regular polygon (icosagon) rather than a 3D polyhedron (regular icosahedr |
| `alpaca:800` | 82 → 15 | 14.2 → 7.5 | The model completely misunderstood the task, providing a Python coding script that returns a list of video timestamps rather than an actual spoken script for a  |
| `alpaca:529` | 95 → 45 | 8.9 → 10.6 | The candidate bizarrely framed the response as a Python function with technical documentation rather than directly writing the requested job description. While  |
| `alpaca:131` | 98 → 50 | 3.9 → 1.3 | The candidate confused the TCP/IP model with the 7-layer OSI model, resulting in non-existent TCP/IP layers like Session and Presentation being listed with no p |

Meilleurs gains : `alpaca:185` 15→88, `alpaca:246` 10→72, `alpaca:196` 40→95


### model:qwen2.5:7b — détail

ΔQ par sous-dataset : `helpful_base` +13.6 (n=30), `koala` +13.1 (n=30), `oasst` +14.3 (n=38), `selfinstruct` +6.7 (n=56), `vicuna` +18.2 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:424` | 75 → 20 | 1.1 → 2.4 | The response contains severe factual hallucinations; Frank-Walter Steinmeier was re-elected in 2022 and remains president, whereas Christian Wulff served from 2 |
| `alpaca:646` | 60 → 15 | 2.4 → 3.3 | The candidate completely fails the scheduling logic. It schedules Person 1 at 2:00 PM (despite their availability being 9:00–11:00 AM) and shortens Person 3's r |
| `alpaca:34` | 85 → 45 | 2.2 → 2.9 | While correctly identifying Jerry Siegel and Joe Shuster as the creators of Superman, the response includes severe factual hallucinations, falsely claiming that |
| `alpaca:628` | 60 → 25 | 1.2 → 0.7 | The candidate misidentified the speaker of the last message ('+ Why') and wrote from the other person's perspective. Additionally, it left an unfinished placeho |
| `alpaca:705` | 75 → 45 | 1.7 → 1.1 | While the model correctly identifies the tweet as offensive, it hedges its answer and includes unsolicited moralizing preachiness about the importance of respec |

Meilleurs gains : `alpaca:185` 15→90, `alpaca:658` 15→90, `alpaca:465` 0→72


### arch:topo_unified_v2_codefix_router — détail

ΔQ par sous-dataset : `helpful_base` +3.8 (n=30), `koala` +13.2 (n=30), `oasst` +12.6 (n=38), `selfinstruct` +2.0 (n=56), `vicuna` +14.9 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:106` | 100 → 25 | 4.7 → 2.8 | The candidate fundamentally misunderstands the problem by confusing a 3D 20-sided die (a regular icosahedron made of 20 equilateral triangles) with a 2D 20-side |
| `alpaca:131` | 98 → 45 | 3.9 → 1.4 | The candidate confused the TCP/IP model with the 7-layer OSI model, explicitly acknowledging that layers 5 and 6 do not exist in TCP/IP instead of presenting th |
| `alpaca:705` | 75 → 30 | 1.7 → 8.8 | The candidate incorrectly classified the tweet. Directly calling an individual an 'idiot' constitutes an insult and is considered offensive under standard NLP m |
| `alpaca:38` | 88 → 45 | 6.5 → 1.3 | The recipe is culinarily inaccurate; authentic tahini is made by grinding toasted sesame seeds (often with a small amount of neutral oil), whereas blending raw  |
| `alpaca:213` | 70 → 35 | 14.6 → 1.3 | The response is factually misleading; Godot's core architecture and recommended design philosophy is built around a Node and Scene composition tree with signals |

Meilleurs gains : `alpaca:246` 10→88, `alpaca:185` 15→92, `alpaca:786` 35→100


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +9.1 (n=30), `koala` +15.8 (n=30), `oasst` +20.0 (n=38), `selfinstruct` +7.4 (n=56), `vicuna` +17.0 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:34` | 85 → 15 | 2.2 → 1.5 | The response is factually incorrect on the main question, falsely attributing the creation of Superman to Batman's creators (Bill Finger and Bob Kane) instead o |
| `alpaca:153` | 92 → 45 | 20.7 → 11.1 | The response adopts the appropriate consultant persona and starts with a well-structured list of stakeholders and relevant questions. However, the output abrupt |
| `alpaca:42` | 82 → 45 | 10.2 → 7.1 | The response contains severe factual errors and self-contradictions, such as claiming Aristotle proved the Earth was spherical in one paragraph, then claiming P |
| `alpaca:646` | 60 → 30 | 2.4 → 2.7 | The candidate failed to follow the constraints, creating an unnecessary fourth meeting, violating Person 2's required duration of 90 minutes, and scheduling Per |
| `alpaca:529` | 95 → 68 | 8.9 → 4.9 | The candidate followed the basic structure and refined the bullet points, but completely missed the instruction to convey the attractiveness of the company thro |

Meilleurs gains : `alpaca:465` 0→95, `alpaca:791` 5→90, `alpaca:185` 15→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +13.6 (n=30), `koala` +15.4 (n=30), `oasst` +18.6 (n=38), `selfinstruct` +8.5 (n=56), `vicuna` +16.5 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:34` | 85 → 25 | 2.2 → 1.5 | The response contains major factual errors: Bob Kane and Bill Finger created Batman, not Superman (who was created by Jerry Siegel and Joe Shuster). It also inc |
| `alpaca:804` | 72 → 35 | 9.3 → 4.0 | The review starts off well with vivid descriptions, but it cuts off abruptly mid-sentence and ends with extraneous Chinese text ('下半场请继续。'). This severe generat |
| `alpaca:646` | 60 → 25 | 2.4 → 2.0 | The candidate fails basic scheduling logic: it schedules Person 2 for 120 minutes instead of 90 minutes, writes an absurd timestamp ('2:60 pm') for Person 3, an |
| `alpaca:213` | 70 → 45 | 14.6 → 15.3 | The claim that MVC is the recommended pattern for Godot is inaccurate; Godot's design philosophy revolves around scene composition and the 'call down, signal up |
| `alpaca:628` | 60 → 35 | 1.2 → 0.8 | The candidate failed to follow the instruction to complete and rewrite the last message ('Why'). Instead of expanding the question from Speaker (+), it answered |

Meilleurs gains : `alpaca:465` 0→95, `alpaca:383` 15→95, `alpaca:658` 15→95


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +12.2 (n=30), `koala` +18.9 (n=30), `oasst` +18.3 (n=38), `selfinstruct` +6.0 (n=56), `vicuna` +15.4 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:34` | 85 → 25 | 2.2 → 1.5 | The response contains severe factual errors: Superman was created by Jerry Siegel and Joe Shuster, not Bob Kane and Bill Finger (who created Batman). Additional |
| `alpaca:804` | 72 → 30 | 9.3 → 11.6 | The candidate begins writing a competent review in English, but abruptly switches to Chinese mid-sentence and repeats content, resulting in a severe language mi |
| `alpaca:515` | 60 → 30 | 11.5 → 8.0 | The candidate completely hallucinates the Overleaf user interface in steps 3-6 and 10 (e.g., claiming there is a document settings menu to configure styles and  |
| `alpaca:665` | 95 → 68 | 8.9 → 8.2 | While the foundational math and programming topics are accurate prerequisites, the list mistakenly includes core subfields of deep learning itself (such as CNNs |
| `alpaca:628` | 60 → 35 | 1.2 → 0.7 | The candidate failed to follow the instruction: it answered the question 'Why' instead of completing and rewriting the last partial message itself (which was sp |

Meilleurs gains : `alpaca:465` 0→98, `alpaca:246` 10→88, `alpaca:383` 15→92


### arch:topo_unified_7b_gemma3n_27b_router — détail

ΔQ par sous-dataset : `helpful_base` +12.2 (n=30), `koala` +18.9 (n=30), `oasst` +19.8 (n=38), `selfinstruct` +5.8 (n=56), `vicuna` +15.7 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:34` | 85 → 25 | 2.2 → 1.5 | The response contains severe factual errors: Superman was created by Jerry Siegel and Joe Shuster, not Bob Kane and Bill Finger (who created Batman). Additional |
| `alpaca:804` | 72 → 30 | 9.3 → 11.6 | The candidate begins writing a competent review in English, but abruptly switches to Chinese mid-sentence and repeats content, resulting in a severe language mi |
| `alpaca:515` | 60 → 30 | 11.5 → 8.0 | The candidate completely hallucinates the Overleaf user interface in steps 3-6 and 10 (e.g., claiming there is a document settings menu to configure styles and  |
| `alpaca:665` | 95 → 68 | 8.9 → 8.2 | While the foundational math and programming topics are accurate prerequisites, the list mistakenly includes core subfields of deep learning itself (such as CNNs |
| `alpaca:628` | 60 → 35 | 1.2 → 0.7 | The candidate failed to follow the instruction: it answered the question 'Why' instead of completing and rewriting the last partial message itself (which was sp |

Meilleurs gains : `alpaca:465` 0→98, `alpaca:246` 10→88, `alpaca:383` 15→92


## Reproductibilité

- `baseline_qwen25_3b_holdout_fresh` : cible `model:qwen2.5:3b` , suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-01` — données : `output/moa_runs/baseline_qwen25_3b_holdout_fresh`
- `concise_3b_e2_holdout_fresh` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-01` — données : `output/moa_runs/concise_3b_e2_holdout_fresh`
- `topo_unified_v1_holdout_fresh` : cible `arch:topo_unified_category_router` , suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-02` — données : `output/moa_runs/topo_unified_v1_holdout_fresh`
- `mono_qwen25_7b_holdout_fresh` : cible `model:qwen2.5:7b` , suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-06` — données : `output/moa_runs/mono_qwen25_7b_holdout_fresh`
- `topo_unified_v2_codefix_holdout_fresh` : cible `arch:topo_unified_v2_codefix_router` , suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-01` — données : `output/moa_runs/topo_unified_v2_codefix_holdout_fresh`
- `concise_7b_e2_holdout_fresh` : cible `arch:topo_unified_category_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 520, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-04` — données : `output/moa_runs/concise_7b_e2_holdout_fresh`
- `topo_unified_7b_e2_router_holdout_fresh` : cible `arch:topo_unified_7b_e2_router` , suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-02` — données : `output/moa_runs/topo_unified_7b_e2_router_holdout_fresh`
- `topo_unified_7b_gemma3n_e2_router_holdout_fresh` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261001-03` — données : `output/moa_runs/topo_unified_7b_gemma3n_e2_router_holdout_fresh`
- `topo_unified_7b_gemma3n_27b_router_holdout_fresh` : cible `arch:topo_unified_7b_gemma3n_27b_router` , suite `holdout_fresh` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261002-01` — données : `output/moa_runs/topo_unified_7b_gemma3n_27b_router_holdout_fresh`
