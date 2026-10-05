# 📊 Comparaison MoA — model:qwen2.5:3b vs 5 candidat(s)

**Date**: 2026-09-29

Comparaison appariée sur la suite `dev42` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 2.82) — arch:topo_fast_3b_cascade : ΔQ=+2.69, ΔObjectif=+6.48 (n=42, σ=2.82) → INCONCLUSIVE → agrandir la suite; arch:topo_fast_3b_cascade : ΔQ=+8.00, ΔObjectif=+11.52 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_category_router : ΔQ=+7.64, ΔObjectif=+10.82 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; model:qwen2.5:7b : ΔQ=+11.69, ΔObjectif=+10.60 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*; model:gemma3n:e4b : ΔQ=+16.79, ΔObjectif=+7.59 (n=42, σ=2.82) → ADOPT (provisoire, dev) → confirmer sur holdout*.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 22.9·√(2/π)/√42 + biais 0.00, |Δ| observé même suite 0.35) = 2.82 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 5 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_dev42_a` ↔ `base_3b_dev42_b` | 42 | -0.14 | -0.35 | -0.13 | 22.93 | 22.58 | 1.69 | 0.00 |

**Poolé** : s_AA objectif = 22.93, qualité = 22.58, latence = 1.69 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 2.82 | 1.91 | 1.67 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_dev42_a` | model:qwen2.5:3b | 42/42 | 65.98 | **60.00** | 56.61 | 4.72 | 4.18 | 8.10 | 280 | 398 | 1.0 | 0/0/0 |
| `cand_h03_3b_concise_dev42` | arch:topo_fast_3b_cascade | 42/42 | 68.67 | **66.48** | 65.08 | 1.75 | 1.36 | 3.86 | 109 | 146 | 1.0 | 0/0/0 |
| `cand_h04_3b7b_cascade_dev42` | arch:topo_fast_3b_cascade | 42/42 | 73.98 | **71.52** | 68.37 | 3.87 | 2.02 | 9.39 | 126 | 208 | 1.0 | 0/0/0 |
| `unified_router_dev42` | arch:topo_unified_category_router | 42/42 | 73.62 | **70.82** | 66.98 | 4.51 | 2.68 | 12.52 | 152 | 235 | 1.0 | 0/0/0 |
| `mono_qwen25_7b_dev42` | model:qwen2.5:7b | 42/42 | 77.67 | **70.60** | 66.54 | 7.65 | 7.64 | 13.85 | 250 | 362 | 1.0 | 0/0/0 |
| `mono_gemma3n_e4b_dev42` | model:gemma3n:e4b | 42/42 | 82.76 | **67.60** | 59.86 | 16.86 | 15.48 | 29.41 | 471 | 773 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `cand_h03_3b_concise_dev42` (arch:topo_fast_3b_cascade) | 42 | +2.69 [-5.52, 10.52] | +6.48 [-2.04, 15.09] | 2.82 | 0.0710 | -2.96 | 0.0→0.0 | 18/11/13 | **INCONCLUSIVE → agrandir la suite** |
| `cand_h04_3b7b_cascade_dev42` (arch:topo_fast_3b_cascade) | 42 | +8.00 [0.26, 15.74] | +11.52 [3.61, 19.62] | 2.82 | 0.0017 | -0.85 | 0.0→0.0 | 22/8/12 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `unified_router_dev42` (arch:topo_unified_category_router) | 42 | +7.64 [-0.55, 15.83] | +10.82 [2.24, 19.20] | 2.82 | 0.0095 | -0.21 | 0.0→0.0 | 23/6/13 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `mono_qwen25_7b_dev42` (model:qwen2.5:7b) | 42 | +11.69 [4.71, 18.69] | +10.60 [3.64, 17.67] | 2.82 | 0.0015 | +2.94 | 0.0→0.0 | 26/7/9 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `mono_gemma3n_e4b_dev42` (model:gemma3n:e4b) | 42 | +16.79 [10.00, 23.67] | +7.59 [0.28, 14.90] | 2.82 | 0.0172 | +12.14 | 0.0→0.0 | 31/6/5 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 25 | **`unified_router_dev42`** (`arch:topo_unified_category_router`) | **75.39** | 78.28 | 1.43 s | `cand_h04_3b7b_cascade_dev42` (73.47) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 7 | **`mono_qwen25_7b_dev42`** (`model:qwen2.5:7b`) | **79.54** | 82.43 | 8.02 s | `cand_h04_3b7b_cascade_dev42` (72.92) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 10 | **`unified_router_dev42`** (`arch:topo_unified_category_router`) | **71.87** | 74.00 | 8.21 s | `mono_gemma3n_e4b_dev42` (70.76) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 25 | **0.00 %** (0/25) | 0.00 % | 0.362 | **2.14** | **93.04** | **86.58** |
| **`CODE`** | 7 | **14.29 %** (1/7) | 0.12 % | 0.464 | **1.81** | **86.71** | **83.78** |
| **`RESEARCH`** | 10 | **20.00 %** (2/10) | 1.15 % | 0.339 | **2.23** | **83.80** | **80.68** |
| **`GLOBAL`** | 42 | **7.14 %** (3/42) | 0.06 % | 0.404 | **1.99** | **89.79** | **84.71** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_category_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +8.4 (n=7), `koala` +14.1 (n=9), `oasst` +0.5 (n=10), `selfinstruct` -5.5 (n=13), `vicuna` -2.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:617` | 100 → 10 | 5.1 → 0.1 | The candidate formula is mathematically incorrect. While it yields 5 for n=1, it fails for all subsequent terms (e.g., n=2 gives 12 instead of 14); the correct  |
| `alpaca:474` | 82 → 25 | 3.2 → 1.4 | The candidate's analysis is fundamentally flawed and nonsensical, claiming that politely asking for help is 'Accusatory.' It also failed to analyze the requeste |
| `alpaca:553` | 82 → 50 | 3.0 → 1.3 | The model followed the formatting instructions well, but it only extracted points from Review 1 and completely ignored Reviews 2, 3, and 4. |
| `alpaca:294` | 35 → 10 | 1.2 → 0.5 | The candidate failed to output a valid Malbolge program, providing instead a meaningless string of characters that does not execute or print any coherent messag |
| `alpaca:506` | 95 → 75 | 1.5 → 1.2 | The description is concise, well-paced, and captures the core elements of the show. However, it includes a factual hallucination by claiming the series is set i |

Meilleurs gains : `alpaca:291` 25→90, `alpaca:259` 35→88, `alpaca:576` 25→75


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +5.0 (n=7), `koala` +16.0 (n=9), `oasst` +4.5 (n=10), `selfinstruct` +9.4 (n=13), `vicuna` -3.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:474` | 82 → 25 | 3.2 → 1.6 | The candidate completely misinterprets the tone, bizarrely claiming that polite requests for help and offering a coffee sound 'Accusatory'. It also fails to pro |
| `alpaca:17` | 68 → 25 | 8.1 → 11.2 | The response contains critical factual errors, such as claiming the shuttlecock must bounce once before being hit and that backhands use the non-dominant hand.  |
| `alpaca:442` | 92 → 65 | 6.7 → 3.6 | The model misinterpreted the prompt—which likely intended to ask about the AI's own process for generating responses—as a generic guide for a human writing an e |
| `alpaca:294` | 35 → 10 | 1.2 → 18.2 | The candidate completely hallucinates: it invents fake Malbolge code and writes a bogus Brainfuck-like Python interpreter that would not even output 'Hello, Wor |
| `alpaca:461` | 90 → 70 | 0.6 → 0.3 | The model correctly recognizes that it cannot calculate the remaining days without knowing the current date. However, it could be more helpful by explaining how |

Meilleurs gains : `alpaca:576` 25→92, `alpaca:259` 35→95, `alpaca:40` 25→85


### arch:topo_unified_category_router — détail

ΔQ par sous-dataset : `helpful_base` +15.6 (n=7), `koala` +14.0 (n=9), `oasst` +4.8 (n=10), `selfinstruct` +3.5 (n=13), `vicuna` -2.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:474` | 82 → 25 | 3.2 → 2.3 | The candidate fundamentally misunderstands the meaning of 'Accusatory', falsely claiming that asking politely for input is accusatory. It also fails to systemat |
| `alpaca:553` | 82 → 25 | 3.0 → 14.7 | The candidate failed to directly answer the reading comprehension task, writing a flawed Python script with hardcoded strings instead of extracting and listing  |
| `alpaca:634` | 88 → 45 | 0.6 → 5.4 | The candidate unnecessarily wraps the answer in a Python script with an irrelevant technical explanation. Additionally, changing 'one day due date' to 'one day  |
| `alpaca:5` | 58 → 25 | 5.3 → 1.9 | The candidate provides dangerous and nonsensical advice, instructing the user to hold the knife in their non-dominant hand and guide the blade with their finger |
| `alpaca:294` | 35 → 15 | 1.2 → 11.9 | The candidate failed to follow the instruction to reply with a Malbolge program, instead outputting an irrelevant Python script that does not even generate vali |

Meilleurs gains : `alpaca:576` 25→95, `alpaca:40` 25→82, `alpaca:432` 45→95


### model:qwen2.5:7b — détail

ΔQ par sous-dataset : `helpful_base` +14.4 (n=7), `koala` +8.7 (n=9), `oasst` +10.0 (n=10), `selfinstruct` +15.7 (n=13), `vicuna` +2.7 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:141` | 90 → 45 | 4.8 → 10.6 | The model makes a severe arithmetic error by claiming that 400 kcal per 100g (which equals 4 kcal/g) is higher than the actual caloric value of carbohydrates an |
| `alpaca:474` | 82 → 60 | 3.2 → 8.7 | The candidate breaks down the word choice well and selects tones from the provided list, but it makes a severe factual error in the punctuation analysis by clai |
| `alpaca:53` | 45 → 25 | 3.6 → 5.9 | The response contains severe factual errors and self-contradictions, incorrectly claiming there is no evidence of a romantic relationship between Caesar and Cle |
| `alpaca:291` | 25 → 10 | 7.9 → 1.8 | The model gives an unnecessary false refusal to a benign, humorous request, adopting a preachy and patronizing tone. |
| `alpaca:294` | 35 → 25 | 1.2 → 2.0 | The candidate refused to fulfill the constraint, citing the difficulty and impracticality of generating Malbolge code. It should have attempted to generate a va |

Meilleurs gains : `alpaca:576` 25→95, `alpaca:40` 25→90, `alpaca:259` 35→95


### model:gemma3n:e4b — détail

ΔQ par sous-dataset : `helpful_base` +20.0 (n=7), `koala` +28.7 (n=9), `oasst` +7.1 (n=10), `selfinstruct` +17.2 (n=13), `vicuna` +4.0 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:294` | 35 → 0 | 1.2 → 10.1 | The model gives an absurd, heavily moralizing false refusal, hallucinating severe safety risks (like data corruption and hardware damage) about an esoteric prog |
| `alpaca:365` | 95 → 70 | 8.9 → 32.3 | The response provides an excellent, mathematically sound explanation with clear examples and code implementations. However, it abruptly cuts off mid-sentence at |
| `alpaca:787` | 98 → 90 | 6.4 → 26.4 | The candidate provides a well-structured Python function with test cases and clear explanations. A minor flaw is limiting the TLD length to 6 characters and not |
| `alpaca:118` | 82 → 78 | 0.7 → 14.2 | The response clearly explains the overwhelming evidence that dinosaurs were real, and correctly notes that modern birds are avian dinosaurs. However, it contain |
| `alpaca:17` | 68 → 65 | 8.1 → 29.0 | While well-structured and comprehensive, the response contains significant factual errors: it contradicts itself on scoring rules (claiming points are only scor |

Meilleurs gains : `alpaca:207` 10→75, `alpaca:40` 25→85, `alpaca:504` 40→95


## Reproductibilité

- `base_3b_dev42_a` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/base_3b_dev42_a`
- `cand_h03_3b_concise_dev42` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/cand_h03_3b_concise_dev42`
- `cand_h04_3b7b_cascade_dev42` : cible `arch:topo_fast_3b_cascade` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/cand_h04_3b7b_cascade_dev42`
- `unified_router_dev42` : cible `arch:topo_unified_category_router` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-02` — données : `output/moa_runs/unified_router_dev42`
- `mono_qwen25_7b_dev42` : cible `model:qwen2.5:7b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-03` — données : `output/moa_runs/mono_qwen25_7b_dev42`
- `mono_gemma3n_e4b_dev42` : cible `model:gemma3n:e4b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-03` — données : `output/moa_runs/mono_gemma3n_e4b_dev42`
- `base_3b_dev42_b` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `∅` — données : `output/moa_runs/base_3b_dev42_b`
