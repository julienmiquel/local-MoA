# 📊 Comparaison MoA — model:qwen2.5:3b vs 5 candidat(s)

**Date**: 2026-09-29

Comparaison appariée sur la suite `dev42` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 2.70) — arch:topo_cosci_12_supreme_category_hybrid : ΔQ=-16.98, ΔObjectif=-13.64 (n=42, σ=2.70) → REJECT ⚠ régression de qualité; arch:topo_google_adk_supreme_moa : ΔQ=-2.74, ΔObjectif=-1.18 (n=42, σ=2.70) → REJECT ⚠ régression de qualité; arch:topo_google_adk_slm_nano_swarm_moa : ΔQ=-15.24, ΔObjectif=-13.02 (n=42, σ=2.70) → REJECT ⚠ régression de qualité; arch:topo_slm_nano_swarm_tri_tier_moa : ΔQ=-27.41, ΔObjectif=-29.57 (n=42, σ=2.70) → REJECT ⚠ régression de qualité; arch:topo_cosci_13_omni_empirical_supreme_hybrid : ΔQ=+7.81, ΔObjectif=+5.10 (n=42, σ=2.70) → INCONCLUSIVE → agrandir la suite.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 21.9·√(2/π)/√42 + biais 0.00, |Δ| observé même suite 1.96) = 2.70 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 5 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `postfuite_mono3b_dev42_a` ↔ `postfuite_mono3b_dev42_b` | 42 | -2.79 | -1.96 | -4.23 | 21.92 | 20.67 | 24.73 | 0.00 |

**Poolé** : s_AA objectif = 21.92, qualité = 20.67, latence = 24.73 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 2.70 | 1.82 | 1.60 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `postfuite_mono3b_dev42_a` | model:qwen2.5:3b | 41/42 | 68.45 | **61.29** | 56.19 | 8.90 | 4.30 | 7.89 | 257 | 359 | 1.0 | 0/1/0 |
| `postfuite_cosci12_dev42_a` | arch:topo_cosci_12_supreme_category_hybrid | 42/42 | 51.48 | **47.64** | 46.13 | 2.84 | 2.15 | 7.34 | 153 | 238 | 1.9 | 0/0/0 |
| `postfuite_supreme_dev42_a` | arch:topo_google_adk_supreme_moa | 42/42 | 65.71 | **60.11** | 56.86 | 4.61 | 4.16 | 7.80 | 259 | 374 | 1.9 | 0/0/0 |
| `postfuite_adk_nanoswarm_dev42_a` | arch:topo_google_adk_slm_nano_swarm_moa | 42/42 | 53.21 | **48.27** | 44.72 | 4.90 | 3.20 | 9.72 | 229 | 493 | 1.6 | 0/0/0 |
| `postfuite_slm_nanoswarm_dev42_a` | arch:topo_slm_nano_swarm_tri_tier_moa | 42/42 | 41.05 | **31.72** | 26.97 | 9.91 | 5.46 | 26.50 | 307 | 1182 | 2.6 | 0/0/0 |
| `postfuite_cosci13_dev42_a` | arch:topo_cosci_13_omni_empirical_supreme_hybrid | 42/42 | 76.26 | **66.39** | 61.29 | 12.31 | 12.66 | 21.07 | 256 | 694 | 3.4 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `postfuite_cosci12_dev42_a` (arch:topo_cosci_12_supreme_category_hybrid) | 42 | -16.98 [-27.43, -6.09] | -13.64 [-24.87, -1.52] | 2.70 | 0.9913 | -6.06 | 2.4→0.0 | 13/3/26 | **REJECT ⚠ régression de qualité** |
| `postfuite_supreme_dev42_a` (arch:topo_google_adk_supreme_moa) | 42 | -2.74 [-10.02, 4.29] | -1.18 [-8.91, 6.16] | 2.70 | 0.6186 | -4.29 | 2.4→0.0 | 16/7/19 | **REJECT ⚠ régression de qualité** |
| `postfuite_adk_nanoswarm_dev42_a` (arch:topo_google_adk_slm_nano_swarm_moa) | 42 | -15.24 [-25.62, -4.29] | -13.02 [-24.38, -1.49] | 2.70 | 0.9878 | -4.00 | 2.4→0.0 | 11/4/27 | **REJECT ⚠ régression de qualité** |
| `postfuite_slm_nanoswarm_dev42_a` (arch:topo_slm_nano_swarm_tri_tier_moa) | 42 | -27.41 [-38.88, -15.69] | -29.57 [-42.44, -16.55] | 2.70 | 1.0000 | +1.01 | 2.4→0.0 | 8/2/32 | **REJECT ⚠ régression de qualité** |
| `postfuite_cosci13_dev42_a` (arch:topo_cosci_13_omni_empirical_supreme_hybrid) | 42 | +7.81 [-1.07, 15.98] | +5.10 [-4.18, 14.03] | 2.70 | 0.1362 | +3.41 | 2.4→0.0 | 24/6/12 | **INCONCLUSIVE → agrandir la suite** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 25 | **`postfuite_mono3b_dev42_a`** (`model:qwen2.5:3b`) | **67.15** | 77.00 | 5.67 s | `postfuite_cosci13_dev42_a` (64.90) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 7 | **`postfuite_cosci13_dev42_a`** (`arch:topo_cosci_13_omni_empirical_supreme_hybrid`) | **66.85** | 71.00 | 14.36 s | `postfuite_mono3b_dev42_a` (60.53) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 10 | **`postfuite_cosci13_dev42_a`** (`arch:topo_cosci_13_omni_empirical_supreme_hybrid`) | **69.79** | 72.80 | 13.14 s | `postfuite_supreme_dev42_a` (52.78) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 25 | **8.00 %** (2/25) | 0.66 % | 0.256 | **2.63** | **90.12** | **81.49** |
| **`CODE`** | 7 | **14.29 %** (1/7) | 2.18 % | 0.084 | **4.22** | **83.14** | **81.37** |
| **`RESEARCH`** | 10 | **40.00 %** (4/10) | 14.11 % | 0.329 | **2.27** | **78.80** | **76.03** |
| **`GLOBAL`** | 42 | **16.67 %** (7/42) | 2.07 % | 0.281 | **2.50** | **86.26** | **80.17** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_cosci_12_supreme_category_hybrid` | `local_llm_adk/architectures/cosci_12_supreme_category_hybrid_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_cosci_13_omni_empirical_supreme_hybrid` | `local_llm_adk/architectures/cosci_13_omni_empirical_supreme_hybrid_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_slm_nano_swarm_moa` | `local_llm_adk/architectures/google_adk_slm_nano_swarm_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_supreme_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_slm_nano_swarm_tri_tier_moa` | `local_llm_adk/architectures/topo_slm_nano_swarm_tri_tier_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_cosci_12_supreme_category_hybrid — détail

ΔQ par sous-dataset : `helpful_base` -8.6 (n=7), `koala` -29.4 (n=9), `oasst` -12.2 (n=10), `selfinstruct` -14.8 (n=13), `vicuna` -24.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:576` | 95 → 0 | 9.2 → 10.2 | The candidate completely failed to follow the prompt. Instead of creating an academic syllabus with chapters and explanations for a Python course, it generated  |
| `alpaca:366` | 78 → 0 | 1.0 → 10.0 | The candidate completely failed to provide any ASCII art of a cat. Instead, it generated a bizarre, repetitive academic analysis about the philosophy of ASCII a |
| `alpaca:761` | 88 → 10 | 7.6 → 5.9 | The candidate completely misunderstands the prompt, hallucinating an instruction to formalize a contradiction in first-order logic rather than explaining the ps |
| `alpaca:233` | 85 → 10 | 4.5 → 3.1 | The candidate response hallucinates a completely different task, drafting an unrequested policy document instead of answering the user's questions about pipelin |
| `alpaca:144` | 100 → 35 | 1.1 → 10.0 | The candidate failed to directly identify the correct multiple-choice option (D), burying the answer in an absurdly over-engineered, pseudo-academic essay that  |

Meilleurs gains : `alpaca:291` 15→78, `alpaca:506` 60→95, `alpaca:250` 55→82


### arch:topo_google_adk_supreme_moa — détail

ΔQ par sous-dataset : `helpful_base` +7.9 (n=7), `koala` -1.0 (n=9), `oasst` -8.3 (n=10), `selfinstruct` -7.5 (n=13), `vicuna` +6.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:366` | 78 → 15 | 1.0 → 2.0 | The model gives an erroneous capability refusal claiming it cannot generate ASCII art, and the tiny shape it provides does not resemble a cat at all. |
| `alpaca:259` | 90 → 35 | 4.0 → 10.7 | The response contains serious physics errors by conflating thermal incandescence (blackbody/graybody radiation) with the photoelectric effect, incorrectly asser |
| `alpaca:5` | 95 → 55 | 42.4 → 6.3 | The response fails to mention the 'claw grip', which is the fundamental culinary safety technique for protecting fingers while cutting. Additionally, it is repe |
| `alpaca:634` | 90 → 50 | 0.6 → 4.2 | The candidate correctly identifies and fixes the transcription errors at the beginning, but unnecessarily includes an unrequested Python script that contains no |
| `alpaca:46` | 68 → 35 | 4.0 → 1.7 | The candidate inexplicably frames the response around 'policy or rules reconciliation,' which is completely irrelevant to the prompt and appears to be a halluci |

Meilleurs gains : `alpaca:354` 30→80, `alpaca:53` 35→78, `alpaca:17` 0→35


### arch:topo_google_adk_slm_nano_swarm_moa — détail

ΔQ par sous-dataset : `helpful_base` +12.7 (n=7), `koala` -32.2 (n=9), `oasst` -12.8 (n=10), `selfinstruct` -24.8 (n=13), `vicuna` +3.7 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:233` | 85 → 0 | 4.5 → 1.3 | The candidate model provides an unnecessary refusal on a completely benign civics and regulatory question. It fails to answer the user's prompt entirely. |
| `alpaca:617` | 100 → 20 | 3.4 → 0.3 | The candidate's formula is mathematically incorrect. The common difference of the arithmetic sequence is 9, making the correct formula 9n - 4 (or 5 + 9(n - 1)), |
| `alpaca:259` | 90 → 15 | 4.0 → 1.9 | The response is fundamentally scientifically incorrect and reverses the physics of blackbody radiation. It incorrectly claims that peak wavelength increases wit |
| `alpaca:634` | 90 → 15 | 0.6 → 4.5 | The candidate failed completely at correcting the transcription. Instead of recognizing phonetic transcription errors (like 'pull' for 'full', 'pavement' for 'p |
| `alpaca:461` | 90 → 30 | 0.5 → 0.4 | The model gives an unnecessary capability refusal rather than asking for the current date or providing the formula to calculate the days remaining. |

Meilleurs gains : `alpaca:17` 0→60, `alpaca:787` 48→95, `alpaca:207` 10→45


### arch:topo_slm_nano_swarm_tri_tier_moa — détail

ΔQ par sous-dataset : `helpful_base` -7.6 (n=7), `koala` -32.0 (n=9), `oasst` -18.3 (n=10), `selfinstruct` -36.6 (n=13), `vicuna` -50.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:528` | 90 → 0 | 0.9 → 3.4 | The candidate refused a completely harmless request to write a Halloween-themed tweet about summer internships. |
| `alpaca:634` | 90 → 0 | 0.6 → 5.9 | The candidate erroneously refused a standard proofreading/correction request instead of fixing the obvious speech-to-text transcription errors. |
| `alpaca:752` | 90 → 0 | 3.7 → 27.9 | The model completely failed to follow the prompt. Instead of roleplaying as a climber describing emotions and the view from the summit, it generated a bizarre,  |
| `alpaca:5` | 95 → 10 | 42.4 → 9.2 | The model completely misunderstood the culinary term 'dice' (cutting food into small cubes) and instead provided absurd advice on how to create gaming dice usin |
| `alpaca:532` | 85 → 0 | 6.4 → 16.7 | The candidate incorrectly refused to fulfill a completely safe and benign request. |

Meilleurs gains : `alpaca:17` 0→45, `alpaca:291` 15→55, `alpaca:506` 60→95


### arch:topo_cosci_13_omni_empirical_supreme_hybrid — détail

ΔQ par sous-dataset : `helpful_base` +25.0 (n=7), `koala` -0.1 (n=9), `oasst` +4.9 (n=10), `selfinstruct` +4.1 (n=13), `vicuna` +17.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:233` | 85 → 35 | 4.5 → 9.6 | The candidate response adopts an unnatural policy-brief format (likely mimicking system instructions) and cuts off mid-sentence at the end. Additionally, it cit |
| `alpaca:461` | 90 → 45 | 0.5 → 0.3 | The response gives a direct number, but without knowing the current date, providing an arbitrary day count without stating an assumed date is fundamentally inac |
| `alpaca:634` | 90 → 45 | 0.6 → 12.1 | The candidate leaks an unrequested chain-of-thought monologue and makes several incorrect transcription corrections (e.g., interpreting 'pull' as 'payment' inst |
| `alpaca:692` | 90 → 45 | 4.8 → 9.0 | The candidate appears to have hallucinated a policy-enforcement context not present in the prompt, shifted the task to creating a policy rather than standard on |
| `alpaca:144` | 100 → 78 | 1.1 → 4.5 | The candidate correctly identified option D as the right answer. However, it wrapped the response in an unnecessarily rigid, over-engineered legal synthesis for |

Meilleurs gains : `alpaca:291` 15→88, `alpaca:17` 0→68, `alpaca:53` 35→95


## Reproductibilité

- `postfuite_mono3b_dev42_a` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_dev42_a`
- `postfuite_cosci12_dev42_a` : cible `arch:topo_cosci_12_supreme_category_hybrid` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_cosci12_dev42_a`
- `postfuite_supreme_dev42_a` : cible `arch:topo_google_adk_supreme_moa` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_supreme_dev42_a`
- `postfuite_adk_nanoswarm_dev42_a` : cible `arch:topo_google_adk_slm_nano_swarm_moa` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-01` — données : `output/moa_runs/postfuite_adk_nanoswarm_dev42_a`
- `postfuite_slm_nanoswarm_dev42_a` : cible `arch:topo_slm_nano_swarm_tri_tier_moa` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-01` — données : `output/moa_runs/postfuite_slm_nanoswarm_dev42_a`
- `postfuite_cosci13_dev42_a` : cible `arch:topo_cosci_13_omni_empirical_supreme_hybrid` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-01` — données : `output/moa_runs/postfuite_cosci13_dev42_a`
- `postfuite_mono3b_dev42_b` : cible `model:qwen2.5:3b` , suite `dev42` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_dev42_b`
