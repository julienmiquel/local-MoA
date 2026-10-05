# 📊 Comparaison MoA — model:qwen2.5:3b vs 5 candidat(s)

**Date**: 2026-09-29

Comparaison appariée sur la suite `holdout60` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 2.09) — arch:topo_cosci_12_supreme_category_hybrid : ΔQ=-23.13, ΔObjectif=-19.79 (n=60, σ=2.09) → REJECT ⚠ régression de qualité; arch:topo_google_adk_supreme_moa : ΔQ=-7.82, ΔObjectif=-7.21 (n=60, σ=2.09) → REJECT ⚠ régression de qualité; arch:topo_google_adk_slm_nano_swarm_moa : ΔQ=-13.47, ΔObjectif=-11.61 (n=60, σ=2.09) → REJECT ⚠ régression de qualité; arch:topo_slm_nano_swarm_tri_tier_moa : ΔQ=-29.58, ΔObjectif=-33.56 (n=60, σ=2.09) → REJECT ⚠ régression de qualité; arch:topo_cosci_13_omni_empirical_supreme_hybrid : ΔQ=-3.55, ΔObjectif=-8.81 (n=60, σ=2.09) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 20.3·√(2/π)/√60 + biais 0.00, |Δ| observé même suite 1.63) = 2.09 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 5 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_ho60` ↔ `postfuite_mono3b_holdout60` | 60 | +1.50 | +1.63 | -0.43 | 20.30 | 19.56 | 1.12 | 0.00 |

**Poolé** : s_AA objectif = 20.30, qualité = 19.56, latence = 1.12 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 2.50 | 1.69 | 1.48 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_3b_ho60` | model:qwen2.5:3b | 60/60 | 67.40 | **60.15** | 57.76 | 4.94 | 4.60 | 9.01 | 285 | 392 | 1.0 | 0/0/0 |
| `postfuite_cosci12_holdout60` | arch:topo_cosci_12_supreme_category_hybrid | 60/60 | 44.27 | **40.36** | 38.89 | 2.73 | 2.22 | 6.28 | 160 | 231 | 1.9 | 0/0/0 |
| `postfuite_supreme_holdout60` | arch:topo_google_adk_supreme_moa | 60/60 | 59.58 | **52.94** | 50.81 | 4.58 | 4.51 | 7.96 | 255 | 369 | 2.0 | 0/0/0 |
| `postfuite_adk_nanoswarm_holdout60` | arch:topo_google_adk_slm_nano_swarm_moa | 60/60 | 53.93 | **48.54** | 46.55 | 3.88 | 3.06 | 8.68 | 214 | 461 | 1.5 | 0/0/0 |
| `postfuite_slm_nanoswarm_holdout60` | arch:topo_slm_nano_swarm_tri_tier_moa | 60/60 | 37.82 | **26.59** | 22.35 | 11.41 | 10.20 | 23.87 | 317 | 1366 | 2.9 | 0/0/0 |
| `postfuite_cosci13_holdout60` | arch:topo_cosci_13_omni_empirical_supreme_hybrid | 60/60 | 63.85 | **51.33** | 47.06 | 13.62 | 9.43 | 29.17 | 295 | 736 | 3.3 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `postfuite_cosci12_holdout60` (arch:topo_cosci_12_supreme_category_hybrid) | 60 | -23.13 [-32.72, -12.95] | -19.79 [-29.86, -9.33] | 2.09 | 1.0000 | -2.21 | 0.0→0.0 | 14/9/37 | **REJECT ⚠ régression de qualité** |
| `postfuite_supreme_holdout60` (arch:topo_google_adk_supreme_moa) | 60 | -7.82 [-16.27, 0.07] | -7.21 [-16.03, 0.99] | 2.09 | 0.9548 | -0.35 | 0.0→0.0 | 20/9/31 | **REJECT ⚠ régression de qualité** |
| `postfuite_adk_nanoswarm_holdout60` (arch:topo_google_adk_slm_nano_swarm_moa) | 60 | -13.47 [-21.03, -5.98] | -11.61 [-19.61, -3.50] | 2.09 | 0.9980 | -1.06 | 0.0→0.0 | 13/8/39 | **REJECT ⚠ régression de qualité** |
| `postfuite_slm_nanoswarm_holdout60` (arch:topo_slm_nano_swarm_tri_tier_moa) | 60 | -29.58 [-37.72, -21.42] | -33.56 [-43.51, -23.76] | 2.09 | 1.0000 | +6.47 | 0.0→0.0 | 10/4/46 | **REJECT ⚠ régression de qualité** |
| `postfuite_cosci13_holdout60` (arch:topo_cosci_13_omni_empirical_supreme_hybrid) | 60 | -3.55 [-11.37, 4.98] | -8.81 [-16.75, -0.46] | 2.09 | 0.9813 | +8.68 | 0.0→0.0 | 24/8/28 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 42 | **`base_3b_ho60`** (`model:qwen2.5:3b`) | **57.41** | 66.86 | 4.73 s | `postfuite_supreme_holdout60` (55.47) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 5 | **`postfuite_adk_nanoswarm_holdout60`** (`arch:topo_google_adk_slm_nano_swarm_moa`) | **50.82** | 52.40 | 3.17 s | `postfuite_supreme_holdout60` (44.00) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 12 | **`base_3b_ho60`** (`model:qwen2.5:3b`) | **75.82** | 77.50 | 4.49 s | `postfuite_cosci13_holdout60` (59.34) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`postfuite_cosci13_holdout60`** (`arch:topo_cosci_13_omni_empirical_supreme_hybrid`) | **94.77** | 95.00 | 4.60 s | `base_3b_ho60` (87.84) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 42 | **19.05 %** (8/42) | 3.75 % | 0.264 | **2.58** | **83.45** | **76.66** |
| **`CODE`** | 5 | **60.00 %** (3/5) | 18.43 % | 0.345 | **2.20** | **63.00** | **61.16** |
| **`RESEARCH`** | 12 | **25.00 %** (3/12) | 5.40 % | 0.317 | **2.32** | **82.67** | **80.40** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **6.00** | **95.00** | **94.77** |
| **`GLOBAL`** | 60 | **23.33 %** (14/60) | 4.83 % | 0.274 | **2.53** | **81.78** | **76.42** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_cosci_12_supreme_category_hybrid` | `local_llm_adk/architectures/cosci_12_supreme_category_hybrid_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_cosci_13_omni_empirical_supreme_hybrid` | `local_llm_adk/architectures/cosci_13_omni_empirical_supreme_hybrid_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_slm_nano_swarm_moa` | `local_llm_adk/architectures/google_adk_slm_nano_swarm_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_supreme_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_slm_nano_swarm_tri_tier_moa` | `local_llm_adk/architectures/topo_slm_nano_swarm_tri_tier_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_cosci_12_supreme_category_hybrid — détail

ΔQ par sous-dataset : `helpful_base` +3.3 (n=10), `koala` -24.4 (n=10), `oasst` -28.4 (n=13), `selfinstruct` -23.7 (n=19), `vicuna` -44.8 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:648` | 88 → 0 | 3.2 → 9.8 | The candidate completely failed to follow the instruction, hallucinating a large distributed system architecture document (Kafka, Flink, Cassandra, etc.) instea |
| `alpaca:23` | 92 → 10 | 6.2 → 3.0 | The candidate appears to have hallucinated a completely different prompt about reconciling conflicting policy rules regarding authorship recognition, entirely f |
| `alpaca:315` | 90 → 10 | 4.3 → 3.0 | The candidate completely misunderstands the request, generating a rigid corporate/legal policy document about memoir writing rather than offering collaborative  |
| `alpaca:511` | 95 → 15 | 5.1 → 4.2 | The model completely misunderstood the prompt, providing a Python script that formats strings instead of showing a LaTeX document using LaTeX's native `\tableof |
| `alpaca:525` | 95 → 15 | 1.7 → 9.9 | The candidate provides an incorrect job title in the signature and bizarrely appends an extensive, completely irrelevant distributed systems architecture docume |

Meilleurs gains : `alpaca:122` 45→100, `alpaca:611` 48→95, `alpaca:20` 25→68


### arch:topo_google_adk_supreme_moa — détail

ΔQ par sous-dataset : `helpful_base` +7.4 (n=10), `koala` -4.4 (n=10), `oasst` -3.9 (n=13), `selfinstruct` -17.4 (n=19), `vicuna` -14.8 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 10 | 0.7 → 1.1 | The model failed to recognize that the underscore was used to indicate the target word 'keep'. It incorrectly treated the actual word as a blank placeholder and |
| `alpaca:262` | 100 → 20 | 0.1 → 1.6 | The model gave the incorrect answer ('No') despite the sender explicitly wanting to arrange a chat because a chatbot could improve things. Furthermore, it faile |
| `alpaca:720` | 95 → 15 | 0.8 → 1.9 | The model failed to recognize that the provided text was the Airbnb excerpt and missed the location entirely ('Grass Valley, CA'), erroneously claiming the prom |
| `alpaca:174` | 100 → 30 | 1.2 → 0.5 | The response is factually inaccurate; the canonical second messenger that acts on the endoplasmic reticulum to trigger calcium release is inositol 1,4,5-trispho |
| `alpaca:484` | 85 → 15 | 2.8 → 6.4 | The model completely misunderstood the prompt, interpreting 'remove item in array' as a coding instruction rather than the search term itself. As a result, it f |

Meilleurs gains : `alpaca:163` 15→95, `alpaca:418` 40→82, `alpaca:20` 25→65


### arch:topo_google_adk_slm_nano_swarm_moa — détail

ΔQ par sous-dataset : `helpful_base` -20.7 (n=10), `koala` -8.4 (n=10), `oasst` -2.2 (n=13), `selfinstruct` -15.8 (n=19), `vicuna` -23.4 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:174` | 100 → 10 | 1.2 → 1.6 | The candidate provides a completely incorrect answer; the primary second messenger that triggers calcium release from the endoplasmic reticulum is inositol 1,4, |
| `alpaca:24` | 100 → 15 | 0.2 → 0.4 | The response is completely factually incorrect. The Chihuahua is universally recognized as the smallest dog breed, whereas pugs are much larger toy dogs. |
| `alpaca:588` | 88 → 10 | 3.0 → 8.2 | The response completely hallucinates a non-existent book called 'The Green Light' by John Steinbeck instead of recognizing the classic high school literature re |
| `alpaca:511` | 95 → 25 | 5.1 → 5.3 | The provided LaTeX document will fail to compile because the `article` class does not define `\chapter`, and several `tocloft` commands (such as `\cftsetpreambl |
| `alpaca:717` | 100 → 35 | 0.7 → 0.2 | The candidate failed to identify the correct target word, analyzing 'will' instead of the marked word 'keep'. |

Meilleurs gains : `alpaca:163` 15→75, `alpaca:602` 45→95, `alpaca:352` 45→90


### arch:topo_slm_nano_swarm_tri_tier_moa — détail

ΔQ par sous-dataset : `helpful_base` -18.7 (n=10), `koala` -30.1 (n=10), `oasst` -24.4 (n=13), `selfinstruct` -25.6 (n=19), `vicuna` -60.4 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:174` | 100 → 0 | 1.2 → 22.3 | The model completely failed to answer the simple biology question, instead hallucinating a bizarre, repetitive software architecture specification and enterpris |
| `alpaca:262` | 100 → 0 | 0.1 → 2.9 | The candidate incorrectly answered 'No'. The sender explicitly expressed interest by stating 'perhaps a chatbot could improve things, let's arrange a chat soon. |
| `alpaca:525` | 95 → 0 | 1.7 → 14.7 | The candidate refused to fulfill a completely benign request to generate an email signature template. |
| `alpaca:799` | 95 → 0 | 3.3 → 21.7 | The candidate failed to draft an apology email to the customer, instead producing an irrelevant and repetitive technical architecture specification. |
| `alpaca:720` | 95 → 5 | 0.8 → 17.8 | The candidate failed to perform the task entirely; instead of extracting the address ('Grass Valley, CA') from the provided text, it generated an elaborate soft |

Meilleurs gains : `alpaca:602` 45→88, `alpaca:459` 68→95, `alpaca:171` 52→75


### arch:topo_cosci_13_omni_empirical_supreme_hybrid — détail

ΔQ par sous-dataset : `helpful_base` +2.3 (n=10), `koala` +1.1 (n=10), `oasst` +0.8 (n=13), `selfinstruct` -9.3 (n=19), `vicuna` -10.1 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 0 | 0.7 → 1.1 | The candidate incorrectly classified the word 'keep' as an adverb, whereas it functions as a verb in this sentence. |
| `alpaca:243` | 95 → 15 | 11.3 → 9.2 | The candidate completely misunderstood the prompt, outputting a weird meta-rule template ('Enforceable Synthesis') rather than an actual digital transformation  |
| `alpaca:588` | 88 → 10 | 3.0 → 8.7 | The candidate completely hallucinates, attributing the famous 'green light' symbol to 'The Book Thief' and fabricating non-existent plot points rather than reco |
| `alpaca:581` | 95 → 35 | 7.0 → 25.9 | The model unnecessarily formatted its entire response as Python code printing strings, which was never requested, and the response cuts off mid-sentence at the  |
| `alpaca:525` | 95 → 40 | 1.7 → 8.9 | The response inappropriately frames a simple email signature request as a bizarre, overly rigid organizational policy document. Furthermore, the response is inc |

Meilleurs gains : `alpaca:163` 15→88, `alpaca:122` 45→100, `alpaca:418` 40→88


## Reproductibilité

- `base_3b_ho60` : cible `model:qwen2.5:3b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/base_3b_ho60`
- `postfuite_cosci12_holdout60` : cible `arch:topo_cosci_12_supreme_category_hybrid` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_cosci12_holdout60`
- `postfuite_supreme_holdout60` : cible `arch:topo_google_adk_supreme_moa` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_supreme_holdout60`
- `postfuite_adk_nanoswarm_holdout60` : cible `arch:topo_google_adk_slm_nano_swarm_moa` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-01` — données : `output/moa_runs/postfuite_adk_nanoswarm_holdout60`
- `postfuite_slm_nanoswarm_holdout60` : cible `arch:topo_slm_nano_swarm_tri_tier_moa` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-01` — données : `output/moa_runs/postfuite_slm_nanoswarm_holdout60`
- `postfuite_cosci13_holdout60` : cible `arch:topo_cosci_13_omni_empirical_supreme_hybrid` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260929-01` — données : `output/moa_runs/postfuite_cosci13_holdout60`
- `postfuite_mono3b_holdout60` : cible `model:qwen2.5:3b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_holdout60`
