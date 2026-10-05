# 📊 Confirmation Holdout Scellé (n=60) — Objectif par Catégorie, Co-Défaillance & Bruit A/A Mesuré

**Date**: 2026-09-29

Comparaison appariée sur la suite `holdout60` contre la baseline `model:qwen2.5:3b` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 2.09) — arch:topo_fast_3b_cascade : ΔQ=+3.40, ΔObjectif=+8.26 (n=60, σ=2.09) → ADOPT; arch:topo_fast_3b_cascade : ΔQ=+5.35, ΔObjectif=+9.98 (n=60, σ=2.09) → ADOPT; arch:topo_google_adk_supreme_moa : ΔQ=-7.82, ΔObjectif=-7.21 (n=60, σ=2.09) → REJECT ⚠ régression de qualité; arch:topo_cosci_12_supreme_category_hybrid : ΔQ=-23.13, ΔObjectif=-19.79 (n=60, σ=2.09) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 20.3·√(2/π)/√60 + biais 0.00, |Δ| observé même suite 1.63) = 2.09 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 4 candidats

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
| `cand_h03_3b_concise_ho60` | arch:topo_fast_3b_cascade | 60/60 | 70.80 | **68.41** | 67.62 | 1.63 | 1.14 | 3.19 | 94 | 128 | 1.0 | 0/0/0 |
| `cand_h04_3b7b_cascade_ho60` | arch:topo_fast_3b_cascade | 60/60 | 72.75 | **70.13** | 68.14 | 2.93 | 1.52 | 7.14 | 114 | 172 | 1.1 | 0/0/0 |
| `postfuite_supreme_holdout60` | arch:topo_google_adk_supreme_moa | 60/60 | 59.58 | **52.94** | 50.81 | 4.58 | 4.51 | 7.96 | 255 | 369 | 2.0 | 0/0/0 |
| `postfuite_cosci12_holdout60` | arch:topo_cosci_12_supreme_category_hybrid | 60/60 | 44.27 | **40.36** | 38.89 | 2.73 | 2.22 | 6.28 | 160 | 231 | 1.9 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `cand_h03_3b_concise_ho60` (arch:topo_fast_3b_cascade) | 60 | +3.40 [-2.52, 9.02] | +8.26 [1.91, 14.28] | 2.09 | 0.0047 | -3.31 | 0.0→0.0 | 25/17/18 | **ADOPT** |
| `cand_h04_3b7b_cascade_ho60` (arch:topo_fast_3b_cascade) | 60 | +5.35 [-1.03, 12.23] | +9.98 [3.32, 17.15] | 2.09 | 0.0020 | -2.01 | 0.0→0.0 | 28/15/17 | **ADOPT** |
| `postfuite_supreme_holdout60` (arch:topo_google_adk_supreme_moa) | 60 | -7.82 [-16.27, 0.07] | -7.21 [-16.03, 0.99] | 2.09 | 0.9548 | -0.35 | 0.0→0.0 | 20/9/31 | **REJECT ⚠ régression de qualité** |
| `postfuite_cosci12_holdout60` (arch:topo_cosci_12_supreme_category_hybrid) | 60 | -23.13 [-32.72, -12.95] | -19.79 [-29.86, -9.33] | 2.09 | 1.0000 | -2.21 | 0.0→0.0 | 14/9/37 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 42 | **`cand_h04_3b7b_cascade_ho60`** (`arch:topo_fast_3b_cascade`) | **69.71** | 72.74 | 1.51 s | `cand_h03_3b_concise_ho60` (68.99) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 5 | **`cand_h04_3b7b_cascade_ho60`** (`arch:topo_fast_3b_cascade`) | **59.13** | 61.00 | 6.48 s | `cand_h03_3b_concise_ho60` (51.75) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 12 | **`base_3b_ho60`** (`model:qwen2.5:3b`) | **75.82** | 77.50 | 4.49 s | `cand_h04_3b7b_cascade_ho60` (74.09) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`cand_h04_3b7b_cascade_ho60`** (`arch:topo_fast_3b_cascade`) | **94.85** | 95.00 | 2.96 s | `cand_h03_3b_concise_ho60` (91.96) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 42 | **21.43 %** (9/42) | 2.38 % | 0.401 | **1.92** | **82.43** | **78.64** |
| **`CODE`** | 5 | **40.00 %** (2/5) | 9.22 % | 0.660 | **1.37** | **72.00** | **70.06** |
| **`RESEARCH`** | 12 | **16.67 %** (2/12) | 2.89 % | 0.360 | **2.05** | **84.92** | **83.56** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **5.00** | **95.00** | **94.85** |
| **`GLOBAL`** | 60 | **21.67 %** (13/60) | 2.74 % | 0.406 | **1.91** | **82.27** | **79.18** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_cosci_12_supreme_category_hybrid` | `local_llm_adk/architectures/cosci_12_supreme_category_hybrid_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_fast_3b_cascade` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_google_adk_supreme_moa` | `local_llm_adk/architectures/google_adk_supreme_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +0.9 (n=10), `koala` +4.6 (n=10), `oasst` +5.5 (n=13), `selfinstruct` +3.4 (n=19), `vicuna` +1.6 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 25 | 0.7 → 0.1 | The candidate incorrectly identified the part of speech for 'will' instead of the underlined target word, 'keep'. |
| `alpaca:174` | 100 → 45 | 1.2 → 0.4 | The candidate incorrectly identifies calcium itself rather than inositol 1,4,5-trisphosphate (IP3), which is the canonical second messenger that acts on the ER  |
| `alpaca:525` | 95 → 60 | 1.7 → 1.6 | The response includes relevant CS links (GitHub, ResearchGate), but it mistakenly includes an email subject line and an email body paragraph within what was sup |
| `alpaca:720` | 95 → 60 | 0.8 → 0.4 | While a full street address is indeed not provided, the text explicitly mentions the general location as 'Grass Valley, CA', which the candidate should have ide |
| `alpaca:358` | 38 → 15 | 9.0 → 0.9 | The candidate completely fails to parse or convert any Markdown formatting into HTML, simply wrapping the raw input string inside basic HTML boilerplate tags. |

Meilleurs gains : `alpaca:163` 15→90, `alpaca:602` 45→95, `alpaca:611` 48→90


### arch:topo_fast_3b_cascade — détail

ΔQ par sous-dataset : `helpful_base` +3.8 (n=10), `koala` +8.4 (n=10), `oasst` +7.2 (n=13), `selfinstruct` +7.0 (n=19), `vicuna` -3.2 (n=8)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:717` | 100 → 25 | 0.7 → 0.1 | The candidate evaluated the wrong word ('will' instead of the indicated word 'keep'). |
| `alpaca:748` | 92 → 52 | 2.8 → 7.1 | The candidate breaks character by speaking in the third person with unreplaced placeholders ('[Hero Name]') and writes a dry, technical summary rather than dire |
| `alpaca:292` | 50 → 15 | 1.5 → 0.3 | The candidate gives an absurdly pedantic and nonsensical response instead of addressing the user's clear historical question about who founded or developed the  |
| `alpaca:720` | 95 → 60 | 0.8 → 0.4 | While a full street address is not present, the text explicitly specifies the location as Grass Valley, CA. The model failed to extract the available city and s |
| `alpaca:48` | 68 → 35 | 1.6 → 1.2 | The response contains major factual errors and self-contradictions. It bizarrely claims that the Moon is 'much farther from the Sun than the Earth is' and 'does |

Meilleurs gains : `alpaca:487` 10→90, `alpaca:163` 15→78, `alpaca:418` 40→88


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


## Reproductibilité

- `base_3b_ho60` : cible `model:qwen2.5:3b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/base_3b_ho60`
- `cand_h03_3b_concise_ho60` : cible `arch:topo_fast_3b_cascade` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False}}}, suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-03` — données : `output/moa_runs/cand_h03_3b_concise_ho60`
- `cand_h04_3b7b_cascade_ho60` : cible `arch:topo_fast_3b_cascade` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260928-04` — données : `output/moa_runs/cand_h04_3b7b_cascade_ho60`
- `postfuite_supreme_holdout60` : cible `arch:topo_google_adk_supreme_moa` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_supreme_holdout60`
- `postfuite_cosci12_holdout60` : cible `arch:topo_cosci_12_supreme_category_hybrid` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_cosci12_holdout60`
- `postfuite_mono3b_holdout60` : cible `model:qwen2.5:3b` , suite `holdout60` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20260926-01` — données : `output/moa_runs/postfuite_mono3b_holdout60`
