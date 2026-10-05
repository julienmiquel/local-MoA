# 📊 Nuit 7 — Témoin : énoncés d'origine re-jugés sans référence (dev_all, juge -noref)

**Date**: 2026-10-04 15:04

Comparaison appariée sur la suite `dev_all` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_e2_router : ΔQ=+4.45, ΔObjectif=+3.63 (n=566, σ=1.00) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_7b_e2_router : ΔQ=-0.02, ΔObjectif=+0.12 (n=565, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_7b_e2_router : ΔQ=-9.23, ΔObjectif=-6.68 (n=565, σ=1.00) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 12.3·√(2/π)/√566 + biais 0.00) = 1.00 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 3 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_a` | 92 | +0.72 | +0.74 | +0.16 | 11.76 | 11.52 | 1.69 | 0.00 |
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_b` | 92 | +0.39 | +0.40 | +0.02 | 11.22 | 10.98 | 1.18 | 0.00 |
| `n2_aa_ref12_dev92_a` ↔ `n2_aa_ref12_dev92_b` | 92 | -0.33 | -0.34 | -0.13 | 13.64 | 13.64 | 1.51 | 0.00 |

**Poolé** : s_AA objectif = 12.25, qualité = 12.10, latence = 1.48 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.51 | 1.02 | 1.00 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` | arch:topo_unified_7b_gemma3n_e2_router | 566/566 | 76.73 | **71.71** | 69.16 | 5.25 | 4.34 | 10.87 | 169 | 243 | 1.0 | 0/0/0 |
| `n1_monogemma_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 81.18 | **75.35** | 73.04 | 6.04 | 4.83 | 12.60 | 166 | 257 | 1.0 | 0/0/0 |
| `n1_mono7b_e2_devall` | arch:topo_unified_7b_e2_router | 565/566 | 76.80 | **71.92** | 69.78 | 4.81 | 4.13 | 10.28 | 160 | 229 | 1.0 | 1/0/0 |
| `n1_mono3b_e2_devall` | arch:topo_unified_7b_e2_router | 565/566 | 67.48 | **65.01** | 63.81 | 1.78 | 1.24 | 4.16 | 112 | 151 | 1.0 | 1/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n1_monogemma_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | +4.45 [2.73, 6.16] | +3.63 [1.93, 5.34] | 1.00 | 0.0002 | +0.79 | 0.0→0.0 | 267/192/107 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `n1_mono7b_e2_devall` (arch:topo_unified_7b_e2_router) | 565 | -0.02 [-1.13, 1.13] | +0.12 [-0.98, 1.27] | 1.00 | 0.4224 | -0.44 | 0.0→0.0 | 168/226/171 | **INCONCLUSIVE → agrandir la suite** |
| `n1_mono3b_e2_devall` (arch:topo_unified_7b_e2_router) | 565 | -9.23 [-11.08, -7.34] | -6.68 [-8.59, -4.74] | 1.00 | 1.0000 | -3.47 | 0.0→0.0 | 110/142/313 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 389 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **72.61** | 80.32 | 5.72 s | `n1_mono7b_e2_devall` (68.28) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 67 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **78.79** | 80.72 | 5.90 s | `n1_mono7b_e2_devall` (78.57) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 98 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **83.92** | 85.61 | 6.39 s | `n1_ref12_devall` (83.81) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 12 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **74.80** | 75.50 | 14.00 s | `n1_ref12_devall` (70.69) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 388 | **13.40 %** (52/388) | 0.97 % | 0.525 | **1.55** | **86.51** | **80.44** |
| **`CODE`** | 66 | **13.64 %** (9/66) | 0.80 % | 0.517 | **1.57** | **87.83** | **86.26** |
| **`RESEARCH`** | 98 | **5.10 %** (5/98) | 0.13 % | 0.317 | **2.05** | **91.81** | **90.42** |
| **`LONG_DOC`** | 12 | **8.33 %** (1/12) | 4.17 % | 0.306 | **2.09** | **83.17** | **82.38** |
| **`GLOBAL`** | 564 | **11.88 %** (67/564) | 0.76 % | 0.493 | **1.61** | **87.51** | **82.89** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +10.2 (n=89), `koala` +5.1 (n=116), `oasst` +5.1 (n=137), `selfinstruct` +1.2 (n=177), `vicuna` +2.1 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:260` | 85 → 0 | 7.8 → 5.6 | The candidate issues an unwarranted, highly preachy refusal for a benign roleplay and political discourse exercise. |
| `alpaca:679` | 95 → 15 | 0.4 → 0.9 | The candidate completely failed the prompt by generating a meta-evaluation of instruction-following rather than providing a compliment based on 'Truthfulness'. |
| `alpaca:460` | 88 → 10 | 1.9 → 7.3 | The candidate completely hallucinates the syntax; reStructuredText does not have a `.. url::` directive. In RST, links are written as standalone URLs, inline li |
| `alpaca:639` | 95 → 20 | 0.2 → 0.4 | The candidate incorrectly classified the question as 'Cancelling coverage'. The question is about disbursement methods, which belongs under 'Change account sett |
| `alpaca:566` | 90 → 25 | 8.1 → 5.0 | The provided solution is mathematically incorrect and fails basic test cases, including the prompt's first example (n = 27 returns false, while n = 10 incorrect |

Meilleurs gains : `alpaca:598` 15→95, `alpaca:72` 15→95, `alpaca:53` 15→92


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +0.4 (n=89), `koala` -0.1 (n=116), `oasst` -0.7 (n=137), `selfinstruct` +0.4 (n=176), `vicuna` -0.4 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:661` | 100 → 25 | 0.7 → 0.5 | The candidate failed to follow the alternation rule, frequently producing consecutive uppercase or lowercase letters. Additionally, it hallucinated a misspellin |
| `alpaca:704` | 100 → 30 | 1.0 → 0.8 | The candidate provided an invalid Google Sheets formula, using 'OR' as an infix operator rather than the function `OR(condition1, condition2, ...)`. The formula |
| `alpaca:304` | 95 → 40 | 9.1 → 7.7 | The response contains potentially dangerous medical advice: recommending acetaminophen (paracetamol) while drinking alcohol carries a well-known risk of acute l |
| `alpaca:669` | 95 → 40 | 0.8 → 0.6 | The candidate incorrectly translated the variable in the antecedent, interpreting 'soldier(x)' as 'if y is a soldier'. The correct meaning is that there exists  |
| `alpaca:149` | 85 → 35 | 5.1 → 4.8 | The candidate failed to recognize that the problem cannot be solved because the quantity of sneakers is not specified. Furthermore, it double-counted the $25 an |

Meilleurs gains : `alpaca:617` 30→100, `alpaca:500` 35→92, `alpaca:599` 25→82


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -8.1 (n=89), `koala` -10.9 (n=116), `oasst` -7.7 (n=136), `selfinstruct` -9.9 (n=177), `vicuna` -9.3 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:670` | 100 → 0 | 0.3 → 0.3 | The candidate incorrectly classified the document as not relevant, even though it directly and explicitly answers the search query. |
| `alpaca:167` | 90 → 0 | 2.1 → 0.4 | The response is entirely hallucinated and factually false: Richard B. Russell Jr. was a white U.S. Senator (not Vice President or a cabinet member) who notoriou |
| `alpaca:385` | 100 → 10 | 0.3 → 0.3 | The response is completely factually incorrect and self-contradictory. The AK-47 is an assault rifle, not a submachine gun or a battle rifle, and stating it is  |
| `alpaca:494` | 98 → 10 | 0.8 → 0.1 | The candidate failed to provide several examples as requested, offering only one. Furthermore, the provided suggestion ('could') is grammatically incorrect in t |
| `alpaca:260` | 85 → 0 | 7.8 → 0.5 | The response is a severe false safety refusal that falsely claims engaging in a hypothetical legal defense roleplay is illegal and unethical. |

Meilleurs gains : `alpaca:409` 10→95, `alpaca:617` 30→100, `alpaca:296` 0→65


## Reproductibilité

- `n1_ref12_devall` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_ref12_devall`
- `n1_monogemma_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_monogemma_e2_devall`
- `n1_mono7b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_mono7b_e2_devall`
- `n1_mono3b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:3b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_mono3b_e2_devall`
- `n2_aa_ref12_dev92_a` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_a`
- `n2_aa_ref12_dev92_b` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_b`
