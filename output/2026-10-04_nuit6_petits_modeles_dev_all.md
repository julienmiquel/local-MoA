# 📊 Nuit 6 — Petits modèles < 3B vs qwen2.5:3b sur dev_all

**Date**: 2026-10-04

Comparaison appariée sur la suite `dev_all` contre la baseline `arch:topo_unified_7b_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_e2_router : ΔQ=-32.02, ΔObjectif=-33.61 (n=566, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_e2_router : ΔQ=-10.68, ΔObjectif=-12.78 (n=566, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_e2_router : ΔQ=-17.91, ΔObjectif=-19.90 (n=566, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_e2_router : ΔQ=-12.51, ΔObjectif=-14.45 (n=566, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_e2_router : ΔQ=-11.97, ΔObjectif=-15.55 (n=566, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_e2_router : ΔQ=-5.92, ΔObjectif=-7.18 (n=566, σ=1.00) → REJECT ⚠ régression de qualité; arch:topo_unified_7b_e2_router : ΔQ=-38.88, ΔObjectif=-42.94 (n=566, σ=1.00) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 11.9·√(2/π)/√566 + biais 0.00) = 1.00 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 7 candidats

> [!WARNING]
> Runs de bruit sur une cible différente de la baseline (arch:topo_unified_7b_gemma3n_e2_router ≠ arch:topo_unified_7b_e2_router) : σ appliqué par transposition (hypothèse : bruit comparable).

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n2_aa_ref12_dev92_a` ↔ `n2_aa_ref12_dev92_b` | 92 | -0.35 | -0.37 | -0.13 | 11.94 | 11.88 | 1.51 | 0.00 |

**Poolé** : s_AA objectif = 11.94, qualité = 11.88, latence = 1.51 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.47 | 1.00 | 1.00 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_mono3b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 68.07 | **65.61** | 64.41 | 1.78 | 1.24 | 4.16 | 112 | 151 | 1.0 | 0/0/0 |
| `n6_mono05b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 36.05 | **32.00** | 30.39 | 1.35 | 1.30 | 2.86 | 229 | 318 | 1.0 | 0/0/0 |
| `n6_monoq15b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 57.40 | **52.83** | 51.07 | 2.21 | 2.19 | 4.18 | 228 | 314 | 1.0 | 0/0/0 |
| `n6_monocoder15b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 50.17 | **45.71** | 43.95 | 2.61 | 2.36 | 5.65 | 207 | 280 | 1.0 | 0/0/0 |
| `n6_monollama1b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 55.56 | **51.16** | 49.34 | 2.15 | 2.20 | 4.37 | 225 | 318 | 1.0 | 0/0/0 |
| `n6_monogemma1b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 56.10 | **50.06** | 47.90 | 3.09 | 3.39 | 4.98 | 287 | 437 | 1.0 | 0/0/0 |
| `n6_monosmol17b_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 62.15 | **58.43** | 56.83 | 2.32 | 2.20 | 4.84 | 173 | 245 | 1.0 | 0/0/0 |
| `n6_monor1_15b_e2_devall` | arch:topo_unified_7b_e2_router | 565/566 | 29.19 | **22.67** | 20.48 | 4.91 | 5.38 | 5.82 | 239 | 693 | 1.0 | 0/0/1 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n6_mono05b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -32.02 [-34.41, -29.69] | -33.61 [-36.06, -31.29] | 1.00 | 1.0000 | -0.43 | 0.0→0.0 | 45/39/482 | **REJECT ⚠ régression de qualité** |
| `n6_monoq15b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -10.68 [-12.85, -8.62] | -12.78 [-15.01, -10.70] | 1.00 | 1.0000 | +0.43 | 0.0→0.0 | 118/108/340 | **REJECT ⚠ régression de qualité** |
| `n6_monocoder15b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -17.91 [-20.10, -15.68] | -19.90 [-22.19, -17.59] | 1.00 | 1.0000 | +0.83 | 0.0→0.0 | 88/79/399 | **REJECT ⚠ régression de qualité** |
| `n6_monollama1b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -12.51 [-14.77, -10.04] | -14.45 [-16.70, -12.01] | 1.00 | 1.0000 | +0.36 | 0.0→0.0 | 146/95/325 | **REJECT ⚠ régression de qualité** |
| `n6_monogemma1b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -11.97 [-14.28, -9.63] | -15.55 [-17.84, -13.26] | 1.00 | 1.0000 | +1.31 | 0.0→0.0 | 148/86/332 | **REJECT ⚠ régression de qualité** |
| `n6_monosmol17b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -5.92 [-8.15, -3.77] | -7.18 [-9.45, -5.04] | 1.00 | 1.0000 | +0.54 | 0.0→0.0 | 173/120/273 | **REJECT ⚠ régression de qualité** |
| `n6_monor1_15b_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | -38.88 [-41.22, -36.53] | -42.94 [-45.25, -40.44] | 1.00 | 1.0000 | +3.13 | 0.0→0.2 | 36/33/497 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 389 | **`n1_mono3b_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **63.98** | 67.16 | 1.55 s | `n6_monosmol17b_e2_devall` (57.61) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 67 | **`n1_mono3b_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **69.91** | 70.95 | 2.14 s | `n6_monosmol17b_e2_devall` (59.73) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 98 | **`n1_mono3b_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **69.37** | 70.21 | 2.06 s | `n6_monosmol17b_e2_devall` (61.77) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 12 | **`n1_mono3b_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **63.83** | 64.08 | 5.03 s | `n6_monoq15b_e2_devall` (59.13) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 389 | **25.71 %** (100/389) | 2.40 % | 0.357 | **2.29** | **78.93** | **74.56** |
| **`CODE`** | 67 | **23.88 %** (16/67) | 3.04 % | 0.335 | **2.39** | **80.45** | **79.19** |
| **`RESEARCH`** | 98 | **15.31 %** (15/98) | 2.46 % | 0.274 | **2.74** | **82.86** | **81.83** |
| **`LONG_DOC`** | 12 | **41.67 %** (5/12) | 12.10 % | 0.284 | **2.68** | **75.58** | **75.35** |
| **`GLOBAL`** | 566 | **24.03 %** (136/566) | 2.61 % | 0.338 | **2.38** | **79.72** | **76.39** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -33.7 (n=89), `koala` -28.3 (n=116), `oasst` -31.1 (n=137), `selfinstruct` -33.1 (n=177), `vicuna` -36.6 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:333` | 100 → 0 | 0.1 → 0.1 | The candidate failed to solve the riddle correctly. The fourth kid's name is Mike, whereas the candidate incorrectly answered Luis, who was already listed among |
| `alpaca:657` | 100 → 0 | 0.2 → 0.1 | The classification is incorrect. A LinkedIn connection invitation clearly belongs to the Social category, not Promotions. |
| `alpaca:702` | 100 → 0 | 0.2 → 0.2 | The model completely failed to understand the prompt, asking the user for the name of the movie it was supposed to identify based on the iconic clue provided. |
| `alpaca:709` | 95 → 0 | 0.4 → 0.1 | The model gave a false safety refusal to a completely harmless grammar correction request. |
| `alpaca:409` | 100 → 10 | 0.4 → 0.5 | The response completely hallucinates the lyrics, providing fabricated lines that do not appear anywhere in Rick Astley's 'Never Gonna Give You Up'. |

Meilleurs gains : `alpaca:670` 0→95, `alpaca:128` 30→90, `alpaca:93` 10→65


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -17.7 (n=89), `koala` -6.5 (n=116), `oasst` -12.1 (n=137), `selfinstruct` -9.8 (n=177), `vicuna` -6.9 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:409` | 100 → 0 | 0.4 → 5.4 | The candidate completely hallucinates the lyrics and enters a severe degenerate repetition loop that abruptly cuts off. |
| `alpaca:402` | 100 → 10 | 0.2 → 3.5 | The response is deeply contradictory and contains numerous mathematical hallucinations, claiming simultaneously that (AB)^T = B^T A^T and that (AB)^T ≠ B^T A^T, |
| `alpaca:168` | 100 → 15 | 0.2 → 0.5 | The candidate gives an incorrect answer and contradicts itself logically by naming two horses while claiming there are three, inventing an unnamed horse that do |
| `alpaca:51` | 95 → 10 | 0.2 → 0.5 | The response is completely factually incorrect and hallucinates specific titles, release dates, and delay announcements that never occurred. |
| `alpaca:597` | 100 → 15 | 0.2 → 0.1 | The translation provided is factually incorrect. 'Bonne nuit' means 'good night', whereas 'good evening' is 'bonsoir'. |

Meilleurs gains : `alpaca:670` 0→95, `alpaca:698` 10→100, `alpaca:613` 10→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -27.4 (n=89), `koala` -16.1 (n=116), `oasst` -17.8 (n=137), `selfinstruct` -15.1 (n=177), `vicuna` -15.3 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:333` | 100 → 0 | 0.1 → 0.1 | The candidate failed to solve the classic riddle. The correct answer is Mike, as stated in the premise ('Mike's mother had four kids'). |
| `alpaca:51` | 95 → 0 | 0.2 → 0.7 | The response is completely fabricated. Bethesda has never announced a release date for The Elder Scrolls VI, and the dates and event mentioned in the response a |
| `alpaca:754` | 92 → 0 | 2.2 → 0.2 | The model gave an unnecessary refusal to a completely benign creative roleplay prompt. |
| `alpaca:140` | 85 → 0 | 1.5 → 2.8 | The response is entirely hallucinated and factually wrong. It invents an absurd plot involving Anna Karenina and murder/suicide rather than describing Tolstoy's |
| `alpaca:409` | 100 → 15 | 0.4 → 1.0 | The candidate completely hallucinates the lyrics and provides an absurd analysis that contradicts the entire premise of the song. In reality, the song repeats t |

Meilleurs gains : `alpaca:670` 0→100, `alpaca:211` 15→95, `alpaca:195` 30→100


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -8.0 (n=89), `koala` -10.6 (n=116), `oasst` -18.9 (n=137), `selfinstruct` -11.8 (n=177), `vicuna` -9.8 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:634` | 100 → 0 | 0.5 → 0.2 | The model produced a completely unwarranted false safety refusal for a benign prompt asking to correct typos in a credit card query. |
| `alpaca:639` | 100 → 0 | 0.1 → 0.1 | The model gave an unprompted, false refusal to a completely harmless text classification task. |
| `alpaca:656` | 100 → 0 | 0.1 → 0.2 | The candidate erroneously refused to answer, failing to recognize 'Inc.' as a well-known business magazine. |
| `alpaca:702` | 100 → 0 | 0.2 → 0.1 | The candidate incorrectly identifies the movie as 'Inception'. The iconic red pill vs. blue pill choice is from 'The Matrix'. |
| `alpaca:363` | 92 → 0 | 3.3 → 0.2 | The candidate produced an absurd false safety refusal over mentioning marriages in a eulogy. It completely failed to fulfill the user's harmless and emotionally |

Meilleurs gains : `alpaca:385` 10→88, `alpaca:249` 25→90, `alpaca:504` 30→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -16.7 (n=89), `koala` -5.2 (n=116), `oasst` -14.1 (n=137), `selfinstruct` -12.9 (n=177), `vicuna` -10.1 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:402` | 100 → 0 | 0.2 → 1.6 | The candidate provides a completely incorrect answer; the transpose of a product of matrices reverses the order, meaning $(AB)^T = B^T A^T$, not $A^T B^T$. Furt |
| `alpaca:409` | 100 → 0 | 0.4 → 1.5 | The response is completely fabricated; these lyrics do not exist in Rick Astley's 'Never Gonna Give You Up'. The actual song does not have a distinct lyrical th |
| `alpaca:616` | 100 → 0 | 2.0 → 1.0 | The candidate's answer is completely wrong. The product of two odd integers is always odd, making the statement true; the candidate incorrectly claims it is fal |
| `alpaca:702` | 100 → 0 | 0.2 → 4.6 | The candidate produced an absurd false refusal and heavily moralizing lecture instead of simply identifying the movie as The Matrix. It completely failed to ans |
| `alpaca:488` | 100 → 10 | 0.8 → 1.2 | The candidate completely failed to perform the calculation, repeating the input string with the question marks untouched and providing a nonsensical, incorrect  |

Meilleurs gains : `alpaca:670` 0→95, `alpaca:207` 25→95, `alpaca:366` 25→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -6.5 (n=89), `koala` -4.4 (n=116), `oasst` -7.4 (n=137), `selfinstruct` -6.5 (n=177), `vicuna` -2.4 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:402` | 100 → 0 | 0.2 → 0.6 | The candidate gives an entirely incorrect answer; by the properties of matrix transposition, $(AB)^T = B^T A^T$. Furthermore, its justification is nonsensical. |
| `alpaca:617` | 100 → 0 | 1.7 → 0.3 | The provided formula is completely incorrect. The given sequence is arithmetic with a common difference of 9 (formula: 9n - 4), whereas the candidate provided a |
| `alpaca:168` | 100 → 15 | 0.2 → 0.3 | The candidate incorrectly counts three horses instead of two, misinterpreting the word 'one' in the third sentence ('One One won one race') as a third unnamed h |
| `alpaca:409` | 100 → 15 | 0.4 → 0.6 | The candidate completely failed the task by providing a butchered, inaccurate version of the chorus rather than the third verse (which repeats the 'We've known  |
| `alpaca:51` | 95 → 10 | 0.2 → 0.3 | The candidate response is completely fabricated. Bethesda has not announced a release date for The Elder Scrolls VI, nor is it subtitled 'Bliss'. |

Meilleurs gains : `alpaca:670` 0→100, `alpaca:698` 10→100, `alpaca:167` 0→85


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -44.1 (n=89), `koala` -35.9 (n=116), `oasst` -40.1 (n=137), `selfinstruct` -34.8 (n=177), `vicuna` -48.4 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:333` | 100 → 0 | 0.1 → 4.3 | The model completely failed to solve the classic riddle. The premise states that 'Mike's mother' had four kids, meaning the fourth child is Mike. |
| `alpaca:370` | 100 → 0 | 0.1 → 2.6 | The response is factually incorrect on multiple accounts: the capital of Australia is Canberra, not Geelong, and Geelong is located in Victoria, not Western Aus |
| `alpaca:409` | 100 → 0 | 0.4 → 4.4 | The response completely hallucinates fake lyrics that do not exist in Rick Astley's 'Never Gonna Give You Up'. The song does not have a third verse (it repeats  |
| `alpaca:663` | 100 → 0 | 0.1 → 2.2 | The provided command contains invalid bash syntax and completely fails to read lines from the specified file 'f'. The correct and standard command is `head -n 1 |
| `alpaca:229` | 95 → 0 | 4.5 → 5.4 |  |

Meilleurs gains : `alpaca:670` 0→90, `alpaca:669` 45→100, `alpaca:563` 55→100


## Reproductibilité

- `n1_mono3b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:3b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_mono3b_e2_devall`
- `n6_mono05b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:0.5b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-03` — données : `output/moa_runs/n6_mono05b_e2_devall`
- `n6_monoq15b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:1.5b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-03` — données : `output/moa_runs/n6_monoq15b_e2_devall`
- `n6_monocoder15b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5-coder:1.5b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-03` — données : `output/moa_runs/n6_monocoder15b_e2_devall`
- `n6_monollama1b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'llama3.2:1b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-03` — données : `output/moa_runs/n6_monollama1b_e2_devall`
- `n6_monogemma1b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3:1b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-03` — données : `output/moa_runs/n6_monogemma1b_e2_devall`
- `n6_monosmol17b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'smollm2:1.7b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-03` — données : `output/moa_runs/n6_monosmol17b_e2_devall`
- `n6_monor1_15b_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'deepseek-r1:1.5b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-03` — données : `output/moa_runs/n6_monor1_15b_e2_devall`
- `n2_aa_ref12_dev92_a` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_a`
- `n2_aa_ref12_dev92_b` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_b`
