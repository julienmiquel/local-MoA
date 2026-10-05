# 📊 Nuit 7 — Membres E2 vs ref12 sur dev_all DÉCONTAMINÉ (pdev_all, juge -noref)

**Date**: 2026-10-04 15:04

Comparaison appariée sur la suite `pdev_all` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_e2_router : ΔQ=+4.24, ΔObjectif=+3.56 (n=565, σ=1.00) → ADOPT; arch:topo_unified_7b_e2_router : ΔQ=-0.29, ΔObjectif=-0.09 (n=565, σ=1.00) → REJECT; arch:topo_unified_7b_e2_router : ΔQ=-7.61, ΔObjectif=-5.22 (n=565, σ=1.00) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 14.6·√(2/π)/√565 + biais 0.00) = 1.00 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 3 candidats

> [!WARNING]
> Runs de bruit sur une cible différente de la baseline (arch:topo_unified_7b_e2_router ≠ arch:topo_unified_7b_gemma3n_e2_router) : σ appliqué par transposition (hypothèse : bruit comparable).

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n7_aa_gemma_pdev92_a` ↔ `n7_aa_gemma_pdev92_b` | 92 | -0.54 | -0.52 | +0.13 | 14.63 | 14.16 | 1.74 | 0.00 |

**Poolé** : s_AA objectif = 14.63, qualité = 14.16, latence = 1.74 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.80 | 1.22 | 1.07 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n7_ref12_pdevall` | arch:topo_unified_7b_gemma3n_e2_router | 565/565 | 75.22 | **70.34** | 66.92 | 5.80 | 4.67 | 11.78 | 183 | 266 | 1.0 | 0/0/0 |
| `n7_monogemma_e2_pdevall` | arch:topo_unified_7b_e2_router | 565/565 | 79.45 | **73.90** | 70.80 | 6.47 | 4.88 | 15.21 | 174 | 271 | 1.0 | 0/0/0 |
| `n7_mono7b_e2_pdevall` | arch:topo_unified_7b_e2_router | 565/565 | 74.93 | **70.25** | 67.58 | 5.06 | 4.43 | 9.75 | 165 | 235 | 1.0 | 0/0/0 |
| `n7_mono3b_e2_pdevall` | arch:topo_unified_7b_e2_router | 564/565 | 67.61 | **65.12** | 63.58 | 1.97 | 1.36 | 4.60 | 123 | 167 | 1.0 | 0/1/1 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n7_monogemma_e2_pdevall` (arch:topo_unified_7b_e2_router) | 565 | +4.24 [2.62, 5.87] | +3.56 [1.94, 5.19] | 1.00 | 0.0002 | +0.67 | 0.0→0.0 | 258/186/121 | **ADOPT** |
| `n7_mono7b_e2_pdevall` (arch:topo_unified_7b_e2_router) | 565 | -0.29 [-1.62, 0.97] | -0.09 [-1.44, 1.17] | 1.00 | 0.5509 | -0.75 | 0.0→0.0 | 179/198/188 | **REJECT** |
| `n7_mono3b_e2_pdevall` (arch:topo_unified_7b_e2_router) | 565 | -7.61 [-9.53, -5.69] | -5.22 [-7.20, -3.29] | 1.00 | 1.0000 | -3.83 | 0.0→0.2 | 118/137/310 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 350 | **`n7_monogemma_e2_pdevall`** (`arch:topo_unified_7b_e2_router`) | **72.64** | 80.45 | 5.83 s | `n7_ref12_pdevall` (68.00) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 66 | **`n7_monogemma_e2_pdevall`** (`arch:topo_unified_7b_e2_router`) | **76.65** | 78.85 | 6.88 s | `n7_mono7b_e2_pdevall` (76.14) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 131 | **`n7_monogemma_e2_pdevall`** (`arch:topo_unified_7b_e2_router`) | **75.95** | 77.86 | 7.32 s | `n7_mono7b_e2_pdevall` (75.89) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 18 | **`n7_monogemma_e2_pdevall`** (`arch:topo_unified_7b_e2_router`) | **73.38** | 73.94 | 11.24 s | `n7_mono7b_e2_pdevall` (61.09) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 350 | **15.43 %** (54/350) | 1.15 % | 0.538 | **1.53** | **85.61** | **79.48** |
| **`CODE`** | 66 | **18.18 %** (12/66) | 0.96 % | 0.552 | **1.51** | **86.42** | **84.61** |
| **`RESEARCH`** | 131 | **14.50 %** (19/131) | 0.79 % | 0.533 | **1.54** | **86.06** | **84.43** |
| **`LONG_DOC`** | 18 | **33.33 %** (6/18) | 12.48 % | 0.517 | **1.57** | **76.72** | **76.17** |
| **`GLOBAL`** | 565 | **16.11 %** (91/565) | 1.16 % | 0.542 | **1.52** | **85.53** | **81.12** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +9.0 (n=88), `koala` +2.0 (n=116), `oasst` +1.4 (n=137), `selfinstruct` +5.5 (n=177), `vicuna` +4.2 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:267` | 88 → 15 | 2.7 → 3.0 | The response is entirely hallucinated. SingleGrain.com is a prominent digital marketing and growth agency (founded/run by Eric Siu), not a marketplace for craft |
| `palpaca:639` | 100 → 30 | 0.2 → 0.4 | The candidate incorrectly classified the inquiry. Asking about payout methods (direct deposit vs. paper check) falls under 'Change account settings' or 'Filing  |
| `palpaca:271` | 98 → 30 | 16.5 → 19.3 | The response was abruptly cut off mid-generation, leaving the schema invalid and missing both the rest of the test case definition and the entire execution logs |
| `palpaca:313` | 100 → 35 | 7.4 → 10.0 | The script contains fatal bugs: `eval(function_str)` immediately raises a NameError instead of creating a callable function (like a lambda), and the evaluation  |
| `palpaca:121` | 92 → 30 | 1.3 → 0.8 | The response is factually incorrect; it confuses dark adaptation with light adaptation. Adapting to bright light typically takes only seconds to about five minu |

Meilleurs gains : `palpaca:702` 10→100, `palpaca:93` 15→95, `palpaca:260` 25→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -1.5 (n=88), `koala` -2.4 (n=116), `oasst` +0.8 (n=137), `selfinstruct` +0.4 (n=177), `vicuna` +1.2 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:704` | 100 → 25 | 0.9 → 0.7 | The formula contains invalid syntax for Google Sheets; the pipe symbol `/` is not a recognized OR operator in standard spreadsheet formulas. A working formula w |
| `palpaca:207` | 95 → 30 | 1.6 → 1.5 | The response is blatantly contradictory, incorrectly naming Jair Bolsonaro as the president in 2023 while immediately stating that his term ended on December 31 |
| `palpaca:359` | 95 → 30 | 2.0 → 1.4 | The prompt does not specify the duration of the delay, but rather than providing a formula (22.5 hours + delay duration) or noting the missing information, the  |
| `palpaca:549` | 88 → 25 | 2.0 → 0.3 | The suggested acronym strongly resembles a crude and unprofessional word, making it unsuitable for a serious repository. Additionally, no breakdown, rationale,  |
| `palpaca:723` | 80 → 20 | 0.3 → 0.4 | The candidate severely mispronounces the word by adding non-existent syllables ('dee-tuh-shuhnz' instead of 'day-shnz'). It also fails to indicate syllable stre |

Meilleurs gains : `palpaca:617` 15→100, `palpaca:453` 10→92, `palpaca:637` 25→100


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -7.7 (n=88), `koala` -9.6 (n=116), `oasst` -7.7 (n=137), `selfinstruct` -6.3 (n=177), `vicuna` -7.1 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:385` | 100 → 10 | 0.3 → 0.2 | The response is factually incorrect. The M1 Garand is a semi-automatic rifle, not a bolt-action rifle. |
| `palpaca:689` | 98 → 15 | 5.4 → 8.9 | The candidate failed to provide a practical checklist template for scoping Jira issues, instead generating a generic field dictionary. Furthermore, the response |
| `palpaca:207` | 95 → 15 | 1.6 → 0.4 | The response is factually incorrect. Luiz Inácio Lula da Silva won the 2022 election and assumed the presidency of Brazil on January 1, 2023. |
| `palpaca:314` | 90 → 10 | 2.8 → 0.6 | The response is factually completely incorrect; ferritic, martensitic, and duplex stainless steels are magnetic, and even austenitic grades can become magnetic  |
| `palpaca:723` | 80 → 0 | 0.3 → 0.2 | The candidate failed completely: it did not follow the Google respelling convention (which uses hyphenated respelling with capitalized stress, e.g., 'reh-kuh-me |

Meilleurs gains : `palpaca:702` 10→100, `palpaca:617` 15→100, `palpaca:296` 0→80


## Reproductibilité

- `n7_ref12_pdevall` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `pdev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_ref12_pdevall`
- `n7_monogemma_e2_pdevall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_monogemma_e2_pdevall`
- `n7_mono7b_e2_pdevall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:7b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_mono7b_e2_pdevall`
- `n7_mono3b_e2_pdevall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen2.5:3b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_mono3b_e2_pdevall`
- `n7_aa_gemma_pdev92_a` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_a`
- `n7_aa_gemma_pdev92_b` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_b`
