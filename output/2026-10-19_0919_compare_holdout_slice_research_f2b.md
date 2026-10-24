# 📊 Comparaison MoA — arch:topo_unified_7b_e2_router vs 3 candidat(s)

**Date**: 2026-10-19 09:19

Comparaison appariée sur la suite `pholdout_fresh` contre la baseline `arch:topo_unified_7b_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 1.97) — arch:topo_adk_research_t1 : ΔQ=-1.49, ΔObjectif=-1.29 (n=35, σ=1.97) → REJECT; arch:topo_adk_uspace_guarded : ΔQ=-0.98, ΔObjectif=-1.14 (n=179, σ=1.00) → REJECT; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-2.88, ΔObjectif=-2.77 (n=179, σ=1.00) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 14.6·√(2/π)/√35 + biais 0.00) = 1.97 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 3 candidats

> [!WARNING]
> Suite différente pour f2b_adk_research_t1_pholdout_research (pids:work/slices/holdout_fresh_research.ids ≠ pholdout_fresh) : seules les paires communes comptent.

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
| `f0_monogemma_e2_pholdout_fresh` | arch:topo_unified_7b_e2_router | 179/179 | 83.31 | **78.85** | 75.97 | 5.42 | 4.53 | 11.44 | 150 | 231 | 1.0 | 0/0/0 |
| `f2b_adk_research_t1_pholdout_research` | arch:topo_adk_research_t1 | 35/35 | 80.60 | **78.21** | 72.92 | 5.50 | 4.76 | 10.50 | 164 | 244 | 1.0 | 0/0/0 |
| `uspace_guarded_v4_pholdout_fresh` | arch:topo_adk_uspace_guarded | 179/179 | 82.33 | **77.71** | 74.87 | 5.55 | 4.73 | 10.67 | 151 | 238 | 1.1 | 0/0/0 |
| `f0_ref12_pholdout_fresh` | arch:topo_unified_7b_gemma3n_e2_router | 179/179 | 80.44 | **76.08** | 72.87 | 5.33 | 4.23 | 11.11 | 165 | 242 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `f2b_adk_research_t1_pholdout_research` (arch:topo_adk_research_t1) | 35 | -1.49 [-5.29, 2.00] | -1.29 [-5.11, 2.23] | 1.97 | 0.7296 | -0.66 | 0.0→0.0 | 7/20/8 | **REJECT** |
| `uspace_guarded_v4_pholdout_fresh` (arch:topo_adk_uspace_guarded) | 179 | -0.98 [-2.45, 0.44] | -1.14 [-2.70, 0.41] | 1.00 | 0.9365 | +0.13 | 0.0→0.0 | 31/103/45 | **REJECT** |
| `f0_ref12_pholdout_fresh` (arch:topo_unified_7b_gemma3n_e2_router) | 179 | -2.88 [-5.55, -0.24] | -2.77 [-5.50, -0.06] | 1.00 | 0.9785 | -0.09 | 0.0→0.0 | 41/69/69 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 6 | **`f2b_adk_research_t1_pholdout_research`** (`arch:topo_adk_research_t1`) | **83.08** | 89.17 | 4.36 s | `f0_monogemma_e2_pholdout_fresh` (78.59) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 25 | **`f0_ref12_pholdout_fresh`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **75.53** | 78.20 | 7.81 s | `uspace_guarded_v4_pholdout_fresh` (73.49) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 41 | **`f0_monogemma_e2_pholdout_fresh`** (`arch:topo_unified_7b_e2_router`) | **83.03** | 84.51 | 5.54 s | `uspace_guarded_v4_pholdout_fresh` (81.66) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 1 | **`f2b_adk_research_t1_pholdout_research`** (`arch:topo_adk_research_t1`) | **94.76** | 95.00 | 4.81 s | `f0_monogemma_e2_pholdout_fresh` (77.81) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 6 | **0.00 %** (0/6) | 0.00 % | 0.500 | **1.60** | **93.00** | **87.59** |
| **`CODE`** | 4 | **50.00 %** (2/4) | 6.25 % | 1.000 | **1.00** | **66.50** | **62.69** |
| **`RESEARCH`** | 24 | **12.50 %** (3/24) | 0.25 % | 0.700 | **1.29** | **86.46** | **85.16** |
| **`LONG_DOC`** | 1 | **0.00 %** (0/1) | 0.00 % | 0.000 | **4.00** | **98.00** | **97.72** |
| **`GLOBAL`** | 35 | **14.29 %** (5/35) | 0.30 % | 0.756 | **1.22** | **85.63** | **83.36** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_research_t1` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_adk_uspace_guarded` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_research_t1 — détail

ΔQ par sous-dataset : `helpful_base` -15.0 (n=2), `koala` +0.6 (n=8), `oasst` -3.0 (n=6), `selfinstruct` +0.4 (n=10), `vicuna` -1.4 (n=9)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:771` | 62 → 15 | 12.0 → 10.8 | The response is riddled with severe mathematical, unit conversion, and dimensional analysis errors: converting 1 mm to 0.5 cm, failing to multiply rainfall dept |
| `palpaca:89` | 85 → 55 | 7.9 → 6.0 | The response provides only a very high-level summary and diverts into trivia (player counts, Olympics) rather than actually explaining how to play the game (rul |
| `palpaca:301` | 70 → 45 | 3.7 → 3.5 | While the first seven entries are accurate and well-formatted, the table severely deteriorates with major hallucinations: repeating Io under Saturn, drastically |
| `palpaca:353` | 88 → 85 | 7.7 → 7.8 | The response covers the main drawbacks clearly and thoroughly. However, it contains a minor factual error in the second bullet point by misclassifying waiting t |
| `palpaca:680` | 98 → 95 | 0.8 → 0.7 | The response is concise, professional, and smoothly integrates all provided attributes, skills, and background details into a classic resume summary format. |

Meilleurs gains : `palpaca:767` 25→45, `palpaca:777` 72→90, `palpaca:356` 85→95


### arch:topo_adk_uspace_guarded — détail

ΔQ par sous-dataset : `helpful_base` -2.1 (n=30), `koala` +0.3 (n=30), `oasst` -4.2 (n=38), `selfinstruct` +0.4 (n=56), `vicuna` +0.6 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:368` | 88 → 35 | 3.8 → 4.8 | The response contains critical factual and physics errors: it contradicts itself by calling it 'non-rotating' then 'rotating', exaggerates the dimensions by a f |
| `palpaca:391` | 75 → 25 | 2.7 → 3.6 | The candidate fails to identify the actual compile-time errors in the provided snippet: the missing semicolon after '5' and the missing return statement for a n |
| `palpaca:771` | 62 → 20 | 12.0 → 9.2 | The candidate's Fermi estimation is fundamentally flawed: it confuses depth with volume, completely omits the surface area of the Earth, and makes severe unit c |
| `palpaca:301` | 70 → 45 | 3.7 → 3.6 | While the format is correct and the first seven entries are accurate, the bottom of the table contains severe factual hallucinations, including duplicating Io u |
| `palpaca:89` | 85 → 62 | 7.9 → 10.6 | The structure and overview are clean, but the response contains several factual errors regarding squash rules: serves cannot bounce before being hit, modern sco |

Meilleurs gains : `palpaca:465` 55→95, `palpaca:800` 50→88, `palpaca:458` 65→85


### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` -6.0 (n=30), `koala` -4.8 (n=30), `oasst` +0.9 (n=38), `selfinstruct` -4.2 (n=56), `vicuna` +0.5 (n=25)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:658` | 100 → 0 | 0.5 → 0.2 | The candidate provided an incorrect, seemingly invented movie title. The emojis clearly represent 'The Lord of the Rings'. |
| `palpaca:120` | 100 → 15 | 0.6 → 1.2 | The response is factually incorrect; Eddie Murphy's film debut was '48 Hrs.' (1982), not 'Coming to America' (1988). Furthermore, the response is logically cont |
| `palpaca:416` | 85 → 30 | 8.3 → 4.0 | The response is largely hallucinated and inaccurate; tools like Aiva (music generation) and DreamUp (DeviantArt 2D image generation) have nothing to do with 3D  |
| `palpaca:676` | 100 → 55 | 1.2 → 1.0 | While the response correctly includes major hits like 'Dreams', 'Go Your Own Way', and 'The Chain', it hallucinates several songs that do not appear on Fleetwoo |
| `palpaca:558` | 78 → 35 | 5.5 → 4.1 | The response contains critical factual errors about Cape Town's Mediterranean climate, incorrectly claiming that winter (June to September) is dry and that autu |

Meilleurs gains : `palpaca:646` 15→100, `palpaca:401` 30→92, `palpaca:104` 50→92


## Reproductibilité

- `f0_monogemma_e2_pholdout_fresh` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pholdout_fresh` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261004-02` — données : `output/moa_runs/f0_monogemma_e2_pholdout_fresh`
- `f2b_adk_research_t1_pholdout_research` : cible `arch:topo_adk_research_t1` , suite `pids:work/slices/holdout_fresh_research.ids` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261004-08` — données : `output/moa_runs/f2b_adk_research_t1_pholdout_research`
- `uspace_guarded_v4_pholdout_fresh` : cible `arch:topo_adk_uspace_guarded` , suite `pholdout_fresh` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_v4_pholdout_fresh`
- `f0_ref12_pholdout_fresh` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `pholdout_fresh` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261004-02` — données : `output/moa_runs/f0_ref12_pholdout_fresh`
- `n7_aa_gemma_pdev92_a` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_a`
- `n7_aa_gemma_pdev92_b` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_b`
