# 📊 Comparaison MoA — arch:topo_unified_7b_e2_router vs 3 candidat(s)

**Date**: 2026-10-19 09:19

Comparaison appariée sur la suite `pholdout_fresh` contre la baseline `arch:topo_unified_7b_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2-noref`, objectif `category`, σ_noise 3.69) — arch:topo_adk_sandbox_t2 : ΔQ=+3.50, ΔObjectif=+2.77 (n=10, σ=3.69) → INCONCLUSIVE → agrandir la suite; arch:topo_adk_uspace_guarded : ΔQ=-0.98, ΔObjectif=-1.14 (n=179, σ=1.00) → REJECT; arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-2.88, ΔObjectif=-2.77 (n=179, σ=1.00) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 14.6·√(2/π)/√10 + biais 0.00) = 3.69 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 3 candidats

> [!WARNING]
> Suite différente pour f2_adk_sandbox_t2_pholdout_numeric (pids:work/slices/holdout_fresh_numeric.ids ≠ pholdout_fresh) : seules les paires communes comptent.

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
| `f2_adk_sandbox_t2_pholdout_numeric` | arch:topo_adk_sandbox_t2 | 10/10 | 77.70 | **73.17** | 69.13 | 6.79 | 6.60 | 9.93 | 157 | 311 | 1.3 | 0/0/0 |
| `uspace_guarded_v4_pholdout_fresh` | arch:topo_adk_uspace_guarded | 179/179 | 82.33 | **77.71** | 74.87 | 5.55 | 4.73 | 10.67 | 151 | 238 | 1.1 | 0/0/0 |
| `f0_ref12_pholdout_fresh` | arch:topo_unified_7b_gemma3n_e2_router | 179/179 | 80.44 | **76.08** | 72.87 | 5.33 | 4.23 | 11.11 | 165 | 242 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `f2_adk_sandbox_t2_pholdout_numeric` (arch:topo_adk_sandbox_t2) | 10 | +3.50 [-0.60, 9.10] | +2.77 [-1.73, 8.67] | 3.69 | 0.1735 | +0.02 | 0.0→0.0 | 3/6/1 | **INCONCLUSIVE → agrandir la suite** |
| `uspace_guarded_v4_pholdout_fresh` (arch:topo_adk_uspace_guarded) | 179 | -0.98 [-2.45, 0.44] | -1.14 [-2.70, 0.41] | 1.00 | 0.9365 | +0.13 | 0.0→0.0 | 31/103/45 | **REJECT** |
| `f0_ref12_pholdout_fresh` (arch:topo_unified_7b_gemma3n_e2_router) | 179 | -2.88 [-5.55, -0.24] | -2.77 [-5.50, -0.06] | 1.00 | 0.9785 | -0.09 | 0.0→0.0 | 41/69/69 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 108 | **`f0_monogemma_e2_pholdout_fresh`** (`arch:topo_unified_7b_e2_router`) | **78.59** | 84.76 | 4.52 s | `uspace_guarded_v4_pholdout_fresh` (77.21) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 25 | **`f0_ref12_pholdout_fresh`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **75.53** | 78.20 | 7.81 s | `uspace_guarded_v4_pholdout_fresh` (73.49) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 41 | **`f0_monogemma_e2_pholdout_fresh`** (`arch:topo_unified_7b_e2_router`) | **83.03** | 84.51 | 5.54 s | `uspace_guarded_v4_pholdout_fresh` (81.66) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 5 | **`f0_monogemma_e2_pholdout_fresh`** (`arch:topo_unified_7b_e2_router`) | **77.81** | 78.20 | 7.75 s | `uspace_guarded_v4_pholdout_fresh` (77.26) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 5 | **0.00 %** (0/5) | 0.16 % | 0.375 | **1.88** | **96.00** | **91.14** |
| **`RESEARCH`** | 5 | **40.00 %** (2/5) | 3.84 % | 0.833 | **1.14** | **80.60** | **78.54** |
| **`GLOBAL`** | 10 | **20.00 %** (2/10) | 1.08 % | 0.678 | **1.32** | **88.30** | **84.84** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_sandbox_t2` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_adk_uspace_guarded` | `local_llm_adk/architectures/adk_reference_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_sandbox_t2 — détail

ΔQ par sous-dataset : `koala` +10.0 (n=1), `oasst` +1.0 (n=2), `selfinstruct` +0.0 (n=2), `vicuna` +4.6 (n=5)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `palpaca:765` | 95 → 90 | 6.0 → 5.4 | The response provides a clear, well-structured, step-by-step Fermi estimate with reasonable assumptions. There is a minor arithmetic error in the final step (7, |

Meilleurs gains : `palpaca:767` 25→50, `palpaca:198` 70→80, `palpaca:772` 92→95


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
- `f2_adk_sandbox_t2_pholdout_numeric` : cible `arch:topo_adk_sandbox_t2` , suite `pids:work/slices/holdout_fresh_numeric.ids` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261004-07` — données : `output/moa_runs/f2_adk_sandbox_t2_pholdout_numeric`
- `uspace_guarded_v4_pholdout_fresh` : cible `arch:topo_adk_uspace_guarded` , suite `pholdout_fresh` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261018-01` — données : `output/moa_runs/uspace_guarded_v4_pholdout_fresh`
- `f0_ref12_pholdout_fresh` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `pholdout_fresh` (seed 42, limit ∅), git `3c5c6cd`, hypothèse `H-20261004-02` — données : `output/moa_runs/f0_ref12_pholdout_fresh`
- `n7_aa_gemma_pdev92_a` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_a`
- `n7_aa_gemma_pdev92_b` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `pdev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-04` — données : `output/moa_runs/n7_aa_gemma_pdev92_b`
