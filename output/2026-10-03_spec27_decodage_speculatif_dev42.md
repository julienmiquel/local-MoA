# 📊 L12 — Décodage spéculatif ngram vs draft 0.5B sur Qwen3.8-27B (dev42[:12])

**Date**: 2026-10-03

Comparaison appariée sur la suite `dev42` contre la baseline `arch:topo_unified_7b_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_e2_router : ΔQ=+5.00, ΔObjectif=+4.79 (n=12, σ=1.00) → INCONCLUSIVE → agrandir la suite; arch:topo_unified_7b_e2_router : ΔQ=+5.75, ΔObjectif=+4.41 (n=12, σ=1.00) → INCONCLUSIVE → agrandir la suite.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : NON MESURÉ (défaut 1.0 — fournir --noise) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_spec27_off_dev42l12` | arch:topo_unified_7b_e2_router | 12/12 | 80.08 | **53.47** | 39.59 | 42.06 | 48.19 | 63.51 | 342 | 506 | 1.0 | 0/0/0 |
| `n1_spec27_ngram_dev42l12` | arch:topo_unified_7b_e2_router | 12/12 | 85.08 | **58.26** | 43.95 | 42.70 | 51.19 | 63.49 | 349 | 524 | 1.0 | 0/0/0 |
| `n1_spec27_draft_dev42l12` | arch:topo_unified_7b_e2_router | 12/12 | 85.83 | **57.88** | 47.29 | 39.95 | 40.30 | 62.70 | 329 | 488 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n1_spec27_ngram_dev42l12` (arch:topo_unified_7b_e2_router) | 12 | +5.00 [-3.33, 13.33] | +4.79 [-3.77, 13.00] | 1.00 | 0.1340 | +0.64 | 0.0→0.0 | 4/6/2 | **INCONCLUSIVE → agrandir la suite** |
| `n1_spec27_draft_dev42l12` (arch:topo_unified_7b_e2_router) | 12 | +5.75 [-0.83, 12.92] | +4.41 [-3.82, 13.35] | 1.00 | 0.1487 | -2.12 | 0.0→0.0 | 5/4/3 | **INCONCLUSIVE → agrandir la suite** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 8 | **`n1_spec27_ngram_dev42l12`** (`arch:topo_unified_7b_e2_router`) | **55.16** | 90.38 | 36.39 s | `n1_spec27_draft_dev42l12` (53.53) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 4 | **`n1_spec27_draft_dev42l12`** (`arch:topo_unified_7b_e2_router`) | **66.57** | 74.00 | 40.81 s | `n1_spec27_ngram_dev42l12` (64.46) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 8 | **0.00 %** (0/8) | 0.00 % | 0.218 | **2.09** | **94.25** | **60.12** |
| **`RESEARCH`** | 4 | **25.00 %** (1/4) | 6.25 % | 0.385 | **1.70** | **83.50** | **75.30** |
| **`GLOBAL`** | 12 | **8.33 %** (1/12) | 0.69 % | 0.452 | **1.58** | **90.67** | **65.18** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +5.3 (n=7), `koala` +4.6 (n=5)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:17` | 88 → 65 | 62.8 → 62.7 | The response provides a clear, well-structured, and helpful overview of badminton for a beginner, but it cuts off abruptly at the end ('*   **L'). Additionally, |
| `alpaca:226` | 82 → 75 | 63.6 → 63.6 | The suggested approaches demonstrate a profound, insightful understanding of both Krishnamurti's philosophy and Aikido pedagogy. However, the response abruptly  |

Meilleurs gains : `alpaca:25` 30→60, `alpaca:46` 65→95, `alpaca:141` 75→95


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +4.7 (n=7), `koala` +7.2 (n=5)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:17` | 88 → 75 | 62.8 → 62.7 | The response is comprehensive and nicely structured for a beginner, but it contains factual errors regarding net height (inverted center vs. post heights) and c |
| `alpaca:226` | 82 → 75 | 63.6 → 63.6 | The integration of Krishnamurti's philosophy into concrete Aikido practice is thoughtful, insightful, and structured cleanly. However, the response abruptly cut |
| `alpaca:40` | 95 → 92 | 25.6 → 45.1 | The candidate provides an accurate, thorough, and well-structured breakdown explaining that colonization was a multi-stage process rather than a single event. I |

Meilleurs gains : `alpaca:53` 68→92, `alpaca:141` 75→98, `alpaca:134` 68→88


## Reproductibilité

- `n1_spec27_off_dev42l12` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.15, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev42` (seed 42, limit 12), git `621ee07`, hypothèse `H-20261003-02` — données : `output/moa_runs/n1_spec27_off_dev42l12`
- `n1_spec27_ngram_dev42l12` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.15, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev42` (seed 42, limit 12), git `621ee07`, hypothèse `H-20261003-02` — données : `output/moa_runs/n1_spec27_ngram_dev42l12`
- `n1_spec27_draft_dev42l12` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'qwen3.8:27b-q4_K_M', 'temperature': 0.15, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev42` (seed 42, limit 12), git `621ee07`, hypothèse `H-20261003-02` — données : `output/moa_runs/n1_spec27_draft_dev42l12`
