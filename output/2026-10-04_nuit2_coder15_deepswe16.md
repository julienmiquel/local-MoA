# 📊 Nuit 2 — CODE coder-1.5B vs ref12 sur deepswe16

**Date**: 2026-10-04

Comparaison appariée sur la suite `deepswe16` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_gemma3n_e2_router : ΔQ=-9.38, ΔObjectif=-8.79 (n=16, σ=1.00) → REJECT ⚠ régression de qualité.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : imposé = 1.00 (--sigma) · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0)

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n2_ref12_deepswe16` | arch:topo_unified_7b_gemma3n_e2_router | 16/16 | 28.12 | **23.00** | 10.17 | 14.34 | 13.81 | 17.85 | 324 | 672 | 1.0 | 0/0/0 |
| `n2_code_coder15_deepswe16` | arch:topo_unified_7b_gemma3n_e2_router | 16/16 | 18.75 | **14.21** | 2.45 | 10.20 | 8.26 | 21.11 | 407 | 890 | 1.1 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n2_code_coder15_deepswe16` (arch:topo_unified_7b_gemma3n_e2_router) | 16 | -9.38 [-14.75, -4.88] | -8.79 [-14.20, -4.07] | 1.00 | 1.0000 | -4.14 | 0.0→0.0 | 1/3/12 | **REJECT ⚠ régression de qualité** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 1 | **`n2_code_coder15_deepswe16`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **3.43** | 15.00 | 5.68 s | `n2_ref12_deepswe16` (-0.29) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 14 | **`n2_ref12_deepswe16`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **25.52** | 30.00 | 14.20 s | `n2_code_coder15_deepswe16` (15.20) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 1 | **`n2_code_coder15_deepswe16`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **11.07** | 15.00 | 19.13 s | `n2_ref12_deepswe16` (10.96) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 1 | **100.00 %** (1/1) | 100.00 % | 0.000 | **2.00** | **15.00** | **3.43** |
| **`CODE`** | 14 | **100.00 %** (14/14) | 100.00 % | 0.000 | **2.00** | **30.36** | **25.91** |
| **`RESEARCH`** | 1 | **100.00 %** (1/1) | 100.00 % | 0.000 | **2.00** | **15.00** | **11.07** |
| **`GLOBAL`** | 16 | **100.00 %** (16/16) | 100.00 % | 0.000 | **2.00** | **28.44** | **23.58** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `deepswe_mini_16` -9.4 (n=16)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `deepswe:zoxide-fuzzy-frecency-aging` | 45 → 10 | 17.4 → 8.3 | The candidate completely hallucinates a non-existent Python library (`pip install zoxide` with classes like `Frecency` and `Aging`), writes nonsensical code (e. |
| `deepswe:dasel-html-document-format` | 52 → 25 | 13.2 → 23.1 | The response fails significantly by omitting the core requirements: it includes no HTML parsing logic and completely skips implementing or validating selector r |
| `deepswe:bandit-structured-nosec-directives` | 30 → 15 | 12.5 → 8.7 | The candidate completely hallucinates Bandit's architecture (inventing non-existent classes like `BaseRule` and `IssueType`) rather than implementing the core d |
| `deepswe:aiomonitor-task-snapshots-diff` | 38 → 25 | 17.9 → 8.3 | The implementation is fundamentally broken: the delta computation checks timestamps rather than comparing task IDs between snapshots, `task.get_stack()[0]` risk |
| `deepswe:expr-try-catch-errors` | 25 → 15 | 17.8 → 8.3 | The response is completely broken and unfinished, cutting off mid-sentence. Furthermore, the architecture presented is nonsensical (e.g. referencing non-existen |

Meilleurs gains : `deepswe:ofetch-per-origin-circuit-breaker` 25→30


## Reproductibilité

- `n2_ref12_deepswe16` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `deepswe16` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-04` — données : `output/moa_runs/n2_ref12_deepswe16`
- `n2_code_coder15_deepswe16` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'CODE': {'model': 'qwen2.5-coder:1.5b', 'temperature': 0.15, 'max_tokens': 900, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `deepswe16` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-04` — données : `output/moa_runs/n2_code_coder15_deepswe16`
