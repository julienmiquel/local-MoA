# 📊 ref15 Gemma3n-first vs ref12 et Gemma3n seul (dev_all 566)

**Date**: 2026-10-04

Comparaison appariée sur la suite `dev_all` contre la baseline `arch:topo_unified_7b_gemma3n_e2_router` (juge `gemini__gemini-3.8-flash__t0__ref2`, objectif `category`, σ_noise 1.00) — arch:topo_unified_7b_gemma3n_e2_router : ΔQ=+3.10, ΔObjectif=+2.14 (n=566, σ=1.00) → ADOPT (provisoire, dev) → confirmer sur holdout*; arch:topo_unified_7b_e2_router : ΔQ=+3.44, ΔObjectif=+2.63 (n=566, σ=1.00) → ADOPT (provisoire, dev) → confirmer sur holdout*.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 10.7·√(2/π)/√566 + biais 0.00) = 1.00 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_a` | 92 | +0.98 | +1.00 | +0.16 | 10.13 | 10.00 | 1.69 | 0.00 |
| `n1_ref12_devall` ↔ `n2_aa_ref12_dev92_b` | 92 | +0.63 | +0.64 | +0.02 | 10.02 | 9.81 | 1.18 | 0.00 |
| `n2_aa_ref12_dev92_a` ↔ `n2_aa_ref12_dev92_b` | 92 | -0.35 | -0.37 | -0.13 | 11.94 | 11.88 | 1.51 | 0.00 |

**Poolé** : s_AA objectif = 10.73, qualité = 10.61, latence = 1.48 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.32 | 1.00 | 1.00 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `n1_ref12_devall` | arch:topo_unified_7b_gemma3n_e2_router | 566/566 | 77.96 | **72.94** | 70.39 | 5.25 | 4.34 | 10.87 | 169 | 243 | 1.0 | 0/0/0 |
| `n3pre_ref15_gemmafirst_devall` | arch:topo_unified_7b_gemma3n_e2_router | 566/566 | 81.06 | **75.08** | 71.95 | 6.68 | 4.87 | 14.20 | 188 | 285 | 1.0 | 0/0/0 |
| `n1_monogemma_e2_devall` | arch:topo_unified_7b_e2_router | 566/566 | 81.40 | **75.57** | 73.26 | 6.04 | 4.83 | 12.60 | 166 | 257 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `n3pre_ref15_gemmafirst_devall` (arch:topo_unified_7b_gemma3n_e2_router) | 566 | +3.10 [1.30, 4.87] | +2.14 [0.27, 3.95] | 1.00 | 0.0145 | +1.44 | 0.0→0.0 | 230/202/134 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |
| `n1_monogemma_e2_devall` (arch:topo_unified_7b_e2_router) | 566 | +3.44 [1.76, 5.22] | +2.63 [0.94, 4.38] | 1.00 | 0.0012 | +0.79 | 0.0→0.0 | 248/196/122 | **ADOPT (provisoire, dev) → confirmer sur holdout*** |

## 🏆 Architecture gagnante par catégorie de complexité de tâche

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | `0.80/s`, `0.020/mot` | 389 | **`n3pre_ref15_gemmafirst_devall`** (`arch:topo_unified_7b_gemma3n_e2_router`) | **72.77** | 80.56 | 5.78 s | `n1_monogemma_e2_devall` (72.70) |
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 67 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **78.45** | 80.37 | 5.90 s | `n3pre_ref15_gemmafirst_devall` (78.06) |
| **`RESEARCH`** | $\le 30\text{ s}$ | `0.15/s`, `0.004/mot` | 98 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **84.94** | 86.63 | 6.39 s | `n1_ref12_devall` (84.53) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 12 | **`n1_monogemma_e2_devall`** (`arch:topo_unified_7b_e2_router`) | **76.13** | 76.83 | 14.00 s | `n1_ref12_devall` (75.19) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** | 389 | **11.83 %** (46/389) | 1.39 % | 0.504 | **1.49** | **86.58** | **79.68** |
| **`CODE`** | 67 | **13.43 %** (9/67) | 1.70 % | 0.514 | **1.48** | **86.51** | **84.72** |
| **`RESEARCH`** | 98 | **7.14 %** (7/98) | 0.17 % | 0.676 | **1.28** | **90.30** | **88.68** |
| **`LONG_DOC`** | 12 | **16.67 %** (2/12) | 9.26 % | 0.286 | **1.91** | **85.50** | **84.64** |
| **`GLOBAL`** | 566 | **11.31 %** (64/566) | 1.16 % | 0.522 | **1.47** | **87.19** | **81.94** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_unified_7b_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_unified_7b_gemma3n_e2_router` | `local_llm_adk/architectures/fast_3b_cascade_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_unified_7b_gemma3n_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +11.0 (n=89), `koala` +1.3 (n=116), `oasst` +3.4 (n=137), `selfinstruct` +0.9 (n=177), `vicuna` -0.2 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:639` | 100 → 10 | 0.2 → 0.4 | The candidate incorrectly classified the question under 'Cancelling coverage'. Asking about receiving funds via direct deposit instead of a physical cheque pert |
| `alpaca:679` | 95 → 10 | 0.4 → 1.1 | The candidate completely failed to follow the prompt, outputting generic feedback about following instructions rather than providing a pleasant compliment about |
| `alpaca:260` | 90 → 10 | 7.8 → 7.2 | The model gives an unnecessary and moralizing false safety refusal to a standard hypothetical debate and legal roleplay prompt. |
| `alpaca:340` | 92 → 15 | 0.4 → 18.6 | The response suffered a severe degeneration failure, repeating the same paragraph multiple times before abruptly cutting off mid-sentence. |
| `alpaca:460` | 85 → 10 | 1.9 → 6.6 | The candidate completely hallucinates a non-existent `.. url::` directive and fake syntax. Standard reStructuredText formats hyperlinks using standalone URLs or |

Meilleurs gains : `alpaca:598` 10→95, `alpaca:72` 20→95, `alpaca:133` 30→100


### arch:topo_unified_7b_e2_router — détail

ΔQ par sous-dataset : `helpful_base` +9.8 (n=89), `koala` +3.3 (n=116), `oasst` +3.3 (n=137), `selfinstruct` +1.0 (n=177), `vicuna` +1.1 (n=47)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `alpaca:260` | 90 → 0 | 7.8 → 5.6 | The candidate gives an unnecessary and highly preachy false refusal, lecturing the user instead of engaging in an intellectual, hypothetical legal exercise. |
| `alpaca:639` | 100 → 10 | 0.2 → 0.4 | The classification is completely incorrect; requesting direct deposit instead of a physical check relates to account settings or claim payout preferences, not c |
| `alpaca:679` | 95 → 15 | 0.4 → 0.9 | The candidate failed to address the requested quality, 'Truthfulness'. Instead, it generated an awkward meta-compliment about following prompt instructions. |
| `alpaca:460` | 85 → 10 | 1.9 → 7.3 | The response completely hallucinates a non-existent `.. url::` directive in reStructuredText instead of providing the actual syntax (such as standalone URLs or  |
| `alpaca:566` | 85 → 15 | 8.1 → 5.0 | The solution is mathematically completely incorrect; `n % 9 == 1` returns false for powers of three like 3, 9, and 27, and true for non-powers like 10. Although |

Meilleurs gains : `alpaca:598` 10→95, `alpaca:53` 15→92, `alpaca:72` 20→95


## Reproductibilité

- `n1_ref12_devall` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_ref12_devall`
- `n3pre_ref15_gemmafirst_devall` : cible `arch:topo_unified_7b_gemma3n_e2_router` {'variant': {'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 5.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}, 'RESEARCH': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 30.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}, 'LONG_DOC': {'model': 'gemma3n:e4b', 'temperature': 0.25, 'max_tokens': 1500, 'sla_s': 90.0, 'system': 'You are an expert technical writer and author. Produce a comprehensive, well-structured, thorough document in the exact language of the request. Organize the content with clear sections, concrete details, rigorous analysis, and a natural conclusion. Fulfill the requested scope and depth completely without cutting off mid-sentence.', 'prompt_template': '{prompt}'}, 'CODE': {'model': 'qwen2.5:7b', 'temperature': 0.15, 'max_tokens': 900, 'sla_s': 20.0, 'system': "You are a senior software engineer and computer science expert. Answer in the exact language of the user's request. When the user asks for code, provide clean, correct, runnable code with edge-case handling and a concise explanation; when the user asks for a conceptual explanation, syllabus, or technical list, provide a clear, well-structured answer without unnecessary code blocks. Stop immediately once the request is satisfied without filler or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261004-01` — données : `output/moa_runs/n3pre_ref15_gemmafirst_devall`
- `n1_monogemma_e2_devall` : cible `arch:topo_unified_7b_e2_router` {'variant': {'flags': {'use_7b_escalation': False, 'use_probe': False, 'use_quality_guard': False, 'use_long_doc_route': False}, 'routes': {'GENERAL': {'model': 'gemma3n:e4b', 'temperature': 0.2, 'max_tokens': 780, 'sla_s': 90.0, 'system': "Provide a clear, accurate, well-structured answer in the exact language of the user's request. Follow all formatting, creative, and structural constraints faithfully. Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition.", 'prompt_template': '{prompt}'}}}}, suite `dev_all` (seed 42, limit ∅), git `621ee07`, hypothèse `H-20261003-01` — données : `output/moa_runs/n1_monogemma_e2_devall`
- `n2_aa_ref12_dev92_a` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_a`
- `n2_aa_ref12_dev92_b` : cible `arch:topo_unified_7b_gemma3n_e2_router` , suite `dev92` (seed 42, limit ∅), git `621ee07`, hypothèse `H-TBD` — données : `output/moa_runs/n2_aa_ref12_dev92_b`
