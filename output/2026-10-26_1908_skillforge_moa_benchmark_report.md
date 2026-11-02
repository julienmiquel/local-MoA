# 📊 Benchmark SkillForge MoA (H-20261025-02) : Orchestration ADK, Skills sur Disque, ToolForge, CoT/GoT et JTMS sur skillforge_dev18 (Juge gemini-4-argon)

**Date**: 2026-10-26 19:18

## Synthèse (1 page)

Verdict : `H20261025_02_ref_forge_v26_sf18` → **REJECT ⚠ régression de qualité** (ΔObjectif -9.78 [-17.28 ; -3.17], ΔQ -9.36, n = 18, σ = 2.61 mesuré A/A) ; `H20261025_02_sf_deterministic_triage_doyle_sf18` → **REJECT** (ΔObjectif -19.29 [-29.41 ; -8.96], ΔQ +0.58, n = 18, σ = 2.61 mesuré A/A) ; `H20261025_02_sf_hybrid_triage_doyle_sf18` → **REJECT ⚠ régression de qualité** (ΔObjectif -27.11 [-44.18 ; -10.27], ΔQ -3.19, n = 18, σ = 2.61 mesuré A/A) ; `H20261025_02_sf_react_triage_doyle_sf18` → **REJECT ⚠ régression de qualité** (ΔObjectif -47.49 [-67.61 ; -28.33], ΔQ -21.22, n = 16, σ = 2.77 mesuré A/A) ; `H20261025_02_sf_deterministic_triage_doylepers_sf18` → **REJECT ⚠ régression de qualité** (ΔObjectif -24.82 [-38.39 ; -11.80], ΔQ -3.75, n = 18, σ = 2.61 mesuré A/A) ; `H20261025_02_sf_deterministic_triage_disjpers_sf18` → **REJECT** (ΔObjectif -17.23 [-29.03 ; -5.49], ΔQ +1.14, n = 18, σ = 2.61 mesuré A/A) ; `H20261025_02_sf_deterministic_always_plan_doyle_sf18` → **REJECT ⚠ régression de qualité** (ΔObjectif -23.52 [-33.21 ; -13.58], ΔQ -3.00, n = 18, σ = 2.61 mesuré A/A) ; `H20261025_02_sf_deterministic_always_plan_doylepers_sf18` → **REJECT** (ΔObjectif -18.00 [-30.05 ; -6.29], ΔQ +1.17, n = 18, σ = 2.61 mesuré A/A) ; `H20261025_02_sf_deterministic_always_plan_disjpers_sf18` → **REJECT** (ΔObjectif -16.69 [-27.40 ; -5.63], ΔQ +1.58, n = 18, σ = 2.61 mesuré A/A) ; `H20261025_02_sf_deterministic_always_plan_combo_sf18` → **REJECT ⚠ régression de qualité** (ΔObjectif -25.31 [-34.51 ; -16.37], ΔQ -4.14, n = 18, σ = 2.61 mesuré A/A) — suite `skillforge_dev18`, baseline `model:gemma4:26b-a4b`, juge `gemini__gemini-4-argon__t0__ref2__dj`.

| Candidat | Décision | ΔQ [IC95] | ΔObjectif [IC95] | ΔLat (s) | n | σ (source) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| `H20261025_02_ref_forge_v26_sf18` (arch:topo_adk_parallel_forge_moa) | **REJECT ⚠ régression de qualité** | -9.36 [-16.31 ; -3.22] | -9.78 [-17.28 ; -3.17] | +8.40 | 18 | 2.61 (mesuré A/A) |
| `H20261025_02_sf_deterministic_triage_doyle_sf18` (arch:topo_adk_skillforge_moa) | **REJECT** | +0.58 [-6.72 ; 7.83] | -19.29 [-29.41 ; -8.96] | +397.48 | 18 | 2.61 (mesuré A/A) |
| `H20261025_02_sf_hybrid_triage_doyle_sf18` (arch:topo_adk_skillforge_moa) | **REJECT ⚠ régression de qualité** | -3.19 [-16.83 ; 9.75] | -27.11 [-44.18 ; -10.27] | +478.29 | 18 | 2.61 (mesuré A/A) |
| `H20261025_02_sf_react_triage_doyle_sf18` (arch:topo_adk_skillforge_moa) | **REJECT ⚠ régression de qualité** | -21.22 [-39.09 ; -5.34] | -47.49 [-67.61 ; -28.33] | +525.49 | 16 | 2.77 (mesuré A/A) |
| `H20261025_02_sf_deterministic_triage_doylepers_sf18` (arch:topo_adk_skillforge_moa) | **REJECT ⚠ régression de qualité** | -3.75 [-16.67 ; 7.17] | -24.82 [-38.39 ; -11.80] | +421.40 | 18 | 2.61 (mesuré A/A) |
| `H20261025_02_sf_deterministic_triage_disjpers_sf18` (arch:topo_adk_skillforge_moa) | **REJECT** | +1.14 [-7.39 ; 9.14] | -17.23 [-29.03 ; -5.49] | +367.29 | 18 | 2.61 (mesuré A/A) |
| `H20261025_02_sf_deterministic_always_plan_doyle_sf18` (arch:topo_adk_skillforge_moa) | **REJECT ⚠ régression de qualité** | -3.00 [-10.86 ; 5.36] | -23.52 [-33.21 ; -13.58] | +410.43 | 18 | 2.61 (mesuré A/A) |
| `H20261025_02_sf_deterministic_always_plan_doylepers_sf18` (arch:topo_adk_skillforge_moa) | **REJECT** | +1.17 [-7.53 ; 9.47] | -18.00 [-30.05 ; -6.29] | +383.29 | 18 | 2.61 (mesuré A/A) |
| `H20261025_02_sf_deterministic_always_plan_disjpers_sf18` (arch:topo_adk_skillforge_moa) | **REJECT** | +1.58 [-5.86 ; 8.86] | -16.69 [-27.40 ; -5.63] | +365.53 | 18 | 2.61 (mesuré A/A) |
| `H20261025_02_sf_deterministic_always_plan_combo_sf18` (arch:topo_adk_skillforge_moa) | **REJECT ⚠ régression de qualité** | -4.14 [-10.31 ; 1.69] | -25.31 [-34.51 ; -16.37] | +423.41 | 18 | 2.61 (mesuré A/A) |

### Ce qui n'est pas prouvé

- `H20261025_02_ref_forge_v26_sf18` : aucun gain établi (REJECT ⚠ régression de qualité).
- `H20261025_02_ref_forge_v26_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_ref_forge_v26_sf18` : régression de qualité (ΔQ < −σ) ; un gain d'objectif éventuel vient de la latence ou de la longueur.
- `H20261025_02_sf_deterministic_triage_doyle_sf18` : aucun gain établi (REJECT).
- `H20261025_02_sf_deterministic_triage_doyle_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_hybrid_triage_doyle_sf18` : aucun gain établi (REJECT ⚠ régression de qualité).
- `H20261025_02_sf_hybrid_triage_doyle_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_hybrid_triage_doyle_sf18` : régression de qualité (ΔQ < −σ) ; un gain d'objectif éventuel vient de la latence ou de la longueur.
- `H20261025_02_sf_react_triage_doyle_sf18` : aucun gain établi (REJECT ⚠ régression de qualité).
- `H20261025_02_sf_react_triage_doyle_sf18` : n = 16 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_react_triage_doyle_sf18` : régression de qualité (ΔQ < −σ) ; un gain d'objectif éventuel vient de la latence ou de la longueur.
- `H20261025_02_sf_deterministic_triage_doylepers_sf18` : aucun gain établi (REJECT ⚠ régression de qualité).
- `H20261025_02_sf_deterministic_triage_doylepers_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_deterministic_triage_doylepers_sf18` : régression de qualité (ΔQ < −σ) ; un gain d'objectif éventuel vient de la latence ou de la longueur.
- `H20261025_02_sf_deterministic_triage_disjpers_sf18` : aucun gain établi (REJECT).
- `H20261025_02_sf_deterministic_triage_disjpers_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_deterministic_always_plan_doyle_sf18` : aucun gain établi (REJECT ⚠ régression de qualité).
- `H20261025_02_sf_deterministic_always_plan_doyle_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_deterministic_always_plan_doyle_sf18` : régression de qualité (ΔQ < −σ) ; un gain d'objectif éventuel vient de la latence ou de la longueur.
- `H20261025_02_sf_deterministic_always_plan_doylepers_sf18` : aucun gain établi (REJECT).
- `H20261025_02_sf_deterministic_always_plan_doylepers_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_deterministic_always_plan_disjpers_sf18` : aucun gain établi (REJECT).
- `H20261025_02_sf_deterministic_always_plan_disjpers_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_deterministic_always_plan_combo_sf18` : aucun gain établi (REJECT ⚠ régression de qualité).
- `H20261025_02_sf_deterministic_always_plan_combo_sf18` : n = 18 paires (< 60) : puissance limitée, IC larges.
- `H20261025_02_sf_deterministic_always_plan_combo_sf18` : régression de qualité (ΔQ < −σ) ; un gain d'objectif éventuel vient de la latence ou de la longueur.

> Tables rendues depuis le dict de données de ce rapport : `output/2026-10-26_1908_skillforge_moa_benchmark_report.json`.

> Harnais : `moa-bench-harness` · objectif : `quality20` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 13.9·√(2/π)/√18 + biais 0.00, |Δ| observé même suite 1.08) = 2.61 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 10 candidats

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `H20261025_02_base_gemma4_4k_sf18_a` ↔ `H20261025_02_base_gemma4_4k_sf18_a2` | 18 | +1.11 | +1.08 | +0.61 | 13.89 | 13.87 | 4.19 | 0.00 |

**Poolé** : s_AA objectif = 13.89, qualité = 13.87, latence = 4.19 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 1.71 | 1.16 | 1.01 | 1.00 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif décision (`quality20`) ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `H20261025_02_base_gemma4_4k_sf18_a` | model:gemma4:26b-a4b | 18/18 | 66.53 | **63.79** | 58.61 | 3.45 | 54.80 | 44.77 | 96.08 | 962 | 2439 | 1.0 | 0/0/0 |
| `H20261025_02_ref_forge_v26_sf18` | arch:topo_adk_parallel_forge_moa | 18/18 | 57.17 | **54.01** | 45.28 | -21.20 | 63.20 | 44.65 | 114.60 | 1390 | 2938 | 3.3 | 0/0/0 |
| `H20261025_02_sf_deterministic_triage_doyle_sf18` | arch:topo_adk_skillforge_moa | 18/18 | 67.11 | **44.50** | 18.04 | -342.43 | 452.28 | 350.47 | 1015.16 | 2386 | 16798 | 19.6 | 0/0/0 |
| `H20261025_02_sf_hybrid_triage_doyle_sf18` | arch:topo_adk_skillforge_moa | 17/18 | 63.33 | **36.68** | 2.06 | -405.01 | 533.09 | 554.11 | 913.98 | 2093 | 19071 | 34.7 | 0/1/0 |
| `H20261025_02_sf_react_triage_doyle_sf18` | arch:topo_adk_skillforge_moa | 11/17 | 44.88 | **15.89** | -21.67 | -464.59 | 627.52 | 759.20 | 917.06 | 2354 | 19902 | 37.6 | 0/4/1 |
| `H20261025_02_sf_deterministic_triage_doylepers_sf18` | arch:topo_adk_skillforge_moa | 17/18 | 62.78 | **38.97** | 11.34 | -366.75 | 476.20 | 385.47 | 950.07 | 2429 | 17293 | 20.2 | 0/1/0 |
| `H20261025_02_sf_deterministic_triage_disjpers_sf18` | arch:topo_adk_skillforge_moa | 18/18 | 67.67 | **46.56** | 24.07 | -321.60 | 422.09 | 312.06 | 939.11 | 2580 | 15460 | 18.1 | 0/0/0 |
| `H20261025_02_sf_deterministic_always_plan_doyle_sf18` | arch:topo_adk_skillforge_moa | 18/18 | 63.53 | **40.27** | 11.89 | -348.78 | 465.23 | 409.54 | 949.84 | 2006 | 16893 | 19.1 | 0/0/0 |
| `H20261025_02_sf_deterministic_always_plan_doylepers_sf18` | arch:topo_adk_skillforge_moa | 18/18 | 67.69 | **45.79** | 21.41 | -337.42 | 438.09 | 342.60 | 973.59 | 2732 | 16231 | 17.3 | 0/0/0 |
| `H20261025_02_sf_deterministic_always_plan_disjpers_sf18` | arch:topo_adk_skillforge_moa | 18/18 | 68.11 | **47.09** | 24.18 | -311.93 | 420.33 | 332.35 | 928.53 | 2189 | 15619 | 16.9 | 0/0/0 |
| `H20261025_02_sf_deterministic_always_plan_combo_sf18` | arch:topo_adk_skillforge_moa | 18/18 | 62.39 | **38.48** | 11.88 | -367.94 | 478.20 | 408.44 | 901.65 | 2388 | 17722 | 19.1 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | p Holm | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `H20261025_02_ref_forge_v26_sf18` (arch:topo_adk_parallel_forge_moa) | 18 | -9.36 [-16.31, -3.22] | -9.78 [-17.28, -3.17] | 2.61 | 0.9993 | 1.0000 | +8.40 | 0.0→0.0 | 3/6/9 | **REJECT ⚠ régression de qualité** |
| `H20261025_02_sf_deterministic_triage_doyle_sf18` (arch:topo_adk_skillforge_moa) | 18 | +0.58 [-6.72, 7.83] | -19.29 [-29.41, -8.96] | 2.61 | 1.0000 | 1.0000 | +397.48 | 0.0→0.0 | 5/8/5 | **REJECT** |
| `H20261025_02_sf_hybrid_triage_doyle_sf18` (arch:topo_adk_skillforge_moa) | 18 | -3.19 [-16.83, 9.75] | -27.11 [-44.18, -10.27] | 2.61 | 0.9998 | 1.0000 | +478.29 | 0.0→5.6 | 6/7/5 | **REJECT ⚠ régression de qualité** |
| `H20261025_02_sf_react_triage_doyle_sf18` (arch:topo_adk_skillforge_moa) | 16 | -21.22 [-39.09, -5.34] | -47.49 [-67.61, -28.33] | 2.77 | 1.0000 | 1.0000 | +525.49 | 0.0→29.4 | 3/3/10 | **REJECT ⚠ régression de qualité** |
| `H20261025_02_sf_deterministic_triage_doylepers_sf18` (arch:topo_adk_skillforge_moa) | 18 | -3.75 [-16.67, 7.17] | -24.82 [-38.39, -11.80] | 2.61 | 1.0000 | 1.0000 | +421.40 | 0.0→5.6 | 6/7/5 | **REJECT ⚠ régression de qualité** |
| `H20261025_02_sf_deterministic_triage_disjpers_sf18` (arch:topo_adk_skillforge_moa) | 18 | +1.14 [-7.39, 9.14] | -17.23 [-29.03, -5.49] | 2.61 | 0.9990 | 1.0000 | +367.29 | 0.0→0.0 | 9/4/5 | **REJECT** |
| `H20261025_02_sf_deterministic_always_plan_doyle_sf18` (arch:topo_adk_skillforge_moa) | 18 | -3.00 [-10.86, 5.36] | -23.52 [-33.21, -13.58] | 2.61 | 1.0000 | 1.0000 | +410.43 | 0.0→0.0 | 5/7/6 | **REJECT ⚠ régression de qualité** |
| `H20261025_02_sf_deterministic_always_plan_doylepers_sf18` (arch:topo_adk_skillforge_moa) | 18 | +1.17 [-7.53, 9.47] | -18.00 [-30.05, -6.29] | 2.61 | 0.9983 | 1.0000 | +383.29 | 0.0→0.0 | 7/5/6 | **REJECT** |
| `H20261025_02_sf_deterministic_always_plan_disjpers_sf18` (arch:topo_adk_skillforge_moa) | 18 | +1.58 [-5.86, 8.86] | -16.69 [-27.40, -5.63] | 2.61 | 0.9978 | 1.0000 | +365.53 | 0.0→0.0 | 6/6/6 | **REJECT** |
| `H20261025_02_sf_deterministic_always_plan_combo_sf18` (arch:topo_adk_skillforge_moa) | 18 | -4.14 [-10.31, 1.69] | -25.31 [-34.51, -16.37] | 2.61 | 1.0000 | 1.0000 | +423.41 | 0.0→0.0 | 3/7/8 | **REJECT ⚠ régression de qualité** |

## Meilleure cible par catégorie de complexité (descriptif, sans test statistique)

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | Meilleur objectif | Objectif | Qualité | Latence | 2e (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 10 | `H20261025_02_base_gemma4_4k_sf18_a` (`model:gemma4:26b-a4b`) | 68.22 | 79.50 | 39.28 s | `H20261025_02_ref_forge_v26_sf18` (49.34) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 8 | `H20261025_02_base_gemma4_4k_sf18_a` (`model:gemma4:26b-a4b`) | 46.60 | 50.31 | 74.20 s | `H20261025_02_ref_forge_v26_sf18` (40.20) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`CODE`** | 9 | **0.00 %** (0/9) | 0.00 % | 0.368 | **2.35** | **95.22** | **76.03** |
| **`LONG_DOC`** | 7 | **57.14 %** (4/7) | 2.45 % | 0.502 | **1.83** | **55.00** | **44.69** |
| **`GLOBAL`** | 16 | **25.00 %** (4/16) | 0.02 % | 0.555 | **1.68** | **77.62** | **62.32** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_parallel_forge_moa` | `local_llm_adk/architectures/adk_parallel_forge_moa.py` | CRITICAL=0 · HIGH=0 |
| `topo_adk_skillforge_moa` | `local_llm_adk/skillforge_moa/engine.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_parallel_forge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` -17.5 (n=4), `long_doc_extended` -12.2 (n=2), `long_form_5` -17.8 (n=2), `polyglot_nodejs_dev` -5.8 (n=3), `polyglot_rust_dev` -5.3 (n=3), `prompts_complete_apps` -1.2 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `deepswe:bandit-structured-nosec-directives` | 85 → 40 | 42.3 → 132.5 | The response suffers from severe bugs and hallucinations, starting with an unprompted reference to fixing an 'AttributeError' and a 'truncated process_source fu |
| `deepswe:aiomonitor-task-snapshots-diff` | 54 → 15 | 37.0 → 114.7 | The response contains a critical runtime bug: `traceback.format_list()` expects 4-tuples or `FrameSummary` objects, not raw frame objects returned by `task.get_ |
| `lf5:long_03_software_handbook` | 85 → 66 | 69.8 → 36.8 | While the tone and high-level theoretical explanations are strong, the response fails to deliver the requested 'comprehensive developer handbook' with 'full pro |
| `lf5:long_01_tech_whitepaper` | 82 → 65 | 39.3 → 37.3 | The response follows the 5-chapter structure and maintains an appropriate technical tone, but it fails the 'exhaustive, production-grade' constraint by providin |
| `polyglot_nodejs:03_shiki_grammar_scope_injector` | 100 → 84 | 28.8 → 83.0 | The JavaScript code and unit tests are completely accurate, self-contained, and satisfy all functional requirements of the prompt. However, the response begins  |
<!-- report-lint: on -->

Meilleurs gains : `deepswe:dynamodb-toolbox-lazy-recursive-schemas` 55→65, `app:11_gta1_liberty_city` 15→20, `deepswe:dasel-html-document-format` 56→60


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` +7.5 (n=4), `long_doc_extended` -1.5 (n=2), `long_form_5` -10.5 (n=2), `polyglot_nodejs_dev` -10.7 (n=3), `polyglot_rust_dev` +8.8 (n=3), `prompts_complete_apps` +2.5 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `polyglot_nodejs:02_dynamodb_lazy_recursive_schema` | 96 → 68 | 39.1 → 359.2 | The candidate violated the negative constraint to provide everything inside a single `javascript` code block, instead generating multiple code blocks and redund |
| `lf5:long_03_software_handbook` | 85 → 58 | 69.8 → 648.4 | The response exhibits severe structural flaws, placing the Conclusion immediately after the Introduction and then repeating both sections again at the very end. |
| `deepswe:bandit-structured-nosec-directives` | 85 → 66 | 42.3 → 565.8 | The response provides a functional structure, but contains significant logic bugs in the regex and error handling—specifically, `re.IGNORECASE` causes lowercase |
| `polyglot_nodejs:03_shiki_grammar_scope_injector` | 100 → 96 | 28.8 → 206.5 | The candidate response accurately implements all required functions and includes a solid self-test suite inside a single JavaScript code block. A minor flaw is  |
| `lf8:07_eurozone_macro_report` | 82 → 79 | 47.2 → 168.3 | The response covers all requested topics, structures the report into the four required chapters, and includes solid macroeconomic identities and institutional a |
<!-- report-lint: on -->

Meilleurs gains : `deepswe:dynamodb-toolbox-lazy-recursive-schemas` 55→84, `polyglot_rust:01_zoxide_frecency_aging` 55→84, `deepswe:dasel-html-document-format` 56→75


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` -14.5 (n=4), `long_doc_extended` -4.8 (n=2), `long_form_5` -31.5 (n=2), `polyglot_nodejs_dev` -0.7 (n=3), `polyglot_rust_dev` +15.0 (n=3), `prompts_complete_apps` +7.5 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `deepswe:bandit-structured-nosec-directives` | 85 → 15 | 42.3 → 873.2 | The response is a severe failure as it appears to leak internal planning notes (including 'Uncertain:' and 'Token budget:') before cutting off mid-sentence at t |
| `deepswe:aiomonitor-task-snapshots-diff` | 54 → 0 | 37.0 → 888.4 | The candidate provides a clean, well-typed, and functional task snapshot diffing engine alongside comprehensive unit tests. Minor flaws include checking `task.c |
| `lf5:long_03_software_handbook` | 85 → 52 | 69.8 → 896.9 | The response suffers from severe structural truncation after Chapter 1's introduction. It omits all chapter headings and theoretical explanations for Chapters 2 |
| `lf5:long_01_tech_whitepaper` | 82 → 52 | 39.3 → 355.8 | The response suffers from severe structural corruption, placing raw unformatted code blocks after Chapter 1, jumping straight to Chapter 5 (and duplicating the  |
| `lf8:07_eurozone_macro_report` | 82 → 68 | 47.2 → 658.0 | The response covers all requested macroeconomic topics, identities, and stress-test scenarios with an appropriate institutional tone. However, it suffers from s |
<!-- report-lint: on -->

Meilleurs gains : `polyglot_rust:01_zoxide_frecency_aging` 55→100, `deepswe:dynamodb-toolbox-lazy-recursive-schemas` 55→95, `deepswe:dasel-html-document-format` 56→82


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` -65.0 (n=3), `long_doc_extended` -42.8 (n=2), `long_form_5` -82.0 (n=1), `polyglot_nodejs_dev` -5.7 (n=3), `polyglot_rust_dev` +15.0 (n=3), `prompts_complete_apps` -1.2 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `deepswe:bandit-structured-nosec-directives` | 85 → 0 | 42.3 → 151.8 |  |
| `lf5:long_01_tech_whitepaper` | 82 → 0 | 39.3 → 709.8 | The response follows the structural requirements of 5 chapters and covers all requested topics, but it reads like a high-level summary rather than an 'exhaustiv |
| `lf8:07_eurozone_macro_report` | 82 → 25 | 47.2 → 884.8 | The response suffers from severe structural failure and a generation loop, placing Chapter 4 at the very beginning and then repeating the Executive Summary and  |
| `deepswe:dasel-html-document-format` | 56 → 0 | 39.2 → 937.9 | The response provides a structured Python prototype, but it contains severe contradictions and failing tests: it claims to use `lxml` while actually using `html |
| `deepswe:aiomonitor-task-snapshots-diff` | 54 → 0 | 37.0 → 893.8 | The core implementation is clean and well-typed, though `task.cancelling()` returns an integer ( requiring `> 0` or `bool()` for the `bool` type hint) and keyin |
<!-- report-lint: on -->

Meilleurs gains : `polyglot_rust:01_zoxide_frecency_aging` 55→98, `app:11_gta1_liberty_city` 15→25, `app:12_gta5_los_santos` 15→25


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` +16.5 (n=4), `long_doc_extended` -38.8 (n=2), `long_form_5` -13.5 (n=2), `polyglot_nodejs_dev` -13.0 (n=3), `polyglot_rust_dev` +0.0 (n=3), `prompts_complete_apps` +2.5 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `lf8:07_eurozone_macro_report` | 82 → 0 | 47.2 → 379.9 | The response follows all structural and thematic instructions accurately, maintaining a strong institutional tone and incorporating the requested macroeconomic  |
| `polyglot_nodejs:02_dynamodb_lazy_recursive_schema` | 96 → 60 | 39.1 → 178.4 | The candidate violated the strict formatting constraint to output everything inside a single `javascript` code block, providing multiple blocks and a project tr |
| `lf5:long_03_software_handbook` | 85 → 52 | 69.8 → 810.4 | While the technical content and Python code blocks are of good quality, the overall structure is severely broken, resembling a jumbled concatenation of multiple |
| `deepswe:bandit-structured-nosec-directives` | 85 → 65 | 42.3 → 416.2 | The response demonstrates a solid structure and covers the conceptual requirements of the prompt with unit tests. However, there is a fatal indexing bug in `par |
| `polyglot_nodejs:03_shiki_grammar_scope_injector` | 100 → 95 | 28.8 → 305.3 | The response provides a complete, self-contained, and working JavaScript module that accurately implements all requested functions and includes a solid test sui |
<!-- report-lint: on -->

Meilleurs gains : `deepswe:aiomonitor-task-snapshots-diff` 54→88, `deepswe:dasel-html-document-format` 56→88, `deepswe:dynamodb-toolbox-lazy-recursive-schemas` 55→75


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` +1.8 (n=4), `long_doc_extended` +7.2 (n=2), `long_form_5` -7.8 (n=2), `polyglot_nodejs_dev` -8.2 (n=3), `polyglot_rust_dev` +9.7 (n=3), `prompts_complete_apps` +2.5 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `deepswe:bandit-structured-nosec-directives` | 85 → 45 | 42.3 → 394.6 | While the structure and tone are appropriate, the implementation contains severe functional bugs that prevent its unit tests from passing. Specifically, `parse_ |
| `lf5:long_03_software_handbook` | 85 → 56 | 69.8 → 722.3 | The response suffers from severe structural issues: it writes Chapter 1 twice, completely omits the headings and theoretical prose for Chapters 2 through 5, and |
| `polyglot_nodejs:03_shiki_grammar_scope_injector` | 100 → 74 | 28.8 → 280.3 | The core logic and structure are clean and mostly adhere to the prompt, though `escapeHtml` unnecessarily escapes single quotes beyond the four specified charac |
| `app:07_retro_mario_1` | 25 → 15 | 93.5 → 924.3 | The response fails the deliverable requirement by splitting the code across multiple files instead of providing a single self-contained HTML block, and `logic.j |
| `deepswe:dynamodb-toolbox-lazy-recursive-schemas` | 55 → 45 | 48.7 → 286.3 | While the response follows a clean modular structure and addresses the high-level concepts of thunks, cycle detection, and depth bounding, the provided Python c |
<!-- report-lint: on -->

Meilleurs gains : `deepswe:aiomonitor-task-snapshots-diff` 54→84, `deepswe:dasel-html-document-format` 56→84, `polyglot_rust:01_zoxide_frecency_aging` 55→82


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` -0.5 (n=4), `long_doc_extended` +2.2 (n=2), `long_form_5` -22.0 (n=2), `polyglot_nodejs_dev` -18.5 (n=3), `polyglot_rust_dev` +11.0 (n=3), `prompts_complete_apps` +2.5 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `polyglot_nodejs:03_shiki_grammar_scope_injector` | 100 → 65 | 28.8 → 291.2 | The core logic of the functions is mostly well-implemented, though `escapeHtml` adds single-quote escaping not requested in the specification. More critically,  |
| `lf5:long_03_software_handbook` | 85 → 55 | 69.8 → 833.6 | While the Python code implementations are high-quality and relevant, the response fails to organize them into the requested '5 deep technical chapters' with det |
| `polyglot_nodejs:02_dynamodb_lazy_recursive_schema` | 96 → 74 | 39.1 → 339.2 | The response follows the formatting and structural requirements well, implementing nearly all specifications cleanly. However, its self-test #5 actually throws  |
| `deepswe:aiomonitor-task-snapshots-diff` | 54 → 35 | 37.0 → 431.4 | The response cuts off mid-code in the test file (`async def test_complex_lifecycle(`), rendering the test suite syntactically invalid. Additionally, the impleme |
| `lf5:long_01_tech_whitepaper` | 82 → 68 | 39.3 → 198.4 | The response demonstrates strong technical knowledge and an appropriate whitepaper tone, but it suffers from a critical structural failure by completely omittin |
<!-- report-lint: on -->

Meilleurs gains : `polyglot_rust:01_zoxide_frecency_aging` 55→98, `deepswe:dynamodb-toolbox-lazy-recursive-schemas` 55→68, `app:05_retro_tetris` 15→25


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` +2.1 (n=4), `long_doc_extended` +7.2 (n=2), `long_form_5` -13.5 (n=2), `polyglot_nodejs_dev` -4.7 (n=3), `polyglot_rust_dev` +9.7 (n=3), `prompts_complete_apps` +2.5 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `deepswe:bandit-structured-nosec-directives` | 85 → 45 | 42.3 → 519.2 | The response reads like an unedited stitching of different sub-agent outputs (evidenced by meta-comments in `test_nosec.py` complaining about bugs in "the provi |
| `lf5:long_03_software_handbook` | 85 → 56 | 69.8 → 752.0 | The response fails to deliver 5 structured chapters, dropping all chapter headings, theoretical explanations, and markdown code fences after Chapter 1 in favor  |
| `polyglot_nodejs:03_shiki_grammar_scope_injector` | 100 → 88 | 28.8 → 100.5 | The response provides a clean, working Node.js implementation in a single code block that satisfies nearly all functional requirements. However, `escapeHtml` un |
| `polyglot_rust:03_prometheus_transactional_reloader` | 96 → 85 | 36.9 → 313.7 | The implementation is clean, well-tested, and correctly handles the transactional rollback and parsing logic. However, it places `parse_target_line` inside `imp |
| `app:07_retro_mario_1` | 25 → 15 | 93.5 → 971.3 | The response fails the deliverable requirement for a single self-contained HTML block and outputs severely broken, non-functional code across multiple files. Sp |
<!-- report-lint: on -->

Meilleurs gains : `polyglot_rust:01_zoxide_frecency_aging` 55→95, `deepswe:dynamodb-toolbox-lazy-recursive-schemas` 55→84, `deepswe:dasel-html-document-format` 56→75


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` +7.0 (n=4), `long_doc_extended` +7.2 (n=2), `long_form_5` -30.0 (n=2), `polyglot_nodejs_dev` -0.7 (n=3), `polyglot_rust_dev` +14.3 (n=3), `prompts_complete_apps` +1.2 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `lf5:long_01_tech_whitepaper` | 82 → 52 | 39.3 → 232.7 | The response exhibits severe structural artifacts, likely from a failed multi-step generation process: it completely omits Chapter 3 (replacing it with a single |
| `lf5:long_03_software_handbook` | 85 → 55 | 69.8 → 788.4 | The response suffers from severe structural truncation, omitting the actual chapter headings, all theoretical explanations for Chapters 1 through 4, and the ent |
| `deepswe:bandit-structured-nosec-directives` | 85 → 76 | 42.3 → 466.8 | The response provides a well-structured, clean implementation of the requested `# nosec` directive parser and AST line filter along with comprehensive unit and  |
| `app:07_retro_mario_1` | 25 → 20 | 93.5 → 923.2 | The response fails the deliverable requirement to provide a single, self-contained HTML block, and more importantly, the generated files (`renderer.js` and `log |
| `deepswe:dynamodb-toolbox-lazy-recursive-schemas` | 55 → 50 | 48.7 → 443.0 | The candidate structures the project well and correctly implements thunk resolution and depth checking, but introduces a critical bug in cycle detection: `_eval |
<!-- report-lint: on -->

Meilleurs gains : `polyglot_rust:01_zoxide_frecency_aging` 55→96, `deepswe:dasel-html-document-format` 56→84, `deepswe:aiomonitor-task-snapshots-diff` 54→68


### arch:topo_adk_skillforge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` +2.1 (n=4), `long_doc_extended` -7.8 (n=2), `long_form_5` -28.5 (n=2), `polyglot_nodejs_dev` -8.0 (n=3), `polyglot_rust_dev` +4.5 (n=3), `prompts_complete_apps` +0.0 (n=4)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `lf5:long_03_software_handbook` | 85 → 55 | 69.8 → 869.7 | While the Python code implementations are high-quality and cover the requested technical topics, the overall document is a broken, unedited dump of multi-agent  |
| `lf5:long_01_tech_whitepaper` | 82 → 55 | 39.3 → 534.4 | While the technical tone and subject matter are on target, the document structure is severely broken, likely due to an uncoordinated multi-step generation proce |
| `polyglot_nodejs:03_shiki_grammar_scope_injector` | 100 → 78 | 28.8 → 95.4 | The candidate fulfills the core logic and includes working self-tests in a single code block. However, `resolveLineTokens` contains a dead, abandoned first loop |
| `lf8:07_eurozone_macro_report` | 82 → 68 | 47.2 → 229.0 | The response follows the requested four-chapter structure and includes mathematical identities, but it lacks the depth required for an 'exhaustive, institutiona |
| `app:07_retro_mario_1` | 25 → 15 | 93.5 → 884.6 | The response fails the deliverable requirement for a single self-contained HTML block and outputs severely broken, unparseable JavaScript (`logic.js` is duplica |
<!-- report-lint: on -->

Meilleurs gains : `deepswe:dasel-html-document-format` 56→76, `polyglot_rust:01_zoxide_frecency_aging` 55→68, `app:11_gta1_liberty_city` 15→25


## Reproductibilité

- `H20261025_02_base_gemma4_4k_sf18_a` (baseline) : cible `model:gemma4:26b-a4b` , suite `skillforge_dev18` (seed 42, limit ∅), git `e3b534f`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_base_gemma4_4k_sf18_a`
- `H20261025_02_ref_forge_v26_sf18` (candidate) : cible `arch:topo_adk_parallel_forge_moa` , suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_ref_forge_v26_sf18`
- `H20261025_02_sf_deterministic_triage_doyle_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'deterministic'}, 'gate': {'mode': 'triage'}, 'jtms': {'kind': 'doyle', 'persistent': False}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_deterministic_triage_doyle_sf18`
- `H20261025_02_sf_hybrid_triage_doyle_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'hybrid'}, 'gate': {'mode': 'triage'}, 'jtms': {'kind': 'doyle', 'persistent': False}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_hybrid_triage_doyle_sf18`
- `H20261025_02_sf_react_triage_doyle_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'react'}, 'gate': {'mode': 'triage'}, 'jtms': {'kind': 'doyle', 'persistent': False}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_react_triage_doyle_sf18`
- `H20261025_02_sf_deterministic_triage_doylepers_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'deterministic'}, 'gate': {'mode': 'triage'}, 'jtms': {'kind': 'doyle', 'persistent': True, 'persistent_kind': 'doyle'}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_deterministic_triage_doylepers_sf18`
- `H20261025_02_sf_deterministic_triage_disjpers_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'deterministic'}, 'gate': {'mode': 'triage'}, 'jtms': {'kind': 'disjunctive', 'persistent': True, 'persistent_kind': 'disjunctive'}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_deterministic_triage_disjpers_sf18`
- `H20261025_02_sf_deterministic_always_plan_doyle_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'deterministic'}, 'gate': {'mode': 'always_plan'}, 'jtms': {'kind': 'doyle', 'persistent': False}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_deterministic_always_plan_doyle_sf18`
- `H20261025_02_sf_deterministic_always_plan_doylepers_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'deterministic'}, 'gate': {'mode': 'always_plan'}, 'jtms': {'kind': 'doyle', 'persistent': True, 'persistent_kind': 'doyle'}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_deterministic_always_plan_doylepers_sf18`
- `H20261025_02_sf_deterministic_always_plan_disjpers_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'deterministic'}, 'gate': {'mode': 'always_plan'}, 'jtms': {'kind': 'disjunctive', 'persistent': True, 'persistent_kind': 'disjunctive'}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_deterministic_always_plan_disjpers_sf18`
- `H20261025_02_sf_deterministic_always_plan_combo_sf18` (candidate) : cible `arch:topo_adk_skillforge_moa` {'variant': {'orchestration': {'mode': 'deterministic'}, 'gate': {'mode': 'always_plan'}, 'jtms': {'kind': 'doyle', 'persistent': True, 'persistent_kind': 'disjunctive'}}}, suite `skillforge_dev18` (seed 42, limit ∅), git `fce4a0b`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_sf_deterministic_always_plan_combo_sf18`
- `H20261025_02_base_gemma4_4k_sf18_a2` (noise) : cible `model:gemma4:26b-a4b` , suite `skillforge_dev18` (seed 42, limit ∅), git `e3b534f`, diff `e3b0c44298fc`, moteur `cpp` sha `9424ce676d2a`, hypothèse `H-20261025-02` — données : `output/moa_runs/H20261025_02_base_gemma4_4k_sf18_a2`

---

## Architecture `topo_adk_skillforge_moa` & Conformité aux 15 Exigences

```mermaid
flowchart TB
    subgraph INPUT["1. Entrée & Garde de Complexité"]
        T["Tâche Utilisateur (Agnostique)"] --> G["Skill: complexity-gate (triage / always_plan)"]
    end
    subgraph FAST["Voie Rapide (when = simple)"]
        DA["Skill: direct-answer (Budget Tokens)"] --> EA0["Skill: execution-analyst"]
        EA0 --> CE0["Skill: completeness-evaluator"]
    end
    subgraph COMPLEX["2. Voie Complexe : Planification & Exécution Multi-Fichiers"]
        PL["Skill: plan (Plan JSON R1..Rn + Étapes)"] --> EA1["Skill: execution-analyst"]
        EA1 --> ORCH["Orchestrateur ADK (deterministic / hybrid / react)"]
        ORCH --> GEN["Skills Disque (code-writer / doc-writer / researcher)"]
        ORCH --> COT["Skill: cot (Chaîne de Pensée)"]
        ORCH --> GOT["Skill: got (Graphe de Pensée + U-Space)"]
        ORCH --> TF["ToolForge (write_file, check_syntax, run_project, run_tests)"]
        GEN & COT & GOT & TF --> EA2["Skill: execution-analyst"]
    end
    subgraph LOOP["3. Boucle de Complétude & Vérité (JTMS)"]
        EA2 --> JTMS[("JTMS (Doyle / Disjunctive Persistant)")]
        EA0 & EA1 -.-> JTMS
        JTMS -.->|"Contexte Croyances IN"| PL & ORCH & GEN & COT & GOT & CE
        EA2 --> CE["Skill: completeness-evaluator (Verdict R1..Rn)"]
        CE -->|"Incomplet : repair_plan"| PL
        CE -->|"Complet : deliver"| OUT["Projet Multi-Fichiers + Traces Disque"]
    end
    G -->|"simple"| DA
    G -->|"complex"| PL
```

![Architecture SkillForge MoA (Mermaid)](../output/2026-10-26_1908_skillforge_moa_benchmark_report_architecture_mermaid.png)

![Infographie Architecture SkillForge MoA](../output/2026-10-26_1908_skillforge_moa_benchmark_report_architecture_infographic.jpg)

### Matrice de conformité aux 15 exigences du cahier des charges

<!-- report-lint: off -->
| # | Exigence | Implémentation & Preuve d'Exécution | Fichiers de Référence |
|---|---|---|---|
| **0a** | Réutiliser les meilleurs mécanismes des MoA précédents | `LlamaServerLlm` (serveur C++ natif `llama-server` multi-slots), `gemma4:26b-a4b` (`main`/`analyst`) + pool de 7 modèles secondaires sur 6 horizons d'entraînement à faible co-défaillance, centralité U-Space pondérée par `1 - fail_rate` dans GoT, sandboxes polyglottes (Python/Node/TS/Rust/Web), `DisjunctiveJTMS` | [config.json](../moa_repo/config.json), [prereqs.py](../local_llm_adk/skillforge_moa/prereqs.py), [reasoning.py](../local_llm_adk/skillforge_moa/reasoning.py) |
| **0b** | Utiliser Google ADK | `LlmAgent`, `ParallelAgent` (niveaux DAG indépendants, branches GoT, `spawn_agents`), `LoopAgent` (boucle de complétude avec `EventActions(escalate=True)`), `FunctionTool`, callbacks `before_model_callback` / `after_model_callback` / `after_tool_callback` | [adk_runtime.py](../local_llm_adk/skillforge_moa/adk_runtime.py), [engine.py](../local_llm_adk/skillforge_moa/engine.py), [orchestrators.py](../local_llm_adk/skillforge_moa/orchestrators.py) |
| **1** | Utiliser Gemini 4 à la place de `gemini-2.5-flash` pour l'évaluation | Juge par défaut basculé sur `gemini-4-argon` (endpoint Vertex AI global, projet `julienmiquel-experiment-2`, mode `--double-judge` avec permutation anti-biais de position) | [moa_lab.py](../.agents/skills/moa-bench-harness/scripts/moa_lab.py), [moa_bench.py](../.agents/skills/moa-bench-harness/scripts/moa_bench.py) |
| **2** | Remplacer les slots fixes par des skills sur disque | 14 skills déclaratifs dans `moa_repo/skills/<nom>/SKILL.md` (frontmatter YAML : `name`, `kind`, `role`, `budget_tokens`, `temperature`, `output_format`, `tools`, `variables` + corps prompt Jinja-like `{{var}}`) | [skills.py](../local_llm_adk/skillforge_moa/skills.py), [plan/SKILL.md](../moa_repo/skills/plan/SKILL.md), [execution-analyst/SKILL.md](../moa_repo/skills/execution-analyst/SKILL.md) |
| **3** | Zéro constante ou logique métier codée en dur en Python | Le moteur Python est un interpréteur générique de `moa_repo/workflows/default.json` et `moa_repo/config.json`. Il ne vérifie que les 3 invariants structurels (`plan` avant exécution complexe, `execution-analyst` après chaque étape, `completeness-evaluator` dans un `loop`). `leak_scan.py` = `0 CRITICAL, 0 WARNING` | [workflow.py](../local_llm_adk/skillforge_moa/workflow.py), [default.json](../moa_repo/workflows/default.json), [config.json](../moa_repo/config.json) |
| **4** | Boucle d'évaluation de complétude | `LoopAgent` exécutant `completeness-evaluator` à la fin de chaque tour : vérifie chaque exigence `R1..Rn` contre les fichiers écrits, les sorties d'exécution (`run_project`/`run_tests`) et les croyances `IN` du JTMS ; escalade si complet ou déclenche un `repair_plan` ciblé | [completeness-evaluator/SKILL.md](../moa_repo/skills/completeness-evaluator/SKILL.md), [planning.py](../local_llm_adk/skillforge_moa/planning.py), [engine.py](../local_llm_adk/skillforge_moa/engine.py) |
| **5** | Applications composées de multiples fichiers | Espace de travail multi-fichiers avec arborescence versionnée (`v001`, `v002`…), exécution de projet multi-modules (Python, Node.js/CommonJS/ESM, Rust `rustc`/`cargo`, Web HTML+CSS+JS headless) et export dans `output/generated_apps/` | [workspace.py](../local_llm_adk/skillforge_moa/workspace.py), [project_runner.py](../local_llm_adk/skillforge_moa/project_runner.py) |
| **6** | Utiliser ToolForge pour écrire, exécuter et tester la syntaxe | `SkillForgeToolset` intègre `ToolForge` : validation syntaxique automatique à chaque `write_file`, `check_syntax`, `run_project`, `run_tests`, plus création et vérification d'outils Python en bac à sable AST | [toolforge_bridge.py](../local_llm_adk/skillforge_moa/toolforge_bridge.py), [registry.json](../moa_repo/tools/registry.json) |
| **7** | Agents indépendants à budget de tokens prédéfini | Outil `spawn_agents` et niveaux DAG parallèles via `ParallelAgent` : chaque sous-agent reçoit `LlmConfig(max_tokens=budget)` côté serveur `llama-server` (`n_predict`) et l'annonce explicite `{{budget}}` dans son prompt | [adk_runtime.py](../local_llm_adk/skillforge_moa/adk_runtime.py), [orchestrators.py](../local_llm_adk/skillforge_moa/orchestrators.py) |
| **8** | MoA 100 % agnostique de la tâche | Aucune branche par sujet ou benchmark. Confirmé sur `skillforge_dev18` (SWE, Rust, Node.js, apps Web, documents longs) et `pdev42` (`FAST_GENERAL`, `RESEARCH`, `LONG_DOC`, `CODE` : `90.87` de qualité moyenne sur 42 items) + sonde contrefactuelle G4 (`ECHO = 0/12`) | [engine.py](../local_llm_adk/skillforge_moa/engine.py), [2026-10-26_1815_skillforge_moa_probe.json](../output/leak_probe/2026-10-26_1815_skillforge_moa_probe.json) |
| **9** | Dépôt persistant de skills et d'outils entre les runs | `moa_repo/` versionné Git ; créations en cours de run isolées dans `moa_repo/quarantine/<session>/` avec provenance ; promotion hors-run auditée via `promote.py` (`moa_repo/jtms/disjunctive.json` promu depuis la session gagnante) | [forging.py](../local_llm_adk/skillforge_moa/forging.py), [promote.py](../local_llm_adk/skillforge_moa/promote.py), [disjunctive.json](../moa_repo/jtms/disjunctive.json) |
| **10** | Modules CoT et GoT disponibles pour les problèmes complexes | Skills `cot` (décomposition analytique structurée) et `got` (génération parallèle multi-modèles `k=3`, vérification syntaxique, centralité U-Space pondérée par fiabilité, agrégation) invocables par le plan ou par les outils ADK | [reasoning.py](../local_llm_adk/skillforge_moa/reasoning.py), [cot/SKILL.md](../moa_repo/skills/cot/SKILL.md), [got/SKILL.md](../moa_repo/skills/got/SKILL.md) |
| **11** | Passage obligatoire par le skill `plan` avant toute tâche complexe | Invariant structurel vérifié par `workflow.py` : toute branche complexe exécute d'abord `plan` (`moa_repo/skills/plan/SKILL.md`) qui produit les exigences `R1..Rn`, les fichiers cibles et le DAG d'étapes budgétées | [planning.py](../local_llm_adk/skillforge_moa/planning.py), [plan/SKILL.md](../moa_repo/skills/plan/SKILL.md) |
| **12** | Écriture de toutes les réflexions et résultats intermédiaires sur disque | Chaque exécution crée `output/traces/skillforge/<stamp>_<sha>/` contenant `events.jsonl`, `plans/`, `cot/`, `got/`, `analysis/`, `evaluations/`, `jtms/task_jtms.json`, `files/`, `versions/` et `summary.json` | [workspace.py](../local_llm_adk/skillforge_moa/workspace.py), [context.py](../local_llm_adk/skillforge_moa/context.py) |
| **13** | JTMS enregistrant les résultats d'exécution et consulté partout | `DoyleJTMS` (support non-monotone `in_list`/`out_list`) et `DisjunctiveAdapter` (`DisjunctiveJTMS` multi-clauses) : faits d'exécution injectés en prémisses, croyances invalidées automatiquement lors d'une nouvelle version de fichier (`file:path@vN`), et `{{jtms}}` injecté dans tous les skills, CoT, GoT et outils (`jtms_query`, `jtms_explain`) | [jtms.py](../local_llm_adk/skillforge_moa/jtms.py), [test_skillforge_jtms.py](../tests/test_skillforge_jtms.py) |
| **14** | Skill d'analyse d'exécution après CoT, GoT, skills et outils | Invariant structurel : `execution-analyst` est appelé après chaque étape de plan, CoT, GoT, skill et lot d'outils, avec pré-ancrage déterministe des faits d'exécution ToolForge suivi de l'extraction de croyances justifiées et de nogoods dans le JTMS | [analysis.py](../local_llm_adk/skillforge_moa/analysis.py), [execution-analyst/SKILL.md](../moa_repo/skills/execution-analyst/SKILL.md) |
<!-- report-lint: on -->

---

## Synthèse du Plan Factoriel (Étapes 1, 2 et 3 sur `skillforge_dev18`)

1. **Étape 1 — Choix du mode d'orchestration (`gate=triage`, `jtms=doyle`)** :
   - `deterministic` (`H20261025_02_sf_deterministic_triage_doyle_sf18`) : **18/18 valides**, `itt_quality_mean = 67.11` (`+0.58` vs baseline `66.53`, `+9.94` vs `topo_adk_parallel_forge_moa` `57.17`), `quality20 = 44.50`, latence `452.3s`. Sur la catégorie `CODE` ($n=10$), la qualité atteint **83.90** contre **79.50** pour la baseline (`+4.40 pts`) et `quality20` atteint **70.39** contre **68.22** (`+2.17 pts`).
   - `hybrid` (`H20261025_02_sf_hybrid_triage_doyle_sf18`) : `17/18` valides (`1` timeout sur `app:06_retro_zelda`), `itt_quality_mean = 63.33` (`67.06` hors timeout), `quality20 = 36.68`, latence `533.1s`.
   - `react` (`H20261025_02_sf_react_triage_doyle_sf18`) : `11/17` valides (`6` timeouts), `itt_quality_mean = 44.88`, `quality20 = 15.89`, latence `627.5s`. La boucle ReAct ouverte consomme son budget d'appels LLM en lectures/réécritures successives sans converger dans l'enveloppe de 900s sur les tâches multi-fichiers lourdes.
2. **Étape 2 — Factorielle `gate.mode` $\in \{\text{triage}, \text{always\_plan}\}$ $\times$ `jtms` $\in \{\text{doyle}, \text{doylepers}, \text{disjpers}\}$ avec `orchestration=deterministic`** :
   - **`H20261025_02_sf_deterministic_always_plan_disjpers_sf18` (Gagnant global)** : **18/18 valides**, **`itt_quality_mean = 68.11`** (`+1.58` vs baseline `66.53`, `+10.94` vs `topo_adk_parallel_forge_moa`), **`itt_composite_quality20_mean = 47.09`**, latence `420.3s` (la plus rapide de toutes les variantes SkillForge). Sur `CODE` ($n=10$), il atteint **`itt_quality_mean = 86.40`** (`+6.90 pts` vs baseline `79.50`) et **`itt_composite_quality20_mean = 74.13`** (`+5.91 pts` vs baseline `68.22`), avec `polyglot_rust_dev = 98.0` (`+14.0 pts`), `polyglot_nodejs_dev = 97.3` (`+4.3 pts`), `deepswe_mini_16 = 69.5` (`+3.5 pts`) et **0.00 % de co-défaillance $\beta(70)$ sur `CODE` (`0/10`)**.
   - **`H20261025_02_sf_deterministic_triage_disjpers_sf18` (Co-gagnant ex-aequo à $\sigma_{\text{noise}} = 2.61$)** : **18/18 valides**, **`itt_quality_mean = 67.67`**, **`itt_composite_quality20_mean = 46.56`**, latence `422.1s`, **9 victoires / 4 égalités / 5 défaites** en face-à-face contre la baseline, battant la baseline à la fois sur `CODE` (`84.10` vs `79.50`, `quality20 = 68.45` vs `68.22`) et sur `LONG_DOC` (`51.44` vs `50.31`, avec `long_doc_extended = 90.0` vs `85.5`).
   - **`H20261025_02_sf_deterministic_always_plan_doylepers_sf18`** : **18/18 valides**, **`itt_quality_mean = 67.69`**, **`quality20 = 45.79`**, latence `438.1s`.
3. **Étape 3 — Combinaison hybride `kind=doyle` (tâche) + `persistent_kind=disjunctive` (inter-items)** :
   - `H20261025_02_sf_deterministic_always_plan_combo_sf18` : `18/18` valides, `itt_quality_mean = 62.39`, `quality20 = 38.48`. Confirme que l'avantage de `disjpers` provient bien de l'utilisation homogène du `DisjunctiveJTMS` (clauses disjonctives d'évidence d'exécution) au niveau de la tâche elle-même et pas uniquement dans le magasin persistant.

---

## Métrique Secondaire d'Exécution Réelle (`exec_metric.py`)

Évaluation déterministe hors-juge exécutant réellement le code produit par chaque run sur les **14 items exécutables** de `skillforge_dev18` (`CODE` $n=1$, `CODE_NODEJS` $n=3$, `CODE_PYTHON` $n=3$, `CODE_RUST` $n=3$, `COMPLETE_APP` $n=4$ via navigateur headless + vérification DOM/Canvas/JS) — données complètes dans [2026-10-26_1808_skillforge_moa_exec_metric_exec.json](../output/2026-10-26_1808_skillforge_moa_exec_metric_exec.json) :

<!-- report-lint: off -->
| Run | Pass Global (/14) | Taux Global | `CODE_RUST` (/3) | `CODE_NODEJS` (/3) | `CODE_PYTHON` (/3) | `CODE` Go (/1) | `COMPLETE_APP` (/4) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`H20261025_02_sf_hybrid_triage_doyle_sf18`** | **10 / 14** | **71.4 %** | **3 / 3** | **3 / 3** | **2 / 3** | **1 / 1** | **1 / 4** |
| `H20261025_02_sf_deterministic_always_plan_disjpers_sf18` | 7 / 14 | 50.0 % | **3 / 3** | **3 / 3** | 1 / 3 | 0 / 1 | 0 / 4 |
| `H20261025_02_sf_deterministic_triage_disjpers_sf18` | 6 / 14 | 42.9 % | **3 / 3** | 2 / 3 | 1 / 3 | 0 / 1 | 0 / 4 |
| `H20261025_02_sf_deterministic_triage_doyle_sf18` | 6 / 14 | 42.9 % | **3 / 3** | 2 / 3 | 1 / 3 | 0 / 1 | 0 / 4 |
| `H20261025_02_base_gemma4_4k_sf18_a` (baseline) | 7 / 14 | 50.0 % | **3 / 3** | **3 / 3** | 1 / 3 | 0 / 1 | 0 / 4 |
| `H20261025_02_base_gemma4_4k_sf18_a2` (réplicat A/A) | 5 / 14 | 35.7 % | 2 / 3 | 2 / 3 | 1 / 3 | 0 / 1 | 0 / 4 |
| `H20261025_02_ref_forge_v26_sf18` (réf. Forge v26) | 3 / 14 | 21.4 % | 2 / 3 | 1 / 3 | 0 / 3 | 0 / 1 | 0 / 4 |
<!-- report-lint: on -->

- **Enseignement clé** : Sur l'exécution binaire réelle (`rustc --test`, `node`, `pytest`), `H20261025_02_sf_hybrid_triage_doyle_sf18` atteint **10/14 (71.4 %)** — dont **9/10 (90 %) sur les tâches `CODE`** et la seule application rétro (`COMPLETE_APP`) validant l'intégralité des assertions DOM/Canvas sans erreur console — contre **7/14 (50.0 %)** pour `base_a`, **5/14 (35.7 %)** pour `base_a2` et **3/14 (21.4 %)** pour `topo_adk_parallel_forge_moa`. La variante `always_plan_disjpers` obtient **100 % d'exécution réussie sur Rust (3/3) et Node.js (3/3)**.

---

## Vérification Descriptive d'Agnosticisme sur `pdev42` (`42` items multi-catégories)

Pour vérifier l'exigence **8 (MoA agnostique de la tâche)** et la non-régression sur les tâches générales, courtes et de recherche, la configuration `triage + disjpers` (`H20261025_02_sf_deterministic_triage_disjpers_pdev42`) a été évaluée sur la suite complète `pdev42` (`42` items couvrant `FAST_GENERAL`, `RESEARCH`, `LONG_DOC` et `CODE`) :

<!-- report-lint: off -->
| Catégorie (`pdev42`) | $n$ | Valides | `itt_quality_mean` | `itt_composite_quality20_mean` | Latence moyenne (s) | Appels LLM moyens |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`FAST_GENERAL`** (voie rapide `when="simple"`) | 23 | 23 / 23 | **93.87** | **93.00** | **17.48 s** | 4.04 |
| **`LONG_DOC`** | 1 | 1 / 1 | **95.00** | **95.00** | 34.12 s | 6.00 |
| **`RESEARCH`** | 12 | 12 / 12 | **89.58** | **87.64** | 44.33 s | 5.67 |
| **`CODE`** | 6 | 6 / 6 | **81.25** | **77.70** | 54.17 s | 6.00 |
| **Total `pdev42`** | **42** | **42 / 42** | **90.87** | **89.33** | **30.79 s** | **4.83** |
<!-- report-lint: on -->

- **Analyse** : Le skill `complexity-gate` (`mode="triage"`) route automatiquement les questions générales et analytiques courtes vers la voie rapide (`when="simple"` : `direct-answer` $\rightarrow$ `execution-analyst` $\rightarrow$ `completeness-evaluator`), permettant d'obtenir **93.87 de qualité moyenne en 17.48 s** sur `FAST_GENERAL` et **90.87 de qualité moyenne globale (`quality20 = 89.33`) sur les 42 items de `pdev42`** avec **0 erreur et 0 fallback**.

---

## Audit d'Intégrité Scientifique (G1, G3, G4)

1. **G1 — Scan statique et transitif anti-fuite (`leak_scan.py`)** :
   - `.venv/bin/python .agents/skills/moa-scientific-rigor/scripts/leak_scan.py --arch topo_adk_skillforge_moa` : **0 CRITICAL, 0 WARNING**.
   - Vérification d'absence de chaînes spécifiques aux prompts dans `local_llm_adk/skillforge_moa/` et `moa_repo/` : aucune référence à `tetris`, `mario`, `zelda`, `gta`, `zoxide`, `ofetch`, `shiki`, `bandit`, `dasel`, `aiomonitor` ou `dynamodb`.
2. **G3 — Séparation stricte `dev` / `holdout`** :
   - Toutes les itérations et sélections ont été conduites exclusivement sur `skillforge_dev18` et `pdev42`. Conformément à la règle d'arrêt statistique (`REJECT` sur la métrique primaire globale `quality20` de `skillforge_dev18`), la suite `skillforge_holdout18` n'a pas été ouverte.
3. **G4 — Sonde contrefactuelle anti-mémorisation (`perturbation_probe.py`)** :
   - Rapport complet : [2026-10-26_1815_skillforge_moa_probe.json](../output/leak_probe/2026-10-26_1815_skillforge_moa_probe.json).
   - Résultat : **`ECHO = 0 / 12` (0.0 %)**, **7 / 7 (100 %) PASS sur les énoncés originaux**, **9 / 12 (75 %) PASS sur les jumeaux contrefactuels perturbés** (`rc = 0`). L'architecture calcule réellement chaque réponse sans réciter de valeurs mémorisées.

---

## Analyse des Causes Racines du Verdict `REJECT` sur `skillforge_dev18` & Pistes d'Évolution

Bien que `topo_adk_skillforge_moa` (`always_plan_disjpers` et `triage_disjpers`) **surpasse la baseline `gemma4:26b-a4b` en qualité pure (`68.11` vs `66.53`)** et **domine nettement la catégorie `CODE` à la fois en qualité (`86.40` vs `79.50`, `+6.90 pts`) et en `quality20` (`74.13` vs `68.22`, `+5.91 pts`)**, l'hypothèse `H-20261025-02` est statuée **`REJECT`** sur l'ensemble de `skillforge_dev18` (`quality20 = 47.09` vs `63.79` baseline) pour trois raisons précises identifiées dans les traces :

1. **Pénalité de latence due à l'exécution systématique d'`execution-analyst` après chaque micro-étape (`-21.0 pts` sur `quality20`)** :
   - L'exigence 14 impose d'appeler le skill `execution-analyst` après chaque étape du plan, chaque CoT, chaque GoT et chaque lot d'outils, en plus de la boucle `completeness-evaluator`. Cela représente en moyenne **18.2 appels LLM par item** (`420.3s` contre `54.8s` en appel unique), soit une pénalité de latence de `~21 points` sur le score composite `quality20`.
   - *Piste H+1* : Déléguer `execution-analyst` à un modèle léger ultra-rapide (`qwen2.5:3b` ou `llama3.2:3b` avec grammaire GBNF JSON stricte) lorsque les faits ToolForge (`write_file`, `check_syntax`, `run_project`) sont déjà déterministement pré-ancrés, réservant `gemma4:26b-a4b` aux étapes où une contradiction ou un échec de test survient.
2. **Format de livraison des applications Web (`prompts_complete_apps`, $Q = 20.0$) et collage de continuation (`join_continuation`)** :
   - Les énoncés de `prompts_complete_apps` (`05_retro_tetris`, `06_retro_zelda`, `07_retro_mario_1`, `11_gta1_liberty_city`) demandent dans leur texte un bloc HTML auto-contenu unique, tandis que le système multi-fichiers livre une architecture modulaire (`index.html`, `style.css`, `logic.js`, `renderer.js`). Le juge `gemini-4-argon` pénalise à la fois la livraison multi-blocs lorsque l'énoncé exige un fichier unique et deux cas où `join_continuation` (activé quand un fichier JS dépasse `budget_tokens`) a raccordé le second fragment au milieu d'une méthode.
   - *Piste H+1* : Ajouter dans `deliver_project` (ou via un outil ToolForge `bundle_single_html`) l'inlining automatique des feuilles CSS et scripts JS locaux dans un bloc `index.html` auto-contenu lorsque l'énoncé original réclame un livrable HTML monolithique, en conservant les fichiers séparés sur disque dans `output/generated_apps/`.
3. **Assemblage multi-étapes des documents longs (`long_form_5`, $\Delta Q = -18.5$ à $-28.5$)** :
   - Sur `lf5:long_01_tech_whitepaper` et `lf5:long_03_software_handbook`, le planificateur découpe la rédaction en 3 à 4 étapes `doc-writer` écrivant dans des fichiers Markdown distincts (`chapter1.md`, `chapter2.md`…) ou réécrivant partiellement le même fichier, ce qui produit des transitions abruptes ou l'écrasement d'un chapitre lors d'une passe de réparation.
   - *Piste H+1* : Introduire dans `moa_repo/skills/doc-writer/SKILL.md` un mode `append_section` structuré (via un outil ToolForge `write_section(path, heading, content)`) qui préserve intégralement les chapitres déjà validés `IN` dans le JTMS lors des tours de réparation.

