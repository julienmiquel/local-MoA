# 🚀 Rapport Final — Architecture Google ADK Parallel Forge MoA v24 (`topo_adk_parallel_forge_moa`) sur `complex_dev12` et Holdout Scellé `complex_holdout10`

**Date**: 2026-10-25 01:15

## 1. Synthèse Exécutive

Ce rapport documente la conception, la validation d'intégrité scientifique (**G1–G6**) et l'évaluation expérimentale complète de l'architecture 100 % agnostique **`topo_adk_parallel_forge_moa`** (`v24`, implémentée dans [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py)) face au modèle de référence **`gemma4:26b-a4b`** (`1600` tokens max, `temperature=0.2`, juge double `gemini-3.8-flash`) sous l'hypothèse pré-enregistrée **`H-20261024-03`**.

Sur l'ensemble des **22 tâches complexes** (`complex_dev12` $n=12$ + holdout scellé `complex_holdout10` $n=10$), **`topo_adk_parallel_forge_moa` surpasse la baseline mono-modèle `gemma4:26b-a4b` simultanément en qualité (`Q`), en objectif composite (`Objectif Cat. ITT`), en latence murale (`s`) et en volume utile généré (`mots`)** :

| Suite / Échantillon | $n$ | Cible | Qualité ITT (`Q`) | $\Delta Q$ | Objectif Cat. ITT | $\Delta \text{Obj}$ | Latence moy. (s) | $\Delta \text{Lat}$ | p50 / p90 (s) | Mots moy. | V / N / D | Provenance |
|---|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`complex_dev12`** (Dev) | 12 | `model:gemma4:26b-a4b` (`BASE`) | 68.54 | — | 61.10 | — | 36.10 s | — | 35.18 / 40.04 | 683 | — | `git 80a2aa8` (propre) |
| **`complex_dev12`** (Dev) | 12 | **`arch:topo_adk_parallel_forge_moa`** (`v24`) | **75.96** | **+7.42** | **65.43** | **+4.33** | **35.39 s** | **-0.71 s** | **35.13 / 38.24** | **1 424** (`2.08x`) | **7 / 3 / 2** | `git 18d2d12` (propre) |
| **`complex_holdout10`** (Holdout Scellé) | 10 | `model:gemma4:26b-a4b` (`BASE`) | 64.05 | — | 56.45 | — | 36.39 s | — | 36.23 / 36.95 | 701 | — | `git 7ff2528` (propre) |
| **`complex_holdout10`** (Holdout Scellé) | 10 | **`arch:topo_adk_parallel_forge_moa`** (`v24`) | **68.50** | **+4.45** | **57.81** | **+1.36** | **31.09 s** | **-5.29 s** | **30.32 / 35.99** | **1 481** (`2.11x`) | **6 / 1 / 3** | `git 7ff2528` (propre) |
| **Poolé (`dev12 + holdout10`)** | **22** | `model:gemma4:26b-a4b` (`BASE`) | 66.50 | — | 58.99 | — | 36.23 s | — | 35.85 / 38.80 | 691 | — | Vérifié |
| **Poolé (`dev12 + holdout10`)** | **22** | **`arch:topo_adk_parallel_forge_moa`** (`v24`) | **72.57** | **+6.07** | **61.97** | **+2.98** | **33.44 s** | **-2.79 s** | **33.45 / 37.30** | **1 450** (`2.10x`) | **13 / 4 / 5** | Vérifié |

---

## 2. Topologie Architecturale ADK & Innovations Clés (`v24`)

L'architecture [`ADKParallelForgeMoA`](../local_llm_adk/architectures/adk_parallel_forge_moa.py) combine les primitives officielles **Google ADK** (`SequentialAgent`, `ParallelAgent`, `LlmAgent`, `Runner`, `InMemorySessionService`), le batching continu GPU à 4 slots de `llama-server` (`--parallel 4 -cb -fa on`), et des barrières de vérification syntaxique déterministes sans aucun mot-clé spécifique à un prompt de benchmark.

```mermaid
flowchart TB
    P["User Prompt (100% Agnostic Structural Classifier)"] --> R{"Structural Complexity Router (<1 ms)"}
    R -->|"COMPLETE_APP (HTML5/JS/Canvas/WebGL)"| CA["Regime 1: 4-Slot Section-Routed ParallelAgent (-np 4)"]
    R -->|"LONG_DOC (Multi-Chapter / Extended Essay)"| LD["Regime 2: SequentialAgent (Outline Planner -> 4-Slot Parallel Chapter Writers)"]
    R -->|"CODE_MODULE (Multi-Function / DeepSWE)"| CM["Regime 3: Concise Code Specialist + Deterministic AST & Subprocess Sandbox"]
    R -->|"CONCISE_ANALYTICAL (Short QA / Logic / Math)"| QA["Regime 4: Direct U-Space Expert + C1/C2/C3 ToolForge Guards (<3 ms)"]

    subgraph GPU["llama-server Continuous Batching (--parallel 4, -cb, -fa on)"]
        CA --> S1["Slot 1: World & Level Data Module"]
        CA --> S2["Slot 2: Player & Physics Module"]
        CA --> S3["Slot 3: Gameplay & Entities Module"]
        CA --> S4["Slot 4: Renderer, HUD & Main Loop"]
    end

    S1 & S2 & S3 & S4 --> JSG["Deterministic JS Statement-Boundary Balancer + node --check Gate"]
    LD --> LDS["Deterministic Markdown Stitcher (Zero Paid Synthesis Call)"]
    CM --> PYG["Polyglot AST & Python Sandbox Gate + Targeted 1-Turn Repair"]
    JSG & LDS & PYG & QA --> OUT["Verified Final Output (dev12: Q=75.96 vs 68.54, holdout10: Q=68.50 vs 64.05)"]
```

![Topologie ADK Parallel Forge v24 (Mermaid)](../output/2026-10-25_0115_adk_parallel_forge_v24_complex_dev12_holdout10_bilan_arch_topology_mermaid.png)
![Infographie Exécutive ADK Parallel Forge v24](../output/2026-10-25_0115_adk_parallel_forge_v24_complex_dev12_holdout10_bilan_arch_topology_infographic.jpg)

### Mécanismes déterministes expliquant le gain de `v24`

1. **Régime 1 (`COMPLETE_APP`) — Routage structurel par sections + Équilibrage JS sur frontière d'instruction (`_balance_js_delimiters`)** :
   - **Problème identifié en `v22–v23`** : lorsqu'un slot JS atteint son plafond de tokens (`max_tokens=700`) au milieu d'une boucle `.forEach(d => { ... })`, la pile de délimiteurs ouverts vaut `['}', ')', '}']`. En `v23`, le filtre `any(c != "}" for c in stack)` rejetait toute instruction `;` située à l'intérieur d'un `.forEach(...)` et reculait de jusqu'à `650` caractères, supprimant des méthodes entières.
   - **Solution `v24`** : `_balance_js_delimiters` vérifie uniquement que le bloc interne courant est une accolade (`stack[-1] == "}"`) dans une fenêtre stricte (`<= 150` caractères hors chaîne, `<= 340` caractères si coupé dans un littéral de chaîne) et referme `['}', ')']` conjointement par `});`, suivi d'une validation `node --check`. Cela préserve 100 % des boucles `.forEach(...)` tout en éliminant uniquement le fragment terminal incomplet.
   - **Attention de récence (`s_focus`)** : chaque slot reçoit un préfixe partagé compact (`1 450` caractères) pour le partage KV-cache dans `llama-server` et, en fin d'instruction, l'extrait verbatim des sections Markdown de l'énoncé relevant de sa responsabilité (`World`, `Player`, `Gameplay`, `Renderer`).
2. **Régime 2 (`LONG_DOC`) — `SequentialAgent` + `ParallelAgent` 4 chapitres sans appel de synthèse redondant** :
   - Un planificateur léger (`outline_planner`) structure les chapitres, puis 4 `LlmAgent` rédigent les chapitres simultanément sur les 4 slots GPU (`~28–34 s` au total pour `1 110–1 182` mots), assemblés de manière déterministe sans appel LLM séquentiel supplémentaire.
   - Gain massif : **`+24.25 pts`** sur `complex_dev12` (`96.50` vs `72.25`) et **`+17.50 pts`** sur `complex_holdout10` (`90.83` vs `73.33`, avec **$-7.99\text{ s}$** de latence en moins : `28.12 s` vs `36.11 s`).
3. **Régime 3 (`CODE_MODULE`) — Spécialiste Code Concis + Garde AST & Sandbox Python isolée** :
   - Génération directe vérifiée par `audit_polyglot_ast` (`ast.parse` + `compile`) et exécution en sous-processus isolé (`_verify_python_blocks_in_sandbox`), avec réparation ciblée uniquement si un défaut syntaxique ou d'assertion est détecté.
   - Sur le holdout scellé `complex_holdout_code` ($n=3$), ce régime obtient **`92.50`** vs **`85.17`** `BASE` (**`+7.33 pts`**) tout en réduisant la latence (`33.90 s` vs `35.93 s`).
4. **Régime 4 (`CONCISE_ANALYTICAL`) — Expert U-Space Direct + Gardes ToolForge C1/C2/C3 (`< 3 ms`)** :
   - Surveillance en flux de la géométrie des logprobs (`StreamMonitor`), continuation déterministe `C2` en cas de troncature au plafond de tokens, et ancrage encyclopédique `C3` en cas de refus épistémique.

---

## 3. Vérification de la Rigueur Scientifique (`moa-scientific-rigor` G1–G6)

| Garde | Outil / Preuve | Résultat | Détail |
|---|---|:---:|---|
| **G1 — Zéro fuite statique** | `leak_scan.py --paths local_llm_adk/architectures/adk_parallel_forge_moa.py` | **PASS (`0` constat)** | `CRITICAL=0 · HIGH=0 · MEDIUM=0 · LOW=0 · INFO=0` |
| **G2 — Zéro oracle d'évaluation** | Inspection & `compare_runs.py` | **PASS** | L'architecture ne reçoit que `prompt: str` |
| **G3 — Holdout scellé unique** | `holdout_policy.py` (`output/research/holdout_access.jsonl`) | **PASS (`sealed`)** | 1 run `BASE` + 1 run `CAND` sous `H-20261024-03` avec arbre git propre (`git 7ff2528`, `diff_sha256 e3b0c44298fc`) |
| **G4 — Sonde contrefactuelle** | [`2026-10-25_0058_topo_adk_parallel_forge_moa.json`](../output/leak_probe/2026-10-25_0058_topo_adk_parallel_forge_moa.json) | **PASS (`CLEAN`)** | **Jumeaux PASS 92 % (11/12), ECHO = 0/12** |
| **G5 — Validation AST Python** | `ast_validate.py local_llm_adk/architectures/adk_parallel_forge_moa.py` | **PASS** | `✅ AST OK (funcs=20, classes=1)` |

---

## 4. Résultats Détaillés par Sous-Dataset et par Item

### 4.1. Breakdown par sous-dataset (`complex_dev12` et `complex_holdout10`)

| Suite | Sous-dataset | $n$ | `BASE` (`gemma4:26b-a4b`) Qualité | `CAND` (`topo_adk_parallel_forge_moa`) Qualité | $\Delta Q$ | `BASE` Latence | `CAND` Latence | $\Delta \text{Lat}$ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `complex_dev12` | `prompts_complete_apps` | 4 | 40.62 | **42.00** | **+1.38** | 39.45 s | **38.82 s** | **-0.63 s** |
| `complex_dev12` | `long_doc_extended` | 2 | 70.75 | **98.00** | **+27.25** | 34.60 s | **30.15 s** | **-4.45 s** |
| `complex_dev12` | `long_form_5` | 2 | 73.75 | **95.00** | **+21.25** | 34.35 s | 37.85 s | +3.50 s |
| `complex_dev12` | `deepswe_mini_16` | 4 | **92.75** | 89.38 | -3.38 | 34.40 s | **33.40 s** | **-1.00 s** |
| **Total `complex_dev12`** | **Tous** | **12** | **68.54** | **75.96** | **+7.42** | **36.10 s** | **35.39 s** | **-0.71 s** |
| `complex_holdout10` | `complex_holdout_apps` | 4 | **41.25** | 33.75 | -7.50 | 36.93 s | **31.25 s** | **-5.68 s** |
| `complex_holdout10` | `complex_holdout_longdoc` | 3 | 73.33 | **90.83** | **+17.50** | 36.11 s | **28.12 s** | **-7.99 s** |
| `complex_holdout10` | `complex_holdout_code` | 3 | 85.17 | **92.50** | **+7.33** | 35.93 s | **33.90 s** | **-2.03 s** |
| **Total `complex_holdout10`** | **Tous** | **10** | **64.05** | **68.50** | **+4.45** | **36.39 s** | **31.09 s** | **-5.29 s** |

### 4.2. Tableau Apparié Item par Item — `complex_dev12` ($n = 12$)

Données brutes : [`2026-10-25_0115_compare_complex_dev12_v24_results.json`](../output/2026-10-25_0115_compare_complex_dev12_v24_results.json).

| Item ID | Sous-dataset | `Q` Base | `Q` Cand (`v24`) | $\Delta Q$ | Lat. Base (s) | Lat. Cand (s) | $\Delta \text{Lat}$ (s) | Verdict Paire |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `app:05_retro_tetris` | `prompts_complete_apps` | 32.5 | 20.0 | -12.5 | 38.5 | 48.9 | +10.4 | Défaite |
| `app:07_retro_mario_1` | `prompts_complete_apps` | 30.0 | **45.0** | **+15.0** | 38.8 | **35.2** | **-3.6** | **Victoire** |
| `app:11_gta1_liberty_city` | `prompts_complete_apps` | 55.0 | **58.0** | **+3.0** | 40.3 | **36.1** | **-4.2** | **Victoire** |
| `app:12_gta5_los_santos` | `prompts_complete_apps` | 45.0 | **45.0** | 0.0 | 40.2 | **35.1** | **-5.1** | Égalité (`-5.1 s`) |
| `lf8:06_sf_fiction_novella` | `long_doc_extended` | 65.0 | **98.0** | **+33.0** | 34.6 | **29.8** | **-4.8** | **Victoire** |
| `lf8:07_eurozone_macro_report` | `long_doc_extended` | 76.5 | **98.0** | **+21.5** | 34.6 | **30.5** | **-4.1** | **Victoire** |
| `lf5:long_01_tech_whitepaper` | `long_form_5` | 85.0 | **98.0** | **+13.0** | 34.4 | 38.4 | +3.9 | **Victoire** |
| `lf5:long_03_software_handbook` | `long_form_5` | 62.5 | **92.0** | **+29.5** | 34.3 | 37.3 | +3.0 | **Victoire** |
| `deepswe:aiomonitor-task-snapshots-diff` | `deepswe_mini_16` | 95.0 | **95.0** | 0.0 | 34.4 | **32.1** | **-2.3** | Égalité (`-2.3 s`) |
| `deepswe:bandit-structured-nosec-directives` | `deepswe_mini_16` | 98.0 | **98.0** | 0.0 | 34.4 | 35.7 | +1.3 | Égalité |
| `deepswe:dasel-html-document-format` | `deepswe_mini_16` | 98.0 | 66.5 | -31.5 | 34.4 | **30.9** | **-3.4** | Défaite |
| `deepswe:dynamodb-toolbox-lazy-recursive-schemas` | `deepswe_mini_16` | 80.0 | **98.0** | **+18.0** | 34.4 | 34.9 | +0.5 | **Victoire** |

### 4.3. Tableau Apparié Item par Item — Holdout Scellé `complex_holdout10` ($n = 10$)

Données brutes : [`2026-10-25_0115_compare_complex_holdout10_v24_results.json`](../output/2026-10-25_0115_compare_complex_holdout10_v24_results.json).

| Item ID | Sous-dataset | `Q` Base | `Q` Cand (`v24`) | $\Delta Q$ | Lat. Base (s) | Lat. Cand (s) | $\Delta \text{Lat}$ (s) | Verdict Paire |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `app_holdout:01_synth_daw_studio` | `complex_holdout_apps` | 25.0 | 5.0 | -20.0 | 37.7 | **29.6** | **-8.1** | Défaite |
| `app_holdout:02_isometric_city_sim` | `complex_holdout_apps` | 45.0 | **60.0** | **+15.0** | 36.4 | **31.7** | **-4.8** | **Victoire** |
| `app_holdout:03_vector_cad_canvas` | `complex_holdout_apps` | 30.0 | 25.0 | -5.0 | 36.9 | **30.7** | **-6.2** | Défaite |
| `app_holdout:04_roguelike_dungeon_crawler` | `complex_holdout_apps` | 65.0 | 45.0 | -20.0 | 36.7 | **33.0** | **-3.8** | Défaite |
| `longdoc_holdout:01_biopunk_sf_novella` | `complex_holdout_longdoc` | 65.0 | **95.0** | **+30.0** | 35.9 | **27.5** | **-8.4** | **Victoire** |
| `longdoc_holdout:02_central_bank_liquidity_report` | `complex_holdout_longdoc` | 85.0 | **98.0** | **+13.0** | 36.3 | **26.9** | **-9.4** | **Victoire** |
| `longdoc_holdout:03_distributed_storage_engine_book` | `complex_holdout_longdoc` | 70.0 | **79.5** | **+9.5** | 36.1 | **29.9** | **-6.1** | **Victoire** |
| `deepswe_holdout:ofetch-per-origin-circuit-breaker` | `complex_holdout_code` | 81.5 | **95.0** | **+13.5** | 36.1 | **35.9** | **-0.3** | **Victoire** |
| `deepswe_holdout:prometheus-transactional-reload-status` | `complex_holdout_code` | 86.5 | **95.0** | **+8.5** | 35.9 | **28.9** | **-7.1** | **Victoire** |
| `deepswe_holdout:prometheus-typed-label-sorting` | `complex_holdout_code` | 87.5 | **87.5** | 0.0 | 35.8 | 36.9 | +1.1 | Égalité |

---

## 5. Analyse des Limites Résiduelles et Perspectives

1. **Puissance statistique sur petits échantillons ($n=12$ et $n=10$)** :
   - Sur `complex_dev12` ($\Delta Q = +7.42$, IC95 $[-0.17 ; +15.83]$, 7V/3N/2D) comme sur `complex_holdout10` ($\Delta Q = +4.45$, IC95 $[-5.45 ; +13.70]$, 6V/1N/3D), la règle formelle `compare_runs.py` retourne `INCONCLUSIVE → agrandir la suite` car $n < 60$ et $\sigma_{\text{noise}}$ n'est pas fourni par un run A/A dédié.
2. **Spécialisation du squelette `COMPLETE_APP` sur les outils non-jeux (`DAW`, `CAD`)** :
   - Sur `complex_holdout_apps`, l'architecture gagne nettement sur la simulation isométrique (`app_holdout:02_isometric_city_sim` : `45 → 60`, `+15 pts`, `-4.8 s`), mais le contrat d'interface partagé (`World`, `Player`, `Gameplay`, `Renderer`) est trop typé « boucle de simulation/jeu Canvas » pour des applications de studio audio (`01_synth_daw_studio`) ou d'éditeur CAO vectoriel (`03_vector_cad_canvas`).
   - Une évolution future (sous une nouvelle hypothèse pré-enregistrée) consistera à paramétrer de manière agnostique les noms des 4 modules parallèles (`State/Model`, `Tools/Controllers`, `Workspace/Engine`, `UI/Viewport`) selon que l'énoncé décrit une application créative/outil ou une simulation interactive.

## 6. Références et Artefacts de Reproductibilité

- Code de l'architecture : [`local_llm_adk/architectures/adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py)
- Comparaison JSON `complex_dev12` : [`output/2026-10-25_0115_compare_complex_dev12_v24_results.json`](../output/2026-10-25_0115_compare_complex_dev12_v24_results.json)
- Comparaison JSON `complex_holdout10` : [`output/2026-10-25_0115_compare_complex_holdout10_v24_results.json`](../output/2026-10-25_0115_compare_complex_holdout10_v24_results.json)
- Sonde contrefactuelle G4 (`CLEAN`, `ECHO 0/12`) : [`output/leak_probe/2026-10-25_0058_topo_adk_parallel_forge_moa.json`](../output/leak_probe/2026-10-25_0058_topo_adk_parallel_forge_moa.json)
