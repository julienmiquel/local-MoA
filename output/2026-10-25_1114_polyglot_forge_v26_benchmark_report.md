# 📊 H-20261025-01 — Forge v26 polyglotte vs gemma4 seul (polyglot_dev12)

**Date**: 2026-10-25 11:14

## Synthèse (1 page)

Verdict : `H20261025_01_cand_forge_v26_polyglot_dev12` → **REJECT** (ΔObjectif -18.38 [-30.07 ; -8.37], ΔQ -8.58, n = 12, σ = 15.13 mesuré A/A) ; `H20261025_01_base_gemma4_4k_polyglot_dev12` → **REJECT** (ΔObjectif -3.67 [-12.97 ; 4.19], ΔQ -0.83, n = 12, σ = 15.13 mesuré A/A) — suite `polyglot_dev12`, baseline `model:gemma4:26b-a4b`, juge `gemini__gemini-3.8-flash__t0__ref2__dj`.

| Candidat | Décision | ΔQ [IC95] | ΔObjectif [IC95] | ΔLat (s) | n | σ (source) |
|---|---|:---:|:---:|:---:|:---:|:---:|
| `H20261025_01_cand_forge_v26_polyglot_dev12` (arch:topo_adk_parallel_forge_moa) | **REJECT** | -8.58 [-23.08 ; 3.29] | -18.38 [-30.07 ; -8.37] | +48.37 | 12 | 15.13 (mesuré A/A) |
| `H20261025_01_base_gemma4_4k_polyglot_dev12` (model:gemma4:26b-a4b) | **REJECT** | -0.83 [-10.50 ; 7.62] | -3.67 [-12.97 ; 4.19] | +21.22 | 12 | 15.13 (mesuré A/A) |

### Ce qui n'est pas prouvé

- `H20261025_01_cand_forge_v26_polyglot_dev12` : aucun gain établi (REJECT).
- `H20261025_01_cand_forge_v26_polyglot_dev12` : n = 12 paires (< 60) : puissance limitée, IC larges.
- `H20261025_01_base_gemma4_4k_polyglot_dev12` : aucun gain établi (REJECT).
- `H20261025_01_base_gemma4_4k_polyglot_dev12` : n = 12 paires (< 60) : puissance limitée, IC larges.
- Provenance du code non vérifiable pour : `H20261025_01_base_gemma4_polyglot_dev12_a` (arbre sale (diff tracé dans code_diff.patch)) ; `H20261025_01_cand_forge_v26_polyglot_dev12` (arbre sale (diff tracé dans code_diff.patch)) ; `H20261025_01_base_gemma4_4k_polyglot_dev12` (arbre sale (diff tracé dans code_diff.patch)) ; `H20261025_01_base_gemma4_polyglot_dev12_a2` (arbre sale (diff tracé dans code_diff.patch)).

> Tables rendues depuis le dict de données de ce rapport : `output/2026-10-25_1114_polyglot_forge_v26_benchmark_report.json`.

> Harnais : `moa-bench-harness` · objectif : `category` · base de coût : `words` · σ_noise : mesuré A/A = max(1, 30.4·√(2/π)/√12 + biais 0.00, |Δ| observé même suite 15.13) = 15.13 · égalité si |ΔQ| ≤ 2.0 · appariement : intention de traiter (échec système = 0) · Holm sur 2 candidats

## Points d'intégrité à lire avant les chiffres

1. **Modèle réellement appelé par le juge.** La signature `gemini__gemini-3.8-flash__t0__ref2__dj` correspond en réalité à des appels à `gemini-2.5-flash` (alias défini dans [gemini_judge.py](../local_llm_adk/evaluators/gemini_judge.py)). Les notes de ce rapport sont donc celles de `gemini-2.5-flash`, température 0.
2. **Juge modifié pendant l'hypothèse, puis rétabli.** Deux changements non reflétés dans la signature ont été introduits pendant ce cycle : une note mélangée 0,5·LLM + 0,5·exécution en sandbox (ajoutée après avoir vu les résultats de A) et un budget de pensée de 256 tokens pour le juge. Correctifs appliqués avant ce rapport : les deux options sont désormais explicites et modifient la signature (`--sandbox-blend` → `__sbx50`, `--judge-thinking-budget N` → `__tb<N>`, dans [moa_lab.py](../.agents/skills/moa-bench-harness/scripts/moa_lab.py)) ; les jugements produits pendant cette période sont conservés sous le suffixe `.superseded_blend_tb256` dans les trois runs concernés ; les 25 entrées écrites avec le budget de 256 tokens sous la signature historique ont été retirées du cache des jugements (copie conservée hors dépôt) ; les cinq runs de ce rapport ont été jugés avec la configuration historique. Le délai réseau du juge est configurable (`MOA_JUDGE_HTTP_TIMEOUT_MS`, défaut inchangé 60 s ; 300 s utilisés pour un item de A qui dépassait le délai) : cela ne change que le transport.
3. **Bruit A/A.** B a été lancé à T = 0,25 au lieu de 0,2 : ce n'est pas un réplicat de A. σ est mesuré sur la paire A/A2 (même réglage) ; la règle « σ ≥ |Δ| observé sur la même suite » le fixe à 15,13. Avec n = 12 items, la puissance est faible et les IC95 sont larges.
4. **Budget de tokens.** La baseline pré-enregistrée est plafonnée à 1500 tokens : 8 à 11 de ses 12 réponses sont tronquées (bloc de code non fermé). Le candidat génère en moyenne 3588 tokens. Le témoin A4k (même modèle, plafond 4096 tokens) a été ajouté après coup pour séparer l'effet du budget de celui de l'architecture ; il n'était pas pré-enregistré et se lit de façon descriptive.
5. **Gabarit pré-écrit dans le candidat.** Le script des applications repose sur un noyau runtime pré-écrit (entrées, physique, audio, palettes, champs d'état orientés jeu). Pendant le développement, des constantes de tétrominos (`SHAPES`, `COLORS`) et des fonctions de pièces (`spawnPiece`, `rotate`, `collide`) y ont été ajoutées après l'échec observé sur l'item de développement `app:05_retro_tetris`. La contrainte pré-enregistrée « zéro gabarit de jeu codé en dur » n'est donc pas respectée, et le passage runtime de `app:05` n'est pas probant. Le scan anti-fuite ne détecte pas ce type d'adaptation (0 CRITICAL, 0 HIGH).
6. **Non exécutés.** La suite `complex_dev12`, pré-enregistrée avec `polyglot_dev12`, n'a pas été lancée. La sonde contrefactuelle G4 (`perturbation_probe.py`) n'a pas été lancée : elle est sans objet après un REJECT.

## Bruit A/A (σ_noise)

| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `H20261025_01_base_gemma4_polyglot_dev12_a` ↔ `H20261025_01_base_gemma4_polyglot_dev12_a2` | 12 | -15.04 | -15.13 | +0.50 | 30.44 | 30.49 | 0.81 | 0.00 |

**Poolé** : s_AA objectif = 30.44, qualité = 30.49, latence = 0.81 s ; biais systématique max = 0.00.

| Taille de suite n | 42 | 92 | 120 | 408 | 808 |
|---|:---:|:---:|:---:|:---:|:---:|
| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | 3.75 | 2.53 | 2.22 | 1.20 | 1.00 |

## Classement

| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `H20261025_01_base_gemma4_polyglot_dev12_a` | model:gemma4:26b-a4b | 12/12 | 88.96 | **81.48** | 51.06 | 33.55 | 32.94 | 36.56 | 553 | 1494 | 1.0 | 0/0/0 |
| `H20261025_01_cand_forge_v26_polyglot_dev12` | arch:topo_adk_parallel_forge_moa | 12/12 | 80.38 | **63.10** | -15.05 | 81.93 | 80.97 | 130.95 | 1494 | 3588 | 3.0 | 0/0/0 |
| `H20261025_01_base_gemma4_4k_polyglot_dev12` | model:gemma4:26b-a4b | 12/12 | 88.12 | **77.81** | 27.04 | 54.77 | 40.74 | 88.17 | 863 | 2399 | 1.0 | 0/0/0 |

## Décisions appariées

| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | p Holm | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `H20261025_01_cand_forge_v26_polyglot_dev12` (arch:topo_adk_parallel_forge_moa) | 12 | -8.58 [-23.08, 3.29] | -18.38 [-30.07, -8.37] | 15.13 | 0.9998 | 1.0000 | +48.37 | 0.0→0.0 | 3/4/5 | **REJECT** |
| `H20261025_01_base_gemma4_4k_polyglot_dev12` (model:gemma4:26b-a4b) | 12 | -0.83 [-10.50, 7.62] | -3.67 [-12.97, 4.19] | 15.13 | 0.7758 | 1.0000 | +21.22 | 0.0→0.0 | 4/6/2 | **REJECT** |

## Meilleure cible par catégorie de complexité (descriptif, sans test statistique)

| Catégorie | SLA cible | Poids ($w_{\text{lat}}$, $w_{\text{cost}}$) | $n$ | Meilleur objectif | Objectif | Qualité | Latence | 2e (Objectif) |
|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| **`CODE`** | $\le 20\text{ s}$ | `0.20/s`, `0.005/mot` | 9 | `H20261025_01_base_gemma4_4k_polyglot_dev12` (`model:gemma4:26b-a4b`) | 86.65 | 98.89 | 42.85 s | `H20261025_01_base_gemma4_polyglot_dev12_a` (84.25) |
| **`LONG_DOC`** | $\le 90\text{ s}$ | `0.05/s`, `0.000/mot` | 3 | `H20261025_01_base_gemma4_polyglot_dev12_a` (`model:gemma4:26b-a4b`) | 73.17 | 75.00 | 36.68 s | `H20261025_01_base_gemma4_4k_polyglot_dev12` (51.31) |

## 🔗 Niveau de co-défaillance $\beta(70)$, corrélation $\rho$ et plafond Oracle par catégorie

| Catégorie | $n$ | Co-défaillance $\beta(70)$ | $\beta_{\text{indép}}$ théorique | Corrélation $\bar{\rho}_{\text{err}}$ | Taille effective $n_{\text{eff}}$ | Oracle Qualité $\max(Q)$ | Oracle Objectif $\max(\text{Obj})$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`CODE`** | 9 | **0.00 %** (0/9) | 0.00 % | 0.000 | **3.00** | **99.11** | **87.85** |
| **`LONG_DOC`** | 3 | **33.33 %** (1/3) | 33.33 % | 0.000 | **3.00** | **77.50** | **74.81** |
| **`GLOBAL`** | 12 | **8.33 %** (1/12) | 0.52 % | 0.681 | **1.27** | **93.71** | **84.59** |

## Intégrité (scan anti-fuite `moa-scientific-rigor`)

| Architecture | Module | Constats actifs |
|---|---|---|
| `topo_adk_parallel_forge_moa` | `local_llm_adk/architectures/adk_parallel_forge_moa.py` | CRITICAL=0 · HIGH=0 |

### arch:topo_adk_parallel_forge_moa — détail

ΔQ par sous-dataset : `deepswe_mini_16` -6.2 (n=3), `polyglot_nodejs_dev` +5.8 (n=3), `polyglot_rust_dev` +9.3 (n=3), `prompts_complete_apps` -43.3 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `app:05_retro_tetris` | 93 → 25 | 35.6 → 26.5 | The candidate provided a basic HTML structure with a canvas and a game loop, but failed to implement almost all core Tetris mechanics, game modes, scoring, and  |
| `app:11_gta1_liberty_city` | 92 → 55 | 37.8 → 51.3 | The candidate provided a runnable HTML/JS/CSS framework with a fixed-timestep engine, basic 2.5D rendering, and procedural audio. However, it failed to implemen |
| `app:07_retro_mario_1` | 40 → 15 | 36.7 → 56.6 | The candidate provides a runnable HTML/JS structure but fails to implement nearly all specific requirements for a pixel-faithful Super Mario Bros. World 1-1. Ke |
| `deepswe:dasel-html-document-format` | 98 → 82 | 32.0 → 35.3 | The candidate provides a well-structured and mostly compliant solution, excelling in parsing, serialization, and deterministic mutation. Its primary limitation  |
| `deepswe:aiomonitor-task-snapshots-diff` | 98 → 95 | 32.2 → 121.4 | The candidate provided a comprehensive and well-structured solution, fully addressing all requirements including asynchronous task capture, structured diffing,  |
<!-- report-lint: on -->

Meilleurs gains : `polyglot_rust:01_zoxide_frecency_aging` 70→98, `polyglot_nodejs:02_dynamodb_lazy_recursive_schema` 88→98, `polyglot_nodejs:03_shiki_grammar_scope_injector` 92→100


### model:gemma4:26b-a4b — détail

ΔQ par sous-dataset : `deepswe_mini_16` +0.0 (n=3), `polyglot_nodejs_dev` +5.8 (n=3), `polyglot_rust_dev` +10.0 (n=3), `prompts_complete_apps` -19.2 (n=3)

Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :

<!-- report-lint: off -->
| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |
|---|:---:|:---:|---|
| `app:11_gta1_liberty_city` | 92 → 55 | 37.8 → 87.5 | The candidate provided a runnable HTML structure with a basic game loop and some implemented features like camera zoom and a rudimentary 2.5D effect. However, i |
| `app:05_retro_tetris` | 93 → 65 | 35.6 → 95.9 | The candidate provided a runnable Tetris game with switchable visual themes and basic chiptune audio, fulfilling several core requirements. However, it signific |
| `polyglot_rust:02_scc_bounded_spill_merger` | 100 → 98 | 31.0 → 34.4 | The response provides a complete, self-contained Rust module that perfectly implements all specified requirements, including complex tie-breaking logic and comp |
<!-- report-lint: on -->

Meilleurs gains : `polyglot_rust:01_zoxide_frecency_aging` 70→100, `polyglot_nodejs:02_dynamodb_lazy_recursive_schema` 88→98, `app:07_retro_mario_1` 40→48


## Exécution réelle sans erreur, par langage (métrique pré-enregistrée)

Compilation et exécution des blocs de code de chaque réponse : `python` (tests intégrés), `rustc --edition 2021` puis binaire, `node`, navigateur headless pour les applications HTML5 (15 frames, entrées synthétiques). Un item compte comme réussi seulement si au moins un langage a été exécuté et que tout passe.

| Run | Python | Rust | Node.js | JavaScript / HTML5 (app) | Total | Blocs non fermés |
|---|---|---|---|---|---|---|
| A — gemma4 seul, 1500 tokens, T=0,2 | 1/3 | 1/3 | 0/3 | 0/3 | 2/12 | 8 |
| A2 — réplicat A/A de A | 0/3 | 1/3 | 0/3 | 0/3 | 1/12 | 11 |
| B — gemma4 seul, 1500 tokens, T=0,25 (pas un réplicat) | 0/3 | 1/3 | 0/3 | 0/3 | 1/12 | 9 |
| A4k — gemma4 seul, 4096 tokens, T=0,2 | 0/3 | 2/3 | 3/3 | 1/3 | 6/12 | 2 |
| Candidat — topo_adk_parallel_forge_moa | 1/3 | 2/3 | 2/3 | 3/3 | 8/12 | 0 |

## Qualité du juge LLM, par langage

Moyenne de la note du juge LLM seule (configuration historique, double jugement des cas limites), items jugés uniquement.

| Run | Python | Rust | Node.js | JavaScript / HTML5 (app) | Moyenne | Items jugés |
|---|---|---|---|---|---|---|
| A — gemma4 seul, 1500 tokens, T=0,2 | 98,0 | 89,3 | 93,5 | 75,0 | 89,0 | 12/12 |
| A2 — réplicat A/A de A | 93,3 | 95,3 | 88,7 | 18,3 | 73,9 | 12/12 |
| B — gemma4 seul, 1500 tokens, T=0,25 (pas un réplicat) | 93,8 | 85,0 | 83,3 | 38,3 | 75,1 | 12/12 |
| A4k — gemma4 seul, 4096 tokens, T=0,2 | 98,0 | 99,3 | 99,3 | 55,8 | 88,1 | 12/12 |
| Candidat — topo_adk_parallel_forge_moa | 91,8 | 98,7 | 99,3 | 31,7 | 80,4 | 12/12 |

## Validité du juge LLM sur du code

Notes du juge LLM sur les 9 items de code (Python, Rust, Node.js) de chaque run, regroupées selon le résultat d'exécution (tous runs confondus, applications exclues) :

| Résultat d'exécution | Items | Note LLM moyenne |
|---|---|---|
| Le code s'exécute sans erreur | 14 | 98,0 |
| Réponse tronquée (bloc de code non fermé) | 19 | 87,9 |
| Code complet mais en échec (assertion, compilation, exception) | 12 | 98,2 |

Le juge LLM donne des notes du même ordre au code qui s'exécute, au code tronqué et au code complet qui échoue : sur ces tâches, la note LLM seule ne mesure pas si le code fonctionne. C'est pourquoi la métrique d'exécution réelle est indispensable à côté du juge.

Notes LLM des trois applications (`app:05`, `app:07`, `app:11`) par run :

| Run | Notes des applications |
|---|---|
| A — gemma4 seul, 1500 tokens, T=0,2 | 93,0 ; 40,0 ; 92,0 |
| A2 — réplicat A/A de A | 20,0 ; 25,0 ; 10,0 |
| B — gemma4 seul, 1500 tokens, T=0,25 (pas un réplicat) | 35,0 ; 25,0 ; 55,0 |
| A4k — gemma4 seul, 4096 tokens, T=0,2 | 65,0 ; 47,5 ; 55,0 |
| Candidat — topo_adk_parallel_forge_moa | 25,0 ; 15,0 ; 55,0 |

Pour le même modèle et le même réglage (A et A2), les notes d'une même application varient de plusieurs dizaines de points : sur du HTML incomplet, le bruit de jugement domine (n = 3 par run).

## Audit runtime des applications (`output/generated_apps/`)

Chaque `index.html` exécuté dans le navigateur headless. « Part écrite par le modèle » = taille du code produit par les 4 slots LLM rapportée au script complet ; le reste est le noyau runtime pré-écrit (entrées, physique, audio, sprites, garde de contrat).

| Fichier | Modifié | Runtime sans erreur | Part écrite par le modèle | Patch runtime | Garde d'isolation |
|---|---|---|---|---|---|
| `output/generated_apps/gta1_liberty_city/11-gta1/index.html` | 2026-10-25 10:38 | oui | 22 % | oui | non |
| `output/generated_apps/gta1_liberty_city/index.html` | 2026-10-25 10:38 | oui | 22 % | oui | non |
| `output/generated_apps/gta5_los_santos/12-gta5/index.html` | 2026-10-25 00:31 | non | — (ancienne génération) | non | non |
| `output/generated_apps/isometric_city_sim/index.html` | 2026-10-25 01:08 | non | — (ancienne génération) | non | non |
| `output/generated_apps/retro_mario_1/07-retro-mario-1/index.html` | 2026-10-25 10:37 | oui | 21 % | oui | non |
| `output/generated_apps/retro_mario_1/index.html` | 2026-10-25 10:37 | oui | 21 % | oui | non |
| `output/generated_apps/retro_tetris/05-retro-tetris/index.html` | 2026-10-25 10:36 | oui | 20 % | non | non |
| `output/generated_apps/retro_tetris/index.html` | 2026-10-25 10:36 | oui | 20 % | non | non |
| `output/generated_apps/roguelike_dungeon_crawler/index.html` | 2026-10-25 01:09 | non | — (ancienne génération) | non | non |
| `output/generated_apps/synth_daw_studio/index.html` | 2026-10-25 01:08 | non | — (ancienne génération) | non | non |
| `output/generated_apps/vector_cad_canvas/index.html` | 2026-10-25 01:09 | non | — (ancienne génération) | non | non |

Les trois applications régénérées par le candidat s'exécutent sans erreur, mais le juge LLM les note entre 15,0 et 55,0 sur 100 (mécaniques demandées absentes) : l'absence d'exception runtime ne mesure pas la complétude, et environ quatre cinquièmes du script exécuté sont du code pré-écrit. Les cinq autres applications datent de la génération précédente et échouent toujours.

## Score combiné 0,5·LLM + 0,5·exécution (post-hoc, exploratoire)

Ce score a été construit après avoir vu les résultats de A ; il n'est pas pré-enregistré et n'entre pas dans la décision. Il est donné pour situer l'effet de la vérification par exécution.

| Run | Score combiné moyen |
|---|---|
| A — gemma4 seul, 1500 tokens, T=0,2 | 52,8 |
| A2 — réplicat A/A de A | 41,1 |
| B — gemma4 seul, 1500 tokens, T=0,25 (pas un réplicat) | 41,7 |
| A4k — gemma4 seul, 4096 tokens, T=0,2 | 69,1 |
| Candidat — topo_adk_parallel_forge_moa | 73,5 |

## Diagramme du pipeline évalué

```mermaid
flowchart LR
    P["Enonce polyglot_dev12 (12 items)"] --> R{"Routeur de regime"}
    R -->|"9 items code"| S["Specialiste code (2200 tokens)"]
    S --> C2["Continuation C2 si bloc ouvert"]
    C2 --> SB["Sandbox reelle : python, rustc, node"]
    SB -->|"echec"| RP["Boucle de reparation (2 passes max)"]
    RP --> SB
    SB -->|"succes ou budget epuise"| OUT["Reponse"]
    R -->|"3 items app"| F["4 slots paralleles World, Player, Gameplay, Renderer (650-700 tokens)"]
    F --> SH["Assemblage dans un noyau runtime pre-ecrit"]
    SH --> HB["Navigateur headless : 15 frames + entrees"]
    HB -->|"echec"| PA["RuntimePatchAgent (2 passes) puis garde d'isolation"]
    PA --> HB
    HB --> OUT
    OUT --> J["Juge LLM : signature gemini-3.8-flash, appel reel gemini-2.5-flash"]
    OUT --> X["Metrique deterministe : execution sans erreur"]
```

![Pipeline évalué (rendu Mermaid)](../output/2026-10-25_1114_polyglot_forge_v26_benchmark_report_pipeline_evaluation_mermaid.png)

![Pipeline évalué (infographie)](../output/2026-10-25_1114_polyglot_forge_v26_benchmark_report_pipeline_evaluation_infographic.jpg)

## Motifs d'échec (suite de développement)

1. **`polyglot_rust:03_prometheus_transactional_reloader` (candidat).** Erreur de compilation `E0282` (type manquant sur un `Vec::new()`) toujours présente après les deux passes de réparation. La porte de vérification ne transmettait à l'agent de réparation que la première ligne de l'erreur, sans numéro de ligne ni extrait de code, parce que l'audit syntaxique s'exécutait avant le compilateur complet. Corrigé après le run (exécution réelle avant l'audit syntaxique, message `rustc` avec extrait) ; l'effet de ce correctif n'est pas mesuré.
2. **`deepswe:bandit-structured-nosec-directives` et `deepswe:aiomonitor-task-snapshots-diff` (candidat et A4k).** Les auto-tests écrits par le modèle échouent sur leurs propres assertions (`assert len(results) == 1`, `assert len(diff1.leaked_or_pending) >= 2`) : implémentation et tests divergent. Côté candidat, les deux passes de réparation (121 s et 150 s de latence totale) n'ont pas convergé. Le juge LLM note ces réponses entre 95 et 98.
3. **`polyglot_nodejs:03_shiki_grammar_scope_injector` (candidat).** L'échappement HTML d'une balise fermante `</script>` coupée entre deux jetons de coloration produit une sortie différente de celle attendue par le test `strictEqual` du modèle ; le juge LLM note la réponse 100.
4. **Applications (candidat).** Exécution sans erreur, mais notes LLM basses : chacun des quatre slots dispose de 650 à 700 tokens pour des spécifications de plusieurs milliers de mots, et le code produit par les slots ne représente qu'environ un cinquième du script exécuté.
5. **Baselines à 1500 tokens.** La plupart des réponses s'arrêtent au plafond, au milieu d'un bloc de code ; aucune application n'est complète.

## Conclusion et suites

- **Décision : REJECT** pour `topo_adk_parallel_forge_moa` (journalisée par `compare_runs`, σ mesuré A/A) : ΔObjectif négatif avec IC95 entièrement sous zéro, ΔQ non significatif, latence moyenne +48 s, et deux contraintes pré-enregistrées non respectées (gabarit codé en dur, budget de tokens inéquitable).
- **À budget de tokens comparable, le modèle seul fait aussi bien sur le code.** A4k et le candidat ont chacun 5 items de code exécutables sur 9 ; A4k obtient des notes LLM égales ou supérieures sur Python, Rust et Node.js, pour une latence moyenne de 54,8 s contre 81,9 s (tous items). L'écart d'exécution entre le candidat et A s'explique principalement par la troncature de A.
- **Sur les applications**, le candidat passe le contrôle runtime 3 fois sur 3 contre 1 sur 3 pour A4k, mais grâce au noyau pré-écrit et avec des notes LLM plus basses (15 à 55 contre 47,5 à 65).
- **Le juge LLM seul ne mesure pas le fonctionnement du code** : il note le code complet en échec (98,2 en moyenne) comme le code qui s'exécute (98,0). Toute comparaison future doit garder la métrique d'exécution réelle à côté du juge, et une vérification de complétude par rapport aux exigences de l'énoncé, que ni le juge ni le contrôle runtime n'assurent aujourd'hui.
- **Pour la conception suivante** : signature de juge qui nomme le modèle réellement appelé ; aucune constante ou noyau spécifique à un domaine ; baseline mono-modèle à budget de tokens égal dès la pré-inscription ; applications produites en plusieurs fichiers par plusieurs appels, chacun vérifié par exécution ; boucle de complétude fondée sur la liste des exigences de l'énoncé.

## Reproductibilité

- `H20261025_01_base_gemma4_polyglot_dev12_a` (baseline) : cible `model:gemma4:26b-a4b` , suite `polyglot_dev12` (seed 42, limit ∅), git `5f8485f`, diff `fc4535ef236f`, moteur `cpp` sha `9424ce676d2a` ⚠ arbre sale (diff tracé dans code_diff.patch), hypothèse `H-20261025-01` — données : `output/moa_runs/H20261025_01_base_gemma4_polyglot_dev12_a`
- `H20261025_01_cand_forge_v26_polyglot_dev12` (candidate) : cible `arch:topo_adk_parallel_forge_moa` , suite `polyglot_dev12` (seed 42, limit ∅), git `5f8485f`, diff `56a095d1cbab`, moteur `cpp` sha `9424ce676d2a` ⚠ arbre sale (diff tracé dans code_diff.patch), hypothèse `H-20261025-01` — données : `output/moa_runs/H20261025_01_cand_forge_v26_polyglot_dev12`
- `H20261025_01_base_gemma4_4k_polyglot_dev12` (candidate) : cible `model:gemma4:26b-a4b` , suite `polyglot_dev12` (seed 42, limit ∅), git `5f8485f`, diff `db623705b1db`, moteur `cpp` sha `9424ce676d2a` ⚠ arbre sale (diff tracé dans code_diff.patch), hypothèse `H-20261025-01` — données : `output/moa_runs/H20261025_01_base_gemma4_4k_polyglot_dev12`
- `H20261025_01_base_gemma4_polyglot_dev12_a2` (noise) : cible `model:gemma4:26b-a4b` , suite `polyglot_dev12` (seed 42, limit ∅), git `5f8485f`, diff `d894b7d00b62`, moteur `cpp` sha `9424ce676d2a` ⚠ arbre sale (diff tracé dans code_diff.patch), hypothèse `H-20261025-01` — données : `output/moa_runs/H20261025_01_base_gemma4_polyglot_dev12_a2`
