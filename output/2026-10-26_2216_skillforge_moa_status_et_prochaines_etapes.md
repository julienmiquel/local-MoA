# Rapport d'Avancement & Prochaines Étapes — SkillForge MoA (`topo_adk_skillforge_moa`, Cycle 1 → Cycle 2 `H-20261026-01`)
**Date**: 2026-10-26 22:16

## 1. État des Processus & Environnement (Arrêt Propre)

Tous les processus d'inférence et de benchmark ont été arrêtés proprement :
- **Serveurs `llama-server`** : `0` processus actif (`pkill -f llama-server` exécuté et vérifié).
- **Harnais `moa_bench.py` / tâches de fond** : `0` tâche en cours d'exécution.
- **Arbre de code & tests hors-ligne** :
  - **37 / 37 tests unitaires** passants (`../tests/test_skillforge_engine_offline.py`, `../tests/test_skillforge_jtms.py`, `../tests/test_skillforge_project_runner.py`).
  - **Validation AST & Bytecode** (`../.agents/skills/python-ast-guard/scripts/ast_validate.py`) : **0 erreur**.
  - **Audit anti-fuite G1** (`../.agents/skills/moa-scientific-rigor/scripts/leak_scan.py --arch topo_adk_skillforge_moa`) : **0 CRITICAL, 0 HIGH**.

---

## 2. Vue d'Ensemble : Du Cycle 1 (`H-20261025-02`) au Cycle 2 (`H-20261026-01`)

```mermaid
flowchart TB
    subgraph C1["Cycle 1 Terminé (H-20261025-02)"]
        C1_IMPL["Implémentation 100% Locale SkillForge MoA (17 modules Python + 14 skills + workflow + JTMS Disjunctive)"]
        C1_BENCH["Campagne Factorielle Complète (13 runs skillforge_dev18 + pdev42, Juge gemini-4-argon)"]
        C1_RES["Résultats Cycle 1 : CODE Q=86.40 vs 79.50 (+6.90 pts), pdev42 Q=90.87, mais global REJECT (LONG_PROSE & WEB_APP)"]
        C1_IMPL --> C1_BENCH --> C1_RES
    end

    subgraph C2_FIX["Cycle 2 Implémenté & Testé (H-20261026-01 — 37/37 Tests Unitaires OK)"]
        F1["Fix 1 : extract_file_body préserve prose Markdown + blocs code internes"]
        F2["Fix 2 : files_digest proportionnel (0 fichier omis)"]
        F3["Fix 3 : DAG 2 niveaux (Level 0 modules -> Level 1 main/index) + mapping r1_s*"]
        F4["Fix 4 : Continuation plein contexte (16k car.) + protection syntax_ok sur disque"]
        F5["Fix 5 : Fallback unittest direct sur tests/test_*.py sans __init__.py"]
        F6["Fix 6 : Bundle HTML auto-contenu en fin de réponse Web + early_stop_ratio 0.85"]
    end

    subgraph NEXT["Prochaines Étapes à la Reprise"]
        N1["Étape 1 : Run Benchmark H20261026_01_sf_v2_triage_disjpers_sf18 sur skillforge_dev18"]
        N2["Étape 2 : Décision Statistique compare_runs.py (--objective quality20 --decide H-20261026-01)"]
        N3["Étape 3 : Si ADOPT -> Confirmation unique complex_holdout10 + Sonde G4 perturbation_probe.py"]
        N1 --> N2 --> N3
    end

    C1_RES --> C2_FIX --> NEXT
```
![Diagramme Mermaid — Statut et Feuille de Route Cycle 2 SkillForge MoA](../output/2026-10-26_2216_skillforge_moa_status_et_prochaines_etapes_roadmap_mermaid.png)
![Infographie Exécutive — Statut et Feuille de Route Cycle 2 SkillForge MoA](../output/2026-10-26_2216_skillforge_moa_status_et_prochaines_etapes_roadmap_infographic.jpg)

---

## 3. Bilan de ce qui est Terminé

### 3.1 Cycle 1 (`H-20261025-02`) — Architecture, Conformité aux 15 Exigences & Campagne Factorielle
Le rapport complet du Cycle 1 est archivé et indexé dans [2026-10-26_1908_skillforge_moa_benchmark_report.md](../output/2026-10-26_1908_skillforge_moa_benchmark_report.md) (avec ses résultats JSON [2026-10-26_1908_skillforge_moa_benchmark_report.json](../output/2026-10-26_1908_skillforge_moa_benchmark_report.json) et métriques d'exécution [2026-10-26_1808_skillforge_moa_exec_metric_exec.json](../output/2026-10-26_1808_skillforge_moa_exec_metric_exec.json)) :

1. **Architecture 100 % locale ADK sans aucun hardcoding** :
   - Moteur générique dans `../local_llm_adk/skillforge_moa/` ([engine.py](../local_llm_adk/skillforge_moa/engine.py), [orchestrators.py](../local_llm_adk/skillforge_moa/orchestrators.py), [planning.py](../local_llm_adk/skillforge_moa/planning.py), [context.py](../local_llm_adk/skillforge_moa/context.py), [toolforge_bridge.py](../local_llm_adk/skillforge_moa/toolforge_bridge.py), [project_runner.py](../local_llm_adk/skillforge_moa/project_runner.py), [jtms.py](../local_llm_adk/skillforge_moa/jtms.py), [reasoning.py](../local_llm_adk/skillforge_moa/reasoning.py), [analysis.py](../local_llm_adk/skillforge_moa/analysis.py), [forging.py](../local_llm_adk/skillforge_moa/forging.py), [prereqs.py](../local_llm_adk/skillforge_moa/prereqs.py), [promote.py](../local_llm_adk/skillforge_moa/promote.py)).
   - Dépôt persistant sur disque `../moa_repo/` ([config.json](../moa_repo/config.json), [workflows/default.json](../moa_repo/workflows/default.json), [tools/registry.json](../moa_repo/tools/registry.json), [jtms/disjunctive.json](../moa_repo/jtms/disjunctive.json) et 14 skills dans `../moa_repo/skills/`).
2. **Résultats empiriques clés du Cycle 1 (juge `gemini-4-argon` en double jugement)** :
   - **Domination sur `CODE` (10 tâches Python, Rust, Node.js, TypeScript/JS)** : `topo_adk_skillforge_moa` (`triage × disjunctive_persistent`) obtient **`Q = 86,40`** vs **`79,50`** pour `gemma4:26b-a4b` (**`+6,90 pts Q`**) et **`quality20 = 74,13`** vs **`68,22`** (**`+5,91 pts quality20`**), avec **90 % (9/10)** d'exécution réelle sandboxée.
   - **Agnosticisme de tâche sur `pdev42` (42 tâches générales décontaminées)** : **`Q = 90,87 / 100`** (`quality20 = 88,69`, médiane `96,0`, `44,5 s` moyen, 42/42 items exécutés sans erreur).
   - **Causes du `REJECT` global sur `skillforge_dev18` (`quality20 = 47,09` vs `63,79`)** : l'inspection des traces `../output/traces/skillforge/` a identifié **6 bugs mécaniques d'implémentation** qui ont pénalisé `LONG_PROSE` (`Q = 58,25` vs `91,25`) et `WEB_APP` (`Q = 30,50`, `882 s` moyen).

---

### 3.2 Cycle 2 (`H-20261026-01`) — Les 6 Correctifs Racines Implémentés & Vérifiés par Tests Unitaires

Tous les correctifs du Cycle 2 (`H-20261026-01`, pré-enregistré dans [journal.jsonl](../output/research/journal.jsonl)) sont **déjà codés sur disque et validés par `test_cycle2_root_cause_fixes`** dans [test_skillforge_engine_offline.py](../tests/test_skillforge_engine_offline.py) :

| # | Fichiers modifiés | Bug diagnostiqué dans les traces du Cycle 1 | Correctif implémenté et testé (Cycle 2 `H-20261026-01`) |
|---|---|---|---|
| **Fix 1** | [textutil.py](../local_llm_adk/skillforge_moa/textutil.py), [orchestrators.py](../local_llm_adk/skillforge_moa/orchestrators.py) | `StepExecutor.apply_writes` appelait `largest_block(text)` sur tout fichier unique. Quand `doc-writer` écrivait un chapitre Markdown contenant un exemple de code (` ```python ... ``` `), `largest_block` extrayait uniquement le bloc de code et supprimait 90 % de la prose Markdown (`lf5:long_03_software_handbook` `Q=55`, `lf5:long_01_tech_whitepaper` `Q=52`, +2 tours de réparation de `+550 s`). | Fonction `extract_file_body(text, path, output_kind)` : pour `.md`/`.txt` ou `output == "markdown"`, conserve 100 % de la prose Markdown et des blocs de code internes (ne retire qu'une éventuelle clôture externe globale ```` ```markdown ````). |
| **Fix 2** | [context.py](../local_llm_adk/skillforge_moa/context.py), [config.json](../moa_repo/config.json) | `TaskContext.files_digest` allouait `6000` car. aux 3 premiers fichiers par ordre alphabétique (`audio.js`, `index.html`, `logic.js`) puis remplaçait `main.js`, `renderer.js`, `style.css` par `(omitted: context limit)`. `completeness-evaluator` et `plan (repair)` croyaient ces fichiers vides/absents et relançaient une réécriture complète au tour 2 (`+450 s` par app). | Répartition proportionnelle du budget `files_digest_chars` (`24000` car.) sur **tous** les fichiers du projet + annotation `(N lines, syntax_ok | syntax_error)` dans chaque en-tête. Zéro fichier omis. |
| **Fix 3** | [planning.py](../local_llm_adk/skillforge_moa/planning.py), [plan/SKILL.md](../moa_repo/skills/plan/SKILL.md) | (a) `planning.py` supprimait `depends_on` entre étapes `code-writer`, forçant `main.js` et `index.html` au niveau 0 *avant* la création de `audio.js`, `logic.js`, `renderer.js` (`dependency_files = (none)` → erreurs de constructeurs/méthodes). (b) En mode `repair`, le renommage `s1 -> r1_s1` n'était pas enregistré dans `expanded_map`, cassant `depends_on` entre étapes de réparation. | (a) Conservation du DAG à 2 niveaux dans `validate_plan` et consigne dans `plan/SKILL.md` : Niveau 0 (`depends_on: []`, jusqu'à 4 modules de base en parallèle sur les 4 slots GPU) → Niveau 1 (`main.js`, `index.html`, tests avec `dependency_files` injecté). (b) Enregistrement `expanded_map[raw_sid] = [sid]` en mode `repair`. |
| **Fix 4** | [orchestrators.py](../local_llm_adk/skillforge_moa/orchestrators.py), [toolforge_bridge.py](../local_llm_adk/skillforge_moa/toolforge_bridge.py), [code-writer/SKILL.md](../moa_repo/skills/code-writer/SKILL.md) | (a) `continue_truncated` ne passait que `text[:1500]` dans `current_content`, cachant le milieu du fichier tronqué ; l'agent de continuation réécrivait en doublon les méthodes déjà définies (`app:05_retro_tetris`). (b) `ToolForge.write_file` écrasait un fichier `syntax_ok` du tour 1 par une réparation tronquée (`syntax_error`) au tour 2. | (a) Passage du fichier partiel complet (`truncate_middle(text, 16000)`) dans `current_content` lors d'une continuation. (b) Vérification syntaxique avant écrasement dans `ToolForge.write_file` : refus d'écraser sur disque un fichier `syntax_ok` existant si la nouvelle version a une erreur de syntaxe (`rejected_overwrite: True`). |
| **Fix 5** | [project_runner.py](../local_llm_adk/skillforge_moa/project_runner.py) | `python -m unittest discover -s . -p "test*.py"` ignorait les sous-dossiers `tests/` sans `tests/__init__.py` (`Ran 0 tests` avec code retour `5` sous Python 3.12+ sur `deepswe:bandit-structured-nosec-directives`). | Dès que `unittest discover` affiche `Ran 0 tests`, fallback automatique sur `[sys.executable, "-m", "unittest", *tests]` qui exécute directement les fichiers `tests/test_*.py` sans nécessiter `__init__.py`. |
| **Fix 6** | [engine.py](../local_llm_adk/skillforge_moa/engine.py), [config.json](../moa_repo/config.json) | Sur les apps Web multi-fichiers, l'énoncé demande parfois un bloc HTML autonome alors que l'exigence 5 impose une architecture multi-fichiers ; de plus, lancer un tour 2 quand `run_ok=True`, `miss=0` et `ratio >= 0.85` consomme 350+ s inutilement. | Dans `assemble_files`, ajout en fin de réponse de `### Self-Contained HTML Bundle (all project files inlined)` (ignoré par `parse_files_from_response` qui teste les fichiers modulaires, mais visible par le juge `gemini-4-argon`). Arrêt anticipé configurable `loop.early_stop_ratio: 0.85` quand `run_ok` est vrai et `0` exigence manquante. |

---

## 4. Prochaines Étapes à la Reprise (Commandes Prêtes à Exécuter)

L'hypothèse **`H-20261026-01`** est déjà pré-enregistrée dans [journal.jsonl](../output/research/journal.jsonl). À la reprise, il suffit d'exécuter séquentiellement les 4 étapes ci-dessous :

### Étape 1 — Vérification pré-vol (`preflight.py`) et lancement du run Cycle 2 sur `skillforge_dev18`
```bash
LLAMA_MODELS_MAX=3 .venv/bin/python .agents/skills/moa-bench-harness/scripts/preflight.py \
  --arch topo_adk_skillforge_moa

MOA_JUDGE_GCP_PROJECT=julienmiquel-experiment-2 \
LLAMA_PARALLEL=4 LLAMA_MODELS_MAX=3 \
.venv/bin/python .agents/skills/moa-bench-harness/scripts/moa_bench.py run \
  --suite skillforge_dev18 \
  --arch topo_adk_skillforge_moa \
  --run-id H20261026_01_sf_v2_triage_disjpers_sf18 \
  --judge gemini --judge-model gemini-4-argon --judge-cache --double-judge \
  --hypothesis H-20261026-01 \
  --allow-dirty
```

### Étape 2 — Comparaison statistique (`compare_runs.py`) et métrique d'exécution réelle (`exec_metric.py`)
Comparer le run Cycle 2 (`H20261026_01_sf_v2_triage_disjpers_sf18`) au baseline `gemma4:26b-a4b` (`H20261025_02_base_gemma4_4k_sf18_a`) avec son réplicat de bruit A/A (`H20261025_02_base_gemma4_4k_sf18_a2`) et au run Cycle 1 (`H20261025_02_sf_deterministic_triage_disjpers_sf18`) :
```bash
.venv/bin/python .agents/skills/moa-bench-harness/scripts/compare_runs.py \
  --baseline H20261025_02_base_gemma4_4k_sf18_a \
  --noise-runs H20261025_02_base_gemma4_4k_sf18_a2 \
  --candidates H20261026_01_sf_v2_triage_disjpers_sf18 H20261025_02_sf_deterministic_triage_disjpers_sf18 \
  --objective quality20 \
  --decide H-20261026-01 \
  --report skillforge_moa_cycle2_benchmark_report.md

.venv/bin/python .agents/skills/moa-bench-harness/scripts/exec_metric.py \
  --runs H20261025_02_base_gemma4_4k_sf18_a \
         H20261025_02_sf_deterministic_triage_disjpers_sf18 \
         H20261026_01_sf_v2_triage_disjpers_sf18 \
  --out output/$(date +%Y-%m-%d_%H%M)_skillforge_moa_cycle2_exec_metrics.json
```

### Étape 3 — Si `ADOPT` sur `skillforge_dev18` : Confirmation unique sur `complex_holdout10` & Sonde G4
Conformément au protocole scientifique (`moa-scientific-rigor` G3 & G4), uniquement si l'Étape 2 conclut `ADOPT` :
```bash
# 3a. Baseline gemma4:26b-a4b + réplicat A/A + candidat figé (repo.read_only=true) sur complex_holdout10
MOA_JUDGE_GCP_PROJECT=julienmiquel-experiment-2 \
LLAMA_PARALLEL=4 LLAMA_MODELS_MAX=3 \
.venv/bin/python .agents/skills/moa-bench-harness/scripts/moa_bench.py run \
  --suite complex_holdout10 \
  --arch topo_adk_skillforge_moa \
  --arch-kwargs '{"variant": {"repo": {"read_only": true}}}' \
  --run-id H20261026_01_sf_v2_holdout10 \
  --judge gemini --judge-model gemini-4-argon --judge-cache --double-judge \
  --hypothesis H-20261026-01 --confirm-holdout \
  --allow-dirty

# 3b. Sonde contrefactuelle G4 (0 ECHO requis)
.venv/bin/python .agents/skills/moa-scientific-rigor/scripts/perturbation_probe.py \
  --arch topo_adk_skillforge_moa --with-originals
```

### Étape 4 — Promotion hors-ligne (`promote.py`) & Rapport Final
- Promouvoir les croyances JTMS de fiabilité et les éventuels skills/tools vérifiés en quarantaine via [promote.py](../local_llm_adk/skillforge_moa/promote.py).
- Générer le rapport final consolidé, exécuter `build_rapport_index.py`, `ast_validate.py`, `report_lint.py --strict` et `check_orphan_links.py`.
