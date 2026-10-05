# 📜 Agent Guidelines & Mandatory Hooks

## 🔄 Règle Impérative : Maintenance Automatique de `_rapport_index.md`

À chaque fois qu'un rapport de benchmark, de recherche, d'architecture ou d'évaluation (fichier `.md` dans `output/`, `work/` ou à la racine) est créé ou modifié :
1. **Exécuter impérativement** le script de réindexation :
   ```bash
   .venv/bin/python build_rapport_index.py
   ```
2. **Vérifier** que `_rapport_index.md` (à la racine) et `output/_rapport_index.md` ont bien été mis à jour avec le titre, la date, la taille et le résumé du nouveau rapport.
3. Ne jamais laisser un nouveau rapport non indexé dans l'index chronologique.

## 🗓️ Règle Impérative : Nom et date des rapports et fichiers de résultats (`.md` et `.json`)

Tout **nouveau** rapport `.md` ou fichier de résultats `.json` (dans `output/`, ses sous-dossiers de résultats, `work/` ou à la racine), qu'il soit généré par script ou rédigé à la main :
1. **Nom de fichier** : `YYYY-MM-DD_HHMM_<sujet>.md` / `YYYY-MM-DD_HHMM_<sujet>.json` — date **et heure-minute** de génération en tête (classement chronologique direct, convention v2 du 2026-10-04), puis `_`, puis un sujet court en snake_case (ex. `output/2026-10-04_1130_nuit7_decontamination_bilan.md`, `output/2026-10-04_1130_benchmark_<sujet>_results.json`). Ne pas mettre la date en fin de nom ni préfixer par `rapport_`. Un script qui écrit un JSON de résultats doit construire ce nom lui-même (`f"{datetime.datetime.now():%Y-%m-%d_%H%M}_<sujet>.json"`). Les fichiers créés avant le 2026-10-04 11:15 gardent l'ancienne forme `YYYY-MM-DD_<sujet>`.
2. **En-tête (`.md` uniquement)** : une ligne `**Date**: YYYY-MM-DD HH:MM` (format ISO, lu par l'indexeur) juste sous le titre H1.
3. **Exemptés** : fichiers internes d'un run du harnais (`output/moa_runs/<run_id>/meta.json`, `*.jsonl`), traces (`output/traces/`), fichiers d'état/checkpoint/config (`*_state.json`, `*checkpoint*.json`, `configs/`), jeux de données (`data/`).
4. `build_rapport_index.py` affiche un avertissement `⚠ NOMMAGE` pour tout `.md`/`.json` créé depuis le 2026-09-27 qui ne respecte pas ces règles (heure-minute exigée depuis le 2026-10-04 11:15) : le corriger avant de terminer. `compare_runs.py --report` ajoute le préfixe `YYYY-MM-DD_HHMM_` automatiquement.
5. Ne pas renommer les fichiers antérieurs (liens et chemins codés dans les scripts). Si un fichier est renommé, mettre à jour **toutes** ses références (scripts, rapports, skills) puis vérifier qu'aucun lien n'est orphelin : `.venv/bin/python .agents/skills/moa-research-loop/scripts/check_orphan_links.py` (doit afficher 0).

## 🧭 Skills du dépôt (`.agents/skills/`, lien `skills/`)

Pour toute recherche, conception ou évaluation d'architecture MoA locale, partir du skill **`moa-research-loop`** (point d'entrée), qui orchestre `moa-architecture-builder` (implémentation), `moa-bench-harness` (mesure : `preflight.py` → `moa_bench.py` → `compare_runs.py`) et `moa-test-protocol` (règles statistiques). Ne plus écrire de nouveau `run_benchmark_*.py` pour ce que le harnais couvre.

## 🛡️ Règle Impérative : Rigueur scientifique (skill `moa-scientific-rigor`)

Avant toute mesure, comparaison ou citation d'un score d'architecture MoA :
1. **G1 — Aucune fuite de réponse** : `.venv/bin/python .agents/skills/moa-scientific-rigor/scripts/leak_scan.py --arch <tag>` (intégré à `preflight.py --arch`) doit rapporter 0 CRITICAL ; l'architecture ne reçoit que l'énoncé (jamais `required_facts`, `expected_*`, référence Alpaca, gold DeepSWE) et ne contient aucune réponse ni branche calée sur un prompt de benchmark.
2. **G3 — Séparation dev/holdout** : itérer sur les suites `dev*` ; confirmer une seule fois par hypothèse sur `holdout*` (`--hypothesis H-… --confirm-holdout`). `strat50`, `s408`, `canonical8` sont contaminés (diagnostic seulement).
3. **G4 — Sonde contrefactuelle** : `perturbation_probe.py --arch <tag> --with-originals` sans ECHO avant toute adoption.
4. Ne jamais citer un score historique listé « non probant » dans `output/rapport_audit_fuites_reponses_2026-09-26.md`.
