---
name: moa-research-loop
description: |
  Point d'entrée et méthodologie de RECHERCHE d'architectures Mixture-of-Agents (MoA) locales dans local-llm :
  boucle hypothèse → implémentation → criblage → confirmation → décision, avec journal de recherche anti-doublon,
  extraction des idées des tournois Co-Scientist archivés, acquis empiriques du dépôt (chiffres fiables vs non comparables,
  modes d'échec, débits M4 Pro) et règles de budget de calcul.

  Utiliser ce skill dès que l'utilisateur ou un agent souhaite :
    1. Chercher / proposer / améliorer une architecture MoA locale, lancer un cycle de hill climbing ou d'ablation.
    2. Décider quelle expérience lancer ensuite, prioriser des hypothèses, estimer un budget de calcul.
    3. Exploiter les résultats Co-Scientist (`local_llm_adk/research-docs/`) pour en tirer des architectures testables.
    4. Rédiger un rapport de recherche MoA honnête (chiffres comparables, baseline mono-modèle, décision statistique).
  Orchestre les skills `moa-architecture-builder` (implémentation), `moa-bench-harness` (mesure), `moa-test-protocol` (règles statistiques)
  et `moa-scientific-rigor` (anti-fuite / anti-biais : leak_scan, perturbation_probe, séparation dev/holdout — gates obligatoires).
license: Apache-2.0
metadata:
  version: v1.1
  author: Antigravity AI
---

# 🔬 MoA Research Loop — chercher plus vite, conclure plus juste

## 0. Orientation (≤ 2 min, à faire à chaque nouvelle session de recherche)

```bash
J=.agents/skills/moa-research-loop/scripts/research_journal.py
H=.agents/skills/moa-bench-harness/scripts
.venv/bin/python $J list                      # hypothèses déjà testées / en cours → ne pas les refaire
.venv/bin/python $J stats                     # adopted / rejected / inconclusive (hypothèses seulement)
.venv/bin/python $H/moa_bench.py status       # runs existants (réutilisables comme baselines)
.venv/bin/python $H/preflight.py              # serveurs, contention GPU (un benchmark tourne-t-il déjà ?), arbre git propre ?
```
Puis lire [empirical_learnings.md](../../../.agents/skills/moa-research-loop/references/empirical_learnings.md) : **la plupart des scores historiques (dashboard RSI 96/87, matrice 97,67) ne sont pas comparables** (heuristiques, mode WARM, 6 prompts, juges mélangés). Ne jamais les utiliser comme baseline : re-mesurer avec le harnais.

## 1. La boucle (une hypothèse = une variable)

```text
1 Source ─► 2 Carte d'hypothèse (pré-enregistrée) ─► 3 Priorisation ─► 4 Implémentation (variant JSON > nouvelle classe)
                                                         │   └─ G1 leak_scan --arch (0 CRITICAL/HIGH)
                                                         ▼
                                   5 Criblage dev42 vs baseline (+ baseline_bis → σ_noise)
                                   ├─ REJECT ─────────────► compare_runs --decide → rejected
                                   ├─ INCONCLUSIVE / ADOPT(provisoire) ► 6 dev92 → holdout scellé pholdout_v4_60 (une seule fois) + perturbation_probe
                                   │                          ├─ ADOPT confirmé holdout ► 7 Fusion des briques adoptées (+ s808 champion, diagnostic)
                                   │                          └─ sinon ─────────► rejected / inconclusive
                                   └──────────────────────► 8 Rapport compare_runs --report --decide + build_rapport_index
```

1. **Source** — par ordre de rendement :
   - *Motifs d'échec du champion courant* : section « Pires régressions » de `compare_runs.py`, ou les items à score < 50 d'un run (`output/moa_runs/<run>/judgements__*.jsonl`). Classer : routage, hallucination factuelle, calcul faux, troncature, langue, refus. **Ne jamais corriger un échec en codant le contenu de la réponse attendue** (skill `moa-scientific-rigor` §3). **Jamais sur un holdout** : les échecs se lisent sur les suites dev ; les énoncés du holdout scellé v4 ne sont jamais lus par les concepteurs.
   - *Questions ouvertes* listées en fin de [empirical_learnings.md](../../../.agents/skills/moa-research-loop/references/empirical_learnings.md).
   - *Idées Co-Scientist* : `coscientist_digest.py list | top --session <id> | idea --session <id> --rank N | search "<mot>"`, puis traduction via [idea_to_hypothesis.md](../../../.agents/skills/moa-research-loop/references/idea_to_hypothesis.md) (mécanisme causal → approximation avec briques existantes).
   - *Littérature* : skill global `literature-search-arxiv` (MoA, self-consistency, verifier-guided decoding, routing SLM).
2. **Carte** : `research_journal.py add --title … --component … --metric … --constraint … --mechanism … --source … --baseline <tag> --impact 1-5 --effort 1-5` (refuse les doublons proches ; `search` avant). Elle vaut **pré-enregistrement** (métrique, suite, seuil) : pas de changement de critère après avoir vu les résultats. Un panorama / benchmark sans intervention n'est **pas** une hypothèse : `add --kind benchmark` (fichier `output/research/benchmarks.jsonl`, hors statistiques ADOPT/REJECT).
3. **Priorisation** : trier par impact/effort (`list`) ; estimer le coût avec `moa_bench.py run … --dry-run` (ETA). Préférer ce qui teste une question ouverte avec ≤ 2 h de calcul.
4. **Implémentation** (skill `moa-architecture-builder`) : d'abord une **ablation par `variant`** d'une archi existante ; sinon `scaffold_architecture.py --register`. Toujours `preflight.py --arch <tag>` (aucune substitution de modèle, **leak_scan sans CRITICAL**). **Commiter** avant tout run probant : `moa_bench.py run` refuse un arbre git sale (`--allow-dirty` = diff sauvegardé dans le run, interdit sur holdout scellé).
5. **Criblage** (skill `moa-bench-harness`) : `smoke5` → `dev42` pour baseline, baseline_bis (σ_noise) et candidat, puis `compare_runs.py` (ITT, Holm si plusieurs candidats). Ajouter la baseline mono-modèle `--model qwen2.5:3b` si absente. `strat50`/`canonical8`/`s408`/`s808` sont **contaminés** (prompts vus pendant le développement) : diagnostic seulement, jamais d'ADOPT. Sans runs `--noise` (σ non mesuré) ou avec `--sigma` imposé, `compare_runs` ne rend jamais ADOPT.
6. **Escalade** uniquement si ADOPT(provisoire) ou INCONCLUSIVE : `dev92`, puis **confirmation unique** sur le holdout scellé `pholdout_v4_60` (ou `holdout60` pour les suites Alpaca d'origine) : `--hypothesis H-… --confirm-holdout`, hypothèse présente dans le journal, arbre propre, un seul run par (hypothèse, suite, cible), accès journalisé. Puis `perturbation_probe.py --arch <tag> --with-originals` (aucun ECHO, écart d'overfit faible). `pholdout_v2*` / `pholdout_v3*` sont **contaminés** (réutilisés et utilisés pour la conception le 2026-10-21) : diagnostic seulement (`--diagnostic-contaminated`). `s808` est réservé au champion final (≈ 1 h à 24 h selon la cible), à titre descriptif.
7. **Fusion** : combiner seulement les briques ADOPTÉES dans une nouvelle config, re-mesurer (les gains ne s'additionnent pas toujours).
8. **Clôture** : `compare_runs.py --baseline … --noise … --candidate … --report output/YYYY-MM-DD_HHMM_<sujet>.md --decide H-…` écrit la décision et ses champs calculés dans le journal (réindexation incluse — règle AGENTS.md). Variante : `research_journal.py decide H-… --from-compare output/YYYY-MM-DD_HHMM_<sujet>.json`.

### Discipline du journal (revue critique du 2026-10-24 §3.4 / §5.5)

- Seules les décisions écrites par `compare_runs` font foi : `decide` exige `--from-compare <json>` ou `--manual-reason "…"` (tracé `manual=true`, signalé dans `list` / `show` / `stats`).
- ADOPT n'est accepté que si σ a été **mesuré** par runs A/A (`sigma_source = measured`), ou avec une raison manuelle explicite.
- Une décision antérieure erronée ne se réécrit pas : `research_journal.py requalify H-… --status … --reason "…" --evidence output/<rapport>.md` ajoute un enregistrement ; `list` / `show` utilisent la dernière décision ou requalification.
- Les enregistrements hérités hors schéma sont tolérés et signalés (`⚠ hors schéma`) ; ne pas en écrire de nouveaux à la main dans `journal.jsonl`.
- Tests : `.venv/bin/python -m unittest tests.test_harness_journal`.

## 2. Règles de budget

- Un seul processus lourd sur le GPU à la fois (vérifier `preflight`). Runs > 10 min en `nohup … > work/<run>.log 2>&1 &` ; suivre via `moa_bench.py status`, sans boucle d'attente active.
- Arrêter tôt : un candidat plus mauvais que la baseline sur `dev42` avec IC95 entièrement < 0 est rejeté, pas « re-testé sur 808 ».
- Chaque appel LLM supplémentaire doit se justifier : ~0,8 pt de composite par seconde de latence.
- Qwen3.8-27B (12 tok/s) : réservé au rôle de juge/agrégateur local ponctuel ; jamais sur `s808` pour du criblage.
- **Exécution par llama-server uniquement ; Ollama sert seulement à télécharger** (`ollama pull`), puis `brew services stop ollama` immédiatement, y compris en cas d'échec. Ne jamais le laisser tourner à vide. Détail et procédure d'ajout d'un modèle : règles 5 et 7 de `moa-bench-harness` §4. vLLM : alternative de serving à benchmarker (voir `todo.md`).

- **Prérequis système & `LLAMA_MODELS_MAX` (zéro fallback invisible)** : Exécuter systématiquement `preflight.py` avant tout lancement de batch ou run de nuit. Maintenir impérativement **≥ 30-50 Go de disque libre** pour que le swap dynamique macOS ne sature pas (risque de blocage I/O et watchdog reset). Il est tout à fait possible d'avoir `LLAMA_MODELS_MAX=8` si la mémoire unifiée et le disque le permettent (ex. plusieurs SLM cohabitant sans swap), mais la valeur réelle testée doit **TOUJOURS être claire et explicite** dans les paramètres d'expérience et tracée dans `meta.json` : **on ne cache jamais la valeur réelle, et il n'y a jamais de fallback invisible**.

## 3. Rapport de recherche — exigences minimales

- Chiffres issus exclusivement des runs du harnais (même suite, même signature de juge), IC95 et σ_noise affichés avec leur source (mesuré A/A / imposé / non mesuré), baseline mono-modèle incluse.
- Commencer par la « Synthèse (1 page) » et la liste « Ce qui n'est pas prouvé » produites par `compare_runs.py --report` ; tout tableau recopié dans un rapport rédigé à la main doit provenir du JSON écrit à côté du rapport (même nom, `.json`).
- Section « motifs d'échec » (au moins 3 items analysés, sur dev uniquement) et décision explicite par hypothèse (lien `H-…`).
- Aucune conclusion codée en dur ni affirmation matérielle non mesurée (« 0 swap », « 98 % bande passante »). Aucun superlatif (« drastique », « record », « Tier S »…) : `.venv/bin/python .agents/skills/moa-bench-harness/scripts/report_lint.py output/<rapport>.md --strict`.
- Ne citer aucun score obtenu sur une suite contaminée comme preuve d'adoption, ni un score listé « non probant » dans les audits du dépôt.
- Si un diagramme mermaid est ajouté au rapport, suivre la règle globale de génération d'images associée.
- **Nom de fichier obligatoire : `YYYY-MM-DD_HHMM_<sujet>.md`, et `YYYY-MM-DD_HHMM_<sujet>.json` pour les JSON de résultats** (date du jour en tête, puis `_`, puis un sujet court en snake_case ; ex. `output/2026-09-27_comparatif_etape1_ref3_vs_etape2_ref4_808.md`). Exemptés : internes de `output/moa_runs/<run_id>/`, traces, états/checkpoints (cf. AGENTS.md). `compare_runs.py --report` ajoute le préfixe s'il manque ; tout rapport rédigé à la main doit le respecter. Ne pas renommer les anciens fichiers ; si on renomme, mettre à jour toutes les références et vérifier qu'aucun lien n'est orphelin.
- Après écriture/modification d'un `.md` dans `output/`, `work/` ou racine : `.venv/bin/python build_rapport_index.py` et vérifier `_rapport_index.md` + `output/_rapport_index.md`.

## 4. Skills liés

| Besoin | Skill |
|---|---|
| Implémenter / modifier une topologie | `moa-architecture-builder` |
| Mesurer, comparer, rapporter | `moa-bench-harness` |
| Règles statistiques, JTMS/AGM, Cold/Warm, protocole P≠NP | `moa-test-protocol` |
| Fuites de réponses, biais d'évaluation, dev/holdout, sondes contrefactuelles (gates G1–G6) | `moa-scientific-rigor` |
| Validation ingénierie logicielle | `deepswe` |
| Formuler un nouveau tournoi Co-Scientist | `coscientist-research-architect` |
