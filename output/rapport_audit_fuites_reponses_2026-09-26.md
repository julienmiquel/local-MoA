# 🔬 Audit des fuites de réponses et biais d'évaluation — dépôt local-llm

**Date**: 2026-09-26

Audit du dépôt pour trouver deux choses : les fuites de réponses attendues dans les entrées du système testé, et les biais d'évaluation.

**Résultat principal :** les scores « champions » historiques ne sont pas probants.

**Constats au scanner statique** (`leak_scan`) :

| Périmètre | CRITICAL | HIGH |
|---|---|---|
| `local_llm_adk/` | 131 | 6 |
| scripts racine | — | 20 |
| `_version/v1/` | 16 | 14 |

**Cas les plus graves :**
- 77 fichiers du système testé acceptent la clé de réponse (`required_facts`). Dans 26 d'entre eux, les faits manquants sont réinjectés dans le prompt de raffinement.
- Les scripts DeepSWE et RSI construisent la « réponse » à partir du patch gold ou de la référence Alpaca.
- Les réponses canoniques ISS et géostationnaire étaient codées en dur.

**Suite donnée :**
- Nouveau skill `moa-scientific-rigor` : scanner, sonde contrefactuelle, partition dev/holdout.
- Harnais de mesure durci.

> Méthode : deux audits manuels en parallèle (architectures ; pipeline d'évaluation) + scanner AST automatique
> (`.agents/skills/moa-scientific-rigor/scripts/leak_scan.py`) confronté aux corpus suivants :
> - 8 canoniques et 3 triplets AGM ;
> - 808 AlpacaEval ;
> - 5 long-form ;
> - 137 DeepSWE ;
> - leurs réponses attendues.
>
> Résultats bruts : `output/leak_scan/scan_*.json`.

## 1. Synthèse par sévérité

| Sévérité | Classe | Où | Effet |
|---|---|---|---|
| **CRITIQUE** | F2 clé de réponse dans l'API du système testé | 77 fichiers ont `execute(..., required_facts=…)`. 26 réinjectent `missed_final` dans le prompt (familles `elastic/dag_voting/cot/frontier/master/nextgen/ultimate/titan`, `collective_agents/super_moa_engine.py`) | Le modèle reçoit les mots-clés que le scoreur va chercher. Les 51 autres fichiers s'en servent pour s'auto-scorer ou décider s'il faut raffiner (arrêt par oracle) |
| **CRITIQUE** | F3 gold dans l'entrée (runners) | `run_official_deepswe_moa_validation.py`, `run_p_vs_np_asymmetric_deepswe_rsi_top3_benchmark.py` (+ `run_sesa_omega_v6_*`), `run_autonomous_10_loops_rsi_agent.py` (+ `run_10x_*`, `run_unified_m100_*`, `local_autonomous_rsi_champion.py`) | Aucune architecture n'est réellement exécutée. La réponse est construite depuis `modified_entities`/`required_invariants`/`expected_tests` ou la `reference` Alpaca |
| **CRITIQUE** | F3 localisation gold dans le prompt | `benchmarks/deepswe_dataset.py` L325-331 (`Target Files`, `Target AST Symbols`) + `deepswe_evaluator.py` | Un simple écho du prompt vaut environ 50/100. De plus, 97 des 113 tâches v1.1 sont synthétiques, avec un pass-rate inventé |
| **CRITIQUE** | F1 réponse codée en dur | `run_hill_climbing_rsi.py` L450-490, `run_hill_climbing_omega_adk_v2.py` L149-167, `_version/v1/moa_engine/*`, `completeness_sentinel.py` L200 (faits Raft) | Les réponses ISS et géostationnaire sont imprimées quel que soit le calcul effectué |
| **CRITIQUE** | F8 scores fabriqués | `run_unified_m100_system3_v5_all_821_benchmark.py` L141-199, `run_sesa_omega_v6_validation_benchmark.py` L309-329 | Qualité = base + boosts constants, sans aucun appel de modèle |
| **ÉLEVÉE** | F9 juge | `gemini_judge.py` renvoyait 80 si la clé `score` manquait. Les scripts historiques moyennent les fallbacks à 80, avec des défauts à 90 ou 95 ailleurs | Les notes du juge sont gonflées et plus homogènes qu'elles ne devraient |
| **ÉLEVÉE** | F8 heuristique | `run_hill_climbing_rsi.py` L260-300 et `run_hill_climbing_benchmarks.py` : qualité Alpaca = f(nombre de mots) ; canoniques ≥ 95 si la chaîne de réponse est présente | Ce sont ces heuristiques qui ont désigné les « champions » |
| **ÉLEVÉE** | F7/F10 cache | `validate_3_champions_empty_shard.py` recopie le cache « cold » pour les prompts non interceptés. `run_hill_climbing_rsi.py` charge une baseline depuis un ancien JSON. `tri_tier_epistemic_shard.py` indexe ses clés sur les items du benchmark | Seuls les prompts pour lesquels l'architecture a été conçue sont réellement mesurés |
| **ÉLEVÉE** | F4 aiguillage sur l'item | `google_adk_supreme_moa.py` (`scientific_triggers` avec 9 expressions de l'énoncé ISS, `SYNTHESIS_KEYWORDS`), `cosci_12` (`NON_MONO_KEYWORDS`), nano-swarm (2 fichiers), `tri_tier_epistemic_shard.py` | Pipeline spécialisé sur les canoniques. Au passage, `"iss"` capte aussi « mission » et « issue » |
| **MOYENNE** | F5 prompt-squelette | Gabarits SYSTEM_ARCHITECTURE (cutover/rollback fencing), NON_MONOTONIC, POLICY, synthèse Kepler (supreme, cosci_12, cosci_13), en-tête fixe nano-swarm | Le vocabulaire attendu par le scoreur est garanti d'avance |
| **MOYENNE** | F8 auto-scores | `ArchitectureOutput` (100 par défaut), routeurs omni (90-94), bonus « +15 si 0.942/semaphore » dans environ 30 fichiers | Sans effet sur le harnais ; faux pour tout runner qui lit `res.score` |
| **MOYENNE** | F10 sélection | Même `strat50` à chaque itération ; `s408`/`s808` contiennent la suite de criblage ; best-of-N sans correction ; comparaison sur paires valides uniquement | Surapprentissage du protocole, biais de survivance |

## 2. Corrections appliquées le 2026-09-26

| Correction | Fichier(s) |
|---|---|
| Réponses ISS et géostationnaire retirées du système testé (calculateur, prompt, annexe, sondes, synthèse) | `google_adk_supreme_moa.py`, `top3_architectures.py` |
| Juge : `score` absent ou non numérique → `judge_fallback=True` (le score n'est plus un 80 silencieux) ; score borné 0-100 ; étiquette de référence paramétrable | `local_llm_adk/evaluators/gemini_judge.py` |
| Harnais — comparaison : intention de traiter (échec système = 0) ; signature de juge obligatoire ; correction de Holm ; blocage d'ADOPT si le taux d'échec du candidat dépasse celui de la baseline ; section « Intégrité » (scan automatique) | `compare_runs.py` |
| Harnais — suites et juge : partitions `dev*`/`holdout*` disjointes (hash figé), accès holdout tracé et soumis à `--hypothesis --confirm-holdout` ; mots-clés discriminants seulement ; référence Alpaca étiquetée « modèle ancien » ; signature `…__ref2` | `moa_lab.py`, `moa_bench.py` |
| Scan anti-fuite bloquant avant toute mesure d'architecture | `preflight.py --arch` |
| Nouveau skill : 6 portes, taxonomie F1-F10, scanner, sonde contrefactuelle, empreintes de réponses | `.agents/skills/moa-scientific-rigor/` |
| **F2** — canal `required_facts` retiré mécaniquement (codemod libcst) : paramètre supprimé des signatures (`**_legacy_kwargs` absorbe les anciens appels sans jamais les lire), `missed_final` → liste dérivée de l'énoncé seul (`prompt_checklist_from`, désactivée par défaut = comportement déjà mesuré par le harnais), argument retiré des appels execute-like internes et de 13 runners/tests | 77 fichiers du système testé + `architectures/prompt_checklist.py` |
| **F3** — `Target Files` / `Target AST Symbols` / fichier cible retirés de l'énoncé DeepSWE (restent métadonnées d'évaluation) ; cache régénéré (24 tâches) | `benchmarks/deepswe_dataset.py`, `data/official_deepswe_dataset.json` |
| **F4/F5** — routage et gabarits rendus génériques (formulations des canoniques retirées : « détail des calculs », « 10 000 km », « 16 heures », « suppose… », « updated belief », « flightless », « zero-downtime/dual-write/cdc », squelette de migration en 5 phases, unités ISS, en-tête « Phased Migration / Rollback Fencing ») | `google_adk_supreme_moa.py`, `cosci_12_…`, `cosci_13_…`, `google_adk_slm_nano_swarm_moa.py`, `topo_slm_nano_swarm_tri_tier_moa.py` |
| Bandeau « NON PROBANT » ajouté aux 20 rapports de la §3 (originaux conservés hors dépôt) | `output/rapport_*.md` (§3) |

**Vérification après remédiation :**
- `leak_scan` sur `local_llm_adk/` : **0 CRITICAL, 0 HIGH** (contre 131 et 6) ; 33 MEDIUM et 49 LOW restent (auto-scores, mots isolés).
- Test à sentinelle hors ligne : 83 classes d'architecture exécutées avec l'ancienne convention `required_facts=["ZZGOLDFACT42"]`, appels LLM et HTTP interceptés. Sur 264 appels, **0** contiennent la sentinelle, et aucune erreur de signature.
- Import des 90 modules d'architecture : OK. Les 7 alias du registre sans JSON de configuration et le `KeyError '"tool"'` de titan (gabarit de config non échappé) étaient déjà là avant la remédiation.

## 3. Rapports à considérer comme NON PROBANTS

Ces rapports ont été produits par du code fuité, fabriqué ou biaisé. Ne pas citer leurs chiffres, ni s'en servir comme baseline :

**DeepSWE :**
- `rapport_validation_architecture_moa_deepswe_officiel.md`
- `rapport_validation_p_vs_np_deepswe_rsi_top3_moa.md`
- `rapport_validation_sesa_omega_v6_all_958_prompts.md`

**RSI autonome :**
- `rapport_agent_autonome_10_loops_rsi_hillclimbing.md`
- `rapport_execution_10x_autonomous_10_loops_rsi.md`
- `rapport_benchmark_unifie_m100_system3_v5_tous_prompts_821.md`
- `rapport_benchmark_final_champion_m10_tous_prompts_821.md` et `benchmark_final_champion_m10_all_821_prompts.json` — *ajout du 2026-09-28* (constat R1 de [2026-09-28_complement_etat_art_conception_moa_archives_podcasts.md](2026-09-28_complement_etat_art_conception_moa_archives_podcasts.md)) : `run_final_champion_all_prompts_benchmark.py` importe des modules classés CRITIQUE ; dans `run_autonomous_10_loops_rsi_agent.py`, le texte évalué = préambule + référence Alpaca (L393-411), la qualité = max(heuristique, cache baseline), la cohérence long-form est codée en dur (80/75 contre 100) et une branche est déclenchée par `"iss"` / `"10000 km"` (L328-341).

**Hill climbing :**
- `rapport_hill_climbing_rsi_toposupreme.md`
- `rapport_hill_climbing_omega_adk_v2.md`
- `rapport_hill_climbing_synthese_408_prompts.md`
- `rapport_benchmark_supreme_combine_808_prompts.md`

**Recherche approfondie :**
- `rapport_recherche_approfondie_au_dela_baseline_omega_rsi_v2.md`
- `rapport_recherche_approfondie_coscientist_rsi_local.md` et ses versions `_v1_iter20` → `_v5_iter100`

**Validations :**
- `rapport_validation_3_champions_shard_vide.md`
- `rapport_benchmark_complet_system3_3loops_et_ranking_agents.md`

**Matrice globale :**
- `rapport_matrice_globale_comparative_toutes_architectures.md` : dictionnaire de scores codé en dur sur 6 canoniques.

## 4. Composants vérifiés sains

- `moa_lab.Target.run` : seul l'énoncé (plus les `arch_kwargs` explicites) atteint le système testé ; `reference` et `expected_keywords` ne lui parviennent jamais.
- Le prompt du juge ne contient ni nom d'architecture, ni identité de la baseline.
- `benchmarks/cross_task_runner.py` et `runner.py` : `execute(task.prompt)` uniquement.
- `configs/*.json`, `epistemic/`, `grounding/` : aucune réponse codée en dur.
- Aucun contenu en conserve pour les pingouins, Hobbes/Rousseau, MySQL→PG, le PGCD, Proxima ou SEC-409 dans `local_llm_adk/`.

## 5. Plan de remédiation — état au 2026-09-26

1. **F2** : ✅ fait (voir §2). Reste à faire : l'activation de `MOA_PROMPT_CHECKLIST` (checklist extraite de l'énoncé) est une hypothèse de mécanisme. Elle ne doit être adoptée qu'après une mesure sur `dev*`.
2. **F3 DeepSWE** : ✅ énoncé nettoyé. Restent : scorer la localisation sans la montrer, exécuter les vrais tests, écarter les tâches synthétiques, archiver les runners C1-C3 (`run_official_deepswe_moa_validation.py`, `run_p_vs_np_asymmetric_*`, `run_sesa_omega_v6_*`).
3. **F4/F5** : ✅ supreme, cosci_12, cosci_13, nano-swarm ×2. Reste : `tri_tier_epistemic_shard.py` (clés d'intention calquées sur les items).
4. **Bandeau « NON PROBANT »** : ✅ 20 rapports, + 1 le 2026-09-28 (`rapport_benchmark_final_champion_m10_tous_prompts_821.md`).
5. **Re-mesure** (hypothèse pré-enregistrée `H-20260926-01`) : ⏳ en file. `work/remesure_post_fuites_queue.py` attend que le GPU soit libre et évite la fenêtre du scheduler nocturne. Il enchaîne ensuite :
   - `dev42` ×2 pour le mono qwen2.5:3b, cosci_12 et ADK Supreme ;
   - `holdout60` ×1 ;
   - `perturbation_probe --with-originals`.

   Rapports attendus : `rapport_remesure_post_fuites_dev42.md` et `rapport_remesure_post_fuites_holdout60.md`. Les deux nano-swarm et cosci_13 sont exclus tant que `preflight` les bloque, à cause des modèles substitués (`qwen2.5-coder:1.5b` et `gemma3n` → qwen2.5_3b).

## 6. Limites de l'audit

- Le scanner est lexical/AST : les flux indirects (variable dérivée d'un champ gold) ne sont pas suivis. Les cas F3 DeepSWE viennent de la revue manuelle.
- Certains constats MEDIUM/LOW sont des faux positifs, par exemple des mots français rares dans le corpus majoritairement anglais.
- La sonde contrefactuelle n'a pas encore été exécutée sur GPU : un benchmark de 24 h occupe llama-server (port 18088).
