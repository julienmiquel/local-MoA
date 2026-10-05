# Taxonomie des fuites de réponses et biais d'évaluation — avec les cas réels du dépôt

Chaque classe : définition → cas trouvés dans local-llm (audit du 2026-09-26) → détection → remède.
Les numéros de ligne sont ceux du jour de l'audit ; relancer `leak_scan.py` pour l'état courant.

---

## F1 — Réponse codée en dur dans le système testé

**Définition** : la valeur finale, des valeurs intermédiaires ou un texte de réponse attendue figurent dans le code
qui produit la réponse (prompt, outil, annexe).

**Cas du dépôt**
- `google_adk_supreme_moa.py` / `top3_architectures.py` : démonstration ISS complète jusqu'à `30 589,61 s = 8 h 29 min 50 s`,
  calculateur « orbital » qui pré-résolvait ISS (+10 000 km, M/2) et géostationnaire (16 h, +25 %), sondes Pass 3 et Cosci02
  pré-écrites — **retirés le 2026-09-26**.
- Toujours présents (hors SUT principal) : `run_hill_climbing_rsi.py` L450-490 (`solve_kepler_iss`, `solve_geostationary` impriment
  `30589.61 s`, `509.83 min`, `34725 km`, `28347 km`) ; `run_hill_climbing_omega_adk_v2.py` L149-167 ; `_version/v1/moa_engine/*`.
- `collective_agents/completeness_sentinel.py` L200 : faits Raft par défaut (`electionTimeout`, `150ms`, `300ms`) ; L106 : `0.942` (Condorcet).

**Détection** : `leak_scan` R1 (empreintes numériques + `expected_keywords` absents de l'énoncé), R2 (copie de référence).
**Remède** : supprimer ; un outil de calcul doit extraire ses paramètres de l'énoncé. Ajouter l'empreinte dans
`answer_fingerprints.json` pour empêcher la réintroduction.

## F2 — Clé de réponse dans l'API du système testé

**Définition** : le SUT accepte en paramètre les faits attendus par le scoreur et s'en sert (raffinement, RAG, auto-score).

**Cas du dépôt** (le plus répandu) : `execute(prompt, required_facts=…)` puis
`missed_final = [f for f in required_facts if f not in final_text]` et
`prompt=f"...Intègre les éléments manquants: {missed_final}"` dans ~26 fichiers :
`elastic_moa_base.py`, `credibility_weighted_elastic_moa.py`, `dag_voting_*`, `cot_*`, `frontier_*`, `master_*`, `nextgen_*`,
`ultimate_*`, `titan_extreme_moa_engine.py` (« Intègre impérativement les faits requis »), `collective_agents/super_moa_engine.py`.
Actif dès qu'un runner passe `required_facts` (runners `run_*_benchmark.py` historiques, `hill_climbing_moa_optimizer.py`,
`models/ollama.py`).

**Détection** : R6c (paramètre), R6d (interpolation dans une chaîne), R6 (lecture d'un champ gold).
**Remède** : retirer le paramètre de l'API ; remplacer par une autocritique générique (« vérifie les contraintes de l'énoncé »),
comme le font déjà les moteurs déclaratifs (`missed_final="les contraintes et détails techniques clés"`).

## F3 — Données gold dans l'entrée (côté runner / dataset)

**Définition** : le script d'évaluation met dans le prompt des informations issues de la solution.

**Cas du dépôt**
- `benchmarks/deepswe_dataset.py` L325-331 : le prompt R2E contient `Target Files` et `Target AST Symbols` issus de
  `modified_entity_summaries` (localisation du patch gold) ; l'évaluateur (`deepswe_evaluator.py`) donne ensuite 50 pts pour les
  mentionner → l'écho du prompt vaut ~50/100. Tâches v1.1 : les invariants sont des jetons déjà présents dans le prompt.
- `run_official_deepswe_moa_validation.py` : les « architectures » ne sont jamais exécutées ; la « réponse » est un gabarit rempli
  avec `modified_entities`, `relevant_files`, `required_invariants`.
- `run_p_vs_np_asymmetric_deepswe_rsi_top3_benchmark.py` : patch candidat généré depuis les champs gold, réussite pré-décidée par rang.
- `run_autonomous_10_loops_rsi_agent.py` L380/L401 : réponse = `reference` Alpaca + mots-clés attendus.

**Détection** : R6b (champ gold interpolé / passé à une fonction de génération) ; les flux indirects exigent une revue.
**Remède** : le runner ne transmet que l'énoncé (`moa_lab.Target.run(instruction)` le garantit) ; la localisation se score contre
le gold sans le montrer ; exécuter les vrais tests.

## F4 — Aiguillage sur l'item (prompt-keyed branching)

**Définition** : le pipeline change selon la présence d'expressions propres à un item du benchmark.

**Cas du dépôt** : `google_adk_supreme_moa.py` `scientific_triggers` (« donnée qu'il te manque », « 10 000 km », « 16 heures »,
« tour de la terre », « détail des calculs ») et requête de recherche ISS codée (`if "iss" in p_lower`) ; `SYNTHESIS_KEYWORDS`
(« explique ta réponse en détail ») ; `cosci_12` `NON_MONO_KEYWORDS` (« updated belief », « suppose ») ; nano-swarm
(« zero-downtime », « dual-write », « database migration ») ; `tri_tier_epistemic_shard.extract_intent` (Alice/contractor/SSH,
Proxima Centauri b, Hobbes/Rousseau, Bretton Woods) ; `cosci_10`/`dseb_b` (`"gcd" in prompt`). La taxonomie de routage à
6 catégories reproduit exactement les catégories des 8 canoniques.

**Détection** : R4 (branche), R4b (liste), R4c (grappe ≥ 3 expressions d'un même item) — la spécificité est mesurée par la fréquence
de l'expression dans les 950+ énoncés du benchmark et sa rareté dans les réponses de référence.
**Remède** : routeur générique (ou classifieur) dont l'exactitude est mesurée sur `dev*` ; aucune expression recopiée d'un énoncé.

## F5 — Prompt-squelette (answer-shaped prompts)

**Définition** : un prompt système impose la structure ou le vocabulaire de la réponse attendue d'un item.

**Cas du dépôt** : gabarit SYSTEM_ARCHITECTURE imposant CDC / shadow reads / « Progressive Traffic Cutover » / « Rollback Fencing »
(garantit 3 des 6 mots-clés attendus de la migration MySQL→PG) ; gabarit NON_MONOTONIC = squelette de la réponse pingouins ;
gabarit POLICY = réponse télétravail ; synthèse « Kepler… résultat en secondes, minutes et heures/minutes/secondes » ;
en-tête fixe « Invariants, Verification & Rollback Fencing » (nano-swarm).

**Détection** : R1b (mot-clé attendu dans un littéral du SUT), revue.
**Remède** : prompts de rôle génériques ; tout gain dû à un gabarit doit être démontré sur `dev*`/`holdout*` (hors canoniques).

## F6 — Retouche post-hoc de la sortie

**Définition** : la sortie est modifiée après génération si elle ne contient pas un contenu attendu.

**Cas du dépôt** : annexe collée si « 30 589 » absent (retirée) ; `_version/v1` idem ; bonus « +15 si semaphore/0.942 ».
**Détection** : R7. **Remède** : interdit.

## F7 — Mémoire / cache contaminés (Warm)

**Définition** : la mémoire persistante est alimentée avec les items de test puis interrogée sur ces mêmes items.

**Cas du dépôt** : `run_official_deepswe_moa_validation.py` L236-265 (écrit puis relit la même clé, repli sur la réponse même en cas
d'échec) ; `tri_tier_epistemic_shard.py` (clés d'intention = items du benchmark) ; `validate_3_champions_empty_shard.py`
(recopie le cache « cold » pour tous les prompts non interceptés).
**Remède** : alimenter sur `dev*`, mesurer sur `holdout*`, rapporter Cold et Warm séparément.

## F8 — Scores fabriqués ou auto-déclarés

**Cas du dépôt** : `ArchitectureOutput` (score/completeness = 100 par défaut) ; constantes 90-94 dans les routeurs omni ;
`run_unified_m100_system3_v5_all_821_benchmark.py` (`cold_q = base_q10 + 1.18 + …`, sans appel de modèle) ;
`run_sesa_omega_v6_validation_benchmark.py` (base 97,32 codée + boosts) ; heuristique « qualité = 85 selon nombre de mots » de
`run_hill_climbing_rsi.py`/`run_hill_climbing_benchmarks.py` ; `benchmarks/evaluator.py` (récompense la longueur).
**Détection** : R5 (auto-score constant) ; revue des runners. **Remède** : seul le juge externe (harnais) fait foi.

## F9 — Biais de juge

**Cas du dépôt** : `GeminiJudge` renvoyait 80 si la clé `score` manquait (**corrigé** : marqué `judge_fallback=True`, score borné
0-100) et 80 sur exception (conservé pour compatibilité mais marqué) ; scripts historiques qui moyennent ces 80 ; défauts 90/95
ailleurs ; référence davinci-003 étiquetée « GOLD » (**le harnais l'étiquette désormais « référence d'un modèle ancien »**) ;
mots-clés attendus déjà présents dans l'énoncé (7/7 pour le rapport économique) transmis au juge (**filtrés**).
**Remède** : signature de juge obligatoire et identique, fallback exclu, référence étiquetée, mots-clés discriminants.

## F10 — Biais de sélection / surapprentissage du protocole

**Cas du dépôt** : même `strat50` (seed 42) à chaque itération ; suites de « confirmation » `s408/s808` qui contiennent la suite de
criblage ; best-of-N candidats sans correction ; comparaison sur « paires valides » uniquement (un candidat qui plante sur les
items durs paraît meilleur) ; baselines recopiées d'un ancien JSON.
**Remède (implémenté dans le harnais)** : partitions `dev*`/`holdout*` disjointes par hash figé, accès holdout tracé et soumis à
`--hypothesis` + `--confirm-holdout` ; correction de Holm ; intention de traiter ; baseline re-mesurée.
