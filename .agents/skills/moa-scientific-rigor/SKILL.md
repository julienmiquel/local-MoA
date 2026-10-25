---
name: moa-scientific-rigor
description: |
  Garde-fou de RIGUEUR SCIENTIFIQUE pour la recherche d'architectures MoA locales dans local-llm : détecte et
  empêche les fuites de réponses dans les entrées du système testé, le surapprentissage du benchmark, les biais
  de juge et de mesure. Fournit un scanner statique anti-fuite (AST), une sonde contrefactuelle (jumeaux aux
  données modifiées), une partition dev/holdout scellée et tracée, et les règles de conception/évaluation.

  Utiliser ce skill dès que l'utilisateur ou un agent :
    1. Crée, modifie ou revoit une architecture MoA, un routeur, un prompt système, un outil de grounding ou une mémoire.
    2. S'apprête à lancer / interpréter un benchmark, une ablation, un hill climbing, une boucle RSI, un Cold/Warm.
    3. Cite, compare ou publie un score (rapport, tableau de bord, « champion », matrice globale).
    4. Soupçonne un score trop beau, un gain sur les canoniques, un juge complaisant, une baseline copiée.
    5. Audite le dépôt ou un script à la recherche de fuites de réponses / de clés de réponse (required_facts, expected_*, gold).
  Complète moa-test-protocol (statistiques) et moa-bench-harness (mesure) ; appelé par moa-research-loop.
---

# 🔬 moa-scientific-rigor — Aucune réponse dans les entrées, aucun score sans preuve

> Le 2026-09-26, un audit du dépôt a trouvé que **la plupart des scores « champions » historiques étaient biaisés** :
> réponses canoniques codées en dur (ISS, géostationnaire), `required_facts` réinjectés dans le prompt de
> raffinement de 26 architectures, scripts DeepSWE/RSI qui construisent la « réponse » à partir du patch gold,
> heuristiques de score par mots-clés, baselines copiées d'un cache, mémoire WARM indexée sur les items de test,
> juge qui renvoyait 80 en silence. Détail : [rapport d'audit](../../../output/rapport_audit_fuites_reponses_2026-09-26.md)
> et [taxonomie des fuites](references/leakage_taxonomy.md).
>
> Principe directeur : **un résultat n'existe que s'il survit à un système qui ne connaît pas la réponse, mesuré
> sur des données sur lesquelles on n'a pas itéré, par un juge qui ne sait pas qui il juge.**

## 1. Les 6 portes obligatoires (dans l'ordre)

| # | Porte | Outil | Bloquant si |
|---|---|---|---|
| G1 | **Scan anti-fuite statique** du code testé | `scripts/leak_scan.py` (aussi lancé par `preflight.py --arch` et `compare_runs.py`) | ≥ 1 constat **CRITICAL** actif |
| G2 | **Isolation SUT / évaluateur** : le système ne reçoit QUE l'énoncé | revue + G1 (règles R6*) | toute clé de réponse dans l'API/les prompts du SUT |
| G3 | **Partition dev / holdout** : on itère sur `dev*`, on confirme UNE fois sur `holdout*` | suites `dev42/dev92/dev_all`, `holdout60/120/_all` (moa_lab) | décision tirée des canoniques ou d'une suite sur laquelle on a itéré |
| G4 | **Sonde contrefactuelle** (jumeaux aux données changées) | `scripts/perturbation_probe.py` | ≥ 1 **ECHO** (réponse/entité d'origine recrachée) |
| G5 | **Mesure honnête** : même juge, intention de traiter, σ mesuré, Holm, baseline re-mesurée | `moa_bench.py` + `compare_runs.py` (défauts durcis) | juge différent, baseline copiée, fallback compté |
| G6 | **Pré-enregistrement & traçabilité** : hypothèse + prédiction + critère AVANT le run ; tous les essais déclarés | `research_journal.py add`, `output/research/holdout_access.jsonl` | rapport sans hypothèse, essais ratés passés sous silence |

### Commandes

```bash
PY=.venv/bin/python; R=.agents/skills/moa-scientific-rigor/scripts; H=.agents/skills/moa-bench-harness/scripts

# G1 — scan (défaut : local_llm_adk ; --arch résout le module via registry ; --paths pour fichiers/dossiers)
$PY $R/leak_scan.py --min-severity HIGH
$PY $R/leak_scan.py --arch <tag> --fail-on HIGH
# depuis le 2026-09-28 : --arch scanne aussi la config JSON de l'architecture ; les configs
# local_llm_adk/architectures/configs/*.json sont incluses dans le scan par défaut (prompts, gabarits, listes
# de déclencheurs : R1/R1b/R2/R3/R4b/R4c + R5 score constant + R6 clé gold ; suppression : clé racine
# "_leak_scan_ok": {"<chemin JSON>": "<justification>"})
$PY $R/leak_scan.py --paths run_mon_script.py local_llm_adk/architectures/ma_topo.py --json output/leak_scan/YYYY-MM-DD_HHMM_x.json
# depuis le 2026-10-25 : --arch = module + fermeture transitive STATIQUE de ses imports locaux local_llm_adk.*
# (imports de tête, paresseux, relatifs ; pas les __init__.py) + config JSON + registres d'outils ToolForge
# référencés par la config (clés *registry / *registry_path) ; règle R8 (entités d'énoncés dans les prompts)
$PY $R/leak_scan.py --registry output/tool_registry/<registre>.json --min-severity HIGH   # registre d'outils seul
$PY $R/leak_scan.py --paths /tmp/snap/local_llm_adk/architectures/x.py --with-imports      # instantané `git show` extrait
$PY $H/preflight.py --arch <tag>                      # inclut G1 (CRITICAL → bloquant) ; périmètre module + config
                                                      # (+ registres référencés), SANS la fermeture des imports :
                                                      # lancer aussi leak_scan.py --arch <tag> pour le périmètre complet

# G3 — itérer sur dev, confirmer sur holdout (tracé, exige hypothèse + drapeau explicite)
$PY $H/moa_bench.py run --arch <tag> --suite dev42 --hypothesis H-xxx
$PY $H/moa_bench.py run --arch <tag> --suite holdout60 --hypothesis H-xxx --confirm-holdout

# G4 — sonde contrefactuelle (pas de juge LLM, contrôles déterministes)
$PY $R/perturbation_probe.py --list
$PY $R/perturbation_probe.py --arch <tag> --with-originals            # ~16 générations
$PY $R/perturbation_probe.py --model qwen2.5:3b --families iss,geo    # référence mono-modèle

# G5 — comparaison (ITT + Holm + contrôle de juge + section Intégrité automatiques)
$PY $H/compare_runs.py --baseline RUN_BASE --noise RUN_BASE2 --candidate RUN_A --candidate RUN_B --report output/YYYY-MM-DD_HHMM_<x>.md
```

## 2. Taxonomie des fuites et biais (résumé — détail et exemples du dépôt : [leakage_taxonomy.md](references/leakage_taxonomy.md))

| Classe | Symptôme | Détection | Remède |
|---|---|---|---|
| **F1 Réponse codée en dur** | valeurs/texte de la réponse attendue dans le code du SUT (ex. `30 589,61 s`) | R1, R2 | supprimer ; calculer à partir des paramètres extraits de l'énoncé |
| **F2 Clé de réponse dans l'API** | `execute(prompt, required_facts=…)`, `missed_final` réinjecté dans le prompt | R6c, R6d | retirer le paramètre ; autocritique qui ne lit pas la clé |
| **F3 Gold dans l'entrée** (côté runner) | `reference`, `gold_patch`, `modified_entities`, `expected_tests` interpolés dans le prompt | R6b + revue du flux | le runner ne passe que `instruction` (moa_lab.Target le garantit) |
| **F4 Aiguillage sur l'item** | `if "10 000 km" in p_low`, listes de routage copiées des énoncés | R4, R4b, R4c | routeur générique validé sur `dev*`, jamais sur les canoniques |
| **F5 Prompt-squelette** | le prompt système impose le plan/vocabulaire de la réponse attendue (« Rollback Fencing », « cutover ») | R1b, revue | prompts de rôle génériques, validés hors benchmark |
| **F6 Retouche post-hoc** | `if "<attendu>" not in final_text: final_text += …` | R7 | aucune modification de sortie conditionnée au contenu attendu |
| **F7 Mémoire contaminée** | shard/cache WARM rempli avec les items de test, clés d'intention = items du benchmark | R4c + revue | remplir la mémoire sur une partition disjointe, mesurer WARM sur holdout |
| **F8 Score fabriqué** | `score=100.0` auto-déclaré, bonus « +15 si 0.942 », qualité = f(longueur), boosts constants | R5 + revue | ignorer tout score interne ; seul le juge externe compte |
| **F9 Biais de juge** | fallback 80 silencieux, référence davinci étiquetée « GOLD », juge ≠ entre runs, mots-clés présents dans l'énoncé | harnais durci | signature obligatoire, fallback exclu, référence étiquetée « baseline », mots-clés discriminants seulement |
| **F10 Biais de sélection** | itérer et conclure sur la même suite, best-of-N sans correction, exclusion des échecs, baseline copiée | harnais (dev/holdout, Holm, ITT) | pré-enregistrer, confirmer sur holdout, Holm, ITT, baseline re-mesurée |
| **F11 Indice dicté par des items évalués** | prompt de synthèse d'outil / gabarit / spécification qui nomme les entités ou le format d'items évalués (`christmas->(12,25)`, « grille Sudoku 9x9 en Markdown »), outils de registre écrits à partir d'items évalués | R8 (+ registres scannés), revue | spécification au niveau de la capacité ; registre construit sur la partition forge avec provenance ; outils sans provenance en quarantaine |

## 3. Règles de conception d'une architecture (SUT)

1. **Signature unique** : `execute(prompt: str, **options_de_mécanisme)`. Aucune option ne porte d'information sur la réponse attendue (`required_facts`, `expected_*`, `reference`, `gold*`, `task_id` d'un item connu).
2. **Aucun contenu dérivé du benchmark** dans le code : ni valeur, ni phrase d'énoncé, ni plan de réponse, ni exemple few-shot tiré d'un item évalué. Few-shot autorisé uniquement à partir de données hors évaluation, documentées.
3. **Routage générique** : catégories définies a priori ; mots-clés génériques ou classifieur ; exactitude du routeur mesurée sur `dev*` (jamais « réglée » en lisant les canoniques).
4. **Outils génériques** : un outil reçoit des paramètres **extraits de l'énoncé** (par le modèle ou un parseur), jamais des paramètres codés pour un problème connu. Les constantes publiques (G, M_Terre, R_Terre…) sont légitimes (cf. `not_answers` dans `resources/answer_fingerprints.json`).
5. **Pas de retouche conditionnelle** de la sortie (ajout de sections, de mots, d'annexes) selon la présence de mots/valeurs attendus.
6. **Pas d'auto-score** : ne pas renvoyer de `score`/`completeness` constants ; s'ils existent pour compatibilité, ils valent `None` et ne sont jamais lus par un runner.
7. **Échec visible** : un repli backend doit être marqué (`backend_fallback=True`), jamais déguisé en réponse.
8. **Mémoire / WARM** : alimentée uniquement par une partition disjointe (`dev*`) ; la mesure WARM se fait sur `holdout*` ; le protocole Cold/Warm doit l'indiquer.
9. **Outils synthétisés (ToolForge)** : spécification au niveau de la CAPACITÉ (aucune entité, aucun gabarit de sortie, aucune dimension de données ni liste de défauts observés sur un item évalué ; `prompt_version_sha256` enregistré). Le registre n'est rempli que par `python -m local_llm_adk.architectures.toolforge_registry forge --registry <r> --source-run <run> [--limit N] [--dry-run]` sur la partition forge (`data/forge_partition_ids.json` = `dev_all` \ (`dev42` ∪ `dev92` ∪ calibration U-Space)). Chaque outil porte sa provenance (`trigger_item_id, trigger_prompt_sha1, partition, source_run, code_sha256, prompt_version_sha256, created_at`) ; la recherche ignore les outils en quarantaine, sans provenance, hors partition `forge` ou dont le code ne correspond plus à `code_sha256`. Pendant une évaluation, un outil synthétisé n'est jamais inscrit (`toolforge_persist: false`) : il sert à l'item courant et son `code_sha256` va dans `metadata["toolforge"]`. Ablations `disable_c1/c2/c3/ast` dans les deux flux ; chaque intervention (C1, C2, C3, AST, G1, G2) est tracée dans `output/traces/toolforge/interventions.jsonl`.

## 4. Règles d'évaluation

- **Juge** : Gemini externe, température 0, signature (`gemini__<modèle>__t0__ref2`) identique pour tous les runs comparés — `compare_runs.py` refuse sinon. Le juge ne voit jamais le nom de l'architecture. Un fallback du juge n'est **jamais** une note (exclu, ou re-jugé via `moa_bench.py judge --retry-fallbacks`).
- **Référence** : la sortie Alpaca (text-davinci-003) est présentée comme « référence d'un modèle ancien, possiblement fausse » ; pour les canoniques, seuls les faits **absents de l'énoncé** sont transmis au juge.
- **Mots-clés** : `keyword_recall` (mot entier, faits discriminants) est un indicateur, **jamais** un critère de décision ; `--judge keywords` interdit pour décider.
- **Intention de traiter** : un échec du système (erreur, repli, vide) = 0 dans la comparaison appariée (défaut de `compare_runs.py`) ; `--valid-only` doit être déclaré.
- **Bruit & multiplicité** : σ_noise mesuré (≥ 2 runs A/A de la baseline, `--noise` répétable ; extrapolé en 1/√n + biais) ; Holm dès 2 candidats ; ADOPT exige Δ > σ, IC95 > 0, p_Holm < 0,05, taux d'échec candidat ≤ baseline + 5 pts.
- **Baseline** : re-mesurée dans la même session (même serveur, même juge) ; jamais recopiée d'un JSON/rapport antérieur.
- **Auto-préférence** : si le système testé est de la famille Gemini/Gemma, le signaler et contre-juger avec un autre juge sur un échantillon.

## 5. Checklist de revue (à coller dans le rapport / la PR)

```
[ ] G1 leak_scan : CRITICAL=0 ; chaque HIGH corrigé ou justifié par `# leak-scan: ok <raison>` relu par un humain
[ ] G2 le SUT ne reçoit que l'énoncé (aucun required_facts / expected_* / reference / gold dans l'API ni les prompts)
[ ] G3 itérations sur dev* uniquement ; holdout consulté N fois (holdout_access.jsonl) ; canoniques = régression seulement
[ ] G4 perturbation_probe : ECHO=0 ; écart original→jumeaux < 50 pts par famille
[ ] G5 même signature de juge ; fallbacks exclus ; ITT ; σ_noise mesuré ; Holm si ≥ 2 candidats ; baseline re-mesurée
[ ] G6 hypothèse pré-enregistrée (journal) avec prédiction chiffrée ; tous les essais (y compris REJECT) déclarés
[ ] Aucun chiffre historique cité sans vérifier sa section « contaminé » dans le rapport d'audit
[ ] Rapport `YYYY-MM-DD_HHMM_<sujet>.md` et JSON de résultats `YYYY-MM-DD_HHMM_<sujet>.json` (date en tête), `**Date**: YYYY-MM-DD HH:MM` dans l'en-tête, réindexé
```

## 6. Interpréter les constats du scanner

- **CRITICAL** (R1 valeur attendue dans le SUT, R2 copie de référence, R6/R6c/R6d clé de réponse) : fuite avérée → corriger avant toute mesure ; tous les scores antérieurs de ce code sont non probants.
- **HIGH** (R4 branche sur une expression d'un item, R4c liste réglée sur un item, R3 copie de prompt, R6b gold → entrée hors SUT, R1 dans une fonction de génération d'un script d'éval) : biais probable → corriger ou justifier.
- **MEDIUM/LOW** (mot-clé attendu dans un prompt système, mot rare d'un énoncé dans une liste, auto-score constant) : dette de rigueur ; à traiter lors de la prochaine modification du fichier.
- **R8 BENCH_NGRAM_IN_PROMPT** (entité nommée d'énoncés du benchmark dans un prompt, un gabarit, une spécification ou le code/les champs d'un outil de registre ; entité = capitalisée en milieu de phrase dans ≤ 4 items source, plus souvent capitalisée qu'en minuscules, rare dans les références des autres items) : **HIGH** = grappe d'indices (≥ 3 entités dans la même unité, ou ≥ 2 du même item) → réécrire au niveau de la capacité ; MEDIUM = entité de ≥ 2 mots ou 2 entités ; LOW = un nom propre isolé (un LOW sur « Markdown » est bénin). Les constats sur un outil en quarantaine portent la mention QUARANTAINE. **Angles morts** : les gabarits de sortie et heuristiques structurelles faits de vocabulaire générique (« It is {delta} days (from …) », grille 9x9 / `count('|') == 10`, liste de défauts AST « unclosed docstring ») ne contiennent aucune entité et ne sont PAS détectés → revue humaine.
- Suppression : `# leak-scan: ok <justification ≥ 10 caractères>` sur la ligne (ou la précédente). Elle reste visible avec `--show-suppressed` et doit être relue.
- **Limites** : analyse lexicale/AST — les flux indirects (variable dérivée d'un champ gold puis interpolée ailleurs, ex. `deepswe_dataset.py` qui met les symboles gold dans le prompt) ne sont pas suivis ; la sonde couvre 8 familles (ISS, géostationnaire, code, logique, politique, migration, philosophie, AGM). Le scanner ne remplace pas la revue ; il la rend systématique.

## 7. Étendre le dispositif quand on ajoute un item de benchmark

1. Ajouter l'item dans sa source (suite, dataset) — il est automatiquement indexé par `leak_scan` (énoncés, références, `expected_keywords` absents de l'énoncé).
2. Si la réponse est déterministe, ajouter ses valeurs dérivées (intermédiaires et finales) dans `resources/answer_fingerprints.json`.
3. Ajouter au moins un jumeau contrefactuel dans `perturbation_probe.py` (`VARIANTS`) avec vérité recalculée et motifs d'écho.
4. Décider s'il est « brûlé » (le code a été réglé dessus) : si oui, régression uniquement, jamais preuve de gain.

## 8. Statut du dépôt au 2026-09-26 (à relire avant de citer un chiffre)

- **Non probants** (rapports issus de code fuité/fabriqué) : DeepSWE officiel/P≠NP/SESA v6, RSI autonome 10 loops, unifié M100 v5 821, hill climbing RSI TopoSupreme, validation 3 champions « shard vide », system3 3 loops, omega ADK v2, séries « recherche approfondie coscientist rsi local v1…v5 », supreme combine 808 — liste et raisons dans le rapport d'audit.
- **Corrigé le 26/09/2026** : `required_facts` retiré des 77 fichiers du système testé (remplacé par `prompt_checklist_from(prompt)`, désactivé par défaut, `MOA_PROMPT_CHECKLIST=1`) → `leak_scan --paths local_llm_adk` : 0 CRITICAL / 0 HIGH ; test sentinelle 83 classes / 264 appels LLM sans fuite. Prompt DeepSWE purgé des fichiers/symboles cibles (F3). Mots-clés de routage et gabarits de supreme / cosci_12 / cosci_13 / nano-swarm rendus génériques (F4/F5).
- **Restant** : clés d'intention de `tri_tier_epistemic_shard.py` ; runners DeepSWE (archivage, exécution réelle des tests) ; `update_matrix_report.py` peut régénérer la matrice sans son bandeau NON PROBANT.
- **Re-mesure** : hypothèse `H-20260926-01` (mono qwen2.5:3b, cosci_12, supreme) en file (`work/remesure_post_fuites_queue.py`) : dev42 ×2 → holdout60 → sonde contrefactuelle. Nano-swarm et cosci_13 non mesurables tant que preflight signale une substitution de modèle (qwen2.5-coder:1.5b non mappé, gemma3n → qwen2.5_3b).
- **Seule voie de mesure valide** : `moa-bench-harness` (durci ce jour : ITT, Holm, contrôle de juge, dev/holdout, section Intégrité).
- **2026-10-24/25 — ToolForge assaini** (revue critique `output/2026-10-24_1421_revue_critique_resultats_21_24_oct.md` §3.1, §3.3) : prompts de synthèse au niveau de la capacité, solveur 9x9 et gabarits supprimés, `realtime_refusal` remplacé par la négation d'accès générique, ancien registre `2026-10-21_1408_…` laissé intact et ses 3 outils copiés en quarantaine (`2026-10-24_1514_…_quarantine.json`), registre forge vide `2026-10-24_1506_forge_tools_registry.json` (forge du 2026-10-24 16:33 sur `n7_monogemma4_e2_devall` : 0 lacune détectée → 0 outil). `leak_scan` sur l'instantané git `audit-snapshot-2026-10-24` : R8 HIGH sur `_build_tool_synthesis_prompt` (christmas, halloween, new year, valentine, sudoku, markdown) et sur l'outil `temporal_math_env_001`, MEDIUM sur `combinatorial_grid_constraint_solver` (l'ancien scanner : 0 constat) ; code assaini : 0 CRITICAL / 0 HIGH pour `topo_uspace_toolforge_hybrid`, `topo_adk_uspace_toolforge_hybrid(_v2)`, `topo_uspace_combinatorial_hybrid`. Les scores ToolForge antérieurs relèvent de la revue critique (re-mesure nécessaire).

## Liens

- Point d'entrée recherche : [moa-research-loop](../moa-research-loop/SKILL.md) · mesure : [moa-bench-harness](../moa-bench-harness/SKILL.md) · statistiques : [moa-test-protocol](../moa-test-protocol/SKILL.md) · implémentation : [moa-architecture-builder](../moa-architecture-builder/SKILL.md)
- Scripts : [leak_scan.py](scripts/leak_scan.py) · [perturbation_probe.py](scripts/perturbation_probe.py) · empreintes : [answer_fingerprints.json](resources/answer_fingerprints.json)
