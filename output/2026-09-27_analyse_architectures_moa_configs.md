# Analyse des 162 configurations d'architectures MoA (`local_llm_adk/architectures/configs`)

**Date**: 2026-09-27
**Mis à jour**: 2026-09-28 (erratum sur le routage des modèles ; recommandations 1, 4 et 5 réalisées)

> **Objet** : inventaire critique de toutes les configurations JSON d'architectures Mixture-of-Agents du dépôt. Pour chacune : ce qui s'exécute réellement (classe, modèles effectivement servis, étapes prises en compte), sa conformité aux règles anti-fuite et son statut de mesure.
> **Méthode** : instanciation réelle de chaque tag via `registry.get_architecture()` (162/162 sans erreur), résolution des noms de modèles via `MODEL_ID_MAP` (`local_llm_adk/inference/llama_server_manager.py`), lecture du moteur déclaratif, `leak_scan` sur les 57 modules Python, empreintes structurelles des configs (couches normalisées sans le nom de l'architecture), recoupement avec les runs du harnais (`output/moa_runs/*/meta.json`). Analyse statique, sans aucun appel LLM.
> **À lire avec** : [2026-09-27_baseline_architecture_moa_tests_propres.md](2026-09-27_baseline_architecture_moa_tests_propres.md), [rapport_audit_fuites_reponses_2026-09-26.md](rapport_audit_fuites_reponses_2026-09-26.md).

> [!WARNING]
> **Erratum du 2026-09-28 — routage réel des modèles.** La version du 27/09 supposait que tout modèle absent des GGUF était servi par qwen2.5:3b via `MODEL_ID_MAP`. C'est inexact. [`query_local_ollama`](../local_llm_adk/architectures/base_architecture.py) envoie **d'abord** tout modèle non-27B au démon **Ollama** (port 11434) sous son nom brut. Il ne passe à llama-server qu'en cas d'échec. Conséquences :
> - **`gemma3n:latest` est réellement exécuté en gemma3n** (installé dans Ollama, 7,5 GB) dès que le démon tourne. Il ne l'est en qwen2.5:3b que si Ollama est arrêté. Les 114 configs « gemma3n → 3B » de ce rapport (catégorie C, annexe) ont donc bien un agrégateur gemma3n E4B, et non 3B.
> - **Les noms absents d'Ollama** (phi4, mistral-small, qwq…) obtiennent un 404, puis passent par la résolution heuristique de llama-server. Le repli n'est **pas toujours 3B** : deepseek-r1:7b/8b/14b → r1-1,5B ; llama3.1:8b → llama3.2-1B ; qwen2.5-coder:7b/14b → qwen2.5-0,5B ; les autres → qwen2.5:3b. **30 configs** référencent au moins un de ces modèles indisponibles.
> - **Mesures de référence** : ref2 (mono 3B), ref4 et le fast-path 3B de ref3 ont été **servis par Ollama** ; seuls les appels 27B de ref3 sont passés par llama-server. On le voit à `llm_calls = 0` dans leurs `responses.jsonl` : le méteur ne comptait que llama-server. Les comparaisons de qualité restent valides (mêmes modèles, même juge). Les comparaisons de latence entre un chemin Ollama et un chemin llama-server mélangent en revanche deux backends.
> - **Corrections apportées le 2026-09-28** (§4.2) :
>   - chaque réponse porte désormais `backend` et `model_resolution` ;
>   - le harnais est strict par défaut (modèle indisponible ou couche ignorée → erreur) ;
>   - `preflight --arch` affiche la disponibilité Ollama et les couches réellement exécutées ;
>   - le méteur compte aussi les appels Ollama ;
>   - `leak_scan` couvre les configs JSON.

---

## 0. Résumé exécutif

1. **Sur 162 architectures déclarées, beaucoup moins s'exécutent réellement comme leur nom le dit** :
   - **140/162** référencent au moins un modèle absent des GGUF :
     - `gemma3n:latest` (114 configs) : *erratum 28/09* — servi réellement en gemma3n par Ollama quand le démon tourne, en qwen2.5:3b sinon ;
     - des noms non mappés (phi4, qwq:32b, mistral-small, codestral, grok-1-distill, falcon3…), présents dans **30 configs** et installés nulle part, sont **substitués silencieusement** : qwen2.5:3b par défaut, r1-1,5B / llama3.2-1B / qwen2.5-0,5B par heuristique.
   - Seules 11 configs utilisent uniquement des modèles réellement présents.
2. **Ce qui tourne effectivement** se répartit en 4 catégories :

   | Catégorie effective | n | Réalité à l'exécution |
   |---|---|---|
   | **A — mono 3B déguisé** | 18 | Moteur déclaratif ; aucune couche reconnue → **1 seul appel qwen2.5:3b** avec le gabarit par défaut « Synthèse certifiée définitive » |
   | **B — pipeline 3B homogène** | 31 | Tous les rôles résolus en qwen2.5:3b : les 20 `new_*` « Phi / QwQ / Mistral / Falcon / Grok », les 2 `titan_*`, `supreme_omega_m100` (ref4)… |
   | **C — essaim SLM + agrégateur 3B** | 109 | Proposeurs 0,5B / 1B / 1,7B / r1-1,5B + synthèse et raffinement « gemma3n » (*erratum 28/09* : gemma3n réel via Ollama si le démon tourne, sinon 3B) |
   | **D — avec un modèle fort** | 4 | `google_adk_supreme_qwen38_moa` (27B, ref3) ; `scaled_01/03/04` (qwen2.5:7b réel + noms 8–9B substitués) |

3. **Duplication** :
   - **25 configs `adv_*` sont strictement identiques** une fois le nom retiré : mêmes couches, mêmes modèles, mêmes prompts. « MCTS », « Nash », « Pareto knapsack », « diffusion débruitante »… ne sont que des étiquettes.
   - Les 10 `cosci2_*` (« sheaf Laplacian », « saga lattice »…) ont une config de pure métadonnée. Leur code exécute 3–4 appels séquentiels génériques (brouillon 0,5B → raffinement r1-1,5B → synthèse 3B), sans aucun calcul de faisceau ni de saga.
4. **Le RAG déclaré est inerte dans le harnais.** 110 configs déclarent un `retriever_type`, mais le harnais n'appelle que `execute(prompt)` et ne fournit aucun retriever : le contexte est vide.
5. **Coût de latence structurel** :
   - médiane de **5 nœuds LLM par config** ;
   - exécution séquentielle (`llama-server -np 1`) et boucle de complétude systématique ;
   - soit ≥ 15–30 s par item pour des petits modèles, alors que chaque seconde coûte 0,8 point de composite.
6. **Intégrité** :
   - `leak_scan` : **0 CRITICAL / 0 HIGH** sur les 57 modules après la remédiation du 26/09 ;
   - MEDIUM résiduels : `google_adk_supreme_moa.py` (12), `cosci_10` (1), `dseb_b` (1) ;
   - dans les JSON, aucun mot-clé des prompts canoniques ni champ de clé de réponse ;
   - résidu de vocabulaire F5 : « invariant » dans 63 configs (LOW).
7. **Mesure** : **seules 2 des 162 architectures ont une mesure propre**, et toutes deux sont **rejetées** face au mono qwen2.5:3b :
   - ref3 : ΔQ +7,7 mais composite −18,4 ;
   - ref4, pipeline 3B homogène : ΔQ −10,1 ;
   - une 3ᵉ (`dynamic_persona`) est en file.

   Tous les autres scores historiques de ces architectures sont non probants (audit du 26/09).

> [!IMPORTANT]
> **Conséquence pour la recherche.** Le catalogue n'est pas un espace de 162 hypothèses mais d'environ **8 motifs distincts** (§4), dont la plupart se ramènent à « plusieurs appels séquentiels de petits modèles + une synthèse qwen2.5:3b ». Le seul pipeline de ce type mesuré proprement, ref4 (3B homogène), fait **−10 points de qualité** sous le mono 3B. C'est cohérent avec la littérature Self-MoA : l'agrégation par un modèle qui n'est pas plus fort que les proposeurs dilue la qualité.

---

## 1. Inventaire par famille

| Famille | n | Moteur | Catégories effectives | Motif réel |
|---|---|---|---|---|
| `adv` | 33 | Déclaratif 33 | A:2, C:31 | 25 clones exacts : fast-path 0,5B → 3 proposeurs (0,5B / 1,7B / r1-1,5B) → pondération de crédibilité → unificateur → synthèse 3B → complétude 3B |
| `new` | 20 | Déclaratif 20 (sous-classes vides) | B:20 | Noms de modèles 7–32B tous non mappés → 3–5 appels **qwen2.5:3b** |
| `base (1–10)` | 14 | Classes dédiées | B:3, C:11 | Topologies historiques : MoA élastique, DAG voting, Nitzan-Paroush, Self-MoA, mono Gemma (= mono 3B) |
| `cosci` | 13 | Classes dédiées | B:2, C:11 | Essaims 0,5B / 1,7B / r1 + synthèse 3B ; `cosci_11/12` : routeur par catégories ; `cosci_02` : sonde d'exécution |
| `cosci2` | 10 | Classes dédiées (1 fichier) | C:10 | Config = métadonnées de tournoi (Elo, patterns) ; code : 3–4 appels séquentiels génériques |
| `hyb` | 9 | Déclaratif | **A:7**, C:2 | 7/9 : couches non reconnues → 1 appel 3B |
| `google` | 6 | Déclaratif 3, classes 3 | B:1, C:4, D:1 | `google_adk_01–03` = clones de `forge` / `langchain` ; `slm_nano_swarm` ; `supreme` (3B) ; `supreme_qwen38` (27B, **ref3**) |
| `logprob` | 6 | Déclaratif | C:6 | Pondération log-odds via `accuracy_prior` constants (pas de vrais logprobs) |
| `omni` | 5 | Déclaratif | **A:5** | Routeurs « omni » : aucune couche reconnue → 1 appel 3B |
| `cot`, `frontier`, `master`, `nextgen`, `ultimate` | 19 | Classes dédiées | C:19 | Variantes CoT, spéculatif, routeur d'entropie, Nitzan-Paroush, boucles de complétude |
| `scaled` | 4 | Déclaratif | B:1, D:3 | Noms 7–9B ; seul `qwen2.5:7b` existe, les autres → 3B |
| `thinking` | 4 | Déclaratif | C:4 | r1-1,5B en proposeur / prouveur |
| `code` | 3 | Déclaratif | **A:3** | Couches « AST / contrats / TDD » non reconnues → 1 appel 3B, **aucune vérification exécutée** |
| `forge`, `langchain` | 6 | Déclaratif | C:6 | Trois motifs (speculative CoT, zero co-failure, spec-router) dupliqués sous 3 noms « framework » |
| `dseb` | 2 | Classes dédiées | C:2 | Matrice rapide / auditeur profond |
| `titan` | 2 | Moteur Titan | B:2 | 7 noms 3,8–32B → tout en 3B |
| `slm`, `hbg`, `grandmaster` | 3 | Divers | C:3 | Essaim nano tri-tier ; arbre dialectique ; grand hybride déclaratif |
| `supreme` | 1 | Classe dédiée | B:1 | System-3 M100 v5, tout en qwen2.5:3b (**ref4**) |
| `long` | 1 | Déclaratif | **A:1** | Pipeline long-form non reconnu → 1 appel 3B |
| `dynamic` | 1 | Classe dédiée | B:1 (voulu) | Personas dynamiques `H-20260927-01` (en file) |

Le détail des 162 configs est en annexe.

---

## 2. Constats structurels

### 2.1 Substitutions silencieuses de modèles

Les GGUF réellement présents dans `models/gguf/` sont : qwen2.5 0,5B / 3B / 7B, qwen2.5-coder 1,5B, llama3.2 1B, smollm2 1,7B, deepseek-r1 1,5B, qwen3.6-35B-A3B et qwen3.8-27B.

`MODEL_ID_MAP` associe `gemma3n`, `gemma3n:latest` et `gemma` à **qwen2.5_3b**, et **tout nom absent de la table retombe aussi sur qwen2.5_3b**.

> [!WARNING]
> *Erratum 28/09* : cette table ne s'applique que **côté llama-server**. En backend auto, Ollama est interrogé d'abord : `gemma3n:latest` y est installé et tourne réellement. Pour les noms installés nulle part, le repli llama-server est heuristique (r1-14b → r1-1,5B, llama3.1:8b → llama3.2-1B, qwen2.5-coder:7b → 0,5B, sinon 3B). La colonne « Servi par » ci-dessous décrit donc le cas « Ollama arrêté ».

| Nom déclaré | Configs | Servi par |
|---|---|---|
| `gemma3n:latest` | 114 | qwen2.5:3b (mappé explicitement) |
| `phi4:14b` / `phi3.5:3.8b` | 15 / 14 | qwen2.5:3b (non mappé) |
| `mistral-small:24b` / `mistral-nemo:12b` | 10 / 9 | qwen2.5:3b |
| `marco-o1:7b`, `deepseek-r1:14b/7b/8b`, `grok-1-distill:8b`, `qwq:32b`, `codestral:22b`… (22 autres noms) | 1–8 chacun | qwen2.5:3b |
| smollm2 1,7B, qwen2.5 0,5B, r1-1,5B, llama3.2 1B | 81–90 | natifs |

**Effets :**
- Les architectures « hétérogènes », « souveraines non-GAFAM », « trio de raisonneurs QwQ / DeepSeek / Marco » ou « budget 32 Go de VRAM » sont en réalité des **Self-MoA homogènes en 3B**.
- Toute conclusion historique sur « Phi4 vs Mistral » ou sur l'apport d'un raisonneur 32B est **sans objet**.
- `preflight.py --arch` signale bien ces substitutions (bloquant), mais les anciens runners ne l'appelaient pas.
- *Depuis le 28/09* : `moa_bench.py run` lève `ModelUnavailableError` pour tout modèle servi nativement par aucun backend (`MOA_STRICT_MODELS=1` par défaut, `--allow-substitution` pour tolérer).

### 2.2 Moteur déclaratif : des couches ignorées sans avertissement

95 configs (75 directes et les 20 sous-classes vides `New*`) sont exécutées par [`DeclarativeMoAEngine`](../local_llm_adk/architectures/engines/declarative_moa_engine.py). Ce moteur ne reconnaît qu'une liste fermée de 27 clés de couche :
- proposeurs : `heterogeneous_proposers`, `proposers`, `cot_streams`… ;
- raisonneur : `lemma_prover`… ;
- vote : `dag_intermediate_voter`, `cot_unifier`… ;
- synthèse : `certified_synthesizer`, `master_synthesizer`… ;
- complétude : `completeness_sentinel`.

Toute autre clé est **ignorée sans avertissement**. On en compte 40 distinctes, par exemple `ast_error_repairer`, `contract_specifier`, `test_generator`, `router`, `fast_path`, `intent_reframer`, `repl_verifier`, `tier1_fast` / `tier2_swarm` / `tier3_arbiter`.

- **18 configs n'ont ni proposeur ni synthétiseur reconnu.** Le vote est sauté (il exige des propositions) et la synthèse retombe sur `gemma3n:latest` avec le gabarit français par défaut. L'architecture se réduit à **un seul appel qwen2.5:3b** : c'est un mono 3B affublé d'un prompt « Synthèse certifiée définitive ». Sont concernées :
  - les 3 `code_*` (AST, contrats, TDD), où aucune vérification n'est exécutée ;
  - 7 des 9 `hyb_*` ;
  - les 5 `omni_*` ;
  - `adv_29_anti_refusal`, `adv_30_prefix_forced` et `long_01`.
- **9 autres configs n'ont pas de proposeurs reconnus** : `*_zerocofailure`, `master3`, `hyb_07/08`, `adv_28_dynamic_gate`. Il ne reste qu'un prouveur r1-1,5B suivi d'une synthèse 3B.
- La **complétude** (`completeness_sentinel`) réécrit systématiquement la réponse, sans critère d'arrêt, soit un passage 3B de plus. La littérature montre que l'auto-correction sans signal externe n'améliore pas les petits modèles (Huang et al. 2023, arXiv:2310.01798).

### 2.3 Duplication et noms trompeurs

- **Clones exacts** : 25 `adv_*` (de `adv_06` à `adv_30` hors dégénérées) ont des couches identiques une fois le nom normalisé. Ils ne diffèrent que par `architecture_name`, `category_type` et l'emoji. « Self-consistency à marge dynamique » (`adv_17`), « cascade frugale » (`adv_18`), « Chain-of-Verification » (`adv_28_cove`), « trio DeepSeek-R1 / QwQ / Marco » (`adv_16`) ou « Codestral / Phi4 » (`adv_23`) exécutent donc exactement le même pipeline.
- **Clones par motif** : `forge_0k` = `google_adk_0k` = `langchain_0k` (k = 1, 2, 3) ; `5a_*` (3 variantes) ; `7/8/9_self_moa_*`.
- **Noms sans mécanisme** :
  - dans `cosci2_top10_architectures.py`, ni Laplacien de faisceau, ni transaction Saga, ni diffusion (aucun calcul numérique) : 39 appels `query_local_ollama` à prompts génériques ;
  - « speculative decoding » ou « contrastive decoding » (`adv_04`, `adv_15`…) : pas de décodage spéculatif au sens de llama.cpp (`--model-draft`), seulement un brouillon de petit modèle réécrit par un plus gros ;
  - « logprob weighting » : poids calculés à partir de constantes `accuracy_prior` (0,80–0,95) écrites dans la config, et non des log-probabilités observées.

### 2.4 RAG et outils inertes dans le harnais

Le harnais appelle `arch.execute(prompt=instruction)`, sans argument `retrievers`. Dans le moteur déclaratif, `ctx` reste donc vide pour les **110 configs** qui déclarent un `retriever_type`. Les classes qui construisent elles-mêmes leurs outils (`google_adk_supreme*` : grounding Wikipedia/DDG sur 11,5 % des items de la route générique ; `cosci_02` : sonde sandbox) sont les seules où un outil agit réellement.

### 2.5 Latence structurelle

| Nœuds LLM déclarés par config | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7–8 |
|---|---|---|---|---|---|---|---|---|
| Configs | 15* | 7 | 4 | 18 | 27 | **55** | 32 | 4 |

\* 0 = modèles codés dans la classe (cosci2, ADK, supreme…).

- Avec `llama-server -np 1`, tous les appels sont séquentiels.
- Même à 3–5 s par appel de petit modèle, 5 nœuds font 15–25 s, soit **12–20 points de composite perdus** avant tout gain de qualité.
- Les contraintes observées (plafond d'environ 0,8 pt/s) condamnent ces pipelines longs sur le composite, sauf gain de qualité massif, qui n'a jamais été mesuré proprement.

### 2.6 Langue des gabarits

**85 configs** utilisent des gabarits en français (« Question : … Réponse directe : », « Synthèse certifiée définitive »), alors que les suites AlpacaEval sont en anglais. C'est un risque d'incohérence de langue (le juge contrôle `language_match`) et de dégradation des petits modèles, qui suivent mal une consigne dans une autre langue que la question.

### 2.7 Intégrité anti-fuite (gate G1)

- **Modules Python (57)** : 0 CRITICAL / 0 HIGH.
  - MEDIUM : `google_adk_supreme_moa.py` (12 : mot-clé « dispensation » dans le routeur, auto-scores 95/94,17/92,17), `cosci_10` (1), `dseb_option_b` (1).
  - LOW : un résidu par module de la famille historique.
- **Configs JSON** (non couvertes par `leak_scan` au 27/09 ; couvertes depuis le 28/09 : 0 constat sur 165 configs) :
  - 0 mot-clé des 8 canoniques / AGM (ISS, manchots, Hobbes, MySQL, télétravail, Proxima…) ;
  - 0 champ `required_facts` / `expected_*` / `gold` ;
  - résidu F5 : « invariant » dans 63 configs (ex. « Proposition 2 (Invariants et contraintes) »), vocabulaire autrefois récompensé par le scoreur heuristique (LOW).

> [!TIP]
> *Fait le 28/09* : `leak_scan.py` analyse aussi les chaînes des configs JSON avec le même index de corpus (R1/R1b/R2/R3/R4b/R4c, plus R5 score constant et R6 clé gold). `--arch` inclut la config, et `preflight --arch` l'affiche. Résultat : **0 constat** sur les 165 configs. Le résidu « invariant » n'est pas signalé : ce mot n'est pas un mot-clé attendu d'un item du corpus absent de son énoncé.

---

## 3. Statut de mesure

| Architecture | Catégorie | Mesure propre (harnais, juge gemini-3.8-flash t0) | Résultat vs mono qwen2.5:3b (s808) |
|---|---|---|---|
| `google_adk_supreme_qwen38_moa` | D (routeur 3B + 27B + fast-path 3B) | ref3, 808 items | ΔQ +7,7 [5,6 ; 9,8] (+5,8 sur items frais) ; composite −18,4 → **REJECT** |
| `supreme_omega_m100_system3_v5` | B (3B homogène) | ref4, 808 items | ΔQ −10,1 [−12,2 ; −8,0] → **REJECT** |
| `dynamic_persona_moa` | B (3B, voulu) | `H-20260927-01`, en file (dev92) | — |
| 159 autres | A/B/C/D | **aucune** | scores historiques non probants (fuites `required_facts`, repli juge à 80, 6 canoniques, modèles substitués) |

---

## 4. Motifs réellement distincts et recommandations

### 4.1 Les 8 motifs du catalogue

| # | Motif | Représentant à mesurer | Hypothèse testée | A priori |
|---|---|---|---|---|
| M1 | Mono 3B (y compris les 18 dégénérées) | `--model qwen2.5:3b` (ref2) et B0c concis | contrôle | mesuré |
| M2 | Self-MoA 3B (N échantillons + synthèse 3B) | `dynamic_persona` `none3` | la ré-agrégation homogène aide-t-elle ? | en file ; ref4 suggère que non |
| M3 | Essaim SLM hétérogène + synthèse 3B + complétude | `adv_06` (représente les 25 clones) ou `topo_1_elastic` | la diversité de petits modèles aide-t-elle ? | défavorable (proposeurs plus faibles que l'agrégateur) |
| M4 | Vote pondéré (DAG, Nitzan-Paroush, crédibilité) | `5b_dag_voting_nitzan_paroush` | vote pondéré vs synthèse | non testable proprement tant que les poids sont des constantes |
| M5 | Cascade / fast-path | `cot_4_fast_path_router` (`adv_18_frugal_cascade` n'est qu'un clone du pipeline `adv` générique) | économiser la latence sur les requêtes simples | prometteur **si** l'étage fort est rapide (rapport baseline §5) |
| M6 | Vérification exécutable (code) | `cosci_02_edb_empirical_probe` | sonde sandbox | pertinent sur DeepSWE, pas sur Alpaca |
| M7 | Routeur par catégories + personas + modèle fort | ref3 | — | mesuré : personas nuisibles, route générique utile |
| M8 | Pipelines spécialisés (code AST / contrats / long-form) | à réimplémenter (les configs `code_*` / `long_01` sont dégénérées) | — | non implémenté en réalité |

### 4.2 Actions recommandées (par ordre de rendement)

1. ✅ *Fait le 28/09.* **Rendre les échecs bruyants** : faire lever une erreur (ou au minimum un avertissement plus des métadonnées) à `DeclarativeMoAEngine` pour toute clé de couche inconnue, et à `query_local_ollama` pour tout nom de modèle non mappé, au moins en mode harnais. Ce seul changement empêche de publier un « MoA » qui est en fait un mono 3B.
   - Modèles : `resolve_model`, `check_model_available` et `enforce_model_available` dans `llama_server_manager.py`. Statuts : native / alias / exact-file / fuzzy / default, plus la disponibilité Ollama. Variable `MOA_STRICT_MODELS`.
   - Réponses : champs `backend` et `model_resolution` dans chaque réponse.
   - Couches : `audit_layers` et `MOA_STRICT_LAYERS` dans `DeclarativeMoAEngine` (métadonnée `layer_audit`).
   - Harnais : `moa_bench.py run` strict par défaut, avec `--allow-substitution` et `--backend {auto,llama-server}`. Le méteur compte aussi les appels Ollama (`<modèle>@ollama`).
   - Tests : `tests/test_loud_failures.py` (18 tests).
2. **Assainir le catalogue** sans renommer (règle AGENTS.md §5) : marquer `status: "degenerate"` sur les 18 dégénérées, `duplicate_of` sur les clones, et `models_unavailable` sur les 30 configs à noms non mappés. Garder une seule config par motif.
3. **Corriger ou retirer les noms de modèles** :
   - ~~remplacer `gemma3n:latest` par `qwen2.5:3b` en toutes lettres~~ *(erratum 28/09 : gemma3n tourne réellement via Ollama ; il faut plutôt fixer le backend. Soit on garde gemma3n et on installe un GGUF HF chargeable par llama.cpp, le blob Ollama ne l'étant pas (`per_layer_token_embd` 262400 ≠ 262144). Soit on remplace gemma3n explicitement. **Résolu le 28/09** : GGUF HF `gemma3n_e4b` (Q4_K_M) servi par llama-server, blob Ollama supprimé)* ;
   - remplacer les noms non mappés par des modèles présents (qwen2.5:7b, qwen3.6-35B-A3B, qwen3.8-27B), ou supprimer ces configs.
4. ✅ *Fait le 28/09.* **Gabarits anglais neutres** (« answer in the language of the request ») pour les motifs retenus. Les configs d'origine sont inchangées ; des variantes `_en` ont été créées pour permettre une ablation FR vs EN, avec mêmes modèles, températures et budgets :
   - M3 : `topo_adv_06_hyper_graph_of_thoughts_pruning_en` (déclaratif) ;
   - M4 : `topo_5b_dag_voting_nitzan_paroush_semantic_gating_en` ;
   - M5 : `topo_cot_4_fast_path_cot_router_en`.

   Pour M4 et M5, les gabarits étaient codés en dur dans les classes. Ils sont maintenant surchargeables par la config (`prompt_template`, `reasoner_prompt_template`, `synthesizer_prompt_template`), avec les anciens textes FR comme valeurs par défaut. `execute(prompt=…)` fonctionne désormais sans `retrievers` : avant, ces deux classes levaient un `TypeError` dans le harnais.

   Validation : `preflight` OK, `leak_scan` 0/0, smoke test d'une question hors benchmark (réponse dans la langue de la question). Durées : adv_06_en 56 s / 7 appels, 5b_en 24 s / 5 appels, cot_4_en 7 s / 2 appels.

   M2 (`dynamic_persona`) était déjà en anglais.
5. **Ne mesurer que les motifs M2–M5**, selon le protocole (dev92 → holdout une fois, `perturbation_probe`), et toujours contre B0 / B0c et v0 (27B concis, rapport baseline). Inutile de benchmarker les 162 : les résultats de M1 et M7 sont déjà connus, et les clones produiraient les mêmes chiffres au bruit près.
6. ✅ *Fait le 28/09.* **Étendre `leak_scan` aux JSON** (§2.7).

---

## 5. Annexe — détail des 162 configurations

Colonnes :
- **Catégorie effective** : A = 1 appel 3B ; B = uniquement du 3B ; C = SLM + 3B ; D = modèle ≥ 7B réel.
- **Modèles effectivement servis** : après `MODEL_ID_MAP`, les noms non mappés étant remplacés par qwen2.5:3b. *Erratum 28/09 : cette colonne et la mention « gemma3n → 3B » décrivent le cas où Ollama est arrêté. Démon actif (cas des runs du harnais), « q2.5-3b » issu de gemma3n se lit **gemma3n**. Le repli des noms non mappés est heuristique (r1-1,5B / llama3.2-1B / 0,5B / 3B, voir l'erratum en tête).*
- **Nœuds LLM (config)** : nombre d'entrées `model` dans la config (0 = modèles codés dans la classe).

| Config | Famille | Classe / moteur | Catégorie effective | Modèles effectivement servis | Nœuds LLM (config) | Remarques |
|---|---|---|---|---|---|---|
| `adv_01_mcts_speculative_reasoning` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `adv_02_bayesian_kalman_belief_updating` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 5 | gemma3n → 3B; gabarits FR |
| `adv_03_dialectical_debate_thesis_antithesis` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 4 | gemma3n → 3B; gabarits FR |
| `adv_04_contrastive_speculative_decoding` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `adv_05_dpo_self_play_critic_moa` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; gabarits FR |
| `adv_06_hyper_graph_of_thoughts_pruning` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_07_epistemic_entropy_gate_cascade` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_08_formal_ast_syntax_verifier` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_09_nash_equilibrium_game_arbitration` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_10_multi_objective_pareto_knapsack` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_11_speculative_denoising_diffusion` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_12_cross_encoder_mutual_corroboration` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_13_hierarchical_graph_attention_rag` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_14_reflexive_counterfactual_probing` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_15_asymmetric_speculative_pyramid` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_16_deepseek_r1_qwq_marco_trio_ensemble` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_17_self_consistency_dynamic_margin` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_18_frugal_cascade_with_backtrack` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_19_sharded_micro_expert_mixture` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_20_progressive_distillation_cascade` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_21_adversarial_red_team_skeptic` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_22_hyde_contextual_rerank_compression` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_23_codestral_phi4_polyglot_speculation` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_24_cross_lingual_pivot_consensus` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_25_falcon_sovereign_non_gafam` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_26_speculative_draft_cascaded_repair` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_27_parent_child_hierarchical_chunking` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_28_chain_of_verification_cove_moa` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_28_dynamic_gate_rag_sanitizer_moa` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | q2.5-0.5b, q2.5-3b, smol-1.7b | 3 | gemma3n → 3B; proposeurs ignorés |
| `adv_29_anti_refusal_intent_reframer_moa` | adv | DeclarativeMoAEngine | A mono 3B dégénéré | q2.5-0.5b, q2.5-3b, smol-1.7b | 3 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `adv_29_tri_model_cross_corroborator` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_30_godmode_ultimate_heterogeneous_swarm` | adv | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; doublon structurel; gabarits FR |
| `adv_30_prefix_forced_speculative_moa` | adv | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, q2.5-3b | 2 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `10_mono_gemma_raw_base` | base(1-10) | MonoGemmaRawBase | B 3B homogène | q2.5-3b | 1 | gemma3n → 3B |
| `1_elastic_moa_base` | base(1-10) | ElasticMoABase | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B |
| `2_mono_gemma_rag_base` | base(1-10) | MonoGemmaRAGBase | B 3B homogène | q2.5-3b | 1 | gemma3n → 3B |
| `3_credibility_weighted_elastic_moa` | base(1-10) | CredibilityWeightedElasticMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `4_credibility_weighted_gemma_rag` | base(1-10) | CredibilityWeightedGemmaRAG | C essaim SLM + 3B | r1-1.5b, q2.5-3b | 3 | gemma3n → 3B |
| `5_dag_intermediate_voting_elastic_moa` | base(1-10) | DAGVotingElasticMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `5a_dag_voting_with_completeness_loop` | base(1-10) | DAGVotingCompletenessElasticMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `5a_english_prompts` | base(1-10) | DAGVotingEnglishPrompts | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `5a_with_lfm_thinking_proposer` | base(1-10) | DAGVotingLFMProposer | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B |
| `5b_dag_voting_nitzan_paroush_semantic_gating` | base(1-10) | DAGVotingNitzanParoushGating | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `6_dag_intermediate_voting_gemma_rag` | base(1-10) | DAGVotingGemmaRAG | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b | 3 | gemma3n → 3B |
| `7_self_moa_deepseek_r1` | base(1-10) | SelfMoADeepSeekR1 | C essaim SLM + 3B | r1-1.5b | 0 | gabarits FR |
| `8_self_moa_lfm_thinking` | base(1-10) | SelfMoALFMThinking | C essaim SLM + 3B | smol-1.7b | 0 | gabarits FR |
| `9_self_moa_gemma_base` | base(1-10) | SelfMoAGemmaBase | B 3B homogène | q2.5-3b | 0 | gemma3n → 3B |
| `code_01_ast_gated_self_repairing_moa` | code | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, q2.5-0.5b, q2.5-3b | 3 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `code_02_design_by_contract_moa` | code | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, l3.2-1b, q2.5-3b | 3 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `code_03_test_driven_dual_swarm_moa` | code | DeclarativeMoAEngine | A mono 3B dégénéré | q2.5-0.5b, q2.5-3b, smol-1.7b | 3 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `cosci_01_dgbs_swarm` | cosci | Cosci01DGBSSwarmMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `cosci_02_edb_empirical_probe` | cosci | Cosci02EDBEmpiricalProbeMoA | C essaim SLM + 3B | q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B |
| `cosci_03_seb_speculative_rollback` | cosci | Cosci03SEBSpeculativeRollbackMoA | C essaim SLM + 3B | r1-1.5b, q2.5-3b, smol-1.7b | 3 | gemma3n → 3B |
| `cosci_04_rsb_goal_tree_swarm` | cosci | Cosci04RSBGoalTreeSwarmMoA | C essaim SLM + 3B | q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `cosci_05_eab_vector_anchor` | cosci | Cosci05EABVectorAnchorMoA | C essaim SLM + 3B | q2.5-3b, smol-1.7b | 3 | gemma3n → 3B |
| `cosci_06_jtms_empirical_prober` | cosci | Cosci06JTMSEmpiricalProberMoA | C essaim SLM + 3B | q2.5-0.5b, q2.5-3b | 3 | gemma3n → 3B |
| `cosci_07_speculative_swarm_stack` | cosci | Cosci07SpeculativeSwarmStackMoA | C essaim SLM + 3B | r1-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `cosci_08_empirical_vector_anchor` | cosci | Cosci08EmpiricalVectorAnchorMoA | B 3B homogène | q2.5-3b | 3 | gemma3n → 3B |
| `cosci_09_jtms_vector_anchor` | cosci | Cosci09JTMSVectorAnchorMoA | C essaim SLM + 3B | q2.5-0.5b, q2.5-3b | 3 | gemma3n → 3B |
| `cosci_10_omni_epistemic_master` | cosci | Cosci10OmniEpistemicMasterMoA | C essaim SLM + 3B | r1-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; leak_scan MEDIUM=1 |
| `cosci_11_adaptive_category_hybrid` | cosci | Cosci11AdaptiveCategoryHybridMoA | C essaim SLM + 3B | q2.5-3b, smol-1.7b | 2 | gemma3n → 3B |
| `cosci_12_supreme_category_hybrid` | cosci | Cosci12SupremeCategoryHybridMoA | B 3B homogène | q2.5-3b | 1 |  |
| `cosci_13_omni_empirical_supreme_hybrid` | cosci | Cosci13OmniEmpiricalSupremeHybridMoA | C essaim SLM + 3B | r1-1.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_01_dgei_diffusion_infill` | cosci2 | Cosci201DGEIDiffusionInfillMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_02_albs_async_latent_swarm` | cosci2 | Cosci202ALBSAsyncLatentSwarmMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_03_sde_diff_dataflow_atms` | cosci2 | Cosci203SDEDiffDataflowATMSMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_04_ldsl_saga_lattice` | cosci2 | Cosci204LDSLSagaLatticeMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_05_hls_sheaf_diffusion` | cosci2 | Cosci205HLSSheafDiffusionMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_06_dgei_albs_hybrid` | cosci2 | Cosci206DGEIALBSHybridMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_07_sde_sheaf_diff_lattice` | cosci2 | Cosci207SDESheafDiffLatticeMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_08_ldsl_dgei_trans_infill` | cosci2 | Cosci208LDSLDGEITransInfillMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_09_albs_hls_hyper_swarm` | cosci2 | Cosci209ALBSHLSHyperSwarmMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cosci2_10_omni_sovereign_sheaf_master` | cosci2 | Cosci210OmniSovereignSheafMasterMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 0 | gemma3n → 3B; config = métadonnées (code figé) |
| `cot_1_multi_perspective_moa` | cot | CoTMultiPerspectiveMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `cot_2_speculative_scaffold_moa` | cot | CoTSpeculativeScaffoldMoA | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; gabarits FR |
| `cot_3_self_reflective_cot_loop` | cot | CoTSelfReflectiveLoop | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B |
| `cot_4_fast_path_cot_router` | cot | CoTFastPathRouter | C essaim SLM + 3B | r1-1.5b, q2.5-0.5b, q2.5-3b | 1 | gemma3n → 3B |
| `dseb_01_fast_matrix_moa` | dseb | DSEBOptionAFastMatrixMoA | C essaim SLM + 3B | q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B |
| `dseb_02_deep_auditor_moa` | dseb | DSEBOptionBDeepAuditorMoA | C essaim SLM + 3B | r1-1.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; leak_scan MEDIUM=1 |
| `dynamic_persona_moa` | dynamic | DynamicPersonaMoA | B 3B homogène | q2.5-3b | 3 | **H-20260927-01 en file (dev92)** |
| `forge_01_speculative_cot_trueforge` | forge | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `forge_02_zerocofailure_trueforge` | forge | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; proposeurs ignorés; gabarits FR |
| `forge_03_specrouter_trueforge` | forge | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `frontier_1_memspec_moa` | frontier | FrontierMemSpecMoA | C essaim SLM + 3B | r1-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B |
| `frontier_2_specrouter_moa` | frontier | FrontierSpecRouterMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 4 | gemma3n → 3B |
| `frontier_3_contrast_moa` | frontier | FrontierContrastMoA | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B |
| `frontier_4_got_backtrack` | frontier | FrontierGoTBacktrack | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `google_adk_01_speculative_cot_workflow` | google | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `google_adk_02_zerocofailure_adk_orchestrator` | google | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; proposeurs ignorés; gabarits FR |
| `google_adk_03_specrouter_adaptive_workflow` | google | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `google_adk_slm_nano_swarm_moa` | google | GoogleAdkSLMNanoSwarmMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, coder-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 0 |  |
| `google_adk_supreme_moa` | google | GoogleAdkSupremeCategoryHybridMoA | B 3B homogène | q2.5-3b | 8 | gemma3n → 3B; leak_scan MEDIUM=12 |
| `google_adk_supreme_qwen38_moa` | google | GoogleAdkSupremeCategoryHybridMoA | D modèle fort | q2.5-3b, q3.8-27B | 8 | gemma3n → 3B; **ref3 s808 : REJECT vs mono 3B**; leak_scan MEDIUM=12 |
| `grandmaster_ultimate_moa` | grandmaster | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; gabarits FR |
| `hbg_tot_dialectical_tree` | hbg | HBGToTDialecticalTreeMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `hyb_01_fast_gated_speculative_cot_moa` | hyb | DeclarativeMoAEngine | A mono 3B dégénéré | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `hyb_02_antirefusal_code_ast_specialist_moa` | hyb | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `hyb_03_test_driven_contract_moa` | hyb | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, l3.2-1b, q2.5-3b | 3 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `hyb_04_tri_tier_dynamic_complexity_moa` | hyb | DeclarativeMoAEngine | A mono 3B dégénéré | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `hyb_05_dual_persona_derisked_cot_moa` | hyb | DeclarativeMoAEngine | A mono 3B dégénéré | q2.5-0.5b, q2.5-3b, smol-1.7b | 3 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `hyb_06_prefix_forced_ast_coder_moa` | hyb | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, q2.5-3b | 3 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `hyb_07_rag_sanitized_speculative_swarm_moa` | hyb | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; proposeurs ignorés |
| `hyb_08_epistemic_gated_code_cot_moa` | hyb | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; proposeurs ignorés |
| `hyb_09_master_grand_hybrid_moa` | hyb | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `langchain_01_speculative_cot` | langchain | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `langchain_02_zerocofailure` | langchain | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; proposeurs ignorés; gabarits FR |
| `langchain_03_specrouter` | langchain | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `logprob_01_cot2_confidence_weighted` | logprob | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `logprob_02_master3_confidence_weighted` | logprob | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; proposeurs ignorés; gabarits FR |
| `logprob_03_frontier2_confidence_weighted` | logprob | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `logprob_04_master4_confidence_weighted` | logprob | DeclarativeMoAEngine | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `logprob_05_master1_confidence_weighted` | logprob | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `logprob_06_master2_confidence_weighted` | logprob | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 5 | gemma3n → 3B; gabarits FR |
| `long_01_hierarchical_recursive_moa` | long | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `master_1_credispec_complete` | master | MasterCrediSpecComplete | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; gabarits FR |
| `master_2_dynamic_adaptive_moa` | master | MasterDynamicAdaptiveMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; gabarits FR |
| `master_3_zero_cofailure_reflective_moa` | master | MasterZeroCoFailureReflectiveMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B; gabarits FR |
| `master_4_entropy_gated_speculative_hybrid` | master | MasterEntropyGatedSpeculativeHybrid | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; gabarits FR |
| `new_01_microsoft_phi_deliberation` | new | New01MicrosoftPhiDeliberation | B 3B homogène | q2.5-3b | 5 | 3 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_02_thinking_qwq_deepseek_trio` | new | New02ThinkingQwQDeepSeekTrio | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_03_non_gafam_european_asian_consortium` | new | New03NonGafamEuropeanAsianConsortium | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_04_grok_distill_fast_deliberator` | new | New04GrokDistillFastDeliberator | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_05_diffusion_autoregressive_hybrid` | new | New05DiffusionAutoregressiveHybrid | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_06_hyde_contextual_compression_moa` | new | New06HyDEContextualCompressionMoA | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_07_codestral_polyglot_speculative` | new | New07CodestralPolyglotSpeculative | B 3B homogène | q2.5-3b | 5 | 3 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_08_marco_o1_finegrained_cot_moa` | new | New08MarcoO1FineGrainedCoTMoA | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_09_asymmetric_32gb_vram_budget_moa` | new | New09Asymmetric32GBVRAMBudgetMoA | B 3B homogène | q2.5-3b | 5 | 6 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_10_cross_lingual_english_pivot_moa` | new | New10CrossLingualEnglishPivotMoA | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_11_adversarial_skeptic_falsification_moa` | new | New11AdversarialSkepticFalsificationMoA | B 3B homogène | q2.5-3b | 5 | 5 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_12_deepseek_coder_v2_poly_expert` | new | New12DeepSeekCoderV2PolyExpert | B 3B homogène | q2.5-3b | 5 | 3 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_13_wizardlm_evol_instruct_consensus` | new | New13WizardLMEvolInstructConsensus | B 3B homogène | q2.5-3b | 5 | 3 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_14_qwq_32b_sovereign_reasoner` | new | New14QwQ32BSovereignReasoner | B 3B homogène | q2.5-3b | 5 | 3 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_15_falcon_sovereign_hybrid_moa` | new | New15FalconSovereignHybridMoA | B 3B homogène | q2.5-3b | 5 | 5 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_16_diffusion_speculative_cascaded_repair` | new | New16DiffusionSpeculativeCascadedRepair | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_17_hierarchical_parent_chunk_moa` | new | New17HierarchicalParentChunkMoA | B 3B homogène | q2.5-3b | 5 | 5 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_18_chain_of_verification_cove_moa` | new | New18ChainOfVerificationCoVeMoA | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_19_triple_grok_phi_mistral_arbitrage` | new | New19TripleGrokPhiMistralArbitrage | B 3B homogène | q2.5-3b | 5 | 4 nom(s) non mappé(s) → 3B; gabarits FR |
| `new_20_ultimate_nextgen_heterogeneous_swarm` | new | New20UltimateNextGenHeterogeneousSwarm | B 3B homogène | q2.5-3b | 7 | 6 nom(s) non mappé(s) → 3B; gabarits FR |
| `nextgen_1_speculative_elastic_moa` | nextgen | NextGenSpeculativeElasticMoA | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B |
| `nextgen_2_domain_calibrated_nitzan_paroush` | nextgen | NextGenDomainCalibratedNitzanParoush | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 4 | gemma3n → 3B |
| `nextgen_3_tri_tier_entropy_router` | nextgen | NextGenTriTierEntropyRouter | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 1 | gemma3n → 3B |
| `nextgen_4_subgraph_proof_memory` | nextgen | NextGenSubgraphProofMemory | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-3b | 3 | gemma3n → 3B |
| `omni_01_async_context_adaptive_omni_router_moa` | omni | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 5 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `omni_01_context_adaptive_omni_router_moa` | omni | DeclarativeMoAEngine | A mono 3B dégénéré | q2.5-3b | 3 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `omni_02_dual_tier_entropy_speculative_router_moa` | omni | DeclarativeMoAEngine | A mono 3B dégénéré | q2.5-3b, smol-1.7b | 1 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `omni_03_fallback_resilient_meta_orchestrator_moa` | omni | DeclarativeMoAEngine | A mono 3B dégénéré | q2.5-3b, smol-1.7b | 2 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `omni_03_prefix_cached_speculative_moa` | omni | DeclarativeMoAEngine | A mono 3B dégénéré | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B; **couches ignorées : 1 appel 3B** |
| `scaled_01_cot2_heavy_family` | scaled | DeclarativeMoAEngine | D modèle fort | q2.5-3b, q2.5-7b | 5 | 3 nom(s) non mappé(s) → 3B; gabarits FR |
| `scaled_02_master3_heavy_family` | scaled | DeclarativeMoAEngine | B 3B homogène | q2.5-3b | 4 | 4 nom(s) non mappé(s) → 3B; proposeurs ignorés; gabarits FR |
| `scaled_03_frontier2_heavy_family` | scaled | DeclarativeMoAEngine | D modèle fort | q2.5-3b, q2.5-7b | 5 | 3 nom(s) non mappé(s) → 3B; gabarits FR |
| `scaled_04_master4_heavy_family` | scaled | DeclarativeMoAEngine | D modèle fort | q2.5-3b, q2.5-7b | 5 | 3 nom(s) non mappé(s) → 3B; gabarits FR |
| `slm_nano_swarm_tri_tier_moa` | slm | TopoSLMNanoSwarmMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, coder-1.5b, q2.5-0.5b, q2.5-3b, smol-1.7b | 2 |  |
| `supreme_omega_m100_system3_v5` | supreme | TopoSupremeOmegaM100System3V5 | B 3B homogène | q2.5-3b | 1 | **ref4 s808 : REJECT (ΔQ −10)** |
| `thinking_01_cot2_pure_reasoning` | thinking | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, q2.5-3b | 5 | 2 nom(s) non mappé(s) → 3B; gemma3n → 3B; gabarits FR |
| `thinking_02_master3_zerocofailure_r1` | thinking | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, q2.5-3b | 4 | 2 nom(s) non mappé(s) → 3B; gemma3n → 3B; proposeurs ignorés; gabarits FR |
| `thinking_03_frontier2_specrouter_thinking` | thinking | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, q2.5-3b | 5 | 2 nom(s) non mappé(s) → 3B; gemma3n → 3B; gabarits FR |
| `thinking_04_master4_entropy_thinking_hybrid` | thinking | DeclarativeMoAEngine | C essaim SLM + 3B | r1-1.5b, q2.5-3b | 5 | 2 nom(s) non mappé(s) → 3B; gemma3n → 3B; gabarits FR |
| `titan_01_mythos_sol_crusher_extreme_moa` | titan | TitanExtremeMoAEngine | B 3B homogène | q2.5-3b | 7 | 7 nom(s) non mappé(s) → 3B; gabarits FR |
| `titan_02_tool_augmented_ultra_long_moa` | titan | TitanExtremeMoAEngine | B 3B homogène | q2.5-3b | 6 | 5 nom(s) non mappé(s) → 3B; gabarits FR |
| `ultimate_1_hybrid_dag_elastic_moa` | ultimate | UltimateHybridDAGElasticMoA | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 6 | gemma3n → 3B |
| `ultimate_2_speculative_draft_cascaded_moa` | ultimate | UltimateSpeculativeDraftCascadedMoA | C essaim SLM + 3B | l3.2-1b, q2.5-0.5b, q2.5-3b, smol-1.7b | 4 | gemma3n → 3B |
| `ultimate_3_adversarial_self_correcting_swarm` | ultimate | UltimateAdversarialSelfCorrectingSwarm | C essaim SLM + 3B | r1-1.5b, l3.2-1b, q2.5-0.5b, q2.5-3b | 4 | gemma3n → 3B |
