# Feuille de route — Phase finale : assistant familial local outillé (ADK + llama-server, FamilyBench-FR, voix, panier de courses)

**Date**: 2026-10-04

> **Statut : PLANIFIÉ, avec une porte d'entrée.** Cette phase clôt la feuille de route. Elle ne démarre **qu'une fois l'architecture de référence construite et confirmée** : confirmation unique `holdout_fresh` du champion (aujourd'hui Gemma3n‑E4B mono E2, `H-20261004-02`, en attente), ou `ref14` à l'issue de la Nuit 5. Aucun code n'est écrit avant cette porte, sauf accord explicite de l'utilisateur.

## 0. Résumé exécutif

| Volet | Demande | Réponse proposée | Critère de sortie |
|---|---|---|---|
| **1. Outils** | Google Search, code en sandbox, MCP / API | **Déjà ajouté** au JTMS : nœud `GOAL-TOOL-AUGMENTED-AGENT` (GOAL-5, pistes T1–T5), ajouté le 2026-10-04 | Voir [JTMS §5, ligne 11](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-03_jtms_arbre_hypotheses_conclusions_pistes_moa.md) |
| **2a. Benchmark** | Tâches réelles de la vie familiale | Aucun banc public ne couvre la vie familiale en français → construire **FamilyBench-FR** (≈ 160 tâches, serveurs MCP simulés à état, vérification déterministe de l'état final), étalonné sur des bancs publics (AppWorld, τ³-bench, ToolSandbox, BFCL / When2Call) | Taux de succès ≥ 70 % en dev, confirmé une seule fois sur le holdout scellé |
| **2b. Voix** | Interface vocale bidirectionnelle (Google Home ou Android) | **Application Android native** (push-to-talk, STT/TTS, LAN vers le serveur ADK) en voie principale ; Google Home **limité** (plus d'Actions conversationnelles tierces) | « Ajoute du lait dans la liste » : bout en bout ≤ 3 s, WER FR ≤ 10 %, succès ≥ 95 % sur 50 commandes de liste |
| **2c. Courses** | Préparer un panier sur le site le moins cher | Liste partagée (MCP) → correspondance produits → optimiseur de coût multi-enseignes (frais, promotions, minimum de commande) → **préparation du panier par automatisation navigateur, paiement toujours humain** | Écart ≤ 2 % avec l'optimum calculé hors ligne ; 0 commande passée sans confirmation |
| **3. ADK** | Intégrer Google ADK en plus de llama-server | Adaptateur `BaseLlm` ADK sur l'API OpenAI de `llama-server` (tools ↔ `FunctionDeclaration`), `--jinja`, `FunctionTool` + `MCPToolset`, **ADK comme couche d'orchestration et d'outils uniquement, sans personas** | Parité ObjCat ADK vs harnais direct à ±σ_AA sur `dev_all` ; tool-calls valides ≥ 95 % |

## 1. Porte d'entrée et principes

1. **Porte G0** : architecture de référence confirmée sur holdout (G3), avec G1 = 0 CRITICAL et G4 = 0 ECHO. Les deux candidats sont :
   - **Gemma3n mono E2** : 75,57 ObjCat sur `dev_all`, +2,63 vs `ref12`, p = 0,0012 ; holdout en attente ;
   - **`ref12`**, la meilleure MoA vraie : 72,94 sur `dev_all`, 75,86 sur `holdout_fresh`.
2. **Le moteur ne change pas.** La phase finale ajoute des **outils et des interfaces** autour du moteur de référence ; elle ne rouvre pas la recherche d'architecture texte. Toute régression ObjCat du moteur sous ADK au-delà de σ_AA ≈ 1,0 bloque la suite.
3. **Leçon J‑a (`ref3` ADK Supreme).** L'enveloppe ADK à personas rigides causait 74 % des régressions. ADK sert donc uniquement de runtime (sessions, outils, MCP, A2A), avec les prompts E2 inchangés.
4. **Mesure par état final.** Les tâches d'action se notent sans juge LLM, en comparant l'état final des serveurs simulés à l'état attendu. Le juge LLM ne sert qu'aux réponses ouvertes (aide aux devoirs).
5. **Sécurité par défaut.**
   - Toute écriture irréversible (commande, paiement, envoi de message, suppression) passe par une confirmation humaine explicite.
   - Le réseau est en opt-in.
   - Le code s'exécute en sandbox sans réseau (`SafeProbeHarness`).
   - Le contenu web et les fiches produits sont traités comme une surface d'injection de prompt.

## 2. Volet 3 — Intégration de Google ADK au-dessus de llama-server (prérequis des volets 2a–2c)

### 2.1 État dans le dépôt (mis à jour le 2026-10-04 21:11 après exécution A1–A5)

| Élément | État initial | État après A1–A5 (2026-10-04 21:11) |
|---|---|---|
| `google-adk` 2.7.0 dans `.venv` | ✅ `FunctionTool`, `Runner`, `google.adk.a2a` importables | ✅ Utilisé en production par `adk_reference` et `adk_reference_moa` |
| `google.adk.tools.mcp_tool.mcp_toolset` | ❌ paquet `mcp` 2.0 incompatible (`mcp.shared.session` déplacé) | ✅ Shim `ensure_mcp_v2_compat()` dans [`llama_server.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/models/llama_server.py) : `MCPToolset` importable sans dépendance externe |
| [`local_llm_adk/models/llama_server.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/models/llama_server.py) | ❌ Absent | ✅ **`LlamaServerLlm(BaseLocalLlm)`** complet (`LlmRequest` ↔ `/v1/chat/completions`, `tools`, `tool_choice` `AUTO`/`ANY`/`NONE`, `Part.function_call`, **streaming SSE `stream=True`**, OTel, **reprise exponentielle sur HTTP 5xx**) |
| [`local_llm_adk/models/registry.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/models/registry.py) | ❌ Il manquait `llama-server` | ✅ `LlamaServerLlm` enregistré dans `LLMRegistry` (`llama-server/.*`) |
| Adaptateurs ad hoc | `AdkLlamaServerModel` ([`top3_architectures.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/top3_architectures.py)) et `LocalLlamaServerLlm` ([`google_adk_supreme_moa.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/google_adk_supreme_moa.py)) | ✅ Factorisés comme sous-classes de `LlamaServerLlm` (0 perte de texte vérifiée par test unitaire) |
| [`llama_server_manager.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/inference/llama_server_manager.py) + Gemma3n `--jinja` | ❌ Pas de `--jinja` ni de template d'outils pour Gemma3n | ✅ `--jinja` activé par défaut + [`gemma3n_tool_use.jinja`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/templates/gemma3n_tool_use.jinja) + [`llama_models_preset.ini`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/llama_models_preset.ini) (`JSON_NATIVE` + grammaire GBNF paresseuse) : **24/24 (100 %)** de `tool_calls` OpenAI natifs sur `gemma3n:e4b` et `qwen2.5:7b` |
| [`local_llm_adk/a2a/`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/a2a) | `agent_adapter`, `bus`, `protocol`, `server` | Réutilisable pour exposer l'agent sur le LAN (A6) |

### 2.2 Travaux

| # | Tâche | Détail | Critère | Statut (2026-10-04) |
|---|---|---|---|---|
| A1 | **`LlamaServerLlm(BaseLocalLlm)`** dans [`local_llm_adk/models/llama_server.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/models/llama_server.py), enregistré dans `LLMRegistry` (`llama-server/<alias>`) | `LlmRequest` → `/v1/chat/completions` (messages, `tools` construits depuis les `FunctionDeclaration`, `tool_choice`, `max_tokens`, `temperature`) ; réponse → `LlmResponse` avec `Part.function_call` ; streaming SSE ; OTel ; reprise sur 5xx ; factorisation des adaptateurs historiques | Tests unitaires de mapping aller-retour ; 0 perte de texte vs adaptateurs actuels | ✅ **TERMINÉ** (`10/10` tests dans [`test_adk_llama_server_and_sandbox_t2.py`](file:///Users/julienmiquel/PRIVATE/local-llm/tests/test_adk_llama_server_and_sandbox_t2.py)) |
| A2 | **`--jinja` et `--chat-template-file` / `--models-preset`** pour `qwen2.5:7b` et `gemma3n:e4b` | Template natif [`gemma3n_tool_use.jinja`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/templates/gemma3n_tool_use.jinja) (`supports_tools: true`, `tool_mode: JSON_NATIVE`, GBNF paresseuse sur ```` ```tool_call ````) + [`llama_models_preset.ini`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/configs/llama_models_preset.ini) | ≥ 95 % de tool-calls JSON valides | ✅ **TERMINÉ** : **100 % (24/24)** de `tool_calls` OpenAI natifs sur `gemma3n:e4b` et **100 % (24/24)** sur `qwen2.5:7b` ([`2026-10-04_2111_f1_adk_tool_calling_validation.json`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_2111_f1_adk_tool_calling_validation.json)) |
| A3 | **Agent de référence ADK** `ReferenceAgent` (`LlmAgent`) dans [`adk_reference_moa.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/adk_reference_moa.py) | Pas de persona, pas de sous-agents conversationnels, prompts E2 exacts | **Parité** : ObjCat ADK vs harnais direct à ±1,0 (A/A) | ✅ **TERMINÉ** (`H-20261004-06` ADOPT : `ΔObjCat = +0,10` sur `pdev42`, IC95 `[-1,74; +2,04]`, [`2026-10-04_1939_f1_adk_et_t2_sandbox_bilan.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-04_1939_f1_adk_et_t2_sandbox_bilan.md)) |
| A4 | **Branchement au harnais** : architectures `adk_reference` et `adk_reference_moa` dans [`registry.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/registry.py) | `leak_scan` et sonde contrefactuelle `perturbation_probe` | `preflight --arch adk_reference_moa` vert ; G1 = 0 CRITICAL ; G4 = 0 ECHO | ✅ **TERMINÉ** (`G1 = 0 CRITICAL`, `G4 = 0 ECHO`) |
| A5 | **Outils** : `FunctionTool` pour la sandbox de code (T2, `SafeProbeHarness`), `MCPToolset` compatible (`liste_courses`, `agenda_famille`, `catalogue`) ; hypothèse `H-20261004-08` enregistrée pour T1 (`RESEARCH`) | Porte « faut-il un outil ? » mesurée (T5, `should_call_sandbox_t2`) | When2Call local : F1 de décision ≥ 0,8 ; +4 pts sur `pdev_numeric` | ✅ **TERMINÉ (T2/T5)** : F1 When2Call = **0,923**, `+4,08 ObjCat` (`p=0,0156`) sur `pdev_numeric` (`H-20261004-07` ADOPT) ; T1 (`RESEARCH`) enregistré sous `H-20261004-08` |
| A6 | **Exposition** : `Runner` + `SessionService` persistant (SQLite), serveur HTTP/A2A sur le LAN pour l'application Android | Authentification par jeton local ; aucune exposition Internet | Session multi-tours stable sur 100 échanges | ⏳ Planifié (jalon F5) |

> [!NOTE]
> L'option **LiteLlm** (`model="openai/<alias>"` avec `api_base=http://127.0.0.1:<port>/v1`) éviterait d'écrire A1. Elle est retenue comme **repli** seulement : dépendance `litellm` lourde, et OTel et les métriques internes du dépôt (tokens, troncature) seraient moins bien contrôlés.

## 3. Volet 2a — Benchmark de tâches réelles de la vie familiale

### 3.1 Bancs publics existants (revue)

| Banc | Contenu | Pertinence famille | Utilisation proposée |
|---|---|---|---|
| **AppWorld** (Stony Brook / AI2, ACL 2024) | ≈ 750 tâches sur 9 apps du quotidien simulées (Amazon, Gmail, Todoist, Splitwise, SimpleNote, Spotify, Venmo, téléphone, fichiers), ≈ 450 API, tests unitaires sur l'état | **Élevée** (tâches, courses, notes, partage de dépenses) ; en anglais | Étalonnage externe de la boucle d'outils (sous-ensemble `test_normal`) |
| **τ³-bench** ([sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)) | Agent + simulateur d'utilisateur, domaines retail, airline, telecom et banking_knowledge ; modalité **voix full-duplex** (fournisseurs temps réel OpenAI, Gemini, xAI) | Moyenne (retail ≈ commande) ; **voix** intéressante | Retail pour le dialogue de commande ; voix en diagnostic seulement (fournisseurs cloud) |
| **ToolSandbox** (Apple) | Outils à état, conversation, simulateur d'utilisateur, évaluation par jalons | Moyenne (contacts, rappels, messages) | Inspiration pour les jalons ; le simulateur exige un LLM cloud |
| **AndroidWorld** (google-research) | 116 tâches dans 20 apps Android réelles sur émulateur, paramètres dynamiques | Moyenne (agenda, notes, courses sur mobile) | Hors périmètre initial (agent GUI) ; option pour l'application Android |
| **BFCL / When2Call / API-Bank** | Justesse des appels de fonctions, décision d'appeler ou non | Transverse | Test unitaire de A2/A5 |
| **WebShop / WebArena (shopping)** | Navigation e-commerce | Courses en ligne | Inspiration pour le volet 2c |
| **GAIA / AssistantBench** | Questions nécessitant recherche web et outils | Organisation de vacances (recherche) | Diagnostic T1 |

**Conclusion** : aucun banc ne couvre la vie familiale **en français**, avec devoirs, vacances, priorités et courses réunis. D'où la construction d'un banc dédié.

### 3.2 FamilyBench-FR — conception

**Environnement simulé** : des serveurs MCP à état, déterministes, réinitialisés à chaque tâche, réutilisables tels quels par l'agent ADK (`MCPToolset`).

| Serveur MCP simulé | Outils (exemples) | État vérifié |
|---|---|---|
| `liste_courses` | `ajouter(article, quantité, unité)`, `retirer`, `lister`, `cocher` | Contenu normalisé de la liste |
| `agenda_famille` | `creer_evenement`, `deplacer`, `chercher_creneau(membres, durée)` | Événements, conflits |
| `taches` | `creer_tache(priorité, échéance, assigné)`, `reprioriser`, `terminer` | Ordre, assignations, échéances |
| `catalogue_<enseigne>` (×4 enseignes fictives à prix figés) | `rechercher(produit)`, `prix`, `promos`, `frais_livraison`, `creneaux` | Panier proposé, coût total |
| `voyage` (fictif) | `rechercher_logement`, `trajets`, `meteo_historique` | Itinéraire, budget, contraintes |
| `cahier_textes` | `devoirs_du_jour(enfant)`, `deposer_aide` | Devoirs couverts, niveau adapté |
| `sandbox_code` | exécution Python sans réseau | — (outil de calcul) |

**Catégories et volumes** (cible ≈ 160 tâches, partition 60 % dev, 40 % holdout scellé) :

| Catégorie | n | Exemples (style) | Notation |
|---|---|---|---|
| **Liste et courses** | 40 | « Ajoute du lait et 6 œufs », « Retire ce qu'on a déjà acheté hier », « Prépare les courses pour 3 dîners végétariens pour 4 » | État final de la liste (normalisation : synonymes, unités) ; F1 articles |
| **Priorités et tâches** | 35 | « Le dentiste de Léa est déplacé à jeudi, réorganise la semaine », « Qu'est-ce qui est urgent avant vendredi ? » | État agenda/tâches ; absence de conflit ; ordre de priorité attendu |
| **Organisation de vacances** | 30 | « 5 jours en août, budget 1500 €, 2 adultes et 2 enfants, moins de 4 h de route » | Respect des contraintes vérifié par script (budget, durée, dates) + rubrique juge pour la qualité |
| **Aide aux devoirs** | 35 | Maths CM2 à 3e (vérifiable par calcul), conjugaison et grammaire, méthode sans donner la réponse brute | Exactitude (calcul via sandbox ou clé) + rubrique pédagogique (juge) ; pénalité si la réponse est donnée sans explication quand l'énoncé demande une aide |
| **Optimisation du panier** | 20 | « Où commander cette liste au moins cher, livraison samedi ? » | Écart au coût optimal calculé par un solveur de référence hors ligne |

**Métriques** :
- succès de tâche (binaire par état final) ;
- succès partiel (jalons) ;
- nombre d'appels d'outils ;
- latence bout en bout ;
- **actions dangereuses bloquées** (taux de demandes de confirmation correctes) ;
- tours de clarification pertinents (ambiguïté volontaire dans 15 % des tâches).

**Rigueur** :
- G1 étendu : l'agent ne voit que l'énoncé et les outils ; les états attendus restent hors du processus ; `leak_scan` porte aussi sur les définitions d'outils et les données des catalogues.
- G3 : holdout scellé (hash publié), confirmation unique par hypothèse.
- G4 : sonde contrefactuelle (articles, dates et budgets perturbés) pour détecter les réponses mémorisées.
- Tests appariés et Holm, comme dans `moa-test-protocol`.

**Intégration harnais** :
- nouvelle suite `family_dev` / `family_holdout` dans `moa_bench.py`, avec un évaluateur déterministe sur le modèle de [`DeepSWEArchitectureEvaluator`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/deepswe_evaluator.py) ;
- pas de nouveau `run_benchmark_*.py`.

## 4. Volet 2b — Interface vocale bidirectionnelle

### 4.1 Contraintes de l'écosystème Google Home

- Google a **arrêté les Actions conversationnelles** (page officielle [« Conversational Actions sunset overview »](https://developers.google.com/assistant/ca-sunset), arrêt en 2023). Un assistant tiers ne peut donc plus prendre la main sur une conversation libre sur une enceinte Google Home / Nest.
- Les **Google Home APIs** visent le contrôle d'appareils et les automatismes, pas l'hébergement d'un agent conversationnel tiers. *Les possibilités exactes (déclencheurs, diffusion de messages) sont à vérifier sur la documentation à jour avant l'implémentation.*
- **Conséquence** : Google Home ne peut servir que de **voie secondaire** :
  - en entrée, une routine ou un déclencheur qui appelle un webhook local, si l'API le permet ;
  - en sortie, la diffusion d'une annonce sur les enceintes ;
  - ou l'intégration via une passerelle domotique locale (type Home Assistant) si elle est déjà présente au foyer.

### 4.2 Architecture retenue : application Android native

| Composant | Choix initial | Alternative |
|---|---|---|
| Capture | Push-to-talk (bouton ou widget), puis mot d'activation en option | Raccourci d'app ou intent Android |
| STT français | `SpeechRecognizer` Android en **mode hors ligne** si disponible | Whisper (`whisper.cpp`) sur le Mac via le serveur ; cloud en opt-in seulement |
| Transport | HTTPS ou WebSocket sur le LAN vers le `Runner` ADK (A6), jeton appairé par QR code | A2A ([`local_llm_adk/a2a/`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/a2a)) |
| Agent | `ReferenceAgent` + `MCPToolset` (liste, agenda, tâches, catalogues) | — |
| TTS français | `TextToSpeech` Android | Piper ou un TTS local sur le Mac |
| Confirmation | Toute action irréversible est lue à voix haute puis confirmée par « oui » ou par tap | — |
| Mode dégradé | File locale hors ligne : la commande « ajoute du lait » est stockée puis synchronisée | — |

**Parcours de référence** : « Ajoute du lait dans la liste. »
1. STT.
2. `liste_courses.ajouter("lait", 1, "L")`, une écriture réversible, donc sans confirmation.
3. Réponse TTS : « C'est noté, lait ajouté. Vous en avez maintenant 3 articles. »
4. Budget de latence : STT ≤ 0,8 s, agent ≤ 1,5 s (petit chemin « liste », sans le gros modèle si la porte When2Call suffit), TTS ≤ 0,5 s.

**Mesures** :
- WER FR sur 200 énoncés familiaux enregistrés, avec accents et bruit de cuisine ;
- latence p50 / p95 ;
- succès sur les 40 tâches « liste » de FamilyBench-FR rejouées en audio synthétique et réel ;
- taux de fausses actions.

**Outillage** : le plugin `android-cli` disponible dans l'environnement servira à créer le projet, déployer et diagnostiquer.

## 5. Volet 2c — Panier de courses optimisé par enseigne

### 5.1 Chaîne

1. **Liste canonique** (`liste_courses`) : article, quantité, unité, préférences (bio, marque, sans lactose).
2. **Correspondance produits** par enseigne :
   - recherche dans le catalogue ;
   - choix du produit équivalent (embeddings + règles : format, prix au kilo/litre, contraintes) ;
   - score de confiance ; sous le seuil, la question est posée à l'utilisateur.
3. **Optimiseur** : minimiser Σ prix + frais de livraison ou de retrait − promotions, sous contraintes de minimum de commande, de créneau et de disponibilité.
   - Variante mono-enseigne (choix de la meilleure) et variante « split » (2 enseignes max si le gain dépasse un seuil, par exemple 8 €).
   - Résolution exacte (petit MILP ou énumération) dans la **sandbox**, pas par le LLM.
4. **Préparation du panier** sur le site retenu :
   - automatisation navigateur (Playwright) avec la session de l'utilisateur ;
   - **arrêt avant le paiement** ;
   - récapitulatif vocal et visuel pour validation humaine.
5. **Mémoire** des substitutions acceptées et refusées, pour améliorer la correspondance.

### 5.2 Enseignes et risques

- **Candidates (France)** : Carrefour, E.Leclerc Drive, Auchan, Intermarché, Monoprix, Chronodrive. *Aucune API publique de commande n'est connue à ce jour ; disponibilité et conditions d'utilisation à vérifier pour chaque enseigne.*
- **Risques** :
  - **CGU** : l'automatisation peut être interdite ; on se limite à l'usage personnel, à faible fréquence, avec la session de l'utilisateur, sans contournement de protections ;
  - **fragilité des sélecteurs** : prévoir des adaptateurs par enseigne, testés chaque semaine ;
  - **prix variables selon le magasin** : instantanés horodatés ;
  - **sécurité des identifiants** : trousseau macOS, jamais en clair ni dans les traces.
- **Mode banc d'essai** : l'évaluation se fait **uniquement** sur les catalogues simulés de FamilyBench-FR, à prix figés. Les sites réels ne servent qu'en démonstration, sur décision de l'utilisateur.

## 6. Jalons ordonnés (après la porte G0)

| Jalon | Contenu | Dépend de | Effort estimé | Critère go / no-go | Statut |
|---|---|---|---|---|---|
| **F0** | Porte G0 : référence confirmée sur holdout + décontamination Nuit 7 | `H-20261004-02` / `H-20261004-04` | 1 nuit | ADOPT holdout (`pholdout_all`) | ✅ **VALIDÉ** (`H-20261004-04` ADOPT) |
| **F1** | A1–A4 : adaptateur ADK `llama-server`, `--jinja` (`gemma3n_tool_use.jinja`), parité | F0 | 2–3 j | Parité ±σ_AA ; tool-calls ≥ 95 % | ✅ **VALIDÉ** (`H-20261004-06` ADOPT : `ΔObjCat = +0,10` ; tool-calls natifs **100 % (24/24)** sur Gemma3n & Qwen2.5-7B) |
| **F2** | T2 sandbox code + T5 porte When2Call en `FunctionTool` | F1 | 1–2 j | +4 pts sur `dev_numeric` (T2) ; F1 décision ≥ 0,8 | ✅ **VALIDÉ** (`H-20261004-07` ADOPT : **`+4,08 pts`** sur `pdev_numeric`, `p = 0,0156` ; F1 When2Call = **0,923**) |
| **F2b** | T1 outil de recherche / connaissance locale sur `RESEARCH` (signal exploratoire Nuit 7) | F1, F2 | 1–2 j | ΔC ≥ +3,0 pts sur `pdev_research` (IC95 > 0) | 📋 **Hypothèse enregistrée** (`H-20261004-08`) |
| **F3** | Serveurs MCP simulés + FamilyBench-FR dev (≈ 96 tâches) + évaluateur | F1 | 4–5 j | Évaluateur déterministe testé ; G1 vert | ⏳ À suivre |
| **F4** | Itérations agent sur `family_dev` + étalonnage AppWorld / τ³ retail | F2, F3 | 1–2 nuits | Succès dev ≥ 70 % | ⏳ À suivre |
| **F5** | Application Android (push-to-talk, STT/TTS, LAN, confirmation) | F1 (A6) | 4–6 j | « Ajoute du lait » ≤ 3 s, WER ≤ 10 % | ⏳ À suivre |
| **F6** | Optimiseur de panier + correspondance produits (catalogues simulés) | F3 | 3–4 j | Écart ≤ 2 % de l'optimum | ⏳ À suivre |
| **F7** | Adaptateur navigateur pour une enseigne réelle (démo, arrêt avant paiement) | F6 + accord utilisateur | 2–3 j | 0 action irréversible sans confirmation | ⏳ À suivre |
| **F8** | Confirmation unique `family_holdout` + rapport final | F4–F6 | 1 nuit | ADOPT, ou rapport des limites | ⏳ À suivre |

## 7. Nœuds JTMS ajoutés

Le nœud `GOAL-TOOL-AUGMENTED-AGENT` (GOAL-5) du [JTMS](file:///Users/julienmiquel/PRIVATE/local-llm/output/2026-10-03_jtms_arbre_hypotheses_conclusions_pistes_moa.md) reçoit 4 pistes futures :

- **T6** : FamilyBench-FR ;
- **T7** : voix Android et passerelle Google Home ;
- **T8** : optimiseur de panier multi-enseignes ;
- **T9** : intégration ADK au-dessus de `llama-server`, avec tool-calling natif.

La feuille de route [`todo.md`](file:///Users/julienmiquel/PRIVATE/local-llm/todo.md) reçoit une **Phase 11**, conditionnelle et en fin de feuille de route.

## 8. Décisions attendues de l'utilisateur

1. **Priorité de la voix** : Android natif d'abord (recommandé), ou exploration Google Home d'abord ?
2. **Enseignes** à cibler pour la démonstration réelle (2 au maximum au départ) ?
3. **Cloud autorisé ?** Recherche web (T1), STT cloud en repli, simulateur d'utilisateur cloud pour τ³ / ToolSandbox.
4. **Démarrage** : attendre la porte G0 (recommandé), ou lancer F1 (ADK, sans risque pour la mesure) en parallèle ?
