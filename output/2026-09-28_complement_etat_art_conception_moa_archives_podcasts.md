# 📚 Complément à l'état de l'art sur la conception de MoA : apports des archives de podcasts Spotify Studio

**Date**: 2026-09-28

> Complète [2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md](2026-09-27_analyse_exhaustive_techniques_moa_rapide_apple_silicon.md) (appelé ici « le rapport du 27/09 »), en particulier son catalogue §4–§5 (techniques A1…I) et sa bibliographie §8.
> Source analysée : `~/Library/Caches/com.spotify.studio/.studio/artifacts` (archives des épisodes produits avec Spotify Studio, du 2 août au 26 septembre 2026).

---

## 0. Périmètre et méthode

- **Corpus** : 989 entrées, 2,7 Go.
  - 1 367 fichiers MP3 non transcrits : les scripts correspondants sont présents ; les épisodes sans script (`sov-*`, `phd-omni-ep3…7`, `h1…h4`, `ie1/2`) n'ont que des titres de chapitres.
  - **≈ 110 scripts** `.md` / `.txt` (≈ 1,1 Mo de texte) et 80 fichiers `*-chapters.json` / `*-timeline.json` / `sources.json`, qui contiennent les identifiants arXiv absents des scripts.
  - `20260926/` : copies à l'identique de rapports déjà présents dans `output/`.
  - `20260927/` : tournoi Co-Scientist déjà analysé dans [2026-09-27_analyse_tournoi_coscientist_slm_super_additif_gdkre.md](2026-09-27_analyse_tournoi_coscientist_slm_super_additif_gdkre.md).
- **Lecture** : six lectures intégrales en parallèle, par arc thématique :
  1. papiers MoA et juges ;
  2. lois et cours académique ;
  3. hybrides, infrastructure et service ;
  4. Co-Scientist, ARC et H-BG-ToT ;
  5. RSI, DEM et mémoire ;
  6. agentique, P≠NP, sagas et M10.

  Chaque élément a été confronté au catalogue et à la bibliographie du rapport du 27/09, puis au code du dépôt pour les chiffres « maison ».
- **Vérification des références** : **93 identifiants arXiv** interrogés le 2026-09-28 via l'API `export.arxiv.org` (titre, auteurs, date). Les 49 identifiants cités par les podcasts existent tous. Parmi les 44 références complémentaires proposées pendant l'analyse, une seule est fausse (voir §7).
  - **Existence ≠ fidélité** : plusieurs papiers réels sont décrits de façon inexacte dans les podcasts. Le §6 recense ces cas.

---

## 1. Résumé exécutif

1. **Les podcasts n'apportent aucun chiffre citable sur le dépôt.** Tous les scores « maison » viennent de rapports non probants (audit du 26/09), d'un jury local défaillant ou de métriques heuristiques. L'analyse révèle en plus **quatre défauts de mesure non encore documentés** (§2), dont un rapport « champion » absent de la liste de l'audit.
2. **Ils apportent en revanche une littérature 2025–2026 solide et directement pertinente**, absente du §8 du 27/09. Elle déplace le débat de « quelle topologie ? » vers « **y a-t-il une complémentarité exploitable, et où placer le calcul coûteux ?** » :
   - **plafond de co-défaillance β** : aucune politique qui renvoie la réponse d'un membre (routeur, vote, cascade) ne dépasse 1 − β, et ρ ne permet pas d'estimer β (Chen, arXiv:2606.27288) ;
   - **n_eff** : 9 juges valent ≈ 2 votes indépendants (Kohli, arXiv:2605.29800) ;
   - quand deux modèles se trompent, ils donnent la même mauvaise réponse **60 %** du temps, et les grands modèles sont les plus corrélés (Kim E., arXiv:2506.07962).
3. **Le vote et le consensus ne vérifient rien sur les tâches ouvertes.** Même à 25 fois le coût, l'agrégation par sondage n'apporte aucun gain constant, et la confiance auto-déclarée ne sert à rien (Denisov-Blanch, arXiv:2603.06612). **Délibérer fait pire que chaque modèle seul** (Kota, arXiv:2605.30802). Cela ferme davantage C1/C4 sur AlpacaEval et A6.
4. **Placer le calcul coûteux là où il peut changer la décision.** Ce principe est le plus actionnable pour Apple Silicon :
   - vérifier seulement les **votes pivots**, à marge d'une voix : tout le gain s'y concentre (Shu, arXiv:2608.06940) ;
   - n'escalader que sur **désaccord** (ABC, arXiv:2407.02348, qui fonde exactement l'architecture cible du §6.1 du 27/09) ;
   - n'appeler un arbitre qu'en cas de divergence (CLEV, arXiv:2503.08542).
5. **La performance mono de base prédit si la coordination aide**, avec un seuil de saturation (Kim Y. et al., *Nature Machine Intelligence*, 2026). Cela conforte le levier G1 : choisir le meilleur membre avant d'orchestrer.
6. **Deux corrections de conception du rapport du 27/09** :
   - **§6.1, étape 3** : la similarité d'embeddings ne détecte pas les contradictions. L'accord entre les k réponses doit se mesurer par implication bidirectionnelle (NLI) ou par égalité exacte, pas par cosinus ;
   - **F5** : le cache KV et le cache de préfixe ne se partagent **pas** entre modèles différents. `-np` et le cache de préfixe ne profitent qu'au **même modèle échantillonné k fois**, ce qui est un argument physique supplémentaire pour Self-MoA (A2) contre l'essaim hétérogène (A3).
7. **Vingt techniques nouvelles ou précisées** sont proposées pour le catalogue (§4). Les trois plus prometteuses pour franchir le seuil de rentabilité de 0,8 pt/s du §3.2 du 27/09 :
   - le **grand modèle édite le brouillon du petit**, avec décodage par recherche dans le prompt (A9) ;
   - la **sélection MBR / NLI sans appel LLM** dans un Self-MoA (C10) ;
   - la **cascade calibrée par prédiction conforme** (B8).

---

## 2. Rigueur : défauts de mesure révélés par l'analyse (à ne jamais citer)

| # | Constat | Preuve (code / fichier) | Action proposée |
|---|---|---|---|
| R1 | **`output/rapport_benchmark_final_champion_m10_tous_prompts_821.md` est fabriqué par construction**, mais il **n'est pas listé nommément** dans l'audit du 26/09 et n'a **pas de bandeau**. | `run_final_champion_all_prompts_benchmark.py` importe des modules classés CRITIQUE. `run_autonomous_10_loops_rsi_agent.py` : texte = préambule + **référence Alpaca** (L393-411) ; qualité = max(heuristique, cache baseline) ; cohérence long-form codée en dur (80/75 contre 100) ; branche Kepler déclenchée par `"iss"` / `"10000 km"` (L328-341). | Ajouter à la liste §3 de l'audit et poser le bandeau. ✅ **Fait le 2026-09-28** (accord du propriétaire de l'audit). |
| R2 | **Jury local « double » de l'ère Omni/Hyb** : DeepSeek-R1-1.5B renvoie la valeur de repli **80**, la réponse jugée est tronquée à **350 caractères** et gemma3n s'auto-juge. La « frontière ≈ 80 » et « l'écart entre juges de 1,75 » sont des artefacts. | `run_optimized_solutions_benchmark_100.py` L63-96 ; `run_async_omni_router_350_benchmark.py` L72-96 (`else 80.0`, `[:350]`). | Citer comme **contre-exemple** dans `moa-scientific-rigor`. |
| R3 | **Banc « serving » partiellement simulé** : TTFT = fraction fixe de la durée ; débit compté en mots pour une solution et en tokens pour les autres ; la « solution cache de préfixe » n'implémente aucun cache KV (sorties plus courtes) ; `stream=False`. | `run_serving_solutions_benchmark.py` L67-202 ; `prefix_cached_speculative_omni_moa.py` L152-189. | Ne pas citer « ×1,46 », « ×2,7 » ni « −32 % grâce au cache de préfixe ». |
| R4 | **Trio Topo (CoT2 / Master3 / Frontier2)** : métriques par mots-clés. La « co-défaillance 0,00 » de Master3 est un artefact : un seul ensemble est ajouté, donc `compute_co_failure_rate` renvoie 0. Frontier2 route sur le label de métadonnée `complexity == "low"` (fuite d'aiguillage). | `master_zero_cofailure_reflective_moa.py`, `frontier_specrouter_moa.py`. Familles déjà en F2 CRITIQUE dans l'audit (L40). | Déjà non probant ; précise le mécanisme. |

Autres incohérences relevées dans les récits :
- cosci_12 est présenté à la fois à 55,83 et à 97,67 « sur les mêmes 808 prompts » ;
- les « 6 catégories » sont 6 prompts canoniques (n = 1 par cellule) ;
- plusieurs erreurs arithmétiques : +3,9 au lieu de +3,09 ; 11,5 Go au lieu de 15,6 Go ; 12,37 s « mesurés » au lieu de 12,09 s calculés.

> [!NOTE]
> **Enseignement qualitatif utilisable, non chiffré.** Le fichier historique `output/official_alpaca_eval_predictions_topo_omni_01.json` (juge gemini-3.6-flash, hors harnais, non comparable) montre trois modes d'échec :
> - la route LONG_FORM renvoyait un **gabarit figé sans rapport avec la consigne** ;
> - la route CODE « AST + boucle de réparation R1 » **s'effondrait** devant un juge fort (documents d'architecture inventés, API inexistantes) ;
> - le routeur envoyait à tort des questions simples vers CODE.
>
> Le jury local masquait ces trois modes. Même mécanisme que les personas de `ref3` : **une route spécialisée mal déclenchée coûte plus cher que l'absence de routage.**

---

## 3. Apports de la littérature (références vérifiées, absentes du §8 du 27/09)

### 3.1 Limites théoriques de l'agrégation

| Réf. | Apport pour la conception | Statut |
|---|---|:---:|
| Chen J. 2026, *When Does Combining LMs Help? A Co-Failure Ceiling on Routing, Voting, and MoA Across 67 Frontier Models*, arXiv:2606.27288 | **β** = part des requêtes où tous les membres échouent ; exactitude ≤ 1 − β pour toute politique qui renvoie la réponse d'un membre ; ρ n'identifie pas β ; borne de Clopper-Pearson → **certificat du gain maximal avant d'entraîner un routeur**. β ≈ 0,052 (maths ouvertes), 0,079 (code jugé par exécution), 0,127 (GPQA-D en réponse libre) : la co-défaillance dépend du *format* de réponse. | 📗 |
| Kohli 2026, *Nine Judges, Two Effective Votes*, arXiv:2605.29800 | n_eff (Kish) d'un panel contre un modèle nul de Condorcet ; 9 juges ≈ 2 votes ; une meilleure agrégation ferme au plus 11 % de l'écart ; le meilleur juge seul ≥ le panel. | 📗 |
| Kim E. et al. 2025, *Correlated Errors in LLMs*, ICML 2025, arXiv:2506.07962 | 60 % d'accord dans l'erreur ; corrélation plus forte pour les modèles grands et précis, **même entre fournisseurs**. L'hétérogénéité ne garantit pas la décorrélation. | 📗 |
| Karge 2026, *Epistemic Filtering and Collective Hallucination*, arXiv:2602.22413 | Théorème du jury avec **abstention calibrée** : garanties non asymptotiques si chaque agent s'abstient sous un seuil de compétence. Simulations uniquement. | 📓 |
| Shu 2026, *Blind to the Pivotal Vote*, arXiv:2608.06940 | Les métriques d'indépendance agrégées manquent l'essentiel : **tout le gain de vérification se concentre sur les votes pivots** (+10,4 à +23,3 pts sur ces requêtes, ≈ 0 ailleurs). HumanEval+/MBPP+ : 82,44 → 85,62 % en appelant le signal sur 16,2 % des requêtes. | 📗 |
| Denisov-Blanch et al. 2026, *Consensus is Not Verification*, arXiv:2603.06612 | Sur les tâches non vérifiables, l'agrégation par sondage n'apporte aucun gain constant, même à 25 fois le coût, et amplifie les idées fausses partagées ; la pondération par confiance auto-déclarée est inutile. | 📗 (contre-indication) |
| Kim Y. et al. 2026, *Capable language models can outgrow the benefits of collaboration*, Nat. Mach. Intell., DOI:10.1038/s42256-026-01268-y | 260 configurations ; **la performance mono de base prédit** si la coordination aide ; seuil de saturation ; amplification d'erreur proportionnelle à la base. | 📗 |
| Kuai et al. 2026, *Auditing Behavioral Dependence and Induced Bias in LLM Judges*, arXiv:2604.07650 | Indices BEI / CIG d'enchevêtrement des erreurs ; repondérer les vérificateurs enchevêtrés : +3,5 pts d'exactitude face au vote majoritaire. | 📙 |
| Jamshidi et al. 2026, *Hallucination Cascade*, arXiv:2606.07937 | Sur des chaînes de 3 agents, le raffinement séquentiel **atténue** l'hallucination (0,422 → 0,272) mais **érode un peu l'exactitude factuelle** (0,789 → 0,769). Le podcast affirmait l'inverse. | 📙 |

### 3.2 Mécanismes d'agrégation et de sélection

| Réf. | Mécanisme | Statut |
|---|---|:---:|
| He C. et al. 2026, *Minority Sentinel*, arXiv:2606.29270 | Un classifieur **non LLM** (LightGBM) décide quand renverser la majorité, à partir d'une empreinte du débat ; précision de renversement de 81,2 %. Un juge LLM récupère plus de cas mais son gain net est négatif. | 📙 |
| Parulekar et al. 2026, *Reasoning Consensus*, arXiv:2607.27783 | Fusion des DAG d'étapes de plusieurs traces, pondérés par attestation indépendante ; égale ou dépasse la self-consistency **sur un seul modèle** à budget égal. | 📙 |
| Kota 2026, *Multi-Agent AI Oracle Systems*, arXiv:2605.30802 | Vote indépendant pondéré : +1,01 pt sur le meilleur mono. Délibération : ≈ −7 pts, sous chaque modèle seul. **N'auto-résoudre que les cas unanimes** : 97,87 % d'exactitude sur 47 % des questions. | 📗 |
| Bertsch et al. 2023, *It's MBR All the Way Down*, arXiv:2310.01387 | Sélection par **risque bayésien minimal** (centralité) : fonde une sélection sans appel LLM supplémentaire. | 📗 |
| Badshah et al. 2025, *CLEV*, arXiv:2503.08542 | Deux évaluateurs légers, un troisième seulement en cas de désaccord. Transposable à l'agrégation. | 📙 |
| Elgabry & Hamdi 2025, arXiv:2512.17630 | Vote doublement pondéré crédibilité (F1 de validation) × confiance ; 5 petits encodeurs > LLM 7B affinés (classification uniquement). | 📙 |

### 3.3 Cascades, routage et confiance

| Réf. | Apport | Statut |
|---|---|:---:|
| Kolawole et al. 2024, *Agreement-Based Cascading* (ABC), TMLR 2025, arXiv:2407.02348 | Escalade sur désaccord d'un ensemble exécuté en parallèle : **référence directe de l'étape 3 du §6.1**. | 📗 |
| Su J. et al. 2025, *CP-Router*, arXiv:2505.19970 | Routage LLM↔LRM par **prédiction conforme** + entropie. | 📗 |
| Angelopoulos et al. 2022, *Conformal Risk Control*, arXiv:2208.02814 | Calibre sur dev un seuil de cascade avec garantie de risque sur holdout. | 📗 |
| Gupta et al. 2024, *LM Cascades: token-level uncertainty*, arXiv:2404.10136 ; Kadavath et al. 2022, *P(True)*, arXiv:2207.05221 | Fondent une porte de confiance sur les log-probabilités (dont celles des premiers tokens). | 📗 |

### 3.4 Accélération et décodage collaboratif

| Réf. | Apport | Statut |
|---|---|:---:|
| Wang J. et al. 2025, *Speculative Chain-of-Thought* (SCoT), arXiv:2504.19095 | Un petit modèle rédige des brouillons de pensée ; le grand choisit et corrige. −48 à −66 % de latence (R1-Distill-32B). **Le podcast l'attribuait à tort à « Huang et al. ».** | 📗 |
| Fu J. et al. 2025, *Fast LLM Collaborative Decoding via Speculation* (CoS), arXiv:2502.01662 | Décodage collaboratif accéléré de 1,11 à 2,23 fois. **Le podcast l'attribuait à « Zhu et al. » et en déformait le contenu.** | 📗 |
| Fu J. et al. 2026, *Rethinking LLM Ensembling from the Perspective of Mixture Models* (ME), arXiv:2605.00419 | À chaque token, tirer **un** modèle selon les poids du mélange : équivalent en espérance à l'ensemble, et 1,78 à 2,68 fois plus rapide. Tokenizer commun requis. | 📙 |
| Wu H. et al. 2025, *SpecRouter*, arXiv:2505.07680 | Chaînes de modèles pour le décodage spéculatif multi-niveaux. Ce n'est **pas** un routeur de requêtes, contrairement à ce que dit le podcast. | 📙 |
| Elhoushi et al. 2024, *LayerSkip*, arXiv:2404.16710 ; Liu J. et al. 2024, arXiv:2406.03853 | Sortie anticipée + auto-spéculatif (F12/F6) ; nécessite des poids adaptés. | 📙 |
| Agrawal et al. 2024, *Sarathi-Serve*, arXiv:2403.02310 ; Zhong et al. 2024, *DistServe*, arXiv:2401.09670 | Préremplissage par morceaux / désagrégation. La désagrégation est **inapplicable sur une seule puce** ; seul le préremplissage par morceaux se transpose. | 📗 (hors de portée partielle) |
| Hu et al. 2021, *LoRA*, arXiv:2106.09685 ; Sheng et al. 2023, *S-LoRA*, arXiv:2311.03285 | Multi-LoRA sur un modèle de base unique (spécialisation sans multiplier les poids lus). | 📗 |

### 3.5 Vérification, correction et contrôle formel

| Réf. | Apport | Statut |
|---|---|:---:|
| Chen X. et al. 2023, *Self-Debug*, arXiv:2304.05128 ; Gou et al. 2023, *CRITIC*, arXiv:2305.11738 | Réessai informé par un **retour d'exécution ou d'outil exact**. C'est le mécanisme réel derrière les « sagas / compensations » des podcasts. | 📗 |
| Olausson et al. 2023, *Is Self-Repair a Silver Bullet?*, arXiv:2306.09896 | Gains de la réparation modestes et bornés : **limiter** la boucle. | 📗 |
| Chen B. et al. 2022, *CodeT*, arXiv:2207.10397 | Tests générés pour sélectionner parmi N candidats. | 📗 |
| Manakul et al. 2023, *SelfCheckGPT*, arXiv:2303.08896 ; Mündler et al. 2023, arXiv:2305.15852 | Détection d'auto-contradictions par échantillonnage / NLI : la « Grounding Pass » des podcasts. | 📗 |
| Willard & Louf 2023, *Outlines*, arXiv:2307.09702 | Décodage contraint par grammaire ; équivalent local : GBNF de llama.cpp. | 📗 |
| Chen S. & Li B. 2024, *Thought Rollback*, arXiv:2412.19707 | Corriger par **retrait** (retour à un état valide) plutôt que par ajout. | 📙 |
| Khati et al. 2026, arXiv:2601.19106 | Détection et correction déterministes, par AST, des hallucinations d'API dans le code (le podcast le datait à tort de 2021). | 📙 |
| Yoran et al. 2023, arXiv:2310.01558 | Filtre NLI du contexte récupéré (porte de pertinence RAG). | 📗 |

### 3.6 Diagnostic des échecs de systèmes multi-agents

| Réf. | Apport | Statut |
|---|---|:---:|
| Cemri et al. 2025, *Why Do Multi-Agent LLM Systems Fail?* (MAST), arXiv:2503.13657 | 14 modes d'échec en 3 familles : grille d'autopsie. Les libellés cités par `ep-dep2` sont paraphrasés ou inventés : utiliser le papier. | 📗 |
| Zhang S. et al. 2025, *Who&When*, ICML 2025, arXiv:2505.00212 ; Zhang G. et al. 2025, *AgenTracer*, arXiv:2509.03312 | Attribution automatique de l'étape fautive ; les meilleurs modèles de raisonnement y réussissent moins de 10 % du temps ; diagnostiqueur 8B entraîné sur des traces avec fautes injectées. | 📗 |
| Hirsch et al. 2026, *Who is the Agent to Blame?*, EMNLP 2026, arXiv:2608.24306 | **Fidélité locale par étage** (chaque agent est-il fidèle à *ses* entrées ?). Le « 84,7 % des erreurs vient de l'orchestrateur » concerne **un seul système** (AI-Q, recherche documentaire) et surtout des erreurs de citation : ne pas généraliser. | 📙 |
| Barke et al. 2026, *AgentRx*, arXiv:2602.02475 ; Albayaydh et al. 2026, arXiv:2607.05775 ; Qi et al. 2026, arXiv:2605.14892 | Localisation par contraintes d'étape ; synthèse des échecs outil / planification ; revue collaboration / attribution / auto-évolution. « Plus d'échafaudage n'améliore pas la fiabilité, et l'amplifie parfois. » | 📙 |

### 3.7 Optimisation automatique de workflows (famille H3)

- Zhang J. et al. 2024, *AFlow*, arXiv:2410.10762.
- Opsahl-Ong et al. 2024, *MIPRO*, arXiv:2406.11695.
- Wang Y. et al. 2025, *EvoAgentX*, arXiv:2507.03616.
- Yang C. et al. 2023, *OPRO*, arXiv:2309.03409.
- Novikov et al. 2025, *AlphaEvolve*, arXiv:2506.13131 (le podcast le date à tort de 2024).
- **DSPy, arXiv:2310.03714, vérifié ce jour** : retirer la mention « non vérifié » du §8.
- Contrepoint : Zenil et al. 2026, arXiv:2601.05280 : l'auto-amélioration sans synthèse symbolique plafonne (le podcast cite un titre inexact).
- Bibliothèques de compétences :
  - Wang G. et al. 2023, *Voyager*, arXiv:2305.16291 ;
  - Jin et al. 2026, *EXG*, arXiv:2605.17721.

  ⚠️ Même risque de mémorisation que H2 si la bibliothèque est construite à partir des suites d'évaluation.

### 3.8 Reformulation, sur-refus, juges et pilotage

- **Reformulation avant génération** :
  - Zheng H. S. et al. 2023, *Step-Back*, arXiv:2310.06117 ;
  - Deng et al. 2023, *Rephrase and Respond*, arXiv:2311.04205.

  Ce sont les vrais équivalents du « recadrage d'intention » et du « générateur d'hypothèses » des podcasts.
- **Mesurer le sur-refus** avant de le traiter :
  - Röttger et al. 2023, *XSTest*, arXiv:2308.01263 ;
  - Cui et al. 2024, *OR-Bench*, arXiv:2405.20947.
- **Biais des juges de type raisonnement** : Wang Q. et al. 2025, arXiv:2504.09946. Les marqueurs de raisonnement (« wait, let me think ») gonflent la note, et un biais de position favorise les dernières options.
- **Pilotage d'activations** :
  - Turner et al. 2023, *ActAdd*, arXiv:2308.10248 ;
  - contre-preuve : Venkatesh et al. 2026, *Non-Identifiability of Steering Vectors*, arXiv:2602.06801.
- Fondation CoT absente du §8 : Wei et al. 2022, arXiv:2201.11903.
- Essaims dans l'espace des poids : Feng S. et al. 2024, *Model Swarms*, arXiv:2410.11163 (variante de G3).

---

## 4. Techniques nouvelles ou précisées : ajouts proposés au catalogue §5

Légende du rapport du 27/09 :
- 📗 = démontré dans la littérature ; 📙 = démontré avec réserves ou hors contexte ; 📓 = théorique ; 🔬 = à démontrer dans le dépôt.
- Niveaux d'impact du §6 : 1 = très élevé … 4 = faible / incertain.

| Code | Technique | Mécanisme | Littérature | Dépôt | Niveau proposé | Hypothèse falsifiable (à pré-enregistrer) |
|---|---|---|:---:|:---:|:---:|---|
| **C7** | **Certificat de complémentarité β / n_eff avant de construire** | Calculer sur les runs existants la part « tous faux » (au seuil de qualité choisi), n_eff et la borne de Clopper-Pearson sur 1 − β. Généralise la borne oracle du §3.2. | 📗 | 🔬 (**0 calcul GPU** : données `ref1/ref2/ref3`) | **1** | « Sur s808, 1 − β(3B, 27B) ne dépasse le 27B seul que de moins de σ » → alors aucun routeur ni vote entre ces deux modèles ne peut gagner en qualité. |
| **J-a** | **Fidélité locale par étage** | Pour chaque run MoA, comparer la sortie finale au meilleur brouillon (l'agrégateur dégrade-t-il ?) et classer les pertes selon MAST. | 📙 | 🔬 (réponses déjà journalisées) | **1** | « Dans ≥ 50 % des pires régressions de `ref3`, la perte naît à l'étage routage / persona, pas au générateur. » |
| **A9** | **Le grand modèle édite le brouillon du petit + décodage par recherche dans le prompt** | Le 3B rédige ; le 27B reçoit le brouillon et le corrige. La sortie recopie une large part du brouillon, donc un taux d'acceptation élevé en `--lookup` / n-grammes. SCoT en est la version « pensée ». | 📗 (SCoT) / 📓 (combinaison) | 🔬 | **2** | « Latence ≤ 0,5 × 27B seul, avec ΔQ ≥ −2 pts sur dev92 » : vise le seuil ×2,3 du §3.2. |
| **C10** | **Sélection MBR sans appel LLM** dans un Self-MoA | Choisir la réponse la plus centrale parmi k (similarité ou implication), avec arrêt anticipé dès que deux réponses concordent. | 📗 | 🔬 | **2** | « MBR ≥ USC en qualité à −1 appel, et > aléatoire de 2σ, sur Self-MoA k = 4 » (étape E3 du 27/09). |
| **B7** | **Accord par implication bidirectionnelle (NLI)**, pas par cosinus | Regroupement sémantique à la Kuhn 2023 ; le cosinus confond « restreint » et « incite ». **Corrige le §6.1, étape 3.** | 📗 | 🔬 | **2** (inclus dans E3/E4) | « Le signal NLI prédit mieux l'erreur que le cosinus (AUROC) sur dev. » |
| **B8** | **Seuil de cascade calibré par prédiction conforme** | Calibration sur dev, garantie de risque sur holdout (CP-Router, Conformal Risk Control). | 📗 | 🔬 | **2** (dans E4) | « Taux d'erreur du chemin court ≤ α fixé, observé sur holdout60. » |
| **C8** | **Vérification ciblée des votes pivots** | N'appeler le vérificateur ou l'étage fort que si la marge du vote est d'une voix ou si les k réponses divergent. | 📗 | 🔬 | **2** (sous-ensemble vérifiable, E5) | « ≥ 80 % du gain de vérification obtenu pour ≤ 30 % des appels. » |
| **D8** | **Retour d'exécution exact réinjecté, boucle bornée** | Traceback ou test échoué renvoyé tel quel, 1–2 réessais au plus (Self-Debug, CRITIC, Olausson). | 📗 | 🔬 | **2** (E5) | « Sans réessai < réessai à l'aveugle < réessai avec traceback (McNemar) sur la tranche code. » |
| **B9** | **Confiance pré-génération** | Log-probabilités des premiers tokens du meilleur membre (`n_probs` de llama-server) pour décider fast-path ou escalade. | 📗 | 🔬 | 3 | « AUROC ≥ 0,7 pour prédire Q < 60 sur dev. » |
| **F13** | **Recouvrement du préremplissage de l'agrégateur et du décodage des proposeurs** | Diffuser les propositions au fil de l'eau ; préremplir `système + question + proposition 1` pendant que les autres décodent (préremplissage limité par le calcul, décodage par la bande passante). | 📓 | 🔬 | 3 | « −20 % de latence de bout en bout d'un MoA k = 3 à qualité identique. » Risque de contention (F8). |
| **D7** | **Correction par retrait** (troncature au dernier état valide + journal des conflits) | Quasi gratuite avec le cache de préfixe. | 📙 | 🔬 | 3 | « Même exactitude que la régénération complète, à ≤ 0,6 × sa latence. » |
| **D9** | **Décodage contraint (GBNF)** pour les formats imposés | Sortie valide par construction (JSON, SQL, code). | 📗 | 🔬 | 3 | « 0 sortie invalide, surcoût de latence < 5 %. » |
| **C9** | **Abstention calibrée / renversement par classifieur léger** | Compétence par catégorie estimée sur dev (jamais auto-déclarée) ; renversement de majorité décidé par un modèle non LLM. | 📙 | 🔬 | 3 | Réponses exactes uniquement ; entraînement sur dev (G3). |
| **B10** | **Reformulation avant génération** (Step-Back / RaR ; anti-sur-refus) | Réécrire l'énoncé, avec contrôle de fidélité par NLI. | 📙 | 🔬 | 4 | Mesurer d'abord le sur-refus : les refus du dépôt viennent surtout des personas (B6). Risque de dérive d'instruction. |
| **A10** | **Reasoning Consensus (fusion de DAG d'étapes)** | Voir §3.2. | 📙 | — | 4 | Coût d'extraction élevé pour des SLM. |
| **F14** | **Ensemble au niveau du token (ME) / CoS** | Voir §3.4. | 📙 | — | 4 | Tokenizer commun et modèles résidents requis ; sans intérêt pour un Self-MoA pur. |
| **F15** | **Multi-LoRA sur un modèle de base** | `--lora` avec échelle réglée à l'exécution ; spécialisation sans lire d'autres poids. | 📗 | — | 4 (après G2) | — |
| **G4** | **Vecteurs de contrôle** (`--control-vector` de llama.cpp) à la place des personas | Style ou domaine piloté sans surcoût de latence. | 📙 | — | 4 | Identifiabilité contestée (arXiv:2602.06801). |
| **J-b** | **SPRT de Wald + attribution de Shapley par ablations** | Arrêt séquentiel pré-planifié sur `dev*` ; attribuer ΔQ à n ≤ 4–5 composants par ablations combinatoires. | 📗 | 🔬 | méthode | Complète `moa-test-protocol`. Ne jamais commencer par canonical8 (contaminé). |
| **H4** | **Robustesse d'orchestration** | Validation aux frontières, conditions de terminaison objectives, disjoncteur, moniteur de boucle **externe**, purge des balises `<think>` et des métadonnées de route entre étages (« étanchéité contextuelle »). | 📙 | ⚠️ partiel | garde-fou | À ajouter aux garde-fous du §6.1-7. |

---

## 5. Corrections et précisions à apporter au rapport du 27/09

1. **§6.1, étape 3 (signal de confiance)** :
   - remplacer « similarité sémantique » par **égalité exacte (réponses courtes) ou implication bidirectionnelle (texte libre)** ;
   - citer ABC (arXiv:2407.02348) comme fondement de la cascade à accord ;
   - rappeler Denisov-Blanch : sur les tâches ouvertes, l'accord ne vaut pas vérification. Il sert à **décider de l'escalade**, pas à certifier la réponse.
2. **F5 (cache de préfixe)** : ajouter que le cache KV **n'est pas partageable entre modèles différents**. `-np` + cache de préfixe favorisent structurellement A2 (Self-MoA) par rapport à A3.
3. **A6 (débat)** : preuve négative supplémentaire (Kota : délibération ≈ −7 pts, sous chaque modèle seul). Envisager le passage au niveau 0 pour les proposeurs de même taille.
4. **C1 / C4 sur AlpacaEval** : ajouter la contre-indication de Denisov-Blanch ; réserver le vote aux réponses exactes et investir dans D1/D2 (vérificateurs externes).
5. **C6 (co-défaillance)** : remplacer ρ par β (Chen) et n_eff (Kohli) comme mesures de référence ; citer Kim E. 2025 (corrélation accrue chez les grands modèles).
6. **G1 (meilleur membre)** : appui supplémentaire, le seuil de saturation de Kim Y. (Nat. Mach. Intell. 2026).
7. **A1 (couches séquentielles)** : le raffinement séquentiel atténue l'hallucination mais érode les faits (arXiv:2606.07937). Les réussites se composent mal (0,9¹⁰ ≈ 35 %) : **profondeur ≤ 2**.
8. **§8** : retirer « non vérifié » pour DSPy ; ajouter la bibliographie du §3 ci-dessus.
9. **Loi d'Amdahl du MoA** : c'est le décodage de l'agrégateur qui domine. Paralléliser les proposeurs ne suffit pas ; il faut plafonner ou accélérer la sortie de l'agrégateur (E3, A9). Ce n'est qu'un indice : latences murales réelles mais n = 10, sous Ollama.

---

## 6. Erreurs des podcasts à ne pas propager

| Affirmation des podcasts | Correction |
|---|---|
| « JTMS de de Kleer (1984) » | JTMS : Doyle 1979 ; ATMS : de Kleer 1986 |
| Self-MoA = un modèle qui joue plusieurs rôles (`ep-hypo`) | Self-MoA = plusieurs échantillons du meilleur modèle, **sans persona** |
| « 100 jurés à 51 % → plus de 90 % » (Condorcet) | ≈ 0,54–0,58 ; il faut ≈ 4 000 jurés pour 90 % |
| SCoT de « Huang et al. », CoS de « Zhu et al. », avec un contenu déformé | Wang J. et al. (2504.19095) ; Fu J. et al. (2502.01662), qui traite de vitesse et non de diversité d'erreurs |
| STP et LeanAgent : « prouveur et vérificateur aux erreurs disjointes » | STP : un seul modèle, conjectureur et prouveur ; LeanAgent : apprentissage par curriculum |
| *Hallucination Cascade* : amplification | Atténuation mesurée (0,422 → 0,272) |
| 84,7 % des erreurs viennent de l'orchestrateur, en général | Un seul système (AI-Q), surtout des erreurs de citation |
| SpecRouter = routeur sémantique de requêtes | Chaînes de modèles pour le décodage spéculatif |
| arXiv:2601.19106 « papier de 2021 » | Janvier 2026 (Khati et al.) |
| ReAct « 95 % HumanEval, 75,9 WebShop » | Chiffres de LATS (arXiv:2310.04406) |
| arXiv:2106.04499 (Shapley Monte Carlo), 1304.2353 (JTMS gradué) | Hors sujet : Hindsight Credit Assignment ; correction de systèmes à règles |
| SWARM+ (2603.19431) = mémoire d'agents LLM | Ordonnancement de workflows scientifiques (agents non LLM) |
| PACELC « de Brewer 2012 » ; CAP « à l'USENIX » | PACELC : Abadi (2010/2012) ; CAP : keynote PODC 2000 |
| LangGraph « le framework de Google » ; e-graphs « dans LLVM » ; A2A « v1.0.0 en 2025 » ; « AutoGen v2 » | LangChain ; Cranelift (aegraphs), pas LLVM ; v0.3 mi-2025 ; AutoGen v0.4 |
| AlphaEvolve « 2024 », Weak-to-Strong « 2025 », Self-critiquing « 2025 » | 2025, 2023, 2022 |
| « Un bon agrégateur gagne 5 à 10 points sur le meilleur proposeur » (`ep-qwen38`) | Contredit par Self-MoA et par le dépôt (`ref3` : −12,6 face au 27B seul sur s808) |
| KV-cache « 20–40 % gaspillés » avant PagedAttention | ≈ 60–80 % gaspillés (seuls 20,4–38,2 % sont utilisés) |

Deux références de podcast que l'analyse avait jugées suspectes sont en fait confirmées :
- « Chen 2026, co-défaillance ≈ 5 % en maths, ≈ 12 % en sciences de niveau doctorat » correspond à arXiv:2606.27288 (β = 0,052 et 0,127) ;
- CLEV existe (arXiv:2503.08542, Findings IJCNLP-AACL 2025).

---

## 7. Références non identifiées ou invérifiables (ne pas citer)

- *Efficient Mixture-of-Agents Serving via Tree-Structured Routing, Adaptive Pruning, and Dependency-Aware Prefill-Decode Overlap* (`ep-a2a-mcp`) : l'identifiant proposé, arXiv:2410.15183, correspond à un article de topologie (nœuds sauvages). Le papier n'est **pas identifié**. Son idée est reprise en F13 comme hypothèse du dépôt, pas comme résultat publié.
- SAFARI ; OpenAgentFlow / AgentDojo-Traj ; « assurance pré-déploiement par ontologies (juin 2026) » ; « Sun et al. 2025, routage sémantique hiérarchique » ; « Chen 2025, β réduit de 1–2 pts » ; « équipe française 2024, jury de LLM » ; « AWS Agentic AI Lens 2026 » ; « Entropy Token Budgeter, arXiv:2506.09396 » (cité dans le code, non vérifié).
- Trois descriptions **brodées** par les podcasts sur des papiers réels : les trois signaux du méta-classifieur de Minority Sentinel ; la taxonomie en 3 familles attribuée à Pignatelli et al. ; l'indice de fiabilité attribué à la Logique des preuves d'Artemov.

---

## 8. Actions proposées pour le dépôt

1. **Audit** : ajouter `rapport_benchmark_final_champion_m10_tous_prompts_821.md` (et `benchmark_final_champion_m10_all_821_prompts.json`) à la liste « non probant » de [rapport_audit_fuites_reponses_2026-09-26.md](rapport_audit_fuites_reponses_2026-09-26.md), avec bandeau. ✅ **Fait le 2026-09-28.**
2. **Hypothèses à pré-enregistrer** (`research_journal.py add`), par ordre de rendement :
   - C7 et J-a (**sans calcul GPU**, sur `ref1…ref4`) — ✅ **pré-enregistrées le 2026-09-28** : `H-20260928-01` (C7, **exécutée et soutenue (`ADOPT`) le 2026-09-28** : $\Delta_{\text{oracle}}(70) = 1,11\,\%$ [IC95 % : 0,51 % ; 2,10 %] < 3 pts, gain continu $+1,04\text{ pt}$, $\beta = 13,86\,\%$, $n_{\text{eff}}(2) = 1,46$ — voir [le certificat C7](2026-09-28_certificat_complementarite_c7_s808.md)) et `H-20260928-02` (J-a, part des 50 pires régressions de `ref3` dues au routage vers le 3B, seuil 50 %) ;
   - A9 ;
   - C10 + B7 (dans E3) ;
   - B8 (dans E4) ;
   - D8 + C8 (dans E5).
3. **Skills** :
   - `moa-scientific-rigor` : exiger que les traces de raisonnement soient retirées des sorties avant jugement et que l'ordre des réponses soit permuté (biais des juges LRM, arXiv:2504.09946) ; ajouter les contre-exemples R2 à R4 ;
   - `moa-test-protocol` : SPRT pré-planifié et attribution de Shapley par ablations sur `dev*` ;
   - `moa-research-loop/references/empirical_learnings.md` : enregistrer les défauts R1 à R4 et les corrections du §5.

---

## 9. Sources

- Archives : `~/Library/Caches/com.spotify.studio/.studio/artifacts/` — scripts `les-papiers-ep1…3`, `ep4-papiers`, `ep-moa3…5`, `ep3-moa`, `moa-ep2/3`, `ep-essaim`, `ep-judge1/2`, `lpb-ep5`, `law1…4`, `phd-ep3…7`, `phd-omni-ep1/2`, `cours-academique-agentique-progression-monotone`, `hybrid-ep1…4`, `infra-ep1/2`, `serving-ep`, `optim-ep`, `omni01-spec`, `ep-omni1…3`, `ep-omni-gen1/2`, `ep-dep1/2`, `arc-cosci/ep1…7`, `cosci11`, `ep-cosci12`, `hbgtot-ep1…7`, `hbgtot-eval`, `ep-arc1…3`, `ep-validation`, `ep-troisiemevoie`, `ep-synthese`, `ep-rsi-01…09`, `ep-dem-01…06`, `ep-mem3`, `ep-memoire-agents`, `ep-hc`, `ep-hypo`, `ep-pnp`, `ep-saga`, `ep-sesa`, `ep-cap`, `ep-long`, `ep-m10`, `ep-lesnb-04`, `ep-a2a-mcp`, `ep-agentique4`, `ep-qwen38`, ainsi que les fichiers `*-chapters.json`, `*-timeline.json` et `sources.json`.
- Vérification bibliographique : API `export.arxiv.org`, 2026-09-28 (93 identifiants).
- Dépôt : `run_final_champion_all_prompts_benchmark.py`, `run_autonomous_10_loops_rsi_agent.py`, `run_serving_solutions_benchmark.py`, `run_optimized_solutions_benchmark_100.py`, `run_async_omni_router_350_benchmark.py`, `local_llm_adk/architectures/{prefix_cached_speculative_omni_moa,master_zero_cofailure_reflective_moa,frontier_specrouter_moa,cosci2_top10_architectures,hbg_tot_dialectical_tree_moa}.py`, `output/official_alpaca_eval_predictions_topo_omni_01.json`, [2026-09-28_rapport_comparatif_4_references_stables_808_2026-09-28.md](2026-09-28_rapport_comparatif_4_references_stables_808_2026-09-28.md), [2026-09-27_baseline_architecture_moa_tests_propres.md](2026-09-27_baseline_architecture_moa_tests_propres.md).
