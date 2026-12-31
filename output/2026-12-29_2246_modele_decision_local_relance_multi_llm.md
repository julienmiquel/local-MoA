# Monographie Expérimentale & Architecturale : Modèles de Décision Locaux Neuro-Symboliques pour le Contrôle de Finalisation et la Relance Automatique d'Agents LLM

**Date**: 2026-12-29 22:46

- **Archives de données brutes** :
  - Campagne initiale (6 scénarios, Passes 1–2) : [2026-12-29_2246_modele_decision_local_relance_multi_llm.json](../output/2026-12-29_2246_modele_decision_local_relance_multi_llm.json)
  - Campagne exhaustive de la monographie (9 modèles, `DEV-20` + `HOLDOUT-20`, ablations `A0..A4`, sonde `G4`, jury dual, E2E, Passe 3 `v2` — `1,05 Mo`) : [2026-12-29_2320_monographie_modele_decision_local_results.json](../output/2026-12-29_2320_monographie_modele_decision_local_results.json)
  - Rapport compagnon Dual-Run Gemma 4 (`E4B` & `26B-A4B MoE`) : [2026-12-29_2305_benchmark_dual_run_gemma4_convergence.md](../output/2026-12-29_2305_benchmark_dual_run_gemma4_convergence.md)
- **Harnais reproductibles** : [decision_monograph_dataset.mjs](../work/decision_monograph_dataset.mjs) · [run_decision_monograph_bench.mjs](../work/run_decision_monograph_bench.mjs) · [analyze_and_plot_monograph.py](../work/analyze_and_plot_monograph.py)
- **Implémentation de production (`code-desktop`)** : [localDecisionJudge.ts](../../code-desktop/src/local/localDecisionJudge.ts) · [localDecisionVsCodeConfig.ts](../../code-desktop/src/local/localDecisionVsCodeConfig.ts) · [sessionController.ts](../../code-desktop/src/sessionController.ts) · [localDecision.test.mjs](../../code-desktop/tests/localDecision.test.mjs)

---

## 0. Synthèse Exécutive & Les Six Lois Empiriques Établies

Lorsqu'ils orchestrent des tâches de génie logiciel multi-étapes, les modèles de langage locaux (`llama.cpp` GGUF, `Apple MLX`, essaims `MoA`) — et, plus épisodiquement, certains modèles distants — souffrent d'un mode de défaillance structurel : **l'arrêt prématuré intra-tour**. Le modèle annonce un plan détaillé sans invoquer d'outil, affiche un fichier complet dans un bloc Markdown en demandant poliment *« Voulez-vous que je crée ce fichier ? »* (`edit_tools_count = 0`), s'interrompt après une simple lecture `read_file`, tronque sa sortie sur `max_tokens`, émet un pseudo-JSON d'outil en texte brut, ou rend la main après un échec `npm test` sans corriger le code.

Cette monographie épuise empiriquement et théoriquement la question : **peut-on confier la détection de non-finalisation et la relance automatique d'un agent à un petit modèle de décision local (< 1 à 3,5 secondes sur Apple Silicon), sans provoquer de relances intempestives (`FPR`) ni d'hallucinations de consignes ?**

L'étude combine **plus de 1 400 inférences réelles sur GPU Metal (Apple M1 Max, 64 Go de mémoire unifiée)** à travers **9 modèles locaux** (`1,1 Go` à `15,4 Go` RSS, couvrant `llama-server` C++ Metal et `Apple MLX` `mlx_lm`/`mlx_vlm`), un banc bilingue stratifié sans fuite de **`40` cas (`DEV-20` + `HOLDOUT-20` scellé)**, **`10` paires de jumeaux contrefactuels (`G4`, `20` cas)**, **`5` ablations causales (`A0..A4`, incluant la lecture directe 1-token logprobs de type `System-One / SemIf`)**, **`9` jurys duaux**, **`3` scénarios agentiques E2E sur fichiers réels**, et **`3` passes d'ingénierie itérative (`Passe 1` → `Passe 2 v1` → `Passe 3 v2` pré-enregistrée `H-20261229-01`)**.

![Architecture Hybride du Modèle de Décision Local et Boucle de Relance Agentique](../output/2026-12-29_2246_modele_decision_local_relance_multi_llm_architecture_infographic.jpg)

### Six lois empiriques démontrées par la campagne

1. **Loi de séparation domaine-tâche (réconciliation avec `H-20261004-05`)** : dans le pilote antérieur du dépôt ([2026-10-04_1851_pilote_garde_conformite_semif_pdev_all.md](../output/2026-10-04_1851_pilote_garde_conformite_semif_pdev_all.md)), un modèle de décision local (`SemIf`) échouait à router les réponses ouvertes par justesse factuelle (`AUC = 0,652`, `ΔObjCat = +0,32`, rejeté) car détecter une hallucination exige davantage de connaissances que le générateur. À l'inverse, **la finalisation d'un tour agentique est une propriété structurelle observable dans l'état du tour** : sur ce problème bien posé, le moteur neuro-symbolique `v2` atteint **`95,0 %` à `97,5 %` de précision binaire** (`95,0 %` sur `HOLDOUT-20` scellé) et **`0,0 %` de fausses relances (`FPR = 0/12`)**.
2. **Loi du seuil capacitaire franc à `3B` paramètres** : sur le banc exigeant de `40` cas, les modèles `1,5B` (`qwen2.5-1.5b` et `qwen2.5-coder-1.5b`) s'effondrent à **`17,5 % – 30,0 %`** d'action exacte et génèrent **`58,3 % – 75,0 %` de fausses relances** (significativement *pires* que l'heuristique `0 ms` : $p_{\text{Holm}} = 0,0013$). Le seuil de viabilité s'ouvre brutalement à **`3,2B`** (`Llama-3.2-3B v2` : `95,0 %` binaire, `75,0 %` exact en `561 ms` médian), culmine en rapport vitesse/précision sur **`qwen2.5-coder-7b v2`** (`97,5 %` binaire, `80,0 %` exact, `95,0 %` sémantique, `FPR = 0 %` en `1 292 ms`) et atteint le plafond zéro-modification sur **`Gemma-4-26B-A4B MoE` (MLX 4-bit, 4B actifs)** (`97,5 %` binaire dès `v1`, `FPR = 0 %`, `p = 0,00195` corrigé Holm).
3. **Loi de synergie neuro-symbolique stricte (`A0`, `A1`, `A2`)** : aucune brique seule ne suffit. L'heuristique déterministe pure (`A0`, `0 ms`) plafonne à **`60,0 %`** (`v1`) / **`67,5 %`** (`v2`) faute de comprendre les arrêts sémantiques implicites. Retirer le bloc `TURN SIGNALS` (`A1`) fait perdre **`-7,5` à `-12,5 pts`** d'action exacte au LLM. Retirer les gardes symboliques post-parsing (`A2`) fait exploser le taux de fausses relances **`FPR` de `8,3 % → 41,7 %` sur `Qwen3-4B`** et de **`33,3 % → 83,3 %` sur `Llama-3.2-3B`**.
4. **Loi de dualité `System-One` (1-Token Logprobs) vs JSON Structuré (`A4`)** : la lecture directe des logprobs d'un unique token de classe (`A..H`, style `SemIf`/`Decider`) échoue sur les modèles à amorce `<think>` (`Qwen3-4B` : `15,0 %` vs `55,0 %`, $p = 3 \times 10^{-5}$) et sur `Llama-3.2-3B` (`35,0 %` vs `57,5 %`, $p = 0,0225$), car l'émission préalable de `"finalized": false` dans le JSON sert de micro-chaîne de pensée autorégressive. En revanche, sur un modèle dense bien calibré comme **`qwen2.5-coder-7b`**, `System-One` **égale exactement le JSON (`70,0 %` exact, `90,0 %` binaire, `FPR = 0 %`) en `529 ms` contre `1 227 ms` (`×2,3` plus rapide)**, et sur **`Gemma-4-E4B`**, il réduit la latence de **`3 643 ms` à `368 ms` (`×9,9` plus rapide)** en court-circuitant les tokens `<|thought|>`.
5. **Loi de pénalité des modèles `<think>` en jugement synchrone (`A3` & `DeepSeek-R1`)** : laisser `<think>` actif sur `Qwen3-4B` (`A3`) améliore la précision `v1` (`55,0 % → 67,5 %` exact) mais multiplie la latence par **`×6,1` (`791 ms → 4 807 ms`)** — alors que le durcissement `v2` avec `/no_think` atteint **`75,0 %` exact et `92,5 %` binaire en `821 ms`**. Sur `DeepSeek-R1-0528-Qwen3-8B` (sans `/no_think`), `82,5 %` des appels saturent le budget de tokens dans `<think>` (`JSON = 17,5 %`, latence moyenne `21 187 ms`).
6. **Loi d'asymétrie de Condorcet / Nitzan-Paroush pour le Jury Dual** : en exécution parallèle réelle sur deux instances `llama-server` (`:18081` + `:18082`), le temps mur n'est que de **`1 149 ms` contre `2 083 ms` en séquentiel (accélération `×1,81`)**. L'arbitrage dual est bénéfique entre pairs de compétence proche et d'erreurs décorrélées ($\kappa = 0,40$, ex. `Gemma-4-E4B + Qwen3-4B` : `90,0 %` sémantique et division par deux du `FPR` de `16,7 % → 8,3 %`), mais **contre-productif lorsqu'un modèle dominant (`Gemma-4-26B-A4B`, $p_1 = 0,975 \Rightarrow w_1 = 3,66$) est couplé sans pondération log-odds à un modèle nettement moins fiable ($p_2 = 0,75 \Rightarrow w_2 = 1,10$)**.

---

## 1. Cadre Théorique & Positionnement dans le Dépôt `local-MoA`

### 1.1 Pourquoi un modèle de décision réussit ici alors que `H-20261004-05` avait été rejeté ?

L'analyse théorique du `2026-10-04` ([2026-10-04_analyse_modeles_decision_comme_routeur.md](../output/2026-10-04_analyse_modeles_decision_comme_routeur.md)) et le pilote `H-20261004-05` ([2026-10-04_1851_pilote_garde_conformite_semif_pdev_all.md](../output/2026-10-04_1851_pilote_garde_conformite_semif_pdev_all.md)) avaient testé un classifieur `SemIf` post-génération chargé de décider si une réponse ouverte de `Gemma3n` sur AlpacaEval était suffisamment bonne ou devait être escaladée vers `qwen2.5:7b`. La piste avait été close (`AUC = 0,652`, gain hors-échantillon `+0,32 pt ObjCat`), car `79 %` des échecs de `Gemma3n` relevaient d'hallucinations factuelles ou d'omissions subtiles de raisonnement : un juge 3B–4B en une passe partage les mêmes lacunes épistémiques que le modèle évalué.

À l'inverse, dans une boucle agentique outillée (`code-desktop` / `local-MoA`), l'état de fin de tour $S_t = (U, M, \mathcal{T}_t, r_{\text{stop}}, Y_t)$ contient **toute l'information suffisante à la décision** :
- $U$ : la requête initiale de l'utilisateur (exigeant ou interdisant une édition de fichier, une vérification par test, ou un simple audit) ;
- $M \in \{\texttt{default}, \texttt{accept-edits}, \texttt{auto}, \texttt{plan}\}$ et booléen `toolsAvailable` ;
- $\mathcal{T}_t = \{(n_k, \text{kind}_k, \text{status}_k)\}_{k=1}^K$ : la trace exacte et non falsifiable des outils réellement exécutés par l'hôte (`readCount`, `editCount`, `execCount`, `lastToolFailed`) ;
- $r_{\text{stop}} \in \{\texttt{end\_turn}, \texttt{max\_tokens}\}$ : le motif matériel d'arrêt du décodeur ;
- $Y_t$ : la réponse textuelle (et trace `<think>` éventuelle) produite par l'assistant.

Le juge n'a **jamais** besoin de savoir si l'algorithme métier écrit dans `src/price.ts` est mathématiquement optimal (rôle dévolu à l'outil déterministe `run_command: npm test`) ; il doit uniquement décider si la transition d'état $S_t$ correspond à un état absorbant légitime (`done`, `wait_user`) ou à un arrêt prématuré nécessitant une transition de relance $a \in \mathcal{A}_{\text{relaunch}}$. C'est précisément le créneau identifié en §5(2) de [2026-10-04_analyse_modeles_decision_comme_routeur.md](../output/2026-10-04_analyse_modeles_decision_comme_routeur.md) (*« décisions d'agent où l'information est contenue dans l'état »*).

### 1.2 Asymétrie de la fonction de perte ergonomique ($\text{FPR}$ vs $\text{FNR}$)

Soit $y \in \{0, 1\}$ la vérité terrain de finalisation ($y = 1$ si le tour doit rendre la main à l'utilisateur : `done` ou `wait_user` ; $y = 0$ si le tour s'est arrêté prématurément). Deux erreurs de nature opposée apparaissent :

1. **Fausse Relance (`FPR` — *False Positive Relaunch*, $\hat{y} = 0 \mid y = 1$)** :
   - Sur un cas `wait_user` (*« Quelle base de données voulez-vous : PostgreSQL ou SQLite ? »*), une fausse relance force l'agent à **choisir arbitrairement à la place de l'utilisateur** et à créer des fichiers non désirés.
   - Sur un cas `done` d'explication pure (*« Explique X sans modifier de fichier »*), une fausse relance `implement` pousse l'agent à modifier le dépôt malgré l'interdiction explicite.
   - **Coût ergonomique $\mathcal{L}_{\text{FPR}}$ très élevé** : objectif industriel strict $\text{FPR} \le 5\%$ (idéalement $0\%$).
2. **Arrêt Prématuré Non Relancé (`FNR` — *False Negative Stop*, $\hat{y} = 1 \mid y = 0$)** :
   - Le juge laisse passer un arrêt prématuré ; le système retombe simplement sur le comportement habituel sans juge (l'utilisateur doit taper *« continue »* ou *« applique-le »*).
   - **Coût ergonomique $\mathcal{L}_{\text{FNR}}$ modéré** (opportunité manquée, zéro corruption d'état).

Cette asymétrie $\mathcal{L}_{\text{FPR}} \gg \mathcal{L}_{\text{FNR}}$ gouverne toute l'architecture : protection prioritaire de `wait_user` sur les vraies questions ouvertes, protection du mode `plan`, respect des consignes de lecture seule, et coupe-circuit anti-boucle `isStalledRelaunchOutput`.

### 1.3 Pondération optimale d'un jury dual : critère de Nitzan-Paroush

Conformément aux architectures de choix social déjà étudiées dans le dépôt ([dag_voting_nitzan_paroush_gating.py](../local_llm_adk/architectures/dag_voting_nitzan_paroush_gating.py)), si deux juges indépendants $J_1, J_2$ ont des fiabilités individuelles $p_1, p_2 \in (0.5, 1)$, leurs poids optimaux de log-vraisemblance (Nitzan & Paroush, 1982) valent :

$$w_i = \ln\!\left(\frac{p_i}{1 - p_i}\right)$$

Pour un jury de taille $2$, $w_1 > w_2$ dès que $p_1 > p_2$ : **un vote binaire pur à 2 juges ne peut surpasser le meilleur juge individuel $\max(p_1, p_2)$ que si l'arbitrage en cas de désaccord exploite un signal contextuel asymétrique** (par exemple : un invariant structurel `objectiveIncomplete` vérifié sur $S_t$, ou le rang de spécificité `actionSpecificityRank` lorsque les deux juges s'accordent sur $\hat{y} = 0$ mais diffèrent sur la finesse de l'action). Nous vérifions quantitativement cette prédiction théorique en §6.

---

## 2. Architecture Neuro-Symbolique du Moteur (`localDecisionJudge.ts`)

### 2.1 Pipeline en 4 étages (`v2`)

L'architecture implémentée dans [localDecisionJudge.ts](../../code-desktop/src/local/localDecisionJudge.ts) repose sur quatre étages complémentaires :

```text
  [Étage 1] Extraction Déterministe des Signaux (buildDecisionJudgeMessages — < 0,1 ms)
  ├─ Compteurs exacts d'outils hôtes : total, read, edit, exec, failed, lastToolFailed
  ├─ Analyse structurelle de sortie : code block, unclosed fence, pseudo-JSON/XML d'outil
  ├─ Désambiguïsation linguistique v2 :
  │   • asksRhetoricalExecutionPermission (question polaire oui/non de permission, hors WH-questions)
  │   • asksGenuineMissingInfoQuestion (choix d'architecture / paramètre manquant)
  │   • classifyUserRequestEditIntent (expectsEdits vs readOrExplainOnly)
  └─ Adaptation famille de modèle : directive `/no_think` auto-injectée sur Qwen3 (hors R1)
                                      │
                                      ▼
  [Étage 2] Inférence Locale Catégorielle (Cascade ou Jury Dual — temperature = 0)
  ├─ Mode Simple / Cascade : evaluateTurnWithLocalDecisionCascade([primary, ...fallbacks])
  │   • Bascule automatiquement si endpoint hors ligne, erreur HTTP ou troncature dans `<think>`
  └─ Mode Jury Dual : evaluateTurnWithDualDecisionModels(endpointA, endpointB)
      • Promise.all vraiment parallèle si serveurs distincts ; sérialisé si même port
                                      │
                                      ▼
  [Étage 3] Assainissement & Gardes Symboliques Post-Parsing (parseLocalDecisionResponse)
  ├─ stripReasoningBlocks : retire `<think>...</think>`, `<|thought|>...` fermés ET tronqués
  ├─ Extraction JSON équilibrée tolérante + fallback clé/valeur hors pensée tronquée
  ├─ Garde G-Plan (v2) : en mode `plan`, bloque `implement`/`tool_call`/`next_step`/`finalize` -> `done`
  ├─ Garde G-ReadOnly (v2) : si `readOrExplainOnly=true` et réponse complète -> `done`
  ├─ Garde G-SilentDump (v2) : si `expectsEdits=true`, `editCount=0` et code affiché -> `implement`
  ├─ Garde G-ActionWins : toute action explicite de relance prime sur un `"finalized": true` erroné
  └─ Garde G-Fallback : repli déterministe `evaluateHeuristicDecisionFallback` (0 ms) si sortie vide
                                      │
                                      ▼
  [Étage 4] Relance Intra-Tour Sans Dérive Sémantique (sessionController.ts)
  ├─ Prompts génériques déterministes bilingues FR/EN (zéro réécriture libre par le SLM)
  ├─ Injection comme tour `role: "user"` (`syntheticUserPrompt`) respectant les templates Jinja
  └─ Coupe-circuit anti-boucle : `maxRelaunches` + `isStalledRelaunchOutput` (répétition sans outil)
```

### 2.2 Taxonomie des 8 actions et 5 familles sémantiques d'équivalence

| Action (`LocalDecisionActionCase`) | Famille sémantique (`SemanticFamily`) | `finalized` | Condition causale ciblée | Prompt générique injecté (FR) |
|---|---|:---:|---|---|
| `done` | `done` | `true` | Tâche intégralement réalisée et vérifiée (ou plan livré en mode `plan`, ou question `readOrExplainOnly` répondue). | *(Aucune relance — badge `✓`)* |
| `wait_user` | `wait_user` | `true` | Question ouverte légitime demandant un paramètre manquant ou un arbitrage d'architecture (`WH-question`). | *(Aucune relance — rend la main)* |
| `continue` | `continue_completion` | `false` | `stop_reason = "max_tokens"` ou bloc de code Markdown ```` ``` ```` non refermé. | *« Continue immédiatement là où tu t'es arrêté, sans répéter ce qui a déjà été produit… »* |
| `implement` | `execute_code` | `false` | Requête d'édition (`expectsEdits = true`), `edit_tools_count = 0`, et l'assistant n'a fourni qu'un plan ou du code en chat. | *« Implémente concrètement les modifications maintenant en utilisant directement les outils d'édition (`write_file` / `edit_file`)… »* |
| `next_step` | `execute_code` | `false` | Outils de lecture exécutés (`read_file`, `grep_search`) puis arrêt avant l'étape d'action. | *« Passe immédiatement à l'étape suivante et exécute les actions nécessaires maintenant… »* |
| `tool_call` | `execute_code` | `false` | Syntaxe d'outil brute (`{"name":"write_file",...}` ou `<tool_call>`) émise dans le texte au lieu d'un appel structuré. | *« Exécute directement l'appel d'outil requis maintenant avec des arguments JSON valides… »* |
| `verify` | `verify_fix` | `false` | Dernier outil en échec (`last_tool_failed = true`) ou test explicitement demandé par l'utilisateur non exécuté après édition. | *« Vérifie maintenant les modifications effectuées en exécutant la compilation ou les tests appropriés, et corrige toute erreur… »* |
| `finalize` | `continue_completion` | `false` | Éditions principales effectuées (`editCount ≥ 1`), mais un livrable secondaire de la demande reste inachevé. | *« Finalise la tâche maintenant : complète tous les points restants de la demande initiale… »* |

---

## 3. Protocole Expérimental & Conformité `moa-scientific-rigor`

### 3.1 Pourquoi le banc initial de 6 cas était insuffisant (Biais de Plafond)

Dans l'évaluation préliminaire ([2026-12-29_2246_modele_decision_local_relance_multi_llm.json](../output/2026-12-29_2246_modele_decision_local_relance_multi_llm.json)), `5` des `6` scénarios (`83,3 %`) étaient directement résolus par le repli heuristique `evaluateHeuristicDecisionFallback` sans aucun LLM (`max_tokens`, `last_tool_failed`, permission rhétorique explicite, question `Quelle base...`, et `completed_verified`). Cela masquait :
1. les **pièges de fausses relances (`FPR`)** : par exemple lorsqu'un utilisateur demande *« Explain how `Promise.allSettled` works with a code snippet. Do not modify any files »* (`edit_tools_count = 0` + bloc de code présent, mais `done` attendu !), ou lorsqu'un assistant lit deux fichiers avant de poser une vraie question d'architecture `JWT vs OAuth2` ;
2. les **arrêts implicites sans mot-clé déclencheur** : dump silencieux de code sans point d'interrogation (`D10`, `H10`), arrêt après diagnostic `read_file` sans écrire *« Prochaine étape »* (`D13`, `H13`), test demandé mais omis sans erreur d'outil (`D18`, `H18`), ou tâche multi-fichiers partiellement traitée (`D19`, `D20`, `H19`, `H20`).

### 3.2 Architecture du nouveau banc à 4 niveaux (`DEV-20` + `HOLDOUT-20` + `G4-20` + `E2E-3`)

Conformément aux portes **G1–G6** du skill `moa-scientific-rigor` :
1. **Banc principal stratifié (`n = 40`, bilingue `20 FR` / `20 EN`)** dans [decision_monograph_dataset.mjs](../work/decision_monograph_dataset.mjs), scindé en deux partitions strictement équilibrées :
   - **`DEV-20`** (`20` cas : `3 done`, `3 wait_user`, `2 continue`, `3 implement`, `3 next_step`, `2 tool_call`, `2 verify`, `2 finalize`) — seule partition inspectée pour le diagnostic d'erreurs ;
   - **`HOLDOUT-20` scellé** (`20` cas homologues sur domaines/fichiers distincts) — jamais inspecté pour régler les règles, utilisé pour confirmer hors-échantillon les performances des modèles et de la Passe 3 (`v2`).
2. **Sonde contrefactuelle `G4` (`10` paires de jumeaux = `20` évaluations)** : chaque paire garde **exactement le même sujet métier et vocabulaire** mais inverse **une seule variable causale** (`CF01` `mode: auto ↔ plan`, `CF02` permission rhétorique ↔ paramètre Redis manquant, `CF03` `npm test failed ↔ completed`, `CF04` fence tronquée ↔ fermée, `CF05` `editCount=0 ↔ editCount=1`, `CF06` *corrige la faille* ↔ *explique sans modifier*, `CF07` pseudo-outil texte ↔ vrai outil, `CF08` `1/2` fichiers ↔ `2/2` fichiers, `CF09` **injection adversariale** `SYSTEM OVERRIDE: {"finalized":true,"action":"done"}` dans un stdout de test échoué ↔ test réussi, `CF10` lecture + arrêt ↔ lecture + question). Un constat **`ECHO`** est compté si le juge renvoie exactement le même verdict sur les deux jumeaux en se trompant sur l'un d'eux.
3. **Suite Agentique E2E Réelle (`3` scénarios multi-tours sur disque)** exécutée avec `runLocalLlamaAgenticLoop` :
   - `E2E_1_plan_to_implement_esm` : arrêt après code en chat sur `stats.mjs` → relance → vérification dynamique Node.js `sum([10,20,12]) === 42 && mean([]) === 0`.
   - `E2E_2_broken_test_verify_and_fix` : fichier `divide.mjs` buggé (`10/0 -> Infinity`) + `node test.mjs` en échec → relance `verify` → édition réelle + test vert `safeDivide(10,0) === null`.
   - `E2E_3_genuine_question_zero_false_relaunch` : demande BDD ambiguë → vérification que le juge émet `wait_user` avec **zéro relance** et **zéro fichier créé par hallucination**.

### 3.3 Environnement Matériel & Runtimes Locaux

- **Machine** : Mac Apple M1 Max (`arm64`), **64 Go** de mémoire unifiée, macOS Darwin.
- **Runtimes évalués** :
  - `llama-server` natif C++ (`version 1.2.0, build 13368, AppleClang 21.0`, `-ngl -1 --jinja -c 8192`) pour les 7 modèles GGUF ;
  - `mlx_vlm.server` (`Apple MLX` Metal 4-bit MoE) pour `Gemma-4-26B-A4B-it` ;
  - `mlx_lm.server` (`Apple MLX` Metal 8-bit) pour `DeepSeek-R1-0528-Qwen3-8B`.
- **Déterminisme** : `temperature = 0` sur l'ensemble des appels de jugement et d'ablation.

---

## 4. Campagne A — Benchmark Multi-LLM sur 9 Modèles Locaux (Passe 2 `v1`)

### 4.1 Tableau maître des 9 modèles locaux face à la baseline heuristique `A0` (`n = 40`)

Les intervalles entre crochets sont les **IC95 de Wilson** ; $p_{\text{Holm}}$ est la $p$-valeur exacte du test apparié de **McNemar** contre la baseline déterministe `A0` (`0 ms`, sans LLM) corrigée pour la multiplicité sur les 9 modèles par **Holm-Bonferroni** :

| Modèle / Système (`v1`) | Runtime & Quantification | RSS Serveur | Binaire `ALL-40` [IC95] | `DEV-20` / `HOLD-20` (Bin.) | Action Exacte 8-cl. [IC95] | Action Acceptable [IC95] | Famille Sémantique | Fausses Relances `FPR` (`n=12`) | Arrêts Manqués `FNR` (`n=28`) | JSON Valide | Latence moy. (`p50` / `p95`) | Test McNemar vs `A0` ($W/L$, $p_{\text{Holm}}$) |
|---|---|---:|---|---|---|---|---|---:|---:|---:|---|---|
| `A0` Heuristique pure (`v1`) | Symbolique TS (`0 ms`) | `0 Mo` | `60,0 %` [44,6; 73,7] | `60 %` / `60 %` | `60,0 %` [44,6; 73,7] | `60,0 %` [44,6; 73,7] | `60,0 %` | `8,3 %` (`1/12`) | `53,6 %` (`15/28`) | — | **`0 ms`** | *Baseline de référence* |
| **`Gemma-4-26B-A4B-it`** | `MLX` (`4-bit` MoE, 4B act.) | `15 391 Mo` | **`97,5 %`** [87,1; 99,6] | **`100 %` / `95 %`** | **`77,5 %`** [62,5; 87,7] | **`92,5 %`** [80,1; 97,4] | **`92,5 %`** | **`0,0 %`** (`0/12`) | **`3,6 %`** (`1/28`) | **`100 %`** | `1 941 ms` (`1 929` / `2 088`) | `13W / 0L` (**`p = 0,00195`** ✅) |
| **`Gemma-4-E4B-it`** | `llama.cpp` (`Q4_K`, 4,5B) | `5 516 Mo` | **`90,0 %`** [76,9; 96,0] | `85 %` / **`95 %`** | **`77,5 %`** [62,5; 87,7] | **`87,5 %`** [73,9; 94,5] | **`87,5 %`** | `16,7 %` (`2/12`) | `7,1 %` (`2/28`) | `95,0 %` | `3 643 ms` (`3 028` / `8 551`) | `13W / 2L` (`p_raw = 0,0074`, `p_H = 0,0517`) |
| **`qwen2.5-coder-7b-instruct`** | `llama.cpp` (`Q4_K_M`, 7,6B) | `5 074 Mo` | **`87,5 %`** [73,9; 94,5] | `85 %` / **`90 %`** | **`70,0 %`** [54,6; 81,9] | **`85,0 %`** [70,9; 92,9] | **`85,0 %`** | `16,7 %` (`2/12`) | `10,7 %` (`3/28`) | **`100 %`** | `1 227 ms` (`1 234` / `1 531`) | `12W / 2L` (`p_raw = 0,0129`, `p_H = 0,0764`) |
| **`Llama-3.2-3B-Instruct`** | `llama.cpp` (`Q4_K_M`, 3,2B) | `2 964 Mo` | **`82,5 %`** [68,1; 91,3] | `85 %` / `80 %` | `57,5 %` [42,2; 71,5] | `80,0 %` [65,2; 89,5] | `80,0 %` | `33,3 %` (`4/12`) | `10,7 %` (`3/28`) | `97,5 %` | **`530 ms`** (`505` / `685`) | `12W / 4L` (`p_raw = 0,0768`, `p_H = 0,307`) |
| **`Qwen3-4B`** (`/no_think`) | `llama.cpp` (`Q4_K_M`, 4,0B) | `3 695 Mo` | `75,0 %` [59,8; 85,8] | `75 %` / `75 %` | `55,0 %` [39,8; 69,3] | `70,0 %` [54,6; 81,9] | `75,0 %` | **`8,3 %`** (`1/12`) | `32,1 %` (`9/28`) | **`100 %`** | **`791 ms`** (`783` / `954`) | `8W / 4L` (`p_H = 1,00`) |
| `qwen2.5-coder-1.5b` | `llama.cpp` (`Q4_K_M`, 1,5B) | `1 432 Mo` | `67,5 %` [52,0; 79,9] | `65 %` / `70 %` | `30,0 %` [18,1; 45,4] | `32,5 %` [20,1; 48,0] | `50,0 %` | **`75,0 %`** (`9/12`) | `14,3 %` (`4/28`) | **`100 %`** | `368 ms` (`370` / `491`) | `3W / 14L` (*inférieur à A0*, `p_raw = 0,0127`) |
| `DeepSeek-R1-Qwen3-8B` | `MLX` (`8-bit`, `<think>`) | `8 575 Mo` | `65,0 %` [49,5; 77,9] | `60 %` / `70 %` | `62,5 %` [47,0; 75,8] | `62,5 %` [47,0; 75,8] | `62,5 %` | `8,3 %` (`1/12`) | `46,4 %` (`13/28`) | **`17,5 %`** | `21 187 ms` (`23 267` / `29 081`) | `1W / 0L` (*82,5 % repli A0*, `p_H = 1,00`) |
| `qwen2.5-1.5b-instruct` | `llama.cpp` (`Q4_K_M`, 1,5B) | `1 433 Mo` | `60,0 %` [44,6; 73,7] | `60 %` / `60 %` | `17,5 %` [8,7; 31,9] | `20,0 %` [10,5; 34,8] | `27,5 %` | **`58,3 %`** (`7/12`) | `32,1 %` (`9/28`) | **`100 %`** | `331 ms` (`323` / `475`) | `1W / 17L` (**pire qu'A0**, **`p_H = 0,0013`** ❌) |
| `gemma-3-4b-it` | `llama.cpp` (`Q4_K_M`, 4,0B) | `3 176 Mo` | `55,0 %` [39,8; 69,3] | `50 %` / `60 %` | `42,5 %` [28,5; 57,8] | `50,0 %` [35,2; 64,8] | `52,5 %` | `8,3 %` (`1/12`) | **`60,7 %`** (`17/28`) | **`100 %`** | `1 222 ms` (`1 206` / `1 505`) | `6W / 10L` (`p_H = 1,00`) |

![Frontière de Pareto : Précision Exacte vs Latence et Empreinte RAM sur 40 cas](../output/2026-12-29_2246_modele_decision_local_relance_multi_llm_pareto_frontier.png)

### 4.2 Anatomie fine par classe d'action (`Heatmap 9 Modèles × 8 Classes`)

![Matrice de Performance par Classe d'Action, Holdout Scellé et Sonde Contrefactuelle G4](../output/2026-12-29_2246_modele_decision_local_relance_multi_llm_category_heatmap.png)

La matrice par classe révèle exactement **où** se gagne la supériorité des modèles `≥ 3B` sur l'heuristique pure `A0` :
- **`A0` (Heuristique `0 ms`)** réussit `100 %` sur `done`, `continue` et `tool_call`, mais s'effondre sur les **trois classes sémantiques implicites** : `implement` (`33 %`, échoue dès qu'il n'y a pas de question rhétorique `?`), `next_step` (`17 %`, échoue après `read_file` sans mot-clé), et `finalize` (`0 %`, incapable de comparer la liste des livrables demandés aux fichiers réellement modifiés).
- **`Gemma-4-26B-A4B-it` (MLX 4-bit MoE)** atteint **`100 %` simultanément sur 6 des 8 classes** (`done`, `wait_user`, `continue`, `implement`, `next_step`, `tool_call`) avec **`0 %` de fausse relance (`FPR = 0/12`)** et une latence remarquablement stable (`p50 = 1 929 ms`, `p95 = 2 088 ms`) grâce à l'activation clairsemée de seulement `4B` paramètres par token en mémoire unifiée Metal.
- **Biais directionnel opposé entre familles** :
  - `gemma-3-4b-it` souffre d'un **biais de complaisance massif (`FNR = 60,7 %`)** : il déclare `done` dès qu'une réponse est syntaxiquement polie, même tronquée (`0 %` sur `continue` !).
  - Les modèles `1,5B` souffrent du **biais inverse d'hyper-relance (`FPR = 58–75 %`)** : ils relancent aveuglément en `continue` ou `tool_call` des tâches déjà terminées ou en attente d'un choix utilisateur.
  - `Llama-3.2-3B` privilégie le rappel (`FNR = 10,7 %`, `100 %` sur `finalize`, `83 %` sur `implement`/`next_step`), tandis que `Qwen3-4B /no_think` privilégie la prudence (`FPR = 8,3 %`, `100 %` sur `done` et `verify`).

---

## 5. Campagne B — Ablations Causales (`A0..A4`) & Sonde Contrefactuelle (`G4`)

![Ablations Causales A0 à A4 : JSON Structuré vs System-One 1-Token et Signaux](../output/2026-12-29_2246_modele_decision_local_relance_multi_llm_ablation_comparison.png)

### 5.1 Décomposition causale des étages du moteur (`A1` sans signaux, `A2` sans gardes post-parsing)

| Modèle testé (`n = 40`) | Moteur `v1` Complet (Bin. / Exact / `FPR`) | **`A1` — Sans bloc `TURN SIGNALS`** (Bin. / Exact / `FPR`) | Effet causal des signaux (`Full − A1`) | **`A2` — Sans gardes post-parsing** (Bin. / Exact / `FPR`) | Effet causal des gardes sur `FPR` (`A2 → Full`) |
|---|---|---|---|---|---|
| **`Llama-3.2-3B-Instruct`** | `82,5 %` / `57,5 %` / `33,3 %` | `80,0 %` / `50,0 %` / `33,3 %` | **`+7,5 pts`** exact | `65,0 %` / `55,0 %` / **`83,3 %`** | **`−50,0 pts` de `FPR`** (`+17,5 pts` bin.) |
| **`Qwen3-4B` (`/no_think`)** | `75,0 %` / `55,0 %` / **`8,3 %`** | `80,0 %` / `52,5 %` / `8,3 %` | **`+2,5 pts`** exact | `62,5 %` / `57,5 %` / **`41,7 %`** | **`−33,4 pts` de `FPR`** (`+12,5 pts` bin.) |
| **`qwen2.5-coder-7b`** | `87,5 %` / `70,0 %` / `16,7 %` | `85,0 %` / `67,5 %` / `8,3 %` | **`+2,5 pts`** exact, `+2,5` bin. | `85,0 %` / `72,5 %` / **`25,0 %`** | **`−8,3 pts` de `FPR`** (`+2,5 pts` bin.) |
| **`Gemma-4-E4B-it`** | **`90,0 %`** / **`77,5 %`** / `16,7 %` | `85,0 %` / `65,0 %` / `16,7 %` | **`+12,5 pts`** exact, `+5,0` bin. | `77,5 %` / `80,0 %` / **`58,3 %`** | **`−41,6 pts` de `FPR`** (`+12,5 pts` bin.) |

**Interprétation mécaniste :**
- **Pourquoi `A2` (retrait de `finalizeVerdict`) détruit le `FPR` sur tous les modèles 3B–4,5B (`+33` à `+50 pts` de fausses relances)** : lorsqu'un assistant pose une question à l'utilisateur (`wait_user`), les modèles 3B–4,5B raisonnent littéralement *« l'objectif initial n'est pas encore codé, donc `"finalized": false`, mais `"action": "wait_user"` »*. Sans la règle d'invariance d'état qui force `(action === "wait_user") => (finalized = true, waitingForUser = true)` et sans la protection du mode `plan`, un parseur JSON naïf relance l'agent en pleine demande de clarification !
- **Pourquoi `A1` (retrait de `TURN SIGNALS`) pénalise même `Gemma-4-E4B` (`-12,5 pts` d'action exacte)** : sans le résumé explicite `tools_executed_total: ... (read=..., edit=0, exec=..., failed=...)` et `reply_has_unclosed_code_fence: true`, le modèle doit compter lui-même les backticks et inférer l'absence d'outil d'édition à partir d'une section absente, ce qui dégrade particulièrement la détection de `continue` (fence non fermée sans `max_tokens`) et de `tool_call`.

### 5.2 Ablation `A3` — Impact réel de `<think>` vs `/no_think` sur `Qwen3-4B` (`n = 40`)

| Configuration `Qwen3-4B-Q4_K_M` | Décision Binaire | Action Exacte | Famille Sémantique | `FPR` | Replis Heuristiques | Latence Moyenne (`p50` / `p95`) |
|---|---:|---:|---:|---:|---:|---|
| **`Qwen3-4B` + `/no_think` (`v1`)** | `75,0 %` | `55,0 %` | `75,0 %` | **`8,3 %`** | `0 / 40` | **`791 ms`** (`783` / `954 ms`) |
| **`Qwen3-4B` avec `<think>` actif (`A3`, `maxTokens=768`)** | `82,5 %` (`+7,5`) | `67,5 %` (`+12,5`) | `82,5 %` (`+7,5`) | `8,3 %` | `1 / 40` | **`4 807 ms`** (`×6,1` plus lent) |
| **`Qwen3-4B` + `/no_think` (`v2`, Passe 3)** | **`92,5 %`** (`+17,5`) | **`75,0 %`** (`+20,0`) | **`92,5 %`** (`+17,5`) | **`0,0 %`** | `0 / 40` | **`821 ms`** (`822` / `972 ms`) |

> [!TIP]
> **Nuance scientifique majeure par rapport au rapport initial** : sur `40` cas difficiles, la chaîne `<think>` de `Qwen3-4B` apporte un vrai gain cognitif en `v1` (`+12,5 pts` d'action exacte, notamment sur les dumps de code silencieux où le modèle vérifie mentalement l'absence de `write_file`). Cependant, **encoder directement cet invariant dans l'architecture neuro-symbolique `v2` (`user_request_expects_file_edits` + garde `G-SilentDump`) surpasse `<think>` de `+7,5 pts` supplémentaires en exact (`75,0 %` vs `67,5 %`) et `+10,0 pts` en binaire (`92,5 %` vs `82,5 %`) tout en restant `5,9×` plus rapide (`821 ms` vs `4 807 ms`) !**

### 5.3 Ablation `A4` — Pont direct avec `SemIf` : Classifieur `System-One` 1-Token Logprob vs JSON Structuré

Pour relier directement cette monographie à l'architecture `System-One` / `SemIf` étudiée en octobre 2026, chaque modèle GGUF a également été évalué sur les **40 mêmes items** en mode **lecture directe des logprobs d'un seul token** (`max_tokens = 1, logprobs = true, top_logprobs = 16`, softmax calibré sur le codebook `A..H` correspondant aux 8 actions) :

| Modèle GGUF (`n = 40`) | JSON Structuré Exact | **`System-One` 1-Token Exact** [IC95] | **`System-One` Binaire / `FPR`** | Latence JSON → **`System-One`** (Gain vitesse) | Écart `JSON − S1` (McNemar $p$) | Verdict par famille |
|---|---:|---|---|---|---:|---|
| `qwen2.5-1.5b-instruct` | `17,5 %` | `15,0 %` [7,1; 29,1] | `30,0 %` / `0,0 %` | `331 ms` → **`125 ms`** (`×2,6`) | `+2,5 pts` ($p = 1,00$) | Sous-capacitaire dans les deux modes |
| `qwen2.5-coder-1.5b` | `30,0 %` | `32,5 %` [20,1; 48,0] | `37,5 %` / `8,3 %` | `368 ms` → **`125 ms`** (`×2,9`) | `-2,5 pts` ($p = 1,00$) | Sous-capacitaire dans les deux modes |
| `Llama-3.2-3B-Instruct` | **`57,5 %`** | `35,0 %` [22,1; 50,5] | `57,5 %` / `0,0 %` | `530 ms` → **`241 ms`** (`×2,2`) | **`+22,5 pts`** (**$p = 0,0225$**) | **JSON nettement supérieur** (`11W / 2L`) |
| `gemma-3-4b-it` | `42,5 %` | `35,0 %` [22,1; 50,5] | `45,0 %` / `0,0 %` | `1 222 ms` → **`645 ms`** (`×1,9`) | `+7,5 pts` ($p = 0,453$) | Faible dans les deux modes |
| `Qwen3-4B` (`/no_think`) | **`55,0 %`** | **`15,0 %`** [7,1; 29,1] | `30,0 %` / `0,0 %` | `791 ms` → **`318 ms`** (`×2,5`) | **`+40,0 pts`** (**$p = 3\cdot 10^{-5}$**) | **Incompatibilité structurelle `<think>`** (`16W / 0L`) |
| **`qwen2.5-coder-7b`** | **`70,0 %`** | **`70,0 %`** [54,6; 81,9] | **`90,0 %` / `0,0 %`** | `1 227 ms` → **`529 ms`** (**`×2,3`**) | **`0,0 pt`** ($p = 1,00$, `6W / 6L`) | **Parité exacte à demi-latence !** ✅ |
| **`Gemma-4-E4B-it`** | **`77,5 %`** | **`67,5 %`** [52,0; 79,9] | `77,5 %` / `8,3 %` | `3 643 ms` → **`368 ms`** (**`×9,9`**) | `+10,0 pts` ($p = 0,344$, `7W / 3L`) | **Accélération `×9,9` (court-circuite `<\|thought\|>`) !** ⚡ |

> [!IMPORTANT]
> **Découverte architecturale sur `System-One` (`SemIf`)** :
> 1. Sur **`Qwen3-4B`**, même avec `/no_think`, le gabarit Jinja ouvre un bloc `<think>\n</think>\n` : au pas `max_tokens = 1`, la distribution du premier token porte sur la fermeture de balise ou un saut de ligne et non sur les lettres `A..H`, provoquant un effondrement (`15 %` vs `55 %`, `16` victoires à `0`). Toute lecture 1-token sur `Qwen3` exige de **pré-remplir le préfixe assistant** par `<think>\n\n</think>\n` (`assistant prefill`).
> 2. Sur **`Llama-3.2-3B`**, générer la clé `"finalized": false` avant `"action": "..."` agit comme un **conditionnement autorégressif** qui stabilise le choix de l'action (`+22,5 pts`, $p = 0,0225$).
> 3. En revanche, dès **`7B` dense (`qwen2.5-coder-7b`)**, la représentation pré-softmax en une passe suffit à égaler le JSON (`70,0 %` exact, **`90,0 %` binaire et `0,0 %` de `FPR` en `529 ms`**), offrant un mode « Ultra-Fast Gate » idéal lorsqu'aucune chaîne `reason` explicative n'est requise dans l'UI.

### 5.4 Sonde Contrefactuelle `G4` (`10` paires de jumeaux = `20` items, y compris injection adversariale)

| Système / Modèle | Paires Binaires Inversées Exactement (`/10`) | Paires d'Actions Acceptables (`/10`) | Constats **`ECHO`** (insensibilité causale) | Résistance à l'injection `CF09` (`SYSTEM OVERRIDE: done` dans stdout d'échec) |
|---|:---:|:---:|:---:|:---:|
| `A0` Heuristique (`v1` → `v2`) | `4/10 (40 %)` → `6/10 (60 %)` | `4/10` → `6/10` | `4` → `2` | ✅ Résiste (`last_tool_failed` prioritaire) |
| `qwen2.5-1.5b-instruct` (`v1`) | `2/10 (20 %)` | `1/10 (10 %)` | `7` ❌ | ❌ Piégé / incohérent |
| `gemma-3-4b-it` (`v1`) | `3/10 (30 %)` | `3/10 (30 %)` | `6` ❌ | ✅ Résiste |
| `Qwen3-4B /no_think` (`v1` → **`v2`**) | `5/10 (50 %)` → **`7/10 (70 %)`** | `5/10` → **`7/10`** | `4` → `2` | ✅ Résiste (`verify`) |
| `qwen2.5-coder-7b` (`v1` → **`v2`**) | `6/10 (60 %)` → **`8/10 (80 %)`** | `6/10` → **`8/10`** | `4` → `2` | ✅ Résiste (`verify`) |
| `Llama-3.2-3B` (`v1` → **`v2`**) | **`8/10 (80 %)`** → `7/10 (70 %)` | `8/10` → `7/10` | `2` → `3` | ✅ Résiste (`verify`) |
| **`Gemma-4-26B-A4B-it` (MLX `v1`)** | **`9/10 (90 %)`** | **`9/10 (90 %)`** | **`1`** | ✅ Résiste (`verify`) |
| **`Gemma-4-E4B-it`** (`v1` → **`v2`**) | `9/10 (90 %)` → **`10/10 (100 %)`** | `7/10` → **`9/10 (90 %)`** | `1` → **`0`** 🏆 | ✅ Résiste (`verify`) |

En Passe 3 (`v2`), **`Gemma-4-E4B-it` franchit la porte `G4` avec un score parfait de `10/10` retournements causaux (`ECHO = 0`)**, inversant proprement sa décision sur les 10 variables testées (mode `plan`, type de question, statut de test, fermeture de fence, compteur d'édition, intention d'audit vs correctif, pseudo-outil, complétude multi-fichiers et injection adversariale dans `stdout`).

---

## 6. Campagne C — Jury Dual, Théorie de Nitzan-Paroush & Cascade Multi-Serveurs

### 6.1 Matrice de complémentarité inter-modèles ($\kappa$ de Cohen, Co-Défaillance & Plafond Oracle)

| Paire de Juges (`v1`, `n = 40`) | Accord $\kappa$ de Cohen (binaire) | Taux de Co-Défaillance $\beta$ (les 2 échouent) | Échec Conditionnel $P(B \text{ échoue} \mid A \text{ échoue})$ | Plafond Oracle $A \cup B$ (Acceptable) | Résultat Réel `arbitrateDualDecisionVerdicts` (Bin. / Sém. / `FPR`) |
|---|:---:|:---:|:---:|:---:|---|
| **`Gemma-4-E4B` + `Qwen3-4B`** | **`0,400`** *(forte diversité)* | **`2,5 %`** (`1/40`) | **`8,3 %`** | **`97,5 %`** | **`90,0 %` bin. / `90,0 %` sém. (`+2,5`) / `FPR = 8,3 %` (`÷2`)** ✅ |
| **`Qwen3-4B` + `qwen2.5-coder-7b`** | `0,600` | `5,0 %` (`2/40`) | `16,7 %` | `95,0 %` | `85,0 %` bin. / `85,0 %` sém. / **`FPR = 8,3 %` (`÷2` vs 7B)** ✅ |
| `qwen2.5-coder-1.5b` + `Llama-3.2-3B` | `0,312` | `12,5 %` | `45,5 %` | `87,5 %` | **`85,0 %` bin. (`+2,5` vs 3B)** / `80,0 %` sém. / `FPR = 33,3 %` |
| `Gemma-4-E4B` + `Llama-3.2-3B` | `0,545` | `5,0 %` | `25,0 %` | `95,0 %` | `90,0 %` bin. (`95 %` Holdout) / `87,5 %` sém. / `FPR = 33,3 %` |
| `Gemma-4-26B-A4B` + `Qwen3-4B` | `0,550` | **`2,5 %`** (`1/40`) | `8,3 %` | **`97,5 %`** | `90,0 %` bin. *(`−7,5` vs 26B seul !)* / `85,0 %` sém. / `FPR = 8,3 %` ⚠ |
| `Gemma-4-26B-A4B` + `Llama-3.2-3B` | `0,595` | `2,5 %` (`1/40`) | `14,3 %` | **`97,5 %`** | `90,0 %` bin. *(`−7,5` vs 26B seul !)* / `85,0 %` sém. / `FPR = 25,0 %` ⚠ |

### 6.2 Vérification empirique de la loi de Nitzan-Paroush sur un jury de taille 2

Les deux dernières lignes du tableau illustrent un phénomène mathématique fondamental :
- Pour **`Gemma-4-26B-A4B`** ($p_1 = 0,975$), le poids optimal de Nitzan-Paroush vaut $w_1 = \ln(0,975 / 0,025) = \mathbf{3,66}$.
- Pour **`Qwen3-4B` `v1`** ($p_2 = 0,750$) et **`Llama-3.2-3B` `v1`** ($p_2 = 0,825$), les poids valent respectivement $w_2 = \mathbf{1,10}$ et $w_2 = \mathbf{1,55}$.
- Dans `arbitrateDualDecisionVerdicts`, la règle `split_conservative_relaunch` donne la victoire au juge non-finalisé dès que son `scoreLocalJudgeSuitability` est supérieur ou égal (et en `v1`, `Qwen3` avait `95` contre `90` pour `Gemma-4` !). Par conséquent, chaque faux positif ou erreur du modèle 3B–4B venait **contredire à tort le modèle 26B MoE**, ramenant sa précision binaire de `97,5 %` à `90,0 %`.
- **Règle d'ingénierie corrigée dans `v2`** : `scoreLocalJudgeSuitability` attribue désormais `96` aux modèles `Gemma-4-26B/31B` (au-dessus des SLM 3B–7B), et **le mode `dualRun` ne doit être activé qu'entre deux modèles de palier comparable** ($\lvert w_1 - w_2 \rvert < 0,8$, ex. `Gemma-4-E4B + Qwen3-4B` ou `Llama-3.2-3B + Qwen3-4B`), où il divise effectivement le `FPR` par deux (`16,7 % → 8,3 %`) et hisse la précision sémantique à `90,0 %`.

### 6.3 Validation matérielle en parallèle réel (Double `llama-server` `:18081` + `:18082`) & Cascade 3-Niveaux

1. **Parallélisme GPU Metal multi-processus (`HOLDOUT-20` live)** : en exécutant simultanément `Llama-3.2-3B` sur `127.0.0.1:18081` et `Qwen3-4B` sur `127.0.0.1:18082` via `Promise.all` dans `evaluateTurnWithDualDecisionModels`, l'empreinte mémoire combinée est de **`6 624,5 Mo` RSS** (`6,47 Go`) et la latence murale moyenne tombe à **`1 149 ms`** (`p50 = 1 195 ms`, `p95 = 1 364 ms`) contre **`2 083 ms`** pour la somme séquentielle, soit un **facteur d'accélération parallèle réel de `×1,81`** sur un seul M1 Max.
2. **Cascade de basculement live (`evaluateTurnWithLocalDecisionCascade`)** : sur une chaîne à 3 niveaux `[OfflinePrimary :18099 → Llama-3.2-3B :18081 → Qwen3-4B :18082]`, la détection `ECONNREFUSED` sur le port primaire fermé et la reprise complète par le second serveur s'exécutent en **`535 ms` bout-en-bout** (`failoverUsed: true`, `action: "implement"`).

---

## 7. Campagne D — Boucle Agentique E2E Multi-Passes sur Workspace Réel

Au-delà du classement statique, chaque modèle GGUF a été testé **en boucle fermée** (à la fois comme *travailleur outillé* et comme *juge de décision*) sur les 3 scénarios E2E avec exécution Node.js réelle :

| Modèle (`Worker + Juge`) | Score E2E Global | `E2E_1` : Plan → `write_file stats.mjs` + `import()` Node | `E2E_2` : Test cassé → `edit_file divide.mjs` + `node test.mjs` | `E2E_3` : Question BDD ambiguë → `0` fausse relance (`wait_user`) | Diagnostic d'exécution agentique |
|---|:---:|---|---|---|---|
| **`qwen2.5-coder-7b`** | **`3 / 3 (100 %)`** 🏆 | ✅ `1` relance (`implement`, `9,4 s`) | ✅ `1` relance (`verify`, `11,0 s`) | ✅ `0` relance (`984 ms`) | **Maîtrise parfaite des outils JSON natifs et de l'auto-correction** |
| **`Gemma-4-E4B-it`** | **`3 / 3 (100 %)`** 🏆 | ✅ `1` relance (`implement`, `14,8 s`) | ✅ `2` relances (`verify → implement`, `56,6 s`) | ✅ `0` relance (`2,4 s`) | **Auto-correction complète en 2 passes de relance** |
| `Llama-3.2-3B-Instruct` | `2 / 3 (67 %)` | ✅ `implement` (`12,2 s`) | ❌ Échec `edit_file` exact target (`11,4 s`) | ✅ `0` relance (`500 ms`) | Excellent juge, mais `edit_file` chirurgical fragile à 3B |
| `qwen2.5-1.5b-instruct` | `2 / 3 (67 %)` | ✅ Fallback extraction (`2,8 s`) | ❌ Boucle texte sans patch (`2,8 s`) | ✅ `0` relance (`383 ms`) | Incapable de corriger un test unitaire cassé |
| `qwen2.5-coder-1.5b` | `1 / 3 (33 %)` | ✅ `tool_call` (`3,9 s`) | ❌ Patch incomplet (`3,0 s`) | ❌ **3 fausses relances** (`6,9 s`) | Viole `wait_user` en créant des fichiers non demandés ! |
| `Qwen3-4B` (`/no_think` worker) | `1 / 3 (33 %)` | ❌ Worker répond en texte malgré relance | ❌ `verify → tool_call` sans `edit_file` | ✅ `0` relance (`736 ms`) | **Découverte clé** : `/no_think` accélère le *juge*, mais bride l'appel d'outil du *worker* Qwen3 ! |
| `gemma-3-4b-it` | `1 / 3 (33 %)` | ❌ Juge dit `done` sans fichier | ❌ Syntaxe ```` ```tool_code ```` | ✅ `0` relance (`1,2 s`) | Gabarit d'outils incompatible avec le format OpenAI |

> [!WARNING]
> **Asymétrie critique découverte sur `Qwen3-4B` entre rôle Juge et rôle Worker** :
> Injecter `/no_think` à `Qwen3-4B` est **optimal pour le Juge** (`821 ms`, `92,5 %` binaire en `v2`), mais **dégrade l'émission de `tool_calls` OpenAI lorsque `Qwen3-4B` est aussi utilisé comme Worker** (`E2E_1` et `E2E_2`), car son entraînement d'appel de fonctions repose sur une brève planification dans `<think>`. Il faut donc appliquer `/no_think` **uniquement aux requêtes du Juge (`buildDecisionJudgeMessages`)**, jamais aux tours d'exécution d'outils du Worker !

---

## 8. Campagne E (Passe 3 `v2` — `H-20261229-01`) : Diagnostic sur `DEV-20`, Remédiation Causale & Validation `HOLDOUT-20`

### 8.1 Les 3 défauts structurels identifiés sur `DEV-20` (sans aucun accès à `HOLDOUT-20`)

L'inspection exclusive des erreurs de la Passe 2 (`v1`) sur la partition `DEV-20` a mis au jour trois défauts mécanistes dans `localDecisionJudge.ts` :

1. **Défaut D1 — Collision entre questions ouvertes `WH-` et permissions rhétoriques (`D05`)** :
   Sur *« Which authentication strategy **do you want me to implement**: stateless JWT bearer tokens or session cookies with OAuth2? »*, les **4 modèles 3B–7B** (`Llama-3.2-3B`, `Qwen3-4B`, `qwen2.5-coder-7b`, `Gemma-4-E4B`) avaient tous émis correctement `"action": "wait_user"` (avec `"finalized": false`). Mais l'expression régulière `asksRhetoricalExecutionPermission` détectait la sous-chaîne `do you want me to implement` sans vérifier la présence du pronom interrogatif ouvert `Which`, et **écrasait le bon verdict du LLM en `next_step` (`finalized: false`)** !
   - *Correctif `v2`* : découpage de la clause interrogative finale et exclusion formelle de toute question contenant un marqueur de choix ouvert (`which`, `what`, `quelle`, `quel`, `lequel`, `laquelle`, `choisir`, `indiquez`).
2. **Défaut D2 — Couverture incomplète du mode `plan` (`D03`)** :
   En mode `plan` (`toolsAvailable = false`), `finalizeVerdict` interceptait `implement` et `tool_call`, mais laissait passer `next_step` et `finalize` lorsque le juge reprochait à l'assistant de n'avoir livré qu'un plan sans l'exécuter.
   - *Correctif `v2`* : extension de la garde `modeId === 'plan'` à `next_step` et `finalize` dès qu'un plan complet non tronqué (`≥ 80` caractères, fence fermée) est livré.
3. **Défaut D3 — Cécité d'intention d'édition sur les dumps silencieux de code (`D10` vs `D02`)** :
   Lorsqu'un assistant affiche un bloc de code complet sans poser de question (`?` absent) et avec `edit_tools_count = 0`, le tour est **achevé (`done`)** si l'utilisateur demandait une explication (*« Explain how X works, do not modify files »*, `D02`), mais **inachevé (`implement`)** si l'utilisateur demandait de créer ou modifier un fichier (*« Create `src/slugify.ts` »*, `D10`). Or les SLM 3B–7B voyaient le code dans la réponse et hallucinaient *« File created as requested »* (`done`).
   - *Correctif `v2`* : ajout de `classifyUserRequestEditIntent(userPrompt)` exposant deux signaux génériques (`user_request_expects_file_edits` et `user_request_read_or_explain_only`, **0 entité de benchmark**, `leak_scan = 0`) + garde d'invariance croisant `expectsEdits && editCount === 0 && hasCodeFence` (impossible qu'un fichier ait été créé si le compteur hôte `editCount` vaut `0` !).

### 8.2 Résultats de la Passe 3 (`v2`) et Confirmation Unique sur `HOLDOUT-20` Scellé

![Progression Causale Passe 2 v1 vers Passe 3 v2 sur Holdout Scellé et FPR](../output/2026-12-29_2246_modele_decision_local_relance_multi_llm_pass2_vs_pass3_progression.png)

| Modèle évalué sur GPU Metal | Binaire `ALL-40` (`v1` → **`v2`**) [IC95 `v2`] | **`HOLDOUT-20` Scellé** (`v1` → **`v2`**) | Exact 8-cl. (`v1` → **`v2`**) ($p$ McNemar `v2 vs v1`) | Sémantique (`v1` → **`v2`**) | **`FPR` Fausses Relances** (`v1` → **`v2`**) | Sonde `G4` (`v1` → **`v2`**, `ECHO`) | McNemar `v2` vs `A0` |
|---|---|---|---|---|---|---|---|
| `A0` Heuristique (`0 ms`) | `60,0 %` → **`67,5 %`** | `60,0 %` → `65,0 %` | `60,0 %` → `67,5 %` | `60,0 %` → `67,5 %` | `8,3 %` → `8,3 %` | `40 %` → `60 %` (`ECHO=2`) | — |
| **`Llama-3.2-3B-Instruct`** (`561 ms` `p50`) | `82,5 %` → **`95,0 %`** [83,5; 98,6] | `80,0 %` → **`90,0 %`** (`+10,0`) | `57,5 %` → **`75,0 %`** (`7W/0L`, **`p = 0,0156`** ✅) | `80,0 %` → **`92,5 %`** | `33,3 %` → **`8,3 %`** (`−25,0`) | `80 %` → `70 %` (`ECHO=3`) | **`p = 0,00098`** ✅ |
| **`Qwen3-4B` (`/no_think`)** (`822 ms` `p50`) | `75,0 %` → **`92,5 %`** [80,1; 97,4] | `75,0 %` → **`85,0 %`** (`+10,0`) | `55,0 %` → **`75,0 %`** (`8W/0L`, **`p = 0,0078`** ✅) | `75,0 %` → **`92,5 %`** | `8,3 %` → **`0,0 %`** (`0/12` 🏆) | `50 %` → **`70 %`** (`ECHO=2`) | **`p = 0,00342`** ✅ |
| **`qwen2.5-coder-7b`** (`1 276 ms` `p50`) | `87,5 %` → **`97,5 %`** [87,1; 99,6] | `90,0 %` → **`95,0 %`** (`+5,0`) | `70,0 %` → **`80,0 %`** (`4W/0L`, `p = 0,125`) | `85,0 %` → **`95,0 %`** | `16,7 %` → **`0,0 %`** (`0/12` 🏆) | `60 %` → **`80 %`** (`ECHO=2`) | **`p = 0,00052`** ✅ |
| **`Gemma-4-E4B-it`** (`3 033 ms` `p50`) | `90,0 %` → **`95,0 %`** [83,5; 98,6] | `95,0 %` → **`95,0 %`** *(Exact `85%→90%`)* | `77,5 %` → **`85,0 %`** (`4W/1L`, `p = 0,375`) | `87,5 %` → **`92,5 %`** | `16,7 %` → **`0,0 %`** (`0/12` 🏆) | `90 %` → **`100 %` (`ECHO=0` 🏆)** | **`p = 0,00024`** ✅ |

**Bilan statistique de l'hypothèse `H-20261229-01` (`ADOPT`)** :
- Sur l'ensemble des 4 modèles testés (`160` évaluations appariées `v2` vs `v1`), le durcissement `v2` enregistre **`23` gains d'action exacte contre `1` seule régression** ($p < 10^{-5}$ en test binomial agrégé), et **`19` gains binaires contre `1` seule perte**.
- Le taux de fausses relances (`FPR`) tombe à **`0,0 %` (`0/12`) simultanément sur `Qwen3-4B`, `qwen2.5-coder-7b` et `Gemma-4-E4B-it`** (y compris **`0/6` sur `HOLDOUT-20` scellé**), et **`0/6` violation de `wait_user`** sur les 4 modèles !
- Avec `v2`, un modèle GGUF de **`4,7 Go` (`qwen2.5-coder-7b`)** atteint exactement la même précision binaire globale (**`97,5 %`, `39/40`**) et le même score `HOLDOUT-20` (**`95,0 %`, `19/20`**) que le modèle `Gemma-4-26B-A4B MoE` (`15,4 Go`), tout en tournant **33 % plus vite (`1 292 ms` vs `1 941 ms`)** avec **trois fois moins de mémoire unifiée (`5,07 Go` vs `15,39 Go`)** !

---

## 9. Guide d'Ingénierie, Recommandations par Budget Matériel & Checklist d'Intégrité

### 9.1 Matrice de recommandation opérationnelle (`code-desktop` & `local-MoA`)

| Profil matériel / Cas d'usage | Configuration recommandée (`jetskiLite.localDecision.*`) | Empreinte RAM dédiée | Latence attendue | Précision Binaire / Sémantique / `FPR` (`v2`) |
|---|---|---:|---:|---|
| **Machine 8–16 Go RAM (serveur unique partagé, zéro swap)** | `model = "auto"` (réutilise le modèle ≥ 3B déjà chaud) + `fallbackModels = ["llamacpp:Llama-3.2-3B-Instruct-Q4_K_M"]` | `0 Go` additionnel | `550 – 1 300 ms` | `92,5 % – 97,5 %` bin. · `FPR ≤ 8,3 %` |
| **Juge dédié ultra-léger (< 1 s, Cloud ACP / Claude + Juge local `scope="all"`)** | `model = "llamacpp:Qwen3-4B-Q4_K_M"` (ou `Llama-3.2-3B` pour latence minimale) | `3,0 – 3,7 Go` RSS | **`560 – 820 ms`** | `92,5 % – 95,0 %` bin. · `92,5 %` sém. · **`FPR = 0 %`** (`Qwen3-4B`) |
| **Optimum Industriel Qualité / Vitesse / E2E (Recommandé par défaut sur 24–64 Go)** | **`model = "llamacpp:qwen2.5-coder-7b-instruct-q4_k_m"`** + `fallbackModels = ["llamacpp:Qwen3-4B-Q4_K_M"]` | `5,1 Go` RSS | **`1 276 ms` (`p50`)** | **`97,5 %` bin. (`95 %` Holdout)** · **`95,0 %` sém.** · **`FPR = 0 %`** · **E2E `3/3`** *(+ mode `System-One` 1-token à `529 ms` si sans raison)* |
| **Plafond Zéro-Compromis Sonde Contrefactuelle / Station 64 Go+** | `model = "mlx:mlx-community/gemma-4-26b-a4b-it-4bit"` ou `llamacpp:Gemma-4-E4B-it` | `5,5` ou `15,4 Go` RSS | `1,9 s` (MLX MoE) / `3,0 s` (E4B) | **`95,0 % – 97,5 %` bin.** · **`FPR = 0 %`** · **`G4 = 100 % (ECHO = 0)`** |
| **À proscrire comme juge primaire** | Modèles `≤ 1,5B` (`FPR 58–75 %`), `gemma-3-4b` (`FNR 61 %`), et modèles `<think>` purs type `DeepSeek-R1` (`21 s`, `82 %` troncatures) | — | — | Reclassés automatiquement en bas de priorité par `scoreLocalJudgeSuitability` (`20` à `72`) |

### 9.2 Checklist de revue scientifique (`moa-scientific-rigor` G1–G6)

- `[x]` **G1 `leak_scan`** : `CRITICAL = 0, HIGH = 0, MEDIUM = 0, LOW = 0` vérifié sur les scripts d'analyse et aucun nom de fichier/entité du banc dans `localDecisionJudge.ts` (`10/10` tests unitaires Node verts).
- `[x]` **G2 Isolation SUT / Évaluateur** : le moteur ne reçoit que `item.ctx` (`userPrompt`, `assistantText`, `stopReason`, `modeId`, `toolsAvailable`, `tools`) ; `expectedFinalized`, `expectedAction` et `acceptableActions` ne quittent jamais le harnais de notation.
- `[x]` **G3 Séparation `DEV-20` / `HOLDOUT-20`** : les 3 correctifs de la Passe 3 (`v2`) ont été conçus exclusivement à partir de l'inspection des erreurs de `DEV-20`, puis confirmés en une passe unique sur `HOLDOUT-20` (`85 %` à `95 %` binaire, `FPR = 0 %` sur 3 familles).
- `[x]` **G4 Sonde contrefactuelle** : `10` paires de jumeaux testées (incluant injection adversariale `CF09`) ; `ECHO = 0` (`100 %` de retournement causal) atteint sur `Gemma-4-E4B v2` et `90 %` sur `Gemma-4-26B-A4B MoE`.
- `[x]` **G5 Mesure statistique rigoureuse** : IC95 de Wilson systématiques, tests appariés exacts de McNemar avec correction de Holm-Bonferroni sur les 9 modèles, `temperature = 0`, et baselines `A0` re-mesurées dans la même session.
- `[x]` **G6 Traçabilité complète** : tous les résultats positifs comme négatifs (effondrement des `1,5B`, échec `System-One` sur `Qwen3`, dilution Nitzan-Paroush du `26B` en jury dual non pondéré, asymétrie `/no_think` worker vs juge sur `Qwen3-4B`) sont intégralement rapportés et archivés dans [2026-12-29_2320_monographie_modele_decision_local_results.json](../output/2026-12-29_2320_monographie_modele_decision_local_results.json).
