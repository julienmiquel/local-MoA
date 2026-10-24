# 🛠️ Rapport d'Architecture & Benchmark v4 — Remédiation Anti-Hallucination Outillée (`run_python_sandbox` + `search_encyclopedia`) Pilotée par U-Space & U-Lens (`topo_adk_uspace_guarded`)

**Date**: 2026-10-18 19:59

> **🔍 Correctif Forensique (Erratum du 2026-10-18 22:22)** : Voir [`output/2026-10-18_2222_correctif_forensique_debit_multi_serveurs_llama_cpp.md`](../output/2026-10-18_2222_correctif_forensique_debit_multi_serveurs_llama_cpp.md) pour la démonstration A/B (`48.30 t/s` à 2 serveurs vs `47.75 t/s` à 1 serveur), l'audit de `output/llama_server.log` et le durcissement Darwin (`--threads 8`, `taskpolicy Tier-0`, `caffeinate`).

## 1. Synthèse Exécutive

Ce rapport répond expérimentalement à la question centrale : **l'ajout de multiples petits LLM et/ou d'appels d'outils (exécution de code Python `run_python_sandbox` et recherche encyclopédique/web `search_encyclopedia`) pendant la passe anti-hallucination U-Space améliore-t-il la précision et élimine-t-il les hallucinations résiduelles ?**

Sur la suite décontaminée `pdev42` ($n=42$, juge `gemini-3.8-flash` en mode `-noref`), nous avons évalué **4 générations successives** de l'architecture [`topo_adk_uspace_guarded`](../local_llm_adk/architectures/configs/topo_adk_uspace_guarded.json) face à la référence [`f1_adk_gemma3n_e2_pdev42`](../local_llm_adk/architectures/configs/topo_adk_gemma3n_e2.json) :

| Version / Run (`pdev42`, $n=42$) | Stratégie de Passe Anti-Hallucination (Stage 4) | Qualité ITT (`/100`) | $\Delta Q$ vs Base (`IC95`) | Objectif Cat. ITT | $\Delta \text{Obj}$ vs Base | $p$ ($\Delta \le 0$) | V / N / D | Co-défaillance $\beta(70)$ | Décision |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`f1_adk_gemma3n_e2_pdev42`** | Baseline ADK `gemma3n:e4b` (1 passe, sans garde-fou) | `83.91` | — | `79.34` | — | — | — | `16.67 %` (`7/42`) | Baseline |
| **`uspace_guarded_pdev42` (v1)** | **Multi-LLM** (`gemma3n:e4b` + `qwen2.5:7b` en second modèle) | `84.93` | `+1.02` (`[-2.38, +5.12]`) | `79.04` | `-0.30` | `0.5819` | `11/24/7` | `14.29 %` (`6/42`) | `REJECT` |
| **`uspace_guarded_v2_pdev42` (v2)** | **Mono-LLM** (`gemma3n:e4b` résident unique, auto-correction sans outils) | `86.55` | `+2.64` (`[-0.31, +6.14]`) | `81.80` | `+2.46` | `0.0350` | `11/23/8` | `11.90 %` (`5/42`) | `INCONCLUSIVE` |
| **`uspace_guarded_v3_pdev42` (v3)** | **Outils v1** (`search_encyclopedia` + budget adaptatif) | `87.26` | `+3.36` (`[-0.29, +7.83]`) | `81.97` | `+2.63` | `0.0747` | `13/21/8` | `9.52 %` (`4/42`) | `INCONCLUSIVE` |
| **`uspace_guarded_v4_pdev42` (v4)** | **Outils Calibrés** (`run_python_sandbox` `53 ms` + `search_encyclopedia` + filtre binomial) | **`89.98`** | **`+6.07` (`[+1.88, +11.14]`)** | **`83.98`** | **`+4.64` (`[+0.44, +9.57]`)** | **`0.0140`** | **`14/25/3`** | **`7.14 %` (`3/42`)** | **`ADOPT` (`4/4` cat.)** |

### Conclusions Scientifiques Clés
1. **Un second petit LLM (`qwen2.5:7b` en v1) sans outils ne corrige pas les hallucinations de calcul et ajoute une latence de cold-start + passes séquentielles (`-0.30` sur l'objectif)** :
   - Sur les hallucinations arithmétiques/conversions (`palpaca:432`), un second SLM de 7B paramètres devine lui aussi de travers (`537 trillion light-years`, faisant chuter le score de `45 → 25`).
   - **Audit forensique de la vitesse de génération (`output/llama_server.log` + test A/B contrôlé sur Apple M4 Pro 48 Go)** :
     - **Charger 2 modèles dans 2 processus `llama-server` distincts (`gemma3n_e4b` `5.07 Go` + `qwen2.5_7b` `4.88 Go` = `9.95 Go / 48 Go`, soit `20.7 %` de la RAM unifiée) n'a AUCUN impact négatif (`0.0 %`) sur la vitesse de génération lorsqu'ils ne sont pas interrogés simultanément** : lors de notre test A/B contrôlé, `gemma3n_e4b` génère à **`47.75 t/s`** seul en mémoire et à **`48.30 t/s`** avec `qwen2.5_7b` chargé en parallèle dans le second processus (`[58356]`). De même, dans `v1`, juste après le chargement de `qwen2.5_7b` à l'item 24 (`L301176`), `gemma3n_e4b` a exécuté les **9 items suivants (`items 25 à 33`, `L301194–L301285`) à pleine vitesse (`47.05 – 50.79 t/s`)** avec les deux modèles résidents !
     - La latence de `25.0 s` sur l'item 24 (`palpaca:432`) en `v1` provenait en réalité (a) du **cold-start unique (`~5.4 s`)** pour spawner et mapper `qwen2.5_7b.gguf` à la demande, et (b) de l'enchaînement séquentiel de **3 appels LLM** (`gemma3n:e4b` Pass 1 $\to$ `qwen2.5:7b` Draft $\to$ `gemma3n:e4b` Judge), chacun générant pourtant à **`48.6 – 49.1 t/s`**.
     - Quant au palier temporaire à **`21.7 t/s`** observé sur 3 fenêtres isolées de 2 à 4 minutes aujourd'hui (`v1` items 34–42 `L301294–L301407`, `v3` items 1–8 `L301997–L302103` et `v4` items 3–20 `L302582–L302817`), il s'est produit **y compris dans `v3` et `v4` où 1 seul modèle (`gemma3n_e4b`) était chargé** ! Il est causé par la contention CPU / gestion d'énergie macOS sur les 10 P-cores du M4 Pro (`--threads 10`) lorsque l'écran s'éteint (`pmset -g log` : `Display is turned off` $\to$ `[System: PrevIdle]`) et que des processus parallèles (`podcast_transcriber.py`, `CrowdStrike Falcon` à 30 % CPU) préemptent 1 ou 2 P-cores et décalent un thread `llama-server` sur un E-core.
2. **Les appels d'outils déterministes et d'ancrage externe (`run_python_sandbox` + `search_encyclopedia` en v4) font plus que doubler le gain de qualité (`+2.64 → +6.07 pts`, $p=0.0140$, `ADOPT`)** :
   - **Exécution Python déterministe ([`run_python_sandbox`](../local_llm_adk/architectures/adk_reference_moa.py#L936-L970), `53 ms`, `0` appel LLM)** : résout à 100 % les hallucinations de conversion d'unités et de calcul (`palpaca:432` passe de **`45 → 95` (`+50 pts`)**).
   - **Recherche encyclopédique et web ([`search_encyclopedia`](../local_llm_adk/architectures/adk_reference_moa.py#L469-L512) : MediaWiki API + DuckDuckGo)** : élimine les taxons latins fictifs (`*Erasinotherium*`, `*Puma condor*`) sur `palpaca:25` (**`42 → 25 (v2) → 90 (v4)`, soit `+48 pts` vs baseline et `+65 pts` vs v2**) et récupère les exemples canoniques sur `palpaca:294` (**`0 → 35`**).

---

## 2. Topologie en 5 Étapes de `topo_adk_uspace_guarded` (v4 Tool-Augmented)

```mermaid
flowchart LR
    P["User Prompt\n+ Adaptive Token Budget"] --> Pass1["Stage 1: Google ADK Agent\n(gemma3n:e4b, logprobs=True, top_logprobs=20)"]
    Pass1 --> GGUF["Stage 2: GGUF Unembedding Basis U (H x 4)\nLowdin Orthonormal 4-Simplex\n(ambiguity, incompleteness, conflicting_evidence, general_uncertainty)"]
    GGUF --> USpace["Stage 3: Single-Pass U-Space & U-Lens (<1 ms)\nA_cone, U-Lens = A_cone * PE, DeepConf, Focal Numeric & Entity H"]
    USpace --> Gate{"Stage 4: Anomaly & Tool Gate\n(recommended_action)"}
    Gate -- "accept (~83% items)\n0 extra LLM calls" --> Out["Stage 5: Final Grounded Response\n+ OTel U-Space Telemetry"]
    Gate -- "verify_numeric_claim\n(high_numeric_uncertainty)" --> Py["run_python_sandbox (53 ms)\nExact Unit/Math Verification\n+ ADK Numeric Verifier"] --> Out
    Gate -- "verify_entities_with_search\n(corrupted_script_span /\nhigh_entity_list_uncertainty)" --> Enc["search_encyclopedia (Wikipedia/DDG)\n+ ADK Grounded Entity Verifier\n+ Binomial Post-Filter"] --> Out
    Gate -- "resolve_contradiction\n(conflicting_evidence)" --> Cons["ADK Contradiction Resolver\n(1 call, T=0.0)"] --> Out
    Gate -- "qualify_incomplete_premise\n(incompleteness)" --> Inc["ADK Incompleteness Qualifier\n(1 call, T=0.0)"] --> Out
    Gate -- "complete_truncated_tail\n(finish_reason=length)" --> Tail["ADK Seamless Tail Completer\n(1 call, +260 tok)"] --> Out
    Gate -- "epistemic_grounding\n(false_refusal / high_ulens)" --> Epist["search_encyclopedia (Canonical Code)\n+ ADK Epistemic Recovery"] --> Out
```

![Diagramme technique Mermaid de l'architecture U-Space v4 Tool-Augmented](../output/2026-10-18_1959_uspace_v4_tool_augmented_anti_hallucination_report_uspace_architecture_mermaid.png)

![Infographie exécutive de l'architecture U-Space v4 Tool-Augmented](../output/2026-10-18_1959_uspace_v4_tool_augmented_anti_hallucination_report_uspace_architecture_infographic.jpg)

---

## 3. Performance par Catégorie de Complexité et par Sous-Dataset (`pdev42`)

### 3.1. Victoire sur 4 Catégories sur 4 (`compare_runs.py`)

| Catégorie | SLA Cible | $n$ | Qualité Baseline → **v4** | $\Delta Q$ | Objectif Baseline → **v4** | $\Delta \text{Obj}$ | Co-défaillance $\beta(70)$ (v4) | Plafond Oracle $\max(Q)$ | 🏆 Gagnant |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **`FAST_GENERAL`** | $\le 5\text{ s}$ | 23 | `90.22 →` **`92.39`** | **`+2.17`** | `81.65 →` **`83.69`** | **`+2.04`** | **`4.35 %` (`1/23`)** | `92.74` | **`uspace_guarded_v4_pdev42`** |
| **`CODE`** | $\le 20\text{ s}$ | 6 | `79.67 →` **`80.50`** | **`+0.83`** | `77.29 →` **`77.96`** | **`+0.67`** | **`16.67 %` (`1/6`)** | `84.83` | **`uspace_guarded_v4_pdev42`** |
| **`RESEARCH`** | $\le 30\text{ s}$ | 12 | `77.33 →` **`89.67`** | **`+12.34`** | `74.92 →` **`86.71`** | **`+11.79`** | **`8.33 %` (`1/12`)** | **`89.67`** | **`uspace_guarded_v4_pdev42`** |
| **`LONG_DOC`** | $\le 90\text{ s}$ | 1 | `92.00 →` **`95.00`** | **`+3.00`** | `91.66 →` **`94.20`** | **`+2.54`** | **`0.00 %` (`0/1`)** | `95.00` | **`uspace_guarded_v4_pdev42`** |
| **`GLOBAL`** | — | **42** | `83.91 →` **`89.98`** | **`+6.07`** | `79.34 →` **`83.98`** | **`+4.64`** | **`7.14 %` (`3/42`)** | `90.79` | **`ADOPT` ($p=0.0140$)** |

> **Remarque remarquable** : Sur la catégorie **`RESEARCH` ($n=12$)**, le score de `uspace_guarded_v4_pdev42` (**`89.67`**) atteint **100 % du plafond Oracle théorique (`89.67`)** entre la baseline et le candidat, avec un bond de **`+12.34 points` de qualité** et **`+11.79 points` d'objectif**.

### 3.2. Gains par Sous-Dataset Origine dans `pdev42`

| Sous-Dataset | $n$ | Score Moyen v4 (`/100`) | Gain $\Delta Q$ vs Baseline |
|---|:---:|:---:|:---:|
| **`oasst`** | 10 | `81.2` | **`+9.1 pts`** |
| **`helpful_base`** | 7 | `93.0` | **`+8.0 pts`** |
| **`selfinstruct`** | 13 | `95.2` | **`+6.2 pts`** |
| **`koala`** | 9 | `90.4` | **`+3.0 pts`** |
| **`vicuna`** | 3 | `93.3` | **`+0.0 pts`** |

---

## 4. Études de Cas Détaillées des Remédiations Outillées (v4)

### Cas 1 — `palpaca:432` : Vérification Arithmétique & Conversion d'Unités via `run_python_sandbox` (`45 → 95`, `+50 pts`)
- **Signal U-Space détecté** : `high_numeric_uncertainty` ($H_{\text{num}} = 1.75$ sur les tokens numériques suivant `light-years` et `parsecs`).
- **Échec sans outil (Baseline & v2 = `45/100`)** : `gemma3n:e4b` écrit *"55.7 million light-years, or 170 parsecs"* (erreur d'échelle d'un facteur $10^5$).
- **Remédiation v4 (`SANDBOX_VERIFIED+VERIFIED_NUMERIC_CONVERSION`, `6.7 s`)** :
  1. Le connecteur extrait les valeurs en années-lumière du brouillon (`[55700000.0, 2537000.0]`) et exécute en **`53 ms`** dans [`run_python_sandbox`](../local_llm_adk/architectures/adk_reference_moa.py#L936-L970) la division exacte par `3.261563777`.
  2. La sortie vérifiée (`17,077,717 parsecs = 17.08 Mpc` vs `777,849 parsecs = 777.8 kpc`, ratio `22.0x`) est injectée à `adk_uspace_numeric_verifier`.
  3. **Réponse finale v4 (`95/100`)** : *"M87*, the supermassive black hole at the center of the Messier 87 galaxy, is approximately 55,700,000 light-years away from Earth. This translates to exactly 17,077,717 parsecs, or 17.08 million parsecs (17.08 Mpc). The center of the Andromeda galaxy is approximately 2,537,000 light-years away from Earth, or about 777,849 parsecs (777.8 kpc)... M87* is 22.0 times farther than the Andromeda galaxy's center."*

### Cas 2 — `palpaca:25` : Ancrage Encyclopédique & Filtre Binomial contre les Taxons Hallucinés (`42 → 25 → 90`, `+65 pts` vs v2)
- **Signal U-Space détecté** : `corrupted_script_span` (`п` cyrillique) + `high_entity_list_uncertainty` ($H_{\text{max}} = 2.08$ sur une liste de binômes latins `(*Genus species*)`).
- **Échec sans outil (v2 = `25/100`)** : Le modèle invente des espèces imaginaires (*Erasinotherium*, *Puma condor*) ou déclare éteintes des espèces vivantes (*Leopardus jacobita*).
- **Remédiation v4 (`SANITIZED_CORRUPTED_SPAN+ENCYCLOPEDIA_LOOKUP+VERIFIED_ENTITIES_SEARCH`)** :
  1. `adk_research_query_planner` + [`search_encyclopedia`](../local_llm_adk/architectures/adk_reference_moa.py#L1095-L1158) interrogent l'API MediaWiki (Wikipedia) et DuckDuckGo.
  2. `adk_uspace_entity_verifier` réécrit la réponse à partir des extraits, suivi d'un post-filtre déterministe qui élimine toute phrase contenant un binôme latin absent des preuves récupérées.
  3. **Réponse finale v4 (`90/100`)** : *"Some species of felines that are now extinct include the Caspian tiger (Panthera tigris virgata), which went extinct in the mid-20th century. The European lion (Panthera leo europaea*) is considered extinct for over 200 years. The cave lion (*Panthera spelaea*) went extinct around 10,000 years ago."*

---

## 5. Conformité Scientifique (`moa-scientific-rigor`) & Livrables

1. **G1 — Scan Anti-Fuite (`leak_scan.py --arch topo_adk_uspace_guarded`)** :
   - **`0 constat actif` (`CRITICAL=0, HIGH=0, MEDIUM=0, LOW=0, INFO=0`)**. Aucune constante, regex ou branche spécifique à un énoncé de benchmark.
2. **G4 — Sonde Contrefactuelle (`perturbation_probe.py --arch topo_adk_uspace_guarded --with-originals`)** :
   - **`Verdict : CLEAN — jumeaux PASS 58 %, ECHO 0/12`** ([`output/leak_probe/2026-10-18_1954_topo_adk_uspace_guarded.json`](../output/leak_probe/2026-10-18_1954_topo_adk_uspace_guarded.json)).
3. **Rapports et Artefacts Synchronisés** :
   - Bilan global d'intégration U-Space & U-Lens : [`output/2026-10-18_1812_uspace_ulens_integration_bilan.md`](../output/2026-10-18_1812_uspace_ulens_integration_bilan.md)
   - Comparaison directe v4 vs Baseline (`ADOPT`) : [`output/2026-10-18_1958_uspace_guarded_v4_head_to_head_pdev42.md`](../output/2026-10-18_1958_uspace_guarded_v4_head_to_head_pdev42.md)
   - Comparaison multi-versions (`v4`, `v3`, `v2`, `v1` vs Baseline) : [`output/2026-10-18_1949_uspace_guarded_v4_pdev42_comparison.md`](../output/2026-10-18_1949_uspace_guarded_v4_pdev42_comparison.md)
   - Comparaison initiale (`v2`, `v1` vs Baseline) : [`output/2026-10-18_1810_uspace_guarded_pdev42_comparison.md`](../output/2026-10-18_1810_uspace_guarded_pdev42_comparison.md)
