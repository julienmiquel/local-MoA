---
name: moa-test-protocol
description: |
  Protocole rigoureux et standardisé d'évaluation et de benchmarking pour architectures MoA (Mixture-of-Agents),
  systèmes de maintien de vérité (JTMS DAG), bac à sable empirique (EDB/AST), mémoires épistémiques décentralisées (DEM Shard)
  et boucles d'auto-amélioration récursive (RSI) basées sur l'Asymétrie P≠NP Génération/Vérification sur le domaine DeepSWE.

  Utiliser ce skill dès que l'utilisateur ou un agent souhaite :
    1. Concevoir, exécuter ou auditer un protocole de test ou benchmark sur une architecture multi-agents (MoA).
    2. Appliquer la méthodologie empirique Hill Climbing en 8 étapes (Google Cloud P-UMHHZD-A).
    3. Évaluer un système à mémoire persistante (DEM Shard / SQLite) via le protocole dual Cold vs Warm.
    4. Tester la révision de croyances non-monotones (JTMS) via des triplets séquentiels (Thèse, Avenant/Réfutation, Sonde).
    5. Valider empiriquement le code et les calculs métrologiques via bac à sable AST (SafeProbeHarness).
    6. Exécuter une boucle RSI d'auto-amélioration par Test Asymétrique P≠NP (Génération NP-hard vs Vérification déterministe en temps polynomial P) sur le benchmark officiel complet DeepSWE (137 tâches : 24 R2E-Gym + 113 DeepSWE v1.1).
    7. Respecter les règles d'intégrité des résultats et le hook impératif de réindexation (`build_rapport_index.py`).
    8. Savoir si un score historique du dépôt est comparable (pièges de mesure §7) avant de le citer ou de s'en servir comme baseline.
  L'exécution concrète des mesures (suites, juge, σ_noise, décision, rapport) passe par le skill `moa-bench-harness`.
license: Apache-2.0
metadata:
  version: v3.0
  author: Antigravity AI
---

# 🧪 Protocole de Test et d'Évaluation MoA, Systèmes Épistémiques & RSI Asymétrique ($P \neq NP$)

Ce skill définit le **protocole expérimental standard (v2.0)** pour mesurer, comparer et valider de manière scientifiquement rigoureuse toute modification architecturale ou boucle d'auto-amélioration récursive (RSI) sur le projet `local-llm`.

Il repose sur **5 piliers fondamentaux** :
1. **Le Hill Climbing en 8 Étapes** (Google Cloud *P-UMHHZD-A*) avec seuil de bruit empirique ($\sigma_{\text{noise}}$).
2. **Le Protocole Dual Cold vs Warm** pour neutraliser les biais de cache dans les mémoires persistantes (DEM Shards).
3. **Le Test de Révision de Croyances Non-Monotones (JTMS)** par triplets séquentiels dépendants.
4. **L'Ancrage Empirique Exécutable (EDB / AST)** interdisant toute évaluation sur calculs hallucinés.
5. **Le Protocole de Test Asymétrique $P \neq NP$ (Génération / Vérification) & Boucle RSI DeepSWE** exploitant l'écart exponentiel entre la complexité de synthèse d'un patch logiciel ($\text{NP-hard}$) et la complexité polynomiale ($\mathbf{P}$) de sa vérification formelle déterministe (`V_P`).

> [!IMPORTANT]
> **Outillage obligatoire (v3.0)** : toute mesure AlpacaEval / canoniques / long-form passe par le harnais
> `.agents/skills/moa-bench-harness/scripts/` (`preflight.py` → `moa_bench.py run|judge` → `compare_runs.py`).
> Il implémente ce protocole (suites stables, juge sans repli silencieux, composite nommé, σ_noise, IC95, décision, rapport indexé).
> N'écrire un script `run_*.py` dédié que pour ce que le harnais ne couvre pas (triplets AGM séquentiels, DeepSWE).

---

## 1. 🎯 Métrique Composite et Fonction Objectif

Toute évaluation doit calculer un **Score Composite** unifié pénalisant le coût opérationnel (latence et consommation de tokens) sans sacrifier la rigueur qualitative :

$$\text{Score Composite} = \text{Qualité} - (\omega_{\text{tokens}} \times \text{Tokens}) - (\omega_{\text{latence}} \times \text{Latence})$$

### Poids Standards du Dépôt :
* $\omega_{\text{qualité}} = 1.0$ (Évaluation unitaire basée sur la justesse métrologique, l'absence de contradiction et la complétude structurée).
* $\omega_{\text{tokens}} = 0.02$ (Pénalité de 2 points pour 100 tokens générés).
* $\omega_{\text{latence}} = 0.80$ (Pénalité de 0.80 point par seconde de latence end-to-end).

> **Implémentation de référence** : `moa_lab.composite(quality=, latency_s=, cost_units=)` (arguments nommés — deux scripts historiques ont l'ordre `(q, tokens, lat)` et `(q, lat, tokens)`).
> « Tokens » = **mots de sortie** par défaut (comparabilité historique) ; `--cost-basis tokens` utilise les tokens réellement générés par tous les appels internes (`eval_count` llama-server), plus juste pour un MoA multi-appels. Toujours indiquer la base utilisée.

---

## 2. 🔄 La Boucle Hill Climbing en 8 Étapes

Pour optimiser une architecture sans risquer de régression masquée, chaque étape doit être suivie séquentiellement :

```mermaid
graph TD
    S1[1. Formalisation Objectif & Score Composite] --> S2[2. Baseline M0 & Mesure Bruit sigma_noise]
    S2 --> S3[3. Décomposition des Motifs d'Échec]
    S3 --> S4[4. Formulation Stricte des Hypothèses]
    S4 --> S5[5. Priorisation par Matrice Impact/Effort]
    S5 --> S6[6. Implémentation Isolée & Run sur 408 Prompts]
    S6 --> S7{7. Comparaison Delta vs sigma_noise}
    S7 -->|Delta > sigma_noise| S7A[ADOPTION : Brique Gagnante]
    S7 -->|Delta <= sigma_noise| S7B[REJET : Hypothèse Invalidée]
    S7A --> S8[8. Fusion Suprême & Stress Test 808+ Prompts]
```

### Étape 1 : Formaliser l'Objectif
Définir la cible architecturale (ex : réduction de latence sur requêtes simples, cohérence de révision de croyances, validation de code sans crash).

### Étape 2 : Établir la Baseline et Mesurer le Bruit ($\sigma_{\text{noise}}$)
Exécuter **deux fois consécutives** l'architecture de référence sur la **même suite** que les candidats (criblage `strat50`, confirmation `s408`), avec le même juge :
$$\sigma_{\text{noise}} = \max(1.0, |S_{\text{composite}}(\text{Run 1}) - S_{\text{composite}}(\text{Run 2})|)$$
```bash
H=.agents/skills/moa-bench-harness/scripts
.venv/bin/python $H/moa_bench.py run --arch <baseline> --suite strat50 --run-id base_strat50
.venv/bin/python $H/moa_bench.py run --arch <baseline> --suite strat50 --run-id base_strat50_bis
```
> **Forme générale (implémentée dans `compare_runs.py`)** : avec ≥ 2 runs A/A (`--noise` répétable, suite libre), on estime l'écart-type par item des différences A/A $s_{AA}$ et un biais systématique $b$, puis $\sigma_{\text{noise}}(n) = \max\left(1.0,\ s_{AA}\sqrt{2/\pi}/\sqrt{n} + b\right)$. Le bruit aléatoire se moyenne en $1/\sqrt{n}$ : **3 runs A/A sur `dev92` suffisent** pour décider sur une suite plus grande (s808) sans la rejouer ; le biais (latence, contention, dérive du juge) ne se moyenne pas et reste ajouté.
> **Règle absolue** : Aucun gain $\Delta$ inférieur à $\sigma_{\text{noise}}$ ne peut justifier l'adoption d'un changement. Le σ est **re-mesuré** pour chaque suite / juge (jamais une constante codée en dur comme `sigma_noise = 2.0`), et Δ se calcule contre la **baseline**, pas contre l'étape précédente.
> Inclure au moins une fois la baseline **mono-modèle** (`--model qwen2.5:3b`) : un MoA qui ne bat pas son meilleur membre seul est rejeté.

### Étape 3 : Analyser les Motifs d'Échec
Classifier les réponses faibles de la baseline (items à score < 50, section « Pires régressions » de `compare_runs.py`) selon :
* Erreurs de routage (ex : question factuelle envoyée à tort dans un pipeline multi-passes lourd).
* Hallucinations métrologiques ou algorithmiques (code syntaxiquement invalide ou non-exécuté).
* Contradictions normatives (incohérence entre règle générale et exception).

### Étape 4 : Formuler les Hypothèses selon le Template Standard
Chaque hypothèse doit impérativement respecter le gabarit formel :
> *« Si je modifie [Composant X], alors [Métrique Y] s'améliorera tandis que [Contrainte Z] sera préservée, parce que [Mécanisme causal W]. »*

### Étape 5 : Prioriser les Hypothèses
Classer les variations isolées ($M_1, M_2, \dots, M_n$) pour tester en priorité les briques à fort effet de levier (ex: routage en arbre Tier-0 avant les raffinement de prompts).

### Étape 6 : Implémenter et Évaluer de Façon Isolée (criblage `dev42` → confirmation `holdout60`)
* **Criblage** : `dev42` (Alpaca stratifiés, partition **dev**, aucun canonique). **Confirmation** : `dev92`, puis une **seule** mesure sur `holdout60` (`--hypothesis H-… --confirm-holdout`) + `perturbation_probe.py` seulement si le criblage n'est pas un REJECT. `strat50`/`s408`/`canonical8` sont contaminés (vus pendant le développement) → diagnostic seulement (skill `moa-scientific-rigor`, gate G3).
* **Isolation Stricte** : Ne modifier qu'une seule variable à la fois (ex: tester le JTMS seul sur M0, sans activer le routeur Tier-0). Avec les archis générées par `moa-architecture-builder` : `--arch-kwargs '{"variant": {...}}'`.
* **Isolation du SUT** : l'architecture ne reçoit que l'énoncé — jamais `required_facts`, `expected_*`, référence Alpaca ou gold DeepSWE (gate G2 ; `leak_scan.py --arch <tag>`).

### Étape 7 : Décision Empirique (appariée, ITT, avec IC95)
Calculer l'écart apparié (mêmes items ; analyse en intention de traiter : un échec du candidat compte 0) par rapport à la baseline :
$$\Delta = S_{\text{composite}}(M_i) - S_{\text{composite}}(\text{Baseline})$$
* Si $\Delta > \sigma_{\text{noise}}$ **et** borne basse de l'IC95 bootstrap $> 0$ (p corrigé Holm si ≥ 2 candidats) **et** taux d'échec candidat ≤ baseline + 5 pts $\rightarrow$ **ADOPTÉ** (provisoire sur `dev*`, définitif après holdout).
* Si $\Delta \le 0$ (ou IC95 entièrement négatif) $\rightarrow$ **REJETÉ**.
* Sinon $\rightarrow$ **INCONCLUSIF** : agrandir la suite (`dev92`, puis `dev_all`) au lieu de conclure.
* Signaler toute baisse de qualité $\Delta Q < -\sigma$ même si le composite progresse (latence masquant une perte).
```bash
.venv/bin/python .agents/skills/moa-bench-harness/scripts/compare_runs.py --baseline base_dev42 --noise base_dev42_bis \
    --candidate cand_dev42 --report output/YYYY-MM-DD_HHMM_hc_<sujet>.md
```

### Étape 8 : Combinaison des Améliorations & Validation Suprême (808+ Prompts)
* Fusionner **uniquement** les briques adoptées dans une classe ou config dédiée (ex: `TopoSupremeHillClimbingMoA`), puis re-mesurer sur `dev_all` et confirmer sur `holdout120` (les gains ne s'additionnent pas toujours).
* Exécuter le benchmark sur l'ensemble complet des **808 prompts** (`--suite s808` : 800 AlpacaEval + 8 Canoniques) pour le champion final uniquement, en rapportant séparément le sous-ensemble holdout.

---

## 3. 🧠 Protocole d'Évaluation des Mémoires Épistémiques (DEM Shard & JTMS)

L'évaluation d'un système doté d'un shard de persistance (`local_epistemic_shard.db`) ou d'un DAG de maintien de vérité (JTMS) exige un protocole spécifique pour éliminer tout biais d'évaluation.

### A. Le Protocole Dual Cold vs Warm

| Type de Run | Configuration Shard | Objectif Mesuré | Risque Prévenu |
| :--- | :--- | :--- | :--- |
| **Run COLD** | Base SQLite vierge temporaire (`:memory:` ou fichier `.db` éphémère) | Capacité intrinsèque de déduction, pertinence du routeur, performance *de novo*. | Empêche le « cache leakage » et la surévaluation artificielle d'une suite de tests réexécutée. |
| **Run WARM** | Base SQLite pré-alimentée par les runs antérieurs | Efficacité de la réutilisation, économie de tokens, latence des motifs récurrents ($0.00\text{ s}$). | Mesure la fidélité de restitution et le gain opérationnel réel en production. |

> [!WARNING]
> Un run WARM pré-alimenté **sur les mêmes prompts de test** mesure de la mémorisation (ex. DeepSWE warm : 0,0004 s, composite 98,84 vs cold 72,18). Seuls les runs **COLD** alimentent les décisions d'adoption et les classements ; un WARM n'est valide que si le shard a été rempli sur un corpus **disjoint** (ids différents) et doit être rapporté séparément.

### B. Le Test de Réfutation & Rétraction Non-Monotone (Triplets AGM)

Pour évaluer la gestion de vérité (JTMS), les tests ne doivent pas être traités comme des prompts déconnectés, mais en **triplets séquentiels dépendants** :

```
[Prompt 1 : Thèse Normative / Fait Initial]
   ↓
(Génération & Enregistrement dans le Shard : Node_1 = STATUS IN)
   ↓
[Prompt 2 : Antithèse / Avenant Dérogatoire]
   ↓
(Révision JTMS : Node_1 bascule à STATUS OUT, Node_Exception = STATUS IN)
   ↓
[Prompt 3 : Sonde Critique de Réfutation]
   ↓
Évaluation :
   - ÉCHEC CRITIQUE : Le système ressort l'ancien invariant figé du Shard (Hallucination de cache).
   - SUCCÈS : Le système produit la réponse qualifiée en respectant la rétraction du JTMS.
```

### C. Validation Empirique EDB (AST Sandbox)
Pour toute réponse contenant du code ou des calculs formels :
* Extraction des blocs ` ```python ` et soumission immédiate à [`SafeProbeHarness.execute_python_probe()`](file:///Users/julienmiquel/PRIVATE/local-llm/_version/v1/moa_engine/top3_architectures.py).
* Une réponse ne peut être considérée valide si le bloc de test associé renvoie une erreur d'assertion ou une exception de syntaxe AST.

### D. Validation d'Architecture MoA sur le Dataset Officiel DeepSWE (`data/official_deepswe_dataset.json`)
Toute architecture MoA candidate au statut de Champion doit être validée sur le corpus officiel **DeepSWE complet (137 tâches)** intégré via [`local_llm_adk/benchmarks/deepswe_dataset.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/deepswe_dataset.py) et [`local_llm_adk/benchmarks/deepswe_evaluator.py`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/deepswe_evaluator.py) :
* **Track 1 — `R2E-Gym/R2E-Gym-Subset` (`agentica-org/DeepSWE-Preview`)** : 24 issues GitHub réelles stratifiées sur 8 dépôts Python majeurs (`aiohttp`, `datalad`, `numpy`, `orange3`, `pandas`, `pillow`, `scrapy`, `tornado`) avec résumés d'entités AST modifiées, diffs de commits et tests unitaires attendus.
* **Track 2 — `DeepSWE v1.1` (`datacurve/deep-swe` — 113 tâches officielles sur 96 dépôts)** : Les 113 tâches long-horizon complètes du manifeste `datacurve_113_task_manifest` (incluant les 16 tâches d'ancrage calibrées par Hill-Climbing à $\rho = 0.968$ de corrélation de Spearman avec les 70 modèles du leaderboard officiel).
* **Grille de Notation Unitaire DeepSWE (100 points)** :
  1. `Localization Score` (25 pts) : Identification exacte du dépôt, des fichiers cibles (`relevant_files`) et des entités AST (`modified_entities`).
  2. `AST & Sandbox Validity Score` (35 pts) : Validation syntaxique `ast.parse` et exécution sans erreur dans [`SafeProbeHarness`](file:///Users/julienmiquel/PRIVATE/local-llm/_version/v1/moa_engine/top3_architectures.py).
  3. `Invariant Completeness Score` (25 pts) : Couverture des invariants techniques du patch de référence (`required_invariants`).
  4. `Test & Assertion Verification Score` (15 pts) : Présence d'assertions de non-régression et de gestion des cas limites.
  5. `Score Composite Standardisé` : $\text{Composite} = \text{Qualité}_{\text{DeepSWE}} - (0.02 \times \text{Tokens}) - (0.80 \times \text{Latence})$.

---

## 4. ⚡ Protocole de Test Asymétrique $P \neq NP$ (Génération / Vérification) & Boucle RSI DeepSWE

### A. Fondement Théorique : L'Asymétrie Épistémique $P \neq NP$ sans Oracle Cloud
Dans les systèmes d'auto-amélioration récursive (RSI) locaux (`0.5B` à `26B`), utiliser un LLM local comme juge subjectif (*LLM-as-a-Judge*) entraîne un effondrement autophagique (*Model Autophagy Disorder — MAD*) car l'erreur du juge est corrélée aux biais du générateur.

Le **Protocole de Test Asymétrique $P \neq NP$** résout ce problème fondamental sur le domaine de l'ingénierie logicielle complexe (**DeepSWE**) :
* **Génération ($\text{NP-hard}$ / Recherche Arborescente Exponentielle)** : Synthétiser un patch correctif $w$ couvrant plusieurs fichiers/entités (`aiohttp`, `sqlglot`, `tinygrad`, `pandas`, `numpy`, `tornado`) exige d'explorer un espace combinatoire exponentiel de transformations AST et de conditions aux limites.
* **Vérification ($\mathbf{P}$ — Certificat Déterministe en Temps Polynomial Bas)** : Vérifier la validité d'un candidat $w$ pour une tâche $x \in \text{DeepSWE}$ s'exécute en temps polynomial $O(|w|^k)$ (~`0.5 ms` à `15 ms`) via un **Vérificateur Formel en 5 Étapes $V_P(x, w) \in [0, 1]$** dont la probabilité de faux positif tend vers $0$ :

$$\mathbb{P}\big(V_P(x, w) = 1 \implies w \text{ est un patch valide}\big) \approx 1.0 \gg \mathbb{P}\big(\text{Générateur réussit en 1 coup}\big)$$

### B. Le Certificat de Vérification Polynomiale en 5 Étapes (`V_P` Harness)

Chaque réponse/patch candidat $w$ généré sur les **137 tâches officielles DeepSWE** ([`data/official_deepswe_dataset.json`](file:///Users/julienmiquel/PRIVATE/local-llm/data/official_deepswe_dataset.json) : `24` tâches *R2E-Gym/DeepSWE-Preview* + `113` tâches officielles *DeepSWE v1.1 `datacurve/deep-swe`*) est évalué par le pipeline déterministe $\mathbf{P}$ suivant :

1. **`P-Stage 1 : Validité Syntaxique AST & Borne MDL (Kolmogorov)` (`20%`)**
   * Parsing `ast.parse(w)` strict ; rejet immédiat (`0%`) de tout bloc non-compilable ou contenant des stubs creux (`pass`, `...`, `TODO`, `NotImplementedError`).
   * Contrôle de la densité structurelle MDL (pénalisation de l'inflation syntaxique).
2. **`P-Stage 2 : Graphe de Signatures & Entités Modifiées DeepSWE (`25%`)**
   * Inspection par `ast.NodeVisitor` vérifiant la présence exacte des symboles cibles (`modified_entities` : classes, fonctions, méthodes asynchrones) et des invariants structurels (`required_invariants`) exigés par le ticket GitHub / DeepSWE.
3. **`P-Stage 3 : Exécution Sandbox Isolée & Certificat d'Assertions Unitaires (`30%`)**
   * Exécution effective du module candidat et de sa suite d'assertions unitaires (`expected_tests` / `assert`) dans un espace de noms isolé (`SafeProbeHarness`), vérifiant `exit_code == 0` et `0` exception levée.
4. **`P-Stage 4 : Sonde Adversariale de Robustesse aux Limites (*Boundary Fuzzing*) (`15%`)**
   * Injection déterministe en temps $\mathbf{P}$ de vecteurs dégénérés (`None`, collections vides `[]`/`{}`, `0`, `NaN`, bornes négatives, graphes cycliques) sur les fonctions extraites de l'AST pour vérifier l'absence de crash silencieux.
5. **`P-Stage 5 : Audit AST Anti-Triche (`ScientificIntegrityAuditor`) (`10%`)**
   * Vérification statique de l'arbre AST de l'agent garantissant `0` littéral de test codé en dur et `0` multiplicateur synthétique.

### C. Boucle RSI d'Auto-Amélioration Asymétrique $P \neq NP$ sur DeepSWE

```mermaid
flowchart LR
    T["1. Tâche DeepSWE x\n(24 R2E-Gym + 16 v1.1)"] --> GEN["2. Génération NP-Hard\nProposeurs MoA / E-Graph\nSynthèse de K Candidats {w₁..wₖ}"]
    GEN --> VP["3. Vérificateur Temps-P V_P(x, w)\n• AST + MDL\n• Symboles modified_entities\n• Exécution Sandbox Unit Tests\n• Fuzzing aux Limites"]
    VP -->|"V_P(x, w*) = 1\n(Certificat P Validé)"| CRYS["4A. Cristallisation Wake-Sleep\nDistillation System-2 ➜ System-1\ndans TriTierEpistemicShard + E-Graph"]
    VP -->|"V_P(x, w) < 1\n(Témoin d'Échec E(x,w))"| PEARL["4B. Crédit Contrefactuel de Pearl\nAttribution Shapley sur le DAG :\ndo(Synthesizer / Guard / Router)"]
    PEARL --> MUT["5. Mutation Génome AST & Tombstone\nInjection de Garde-Fous AST &\nRé-exécution Asymétrique (Cycle RSI +1)"]
    MUT --> GEN
```

### D. Métrique Composite Spécifique DeepSWE ($S_{\text{DeepSWE}}$)

$$\text{Score Composite DeepSWE} = \Big(0.50 \times \text{Pass@1}_{V_P} + 0.30 \times Q_{\text{AST+Invariants}} + 0.20 \times R_{\text{Boundary}}\Big) - 0.02 \times \text{Tokens}_{\text{moy}} - 0.80 \times \text{Latence}_{\text{moy}}$$

Où :
* $\text{Pass@1}_{V_P} \in [0, 100]$ est le pourcentage de tâches DeepSWE où le certificat polynomial $V_P(x, w)$ valide simultanément la compilation AST, les entités requises et l'exécution sans erreur des tests unitaires.
* $Q_{\text{AST+Invariants}} \in [0, 100]$ mesure la couverture exacte des `modified_entities` et `required_invariants`.
* $R_{\text{Boundary}} \in [0, 100]$ mesure le taux de survie aux sondes adversariales de conditions aux limites.

---

## 5. ⚙️ Environnement d'Exécution & Contraintes Matérielles (Apple M4 Pro, 48 Go unifiés, Metal)

Pour garantir une reproductibilité stricte sur l'infrastructure du projet :

1. **Serveur d'Inférence C++ (`llama-server`, mode routeur)** — configuration **réelle** lancée automatiquement par
   `LlamaServerManager.ensure_server_running()` (`local_llm_adk/inference/llama_server_manager.py`) au premier appel :
   ```bash
   llama.cpp/build/bin/llama-server --models-dir models/gguf --port 8088 --host 127.0.0.1 \
     -ngl 99 -c 8192 -np 1 -t 10 -fa on -ctk q8_0 -ctv q8_0 --models-max 4 \
     --reasoning-format deepseek --reasoning-budget 512
   ```
   * Vérifier via `.venv/bin/python .agents/skills/moa-bench-harness/scripts/preflight.py` (santé 8088/18088, contention, substitutions de modèles).
   * La commande `-np 4 -c 16384` des versions précédentes de ce skill ne concerne que la release figée `_version/v1/`.

2. **Gestion de Concurrence SQLite** :
   * Toujours configurer `sqlite3.connect(db_path, timeout=30.0)` pour prévenir les erreurs `database is locked` lors des écritures multi-threadées.

3. **Parallélisme du Runner** :
   * `max_workers` = nombre de slots `-np` du serveur. Avec la config par défaut (`-np 1`) : **`--workers 1`** — davantage de workers ne fait que mettre les requêtes en file et compte l'attente comme latence (biais observé dans `run_benchmark_google_adk_supreme_808.py`).
   * Un seul processus lourd sur le GPU à la fois : un llama-server 27B (15,8 Go) et un essaim Ollama se partagent ~210 Go/s de bande passante.

---

## 6. 📜 Règle Impérative de Clôture & Maintenance de l'Index

À chaque fois qu'un benchmark ou une synthèse de test est achevé :
1. **Données brutes** : conservées par le harnais dans `output/moa_runs/<run_id>/` (`meta.json`, `responses.jsonl`, `judgements__<juge>.jsonl` : prompts, latences, tokens, routes, scores, replis). Scripts spécialisés (DeepSWE, AGM) : `output/YYYY-MM-DD_benchmark_<nom>_results.json` (même convention de nom que les rapports).
2. **Rapport Markdown** généré depuis les données (`compare_runs.py --report output/YYYY-MM-DD_HHMM_<nom>.md`), avec `**Date**: YYYY-MM-DD HH:MM` en tête (format lu par l'indexeur) — jamais de conclusion rédigée en dur. **Le nom de fichier (`.md` comme `.json` de résultats) commence toujours par la date : `YYYY-MM-DD_HHMM_<sujet>.md|.json`** (ex. `output/2026-09-27_comparatif_etape1_ref3_vs_etape2_ref4_808.md`) ; `compare_runs.py` ajoute le préfixe s'il manque, les rapports écrits à la main doivent le respecter.
3. **Exécuter impérativement le hook d'indexation** (automatique avec `compare_runs.py --report`) :
   ```bash
   .venv/bin/python build_rapport_index.py
   ```
4. **Vérifier** que [`_rapport_index.md`](file:///Users/julienmiquel/PRIVATE/local-llm/_rapport_index.md) et [`output/_rapport_index.md`](file:///Users/julienmiquel/PRIVATE/local-llm/output/_rapport_index.md) intègrent bien le nouveau document dans leur table chronologique.
5. **Journaliser la décision** : `.venv/bin/python .agents/skills/moa-research-loop/scripts/research_journal.py decide <H-id> ...`.

---

## 7. ⚠️ Pièges de Mesure Connus (audit du dépôt, 2026-09-26)

| Piège | Où | Conséquence | Parade |
|---|---|---|---|
| `GeminiJudge.evaluate` renvoyait **80** sur toute erreur API/parse (score manquant compris) | `local_llm_adk/evaluators/gemini_judge.py` | Runs faibles gonflés (scores antérieurs au 2026-09-26) | Corrigé : clé `judge_fallback` (80 conservé pour compat.) ; harnais : exclusion + `--retry-fallbacks` |
| Score **heuristique** (longueur/ponctuation) présenté comme qualité | `evaluate_single_response`, `run_hill_climbing_rsi.py:260` (dashboard RSI) | Q808 96,11 non comparable | Juge Gemini unique, signature stockée |
| Recopie du cache baseline pour les prompts « non interceptés » | `run_benchmark_on_dataset()` série RSI | Δ calculés sur quelques prompts, bruit jamais re-mesuré | Chaque candidat régénère toute la suite |
| Juges mélangés (2.5 → 3.8-flash, T=1.0) | 27 scripts | Classements incohérents | Re-juger via `moa_bench.py judge` avant comparaison |
| « Tokens » = mots, ordre d'arguments du composite variable | 3 implémentations | Composite faux | `composite(quality=, latency_s=, cost_units=)` |
| Substitution silencieuse de modèles (gemma3n, coder → qwen2.5_3b) | `MODEL_ID_MAP` | « Essaim hétérogène » en réalité homogène | `preflight.py --arch` bloquant |
| Faux texte de repli backend (0,05 s) compté comme réponse | `query_llama_server` / `query_local_ollama` | Latence et qualité faussées | clé `backend_fallback` + exclusion |
| Réponses **codées en dur** (ISS, géostationnaire) | `google_adk_supreme_moa.py`, `top3_architectures.py` (retirées le 2026-09-26 ; restent dans `_version/v1/`) | Canoniques scientifiques truqués avant cette date | Ne pas citer les scores antérieurs ; re-mesurer |
| Matrice globale en dictionnaire codé en dur | `update_matrix_report.py`, `build_matrix_report.py` | Chiffres non reproductibles | Rapports générés depuis `output/moa_runs/` |
| Qualité jugée sur 6 canoniques seulement (808 chronométrés) | `run_benchmark_google_adk_supreme_808.py` | « Validation 808 » trompeuse | Juger toute la suite |
| **`required_facts` / `missed_final`** passés à l'architecture et réinjectés dans le prompt de raffinement (77 fichiers, 26 réinjections) | familles elastic, dag_voting, cot, frontier, master, nextgen, ultimate, titan, `super_moa_engine` | Le SUT reçoit la réponse attendue | Signature `execute(prompt, **mécanisme)` ; `leak_scan` R6c/R6d |
| Routage / prompts calés sur la formulation des canoniques | supreme, cosci_12/13, nano-swarm, `tri_tier_epistemic_shard.py` | Sur-ajustement invisible sur `strat50` | Mesurer sur `dev*`/`holdout*` + `perturbation_probe` |
| Réponses construites depuis le gold / la référence Alpaca, scores fabriqués | `run_official_deepswe_moa_validation.py`, `run_p_vs_np_asymmetric_*`, `run_autonomous_10_loops_rsi_agent.py`, `run_unified_m100_*`, `run_sesa_omega_v6_*` | Rapports non probants | Liste complète : rapport d'audit §3 |
| Fichiers/symboles gold dans le prompt DeepSWE | `benchmarks/deepswe_dataset.py` L325-331 | Localisation triviale | Retirer du prompt (remédiation proposée) |

Taxonomie complète (F1–F10), gates G1–G6 et outils (`leak_scan.py`, `perturbation_probe.py`, suites dev/holdout) : skill [`moa-scientific-rigor`](file:///Users/julienmiquel/PRIVATE/local-llm/.agents/skills/moa-scientific-rigor/SKILL.md) ; audit : [rapport_audit_fuites_reponses_2026-09-26.md](file:///Users/julienmiquel/PRIVATE/local-llm/output/rapport_audit_fuites_reponses_2026-09-26.md).

