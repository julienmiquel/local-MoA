---
name: deepswe
description: |
  Guide complet, API Python et workflows d'exécution pour utiliser le dataset officiel DeepSWE
  (`R2E-Gym/R2E-Gym-Subset` de `agentica-org/DeepSWE-Preview` + `datacurve/deep-swe` v1.1 / `LocalLLaMA/deepswe-mini`)
  dans le processus de validation et d'optimisation d'architectures Mixture-of-Agents (MoA), RSI et System-3.

  Utiliser ce skill dès que l'utilisateur ou un agent souhaite :
    1. Télécharger, inspecter ou rafraîchir le dataset officiel DeepSWE (`data/official_deepswe_dataset.json` et `data/deepswe_mini_16.jsonl`).
    2. Valider une architecture MoA (`M00_Baseline_FlatMoA`, `TopoSupremeHillClimbingMoA`, `AutonomousRSIChampionM10`, `TopoSupremeOmega_M100_System3_v5`, ou une nouvelle topologie) sur les 40 tâches officielles DeepSWE.
    3. Évaluer la localisation d'entités AST (`modified_entity_summaries`), la validité d'exécution sandbox (`SafeProbeHarness`), la complétude des invariants et les assertions unitaires (`expected_output_json`).
    4. Comparer les performances en protocole Dual Cold vs Warm (`TriTierEpistemicShard`) avec le Score Composite standardisé (`Q - 0.02 * Tokens - 0.80 * Latence`).
    5. Intégrer la tranche `official_deepswe_40` au corpus unifié de 861 prompts via `load_all_available_corpora()`.
license: Apache-2.0
metadata:
  version: v1
  author: Antigravity AI
---

# 🛠️ Skill Officiel DeepSWE — Validation d'Architectures MoA & Ingénierie Logicielle Exécutable

Ce skill fournit l'infrastructure complète pour charger, exécuter et auditer le benchmark officiel **DeepSWE** sur les architectures locales **Mixture-of-Agents (MoA)** propulsées par `llama-server` (Apple Silicon Metal MPS) et vérifiées par bac à sable AST (`SafeProbeHarness`).

---

## 1. 📦 Architecture du Corpus Officiel DeepSWE (`data/official_deepswe_dataset.json`)

Le corpus officiel unifié dans [`data/official_deepswe_dataset.json`](file:///Users/julienmiquel/PRIVATE/local-llm/data/official_deepswe_dataset.json) regroupe **40 tâches de validation d'ingénierie logicielle** réparties sur **21 dépôts open-source distincts** ainsi que le manifeste complet des **113 tâches de `datacurve/deep-swe` v1.1** :

| Track | Source HuggingFace Officielle | Nb Tâches | Dépôts Couverts | Contenu & Métadonnées |
| :--- | :--- | :---: | :--- | :--- |
| **Track 1** | `R2E-Gym/R2E-Gym-Subset`<br>*(Dataset officiel de `agentica-org/DeepSWE-Preview`)* | **24** *(stratifiées : 3 issues × 8 dépôts)* | `aiohttp`, `datalad`, `numpy`, `orange3`, `pandas`, `pillow`, `scrapy`, `tornado` | Énoncé GitHub (`problem_statement`), fichiers pertinents (`relevant_files`), entités AST modifiées (`modified_entity_summaries`), diff de référence (`parsed_commit_content`) et résultats de tests attendus (`expected_output_json`). |
| **Track 2** | `datacurve/deep-swe` v1.1 &<br>`LocalLLaMA/deepswe-mini` | **16** *(sous-ensemble calibré sur les 113 tâches)* | `aiomonitor`, `bandit`, `dasel`, `dynamodb-toolbox`, `expr`, `ipython`, `koota`, `narwhals`, `ofetch`, `prometheus`, `scc`, `shiki`, `sqlglot`, `tinygrad`, `zoxide` | Sélectionné par Hill-Climbing sur les 70 modèles du leaderboard DeepSWE v1.1 (**Spearman $\rho = 0.968$**, concordance de **99,6 %** dès 10 pts d'écart). |

---

## 2. ⚡ Commandes Prêtes à l'Emploi (Workflows Standards)

### A. Construire ou Rafraîchir le Cache Local DeepSWE
Télécharge et assemble les données officielles depuis HuggingFace dans [`data/official_deepswe_dataset.json`](file:///Users/julienmiquel/PRIVATE/local-llm/data/official_deepswe_dataset.json) et [`data/deepswe_mini_16.jsonl`](file:///Users/julienmiquel/PRIVATE/local-llm/data/deepswe_mini_16.jsonl) :

```bash
.venv/bin/python local_llm_adk/benchmarks/deepswe_dataset.py
```

### B. Lancer le Banc Complet de Validation d'Architecture MoA (40 Tâches, Cold & Warm)
Exécute les 5 configurations d'architectures MoA (`M00_Baseline_FlatMoA`, `TopoSupremeHillClimbingMoA`, `AutonomousRSIChampionM10`, `TopoSupremeOmega_M100_System3_v5 [COLD]` et `[WARM]`) sur `llama-server` (Port `8088`, `-np 4`), persiste le JSON brut, génère le rapport Markdown et met à jour `_rapport_index.md` :

```bash
.venv/bin/python run_official_deepswe_moa_validation.py
```

### C. Tester Rapide / Filtré via le Script Utilitaire du Skill (`validate_single_moa_on_deepswe.py`)
Permet de tester rapidement un sous-ensemble de tâches (par dépôt, par track ou avec `--limit`) :

```bash
# Tester sur 5 tâches DeepSWE (validation rapide Hill-Climbing)
.venv/bin/python skills/deepswe/scripts/validate_single_moa_on_deepswe.py --limit 5

# Filtrer uniquement sur un dépôt spécifique (ex: pandas ou tinygrad)
.venv/bin/python skills/deepswe/scripts/validate_single_moa_on_deepswe.py --repo pandas
```

---

## 3. 📐 Grille d'Évaluation Unitaire DeepSWE (5 Axes & Score Composite)

L'évaluateur [`DeepSWEArchitectureEvaluator`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/benchmarks/deepswe_evaluator.py) note chaque réponse sur **100 points de Qualité ($Q_{\text{DeepSWE}}$)** avant application de la pénalité coût/latence :

```mermaid
flowchart LR
    T["Tâche Officielle DeepSWE<br>(Issue + Fichiers + Entités AST)"] --> MOA["Architecture MoA Candidate<br>(llama-server Port 8088)"]
    MOA --> E1["1. Localisation AST (/25 pts)<br>Repo + relevant_files + modified_entities"]
    MOA --> E2["2. Validité AST & Sandbox (/35 pts)<br>ast.parse + SafeProbeHarness"]
    MOA --> E3["3. Complétude Invariants (/25 pts)<br>Couverture required_invariants"]
    MOA --> E4["4. Assertions & Tests (/15 pts)<br>assert / def test_ + edge cases"]
    E1 & E2 & E3 & E4 --> Q["Qualité DeepSWE (/100)"]
    Q --> COMP["Score Composite Standardisé<br>Q - 0.02 * Tokens - 0.80 * Latence"]
```

| Axe d'Évaluation | Barème | Critère Vérifié |
| :--- | :---: | :--- |
| **1. `localization_score`** | **0 – 25 pts** | Mention explicite du `repo_name`, des fichiers impactés (`relevant_files`) et des symboles AST cibles (`modified_entities`). |
| **2. `ast_validity_score`** | **0 – 35 pts** | Extraction du bloc ` ```python `, validation syntaxique `ast.parse` et exécution réelle dans [`SafeProbeHarness.execute_python_probe()`](file:///Users/julienmiquel/PRIVATE/local-llm/_version/v1/moa_engine/top3_architectures.py). |
| **3. `invariant_completeness_score`** | **0 – 25 pts** | Proportion des invariants techniques (`required_invariants`) effectivement présents dans le patch et l'analyse. |
| **4. `test_verification_score`** | **0 – 15 pts** | Présence de fonctions de test (`def test_...`), d'assertions unitaires (`assert ...`) et de garde-fous d'erreur (`try/except`, `return`). |
| **5. `composite_score`** | **Formule** | $\text{Composite} = Q_{\text{DeepSWE}} - (0.02 \times \text{Tokens}) - (0.80 \times \text{Latence}_{\text{s}})$. |

---

## 4. 💻 Intégration Programmatique dans Vos Scripts Python

### Exemple 1 : Évaluer une Nouvelle Architecture MoA sur DeepSWE

```python
import time
from local_llm_adk.benchmarks import (
    load_official_deepswe_tasks,
    DeepSWEArchitectureEvaluator,
)

# 1. Charger les 40 tâches officielles (ou un sous-ensemble avec limit=10)
tasks = load_official_deepswe_tasks(limit=10)

# 2. Boucle d'évaluation sur votre architecture MoA
for task in tasks:
    t0 = time.perf_counter()
    response_text = my_moa_agent.invoke(task.problem_statement)
    latency = time.perf_counter() - t0
    tokens = len(response_text.split())

    eval_result = DeepSWEArchitectureEvaluator.evaluate_response(
        task=task,
        response_text=response_text,
        latency_seconds=latency,
        tokens=tokens,
        architecture_name="MyCustomMoA_v1",
        mode="COLD",
    )
    print(f"{task.task_id}: Qualité={eval_result.quality_score}/100 | Composite={eval_result.composite_score}")
```

### Exemple 2 : Charger le Corpus Unifié Complet (861 Prompts & Tâches SWE)

```python
from run_final_champion_all_prompts_benchmark import load_all_available_corpora

corpora = load_all_available_corpora()
print("AlpacaEval 805 :", len(corpora["alpaca_805"]))
print("Canonical 8    :", len(corpora["canonical_8"]))
print("Long-Form 5    :", len(corpora["long_form_5"]))
print("AGM Triplets 3 :", len(corpora["agm_triplets_3"]))
print("DeepSWE 40     :", len(corpora["official_deepswe_40"]))
# Total = 861 prompts et tâches de validation !
```

---

## 5. 📜 Règles d'Intégrité & Maintenance de `_rapport_index.md`

1. **Vérification du serveur C++ `llama-server`** : Toujours vérifier `curl -s http://127.0.0.1:8088/health` avant un run de validation.
2. **Isolation Cold vs Warm** : Toujours évaluer une nouvelle architecture d'abord sur un `TriTierEpistemicShard` vierge (`mode="COLD"`) avant de mesurer l'accélération de persistance (`mode="WARM"`).
3. **Nom des rapports et JSON de résultats** : toujours `output/YYYY-MM-DD_HHMM_<sujet>.md` / `output/YYYY-MM-DD_HHMM_<sujet>.json` (date du jour en tête, ex. `output/YYYY-MM-DD_HHMM_deepswe_validation_<arch>_results.json`). Ne pas renommer les fichiers historiques référencés par les scripts.
4. **Hook obligatoire de réindexation** : Après chaque création ou mise à jour d'un rapport `.md` dans `output/`, exécuter systématiquement :
   ```bash
   .venv/bin/python build_rapport_index.py
   ```
5. **Limite de l'évaluateur** : pour les 113 tâches `datacurve/deep-swe` v1.1, les `required_invariants` sont **synthétisés** à partir des tokens de dépôt/fonctionnalité (`deepswe_dataset.py` ~L485) — le score d'invariants y est un proxy lexical, pas une exécution des tests officiels. Le rapporter comme tel ; privilégier `Pass@1_{V_P}` (exécution sandbox) pour décider.
6. **Serveur** : `LlamaServerManager` démarre llama-server en `-np 1` → exécuter les tâches séquentiellement (le runner à 4 workers mesure de l'attente). Vérifier avec `.agents/skills/moa-bench-harness/scripts/preflight.py`.
7. **Méthodologie** : hypothèses et décisions via le skill `moa-research-loop` (journal `research_journal.py`) ; règles statistiques dans `moa-test-protocol`.
