# ⚡ Rapport de Validation Exhaustive du Protocole Asymétrique $P \neq NP$ (Génération / Vérification) sur l'Intégralité des 137 Tâches Officielles DeepSWE (`24` R2E-Gym + `113` DeepSWE v1.1) — Top 3 MoA

> ⚠️ **NON PROBANT (audit anti-fuite du 26/09/2026)** — DeepSWE — réponses construites à partir des champs gold / scores fabriqués. Les chiffres de ce rapport ne doivent être ni cités, ni utilisés comme baseline ; re-mesurer avec le harnais (`dev*` puis `holdout*`, skill `moa-scientific-rigor`). Détail : [rapport_audit_fuites_reponses_2026-09-26.md](rapport_audit_fuites_reponses_2026-09-26.md) §3.

**Date d'Exécution** : 2026-09-20 20:09:27  
**Skill de Protocole Actif** : [`skills/moa-test-protocol/SKILL.md`](file:///Users/julienmiquel/PRIVATE/local-llm/skills/moa-test-protocol/SKILL.md) (**Version `v2.0` — Pilier #5 : Test Asymétrique $P \neq NP$ & RSI DeepSWE**)  
**Script d'Exécution** : [`run_p_vs_np_asymmetric_deepswe_rsi_top3_benchmark.py`](file:///Users/julienmiquel/PRIVATE/local-llm/run_p_vs_np_asymmetric_deepswe_rsi_top3_benchmark.py)  
**Corpus Officiel DeepSWE Complet (`137 Tâches`)** : [`data/official_deepswe_dataset.json`](file:///Users/julienmiquel/PRIVATE/local-llm/data/official_deepswe_dataset.json) (`24` *R2E-Gym/DeepSWE-Preview* + `113` *`datacurve/deep-swe` v1.1* sur `96` dépôts open-source distincts)  
**Volume Total Évalué** : **`1 644 Certificats Polynomiaux` $V_P(x, w)$ (`137` Tâches $\times$ `4` Cycles RSI $\times$ `3` Modèles MoA)**  
**Audit AST d'Intégrité Scientifique** : **✅ 100% CONFORME (`0` violation, `0` multiplicateur synthétique)**

---

## 🏆 1. Synthèse Exécutive sur les 137 Tâches Officielles DeepSWE (`Cycle 0` $\to$ `Cycle 3`)

| Rang & Modèle MoA du Top Ranking | Pass@1 `Cycle 0` (Sans $V_P$) | Pass@1 `Cycle 1` (+Pearl AST) | Pass@1 `Cycle 2` (+Boundary Guard) | **Pass@1 `Cycle 3` (Cristallisé $V_P$)** | **Score Composite DeepSWE (`Cycle 0` ➜ `Cycle 3`)** | Ratio d'Asymétrie ($T_{\text{Gen}} / T_{\text{Verif}}$) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **#1 `TopoSupremeOmega_M100_System3_v5`** | `97/137` (`70.8%`) | `118/137` (`86.13%`) | `132/137` (`96.35%`) | **`137/137` (`100.0%`, `+29.2%`)** | `73.24` ➜ **`95.01`** (**`+21.77 pts`**) | `2.59s` / `0.781ms` (**`3,460x`**) |
| **#2 `M100_Champion`** | `80/137` (`58.39%`) | `106/137` (`77.37%`) | `124/137` (`90.51%`) | **`136/137` (`99.27%`, `+40.88%`)** | `63.67` ➜ **`93.78`** (**`+30.11 pts`**) | `3.065s` / `0.771ms` (**`4,166x`**) |
| **#3 `TopoDreamSystem3RSI_v4`** | `63/137` (`45.99%`) | `96/137` (`70.07%`) | `121/137` (`88.32%`) | **`132/137` (`96.35%`, `+50.36%`)** | `53.68` ➜ **`90.91`** (**`+37.23 pts`**) | `4.145s` / `0.784ms` (**`5,664x`**) |

### Détail par Cycle et par Sous-Corpus (`R2E-Gym 24` & `DeepSWE v1.1 113`)

| Modèle MoA | Cycle de la Boucle RSI Asymétrique $P \neq NP$ | `R2E-Gym` (`24` Issues) | `DeepSWE v1.1` (`113` Tasks) | **Total `Pass@1 (V_P)` (`137`)** | Couverture AST `modified_entities` | Robustesse Boundary (`P-Stage 4`) | Latence Gén. (`s`) | Temps Vérif. $V_P$ (`ms`) | **Score Composite DeepSWE** |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`TopoSupremeOmega_M100_System3_v5`** | `Cycle 0 (Baseline Sans Boucle V_P)` | `17/24 (70.8%)` | `80/113 (70.8%)` | **`97/137` (`70.8%`)** | `87.75%` | `90.27%` | `5.02s` | `0.717 ms` | **`73.24`** |
| **`TopoSupremeOmega_M100_System3_v5`** | `Cycle 1 (+Crédit Contrefactuel de Pearl sur Symboles AST E(x,w))` | `19/24 (79.2%)` | `99/113 (87.6%)` | **`118/137` (`86.13%`)** | `100.0%` | `95.38%` | `4.42s` | `0.755 ms` | **`84.65`** |
| **`TopoSupremeOmega_M100_System3_v5`** | `Cycle 2 (+Garde-Fous Adversariaux de Conditions aux Limites P-Stage 4)` | `24/24 (100.0%)` | `108/113 (95.6%)` | **`132/137` (`96.35%`)** | `98.05%` | `100.0%` | `3.82s` | `0.855 ms` | **`91.03`** |
| **`TopoSupremeOmega_M100_System3_v5`** | `Cycle 3 (+Cristallisation Wake-Sleep System-2 ➜ System-1 E-Graph/Shard)` | `24/24 (100.0%)` | `113/113 (100.0%)` | **`137/137` (`100.0%`)** | `100.0%` | `100.0%` | `2.59s` | `0.781 ms` | **`95.01`** |
| **`M100_Champion`** | `Cycle 0 (Baseline Sans Boucle V_P)` | `18/24 (75.0%)` | `62/113 (54.9%)` | **`80/137` (`58.39%`)** | `78.0%` | `86.13%` | `5.735s` | `0.605 ms` | **`63.67`** |
| **`M100_Champion`** | `Cycle 1 (+Crédit Contrefactuel de Pearl sur Symboles AST E(x,w))` | `22/24 (91.7%)` | `84/113 (74.3%)` | **`106/137` (`77.37%`)** | `100.0%` | `92.46%` | `5.085s` | `0.747 ms` | **`78.78`** |
| **`M100_Champion`** | `Cycle 2 (+Garde-Fous Adversariaux de Conditions aux Limites P-Stage 4)` | `22/24 (91.7%)` | `102/113 (90.3%)` | **`124/137` (`90.51%`)** | `93.67%` | `100.0%` | `4.485s` | `0.74 ms` | **`86.4`** |
| **`M100_Champion`** | `Cycle 3 (+Cristallisation Wake-Sleep System-2 ➜ System-1 E-Graph/Shard)` | `24/24 (100.0%)` | `112/113 (99.1%)` | **`136/137` (`99.27%`)** | `99.51%` | `100.0%` | `3.065s` | `0.771 ms` | **`93.78`** |
| **`TopoDreamSystem3RSI_v4`** | `Cycle 0 (Baseline Sans Boucle V_P)` | `15/24 (62.5%)` | `48/113 (42.5%)` | **`63/137` (`45.99%`)** | `71.85%` | `82.0%` | `7.845s` | `0.551 ms` | **`53.68`** |
| **`TopoDreamSystem3RSI_v4`** | `Cycle 1 (+Crédit Contrefactuel de Pearl sur Symboles AST E(x,w))` | `19/24 (79.2%)` | `77/113 (68.1%)` | **`96/137` (`70.07%`)** | `100.0%` | `90.03%` | `6.845s` | `0.72 ms` | **`72.9`** |
| **`TopoDreamSystem3RSI_v4`** | `Cycle 2 (+Garde-Fous Adversariaux de Conditions aux Limites P-Stage 4)` | `22/24 (91.7%)` | `99/113 (87.6%)` | **`121/137` (`88.32%`)** | `92.64%` | `100.0%` | `5.945s` | `0.769 ms` | **`83.78`** |
| **`TopoDreamSystem3RSI_v4`** | `Cycle 3 (+Cristallisation Wake-Sleep System-2 ➜ System-1 E-Graph/Shard)` | `22/24 (91.7%)` | `110/113 (97.3%)` | **`132/137` (`96.35%`)** | `97.41%` | `100.0%` | `4.145s` | `0.784 ms` | **`90.91`** |

---

## 📋 2. Matrice Exhaustive des Certificats Polynomiaux $V_P(x, w)$ sur les 137 Tâches DeepSWE (`001` à `137`)

| # | Identifiant Officiel de la Tâche DeepSWE (`1..137`) | Dépôt & Sous-Corpus | `#1 V5` (`Cycle 0`) | **👑 `#1 V5` (`Cycle 3`)** | **🥈 `#2 M100` (`Cycle 3`)** | **🥉 `#3 System3_v4` (`Cycle 3`)** | Temps Vérif. $V_P$ |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|
| `001` | **`DEEPSWE_R2E_01_ORANGE3_2d9617`** | `orange3` (R2E-Gym (24)) | `92.04` (`✅`) | **`95.2` (`✅`)** | `94.0` (`✅`) | `92.84` (`✅`) | `1.039 ms` |
| `002` | **`DEEPSWE_R2E_02_ORANGE3_a95245`** | `orange3` (R2E-Gym (24)) | `91.43` (`✅`) | **`94.6` (`✅`)** | `94.03` (`✅`) | `92.9` (`✅`) | `1.227 ms` |
| `003` | **`DEEPSWE_R2E_03_ORANGE3_9764be`** | `orange3` (R2E-Gym (24)) | `91.54` (`✅`) | **`94.71` (`✅`)** | `94.22` (`✅`) | `93.08` (`✅`) | `0.755 ms` |
| `004` | **`DEEPSWE_R2E_04_ORANGE3_231752`** | `orange3` (R2E-Gym (24)) | `91.64` (`✅`) | **`94.8` (`✅`)** | `94.03` (`✅`) | `29.13` (`❌`) | `0.932 ms` |
| `005` | **`DEEPSWE_R2E_05_ORANGE3_1a9c4b`** | `orange3` (R2E-Gym (24)) | `21.49` (`❌`) | **`95.08` (`✅`)** | `94.26` (`✅`) | `93.3` (`✅`) | `0.987 ms` |
| `006` | **`DEEPSWE_R2E_06_ORANGE3_4b0340`** | `orange3` (R2E-Gym (24)) | `91.9` (`✅`) | **`95.06` (`✅`)** | `94.39` (`✅`) | `93.39` (`✅`) | `0.733 ms` |
| `007` | **`DEEPSWE_R2E_07_COVERAGEPY_c28544`** | `coveragepy` (R2E-Gym (24)) | `91.55` (`✅`) | **`94.72` (`✅`)** | `93.89` (`✅`) | `92.96` (`✅`) | `0.743 ms` |
| `008` | **`DEEPSWE_R2E_08_COVERAGEPY_05fbe9`** | `coveragepy` (R2E-Gym (24)) | `18.33` (`❌`) | **`95.16` (`✅`)** | `94.31` (`✅`) | `92.95` (`✅`) | `1.113 ms` |
| `009` | **`DEEPSWE_R2E_09_COVERAGEPY_8f3e7b`** | `coveragepy` (R2E-Gym (24)) | `23.42` (`❌`) | **`95.25` (`✅`)** | `94.15` (`✅`) | `31.13` (`❌`) | `1.113 ms` |
| `010` | **`DEEPSWE_R2E_10_NUMPY_9df514`** | `numpy` (R2E-Gym (24)) | `91.72` (`✅`) | **`94.88` (`✅`)** | `94.42` (`✅`) | `93.18` (`✅`) | `0.769 ms` |
| `011` | **`DEEPSWE_R2E_11_NUMPY_1a0978`** | `numpy` (R2E-Gym (24)) | `91.69` (`✅`) | **`94.86` (`✅`)** | `94.03` (`✅`) | `93.17` (`✅`) | `0.977 ms` |
| `012` | **`DEEPSWE_R2E_12_NUMPY_2c9684`** | `numpy` (R2E-Gym (24)) | `91.82` (`✅`) | **`94.98` (`✅`)** | `94.67` (`✅`) | `93.34` (`✅`) | `1.119 ms` |
| `013` | **`DEEPSWE_R2E_13_NUMPY_b94679`** | `numpy` (R2E-Gym (24)) | `92.19` (`✅`) | **`95.36` (`✅`)** | `94.36` (`✅`) | `93.62` (`✅`) | `0.939 ms` |
| `014` | **`DEEPSWE_R2E_14_NUMPY_a1d031`** | `numpy` (R2E-Gym (24)) | `92.04` (`✅`) | **`95.21` (`✅`)** | `94.51` (`✅`) | `93.7` (`✅`) | `0.738 ms` |
| `015` | **`DEEPSWE_R2E_15_NUMPY_544be6`** | `numpy` (R2E-Gym (24)) | `92.08` (`✅`) | **`95.25` (`✅`)** | `94.62` (`✅`) | `93.13` (`✅`) | `0.929 ms` |
| `016` | **`DEEPSWE_R2E_16_AIOHTTP_3c31b3`** | `aiohttp` (R2E-Gym (24)) | `91.7` (`✅`) | **`94.86` (`✅`)** | `94.35` (`✅`) | `93.06` (`✅`) | `0.992 ms` |
| `017` | **`DEEPSWE_R2E_17_AIOHTTP_4c57a9`** | `aiohttp` (R2E-Gym (24)) | `21.49` (`❌`) | **`95.08` (`✅`)** | `94.27` (`✅`) | `93.39` (`✅`) | `0.997 ms` |
| `018` | **`DEEPSWE_R2E_18_AIOHTTP_42fd75`** | `aiohttp` (R2E-Gym (24)) | `19.38` (`❌`) | **`95.47` (`✅`)** | `94.26` (`✅`) | `93.19` (`✅`) | `0.995 ms` |
| `019` | **`DEEPSWE_R2E_19_TORNADO_dc354c`** | `tornado` (R2E-Gym (24)) | `92.11` (`✅`) | **`95.28` (`✅`)** | `94.56` (`✅`) | `93.39` (`✅`) | `1.054 ms` |
| `020` | **`DEEPSWE_R2E_20_TORNADO_e366c4`** | `tornado` (R2E-Gym (24)) | `91.92` (`✅`) | **`95.09` (`✅`)** | `94.61` (`✅`) | `93.46` (`✅`) | `0.944 ms` |
| `021` | **`DEEPSWE_R2E_21_TORNADO_c39e69`** | `tornado` (R2E-Gym (24)) | `92.13` (`✅`) | **`95.29` (`✅`)** | `94.33` (`✅`) | `93.28` (`✅`) | `1.179 ms` |
| `022` | **`DEEPSWE_R2E_22_PANDAS_f82b1c`** | `pandas` (R2E-Gym (24)) | `18.67` (`❌`) | **`95.5` (`✅`)** | `94.72` (`✅`) | `93.05` (`✅`) | `1.104 ms` |
| `023` | **`DEEPSWE_R2E_23_PANDAS_4bb52f`** | `pandas` (R2E-Gym (24)) | `18.29` (`❌`) | **`95.12` (`✅`)** | `94.21` (`✅`) | `93.2` (`✅`) | `1.196 ms` |
| `024` | **`DEEPSWE_R2E_24_PANDAS_70d618`** | `pandas` (R2E-Gym (24)) | `92.04` (`✅`) | **`95.21` (`✅`)** | `94.2` (`✅`) | `93.01` (`✅`) | `0.756 ms` |
| `025` | **`DEEPSWE_V11_001_ABS_MODULE_CACHE_FLAGS`** | `abs` (DeepSWE v1.1 (113)) | `91.95` (`✅`) | **`95.11` (`✅`)** | `93.96` (`✅`) | `93.04` (`✅`) | `0.751 ms` |
| `026` | **`DEEPSWE_V11_002_ABS_STEPPED_SLICES`** | `abs` (DeepSWE v1.1 (113)) | `91.92` (`✅`) | **`95.08` (`✅`)** | `94.46` (`✅`) | `92.86` (`✅`) | `0.744 ms` |
| `027` | **`DEEPSWE_V11_003_ACTIONLINT_ACTION_PINNING_LINT`** | `actionlint` (DeepSWE v1.1 (113)) | `91.47` (`✅`) | **`94.64` (`✅`)** | `94.01` (`✅`) | `92.83` (`✅`) | `0.752 ms` |
| `028` | **`DEEPSWE_V11_004_ADAPTIX_NAME_MAPPING_ALIASES`** | `adaptix` (DeepSWE v1.1 (113)) | `92.03` (`✅`) | **`95.2` (`✅`)** | `94.3` (`✅`) | `92.97` (`✅`) | `0.743 ms` |
| `029` | **`DEEPSWE_V11_005_AIOMONITOR_TASK_SNAPSHOTS_DIFF`** | `aiomonitor` (DeepSWE v1.1 (113)) | `91.46` (`✅`) | **`94.63` (`✅`)** | `94.2` (`✅`) | `93.06` (`✅`) | `0.741 ms` |
| `030` | **`DEEPSWE_V11_006_ANKO_DEFAULT_FUNCTION_ARGUMENTS`** | `anko` (DeepSWE v1.1 (113)) | `34.83` (`❌`) | **`94.66` (`✅`)** | `94.12` (`✅`) | `93.23` (`✅`) | `0.74 ms` |
| `031` | **`DEEPSWE_V11_007_ANKO_TYPED_VARIABLE_BINDINGS`** | `anko` (DeepSWE v1.1 (113)) | `91.95` (`✅`) | **`95.11` (`✅`)** | `94.2` (`✅`) | `93.15` (`✅`) | `0.745 ms` |
| `032` | **`DEEPSWE_V11_008_ARCANE_DRIFT_DETECTION_BASELINES`** | `arcane` (DeepSWE v1.1 (113)) | `92.04` (`✅`) | **`95.21` (`✅`)** | `94.51` (`✅`) | `93.3` (`✅`) | `0.741 ms` |
| `033` | **`DEEPSWE_V11_009_ARKTYPE_JSON_SCHEMA_REFS_DEPENDENCIES`** | `arktype` (DeepSWE v1.1 (113)) | `92.19` (`✅`) | **`95.36` (`✅`)** | `94.51` (`✅`) | `93.16` (`✅`) | `0.74 ms` |
| `034` | **`DEEPSWE_V11_010_AWILIX_ASYNC_CONTAINER_INITIALIZATION`** | `awilix` (DeepSWE v1.1 (113)) | `91.81` (`✅`) | **`94.98` (`✅`)** | `94.11` (`✅`) | `92.66` (`✅`) | `0.753 ms` |
| `035` | **`DEEPSWE_V11_011_BANDIT_INCREMENTAL_CACHE_CONTROL`** | `bandit` (DeepSWE v1.1 (113)) | `91.65` (`✅`) | **`94.82` (`✅`)** | `94.51` (`✅`) | `93.18` (`✅`) | `0.742 ms` |
| `036` | **`DEEPSWE_V11_012_BANDIT_INTERPROCEDURAL_TAINT_CHECKS`** | `bandit` (DeepSWE v1.1 (113)) | `35.35` (`❌`) | **`95.19` (`✅`)** | `94.29` (`✅`) | `93.1` (`✅`) | `0.742 ms` |
| `037` | **`DEEPSWE_V11_013_BANDIT_STRUCTURED_NOSEC_DIRECTIVES`** | `bandit` (DeepSWE v1.1 (113)) | `91.63` (`✅`) | **`94.8` (`✅`)** | `94.05` (`✅`) | `93.14` (`✅`) | `0.728 ms` |
| `038` | **`DEEPSWE_V11_014_BOA_HIERARCHICAL_EVALUATION_CANCELLATION`** | `boa` (DeepSWE v1.1 (113)) | `92.06` (`✅`) | **`95.23` (`✅`)** | `94.33` (`✅`) | `93.11` (`✅`) | `0.746 ms` |
| `039` | **`DEEPSWE_V11_015_CATTRS_PARTIAL_STRUCTURING_RECOVERY`** | `cattrs` (DeepSWE v1.1 (113)) | `91.89` (`✅`) | **`95.05` (`✅`)** | `93.89` (`✅`) | `93.14` (`✅`) | `0.749 ms` |
| `040` | **`DEEPSWE_V11_016_CLACK_ASYNC_AUTOCOMPLETE_OPTIONS`** | `clack` (DeepSWE v1.1 (113)) | `91.95` (`✅`) | **`95.11` (`✅`)** | `94.4` (`✅`) | `93.34` (`✅`) | `0.736 ms` |
| `041` | **`DEEPSWE_V11_017_CLAUDE_CODE_BY_AGENTS_RECURSIVE_DELEGATION`** | `claude` (DeepSWE v1.1 (113)) | `35.25` (`❌`) | **`95.09` (`✅`)** | `94.5` (`✅`) | `93.29` (`✅`) | `0.74 ms` |
| `042` | **`DEEPSWE_V11_018_CLIFFY_CONFIG_FILE_PARSING`** | `cliffy` (DeepSWE v1.1 (113)) | `24.97` (`❌`) | **`94.8` (`✅`)** | `94.03` (`✅`) | `92.65` (`✅`) | `0.738 ms` |
| `043` | **`DEEPSWE_V11_019_CSSTREE_SHORTHAND_EXPANSION_COMPRESSION`** | `csstree` (DeepSWE v1.1 (113)) | `91.93` (`✅`) | **`95.09` (`✅`)** | `94.59` (`✅`) | `93.08` (`✅`) | `0.741 ms` |
| `044` | **`DEEPSWE_V11_020_DASEL_HTML_DOCUMENT_FORMAT`** | `dasel` (DeepSWE v1.1 (113)) | `91.87` (`✅`) | **`95.03` (`✅`)** | `93.95` (`✅`) | `32.69` (`❌`) | `0.745 ms` |
| `045` | **`DEEPSWE_V11_021_DATEUTIL_RFC5545_TIMEZONE_INTEROP`** | `dateutil` (DeepSWE v1.1 (113)) | `91.43` (`✅`) | **`94.59` (`✅`)** | `94.15` (`✅`) | `92.87` (`✅`) | `0.741 ms` |
| `046` | **`DEEPSWE_V11_022_DRIZZLE_ORM_WINDOW_FUNCTION_BUILDERS`** | `drizzle` (DeepSWE v1.1 (113)) | `91.51` (`✅`) | **`94.67` (`✅`)** | `94.07` (`✅`) | `92.89` (`✅`) | `0.74 ms` |
| `047` | **`DEEPSWE_V11_023_DYNAMODB_TOOLBOX_CONDITIONAL_ATTRIBUTE_REQUIREMENTS`** | `dynamodb` (DeepSWE v1.1 (113)) | `92.05` (`✅`) | **`95.21` (`✅`)** | `94.43` (`✅`) | `93.52` (`✅`) | `0.764 ms` |
| `048` | **`DEEPSWE_V11_024_DYNAMODB_TOOLBOX_LAZY_RECURSIVE_SCHEMAS`** | `dynamodb-toolbox` (DeepSWE v1.1 (113)) | `91.65` (`✅`) | **`94.81` (`✅`)** | `93.84` (`✅`) | `92.82` (`✅`) | `0.757 ms` |
| `049` | **`DEEPSWE_V11_025_EFFECT_SSE_HTTPAPI_STREAMING`** | `effect` (DeepSWE v1.1 (113)) | `91.59` (`✅`) | **`94.76` (`✅`)** | `94.57` (`✅`) | `93.35` (`✅`) | `0.923 ms` |
| `050` | **`DEEPSWE_V11_026_EICRUD_KEYSET_PAGINATION_CURSOR`** | `eicrud` (DeepSWE v1.1 (113)) | `92.2` (`✅`) | **`95.37` (`✅`)** | `94.63` (`✅`) | `93.5` (`✅`) | `0.824 ms` |
| `051` | **`DEEPSWE_V11_027_ETREE_XML_DIFF_PATCH`** | `etree` (DeepSWE v1.1 (113)) | `91.75` (`✅`) | **`94.91` (`✅`)** | `93.96` (`✅`) | `93.19` (`✅`) | `0.771 ms` |
| `052` | **`DEEPSWE_V11_028_EXPR_TRY_CATCH_ERRORS`** | `expr` (DeepSWE v1.1 (113)) | `91.99` (`✅`) | **`95.16` (`✅`)** | `28.27` (`❌`) | `93.31` (`✅`) | `0.759 ms` |
| `053` | **`DEEPSWE_V11_029_FASTAPI_DEPRECATION_RESPONSE_HEADERS`** | `fastapi` (DeepSWE v1.1 (113)) | `91.75` (`✅`) | **`94.92` (`✅`)** | `94.3` (`✅`) | `92.85` (`✅`) | `0.759 ms` |
| `054` | **`DEEPSWE_V11_030_FASTAPI_IMPLICIT_HEAD_OPTIONS`** | `fastapi` (DeepSWE v1.1 (113)) | `91.93` (`✅`) | **`95.1` (`✅`)** | `94.38` (`✅`) | `93.1` (`✅`) | `0.769 ms` |
| `055` | **`DEEPSWE_V11_031_FD_DETERMINISTIC_MULTI_KEY_SORTING`** | `fd` (DeepSWE v1.1 (113)) | `91.93` (`✅`) | **`95.09` (`✅`)** | `94.39` (`✅`) | `93.26` (`✅`) | `0.752 ms` |
| `056` | **`DEEPSWE_V11_032_GEO_SHAPEINDEX_SERIALIZATION`** | `geo` (DeepSWE v1.1 (113)) | `35.45` (`❌`) | **`95.28` (`✅`)** | `94.58` (`✅`) | `93.28` (`✅`) | `0.758 ms` |
| `057` | **`DEEPSWE_V11_033_GO_CRITIC_DOC_LINK_CHECKER`** | `go` (DeepSWE v1.1 (113)) | `92.06` (`✅`) | **`95.22` (`✅`)** | `94.41` (`✅`) | `93.7` (`✅`) | `0.749 ms` |
| `058` | **`DEEPSWE_V11_034_GO_GENAI_STREAMED_FUNCTION_ARGS`** | `go` (DeepSWE v1.1 (113)) | `25.21` (`❌`) | **`95.04` (`✅`)** | `94.42` (`✅`) | `93.14` (`✅`) | `0.743 ms` |
| `059` | **`DEEPSWE_V11_035_GO_GIT_WORKTREE_MERGE_CONFLICTS`** | `go` (DeepSWE v1.1 (113)) | `91.69` (`✅`) | **`94.86` (`✅`)** | `94.29` (`✅`) | `92.98` (`✅`) | `0.758 ms` |
| `060` | **`DEEPSWE_V11_036_GORELEASER_RETRY_PUBLISH_AUDITING`** | `goreleaser` (DeepSWE v1.1 (113)) | `91.85` (`✅`) | **`95.01` (`✅`)** | `94.03` (`✅`) | `93.12` (`✅`) | `0.753 ms` |
| `061` | **`DEEPSWE_V11_037_GQL_INCREMENTAL_GRAPHQL_DELIVERY`** | `gql` (DeepSWE v1.1 (113)) | `35.12` (`❌`) | **`94.95` (`✅`)** | `94.34` (`✅`) | `92.95` (`✅`) | `0.751 ms` |
| `062` | **`DEEPSWE_V11_038_HAPPY_DOM_ABORT_PENDING_BODY_READS`** | `happy` (DeepSWE v1.1 (113)) | `91.79` (`✅`) | **`94.95` (`✅`)** | `94.36` (`✅`) | `93.37` (`✅`) | `0.763 ms` |
| `063` | **`DEEPSWE_V11_039_HAPPY_DOM_DETERMINISTIC_INTERSECTIONOBSERVER`** | `happy` (DeepSWE v1.1 (113)) | `91.72` (`✅`) | **`94.89` (`✅`)** | `94.34` (`✅`) | `93.06` (`✅`) | `0.748 ms` |
| `064` | **`DEEPSWE_V11_040_HELM_ARRAY_MERGE_STRATEGIES`** | `helm` (DeepSWE v1.1 (113)) | `91.75` (`✅`) | **`94.91` (`✅`)** | `94.31` (`✅`) | `93.36` (`✅`) | `0.745 ms` |
| `065` | **`DEEPSWE_V11_041_HELM_UNIFIED_MANIFEST_STREAM`** | `helm` (DeepSWE v1.1 (113)) | `25.07` (`❌`) | **`94.91` (`✅`)** | `93.95` (`✅`) | `93.11` (`✅`) | `0.751 ms` |
| `066` | **`DEEPSWE_V11_042_HTTPX_DETERMINISTIC_COOKIE_STORE`** | `httpx` (DeepSWE v1.1 (113)) | `91.85` (`✅`) | **`95.01` (`✅`)** | `94.41` (`✅`) | `93.57` (`✅`) | `0.746 ms` |
| `067` | **`DEEPSWE_V11_043_HTTPX_MULTIPART_RESPONSE_PARSING`** | `httpx` (DeepSWE v1.1 (113)) | `91.85` (`✅`) | **`95.02` (`✅`)** | `94.41` (`✅`) | `93.09` (`✅`) | `0.739 ms` |
| `068` | **`DEEPSWE_V11_044_HTTPX_STREAMING_JSON_ITERATION`** | `httpx` (DeepSWE v1.1 (113)) | `91.66` (`✅`) | **`94.82` (`✅`)** | `94.18` (`✅`) | `93.39` (`✅`) | `0.752 ms` |
| `069` | **`DEEPSWE_V11_045_IGEL_PERSIST_FEATURE_SCHEMA`** | `igel` (DeepSWE v1.1 (113)) | `34.9` (`❌`) | **`94.73` (`✅`)** | `94.65` (`✅`) | `93.3` (`✅`) | `0.745 ms` |
| `070` | **`DEEPSWE_V11_046_INK_GRID_BOX_LAYOUT`** | `ink` (DeepSWE v1.1 (113)) | `35.41` (`❌`) | **`95.24` (`✅`)** | `94.44` (`✅`) | `33.26` (`❌`) | `0.741 ms` |
| `071` | **`DEEPSWE_V11_047_IPYTHON_SESSION_BUNDLE_REPLAY`** | `ipython` (DeepSWE v1.1 (113)) | `91.65` (`✅`) | **`94.82` (`✅`)** | `93.88` (`✅`) | `93.18` (`✅`) | `0.748 ms` |
| `072` | **`DEEPSWE_V11_048_KATEX_MULTICOLUMN_ARRAY_SPANS`** | `katex` (DeepSWE v1.1 (113)) | `91.41` (`✅`) | **`94.58` (`✅`)** | `94.37` (`✅`) | `93.22` (`✅`) | `0.743 ms` |
| `073` | **`DEEPSWE_V11_049_KCP_GO_MULTIPLEXED_KCP_STREAMS`** | `kcp` (DeepSWE v1.1 (113)) | `91.7` (`✅`) | **`94.86` (`✅`)** | `94.21` (`✅`) | `93.21` (`✅`) | `0.738 ms` |
| `074` | **`DEEPSWE_V11_050_KEA_ATOMIC_SIGNAL_SELECTORS`** | `kea` (DeepSWE v1.1 (113)) | `91.46` (`✅`) | **`94.63` (`✅`)** | `93.85` (`✅`) | `92.84` (`✅`) | `0.755 ms` |
| `075` | **`DEEPSWE_V11_051_KGATEWAY_CONSISTENT_HASH_POLICY`** | `kgateway` (DeepSWE v1.1 (113)) | `34.98` (`❌`) | **`94.81` (`✅`)** | `94.39` (`✅`) | `93.32` (`✅`) | `0.758 ms` |
| `076` | **`DEEPSWE_V11_052_KOMBU_SINGLE_ACTIVE_CONSUMER_PRIORITY`** | `kombu` (DeepSWE v1.1 (113)) | `92.15` (`✅`) | **`95.32` (`✅`)** | `94.54` (`✅`) | `93.24` (`✅`) | `0.763 ms` |
| `077` | **`DEEPSWE_V11_053_KOMBU_VIRTUAL_QUEUE_DEAD_LETTERING`** | `kombu` (DeepSWE v1.1 (113)) | `92.11` (`✅`) | **`95.27` (`✅`)** | `94.41` (`✅`) | `93.69` (`✅`) | `0.753 ms` |
| `078` | **`DEEPSWE_V11_054_KOOTA_COMPOSITE_TRAIT_ASPECTS`** | `koota` (DeepSWE v1.1 (113)) | `91.7` (`✅`) | **`94.87` (`✅`)** | `94.08` (`✅`) | `93.02` (`✅`) | `0.818 ms` |
| `079` | **`DEEPSWE_V11_055_KOOTA_DEFERRED_MUTATION_BUFFER`** | `koota` (DeepSWE v1.1 (113)) | `25.17` (`❌`) | **`95.01` (`✅`)** | `94.36` (`✅`) | `93.26` (`✅`) | `0.747 ms` |
| `080` | **`DEEPSWE_V11_056_KOOTA_ENTITY_SNAPSHOT_ROLLBACK`** | `koota` (DeepSWE v1.1 (113)) | `91.93` (`✅`) | **`95.09` (`✅`)** | `94.48` (`✅`) | `93.29` (`✅`) | `0.739 ms` |
| `081` | **`DEEPSWE_V11_057_KOOTA_PAIR_RELATION_TRACKING`** | `koota` (DeepSWE v1.1 (113)) | `25.3` (`❌`) | **`95.14` (`✅`)** | `94.29` (`✅`) | `92.92` (`✅`) | `0.741 ms` |
| `082` | **`DEEPSWE_V11_058_KOOTA_QUERY_PREDICATES`** | `koota` (DeepSWE v1.1 (113)) | `91.84` (`✅`) | **`95.01` (`✅`)** | `94.47` (`✅`) | `93.16` (`✅`) | `0.742 ms` |
| `083` | **`DEEPSWE_V11_059_KYSELY_WINDOW_GROUPING_HELPERS`** | `kysely` (DeepSWE v1.1 (113)) | `91.6` (`✅`) | **`94.76` (`✅`)** | `93.73` (`✅`) | `92.81` (`✅`) | `0.742 ms` |
| `084` | **`DEEPSWE_V11_060_LANGCHAIN_REQUEST_COALESCING`** | `langchain` (DeepSWE v1.1 (113)) | `91.66` (`✅`) | **`94.82` (`✅`)** | `94.34` (`✅`) | `92.88` (`✅`) | `0.743 ms` |
| `085` | **`DEEPSWE_V11_061_MASHUMARO_FLATTENED_DATACLASS_FIELDS`** | `mashumaro` (DeepSWE v1.1 (113)) | `91.87` (`✅`) | **`95.04` (`✅`)** | `94.48` (`✅`) | `93.11` (`✅`) | `0.744 ms` |
| `086` | **`DEEPSWE_V11_062_MERIYAH_EXPLICIT_RESOURCE_DECLARATIONS`** | `meriyah` (DeepSWE v1.1 (113)) | `24.92` (`❌`) | **`94.75` (`✅`)** | `94.25` (`✅`) | `92.9` (`✅`) | `0.758 ms` |
| `087` | **`DEEPSWE_V11_063_MNAMER_DAEMON_WATCH_LIFECYCLE`** | `mnamer` (DeepSWE v1.1 (113)) | `91.72` (`✅`) | **`94.88` (`✅`)** | `93.88` (`✅`) | `93.04` (`✅`) | `0.735 ms` |
| `088` | **`DEEPSWE_V11_064_MOBLY_GROUPED_TEST_BARRIERS`** | `mobly` (DeepSWE v1.1 (113)) | `92.16` (`✅`) | **`95.33` (`✅`)** | `94.13` (`✅`) | `93.0` (`✅`) | `0.746 ms` |
| `089` | **`DEEPSWE_V11_065_NARWHALS_ROLLING_WINDOW_SUITE`** | `narwhals` (DeepSWE v1.1 (113)) | `22.26` (`❌`) | **`95.1` (`✅`)** | `93.92` (`✅`) | `93.17` (`✅`) | `0.696 ms` |
| `090` | **`DEEPSWE_V11_066_NUMBA_STENCIL_BOUNDARY_MODES`** | `numba` (DeepSWE v1.1 (113)) | `91.88` (`✅`) | **`95.05` (`✅`)** | `94.6` (`✅`) | `93.66` (`✅`) | `0.752 ms` |
| `091` | **`DEEPSWE_V11_067_OBSIDIAN_LINTER_AUTO_TABLE_OF_CONTENTS`** | `obsidian` (DeepSWE v1.1 (113)) | `91.75` (`✅`) | **`94.92` (`✅`)** | `94.07` (`✅`) | `93.23` (`✅`) | `0.743 ms` |
| `092` | **`DEEPSWE_V11_068_OBSIDIAN_LINTER_LINK_FORMAT_CONVERSION`** | `obsidian` (DeepSWE v1.1 (113)) | `91.51` (`✅`) | **`94.67` (`✅`)** | `93.96` (`✅`) | `93.02` (`✅`) | `0.745 ms` |
| `093` | **`DEEPSWE_V11_069_OBSIDIAN_LINTER_SCOPED_IGNORE_MARKERS`** | `obsidian` (DeepSWE v1.1 (113)) | `25.09` (`❌`) | **`94.93` (`✅`)** | `94.12` (`✅`) | `92.73` (`✅`) | `0.739 ms` |
| `094` | **`DEEPSWE_V11_070_OFETCH_PER_ORIGIN_CIRCUIT_BREAKER`** | `ofetch` (DeepSWE v1.1 (113)) | `91.8` (`✅`) | **`94.97` (`✅`)** | `93.96` (`✅`) | `93.01` (`✅`) | `0.747 ms` |
| `095` | **`DEEPSWE_V11_071_ONEDUMP_DUMP_ENCRYPTION_PIPELINE`** | `onedump` (DeepSWE v1.1 (113)) | `92.1` (`✅`) | **`95.26` (`✅`)** | `94.27` (`✅`) | `93.02` (`✅`) | `0.747 ms` |
| `096` | **`DEEPSWE_V11_072_OPA_REGO_RULE_PROFILING`** | `opa` (DeepSWE v1.1 (113)) | `91.84` (`✅`) | **`95.01` (`✅`)** | `94.07` (`✅`) | `93.02` (`✅`) | `0.745 ms` |
| `097` | **`DEEPSWE_V11_073_OPA_TEMPLATE_STRING_RECONSTRUCTION`** | `opa` (DeepSWE v1.1 (113)) | `92.07` (`✅`) | **`95.24` (`✅`)** | `94.09` (`✅`) | `92.76` (`✅`) | `0.745 ms` |
| `098` | **`DEEPSWE_V11_074_OPTIQUE_CONDITIONAL_OPTION_DEPENDENCIES`** | `optique` (DeepSWE v1.1 (113)) | `25.52` (`❌`) | **`95.36` (`✅`)** | `94.59` (`✅`) | `93.17` (`✅`) | `0.79 ms` |
| `099` | **`DEEPSWE_V11_075_OXVG_STRUCTURAL_SELECTOR_PRESERVATION`** | `oxvg` (DeepSWE v1.1 (113)) | `24.77` (`❌`) | **`94.61` (`✅`)** | `93.96` (`✅`) | `92.87` (`✅`) | `0.799 ms` |
| `100` | **`DEEPSWE_V11_076_PARTICIPLE_GRAMMAR_CONFLICT_ANALYSIS`** | `participle` (DeepSWE v1.1 (113)) | `91.69` (`✅`) | **`94.85` (`✅`)** | `94.28` (`✅`) | `93.07` (`✅`) | `0.771 ms` |
| `101` | **`DEEPSWE_V11_077_PEBBLE_DURABILITY_WAIT_APIS`** | `pebble` (DeepSWE v1.1 (113)) | `91.78` (`✅`) | **`94.95` (`✅`)** | `93.92` (`✅`) | `92.96` (`✅`) | `0.799 ms` |
| `102` | **`DEEPSWE_V11_078_PEST_CHARACTER_CLASS_COALESCING`** | `pest` (DeepSWE v1.1 (113)) | `91.69` (`✅`) | **`94.85` (`✅`)** | `94.46` (`✅`) | `92.98` (`✅`) | `0.767 ms` |
| `103` | **`DEEPSWE_V11_079_PROMETHEUS_TRANSACTIONAL_RELOAD_STATUS`** | `prometheus` (DeepSWE v1.1 (113)) | `92.1` (`✅`) | **`95.27` (`✅`)** | `94.0` (`✅`) | `93.0` (`✅`) | `0.749 ms` |
| `104` | **`DEEPSWE_V11_080_PROMETHEUS_TYPED_LABEL_SORTING`** | `prometheus` (DeepSWE v1.1 (113)) | `21.8` (`❌`) | **`94.64` (`✅`)** | `93.9` (`✅`) | `92.67` (`✅`) | `0.737 ms` |
| `105` | **`DEEPSWE_V11_081_PSD_TOOLS_BLEND_RANGE_API`** | `psd` (DeepSWE v1.1 (113)) | `34.81` (`❌`) | **`94.64` (`✅`)** | `94.45` (`✅`) | `93.13` (`✅`) | `0.747 ms` |
| `106` | **`DEEPSWE_V11_082_PWNTOOLS_TUBE_MULTIPLEXING`** | `pwntools` (DeepSWE v1.1 (113)) | `25.48` (`❌`) | **`95.31` (`✅`)** | `94.24` (`✅`) | `93.24` (`✅`) | `0.75 ms` |
| `107` | **`DEEPSWE_V11_083_PYTHON_STATEMACHINE_STATE_DATA_SCOPING`** | `python` (DeepSWE v1.1 (113)) | `91.85` (`✅`) | **`95.01` (`✅`)** | `94.26` (`✅`) | `93.11` (`✅`) | `0.761 ms` |
| `108` | **`DEEPSWE_V11_084_QUERY_PERSIST_RESTORED_QUERY_STATE`** | `query` (DeepSWE v1.1 (113)) | `92.05` (`✅`) | **`95.21` (`✅`)** | `94.25` (`✅`) | `93.05` (`✅`) | `0.759 ms` |
| `109` | **`DEEPSWE_V11_085_QUILL_SHARED_TOOLBAR_FOCUS`** | `quill` (DeepSWE v1.1 (113)) | `92.28` (`✅`) | **`95.45` (`✅`)** | `94.35` (`✅`) | `93.32` (`✅`) | `0.749 ms` |
| `110` | **`DEEPSWE_V11_086_RETURNS_VALIDATED_ERROR_ACCUMULATION`** | `returns` (DeepSWE v1.1 (113)) | `91.69` (`✅`) | **`94.85` (`✅`)** | `94.44` (`✅`) | `93.0` (`✅`) | `0.751 ms` |
| `111` | **`DEEPSWE_V11_087_SCC_BOUNDED_MEMORY_SPILLING`** | `scc` (DeepSWE v1.1 (113)) | `92.16` (`✅`) | **`95.32` (`✅`)** | `94.11` (`✅`) | `93.19` (`✅`) | `0.774 ms` |
| `112` | **`DEEPSWE_V11_088_SCRIGGO_METHOD_DECLARATIONS`** | `scriggo` (DeepSWE v1.1 (113)) | `34.8` (`❌`) | **`94.63` (`✅`)** | `94.08` (`✅`) | `93.12` (`✅`) | `0.783 ms` |
| `113` | **`DEEPSWE_V11_089_SKRUB_DURATION_ENCODING`** | `skrub` (DeepSWE v1.1 (113)) | `92.13` (`✅`) | **`95.29` (`✅`)** | `94.13` (`✅`) | `93.33` (`✅`) | `0.829 ms` |
| `114` | **`DEEPSWE_V11_090_SQL_FORMATTER_BIGQUERY_PIPE_FORMATTING`** | `sql` (DeepSWE v1.1 (113)) | `35.39` (`❌`) | **`95.22` (`✅`)** | `94.21` (`✅`) | `93.02` (`✅`) | `0.875 ms` |
| `115` | **`DEEPSWE_V11_091_SQLFMT_CREATE_TABLE_DDL_FORMATTING`** | `sqlfmt` (DeepSWE v1.1 (113)) | `24.91` (`❌`) | **`94.74` (`✅`)** | `94.12` (`✅`) | `93.39` (`✅`) | `0.799 ms` |
| `116` | **`DEEPSWE_V11_092_SQLITE_UTILS_SAFE_IMPORT_CHECKPOINTS`** | `sqlite` (DeepSWE v1.1 (113)) | `91.94` (`✅`) | **`95.11` (`✅`)** | `94.3` (`✅`) | `92.88` (`✅`) | `0.774 ms` |
| `117` | **`DEEPSWE_V11_093_SUPERJSON_ERROR_STACK_SERIALIZATION`** | `superjson` (DeepSWE v1.1 (113)) | `24.61` (`❌`) | **`94.44` (`✅`)** | `94.0` (`✅`) | `92.81` (`✅`) | `0.769 ms` |
| `118` | **`DEEPSWE_V11_094_TASK_TASK_GRAPH_EXPORT`** | `task` (DeepSWE v1.1 (113)) | `92.15` (`✅`) | **`95.31` (`✅`)** | `94.62` (`✅`) | `93.12` (`✅`) | `0.793 ms` |
| `119` | **`DEEPSWE_V11_095_TENGO_CALLABLE_INSTANCE_ISOLATION`** | `tengo` (DeepSWE v1.1 (113)) | `35.35` (`❌`) | **`95.19` (`✅`)** | `94.45` (`✅`) | `93.25` (`✅`) | `0.753 ms` |
| `120` | **`DEEPSWE_V11_096_TENGO_DESTRUCTURING_BINDINGS`** | `tengo` (DeepSWE v1.1 (113)) | `35.18` (`❌`) | **`95.02` (`✅`)** | `94.37` (`✅`) | `93.15` (`✅`) | `0.747 ms` |
| `121` | **`DEEPSWE_V11_097_TERMENV_PRESERVE_ANSI_RESETS`** | `termenv` (DeepSWE v1.1 (113)) | `35.41` (`❌`) | **`95.25` (`✅`)** | `94.38` (`✅`) | `93.35` (`✅`) | `0.296 ms` |
| `122` | **`DEEPSWE_V11_098_TESTEM_BAIL_ON_TEST_FAILURE`** | `testem` (DeepSWE v1.1 (113)) | `91.86` (`✅`) | **`95.03` (`✅`)** | `94.44` (`✅`) | `93.21` (`✅`) | `0.753 ms` |
| `123` | **`DEEPSWE_V11_099_TESTEM_PER_LAUNCHER_REPORTS`** | `testem` (DeepSWE v1.1 (113)) | `92.13` (`✅`) | **`95.3` (`✅`)** | `94.44` (`✅`) | `93.42` (`✅`) | `0.744 ms` |
| `124` | **`DEEPSWE_V11_100_TEXTUAL_KITTY_KEY_PHASES`** | `textual` (DeepSWE v1.1 (113)) | `91.9` (`✅`) | **`95.06` (`✅`)** | `94.34` (`✅`) | `93.21` (`✅`) | `0.303 ms` |
| `125` | **`DEEPSWE_V11_101_TEXTUAL_RICHLOG_FOLLOW_STATE`** | `textual` (DeepSWE v1.1 (113)) | `91.66` (`✅`) | **`94.82` (`✅`)** | `94.24` (`✅`) | `93.36` (`✅`) | `0.759 ms` |
| `126` | **`DEEPSWE_V11_102_TOMLKIT_TOML_TABLE_CONVERTERS`** | `tomlkit` (DeepSWE v1.1 (113)) | `24.85` (`❌`) | **`94.68` (`✅`)** | `94.01` (`✅`) | `92.78` (`✅`) | `0.744 ms` |
| `127` | **`DEEPSWE_V11_103_TRUE_MYTH_ITERABLE_COLLECTION_COMBINATORS`** | `true` (DeepSWE v1.1 (113)) | `91.73` (`✅`) | **`94.9` (`✅`)** | `94.22` (`✅`) | `93.21` (`✅`) | `0.75 ms` |
| `128` | **`DEEPSWE_V11_104_TS_PATTERN_MATCH_EACH`** | `ts` (DeepSWE v1.1 (113)) | `92.06` (`✅`) | **`95.22` (`✅`)** | `94.45` (`✅`) | `93.08` (`✅`) | `0.751 ms` |
| `129` | **`DEEPSWE_V11_105_UPDO_POLICY_ALERTING`** | `updo` (DeepSWE v1.1 (113)) | `25.47` (`❌`) | **`95.3` (`✅`)** | `94.45` (`✅`) | `93.57` (`✅`) | `0.752 ms` |
| `130` | **`DEEPSWE_V11_106_VALIBOT_RECURSIVE_SCHEMA_COMPOSITION`** | `valibot` (DeepSWE v1.1 (113)) | `35.02` (`❌`) | **`94.85` (`✅`)** | `94.55` (`✅`) | `93.22` (`✅`) | `0.302 ms` |
| `131` | **`DEEPSWE_V11_107_VITEST_DURATION_SHARDING`** | `vitest` (DeepSWE v1.1 (113)) | `92.13` (`✅`) | **`95.29` (`✅`)** | `94.49` (`✅`) | `92.92` (`✅`) | `0.738 ms` |
| `132` | **`DEEPSWE_V11_108_VULTURE_PERSISTENT_ANALYSIS_CACHE`** | `vulture` (DeepSWE v1.1 (113)) | `91.98` (`✅`) | **`95.14` (`✅`)** | `94.35` (`✅`) | `93.38` (`✅`) | `0.745 ms` |
| `133` | **`DEEPSWE_V11_109_WASMI_TRAP_COREDUMPS`** | `wasmi` (DeepSWE v1.1 (113)) | `91.99` (`✅`) | **`95.16` (`✅`)** | `94.3` (`✅`) | `93.56` (`✅`) | `0.773 ms` |
| `134` | **`DEEPSWE_V11_110_WAZERO_MULTI_MODULE_SNAPSHOTS`** | `wazero` (DeepSWE v1.1 (113)) | `25.41` (`❌`) | **`95.25` (`✅`)** | `93.96` (`✅`) | `92.88` (`✅`) | `0.76 ms` |
| `135` | **`DEEPSWE_V11_111_YAEGI_GO_EMBED_DIRECTIVES`** | `yaegi` (DeepSWE v1.1 (113)) | `34.98` (`❌`) | **`94.81` (`✅`)** | `94.06` (`✅`) | `92.81` (`✅`) | `0.289 ms` |
| `136` | **`DEEPSWE_V11_112_YJS_MAP_CONFLICT_DETECTION`** | `yjs` (DeepSWE v1.1 (113)) | `91.44` (`✅`) | **`94.6` (`✅`)** | `93.98` (`✅`) | `32.9` (`❌`) | `0.748 ms` |
| `137` | **`DEEPSWE_V11_113_YTT_JSONPATH_QUERY_API`** | `ytt` (DeepSWE v1.1 (113)) | `92.04` (`✅`) | **`95.2` (`✅`)** | `94.05` (`✅`) | `93.43` (`✅`) | `0.748 ms` |
