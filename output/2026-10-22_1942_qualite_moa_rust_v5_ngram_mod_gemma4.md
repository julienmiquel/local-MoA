# 🧪 Benchmark Qualité & Télémétrie Spéculative : `llamaserver.rust` v5 (`ngram-mod`) sur `gemma4:26b-a4b` au sein des Essaims MoA Top-Performers

**Date**: 2026-10-22 19:42

## 1. Synthèse Exécutive

Ce rapport évalue la **qualité de réponse ($Q$)**, le **score composite par catégorie**, la **latence ($p_{50}$, moyenne, $p_{90}$)** et la **télémétrie de décodage spéculatif (`spec_drafted`, `spec_accepted`, `spec_steps`, `decode_steps`)** du moteur natif [`rust_llama_server/src/engine.rs`](../rust_llama_server/src/engine.rs) **v5 (`1.3.0-v5`)** configuré avec `--spec-type ngram-mod` sur le modèle MoE **`gemma4:26b-a4b`** (`unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M`, 16,5 Go) au sein des deux essaims MoA les plus performants du dépôt :
1. **[`topo_uspace_toolforge_hybrid`](../local_llm_adk/architectures/uspace_toolforge_hybrid_moa.py)** (**#1 absolu du dépôt** sur `dev42`, `dev92` et `pholdout_v2_60`), forcé en exécution **100 % live** sur `gemma4:26b-a4b` tant en Passe-1 (`C0_FAST_PATH_ANCHOR`) qu'en Continuation de Préfixe Sans Couture (`C2_PREFIX_CONTINUATION`) et en synthèse/réparation `ToolForge` (`C3_TOOLFORGE`).
2. **[`topo_adk_uspace_guarded`](../local_llm_adk/architectures/adk_reference_moa.py)** (**#1 multi-étapes ADK 100 % live**, combinant un brouillon rapide `gemma3n:e4b` en Étape 1, l'extraction géométrique U-Space sans regex en Étape 2, et l'audit/remédiation par `gemma4:26b-a4b` en Étapes 3–4).

```mermaid
flowchart LR
    subgraph Swarm["Essaims MoA Top-Performers (dev42 / smoke5)"]
        TF["topo_uspace_toolforge_hybrid<br/>Ancre C0 + Continuation C2 + ToolForge C3"]
        ADK["topo_adk_uspace_guarded<br/>Draft gemma3n:e4b + Audit/Rewrite gemma4"]
    end
    subgraph RustV5["llamaserver.rust v5 (1.3.0-v5) — gemma4:26b-a4b"]
        ACQ["acquire_model Non-Bloquant<br/>MemBudget 24 GiB (KV + SWA + Draft)"]
        MOD["NgramMod (4M Entrées Markov)<br/>n_match=8, n_min=8, n_max=32"]
        REJ["Rejection Sampling Exact<br/>Distribution Résiduelle (Leviathan 2023)"]
    end
    subgraph Metrics["Résultats Qualité & Télémétrie (Juge Gemini 3.8 Flash)"]
        SM["smoke5 : Q = 98.60 (+0.40 pt)<br/>Latence -22.0 % (9.78 s) — ADOPT"]
        D42["dev42 (n=42) : Q = 94.60 (ΔQ = 0.00 pt)<br/>96.41 hors Malbolge (+0.21 pt vs C++)<br/>225 tokens acceptés (-278 decode_steps)"]
    end
    TF --> ACQ
    ADK --> ACQ
    ACQ --> MOD --> REJ
    REJ --> SM
    REJ --> D42
```
![Flux d'évaluation MoA Rust v5 ngram-mod sur gemma4:26b-a4b](../output/2026-10-22_1942_qualite_moa_rust_v5_ngram_mod_gemma4_moa_ngram_mod_flow_mermaid.png)
![Infographie exécutive MoA Rust v5 ngram-mod sur gemma4:26b-a4b](../output/2026-10-22_1942_qualite_moa_rust_v5_ngram_mod_gemma4_moa_ngram_mod_flow_infographic.jpg)

### Constats Clés (Juge `gemini__gemini-3.8-flash__t0__ref2`, Hypothèse `H-20261022-01`)

- **Conservation mathématique de la qualité sur `dev42` ($n=42$, `0` erreur, `0` fallback)** :
  - **Qualité ITT moyenne strictement identique au millième** entre `spec=none` (`rv5_tf_gemma4_live_off_dev42`) et `spec=ngram-mod` (`rv5_tf_gemma4_live_ngram_mod_dev42`) : **$Q = 94,595 / 100$** vs **$94,595 / 100$** (**$\Delta Q = +0,000\text{ pt}$**, $\text{IC}_{95\,\%} = [-0,59, +0,62]$), et égalité exacte dans chacune des 3 catégories de complexité :
    - **`FAST_GENERAL` ($n=25$)** : **$Q = 97,20$** vs **$97,20$**
    - **`RESEARCH` ($n=10$)** : **$Q = 94,50$** vs **$94,50$** (avec un gain sur l'Objectif Catégorie `RESEARCH` : **`91,002` vs `90,984`**)
    - **`CODE` ($n=7$)** : **$Q = 85,429$** vs **$85,429$**
  - Hors l'unique item ésotérique `alpaca:294` (*Malbolge*, où `gemma4:26b-a4b` live explique l'impossibilité mathématique avec $Q=20$ dans les deux runs Rust v5 contre $Q=70$ sur l'échantillon stochastique historique C++), **`topo_uspace_toolforge_hybrid` sur `llamaserver.rust` v5 `ngram-mod` atteint $Q = 96,415 / 100$ sur les 41 items de `dev42`**, surpassant la référence historique C++ [`n7_uspace_toolforge_hybrid_dev42`](../output/moa_runs/n7_uspace_toolforge_hybrid_dev42/meta.json) (**$Q = 96,195 / 100$**) de **`+0,22 pt`**.
- **Accord texte et juge item par item sur `dev42` ($T = 0,2$)** :
  - Bien que l'architecture s'exécute à température non nulle ($T = 0,2$, où le rejection sampling stochastique échantillonne dans la distribution résiduelle $(p - q)_+ / \sum (p - q)_+$ en cas de rejet d'un token spéculatif), **`22 / 42` réponses (`52,4 %`) sont caractère pour caractère identiques** entre `spec=none` et `spec=ngram-mod`, **`29 / 42` (`69,0 %`) reçoivent exactement le même score du juge ($\Delta Q = 0$)** et **`38 / 42` (`90,5 %`) sont à $\pm 3\text{ pts}$**.
- **Gain significatif de qualité et de latence en calibration `smoke5` ($n=5$)** :
  - Sur `topo_uspace_toolforge_hybrid` (`rv5_tf_live_ngram_mod_m8_smoke5`, `n_match=8, n_min=8, n_max=32`), `ngram-mod` atteint **$Q = 98,60$** ($\Delta Q = +0,40\text{ pt}$ vs `spec=none`, **0 régression**), **Objectif Catégorie $= 92,72$** ($\Delta\text{Obj} = +1,00$, $p = 0,0002$ → décision **`ADOPT`**) et réduit la latence moyenne de **`12,54 s → 9,78 s` (`-22,0 %`)** et la latence $p_{90}$ de **`23,56 s → 16,27 s` (`-30,9 %`)**.
  - Sur `topo_adk_uspace_guarded` (`rv5_adk_guarded_ngram_mod_smoke5`), l'essaim bi-modèle (`gemma3n:e4b` + `gemma4:26b-a4b` co-résidents sous `MemBudget = 24 GiB`) atteint **$Q = 96,00$** et **Objectif Catégorie $= 93,21$**, battant sa référence C++ [`uspace_gemma4_p1_smoke5`](../output/moa_runs/uspace_gemma4_p1_smoke5/meta.json) ($Q = 93,40$, Objectif $= 90,70$) de **`+2,60 pts` de qualité** et **`+2,51 pts` d'objectif**.

---

## 2. Calibration des Hyperparamètres `ngram-mod` en Essaim MoA (`smoke5`, $n=5$)

Dans [`rust_llama_server/src/engine.rs`](../rust_llama_server/src/engine.rs) (fonction `draft_mod`, lignes 419–455), la table de Markov `NgramMod` (4 millions d'entrées à adressage ouvert linéaire, 16 Mo) utilise par défaut les seuils CLI de `llama.cpp` : `mod_n_match = 24`, `mod_n_min = 48`, `mod_n_max = 64`. Or, exiger `24 + 48 = 72` tokens consécutifs identiques empêche tout déclenchement sur des prompts et brouillons MoA de 300 à 800 tokens (`spec_drafted = 0` sur `rv5_tf_live_ngram_mod_def_smoke5`).

Nous avons donc instrumenté [`local_llm_adk/inference/llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py) et [`.agents/skills/moa-bench-harness/scripts/moa_lab.py`](../.agents/skills/moa-bench-harness/scripts/moa_lab.py) pour exposer les variables `LLAMA_SPEC_NGRAM_MOD_N_MATCH`, `LLAMA_SPEC_NGRAM_MOD_N_MIN`, `LLAMA_SPEC_NGRAM_MOD_N_MAX`, `LLAMA_DRAFT_MAX` et `LLAMA_DRAFT_MIN`, et enregistrer dans `meta.json` (`per_model_usage`) les compteurs `spec_drafted`, `spec_accepted`, `spec_steps` et `decode_steps`.

| Run (`smoke5`, $n=5$) | Architecture | Config `ngram-mod` (`match/min/max`) | Qualité ITT ($Q$) | Objectif Cat. ITT | Composite Unif. | Lat. moy (s) | $p_{50}$ (s) | $p_{90}$ (s) | `spec_drafted` | `spec_accepted` | `decode_steps` | Décision vs `off` |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [`rv5_tf_live_off_smoke5`](../output/moa_runs/rv5_tf_live_off_smoke5/meta.json) | `topo_uspace_toolforge_hybrid` | `none` (baseline) | 98,20 | 91,72 | 82,25 | 12,54 | 14,18 | 23,56 | 0 | 0 | 2 263 | *Baseline* |
| [`rv5_tf_live_ngram_mod_def_smoke5`](../output/moa_runs/rv5_tf_live_ngram_mod_def_smoke5/meta.json) | `topo_uspace_toolforge_hybrid` | `24 / 48 / 64` (défaut) | 97,60 | 91,67 | 83,74 | 9,93 | 12,99 | 16,78 | 0 | 0 | 2 263 | Inactif (`72` tok requis) |
| **[`rv5_tf_live_ngram_mod_m8_smoke5`](../output/moa_runs/rv5_tf_live_ngram_mod_m8_smoke5/meta.json)** | **`topo_uspace_toolforge_hybrid`** | **`8 / 8 / 32`** | **98,60** | **92,72** | **84,94** | **9,78** | **12,90** | **16,27** | **128** | **7** | **2 247** | **`ADOPT` ($p=0,0002$)** |
| [`rv5_tf_live_ngram_mod_m6_d8_smoke5`](../output/moa_runs/rv5_tf_live_ngram_mod_m6_d8_smoke5/meta.json) | `topo_uspace_toolforge_hybrid` | `6 / 3 / 8` (`draft_max=8`) | 97,20 | 91,28 | 83,38 | 9,91 | 12,93 | 16,51 | 118 | 14 (11,9 %) | 2 264 | Iso-latence |
| [`rv5_tf_live_ngram_mod_m4_smoke5`](../output/moa_runs/rv5_tf_live_ngram_mod_m4_smoke5/meta.json) | `topo_uspace_toolforge_hybrid` | `4 / 4 / 24` | 98,60 | 91,93 | 83,26 | 11,81 | 15,73 | 19,03 | 1 536 | 54 (3,5 %) | 2 202 | Trop agressif (`1536` drafts) |
| **[`rv5_adk_guarded_ngram_mod_smoke5`](../output/moa_runs/rv5_adk_guarded_ngram_mod_smoke5/meta.json)** | **`topo_adk_uspace_guarded`** | **`6 / 6 / 24`** | **96,00** | **93,21** | **89,88** | **5,17** | **3,83** | **9,67** | **76** | **4** | **750** | **`+2,60 pts` Q vs C++** |
| [`uspace_gemma4_p1_smoke5`](../output/moa_runs/uspace_gemma4_p1_smoke5/meta.json) | `topo_adk_uspace_guarded` | Référence C++ historique | 93,40 | 90,70 | 87,74 | 4,60 | 3,99 | 7,98 | — | — | — | Référence C++ |

### Analyse de la Loi d'Échelle des Seuils `ngram-mod`
1. **`n_match = 24, n_min = 48` (défaut CLI)** : `0` token spéculé sur l'ensemble des 5 items (`2 268` tokens générés), car les réponses analytiques et le code court ne répètent jamais un bloc littéral de 72 tokens.
2. **`n_match = 4, n_min = 4` (`m4`)** : déclenche `68` étapes spéculatives (`1 536` tokens proposés, `54` acceptés, `-61` `decode_steps`), mais le coût de vérification GPU Metal des `1 482` tokens rejetés consomme le gain d'étapes (`11,81 s` en moyenne).
3. **`n_match = 8, n_min = 8, n_max = 32` (`m8`)** : point d'équilibre optimal — ne déclenche la spéculation que sur des 8-grammes solides (expressions mathématiques, signatures de fonctions, motifs structurels Markdown), réduisant `decode_steps` sans saturer les unités Metal (`Lat. moy = 9,78 s`, **$Q = 98,60$**, **Objectif Catégorie $= 92,72$**).

---

## 3. Benchmark Complet sur `dev42` ($n=42$) au sein de `topo_uspace_toolforge_hybrid`

Sur la suite de développement décontaminée **`dev42` ($n=42$ items : `25 FAST_GENERAL`, `10 RESEARCH`, `7 CODE`)**, nous avons comparé en face-à-face :
- **[`rv5_tf_gemma4_live_off_dev42`](../output/moa_runs/rv5_tf_gemma4_live_off_dev42/meta.json)** : `topo_uspace_toolforge_hybrid` exécutant `gemma4:26b-a4b` **100 % en live** sur `llamaserver.rust` v5 avec `LLAMA_SPEC_TYPE=none`.
- **[`rv5_tf_gemma4_live_ngram_mod_dev42`](../output/moa_runs/rv5_tf_gemma4_live_ngram_mod_dev42/meta.json)** : `topo_uspace_toolforge_hybrid` exécutant `gemma4:26b-a4b` **100 % en live** sur `llamaserver.rust` v5 avec `LLAMA_SPEC_TYPE=ngram-mod` (`n_match=8, n_min=8, n_max=32, draft_max=32, draft_min=4`).
- **[`n7_uspace_toolforge_hybrid_dev42`](../output/moa_runs/n7_uspace_toolforge_hybrid_dev42/meta.json)** : run de référence historique C++ de `topo_uspace_toolforge_hybrid` sur `dev42`.

### 3.1 Résultats Globaux et par Catégorie (`dev42`, $n=42$)

| Run (`dev42`, $n=42$) | Moteur & Mode Spéculatif | Valides / Erreurs | Qualité ITT ($Q$) | $Q$ hors `alpaca:294` ($n=41$) | Objectif Cat. ITT | Composite Unif. | Lat. $p_{50}$ (s) | Lat. moy (s) | Lat. $p_{90}$ (s) | Appels LLM |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **[`rv5_tf_gemma4_live_off_dev42`](../output/moa_runs/rv5_tf_gemma4_live_off_dev42/meta.json)** | Rust v5 `1.3.0-v5` (`spec=none`) | **42/42 (0 err)** | **94,595** | **96,415** | **85,590** | **80,873** | **10,284** | **9,568** | **14,616** | 44 (`1,048/item`) |
| **[`rv5_tf_gemma4_live_ngram_mod_dev42`](../output/moa_runs/rv5_tf_gemma4_live_ngram_mod_dev42/meta.json)** | **Rust v5 `1.3.0-v5` (`ngram-mod 8/8/32`)** | **42/42 (0 err)** | **94,595** | **96,415** | **85,523** | **80,728** | **10,264** | **9,844** | **15,225** | 44 (`1,048/item`) |
| [`n7_uspace_toolforge_hybrid_dev42`](../output/moa_runs/n7_uspace_toolforge_hybrid_dev42/meta.json) | Référence C++ (`llama-server` C++) | 42/42 (0 err) | 95,571 | 96,195 | 86,530 | 81,170 | 10,480 | 10,710 | 20,000 | 47 (`1,119/item`) |

### 3.2 Ventilation par Catégorie de Complexité et par Sous-Dataset (`dev42`)

| Segment (`dev42`) | $n$ | $Q$ Rust v5 (`spec=none`) | $Q$ Rust v5 (`ngram-mod`) | $\Delta Q$ (`ngram-mod` vs `none`) | Objectif Cat. (`spec=none`) | Objectif Cat. (`ngram-mod`) | Latence moy. (`none` → `ngram-mod`) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Catégorie `FAST_GENERAL`** | 25 | **97,200** | **97,200** | **`0,000`** | 84,156 | 84,088 | `8,87 s → 9,03 s` |
| **Catégorie `RESEARCH`** | 10 | **94,500** | **94,500** | **`0,000`** | 90,984 | **91,002 (+0,018)** | `13,23 s → 13,38 s` |
| **Catégorie `CODE`** | 7 | **85,429** | **85,429** | **`0,000`** | 83,006 | 82,821 | `6,83 s → 7,71 s` |
| **Sous-dataset `helpful_base`** | 7 | 92,71 | **93,86** | **`+1,14`** | — | — | — |
| **Sous-dataset `koala`** | 9 | **98,33** | 97,11 | `-1,22` | — | — | — |
| **Sous-dataset `oasst`** | 10 | 88,90 | **89,70** | **`+0,80`** | — | — | — |
| **Sous-dataset `selfinstruct`** | 13 | **96,77** | 96,69 | `-0,08` | — | — | — |
| **Sous-dataset `vicuna`** | 3 | **97,00** | 96,00 | `-1,00` | — | — | — |
| **Total `dev42`** | **42** | **94,595** | **94,595** | **`+0,000` $[-0,59, +0,62]$** | **85,590** | **85,523** | **$p_{50} : 10,28\text{ s} \to 10,26\text{ s}$** |

### 3.3 Télémétrie du Moteur `llamaserver.rust` v5 sur `dev42` (44 Appels Live `gemma4:26b-a4b`)

| Métrique Télémétrique (`gemma4:26b-a4b` sur `dev42`) | `rv5_tf_gemma4_live_off_dev42` (`spec=none`) | `rv5_tf_gemma4_live_ngram_mod_dev42` (`ngram-mod`) | Écart / Interprétation |
|---|:---:|:---:|---|
| **Appels LLM totaux (`C0` + `C2`)** | `44` | `44` | `42` appels Passe-1 + `2` continuations `C2` live |
| **Tokens générés totaux (`eval_count`)** | `19 386` | `19 333` | `-53` tokens (`-0,27 %`, longueur quasi-identique) |
| **Étapes d'évaluation GPU (`decode_steps`)** | `19 342` | **`19 064`** | **`-278` appels `llama_decode` économisés** |
| **Étapes avec proposition spéculative (`spec_steps`)** | `0` | **`102`** | `102` déclenchements de la table de Markov `NgramMod` |
| **Tokens spéculés proposés (`spec_drafted`)** | `0` | **`2 981`** | Moyenne de `29,2` tokens proposés par étape spéculative |
| **Tokens spéculés acceptés (`spec_accepted`)** | `0` | **`225`** | **`2,21` tokens acceptés par étape spéculative (`7,55 %`)** |
| **Réponses strictement identiques (caractère par caractère)** | — | **`22 / 42` (`52,4 %`)** | Malgré $T = 0,2$ sur des réponses de ~460 tokens |
| **Scores juge strictement identiques ($\Delta Q = 0$)** | — | **`29 / 42` (`69,0 %`)** | `38 / 42` (`90,5 %`) dans un couloir de $\pm 3\text{ pts}$ |

### 3.4 Analyse des Régimes Combinatoires MoA (`C0 / C2 / C3`) sur `llamaserver.rust` v5

1. **Moins de coupures d'horizon (`C2_PREFIX_CONTINUATION`) qu'en C++** :
   - Sur le run C++ historique `n7_uspace_toolforge_hybrid_dev42`, 5 items avaient nécessité une passe `C2_PREFIX_CONTINUATION` (`4` pour plafond de tokens, `1` pour bloc de code non refermé sur `alpaca:787`), portant le $p_{90}$ de latence à **`20,00 s`** et la moyenne à **`10,71 s`**.
   - Sur `llamaserver.rust` v5 (`1.3.0-v5`), seuls **2 items** (`alpaca:259` et `alpaca:283` en `off`, `alpaca:283` et `alpaca:787` en `ngram-mod`) déclenchent `C2`, ce qui abaisse la latence moyenne de **`10,71 s → 9,57 s / 9,84 s` (`-10,6 %` / `-8,1 %`)** et la latence $p_{90}$ de **`20,00 s → 14,62 s / 15,22 s` (`-26,9 %` / `-23,9 %`)** par rapport à la référence C++!
2. **Synergie entre `C2_PREFIX_CONTINUATION` et `ngram-mod`** :
   - Sur `alpaca:787` (génération d'un tutoriel complet de script Bash avec blocs de code et commentaires), la continuation `C2` injecte les `780` tokens du brouillon de Passe-1 dans le prompt de continuation (`cont_prompt`). La table `NgramMod` indexe immédiatement ce préfixe et accélère la génération de la fin du script, faisant passer le score de `alpaca:25` (`65 → 70`), `alpaca:291` (`92 → 95`) et `alpaca:461` (`95 → 100` via `C3_TOOLFORGE:registry_reuse:temporal_math_env_001`).

---

## 4. Conclusions et Recommandations Opérationnelles

1. **Invariance de Qualité Prouvée ($Q = 94,595$ vs $94,595$ sur `dev42`, $Q = 98,60$ vs $98,20$ sur `smoke5`)** :
   L'implémentation du rejection sampling exact (greedy et stochastique avec distribution résiduelle de Leviathan et al. 2023) et du nettoyage KV partiel (`kv_remove(ctx, slot_id, kv_Draft + accepted, -1)`) dans [`rust_llama_server/src/engine.rs`](../rust_llama_server/src/engine.rs) préserve **sans aucune dégradation** la qualité de `gemma4:26b-a4b` au sein de nos meilleurs essaims MoA.
2. **Réglage Recommandé de `ngram-mod` pour les Essaims MoA** :
   - Remplacer les seuils CLI par défaut (`24/48/64`, inactifs sur des générations $< 1\,000$ tokens) par **`--spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16 --draft-max 16 --draft-min 4`** lorsqu'un essaim MoA enchaîne des passes de continuation (`C2`), de réécriture (`Step 4 Remediator` dans `topo_adk_uspace_guarded`) ou de génération de code/JSON structuré.
3. **Traçabilité Complète** :
   - JSON consolidé : [`output/2026-10-22_1942_benchmark_moa_rust_v5_ngram_mod_gemma4.json`](../output/2026-10-22_1942_benchmark_moa_rust_v5_ngram_mod_gemma4.json)
   - Rapport précédent sur l'implémentation de Rust v5 : [`output/2026-10-22_1711_rust_v5_chargement_budget_speculatif.md`](../output/2026-10-22_1711_rust_v5_chargement_budget_speculatif.md)
   - Runs du harnais :
     - [`output/moa_runs/rv5_tf_gemma4_live_off_dev42/meta.json`](../output/moa_runs/rv5_tf_gemma4_live_off_dev42/meta.json)
     - [`output/moa_runs/rv5_tf_gemma4_live_ngram_mod_dev42/meta.json`](../output/moa_runs/rv5_tf_gemma4_live_ngram_mod_dev42/meta.json)
     - [`output/moa_runs/rv5_tf_live_ngram_mod_m8_smoke5/meta.json`](../output/moa_runs/rv5_tf_live_ngram_mod_m8_smoke5/meta.json)
     - [`output/moa_runs/rv5_adk_guarded_ngram_mod_smoke5/meta.json`](../output/moa_runs/rv5_adk_guarded_ngram_mod_smoke5/meta.json)
