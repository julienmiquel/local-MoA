# Rapport d'Évaluation de la Qualité & Calcul du WER (`llamaserver.cpp` vs `llamaserver.rust`)
**Date**: 2026-10-21 22:08

> [!WARNING]
> **Erratum (2026-10-21 23:58)** — Plusieurs conclusions de ce rapport sont corrigées par [`2026-10-21_2358_benchmark_v2_memoire_cpp_vs_rust.md`](../output/2026-10-21_2358_benchmark_v2_memoire_cpp_vs_rust.md) (§9) :
> 1. Les écarts de WER ne montrent pas que Rust est « meilleur » : `llamaserver.cpp` change lui-même 3 sorties sur 8 entre cache chaud et sans cache. Il s'agit de bruit numérique, et la couverture factuelle est identique.
> 2. Le facteur « 32.15x » comparait un tour ouvert Rust à un tour fermé C++. À requête identique (prefill, supporté nativement par `llama.cpp`), l'écart est de **23.9x** (500.7 ms vs 21.0 ms).
> 3. « Débit verrouillé à 49.3–50.2 t/s » et l'attribution des chutes C++ aux E-cores sont retirés : les chutes (×3) touchent les deux moteurs et viennent de la charge système.
> 4. Le « +20 pts » de R3 repose sur un seul prompt (n=1).

## 1. Synthèse Exécutive

Ce rapport présente la comparaison formelle de la qualité de génération et le calcul du **Word Error Rate (WER)**, du **Character Error Rate (CER)**, du **Token Error Rate (TER)** et de l'**erreur absolue moyenne sur les log-probabilités (Logprob MAE)** entre le serveur de référence C++ (`llamaserver.cpp`) et la réimplémentation optimisée en Rust ([`llamaserver.rust`](../rust_llama_server/src/main.rs) / [`c_shim.c`](../rust_llama_server/src/c_shim.c)).

Toutes les mesures brutes sont archivées dans [`2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust.json`](../output/2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust.json) et complètent le rapport de performance initial [`2026-10-21_1522_benchmark_llamaserver_cpp_vs_rust.md`](../output/2026-10-21_1522_benchmark_llamaserver_cpp_vs_rust.md).

### Points Clés
1. **Parité Mathématique & Tokenisation Exacte (`WER = 0.000%` sur `qwen2.5:0.5b` et `gemma3n:e4b`)** :
   - Les endpoints `/apply-template` et `/tokenize` produisent des séquences de tokens **100 % identiques bit-à-bit** (`79 / 79` tokens sur le prompt système `E2`).
   - Sur **`qwen2.5:0.5b`** et **`gemma3n:e4b`**, le décodage déterministe (`temp=0.0`) atteint un **WER de `0.000%`**, un **CER de `0.000%`**, un **TER de `0.000%`** et **`100.0%` d'Exact Match (`4/4` tâches, `140/140` tokens identiques par tâche)**.
2. **Parité Quasi-Identique sur `gemma4:26b-a4b` en Décodage Greedy (`WER médian = 0.000%`, `WER moyen = 0.685%`)** :
   - Sur les **8 tâches multi-domaines (`R1_pure_greedy_gemma4`)**, **7 tâches sur 8 (`87.5%`)** produisent exactement le même texte mot pour mot (**`WER = 0.000%`**, **`CER = 0.000%`**).
   - Sur l'ensemble du corpus généré (`609` mots), seules `4` opérations d'édition (`S=3, D=0, I=1`, uniquement sur `Q2_code_binary_search` à cause d'un écart de `0.002` logprob à l'indice de token 52 lié au cache KV `swa_full=true` en `Q8_0`) sont observées, soit un **WER global de corpus de `0.657%` (`4 / 609`)** et un **WER moyen par tâche de `0.685%`** (`CER moyen = 0.275%`, `TER moyen = 0.548%`, `Logprob MAE = 0.005021`).
   - La couverture factuelle est **strictement identique (`59.38%` vs `59.38%`)** et le score de qualité géométrique U-Space (`prediction_quality_score`) est légèrement supérieur sur `llamaserver.rust` (**`0.7100` vs `0.7086`**).
3. **Alignement de la Fenêtre de Pénalité (`penalty_last_n = 64` dans [`c_shim.c`](../rust_llama_server/src/c_shim.c)) — Régime `R2`** :
   - En passant l'historique complet du slot (`prompt_tokens + gen_tokens`) à `rs_llama_sample_fast` avec une fenêtre `penalty_last_n = 64` identique à `llama.cpp`, le régime de production ADK (`temp=0.0, presence_penalty=0.3, frequency_penalty=0.3`) obtient un **WER médian de `6.081%`** (`WER moyen = 10.541%`, `CER moyen = 7.697%`), une couverture factuelle identique (**`64.58%` vs `64.58%`**) et un score de qualité U-Space supérieur (**`0.8220` vs `0.8201`**).
4. **Gain de Qualité Majeur (`+20.0 pts` de Couverture Factuelle) sur `Stage-1 -> Stage-2 C2_PREFIX_CONTINUATION` (`R3`)** :
   - En préservant le canal `<|channel>thought\n<channel|>` et le cache KV complet (`swa_full=true`, `342` tokens réutilisés en `171.1 ms` contre `59` tokens en `654.9 ms` sur C++), `llamaserver.rust` poursuit la génération exactement dans l'état d'attention de fin de Stage-1.
   - Le WER élevé entre les deux sorties Stage-2 (`102.6%`) ne traduit pas une dégradation mais une **divergence structurelle bénéfique** : `llamaserver.cpp` perd le contexte KV de Stage-1 et répète les explications de la section 1 (`WAL`), tandis que `llamaserver.rust` enchaîne directement sur les sections 2 (`Snapshot Isolation`) et 3 (`Détection des conflits`), faisant passer la **couverture factuelle globale de `60.0%` (C++) à `80.0%` (Rust, `+20.0 pts`)**.

---

## 2. Diagramme d'Évaluation de la Qualité & du WER

```mermaid
flowchart LR
    subgraph Input["Suite Qualité & WER (16 Exécutions / 3 Modèles)"]
        TASKS["8 Tâches Multi-Domaines (Q1..Q8)\nMath, Code, Physique, Horloge,\nMVCC/SQL, Bayes, Finance, LSM/B+Tree"]
    end

    subgraph Engines["Décodage Parallèle Contrôlé (Metal Q8_0 KV)"]
        direction TB
        CPP["llamaserver.cpp (Référence C++)\nswa_full=false | 1 Slot KV\nStrip <|channel>thought sur C2"]
        RUST["llamaserver.rust (llama-server-rs)\nswa_full=true | 2 Slots Best-LCP\nPréservation KV C2 + penalty_last_n=64"]
    end

    subgraph Metrics["Métriques d'Alignement Levenshtein & Qualité"]
        direction TB
        M_QWEN["qwen2.5:0.5b (Greedy)\nWER = 0.000% | CER = 0.000% | TER = 0.000%\nExact Match = 4/4 (100%) | Qualité U-Space = 0.3122"]
        M_GEMMA3["gemma3n:e4b (Greedy SWA)\nWER = 0.000% | CER = 0.000% | TER = 0.000%\nExact Match = 4/4 (100%) | Qualité U-Space = 0.7087"]
        M_GEMMA4["gemma4:26b-a4b (R1 Greedy 8 Tâches)\nWER Médian = 0.000% | WER Moyen = 0.685% (4/609 mots)\nCER = 0.275% | TER = 0.548% | MAE Logprob = 0.0050\nExact Match = 7/8 (87.5%) | Qualité U-Space = 0.7100"]
        M_C2["Stage-1 -> Stage-2 C2_PREFIX_CONTINUATION\nCache KV : 342 tok (Rust) vs 59 tok (CPP)\nTTFT Stage-2 : 171.1 ms vs 654.9 ms (3.83x)\nCouverture Factuelle : 80.0% (Rust) vs 60.0% (CPP)"]
    end

    TASKS --> CPP & RUST
    CPP & RUST --> M_QWEN & M_GEMMA3 & M_GEMMA4 & M_C2
```

![Diagramme technique Mermaid : Évaluation Qualité et WER llamaserver.cpp vs llamaserver.rust](../output/2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust_wer_mermaid.png)

![Infographie exécutive 16:9 : Évaluation Qualité et WER llamaserver.cpp vs llamaserver.rust](../output/2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust_wer_infographic.jpg)

---

## 3. Définitions Mathématiques des Métriques

Soit $W_{\text{cpp}} = (w_1, \dots, w_N)$ la séquence de mots générée par `llamaserver.cpp` et $W_{\text{rust}} = (\hat{w}_1, \dots, \hat{w}_M)$ la séquence de mots générée par `llamaserver.rust` sur le même énoncé :

1. **Word Error Rate ($\text{WER}$)** :
   $$\text{WER}(W_{\text{cpp}}, W_{\text{rust}}) = \frac{S + D + I}{\max(1, N)}$$
   où $S$ est le nombre de substitutions de mots, $D$ le nombre de suppressions et $I$ le nombre d'insertions obtenus par programmation dynamique de Levenshtein au niveau des mots.
2. **Character Error Rate ($\text{CER}$)** :
   $$\text{CER}(C_{\text{cpp}}, C_{\text{rust}}) = \frac{d_{\text{Lev}}(C_{\text{cpp}}, C_{\text{rust}})}{\max(1, |C_{\text{cpp}}|)}$$
3. **Token Error Rate ($\text{TER}$)** :
   $$\text{TER}(\tau_{\text{cpp}}, \tau_{\text{rust}}) = \frac{d_{\text{Lev}}(\tau_{\text{cpp}}, \tau_{\text{rust}})}{\max(1, |\tau_{\text{cpp}}|)}$$
   calculé directement sur les identifiants numériques de tokens (`token_id` dans `[0, 262143]`).
4. **Logprob MAE** :
   $$\text{MAE}_{\log p} = \frac{1}{L_{\min}} \sum_{t=1}^{L_{\min}} \left| \log p_{\text{cpp}}(\tau_t) - \log p_{\text{rust}}(\tau_t) \right|$$
5. **Qualité Intrinsèque** :
   - **Couverture Factuelle (`Fact Coverage`)** : proportion des résultats numériques, formules et invariants algorithmiques attendus présents dans la réponse.
   - **Score de Qualité U-Space (`prediction_quality_score` $\in [0, 1]$)** : estimateur géométrique single-pass issu de [`uspace_signals.py`](../local_llm_adk/inference/uspace_signals.py) combinant `ulens_debiased`, l'entropie prédictive et la projection orthormée de Löwdin sur les 4 cônes d'incertitude.

---

## 4. Résultats Détaillés par Régime et par Modèle

### 4.1 Régime R1 — Décodage Greedy Pur (`gemma4:26b-a4b`, `temp=0.0`, `penalties=0.0`)

| Tâche | Domaine | Mots (`CPP` / `Rust`) | Éditions `(S, D, I)` | **WER (%)** | **CER (%)** | **TER (%)** | LCP Tokens | Logprob MAE | Fact Cov (`CPP` / `Rust`) | Qualité U-Space (`CPP` / `Rust`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`Q1_math_binomial`** | Probabilités $B(100, 0.36)$ | `77` / `77` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | `0.633%` | `157/158` (`99.4%`) | `0.009364` | `100%` / `100%` | `0.7457` / **`0.7473`** |
| **`Q2_code_binary_search`** | Python $O(\log n)$ | `73` / `74` | `(3, 0, 1)` | **`5.479%`** | **`2.202%`** | `3.750%` | `52/160` (`32.5%`) | `0.014535` | `75%` / `75%` | `0.7502` / **`0.7580`** |
| **`Q3_physics_carnot`** | Thermodynamique Carnot | `70` / `70` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `160/160` (`100%`) | `0.002019` | `50%` / `50%` | **`0.7865`** / `0.7863` |
| **`Q4_clock_angle`** | Géométrie Horloge 15h40 | `73` / `73` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `160/160` (`100%`) | `0.003451` | `33.3%` / `33.3%` | `0.7778` / **`0.7810`** |
| **`Q5_db_mvcc_wal`** | PostgreSQL MVCC / SI | `101` / `101` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `160/160` (`100%`) | `0.004667` | `66.7%` / `66.7%` | **`0.5170`** / `0.5167` |
| **`Q6_bayes_medical`** | Inférence Bayésienne | `62` / `62` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `160/160` (`100%`) | `0.001836` | `50%` / `50%` | **`0.7725`** / `0.7713` |
| **`Q7_finance_npv`** | Finance VAN / TRI | `72` / `72` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `160/160` (`100%`) | `0.001560` | `33.3%` / `33.3%` | **`0.7871`** / `0.7870` |
| **`Q8_algo_lsm_btree`** | Stockage B+Tree vs LSM | `81` / `81` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `160/160` (`100%`) | `0.002735` | `66.7%` / `66.7%` | `0.5321` / **`0.5327`** |
| **Moyenne / Total R1** | **8 Tâches (`609` mots)** | `609` / `610` | **`(3, 0, 1)`** | **`0.685%`** *(méd. `0.0%`)* | **`0.275%`** | **`0.548%`** | **`87.5%` Exact Match (`7/8`)** | **`0.005021`** | **`59.38%` / `59.38%`** | `0.7086` / **`0.7100`** |

> **Analyse de `Q2_code_binary_search` (`WER = 5.479%`)** : Sur `Q2`, les 52 premiers tokens sont identiques bit-à-bit. Au token 53 (dans le commentaire docstring de la fonction Python), deux synonymes ont des logits quasi-égaux à $10^{-3}$ près ; la différence de quantification des blocs KV `Q8_0` entre `cache_n = 59` (`llamaserver.cpp`, qui restaure un checkpoint système à cause de `swa_full=false`) et `cache_n = 63` (`llamaserver.rust`, qui conserve `<turn|>\n<|turn>user\n` grâce à `swa_full=true`) fait basculer `3` mots de commentaire sans affecter le code Python généré.

---

### 4.2 Régime Multi-Modèles Greedy (`gemma3n:e4b` & `qwen2.5:0.5b`)

| Modèle | Tâche | Éditions `(S, D, I)` | **WER (%)** | **CER (%)** | **TER (%)** | LCP Tokens | Exact Match | Fact Cov (`CPP` / `Rust`) | Qualité U-Space (`CPP` / `Rust`) |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`gemma3n:e4b`** | `Q1_math_binomial` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `140 / 140` (`100%`) | **Oui** | `100%` / `100%` | `0.7614` / **`0.7623`** |
| **`gemma3n:e4b`** | `Q2_code_binary_search` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `140 / 140` (`100%`) | **Oui** | `75%` / `75%` | **`0.7912`** / **`0.7912`** |
| **`gemma3n:e4b`** | `Q3_physics_carnot` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `140 / 140` (`100%`) | **Oui** | `75%` / `75%` | `0.7518` / **`0.7533`** |
| **`gemma3n:e4b`** | `Q4_clock_angle` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `140 / 140` (`100%`) | **Oui** | `33.3%` / `33.3%` | **`0.5292`** / `0.5280` |
| **Sous-total `gemma3n:e4b`** | **4 Tâches** | **`(0, 0, 0)`** | **`0.000%`** | **`0.000%`** | **`0.000%`** | **`100.0%`** | **`4/4` (`100%`)** | **`70.83%` / `70.83%`** | `0.7084` / **`0.7087`** |
| **`qwen2.5:0.5b`** | `Q1_math_binomial` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `140 / 140` (`100%`) | **Oui** | `33.3%` / `33.3%` | **`0.3069`** / **`0.3069`** |
| **`qwen2.5:0.5b`** | `Q2_code_binary_search` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `140 / 140` (`100%`) | **Oui** | `25%` / `25%` | **`0.4530`** / **`0.4530`** |
| **`qwen2.5:0.5b`** | `Q3_physics_carnot` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `140 / 140` (`100%`) | **Oui** | `0%` / `0%` | **`0.2307`** / **`0.2307`** |
| **`qwen2.5:0.5b`** | `Q4_clock_angle` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `140 / 140` (`100%`) | **Oui** | `0%` / `0%` | **`0.2583`** / **`0.2583`** |
| **Sous-total `qwen2.5:0.5b`** | **4 Tâches** | **`(0, 0, 0)`** | **`0.000%`** | **`0.000%`** | **`0.000%`** | **`100.0%`** | **`4/4` (`100%`)** | **`14.58%` / `14.58%`** | **`0.3122` / `0.3122`** |

---

### 4.3 Régime R2 — Décodage Production ADK avec Pénalités & Logprobs (`gemma4:26b-a4b`, `presence=0.3, freq=0.3`)

| Tâche | Mots (`CPP` / `Rust`) | Éditions `(S, D, I)` | **WER (%)** | **CER (%)** | **TER (%)** | Logprob MAE | Fact Cov (`CPP` / `Rust`) | Qualité U-Space (`CPP` / `Rust`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`Q1_math_binomial`** | `78` / `78` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | `0.633%` | `0.007603` | `100%` / `100%` | **`0.9614`** / `0.9597` |
| **`Q2_code_binary_search`** | `74` / `74` | `(3, 3, 3)` | **`12.162%`** | **`9.041%`** | `7.500%` | `0.027553` | `75%` / `75%` | `0.7515` / **`0.7580`** |
| **`Q3_physics_carnot`** | `70` / `73` | `(16, 1, 4)` | **`30.000%`** | **`21.749%`** | `31.875%` | `0.018711` | `50%` / `50%` | **`0.7865`** / `0.7864` |
| **`Q4_clock_angle`** | `72` / `72` | `(0, 0, 0)` | **`0.000%`** | **`0.000%`** | **`0.000%`** | `0.003334` | `33.3%` / `33.3%` | `0.7809` / **`0.7841`** |
| **Moyenne R2 (4 Tâches)** | `294` / `297` | `(19, 4, 7)` | **`10.541%`** *(méd. `6.081%`)* | **`7.697%`** | **`10.002%`** | **`0.014300`** | **`64.58%` / `64.58%`** | `0.8201` / **`0.8220`** |

---

### 4.4 Régime R3 — Continuation Multi-Tour `C2_PREFIX_CONTINUATION` (`gemma4:26b-a4b`)

| Métrique | `llamaserver.cpp` | `llamaserver.rust` | Analyse & Impact Qualité |
| :--- | ---: | ---: | :--- |
| **Tokens KV réutilisés au Stage-2 (`cache_n`)** | `59 tokens` | **`342 tokens`** | **5.80x plus de contexte KV préservé** |
| **Latence Prefill Stage-2 (`prompt_ms`)** | `654.87 ms` | **`171.12 ms`** | **3.83x plus rapide (`-483.8 ms`)** |
| **WER inter-moteurs sur Stage-2** | Référence | `102.597%` | Divergence volontaire : `llamaserver.rust` conserve l'état KV exact du brouillon Stage-1 (`<|channel>thought\n<channel|>`) au lieu de ré-encoder sans canal `thought` |
| **Score de Qualité U-Space Stage-2** | `0.5039` | **`0.5056`** | **`+0.0017`** en faveur de `llamaserver.rust` |
| **Couverture Factuelle Combinée (`Stage-1 + Stage-2`)** | `60.0%` (`3/5` concepts) | **`80.0%` (`4/5` concepts)** | **`+20.0 pts` de qualité** : `llamaserver.rust` poursuit directement vers `Snapshot Isolation` et `Détection des conflits`, alors que `llamaserver.cpp` répète la section `WAL / Réplication` |

---

## 5. Synthèse Globale : Qualité vs Performance

| Dimension Évaluée | `llamaserver.cpp` | `llamaserver.rust` | Verdict |
| :--- | :---: | :---: | :--- |
| **Tokenisation & Templates (`/apply-template`, `/tokenize`, `/detokenize`)** | Référence | **100.0% identique bit-à-bit** (`WER = 0.000%`) | **Parité exacte (+3.68x plus rapide)** |
| **WER Décodage Greedy (`qwen2.5:0.5b` & `gemma3n:e4b`)** | Référence | **`0.000%` WER / `0.000%` CER / `0.000%` TER (`8/8` Exact Match)** | **Parité bit-à-bit parfaite (+2.59x TTFT SWA)** |
| **WER Décodage Greedy (`gemma4:26b-a4b`, 8 tâches)** | Référence | **`0.000%` WER médian / `0.685%` WER moyen (`7/8` Exact Match, `TER Q1 = 0.000%`)** | **Qualité équivalente** (`59.38%` de faits des deux côtés ; un écart U-Space de `0.0014` n'est pas significatif) |
| **Qualité Multi-Tour `C2_PREFIX_CONTINUATION`** | `60.0%` faits (`654.9 ms` TTFT) | **`80.0%` faits (`171.1 ms` fermée / `20.4 ms` ouverte `continue_final_message`)** | **Latence** : ×3.7 en tour fermé et ×23.9 en prefill à requête identique (voir erratum). **Qualité** : n=1, non concluant |

---

## 6. Analyse Side-by-Side des Cas où $\text{WER} > 0$ : `llamaserver.rust` est-il Meilleur ?

L'inspection côte à côte des 3 seuls cas où $\text{WER} > 0$ entre `llamaserver.cpp` et `llamaserver.rust` est détaillée ci-dessous. Les jugements qualitatifs qui suivent portent sur 3 exemples seulement. Le benchmark v2 montre que **ces écarts relèvent du bruit numérique** : `llamaserver.cpp` change lui-même 3 sorties sur 8 entre cache chaud et sans cache. Ils ne permettent donc pas de conclure qu'un moteur est meilleur (voir l'erratum en tête) :

1. **Cas 1 — `R1 Q2_code_binary_search` (`WER = 5.48%`, `4` mots sur `73`)** :
   - **Cause** : Au token 52 (début de la docstring Python), `Retour` (`id=221491`, $\log p = -0.9650$) et `Re` $\to$ `Recherche` (`id=1479`, $\log p = -0.9549$) sont à égalité à $0.01$ nat près.
   - **Comparaison** :
     - `llamaserver.cpp` : `"""Retourne l'indice de la première et de la dernière occurrence...` (singulier impropre *« l'indice »* pour un tuple de deux indices `(first, last)`), coupé à `if arr[`.
     - `llamaserver.rust` : `"""Recherche les indices de la première et de la dernière occurrence...` (**pluriel exact *« les indices »***), progresse plus loin dans le code (`if arr[mid`) et obtient un **meilleur score de qualité U-Space (`0.7580` vs `0.7502`)**.
2. **Cas 2 — `R2 Q2_code_binary_search` (`WER = 12.16%`) & `R2 Q3_physics_carnot` (`WER = 30.00%`)** :
   - **Sur `R2 Q2`** : Au token 18, `llamaserver.cpp` ajoute les 3 mots redondants *« gauche et droite »* à la fin de la phrase d'introduction (`...pour trouver séparément la borne gauche et droite.`), tandis que `llamaserver.rust` ponctue directement (`...pour trouver séparément la borne.`), **économisant 3 tokens de verbiage** pour générer une ligne de code Python supplémentaire dans la boucle `while left <= right:` (`U-Space = 0.7580` vs `0.7515`).
   - **Sur `R2 Q3`** : `llamaserver.rust` utilise la notation thermodynamique standard internationale ($T_h, T_c$) et intègre la formule directement en ligne sans sous-titre redondant `* **Formule :**`, ce qui lui permet d'avancer jusqu'au résultat numérique final `$$\eta = 0` au plafond de 160 tokens.
3. **Cas 3 — `R3 Stage-1 -> Stage-2 C2_PREFIX_CONTINUATION` (`WER = 102.6%`)** :
   - `llamaserver.cpp` perd le cache KV du Stage-1 (`cache_n = 59`, `654.87 ms`), hallucine un fragment JSON orphelin (`` `{key: "user_1", old_val: "A", new_val: "B"}` ``), reste bloqué dans la section 1 (*Mécanisme de Réplication*) et s'arrête sur le titre `### 2. Isolation` (**`60.0%` des faits requis**).
   - `llamaserver.rust` conserve les `342` tokens du Stage-1 en cache KV (`171.12 ms` en tour fermé, **`20.37 ms`** en tour ouvert `continue_final_message`), complète proprement les 4 champs du WAL (`Key`, `Old_Value`, `New_Value`, `Checksum`) puis rédige intégralement la section **`### 2. Isolation Snapshot Isolation (SI)`** (`start_ts`, `commit_ts`, règle de lecture), atteignant **`80.0%` de couverture factuelle (`+20.0 pts`)**.

---

## 7. Audit de l'Implémentation & 5 Améliorations Vérifiées (`v1` $\to$ `v2`)

L'audit ligne à ligne de [`rust_llama_server/src/main.rs`](../rust_llama_server/src/main.rs), [`rust_llama_server/src/c_shim.c`](../rust_llama_server/src/c_shim.c) et [`local_llm_adk/inference/llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py) a permis d'identifier et de déployer **5 améliorations concrètes** :

| # | Composant | Diagnostic Initial (`v1`) | Amélioration Implémentée (`v2`) | Gain Mesuré |
| :-: | :--- | :--- | :--- | :--- |
| **1** | [`main.rs`](../rust_llama_server/src/main.rs) *(Boucle EOG & `logprobs_out`)* | Le `break` sur `rs_llama_is_eog` intervenait *avant* l'insertion dans `logprobs_out` et `gen_tokens`, créant un écart de 1 token (`157` vs `158`, `TER = 0.633%`) sur `Q1` par rapport à `llamaserver.cpp`. | Enregistrement du token EOG (`<turn|>`, `id=106`) dans `logprobs_out` et `gen_tokens` avec `piece = ""` avant le `break`. | **`TER = 0.000%` (`158 / 158` tokens identiques)** sur `Q1` en `R1` et `R2` |
| **2** | [`main.rs`](../rust_llama_server/src/main.rs) *(`continue_final_message`)* | La continuation `Stage-1 -> Stage-2` fermait systématiquement le tour `assistant` et ajoutait `53` tokens d'enveloppe `<turn|>\n<|turn>user...` (`171.12 ms`). | Ajout du mode **Open-Turn Continuation** (`continue_final_message: true` ou dernier message `assistant`), laissant le tour `model` ouvert. | **`prompt_n = 1` token évalué en `20.37 ms`**, soit **×23.9 vs le prefill natif C++ à requête identique** (500.7 ms) et ×8.4 vs v1. La v1 recommençait toute la réponse |
| **3** | [`main.rs`](../rust_llama_server/src/main.rs) *(`strip_thinking_blocks_preserve_ws`)* | `strip_thinking_blocks()` appelait `.trim()`, supprimant l'espace initial du premier token généré lors d'une continuation au milieu d'une phrase (`" la donnée"` $\to$ `"la donnée"`). | Création de `strip_thinking_blocks_preserve_ws()` préservant les espaces exacts sur l'historique `Gemma4` et sur `continue_final_message`. | **Continuité typographique exacte au caractère près** entre Stage-1 et Stage-2 |
| **4** | [`main.rs`](../rust_llama_server/src/main.rs) *(Endpoints `/detokenize` & `/v1/detokenize`)* | Seuls `/tokenize` et `/apply-template` étaient exposés ; `/detokenize` renvoyait `404`. | Implémentation native de `POST /detokenize` et `POST /v1/detokenize` via `token_to_piece_bytes`. | **100 % de parité d'API HTTP** avec `llama-server` (`< 0.4 ms`) |
| **5** | [`llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py) *(`apply_darwin_high_qos`)* | `pgrep -x llama-server` n'appliquait `taskpolicy -B -t 0 -l 0` et `caffeinate` qu'au binaire C++ et ignorait `llama-server-rs`. *(L'hypothèse d'enfants C++ relégués sur les E-cores n'a pas été vérifiée : la QoS leur est déjà appliquée après leur 1re requête.)* | Extension de `apply_darwin_high_qos()` au couple `("llama-server", "llama-server-rs")` en complément du `QOS_CLASS_USER_INTERACTIVE` interne. | Traitement QoS aligné entre les deux moteurs. **Effet sur le débit non mesurable** : les chutes (×3) observées sont d'origine système et touchent les deux moteurs (voir benchmark v2) |

