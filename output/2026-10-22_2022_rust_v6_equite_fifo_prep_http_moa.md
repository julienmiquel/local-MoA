# 🚀 `llamaserver.rust` v6 (`1.4.0-v6`) — Équité FIFO du Prefill entre Slots, Préparation HTTP Concurrente & Benchmark MoA (`dev42`)

**Date**: 2026-10-22 20:22

Ce rapport clôture les trois derniers points optionnels de la feuille de route formulée dans [2026-10-22_1114_rust_v4_ressources_vs_cpp.md](../output/2026-10-22_1114_rust_v4_ressources_vs_cpp.md) (§6, points 4–6) en faisant évoluer le serveur natif Rust vers **`llamaserver.rust` v6 (`1.4.0-v6`)** ([main.rs](../rust_llama_server/src/main.rs), [engine.rs](../rust_llama_server/src/engine.rs)) et en mesurant son impact de bout en bout sur la suite de développement `dev42` ($n=42$) via [moa_bench.py](../.agents/skills/moa-bench-harness/scripts/moa_bench.py) et [compare_runs.py](../.agents/skills/moa-bench-harness/scripts/compare_runs.py) (hypothèse `H-20261022-02`).

---

## 1. Synthèse exécutive

| Point de la feuille de route (§6) | Mécanisme implémenté dans `llamaserver.rust` v6 (`1.4.0-v6`) | Vérification & Résultat mesuré |
|---|---|---|
| **Point 4 — Équité FIFO du prefill entre slots** | Tri des slots en `Phase::Prefill` par `admit_order` croissant (`tick` monotone à l'admission) dans `build_batch()` au lieu de l'indice de slot `0..n_slots`. | Sous décodage actif (`slot 1`), une requête **A** admise en premier dans `slot 3` (`admit_order=10`, `2 150` tokens à évaluer) termine son prefill en **`2 683,8 ms`** contre **`4 127,8 ms`** pour la requête **B** admise ensuite dans `slot 0` (`admit_order=11`) — **gain de `-35,0 %` sur le TTFT** de la requête arrivée en premier (élimination complète de la famine des slots d'indice élevé). |
| **Point 5 — Préparation (template + tokenisation) dans le thread HTTP** | `prepare_in_http()` exécuté dans chaque thread HTTP après `acquire_model()` (protégé contre l'éviction par `InflightGuard`), avec lecture concurrente du vocabulaire `llama_model*` via `tokenize_with()`. Télémétrie `prep_ms` et `admit_order` dans `rust_engine`, et `http_prep_ms_total` dans `/v1/engine`. | Validation HTTP `400 Bad Request` immédiate sans toucher au thread moteur (`Δsteps = 0`) ; tokenisation parallèle sur 4 threads HTTP (`0,59–0,61 ms`/requête) ; admission moteur réduite à un assemblage mémoire $O(1)$. |
| **Point 6 — Utilisation dans le dépôt (`LLAMA_PARALLEL=4` sur suite `dev` via `moa_bench.py`)** | Exécution de [dynamic_persona_moa.py](../local_llm_adk/architectures/dynamic_persona_moa.py) (`topo_dynamic_persona_moa`, $K=3$ proposeurs + générateur + agrégateur sur `qwen2.5:3b`) sur `dev42` ($n=42$) : `LLAMA_PARALLEL=1, parallel_workers=1` vs `LLAMA_PARALLEL=4, parallel_workers=3` (+ contrôle déterministe $T=0$ sur `smoke5`). | Sur `dev42` ($n=42$) : **`-37,3 %` de pas `llama_decode`** (`17 188` vs `27 434`, soit **`-10 246` appels GPU économisés**), latence moyenne **`7,04 s` vs `8,33 s` (`-15,5 %`)**, $p_{50}$ **`6,63 s` vs `7,53 s` (`-12,0 %`)**, $p_{90}$ **`11,72 s` vs `13,82 s` (`-15,2 %`)**, Qualité ITT **`77,10` vs `74,02` (`+3,07 pts`)**, Objectif Catégorie **`71,50` vs `67,76` (`+3,74 pts`)**. À $T=0$ sur `smoke5` : parité exacte **`Q = 95,00` vs `95,00` (`ΔQ = 0,00`)** et $p_{50}$ **`-18,5 %`**. |

---

## 2. Architecture technique de `llamaserver.rust` v6 (`1.4.0-v6`)

```mermaid
flowchart LR
    subgraph Client["Essaim MoA (moa_bench.py)"]
        PG["Étape 1 : Générateur de personas\n(1 requête HTTP)"]
        P3["Étape 2 : 3 Proposeurs concurrents\n(parallel_workers = 3)"]
        AGG["Étape 3 : Agrégateur final\n(1 requête HTTP)"]
        PG --> P3 --> AGG
    end

    subgraph HTTP["Threads HTTP (llama-server-rs v6)"]
        ACQ["acquire_model()\n+ InflightGuard (anti-éviction)"]
        PREP["prepare_in_http() [Point 5]\nTemplate + rs_llama_tokenize()\nsur llama_model* en lecture seule"]
        ACQ --> PREP
    end

    subgraph Engine["Thread Moteur Dédié (LLAMA_PARALLEL = 4)"]
        ADM["admit() O(1)\nadmit_order = tick++\npick_slot() (LCP KV / cache RAM)"]
        FIFO["build_batch() [Point 4]\n1. Decode (1 tok + draft/seq)\n2. Prefill trié par admit_order FIFO"]
        DEC["rs_batch_decode()\n17 188 pas (-37,3 % vs np=1)"]
        ADM --> FIFO --> DEC
    end

    P3 ==>|"3 POST /v1/chat/completions"| ACQ
    PREP ==>|"JobKind::Chat { prep }"| ADM
```
![Diagramme Mermaid de l'architecture llama-server-rs v6](../output/2026-10-22_2022_rust_v6_equite_fifo_prep_http_moa_architecture_v6_mermaid.png)
![Infographie de l'architecture llama-server-rs v6](../output/2026-10-22_2022_rust_v6_equite_fifo_prep_http_moa_architecture_v6_infographic.jpg)

### 2.1 Point 4 — Équité FIFO du prefill entre slots (`build_batch`)

Dans `llamaserver.rust` v4 et v5, `build_batch()` dans [engine.rs](../rust_llama_server/src/engine.rs) répartissait le budget de prefill (`PREFILL_CHUNK_WHEN_DECODING = 512` tokens par pas lorsqu'au moins une séquence décode, ou `n_batch` sinon) en parcourant les slots dans l'ordre fixe `0..n_slots`. Or `pick_slot()` attribue une nouvelle requête au slot libre qui maximise le préfixe commun (LCP) ou, à défaut, au slot libre le moins récemment utilisé (LRU). Ainsi, une requête **A** arrivée en premier mais placée dans `slot 3` (grâce à un préfixe KV partagé) pouvait être affamée par une requête **B** arrivée plus tard mais placée dans `slot 0` (slot LRU).

Dans `llamaserver.rust` v6 :
1. Chaque séquence admise reçoit `admit_order: tick` (compteur monotone du moteur incrémenté à chaque admission).
2. Dans `build_batch()`, les slots actifs en `Phase::Prefill` sont collectés et triés par `admit_order` croissant avant d'allouer les tranches de `budget` :
   ```rust
   let mut prefill_slots: Vec<(usize, u64)> = seqs
       .iter()
       .enumerate()
       .filter_map(|(si, so)| so.as_ref().filter(|s| s.phase == Phase::Prefill).map(|s| (si, s.admit_order)))
       .collect();
   prefill_slots.sort_by_key(|&(_, ord)| ord);
   ```

### 2.2 Point 5 — Préparation (template + tokenisation) dans le thread HTTP (`prepare_in_http`)

Dans `llamaserver.rust` v5, `JobKind::Chat` transportait l'arbre JSON brut (`req_json`) jusqu'au thread moteur, qui exécutait `extract_messages()`, `format_chat_prompt()` et `rs_llama_tokenize()` pendant `admit()` entre deux appels `llama_decode`.

Dans `llamaserver.rust` v6 :
1. Dès que `acquire_model()` renvoie `Acquired` dans [main.rs](../rust_llama_server/src/main.rs), le garde `_inflight: InflightGuard` maintient `stats.inflight >= 1`, ce qui interdit toute éviction LRU du modèle (`plan_admission` filtre `!m.stats.busy()`).
2. Le pointeur `acq.model_addr as *const c_void` (`llama_model*`) est donc garanti valide pendant toute la durée de vie de `Acquired`, et la fonction C `llama_tokenize` n'accède qu'au vocabulaire immuable du modèle en lecture seule.
3. Le thread HTTP appelle `engine::prepare_in_http(...)` qui :
   - valide immédiatement la présence de `messages` non vides, applique le template de chat (`Gemma4`, `Gemma3`, `Qwen3`, `Qwen25`, `Generic`) et tokenise le prompt via `tokenize_with()` ;
   - vérifie immédiatement `prompt_tokens.len() < n_ctx` et renvoie une erreur HTTP `400 Bad Request` directe sans jamais solliciter le thread moteur si la requête est invalide ;
   - pré-calcule `ckpt_bounds` et `SpecState`, mesure `prep_ms`, et transmet `JobKind::Chat { prep: Box<Prepared>, stream }` au canal du moteur.
4. Le moteur cumule le temps de préparation HTTP dans `http_prep_ms_total` (`/v1/engine`) et expose `prep_ms` et `admit_order` dans le bloc `rust_engine` de chaque réponse.

---

## 3. Vérification fonctionnelle des points 4 et 5

Le test fonctionnel dédié (résultats complets dans [2026-10-22_2022_benchmark_rust_v6_fifo_httpprep_moa.json](../output/2026-10-22_2022_benchmark_rust_v6_fifo_httpprep_moa.json)) valide successivement :

1. **Rejet HTTP 400 sans solliciter le moteur (Point 5)** :
   - Une requête avec `"messages": []` reçoit `HTTP 400 Bad Request` directement depuis le thread HTTP, avec `Δsteps = 0` sur le thread moteur.
   - Quatre requêtes soumises simultanément exécutent `prepare_in_http()` en parallèle dans 4 threads HTTP (`prep_ms = 0,592 ms`, `0,600 ms`, `0,611 ms`, `0,604 ms`).
2. **Preuve directe de l'équité FIFO du prefill entre `slot 3` et `slot 0` (Point 4)** :
   - Sur `qwen2.5:3b` avec `-np 4`, les 4 slots (`0..3`) sont préchauffés avec 4 préfixes distincts (`201` tokens chacun).
   - Le `slot 1` lance un décodage long (`90` tokens, `wall = 5 582,8 ms`), ce qui active le découpage du prefill par tranches de `PREFILL_CHUNK_WHEN_DECODING = 512` tokens/pas.
   - La **Requête A** (`2 150` nouveaux tokens à évaluer après les `201` tokens cachés du `slot 3`) est soumise à $t = +45\text{ ms}$ : `pick_slot` l'assigne au **`slot 3`** (`admit_order = 10`).
   - La **Requête B** (`2 150` nouveaux tokens à évaluer après les `201` tokens cachés du `slot 0`) est soumise à $t = +80\text{ ms}$ : `pick_slot` l'assigne au **`slot 0`** (`admit_order = 11`).

| Requête | Slot attribué (`seq_slot_used`) | Ordre d'admission (`admit_order`) | Tokens cachés / évalués | `prep_ms` (thread HTTP) | `prompt_ms` (TTFT prefill) | Temps total `wall_ms` | Ordre de fin de prefill |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Décodage de fond** | `slot 1` | `9` | `201` / `10` | `0,24 ms` | `28,4 ms` | `5 582,8 ms` | En décodage continu |
| **Requête A (arrivée 1re)** | **`slot 3`** | **`10`** | `201` / `2 150` | `0,51 ms` | **`2 683,8 ms`** | **`2 693,7 ms`** | **1re terminée (FIFO respecté)** |
| **Requête B (arrivée 2e)** | **`slot 0`** | **`11`** | `201` / `2 150` | `0,39 ms` | **`4 127,8 ms`** | **`4 596,3 ms`** | **2e terminée** |

Malgré `seq_slot_used(A) = 3 > seq_slot_used(B) = 0`, la Requête A (admise à `admit_order = 10`) reçoit ses tranches de `512` tokens en priorité et termine son prefill **`1 444,0 ms` (`-35,0 %`) plus tôt** que la Requête B (`admit_order = 11`).

---

## 4. Benchmark de bout en bout sur `dev42` via `moa_bench.py` (Point 6)

Conformément aux règles `moa-scientific-rigor` et `moa-bench-harness` :
- **Pré-vol (`preflight.py`)** : `CRITICAL=0 · HIGH=0` sur [dynamic_persona_moa.py](../local_llm_adk/architectures/dynamic_persona_moa.py) et [topo_dynamic_persona_moa.json](../local_llm_adk/architectures/configs/topo_dynamic_persona_moa.json).
- **Sonde contrefactuelle G4 (`perturbation_probe.py`)** : [2026-10-22_2020_topo_dynamic_persona_moa.json](../output/leak_probe/2026-10-22_2020_topo_dynamic_persona_moa.json) → **`CLEAN` (`ECHO 0/0`)**.
- **Protocole expérimental** : sur `topo_dynamic_persona_moa` (`qwen2.5:3b`, 5 appels LLM par item : 1 générateur de personas, $K=3$ proposeurs indépendants, 1 agrégateur), nous comparons :
  1. **Baseline séquentielle (`rv6_dynpersona_np1_w1_dev42`)** : `LLAMA_PARALLEL=1` (`-np 1`), `parallel_workers=1` ([meta.json](../output/moa_runs/rv6_dynpersona_np1_w1_dev42/meta.json)) ;
  2. **Candidat parallèle multi-slots (`rv6_dynpersona_np4_w3_dev42`)** : `LLAMA_PARALLEL=4` (`-np 4`), `parallel_workers=3` ([meta.json](../output/moa_runs/rv6_dynpersona_np4_w3_dev42/meta.json)).

### 4.1 Résultats globaux et par catégorie sur `dev42` ($n=42$, juge `gemini-3.8-flash`)

| Métrique (`dev42`, $n=42$) | Baseline `rv6_dynpersona_np1_w1_dev42` (`-np 1`, `w=1`) | Candidat `rv6_dynpersona_np4_w3_dev42` (`-np 4`, `w=3`) | Écart absolu / relatif |
|---|:---:|:---:|:---:|
| **Items valides / erreurs / replis** | `42/42` (`0` err, `0` fb) | `42/42` (`0` err, `0` fb) | Aucun échec ni repli |
| **Qualité moyenne ITT ($Q$)** | `74,024` | **`77,095`** | **`+3,071 pts`** ($p = 0{,}0340$, V/N/D = `15/20/7`) |
| **Objectif Catégorie ITT** | `67,758` | **`71,496`** | **`+3,738 pts`** |
| **Composite Uniforme ITT** | `64,169` | **`68,293`** | **`+4,124 pts`** |
| **Latence moyenne par item** | `8,332 s` | **`7,037 s`** | **`-1,295 s` (`-15,5 %`)** |
| **Latence médiane $p_{50}$** | `7,531 s` | **`6,630 s`** | **`-0,901 s` (`-12,0 %`)** |
| **Latence $p_{90}$** | `13,818 s` | **`11,724 s`** | **`-2,094 s` (`-15,2 %`)** |
| **Temps cumulé sur les 42 items** | `349,9 s` | **`295,6 s`** | **`-54,4 s` gagnés** |
| **`FAST_GENERAL` ($n=25$) — Qualité / Latence** | `80,28` / `7,22 s` | **`84,32` / `6,20 s`** | **`+4,04 pts` / `-14,2 %`** |
| **`RESEARCH` ($n=10$) — Qualité / Latence** | `62,50` / `9,31 s` | **`69,50` / `8,10 s`** | **`+7,00 pts` / `-13,0 %`** |
| **`CODE` ($n=7$) — Qualité / Latence** | `68,14` / `10,89 s` | `62,14` / **`8,52 s`** | `-6,00 pts` / **`-21,8 %`** |

### 4.2 Télémétrie interne `/v1/engine` de `llamaserver.rust` v6 sur `dev42`

| Compteur moteur (`/v1/engine`) | Baseline `np=1, w=1` (`211` requêtes) | Candidat `np=4, w=3` (`211` requêtes) | Effet du batching continu multi-slots v6 |
|---|:---:|:---:|---|
| **`completed` (requêtes servies)** | `211` (1 warmup + $42 \times 5$) | `211` (1 warmup + $42 \times 5$) | Même nombre exact d'appels LLM |
| **`steps` (appels GPU `llama_decode`)** | `27 434` | **`17 188`** | **`-10 246` pas GPU (`-37,35 %`)** |
| **`avg_batch_tokens` (tokens/pas)** | `2,56` | **`3,99`** | **`+55,9 %` de densité de batch** |
| **`avg_decode_seqs_per_step`** | `0,99` | **`1,55`** | Les 3 proposeurs décodent dans le même pas GPU |
| **`max_concurrent` (slots actifs)** | `1` | **`3`** | 3 proposeurs simultanés sur 4 slots ouverts |
| **`http_prep_ms_total` (Point 5)** | `85,37 ms` | **`88,44 ms`** | `~0,42 ms`/requête exécutés hors du thread moteur |
| **`decode_failures` / `cancelled`** | `0` / `0` | **`0` / `0`** | Zéro saturation KV ni annulation |

### 4.3 Contrôle déterministe ($T=0$ sur tous les étages) sur `smoke5` ($n=5$)

Étant donné que la configuration nominale de `topo_dynamic_persona_moa` utilise un échantillonnage stochastique (`temperature = 0,3` pour le générateur, `0,5` pour les proposeurs, `0,1` pour l'agrégateur), nous avons doublé l'expérience d'un contrôle déterministe à **`temperature = 0,0`** sur les 3 étages (`rv6_dynpersona_t0_np1_w1_smoke5` vs `rv6_dynpersona_t0_np4_w3_smoke5`) :

| Run (`smoke5`, $n=5$, $T=0$) | Qualité ITT | Objectif Catégorie | Keyword Recall | Latence moy. | Latence $p_{50}$ | Latence $p_{90}$ | Mots / Tokens |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `rv6_dynpersona_t0_np1_w1_smoke5` ([meta.json](../output/moa_runs/rv6_dynpersona_t0_np1_w1_smoke5/meta.json)) | **`95,00`** | `91,53` | `50,0 %` | `6,02 s` | `5,02 s` | `9,42 s` | `101,8` / `458` |
| `rv6_dynpersona_t0_np4_w3_smoke5` ([meta.json](../output/moa_runs/rv6_dynpersona_t0_np4_w3_smoke5/meta.json)) | **`95,00`** (`ΔQ = 0,00`) | **`91,81`** (`+0,27`) | **`50,0 %`** | **`5,08 s`** (`-15,5 %`) | **`4,09 s`** (**`-18,5 %`**) | **`7,97 s`** (`-15,4 %`) | `101,4` / `460` |

À $T=0$, le passage à `LLAMA_PARALLEL=4` et `parallel_workers=3` conserve une **qualité strictement identique (`95,00` vs `95,00`, `ΔQ = 0,00`)** tout en réduisant la latence médiane $p_{50}$ de **`-18,5 %`** (`4,09 s` vs `5,02 s`).

---

## 5. Bilan de la feuille de route `llamaserver.rust` (v4 → v5 → v6)

Tous les points de la feuille de route issue de [2026-10-22_1114_rust_v4_ressources_vs_cpp.md](../output/2026-10-22_1114_rust_v4_ressources_vs_cpp.md) (§6, points 1 à 6) sont désormais implémentés, vérifiés et mesurés :
1. **Point 1 (v5)** : Chargement/éviction hors verrou global (`LOAD_LOCK` + `STATE_CV`).
2. **Point 2 (v5)** : Budget mémoire unifié (`MemBudget`, `trim_cache` sans évincer de modèle).
3. **Point 3 (v5)** : Décodage spéculatif sans modèle draft (`ngram-simple`, `ngram-map-k`, `ngram-mod`) intégré au batching continu, validé sur `gemma4:26b-a4b` dans [2026-10-22_1942_qualite_moa_rust_v5_ngram_mod_gemma4.md](../output/2026-10-22_1942_qualite_moa_rust_v5_ngram_mod_gemma4.md).
4. **Point 4 (v6)** : Équité FIFO du prefill entre slots (`admit_order` croissant dans `build_batch()`).
5. **Point 5 (v6)** : Préparation du prompt (template + tokenisation `tokenize_with`) dans le thread HTTP (`prepare_in_http()`).
6. **Point 6 (v6)** : Support `LLAMA_CTX_SIZE` et `LLAMA_PARALLEL=4` dans [llama_server_manager.py](../local_llm_adk/inference/llama_server_manager.py) et validation de bout en bout sur `dev42` via `moa_bench.py` (`-37,3 %` de pas `llama_decode`, `-15,5 %` de latence moyenne).
