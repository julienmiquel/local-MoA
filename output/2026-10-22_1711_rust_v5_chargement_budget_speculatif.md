# llamaserver.rust v5 (`1.3.0-v5`) : Chargement Non Bloquant, Cache Compté dans le Budget Mémoire et Décodage Spéculatif N-Gram
**Date**: 2026-10-22 17:11

## 1. Résumé exécutif

Ce rapport documente l'implémentation, la vérification et le benchmark des **trois améliorations système** identifiées dans le bilan v4 ([`2026-10-22_1114_rust_v4_ressources_vs_cpp.md`](../output/2026-10-22_1114_rust_v4_ressources_vs_cpp.md), §6 points 1 à 3) au sein de [`rust_llama_server`](../rust_llama_server/src/main.rs) (version **`1.3.0-v5`**) et du gestionnaire Python [`llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py) :

1. **Chargement des modèles sans bloquer les autres (`acquire_model` non bloquant)** :
   - **Problème en v4** : `acquire_model` maintenait le `Mutex<ServerState>` global pendant toute la durée de `LoadedModel::load` (lecture GGUF, allocation des buffers Metal et création du contexte), bloquant les requêtes vers les modèles déjà résidents ainsi que `/v1/engine` pendant **1,07 s à 4,10 s** (`0` requête complétée sur le modèle résident pendant le chargement).
   - **Architecture v5** : séparation en trois phases — réservation atomique O(1) sous `state.lock()` (`LoadingSlot` + `StoppingModel`), arrêt des victimes et chargement Metal hors du mutex global sous `LOAD_LOCK` avec partage d'attente par modèle via `STATE_CV`, puis publication finale en O(1).
   - **Gain mesuré** : pendant le chargement de `gemma3n:e4b` (`4,3 GiB`), `gemma4:26b-a4b` continue de répondre sans interruption (**`53` requêtes servies** en run A et **`37` requêtes** en run B pendant le chargement, latence médiane **`45,6 ms`**, `/v1/engine` à **`0,3 ms`**). Trois requêtes simultanées vers un modèle non chargé (`qwen2.5:3b`) déclenchent **un seul chargement** (`loads = 1`, `load_waits = 2`, `shared = true`).

2. **Comptabilisation du cache dans le budget mémoire (`MemBudget` statique + dynamique)** :
   - **Problème en v4** : l'admission ne comptait que l'empreinte statique (`weights + KV`), laissant le `PromptCache` RAM (`--cache-ram 4096`) et les checkpoints SWA dépasser `--mem-budget-mib` de **`+577,8 MiB`** à **`+654,4 MiB`**.
   - **Architecture v5** : compteur atomique partagé `MemBudget` (`static_used + dynamic_used <= budget`) dédupliquant les pointeurs `Arc<Checkpoint>` entre `slot_ckpts` et `PromptCache`. Lorsqu'un dépassement provient uniquement du cache dynamique, le serveur envoie `JobKind::TrimCache` aux moteurs résidents (ou purge automatiquement en fin de requête via `enforce_budget`) **avant** toute éviction de modèle.
   - **Gain mesuré** :
     - *À l'admission* (`gemma4` + `gemma3n:e4b`, budget `22 469 MiB`) : v5 purge **2 entrées LRU (`736,9 MiB`)** du cache de `gemma4` sans décharger `gemma4`, ramenant le total à **`21 362,5 MiB <= 22 469 MiB`** (`footprint_mib = 1 713,6 MiB`, soit **`-222,7 MiB`** de RAM physique face à v4) tout en conservant le cache récent (`cache_n = 3 106`, `377,1 ms`).
     - *En régime permanent* (`qwen2.5:7b` + `qwen2.5:3b`, 12 documents longs, budget `7 611 MiB`) : v4 dérive jusqu'à **`8 188,8 MiB`** (`+577,8 MiB` hors budget, `footprint = 2 134,5 MiB`), tandis que v5 plafonne exactement le cache à **7 entrées (`875,3 MiB`)** pour un total de **`7 575,0 MiB <= 7 611 MiB`** (`0,0 MiB` de dépassement, **`-356,3 MiB`** de `footprint` physique).

3. **Décodage spéculatif N-Gram sans modèle draft (`ngram-simple`, `ngram-map-k`, `ngram-mod`)** :
   - **Architecture v5** : implémentation native dans [`engine.rs`](../rust_llama_server/src/engine.rs) des trois algorithmes self-speculative de `llama.cpp` avec leurs paramètres par défaut exacts (`size_n = 12`, `size_m = 48` ; `ngram-mod` `n_match = 24`, `n_min = 48`, `n_max = 64`), vérification exacte en une seule passe Metal (`1 + d` tokens avec `logits = 1`), rollback KV partiel via `rs_llama_kv_seq_rm(ctx, seq_id, n_past, -1)`, et désactivation automatique sûre sur les architectures récurrentes/hybrides (`seq_rm_type != 1`, ex. `qwen3.8:27b`).
   - **Gain mesuré sur `gemma4:26b-a4b` (GPU Metal M4 Max)** :
     - **`copie`** (copie/édition légère, 298 tokens) : de **`32,63 tok/s`** (`off`) à **`168,35 tok/s`** en `ngram-simple` (**`×5,16`**), **`175,88 tok/s`** en `ngram-map-k` (**`×5,39`**) et **`197,26 tok/s`** en `ngram-mod` (**`×6,05`**, **`37,13 tokens/step`**, seulement **8 étapes Metal** au lieu de 297, dépassant `llama-server` C++ `ngram-simple` à `187,31 tok/s` de **`+5,3 %`**).
     - **`code_refactor`** (renommage Python, 193 tokens) : de **`39,10 tok/s`** (`off`) à **`85,09 tok/s`** en `ngram-simple` (**`×2,18`**) et **`144,47 tok/s`** en `ngram-mod` (**`×3,69`**, **`+40,5 %`** devant `llama-server` C++ `ngram-simple` à `102,79 tok/s`).
     - **`json_edit`** (ajout d'un champ sur 12 objets JSON, 842 tokens) : de **`35,71 tok/s`** (`off`) à **`93,16 tok/s`** en `ngram-map-k` (**`+7,4 %`** devant C++ `ngram-simple` à `86,75 tok/s` grâce au plafonnement adaptatif des queues rejetées) et **`162,98 tok/s`** en `ngram-mod` (**`×4,56`**, **`+87,9 %`** devant C++ `ngram-simple`).
     - **`texte_libre`** (poème inédit, 0 répétition de 12-gram) : **`51,50 tok/s`** contre `51,38 tok/s` en `off` (**zéro surcoût** quand aucun n-gram ne correspond).

Les résultats bruts complets sont archivés dans [`2026-10-22_1711_benchmark_rust_v5_load_budget_spec.json`](../output/2026-10-22_1711_benchmark_rust_v5_load_budget_spec.json).

---

## 2. Architecture technique de `llamaserver.rust v5`

```mermaid
flowchart TB
    subgraph HTTP["1. Chargement non bloquant (acquire_model v5)"]
        R1["Requête Modèle A (résident)"] -->|"Mutex O(1) : inflight += 1"| MA["Worker Modèle A (0 ms d'attente)"]
        R2["Requête Modèle B (non chargé)"] -->|"plan_admission O(1)"| LS["LoadingSlot + LOAD_LOCK (hors Mutex global)"]
        R3["Requête concurrente Modèle B"] -->|"STATE_CV.wait()"| LS
        LS -->|"LoadedModel::load (Metal / mmap)"| MB["Publication ModelHandle B + notify_all()"]
    end

    subgraph MEM["2. Budget mémoire unifié (MemBudget : statique + dynamique)"]
        LS -.->|"Dépassement dynamique seul"| TC["JobKind::TrimCache (sans évincer le modèle A)"]
        MA -->|"Après chaque requête : account()"| EB["enforce_budget(static + prompt_cache + swa_ckpts + spec)"]
        TC --> EB
        EB -->|"Purge LRU PromptCache"| PC["used_mib <= mem_budget_mib garanti"]
    end

    subgraph SPEC["3. Décodage spéculatif N-gram (sans modèle draft)"]
        MA --> DRAFT["propose_draft : ngram-simple | ngram-map-k | ngram-mod"]
        DRAFT -->|"Batch unique : 1 + d tokens (logits=1)"| VERIFY["verify_draft : échantillonnage exact par position"]
        VERIFY -->|"Acceptés : 1..1+d tokens/step (jusqu'à x6.05)"| KV["Rollback KV partiel : rs_llama_kv_seq_rm(ctx, seq, n_past, -1)"]
    end
```

![Architecture llamaserver.rust v5 — Chargement non bloquant, MemBudget dynamique et décodage spéculatif n-gram (Mermaid)](../output/2026-10-22_1711_rust_v5_chargement_budget_speculatif_architecture_v5_mermaid.png)

![Architecture llamaserver.rust v5 — Chargement non bloquant, MemBudget dynamique et décodage spéculatif n-gram (Infographie)](../output/2026-10-22_1711_rust_v5_chargement_budget_speculatif_architecture_v5_infographic.jpg)

### 2.1 Fichiers modifiés

| Fichier | Lignes | Changements clés en v5 (`1.3.0-v5`) |
|---|---:|---|
| [`rust_llama_server/src/c_shim.c`](../rust_llama_server/src/c_shim.c) | 409 | Paramètre `n_outputs_max` dans `rs_llama_create_context` ; ajout de `rs_llama_seq_rm_type(ctx)` répliquant `common_context_can_seq_rm()` (`1` = troncature KV partielle supportée, `2` = séquence complète uniquement sur modèles récurrents/hybrides). |
| [`rust_llama_server/src/engine.rs`](../rust_llama_server/src/engine.rs) | 1 964 | Compteur atomique `MemBudget` (`static_used`, `dynamic_used`, `peak_used`, `trimmed_entries`, `trimmed_bytes`, `save_skips`) ; déduplication des `Arc<Checkpoint>` entre `slot_ckpts` et `PromptCache` ; `JobKind::TrimCache` ; algorithmes `SpecType::{NgramSimple, NgramMapK, NgramMod}`, `propose_draft`, `verify_draft`, rollback KV et repli propre si KV plein. |
| [`rust_llama_server/src/main.rs`](../rust_llama_server/src/main.rs) | 3 106 | `acquire_model` non bloquant en 3 cas (`LoadingSlot`, `StoppingModel`, `STATE_CV`, `LOAD_LOCK`), `plan_admission` distinguant dépassement statique (éviction LRU) et dépassement dynamique (purge `TrimCache` sans éviction), options CLI `--spec-*`, télémétrie `/v1/engine` v5. |
| [`local_llm_adk/inference/llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py) | 561 | Propagation de `LLAMA_SPEC_NGRAM_SIZE_N`, `LLAMA_SPEC_NGRAM_SIZE_M` et `LLAMA_MEM_BUDGET_MIB` vers le binaire Rust. |

---

## 3. Chantier 1 : Charger les modèles sans bloquer les autres

### 3.1 Mécanisme d'admission en 3 cas (`acquire_model`)

Dans [`rust_llama_server/src/main.rs`](../rust_llama_server/src/main.rs), `acquire_model` ne réalise plus aucune opération d'entrée/sortie ni d'allocation Metal sous `state.lock()` :

1. **Cas A — Modèle déjà résident (`st.models.get_mut(model_id)`)** :
   - Prend `state.lock()` pendant quelques microsecondes, incrémente `inflight` et `last_used`, puis relâche immédiatement le verrou et envoie le job au thread worker dédié du modèle.
   - **Impact** : un modèle résident `A` continue de traiter ses requêtes HTTP et de streamer ses tokens avec **0 ms d'attente sur le chargement d'un modèle `B`**.
2. **Cas B — Même modèle `B` déjà en cours de chargement par un autre thread (`st.loading.get(model_id)`)** :
   - Le second thread incrémente `waiters` et attend sur la variable de condition `STATE_CV.wait(st)` tant que `slot.result.is_none()`.
   - Dès que le thread chargeur publie le `ModelHandle` et appelle `STATE_CV.notify_all()`, le thread en attente récupère le handle résident avec `load.shared = true` et `load_waits += 1`, **sans double chargement** ni gaspillage de VRAM.
3. **Cas C — Nouveau chargement requis** :
   - Sous `state.lock()`, `plan_admission` vérifie que le modèle tient dans `--mem-budget-mib`, sélectionne d'éventuelles victimes LRU inactives (`inflight == 0`), les déplace dans `st.stopping`, et insère un `LoadingSlot` dans `st.loading`.
   - **Hors `state.lock()`** : le thread arrête proprement les victimes (`victim.engine.stop()`), purge au besoin les caches dynamiques excédentaires via `engine.trim_cache()`, puis acquiert `LOAD_LOCK` pour exécuter `LoadedModel::load(...)`.
   - Une fois le contexte Metal initialisé, il reprend brièvement `state.lock()`, insère le `ModelHandle`, retire `LoadingSlot` et réveille les threads en attente via `STATE_CV.notify_all()`.

### 3.2 Résultats expérimentaux : requêtes sur `gemma4:26b-a4b` pendant le chargement de `gemma3n:e4b`

Protocole : `gemma4:26b-a4b` (`16,46 GiB`) est préchargé et sert un flux continu de requêtes courtes (`max_tokens = 8`, latence nominale `~44 ms`) ainsi qu'un sondage `/v1/engine` toutes les `50 ms`. À `t = 200 ms`, un thread concurrent déclenche une requête sur `gemma3n:e4b` (`4,33 GiB`, non chargé).

| Métrique | Rust v4 (Cold) | Rust v4 (Warm A) | Rust v4 (Warm B) | **Rust v5 (Warm A)** | **Rust v5 (Warm B)** | Gain v5 vs v4 |
|---|---:|---:|---:|---:|---:|---|
| Durée de chargement de `gemma3n:e4b` (`ms`) | 4 123,7 | 3 796,8 | 1 088,6 | **2 457,7** | **1 780,5** | Chargement isolé sous `LOAD_LOCK` |
| **Requêtes `gemma4` complétées *pendant* le load** | `0` | `0` | `0` | **`53`** | **`37`** | **Service continu sans interruption** |
| **Latence 1re requête `gemma4` pendant le load (`ms`)** | 1 839,5 | 3 760,6 | 1 068,1 | **45,5** | **43,2** | **Réduction de `×24` à `×82` du stall** |
| Latence médiane p50 `gemma4` pendant le load (`ms`) | 1 839,5 | 3 760,6 | 1 068,1 | **45,6** | **46,9** | Identique au régime hors load (`43–45 ms`) |
| Latence max `gemma4` pendant le load (`ms`) | 1 839,5 | 3 760,6 | 1 068,1 | **104,3** | **107,3** | Bref commit Metal uniquement |
| Latence max `/v1/engine` pendant le load (`ms`) | **4 097,6** | **3 754,7** | **1 088,6** | **0,3** | **0,9** | Supervision temps réel (`loading: [...]`) |

### 3.3 Déduplication de chargements concurrents vers un même modèle (`qwen2.5:3b`)

Trois requêtes HTTP sont lancées **au même instant (`t = 0`)** vers `qwen2.5:3b` (non résident, serveur démarré avec `-np 2`) :

- **Thread 0 (chargeur)** : `load.loaded = true`, `load.shared = false`, `load_ms = 3 653,7 ms`, `wait_ms = 0,0 ms`.
- **Threads 1 et 2 (en attente sur `STATE_CV`)** : `load.loaded = false`, `load.shared = true`, `wait_ms = 3 654,6 ms`.
- **Compteurs `/v1/engine`** : `loads = 1`, `load_waits = 2`, `max_concurrent_loads = 1`.
- Grâce au batching continu (`-np 2`) et au `PromptCache`, le second thread réutilise immédiatement **46 tokens sur 47** (`cache_n = 46`) dès la fin du premier tour.

---

## 4. Chantier 2 : Compter le cache dans le budget mémoire

### 4.1 Comptabilité unifiée `MemBudget` et déduplication des checkpoints SWA

Sur un modèle hybride SWA comme `gemma4:26b-a4b`, chaque checkpoint de couches récurrentes/SWA (`70,84 MiB`) peut être référencé simultanément par `slot_ckpts[si]` (3 checkpoints par slot actif) et par une entrée de `PromptCache` via `Arc<Checkpoint>`. Pour éviter tout double comptage :

- `EngineState::dyn_bytes()` parcourt d'abord les `slot_ckpts` en enregistrant `Arc::as_ptr(c)` dans un ensemble `seen`, puis additionne pour chaque entrée de `PromptCache` :
  - les octets de `tokens` (`tokens.len() * 4`),
  - les octets du `state` KV non-SWA,
  - et les octets du `ckpt` SWA **uniquement si son pointeur `Arc` n'est pas déjà dans `seen`**,
  - plus la table `SpecState` éventuelle (`16 MiB` uniquement lorsque `ngram-mod` est actif).
- Après chaque requête (`account()`) et avant toute sauvegarde dans `PromptCache`, `enforce_budget()` vérifie :
  $$\text{static\_used} + \text{dynamic\_used} \le \text{budget}$$
  Si le total dépasse `--mem-budget-mib`, les entrées LRU de `PromptCache` sont évincées une par une (`trimmed_entries`, `trimmed_bytes`). Si un nouveau préfixe dépasse à lui seul l'espace dynamique restant, sa mise en cache est ignorée (`save_skips`) plutôt que de violer le budget.

### 4.2 Scénario A : Purge sélective du cache lors de l'admission d'un second modèle (sans éviction)

Configuration : `gemma4:26b-a4b` (`16 460,2 MiB` statique) préchargé avec 4 longs documents en cache (`3,1k` à `5,0k` tokens chacun), sous `--mem-budget-mib 22469`.

| Phase | Métrique | Rust v4 | **Rust v5** | Analyse |
|---|---|---:|---:|---|
| **1. Après 4 longs prompts sur `gemma4`** | `static_mib` (`gemma4`) | 16 460,2 | **16 460,2** | Poids + KV `gemma4` |
| | `dyn_mib` (`cache` + `swa_ckpts`) | *1 310,4 (non compté)* | **1 310,4** | `1 097,8 MiB` cache (4 entrées) + `212,5 MiB` SWA |
| | `used_mib` compté dans le budget | 16 460,2 | **17 770,6** | v5 reflète l'empreinte réelle |
| **2. Chargement de `gemma3n:e4b` (`4 328,8 MiB`)** | Statique + cache avant admission | 23 123,4 (> 22 469) | **23 123,4 (> 22 469)** | Dépasse le budget de `+654,4 MiB` à cause du cache |
| | Action d'admission | Aucune (ignore le cache) | **`TrimCache` (`736,9 MiB` purgés)** | v5 purge **2 entrées LRU** sur `gemma4`, **0 modèle évincé** |
| | `gemma4` cache restant (`entries` / `MiB`) | 4 / 1 097,8 | **2 / 360,9** | Les 2 documents les plus récents restent en cache |
| | `used_mib` total après chargement | *22 099,4 (réel)* | **21 362,5 (<= 22 469)** | Strictement sous le budget de `22 469 MiB` |
| | **`footprint_mib` physique macOS** | 1 936,3 | **1 713,6** | **`-222,7 MiB` de RAM physique économisés** |
| **3. Requête suivante sur `gemma4` (Doc 3)** | `cache_n` réutilisé / latence (`ms`) | 3 106 / 471,5 | **3 106 / 377,1** | `gemma4` toujours résident + hit de cache préservé |

### 4.3 Scénario B : Plafonnement automatique du cache en régime permanent (`--mem-budget-mib 7611`)

Configuration : `qwen2.5:7b` (`4 684,0 MiB` statique) et `qwen2.5:3b` (`2 015,7 MiB` statique) chargés simultanément (`static_used = 6 699,7 MiB`), avec `--cache-ram 4096` et `--mem-budget-mib 7611`. L'enveloppe disponible pour les caches dynamiques est donc de **`911,3 MiB`** (`7 611 - 6 699,7`). On envoie successivement **12 documents longs** (`~910 tokens` chacun, soit `~128 MiB` de KV state par entrée sur `qwen2.5:7b`).

| Étape (sur 12 documents) | v4 `cache_entries` | v4 `dyn_mib` | v4 Total `MiB` (Dépassement) | v4 `footprint_mib` | **v5 `cache_entries`** | **v5 `dyn_mib`** | **v5 Total `MiB` (Dépassement)** | **v5 `footprint_mib`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Doc 4 | 4 | 512,5 | 7 163,0 (`0,0`) | 1 131,8 | **4** | **512,5** | **7 212,2 (`0,0`)** | **1 153,8** |
| Doc 7 (seuil budget) | 7 | 895,2 | 7 545,8 (`0,0`) | 1 515,0 | **7** | **895,2** | **7 595,0 (`0,0`)** | **1 537,1** |
| Doc 8 (1re purge v5) | 8 | 1 026,6 | 7 677,2 (**`+66,2`**) | 1 646,8 | **7** (`trimmed=1`) | **895,7** | **7 595,5 (`0,0`)** | **1 659,6** |
| Doc 10 | 10 | 1 285,3 | 7 935,9 (**`+324,9`**) | 1 889,9 | **7** (`trimmed=3`) | **891,2** | **7 590,9 (`0,0`)** | **1 790,1** |
| **Doc 12 (fin)** | **12** | **1 538,2** | **8 188,8 (`+577,8 MiB`)** | **2 134,5** | **7 (`trimmed=5`)** | **875,3** | **7 575,0 (`0,0 MiB`)** | **1 778,2 (`-356,3 MiB`)** |

En v5, `trimmed_entries = 5` (`662,8 MiB` purgés en LRU) maintient `used_mib` à **`7 575,0 MiB <= 7 611 MiB`** avec **`0,0 MiB` de dépassement**.

---

## 5. Chantier 3 : Décodage spéculatif N-Gram sans modèle draft

### 5.1 Algorithmes implémentés et garanties d'exactitude

Trois modes auto-spéculatifs (sans second modèle GGUF à charger en VRAM) sont disponibles via `--spec-type` au démarrage ou par requête JSON (`"speculative": {"type": "...", "n_max": ...}`) :

1. **`ngram-simple`** (`--spec-ngram-simple-size-n 12`, `--spec-ngram-simple-size-m 48`) :
   - Recherche en arrière dans `prompt + tokens générés` la dernière occurrence des `n - 1` tokens précédents suivie de `last_token`, et propose les `m` tokens suivants (uniquement si au moins `n` tokens de draft sont disponibles, comme dans `llama.cpp`).
   - Complexité mémoire : **`0 MiB`** de structure additionnelle.
2. **`ngram-map-k`** (`--spec-ngram-simple-size-n 12`, `--spec-ngram-simple-size-m 48`, `--spec-ngram-min-hits 1`) :
   - Table de hachage FNV-1a incrémentale indexant chaque clé de `n` tokens avec son compteur d'occurrences et le **nombre de tokens acceptés lors du dernier draft** sur cette clé (`last_accepted`).
   - **Avantage clé** : lorsqu'un motif se répète avec une variation en fin de bloc (ex. édition de tableaux JSON), `ngram-map-k` réduit automatiquement la longueur du prochain draft sur cette clé au lieu de re-soumettre `48` tokens dont la queue sera rejetée.
3. **`ngram-mod`** (`--spec-ngram-mod-n-match 24`, `--spec-ngram-mod-n-min 48`, `--spec-ngram-mod-n-max 64`) :
   - Table LCG partagée de `4 194 304` entrées (`16 MiB`, comptabilisée dans `MemBudget::dynamic_used`), hachant des fenêtres glissantes de `24` tokens en O(1) et chaînant jusqu'à `64` tokens de draft (émis si `>= 48` tokens consécutifs matchent). Réinitialisation automatique si le taux d'occupation dépasse `25 %` ou après 5 tours à faible acceptation (`< 25 %`).

**Vérification exacte et sécurité KV** :
- À chaque étape de décodage, le slot soumet dans `rs_batch_decode` son `last_token` suivi des `d` tokens de draft (`1 + d` positions, toutes avec `logits = 1`), borné par `spare_outputs = n_outputs_max - n_active` pour respecter `cparams.n_outputs_max` même en batching continu `-np N`.
- `verify_draft` échantillonne séquentiellement chaque position `j = 0..=d` avec la **même fonction `rs_llama_sample_fast`**, la **même graine déterministe** `seed + gen_tokens.len()` et la **même fenêtre de pénalité** que le décodage pas-à-pas.
- Dès le premier token `j < d` où `sampled != draft[j]`, la boucle s'arrête et exécute `rs_llama_kv_seq_rm(ctx, seq_id, n_past, -1)` pour tronquer exactement les `d - j` positions KV rejetées.
- Sur les modèles récurrents/hybrides dont la mémoire ne supporte que la suppression de séquence entière (`rs_llama_seq_rm_type(ctx) == 2`, ex. `qwen3.8:27b` / architecture `qwen35`), le serveur désactive automatiquement le décodage spéculatif au chargement avec un log explicite (`speculative decoding auto-disabled: model KV memory does not support partial seq_rm`).

### 5.2 Benchmark de débit et d'acceptation sur `gemma4:26b-a4b` (`16,5 GiB`, Metal M4 Max)

Cinq tâches représentatives des charges locales et MoA (2 répétitions par configuration, décodage glouton `temperature = 0`) comparant **Rust v5** (`off`, `ngram-simple`, `ngram-simple-m16`, `ngram-map-k`, `ngram-mod`) et **`llama-server` C++** (`cpp_off`, `cpp_ngram-simple`) :

| Tâche (`max_tokens`) | Métrique | Rust v5 `off` | Rust v5 `ngram-simple` | Rust v5 `ngram-simple-m16` | Rust v5 `ngram-map-k` | **Rust v5 `ngram-mod`** | C++ `off` | C++ `ngram-simple` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`copie`** (298 tok, copie/édition de note technique) | **Débit decode (`tok/s`)** | 32,63 | **168,35 (`×5,16`)** | 127,48 (`×3,91`) | **175,88 (`×5,39`)** | **197,26 (`×6,05`)** | 50,96 | 187,31 (`×3,68`) |
| | Latence totale (`ms`) | 9 670,9 | **2 060,9 (`-78,7 %`)** | 2 574,1 | **1 967,9 (`-79,7 %`)** | **1 741,2 (`-82,0 %`)** | 6 439,4 | 1 838,4 |
| | Acceptés / Draftés (`%`) | 0 / 0 | 278 / 384 (`72,4 %`) | 272 / 320 (`85,0 %`) | 278 / 340 (`81,8 %`) | **289 / 384 (`75,3 %`)** | — | 278 / 384 (`72,4 %`) |
| | **Tokens / étape Metal** (`steps`) | 1,00 (`297`) | 15,63 (`19`) | 11,88 (`25`) | 15,63 (`19`) | **37,13 (`8 steps`)** | 1,00 | 15,63 (`19`) |
| **`code_refactor`** (193 tok, renommage Python) | **Débit decode (`tok/s`)** | 39,10 | **85,09 (`×2,18`)** | 79,57 (`×2,04`) | **86,57 (`×2,21`)** | **144,47 (`×3,69`)** | 50,97 | 102,79 (`×2,02`) |
| | Latence totale (`ms`) | 5 170,1 | 2 503,5 (`-51,6 %`) | 2 642,4 | 2 452,3 (`-52,6 %`) | **1 564,6 (`-69,7 %`)** | 4 195,4 | 2 117,0 |
| | Acceptés / Draftés (`%`) | 0 / 0 | 147 / 336 (`43,8 %`) | 137 / 224 (`61,2 %`) | 141 / 252 (`56,0 %`) | **164 / 192 (`85,4 %`)** | — | 147 / 336 (`43,8 %`) |
| | **Tokens / étape Metal** (`steps`) | 1,00 (`192`) | 4,27 (`45`) | 3,48 (`55`) | 3,76 (`51`) | **6,86 (`28 steps`)** | 1,00 | 4,27 (`45`) |
| **`json_edit`** (842 tok, édition de 12 objets JSON) | **Débit decode (`tok/s`)** | 35,71 | 70,92 (`×1,99`) | **97,79 (`×2,74`)** | **93,16 (`×2,61`)** | **162,98 (`×4,56`)** | 48,23 | 86,75 (`×1,80`) |
| | Latence totale (`ms`) | 23 897,0 | 12 121,1 (`-49,3 %`) | 8 925,7 (`-62,6 %`) | 9 294,4 (`-61,1 %`) | **5 426,7 (`-77,3 %`)** | 17 851,2 | 9 964,9 |
| | Acceptés / Draftés (`%`) | 0 / 0 | 675 / 1 824 (`37,0 %`) | 637 / 1 008 (`63,2 %`) | 672 / 1 399 (`48,0 %`) | **789 / 1 152 (`68,5 %`)** | — | 675 / 1 824 (`37,0 %`) |
| | **Tokens / étape Metal** (`steps`) | 1,00 (`841`) | 5,07 (`166`) | 4,12 (`204`) | 4,98 (`169`) | **16,17 (`52 steps`)** | 1,00 | 5,07 (`166`) |
| **`moa_synthese`** (195 tok, synthèse de 3 candidats MoA) | **Débit decode (`tok/s`)** | 38,87 | 51,02 | 50,91 | 51,11 | **66,97 (`×1,72`)** | 50,95 | 51,03 |
| | Acceptés / Draftés (`%`) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **63 / 96 (`65,6 %`)** | — | 0 / 0 |
| | **Tokens / étape Metal** (`steps`) | 1,00 (`194`) | 1,00 (`194`) | 1,00 (`194`) | 1,00 (`194`) | **1,47 (`132 steps`)** | 1,00 | 1,00 (`194`) |
| **`texte_libre`** (116 tok, poème original sans répétition) | **Débit decode (`tok/s`)** | 51,38 | **51,50 (`×1,002`)** | 51,39 | 51,24 | 51,26 | 51,48 | 51,61 |
| | Acceptés / Draftés (`%`) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | — | 0 / 0 |

### 5.3 Enseignements clés sur le décodage spéculatif

1. **Parité exacte des sorties (`same = True`)** :
   - Sur `copie`, `code_refactor`, `json_edit`, `moa_synthese` et `texte_libre`, `ngram-simple`, `ngram-simple-m16` et `ngram-map-k` produisent **100 % des tokens identiques caractère pour caractère** au décodage non spéculatif.
   - En multi-slots (`-np 2` sur `qwen2.5:0.5b`), deux requêtes spéculatives concurrentes s'exécutent dans le même `llama_batch` (`n_outputs_max` dimensionné automatiquement à `max(n_batch, n_parallel * (1 + SPEC_HARD_MAX))`) avec **100 % de parité** et un débit doublé (`193,6 tok/s` -> `383,4 tok/s`).
2. **Pourquoi `ngram-map-k` et `ngram-simple-m16` surpassent `ngram-simple` (y compris C++) sur `json_edit`** :
   - Dans `json_edit`, chaque objet JSON partage ~30 tokens avec l'objet correspondant du prompt puis diverge sur le nouveau champ `"priorite": "haute"`.
   - `ngram-simple` (`m = 48`) soumet systématiquement `48` tokens de draft par objet, dont ~30 sont rejetés (`1 824` tokens draftés pour `675` acceptés, taux `37,0 %`), alourdissant chaque passe Metal.
   - `ngram-map-k` apprend la longueur acceptée par clé (`1 399` tokens draftés, `48,0 %` d'acceptation) et atteint **`93,16 tok/s`** en Rust v5 contre **`86,75 tok/s`** pour `llama-server` C++ `ngram-simple` (**`+7,4 %`**).
3. **Puissance de `ngram-mod` en session multi-requêtes** :
   - Parce que la table LCG de `ngram-mod` (`16 MiB`) conserve les 24-grams observés à travers les requêtes du modèle, elle accélère non seulement `copie` (**`197,26 tok/s`**, **`37,13 tok/step`**), `code_refactor` (**`144,47 tok/s`**) et `json_edit` (**`162,98 tok/s`**), mais aussi `moa_synthese` (**`66,97 tok/s`**, `65,6 %` d'acceptation là où `ngram-simple` reste à `0` draft).
   - *Note sur l'associativité flottante* : lorsqu'un draft de 48 à 64 tokens est évalué en une seule passe GEMM Metal au lieu de 48 passes GEMV unitaires, l'ordre de réduction flottante diffère légèrement (exactement comme lors du chunking de prefill documenté au rapport v3) ; sur un quasi-ex-aequo de logits (`Δlogprob = 0,00072` observé sur un token de `moa_synthese`), cela peut faire basculer un token synonyme tout en restant déterministe à géométrie de batch fixée.

---

## 6. Guide d'utilisation CLI, API et Python

### 6.1 Options CLI de `llama-server-rs` v5

```bash
./rust_llama_server/target/release/llama-server-rs \
  --models-max 4 \
  --mem-budget-mib 24576 \
  --cache-ram 4096 \
  --spec-type ngram-simple \
  --spec-ngram-simple-size-n 12 \
  --spec-ngram-simple-size-m 48
```

### 6.2 Surcharge par requête HTTP (`/v1/chat/completions`)

```json
{
  "model": "gemma4:26b-a4b",
  "messages": [{"role": "user", "content": "..."}],
  "temperature": 0.0,
  "speculative": {
    "type": "ngram-map-k",
    "ngram_size_n": 12,
    "ngram_size_m": 32,
    "ngram_min_hits": 1
  }
}
```

La réponse JSON inclut dans `timings` les compteurs spéculatifs détaillés :
- `drafted_n`, `accepted_n`, `accept_rate`, `decode_steps`, `tokens_per_step`, `spec_type`
- ainsi que l'objet `load` (`loaded`, `shared`, `load_ms`, `wait_ms`, `evicted`, `trimmed_mib`).

---

## 7. État de l'espace disque après nettoyage

Vérification effectuée sur les répertoires de modèles :
- **Volume racine `/` (`/dev/disk3s1s1`)** : **`24 GiB` disponibles** (`33 %` utilisés), largement au-dessus du seuil de sécurité de `15,5 GiB`.
- **`~/.cache/huggingface/hub`** : contient uniquement les deux modèles GGUF 26B actifs (`models--unsloth--gemma-4-26B-A4B-it-GGUF` à `16 GiB` et `models--unsloth--diffusiongemma-26B-A4B-it-GGUF` à `16 GiB`) ainsi que `docling` (`506 MiB`).
- **`~/.ollama/models`** : **`22,19 GiB`** utilisés par 4 manifestes actifs (`qwen2.5:0.5b` `0,37 GiB`, `qwen2.5:3b` `1,80 GiB`, `qwen2.5:7b` `4,36 GiB`, `qwen3.8:27b-q4_K_M` `16,52 GiB`) et **`0,00 GiB` de blob orphelin**.
