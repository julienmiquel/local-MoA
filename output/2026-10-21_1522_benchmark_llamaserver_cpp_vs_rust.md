# Benchmark & Architecture : Réimplémentation `llamaserver.rust` (`llama-server-rs`) vs `llamaserver.cpp`

**Date**: 2026-10-21 15:22

## 1. Synthèse Exécutive

Ce rapport présente la conception, l'implémentation et l'évaluation comparative de **`llamaserver.rust`** ([`rust_llama_server/src/main.rs`](../rust_llama_server/src/main.rs) + [`rust_llama_server/src/c_shim.c`](../rust_llama_server/src/c_shim.c), binaire compilé [`llama-server-rs`](../rust_llama_server/target/release/llama-server-rs)), une réimplémentation en Rust de `llama-server` spécialement optimisée pour les modèles locaux (`gemma4:26b-a4b`, `gemma3n:e4b`, `qwen2.5:0.5b/3b/7b`, `qwen3.8:27b-q4_K_M`) et les architectures MoA U-Space / ToolForge du dépôt ([`llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py)).

Les données brutes du benchmark sont archivées dans [`2026-10-21_1522_benchmark_llamaserver_cpp_vs_rust.json`](../output/2026-10-21_1522_benchmark_llamaserver_cpp_vs_rust.json).

### Bilan des Gains Mesurés (`llamaserver.rust` vs `llamaserver.cpp`)

| Charge & Métrique | `llamaserver.cpp` (Baseline C++) | `llamaserver.rust` (`llama-server-rs`) | Gain / Accélération |
| :--- | :---: | :---: | :---: |
| **W1 — Formatage de template (`/apply-template`)** | `0.831 ms` | **`0.226 ms`** | **3.68x plus rapide (`-72.8 %`)** |
| **W1 — Tokenisation BPE (`/tokenize`)** | `0.467 ms` | **`0.287 ms`** | **1.63x plus rapide (`-38.5 %`)** |
| **W3 — Décodage `gemma4:26b-a4b` (160 tok, sans logprobs)** | `3 512.0 ms` (`49.0 tok/s`) | **`3 255.5 ms` (`49.5 tok/s`)** | **`-256.5 ms` (`-7.3 %`)** |
| **W3 — Extraction U-Space (`logprobs=True, top=5`, vocab 262 144)** | `3 868.6 ms` (`48.0 tok/s`, `+10.15 %` overhead) | **`3 538.3 ms` (`48.8 tok/s`, `+8.69 %` overhead)** | **`-330.3 ms` (`-8.5 %`)** |
| **W5 — `C2_PREFIX_CONTINUATION` Stage-2 (`cache_n` réutilisé)** | `59 / 412` tokens (`14.3 %`) | **`362 / 416` tokens (`87.0 %`)** | **6.14x plus de tokens cachés** |
| **W5 — `C2_PREFIX_CONTINUATION` Stage-2 (`prompt_n` réévalué)** | `353` tokens | **`54` tokens** | **6.54x moins de tokens décodés** |
| **W5 — `C2_PREFIX_CONTINUATION` Stage-2 TTFT (`prompt_ms`)** | `675.53 ms` | **`170.99 ms`** | **3.95x plus rapide (`-74.7 %`)** |
| **W5 — `C2_PREFIX_CONTINUATION` Latence totale Stage-2** | `3 098.2 ms` | **`2 590.7 ms`** | **`-507.5 ms` (`-16.4 %`)** |
| **W6 — Commutation Multi-Agents (Ancre E2 $\leftrightarrow$ ToolForge, TTFT warm)** | `192.38 ms` (`32.8 tok` évalués) | **`115.08 ms` (`20.5 tok` évalués)** | **1.67x plus rapide (`-40.2 %`)** |
| **W6 — Commutation Multi-Agents (Latence totale 6 tours)** | `7 086.1 ms` | **`6 598.8 ms`** | **`-487.3 ms` (`-6.9 %`)** |
| **W4 — `gemma3n:e4b` SWA Prefix Cache (`warm_cache_n` / TTFT)** | `1` token caché / `215.56 ms` | **`59` tokens cachés (`100 %`) / `83.17 ms`** | **2.59x plus rapide (`-61.4 %`)** |
| **W2 — `gemma3n:e4b` Cold Prefill (`cold_prompt_ms`)** | `245.90 ms` | **`169.45 ms`** | **1.45x plus rapide (`-31.1 %`)** |
| **W2 — `qwen2.5:0.5b` Cold Prefill & Débit de génération** | `33.08 ms` / `245.41 tok/s` | **`19.81 ms` / `252.63 tok/s`** | **1.67x prefill (`-40.1 %`), `+2.9 %` tok/s** |

---

## 2. Architecture Comparée : `llamaserver.cpp` vs `llamaserver.rust`

```mermaid
flowchart TB
    subgraph Client["ADK Local LLM Client (llama_server_manager.py)"]
        REQ["POST /v1/chat/completions\n(messages, cache_prompt=true, logprobs=true, top_logprobs=5)"]
    end

    subgraph CPP["Architecture A : llamaserver.cpp (Dual-Process C++ Baseline)"]
        direction TB
        CPP_R["Processus Parent : Router C++ (:8088)\ncpp-httplib + Double parsing JSON"]
        CPP_P["Proxy TCP Loopback Secondaire\n(127.0.0.1:8088 -> 127.0.0.1:51076)"]
        CPP_W["Processus Enfant : Worker C++ (:51076)\nInterpréteur Minja/Jinja (0.83 ms)"]
        CPP_KV["Cache KV Mono-Séquence (swa_full=false)\n. Perte du préfixe A1 en C2 (cache_n=59/412, TTFT=675.5 ms)\n. Éviction SWA sur gemma3n:e4b (cache_n=1, TTFT=215.6 ms)"]
        CPP_LP["Sampler C++ (get_token_probabilities)\n2x std::vector<llama_token_data> (262 144 structs = 15.7 Mo/token)"]
        CPP_R --> CPP_P --> CPP_W --> CPP_KV --> CPP_LP
    end

    subgraph RUST["Architecture B : llamaserver.rust (llama-server-rs Optimisé)"]
        direction TB
        RS_HTTP["Processus Unique Rust (:8088, 0 Proxy Hop)\nParser JSON RFC-8259 zéro-copie + Templates Natifs (0.22 ms, 3.68x)"]
        RS_ALIGN["Aligneur de Préfixe C2 Gemma-4 (<|channel>thought\\n<channel|>)\nPréserve 100 % des positions KV du brouillon Stage-1 (cache_n=362/416)"]
        RS_KV["Routeur KV Multi-Séquences Best-LCP (N_SEQ_SLOTS=2, swa_full=true)\n. Slot 0 : Agent B (ToolForge / Juge) — TTFT warm = 105.5 ms\n. Slot 1 : Agent A (Ancre E2 / C2) — TTFT C2 = 171.0 ms (3.95x)\n. gemma3n:e4b SWA complet — cache_n = 59/59, TTFT = 83.2 ms (2.59x)"]
        RS_SIMD["Kernel C11/FFI rs_llama_sample_fast (-O3 -mcpu=native)\nTop-K + Log-Sum-Exp en 1 passe registre (0 octet alloué sur le tas)"]
        RS_METAL["Backend Apple Silicon Metal (libllama.dylib + libggml-metal.dylib)\nQoS USER_INTERACTIVE (P-Cores) + Flash Attention + KV q8_0"]
        RS_HTTP --> RS_ALIGN --> RS_KV --> RS_SIMD --> RS_METAL
    end

    REQ -->|"LLAMA_SERVER_ENGINE=cpp"| CPP_R
    REQ -->|"LLAMA_SERVER_ENGINE=rust"| RS_HTTP
```

![Diagramme Technique Mermaid](../output/2026-10-21_1522_benchmark_llamaserver_cpp_vs_rust_arch_mermaid.png)

![Infographie Executive 16:9](../output/2026-10-21_1522_benchmark_llamaserver_cpp_vs_rust_arch_infographic.jpg)

---

## 3. Les 5 Optimisations Systèmes de `llamaserver.rust`

### 3.1. Élimination du Proxy TCP Loopback Bi-Processus (`0 Proxy Hop`)
En mode `--models-dir`, `llamaserver.cpp` lance deux processus distincts : un processus routeur parent sur `:8088` et un processus worker enfant sur un port éphémère (`:51076`). Chaque requête HTTP et chaque chunk SSE traverse deux sockets TCP loopback et subit une double désérialisation JSON via `cpp-httplib`.
`llamaserver.rust` ([`rust_llama_server/src/main.rs`](../rust_llama_server/src/main.rs)) exécute un **processus unique** lié directement à `libllama.dylib` et `libggml-metal.dylib`, avec `TCP_NODELAY = true`, un parseur JSON RFC-8259 sans dépendance externe et un formateur de templates compilé nativement en Rust pour chaque famille du dépôt (`Gemma4`, `Gemma3`, `Qwen3`, `Qwen25`). La latence de `/apply-template` chute de `0.831 ms` à **`0.226 ms` (3.68x)**.

### 3.2. Alignement de Préfixe `C2_PREFIX_CONTINUATION` sur `gemma4:26b-a4b` (`3.95x` sur le TTFT Stage-2)
Lors d'une continuation sans couture `C2_PREFIX_CONTINUATION` ([`uspace_combinatorial_hybrid_moa.py`](../local_llm_adk/architectures/uspace_combinatorial_hybrid_moa.py)), le Stage-1 génère le préfixe assistant `A1` immédiatement après la séquence `<|turn>model\n<|channel>thought\n<channel|>` (`tokens [100, 45518, 107, 101]`).
Or, dans `llamaserver.cpp`, le template Jinja de Gemma-4 supprime `<|channel>thought\n<channel|>` sur les messages `assistant` historiques lors du Stage-2 : tous les tokens de `A1` sont alors décalés de 4 positions par rapport au cache KV du Stage-1, forçant `llamaserver.cpp` à invalider `A1` (`cache_n = 59` seulement) et à réévaluer `353` tokens (`675.53 ms`).
Dans `llamaserver.rust`, l'aligneur de préfixe détecte que le slot KV contient `<|channel>thought\n<channel|>` à la frontière du tour `model` et préserve ces 4 tokens d'alignement : **`362 / 416` tokens (`87.0 %` du prompt, incluant l'intégralité du brouillon `A1`) sont réutilisés directement depuis la mémoire Metal**, réduisant les tokens réévalués de `353` à **`54`** et le TTFT Stage-2 de `675.53 ms` à **`170.99 ms` (3.95x)**.

### 3.3. Cache KV SWA Pleine Fenêtre (`swa_full = true`) pour `gemma3n:e4b` et `gemma4:26b-a4b`
Par défaut, `llamaserver.cpp` initialise les couches d'attention à fenêtre glissante (*Sliding Window Attention*, `iswa`) avec `swa_full = false`, limitant `kv_swa` à `n_swa` cellules. Dès qu'une génération dépasse la fenêtre SWA, `pos_min > 0` empêche `llama_memory_seq_rm` de revenir au préfixe système : sur `gemma3n:e4b` (`W4`), `llamaserver.cpp` tombe à `warm_cache_n = 1` et recalcule tout le prompt (`215.56 ms`).
`llamaserver.rust` active `cparams.swa_full = true` dans [`rust_llama_server/src/c_shim.c`](../rust_llama_server/src/c_shim.c), alignant `size_swa = size_base = 8192` en `q8_0`. La troncature `llama_memory_seq_rm(mem, seq_id, lcp_len, -1)` s'exécute en **$O(1)$ zéro-copie** : sur `gemma3n:e4b`, `warm_cache_n` passe de `1` à **`59` (`100 %` du prompt système)** et le TTFT warm chute de `215.56 ms` à **`83.17 ms` (2.59x)**.

### 3.4. Routeur KV Multi-Séquences Best-LCP (`N_SEQ_SLOTS = 2`)
Dans les architectures hybrides (`USpaceToolForgeHybridMoA`), le moteur alterne entre le prompt système de l'ancre E2 (`AgentA_E2`) et celui du synthétiseur d'outils `ToolForge` ou du juge (`AgentB_ToolForge`).
`llamaserver.rust` maintient **2 slots de séquences indépendants (`seq_id = 0` et `seq_id = 1`)** partageant le même pool KV unifié Metal (`kv_unified = true`). Chaque requête sélectionne automatiquement le slot maximisant le *Longest Common Prefix* (`lcp_length`), avec repli LRU si `LCP < 8`. En charge alternée (`W6`), `AgentA_E2` reste épinglé sur `seq_slot = 1` et `AgentB_ToolForge` sur `seq_slot = 0` directement sur le GPU, abaissant le TTFT warm moyen de `192.38 ms` à **`115.08 ms` (1.67x)**.

### 3.5. Kernel C11/SIMD Zéro-Allocation `rs_llama_sample_fast` pour les Logprobs U-Space (Vocabulaire 262 144)
Dans `llamaserver.cpp` (`common/sampling.cpp` et `tools/server/server-common.cpp`), chaque token généré avec `logprobs=True, top_logprobs=5` sur `gemma4:26b-a4b` ($V = 262\,144$) alloue et écrit deux vecteurs `std::vector<llama_token_data>` de 262 144 structures (`15.7 Mo` de trafic mémoire par token).
Dans [`rust_llama_server/src/c_shim.c`](../rust_llama_server/src/c_shim.c), `rs_llama_sample_fast` lit le buffer `logits` en place depuis le cache L2/SLC et extrait les top-$K$ candidats ainsi que la normalisation `log_z = max_l + ln(sum(exp(l - max_l)))` sur la pile (**0 octet alloué sur le tas**), gagnant **`330.3 ms` (`-8.5 %`)** sur une génération U-Space de 160 tokens.

---

## 4. Intégration Transparente dans l'ADK (`llama_server_manager.py`)

Le gestionnaire [`local_llm_adk/inference/llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py) expose désormais le sélecteur `get_llama_server_bin()` contrôlé par la variable d'environnement `LLAMA_SERVER_ENGINE` :
- `LLAMA_SERVER_ENGINE=rust` : utilise [`rust_llama_server/target/release/llama-server-rs`](../rust_llama_server/target/release/llama-server-rs)
- `LLAMA_SERVER_ENGINE=cpp` : utilise `llama.cpp/build/bin/llama-server`

Toutes les fonctionnalités utilisées par le harnais et les architectures MoA sont intégralement supportées :
- Endpoints `GET /health`, `GET /v1/models`, `POST /apply-template`, `POST /tokenize`, `POST /v1/chat/completions` (modes JSON synchrone et streaming SSE `text/event-stream`).
- Résolution automatique de tous les alias de `MODEL_ID_MAP` (`gemma4:26b-a4b`, `gemma3n:e4b`, `qwen2.5:0.5b`, `qwen2.5:3b`, `qwen2.5:7b`, `qwen3.8:27b-q4_K_M`).
- Extraction des `logprobs` (`top_logprobs` / `n_probs`) compatible à 100 % avec [`uspace_signals.py`](../local_llm_adk/inference/uspace_signals.py), nettoyage automatique des balises `<think>` / `<|channel>thought` et télémétrie complète (`timings.cache_n`, `timings.prompt_n`, `timings.prompt_ms`, `timings.predicted_per_second`, `rust_engine.seq_slot_used`).
