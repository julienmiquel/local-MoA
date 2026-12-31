# Réimplémentation 100 % Rust de llama-server-rs (zéro dépendance llama.cpp / ggml)
**Date**: 2026-12-26 14:52

Données brutes structurées : [2026-12-26_1452_reimplementation_pure_rust_llama_server.json](../output/2026-12-26_1452_reimplementation_pure_rust_llama_server.json).

## Synthèse (1 page)

Le serveur [rust_llama_server](../rust_llama_server/Cargo.toml) (`llama-server-rs` v2.0.0) a été migré en place vers un moteur d'inférence **100 % Rust** utilisant uniquement des crates `crates.io` (`libc`, `memmap2`, `half`, `rayon`, `metal`, `objc`) et des shaders Metal MSL compilés à l'exécution. L'ancien pont C (`src/c_shim.c`) et toute liaison vers `libllama` ou `libggml` ont été supprimés.

| Critère d'audit | Résultat mesuré |
|---|---|
| Fichiers `.c` / `.cpp` / `.h` dans `rust_llama_server/` | `0` |
| Bibliothèques `libllama` / `libggml` liées (`otool -L`) | `0` (frameworks système macOS uniquement) |
| Symboles externes `llama_*` / `ggml_*` (`nm -u`) | `0` |
| Taille du binaire release (`target/release/llama-server-rs`) | `1.9M` |
| Code backend pure Rust + shaders MSL (`src/backend/*.rs`) | `7 070` lignes (+ `34` lignes `Cargo.toml` / `build.rs`) |
| Suite `cargo test --release` | `15 passed; 0 failed` (2,90 s) |
| Parité golden logits vs `llama-debug` (4 GGUF locaux) | Écart max `0,00003` à `0,00344` sur `first3`/`last3` |
| Test live HTTP/SSE sur port `8095` (4 modèles locaux) | `/health`, `/v1/models`, `/viz`, `/viz/doc`, `/tokenize`, `/detokenize`, `/apply-template`, `/v1/chat/completions` (cold, warm KV cache, SSE, `logprobs`, `trace`, U-Space v8) opérationnels |

### Ce qui n'est pas prouvé / Limites

1. **Modèle `gemma-4-26B-A4B` MoE absent du disque local** : la branche MoE (`n_expert=128`, routage top-k, capture de routage `rs_llama_moe_*`, `k_eq_v`, LoRA 3D) a été vérifiée sur un fichier GGUF v3 synthétique (`n_expert=8`, `top_k=2`) via le chemin CPU Rayon, et n'a pas encore été mesurée sur les poids réels 26B-A4B.
2. **Exécution CPU Rayon pour les chemins avancés** : lorsqu'une requête active un modèle MoE, un adaptateur LoRA, un Control Vector ou la capture d'activations (`l_out-l`), `PureContext::decode` bascule automatiquement sur le chemin CPU Rayon ; la voie rapide Metal GPU couvre les modèles denses (`llama`, `qwen2`, `gemma4` Dense + PLE + SWA + Shared KV).
3. **Débits Metal non encore optimisés en `simdgroup_matrix`** : les shaders actuels ([metal_kernels.rs](../rust_llama_server/src/backend/metal_kernels.rs)) utilisent un GEMV/GEMM SIMD-group tuilé sur 4 tokens ; sur Apple M1 Max (64 Go), les débits de décodage mesurés vont de `5,1` à `26,3` tok/s selon le modèle (`1,5B` à `7B` / `Gemma-4 E4B`), inférieurs à ceux des noyaux `ggml-metal` optimisés.
4. **Détails cosmétiques / de gabarit hérités** :
   - `/health` renvoie encore la chaîne de version HTTP historique `"1.8.0-v10"` issue de [main.rs](../rust_llama_server/src/main.rs), alors que [Cargo.toml](../rust_llama_server/Cargo.toml) indique `2.0.0`.
   - Pour `Llama-3.2-3B-Instruct-Q4_K_M`, le gabarit de chat `Generic` hérité dans `main.rs` utilise ChatML (`<|im_end|>`), que le modèle n'arrête pas toujours comme token EOG en SSE (`"Hello, how are you today? <|im_end|"`).
   - Sur `/detokenize`, `Llama-3.2-3B` et `Gemma-4 E4B` restituent le texte du token BOS en tête (`<|begin_of_text|>`, `<bos>`) ; la chaîne après BOS correspond octet pour octet à `"Bonjour l'équipe! 12345 🚀"`.
5. **Requête LoRA réelle non testée en HTTP live** : le chargeur LoRA GGUF ([lora.rs](../rust_llama_server/src/backend/lora.rs)) et le test `CvecState` sont couverts par tests unitaires, mais aucun fichier `.gguf` LoRA réel n'a été chargé via HTTP pendant le test live port `8095`.

---

## 1. Architecture pure Rust (`src/backend/`)

```text
  HTTP / SSE (main.rs, engine.rs, uspace.rs, adapters.rs, trace.rs)
                                |
                                v
                 src/backend/mod.rs (API Rust sûre, 0 extern "C")
                                |
          +---------------------+---------------------+
          |                                           |
   Chargement & Préparation                    Exécution & Sampling
   - os_sys.rs (Darwin rusage/mmap/QoS)        - model_arch.rs (KV cache, RSKV,
   - gguf.rs (mmap GGUF v2/v3 + Löwdin 4D)       passes avant Metal GPU & CPU Rayon)
   - tokenizer.rs (GPT-2 BPE, Gemma-4, SPM)    - metal_kernels.rs (MSL compilé à chaud)
   - quant.rs (F32/F16/BF16/Q*_K/IQ4_*)        - lora.rs (LoRA 2D/3D + CvecState)
                                               - sampler.rs (penalties, min-p, log Z, H)
```

| Fichier | Lignes | Rôle |
|---|---:|---|
| [model_arch.rs](../rust_llama_server/src/backend/model_arch.rs) | 2 402 | Chargement `llama`/`qwen2`/`gemma4` (Dense+PLE+SWA+SharedKV et MoE), cache KV multi-séquences, sérialisation `RSKV`, passes avant Metal GPU et CPU Rayon |
| [tokenizer.rs](../rust_llama_server/src/backend/tokenizer.rs) | 971 | Tokeniseur/détokeniseur pure Rust : Byte-level BPE (`qwen2`, `llama-bpe`), `gemma4` `▁`-BPE + fallback `<0xXX>`, `SpmScore`, trie de tokens spéciaux |
| [metal_kernels.rs](../rust_llama_server/src/backend/metal_kernels.rs) | 921 | Shaders MSL embarqués (`kernel_mul_mat`, `kernel_get_rows`, `kernel_rms_norm`, `kernel_rope`, `kernel_kv_write_f16`, `kernel_gqa_attn_f16`, `kernel_swiglu`, `kernel_geglu_tanh`, `kernel_ple_combine`, `kernel_softcap_tanh`, `kernel_lora_a`/`b_add`) |
| [mod.rs](../rust_llama_server/src/backend/mod.rs) | 810 | Pont Rust sûr remplaçant tous les anciens symboles `extern "C"` (`rs_llama_*`, `rs_gguf_*`, `llama_state_seq_*`) |
| [gguf.rs](../rust_llama_server/src/backend/gguf.rs) | 609 | Parseur GGUF v2/v3 zero-copy sur `memmap2::Mmap` et projection Löwdin 4D parallèle (Rayon) pour U-Space |
| [quant.rs](../rust_llama_server/src/backend/quant.rs) | 604 | Déquantification, quantification `Q8_0` et produits scalaires `vec_dot_f32` (`F32`, `F16`, `BF16`, `Q4_0/1`, `Q5_0/1`, `Q8_0`, `Q2_K`..`Q6_K`, `IQ4_NL`, `IQ4_XS`) |
| [os_sys.rs](../rust_llama_server/src/backend/os_sys.rs) | 374 | Appels système macOS (`proc_pid_rusage`, `sysctlbyname`, `pthread_set_qos_class_self_np`, `mmap`/`mlock`/`mincore`, budget Metal) |
| [sampler.rs](../rust_llama_server/src/backend/sampler.rs) | 208 | Port Rust de `rs_llama_sample_fast` (pénalités freq/presence 64 tokens, top-k/min-p/top-p/temp, `log Z` élagué, entropie vocabulaire complet) |
| [lora.rs](../rust_llama_server/src/backend/lora.rs) | 171 | Chargeur LoRA GGUF (2D dense + 3D MoE) et `CvecState` |
| [Cargo.toml](../rust_llama_server/Cargo.toml) / [build.rs](../rust_llama_server/build.rs) | 34 | Dépendances pure Rust (`libc`, `memmap2`, `half`, `rayon`, `metal`, `objc`) et liaison exclusive aux frameworks macOS `Metal`, `Foundation`, `Accelerate` |

Les modules serveur [main.rs](../rust_llama_server/src/main.rs), [engine.rs](../rust_llama_server/src/engine.rs) et [uspace.rs](../rust_llama_server/src/uspace.rs) ont été raccordés directement à `crate::backend::*` sans bloc `extern "C"`. La dépendance inutilisée `foreign-types` a été retirée de [Cargo.toml](../rust_llama_server/Cargo.toml).

---

## 2. Audit binaire (zéro `llama.cpp` / `ggml`)

Résultat vérifié après compilation finale `cargo build --release` :

```text
C/C++/header files in rust_llama_server/: 0
nm -u target/release/llama-server-rs | grep -iE "llama_|ggml_": NONE (0)
otool -L target/release/llama-server-rs:
  /System/Library/Frameworks/Metal.framework/Versions/A/Metal
  /System/Library/Frameworks/Foundation.framework/Versions/C/Foundation
  /System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate
  /usr/lib/libSystem.B.dylib
  /System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics
  /System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation
  /usr/lib/libobjc.A.dylib
  /usr/lib/libiconv.2.dylib
```

La compilation release ne remonte aucun avertissement sur le code `llama-server-rs` (seul l'avis amont Cargo sur la crate `block v0.1.6` transitivement tirée par `metal`/`objc` est affiché).

---

## 3. Parité numérique (`cargo test --release`)

Les 15 tests unitaires et d'intégration passent en `2,90 s`. La parité des logits bruts sur le prompt `"Hi"` a été comparée à `/opt/homebrew/bin/llama-debug` pour les 4 modèles GGUF présents dans `/Users/Mac/models/`.

| Modèle | Tokens | `first3` Rust (Metal) | `first3` réf. `llama-debug` | `last3` Rust (Metal) | `last3` réf. | Écart max `first3`/`last3` |
|---|---|---|---|---|---|---:|
| `qwen2.5-1.5b` | `[13048]` | `[12.9041, 5.2999, 5.0845]` | `[12.9041, 5.2999, 5.0845]` | `[-2.4232, -2.4232, -2.4232]` | `[-2.4232, -2.4232, -2.4232]` | `0.00004` |
| `llama-3.2-3b` | `[128000, 13347]` | `[11.4203, 0.2870, 2.3094]` | `[11.4202, 0.2868, 2.3086]` | `[-5.4150, -5.4091, -5.4099]` | `[-5.4153, -5.4095, -5.4103]` | `0.00076` |
| `qwen2.5-coder-7b` | `[13048]` | `[4.5452, 3.8620, 9.0420]` | `[4.5452, 3.8620, 9.0420]` | `[-2.4824, -2.4824, -2.4824]` | `[-2.4824, -2.4824, -2.4824]` | `0.00003` |
| `gemma-4-e4b` (GPU) | `[2, 10979]` | `[-15.5723, 16.4482, 2.1022]` | `[-15.5716, 16.4448, 2.1016]` | `[-14.7277, -15.1280, -15.0504]` | `[-14.7271, -15.1275, -15.0499]` | `0.00344` |
| `gemma-4-e4b` (CPU) | `[2, 10979]` | `[-15.5715, 16.4471, 2.1018]` | `[-15.5716, 16.4448, 2.1016]` | `[-14.7268, -15.1272, -15.0497]` | `[-14.7271, -15.1275, -15.0499]` | `0.00231` |

Le test `test_synthetic_gemma4_moe_capture_cvec_act_lora` vérifie également sur un GGUF v3 synthétique (`n_expert=8`, `top_k=2`) : activation de `k_eq_v=true` sur la couche 1, `final_logit_softcapping=30.0`, capture du routage MoE (top-k, probabilités, entropie), capture d'activation `l_out-0` et modification effective des logits par `CvecState`.

---

## 4. Corrections majeures effectuées lors de la vérification

1. **Epsilon RMSNorm du PLE Gemma-4 (`model_arch.rs`)** : l'inspection du graphe de référence `llama_model_gemma4::graph::project_per_layer_inputs` a montré que la projection `per_layer_model_proj` s'applique sur `inp_scaled` (`= token_embd * sqrt(n_embd)`). Par homogénéité de `RMSNorm`, l'epsilon effectif doit être `rms_eps * n_embd` (`1e-6 * 2560 = 2,56e-3`) au lieu de `1e-6`. Ce correctif (appliqué en GPU Metal et en CPU Rayon) a réduit l'écart max sur `gemma-4-e4b` de `0,62` à `0,00344`.
2. **Indexation `logits_outputs` par `batch_idx` (`model_arch.rs` et `mod.rs`)** : lors du premier test HTTP live, chaque réponse démarrait par un `!` (token ID `0`). La cause était que `engine.rs` passe l'indice de batch `s.batch_idx` à `rs_llama_sample_fast` et `rs_llama_get_logits`, alors que `PureContext::logits_outputs` stockait les lignes de manière dense (`0..n_out`), provoquant un repli silencieux vers `0` après tout prefill. Le remplacement par `HashMap<usize, Vec<f32>>` indexée par `batch_idx` avec la méthode `logits_at()` a résolu le problème sur les 4 modèles.

---

## 5. Vérification HTTP et SSE en direct (port `8095`, Apple M1 Max 64 Go)

Le script de vérification a démarré le binaire release sur le port dédié `8095` (sans toucher au serveur de l'utilisateur sur le port `8080`, PID `91418`), vérifié les routes système et exécuté un cycle complet (cold + `logprobs` + `trace` + warm KV cache + streaming SSE) sur chacun des 4 modèles locaux :

- Routes système : `GET /health` (`200`, `ok`), `GET /v1/models` (`8` entrées avec alias), `GET /viz` (`200`, `352 537` octets), `GET /viz/doc` (`200`), `GET /v1/trace/sessions` (`4` sessions enregistrées), `GET /v1/engine` (`200`).
- U-Space v8 : activé sur `qwen2.5-1.5b-instruct-q4_k_m` (`basis=output.weight@qwen2.5-1.5b-instruct-q4_k_m.gguf`, `compute_us=84.3`, `a_cone=0.6296`, `ulens=0.009`, `full_vocab_entropy_mean=0.0144`).

| Modèle | Cold (s) | Prefill (t/s) | Decode (t/s) | Warm `cache_n` / `prompt_n` | Extrait réponse Cold | SSE |
|---|---:|---:|---:|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | `1.312` | `44.34` | `26.34` | `42` / `1` (`0.397 s`) | `"2 + 2 equals 4."` | `4` chunks, `[DONE]`, `"Hello there!"` |
| `Llama-3.2-3B-Instruct-Q4_K_M` | `3.365` | `14.48` | `8.45` | `34` / `1` (`1.054 s`) | `"The capital of France is Paris."` | `13` chunks, `[DONE]` |
| `qwen2.5-coder-7b-instruct-q4_k_m` | `4.547` | `16.85` | `6.91` | `39` / `1` (`2.323 s`) | `"```python\nsquare = lambda x: x ** 2\n```"` | `4` chunks, `[DONE]`, `"Hello there."` |
| `Huihui-gemma-4-E4B-...-Q4_K` | `14.618` | `13.77` | `5.06` | `26` / `1` (`6.332 s`) | Monologue de réflexion structuré (`64` tok) | `25` chunks, `[DONE]` |

À l'issue de la vérification, le processus sur le port `8095` a été arrêté proprement (`lsof -i :8095` libre).

---

## 6. Pistes d'amélioration ultérieures

1. Ajouter des noyaux `simdgroup_matrix` (MMA) dans [metal_kernels.rs](../rust_llama_server/src/backend/metal_kernels.rs) pour accélérer les prefills (`n_tokens >= 16`) et le décodage des modèles `7B`/`E4B`.
2. Porter le chemin MoE, LoRA 2D/3D et `CvecState` sur Metal GPU et valider sur un fichier réel `gemma-4-26B-A4B`.
3. Aligner la chaîne de version `"1.8.0-v10"` dans [main.rs](../rust_llama_server/src/main.rs) sur `2.0.0`, et adapter le gabarit de chat par défaut pour `Llama-3.2` (`<|begin_of_text|>` / `<|eot_id|>`).
