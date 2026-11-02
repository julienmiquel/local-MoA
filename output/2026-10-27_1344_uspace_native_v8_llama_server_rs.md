# U-Space natif dans `llama-server-rs` v8 — détection et sortie des signaux d'incertitude dans le pas de décodage (Gemma‑4 26B‑A4B)

**Date**: 2026-10-27 13:44

## 1. Résumé exécutif

- **Question** : peut-on optimiser la détection et la sortie des signaux U-Space (Braun et al., 2026 ; porte `USpaceGate` calibrée le 2026-10-24) qui, jusqu'ici, exigeaient 20 logprobs par token sérialisés en JSON puis recalculés en Python à chaque point de contrôle ?
- **Réponse** : oui, et un défaut bloquant a été trouvé au passage : **les morceaux SSE de `llama-server-rs` v7 ne portaient pas les `logprobs`**, donc la garde Python (`stop_check`) ne pouvait jamais se déclencher en mode flux contre le serveur Rust (`stream_lp_entries` restait vide). Corrigé en v8.
- **Livré (v8 = `1.6.0-v8`)** :
  1. `rs_llama_sample_fast` : log Z élagué aux tokens à moins de 20 nats du maximum (au lieu de 262 144 `expf` par token) + entropie du vocabulaire complet dans la même passe ;
  2. base U-Space construite dans le serveur depuis le tenseur de désembedding du GGUF (déquantification ggml, Löwdin 4×4 maison, projection des 262 144 lignes sur 8 threads : **2,0 s**), mise en cache sur disque (`models/gguf/.uspace_cache/*.usp4`, 4 Mio) et relue par Python (**0,6 ms**) ;
  3. accumulateur natif par séquence (entropie top-K normalisée, NLL, DeepConf, auto-certitude, trace U-Space pondérée, cône positif, focales numériques, pics) : **0,53 µs/token**, bloc `uspace` dans la réponse non-stream et le dernier morceau SSE ;
  4. porte d'arrêt anticipé native `uspace_gate` (mêmes points de contrôle 32/64/128/256 et mêmes seuils que `USpaceGateConfig`) : la décision est prise dans le pas de décodage, `finish_reason = "uspace_early_stop"`, GPU libéré immédiatement ;
  5. `uspace_signals.py` vectorisé (matrice (T, K), table (V, 4)), `query_llama_server(uspace=, uspace_gate=)`, `USpaceGate.make_guard` expose `native_config` (porte native + garde Python en filet).
- **Vérification** ([json](../output/2026-10-27_1344_uspace_native_v8_verification.json), [bench Python](../output/2026-10-27_1344_uspace_python_v0_vs_v8_bench.json), [baseline v7](../output/2026-10-27_1344_uspace_v7_baseline_logprobs_throughput.json)) :
  - **parité exacte** serveur ↔ Python v8 ↔ Python v0 sur 160 et 512 tokens : max |Δ| = **0,00000** sur les 13 scalaires, les 4 parts du simplexe, les 4 scores de cône, la catégorie dominante et les drapeaux d'anomalie ;
  - **flux SSE** : 25 entrées `logprobs` pour 25 tokens générés (`top_logprobs=5` respecté), bloc `uspace` dans le dernier morceau ;
  - **porte native** : question « prix du Bitcoin à la minute » → `external_info_need` au point de contrôle 32 (indice « i do not have access »), 32 tokens, 0,78 s ;
  - **débit** (256 tokens, `-ub 1024`) : v7 `logprobs` coûtait **−1,4 %** (49,44 → 48,74 tok/s) ; v8 `logprobs` + U-Space natif **−0,4 %** (49,37 → 49,19), U-Space seul −0,3 % ;
  - **Python** : `compute_uspace_signals` **×3,2 à ×3,5** à chaud (3,05 → 0,94 ms sur 160 tokens ; 9,06 → 2,57 ms sur 512), **×52 à ×66** à froid (156–205 ms → 2,4–4,0 ms grâce au cache `.usp4`).

## 2. Ce qui bloquait en v7

| Étape | v7 | Coût / défaut |
|---|---|---|
| Sampler | `log Z = max + log Σ exp(l_i − max)` sur tout le vocabulaire | 262 144 `expf` par token dès que `logprobs` est demandé ; −1,4 % de débit mesuré |
| Sortie flux | `JobEvent::Delta(String)` : texte seul | **aucun `logprobs` dans les morceaux SSE** → garde U-Space Python inopérante en flux (`stream_lp_entries == []`) |
| Sortie non-stream | 20 candidats × (token, id, logprob) par token | 190 KiB pour 160 tokens, 604 KiB pour 512 |
| Base U-Space Python | parsing GGUF (262 144 chaînes du vocabulaire) + 4 déquantifications par mot + Löwdin, par processus | 125–205 ms à froid, `_proj_cache` dict par id |
| Calcul Python | boucle par token avec `np.array`/`np.stack` par token | 3–9 ms par appel, à chaque point de contrôle |
| Porte | décision côté client, arrêt par fermeture HTTP | latence d'un aller-retour + un pas de décodage perdu |

## 3. Architecture v8

```mermaid
flowchart LR
    subgraph v7["v7 — avant"]
        A7["llama_decode<br/>(Metal)"] --> B7["rs_llama_sample_fast<br/>262 144 expf / token<br/>(log Z complet)"]
        B7 --> C7["JSON logprobs<br/>20 candidats / token<br/>190–604 KiB"]
        C7 -->|"SSE : logprobs absents"| D7["Python uspace_signals<br/>boucle par token<br/>GGUF parsé à chaque base"]
        D7 --> E7["USpaceGate.classify<br/>(32/64/128/256)"]
        E7 -->|"fermeture HTTP"| A7
    end
    subgraph v8["v8 — après"]
        A8["llama_decode<br/>(Metal)"] --> B8["rs_llama_sample_fast<br/>log Z élagué (> max − 20 nats)<br/>+ entropie vocab complet"]
        B8 --> U8["USpaceAcc natif<br/>top-20 en cache L1<br/>0,53 µs / token"]
        U8 --> G8["porte native<br/>uspace_gate<br/>arrêt dans le pas"]
        G8 -->|"finish = uspace_early_stop"| A8
        U8 --> J8["bloc JSON uspace<br/>(+ logprobs SSE par token)"]
        Q8[("cache .usp4<br/>table V×4 = 4 Mio<br/>Löwdin depuis le GGUF")] --> U8
        Q8 --> P8["Python uspace_signals v8<br/>vectorisé (T×K)<br/>precomputed = bloc serveur"]
        J8 --> P8
    end
```

![Pipeline U-Space v7 vs v8 (Mermaid)](../output/2026-10-27_1344_uspace_native_v8_llama_server_rs_pipeline_mermaid.png)

![Pipeline U-Space v7 vs v8 (infographie)](../output/2026-10-27_1344_uspace_native_v8_llama_server_rs_pipeline_infographic.jpg)

### 3.1 Sampler ([c_shim.c](../rust_llama_server/src/c_shim.c), `rs_llama_sample_fast`)

- `log Z` : seuls les logits `> max − 20` nats entrent dans la somme (chaque exclu pèse < 2·10⁻⁹ ; borne < 6·10⁻⁴ relative même si les 262 144 tokens étaient tous à la coupure). Quelques centaines d'`expf` au lieu de 262 144.
- Même passe : `Σ e^u·u` → entropie du vocabulaire complet `H = log Z − (Σ e^u u)/Z`, exposée comme `full_vocab_entropy_mean` (signal nouveau, plus riche que l'entropie top-20 normalisée, **non utilisé par la porte** pour ne pas toucher aux seuils calibrés).
- Nouvelle sortie optionnelle `out_full_entropy` ; `top_k_logprobs` passe à 20 en interne dès que `uspace` est demandé, le client ne reçoit que ce qu'il a demandé.

### 3.2 Base U-Space native ([uspace.rs](../rust_llama_server/src/uspace.rs), lecteur GGUF dans `c_shim.c`)

- `rs_gguf_open` (API `gguf.h` + mmap du fichier : mêmes pages que libllama), `rs_gguf_rows_to_float` (déquantification par `ggml_get_type_traits(type)->to_float`, tout type), `rs_gguf_project_rows4` (unit(w ⊙ γ) @ U pour les V lignes, pthreads).
- Rust : vocabulaire → id (`llama_vocab_get_text`, dernière occurrence comme le dict Python), lexique ancres/pôles identique à Python ([uspace_terms.rs](../rust_llama_server/src/uspace_terms.rs) **généré** par [gen_uspace_terms.py](../rust_llama_server/scripts/gen_uspace_terms.py) : 409 termes, 24 indices), Löwdin `U = M (MᵀM)^{-1/2}` avec Jacobi 4×4 et alignement des signes, `z_neutral`.
- Sur Gemma‑4 26B‑A4B (`token_embd.weight` Q8_0, H = 2 816, V = 262 144) : ancres/pôles trouvés (12/74, 13/79, 15/77, 14/95) — identiques à Python ; construction **2,0 s** (8 threads), cache `.usp4` relu en **1 ms** par le serveur, **0,6 ms** par Python.
- Format `USP4` v1 : en-tête (V, H, `z_neutral`, compteurs, source) + table float32 V×4. Clé = `<stem>-<taille>-<mtime>` du GGUF résolu : le premier des deux mondes (serveur ou Python) qui charge un modèle construit la table, l'autre la relit. Écarts table Rust ↔ Python float64 : max 1·10⁻⁶.

### 3.3 Accumulateur et porte ([uspace.rs](../rust_llama_server/src/uspace.rs), [engine.rs](../rust_llama_server/src/engine.rs) `sample_and_process`)

- Par token, sur les 20 meilleurs logprobs bruts encore en cache L1 : `ps = exp(clip(lp, −60, 0))`, `ps_norm`, `H_t`, NLL, DeepConf, auto-certitude, `z_t = Σ ps_norm·q_id − z_neutral`, sommes pondérées `(H_t + 0,05)` et cône positif, focale numérique, pics (`H ≥ 0,85`, 3 alternatives). **Exactement les formules de `uspace_signals.py`** (y compris `round` à 4 décimales des parts et des scores de cône, `percentile(95)` à interpolation linéaire, `argmax` premier maximum).
- Porte : `check_gate` au point de contrôle atteint → `missing_info_cue` (24 indices, `’`→`'`) si `n ≤ ext_max_tokens`, sinon `ulens_debiased ≥ 0,22 ∧ entropie fenêtre 32 ≥ 0,40` à partir de 64 tokens ; `finish_reason = "uspace_early_stop"`, `early_stop_reason` et `checkpoints[]` dans le bloc `uspace`.
- Requête : `"uspace": true` (bloc seul, sans logprobs : ~1,2 Ko au lieu de 190–604 Ko) ; `"uspace_gate": true | {checkpoints, ext_max_tokens, ext_min_incompleteness, unc_min_tokens, unc_ulens_debiased_min, unc_window_entropy_min, allow_external}`. Serveur : `--uspace on|off` (défaut on, env `LLAMA_USPACE=0`), `--uspace-cache-dir`, `/v1/engine` expose `uspace` et `uspace_cache_dir`.

### 3.4 Flux SSE

`JobEvent::Delta { text, logprobs }` : chaque morceau porte `choices[0].logprobs.content[]` (format OpenAI, sans tableau `bytes`), y compris au token de fin ; `delta.content` est omis à une frontière UTF-8. Le dernier morceau porte `usage`, `uspace` et `early_stop_reason`.

### 3.5 Côté Python

- [uspace_signals.py](../local_llm_adk/inference/uspace_signals.py) : déquantification par blocs de lignes (`_dequant_rows`), `GGUFUSpaceBasis` = table (V, 4) (cache `.usp4` → sinon construction vectorisée 0,97 s + écriture), `project_token_ids`, `compute_uspace_signals` en une passe NumPy (T × K) + `precomputed=` (bloc serveur utilisé quand la réponse ne contient pas de logprobs ; les signaux textuels — scripts corrompus, boucles, troncature `+1,0` sur `incompleteness`, score de qualité — restent calculés ici).
- [llama_server_manager.py](../local_llm_adk/inference/llama_server_manager.py) : `uspace=`, `uspace_gate=`, lecture de `uspace`/`early_stop_reason` (non-stream et dernier morceau SSE), `stop_check.native_config` → `uspace_gate` ; le bloc serveur est joint sous `uspace["server"]` quand les deux existent (contrôle de parité permanent).
- [uspace_gate.py](../local_llm_adk/architectures/uspace_gate.py) : `USpaceGateConfig.to_server_dict()`, `make_guard` attache `native_config` à la garde. **Aucun seuil modifié.**

## 4. Mesures

### 4.1 Parité (160 tokens, `temperature 0`, mêmes 20 logprobs)

| Champ | serveur v8 | Python v8 | Python v0 | Δ |
|---|---:|---:|---:|---:|
| `a_cone` | 0,7040 | 0,7040 | 0,7040 | 0 |
| `ulens` / `ulens_debiased` | 0,1272 / 0,1025 | idem | idem | 0 |
| `predictive_entropy` / `max` / `p95` | 0,1807 / 1,3875 / 0,8726 | idem | idem | 0 |
| `mean_nll` / `deepconf` / `self_certainty` / `msp` | 0,0835 / 16,3732 / 13,3395 / −1,0 | idem | idem | 0 |
| parts (amb / inc / conf / gen) | 0,2072 / 0,1744 / 0,2564 / 0,3619 | idem | idem | 0 |
| cône centré (amb / inc / conf / gen) | 1,5852 / 1,0350 / 0,9142 / 1,7272 | idem (+1,0 sur `inc` : `abrupt_truncation`, règle textuelle) | idem | 0 |
| `peak_entropy_token_idx` / dominante | 113 / `general_uncertainty` | idem | idem | 0 |

Sur 512 tokens : max |Δ| = 0,00000 également, drapeaux identiques (`abrupt_truncation`, `high_numeric_uncertainty`, `high_epistemic_uncertainty`).

### 4.2 Débit de décodage (Gemma‑4 Climb v3, 256 tokens, `-ub 1024`, meilleur de 2)

| Binaire | plain | `logprobs` (20) | `uspace` seul | Surcoût `logprobs` |
|---|---:|---:|---:|---:|
| v7 | 49,44 | 48,74 | — | **−1,4 %** |
| v8 | 49,37 | 49,19 (+ U-Space natif, 130 µs / 256 tok) | 49,20 | **−0,4 %** |

### 4.3 Python

| Cas | v0 à froid | v8 à froid | v0 à chaud | v8 à chaud | serveur natif |
|---|---:|---:|---:|---:|---:|
| 160 tokens (190 KiB de logprobs) | 156 ms | **2,4 ms** (×66) | 3,05 ms | **0,94 ms** (×3,2) | 86 µs |
| 512 tokens (604 KiB) | 205 ms | **4,0 ms** (×52) | 9,06 ms | **2,57 ms** (×3,5) | 269 µs |

### 4.4 Porte native

`"What is the exact Bitcoin price in USD right now…"` → texte « I do not have access to a real-time live ticker… », point de contrôle 32 : `ulens_debiased 0,2135`, `window32 0,3231`, indice `i do not have access` → `external_info_need`, `finish_reason = uspace_early_stop`, 32 tokens, 0,78 s de bout en bout.

## 5. Limites, décisions et suite

1. **Les seuils de la porte ne sont pas recalibrés** : ils restent ceux de la calibration du 2026-10-24 (jeu `dev_all \ (dev42 ∪ dev92)`), qui avait conclu que ces signaux ne prédisent pas la qualité jugée (|ρ| ≤ 0,10) et que la porte v2 était rejetée sur `dev92`. La v8 rend le mécanisme **gratuit et fiable en flux**, elle ne le rend pas utile par elle-même : toute ré-adoption passe par le protocole G3/G4 (`moa_bench` sur `dev*`, confirmation unique `holdout*`).
2. **Base par modèle** : la base est désormais celle du GGUF réellement servi (ici `token_embd.weight` de Gemma‑4, H = 2 816) et non plus un repli silencieux sur `gemma3n_e4b` (H = 2 048) ; le nom de la base est tracé (`uspace.basis`). Les scores absolus d'`ulens` ne sont donc pas comparables entre modèles sans recalibration — ils ne l'étaient pas davantage avant.
3. **Modèles sans tenseur lisible** (type sans `to_float`, lexique absent) : le serveur journalise `basis unavailable` et renvoie les signaux d'entropie seuls (`basis_source: "none"`) ; Python conserve son repli lexical.
4. **Entropie du vocabulaire complet** (`full_vocab_entropy_mean`) : nouveau signal, à évaluer comme candidat de porte (coût nul) — hypothèse à pré-enregistrer avant toute mesure.
5. Débit : le surcoût résiduel de `logprobs` (−0,4 %) est la conversion de 20 pièces de tokens en texte par token (`token_to_piece`) ; `"uspace": true` sans `logprobs` l'évite.

## 6. Fichiers

- Rust : [c_shim.c](../rust_llama_server/src/c_shim.c), [uspace.rs](../rust_llama_server/src/uspace.rs), [uspace_terms.rs](../rust_llama_server/src/uspace_terms.rs), [engine.rs](../rust_llama_server/src/engine.rs), [main.rs](../rust_llama_server/src/main.rs) ; générateur [gen_uspace_terms.py](../rust_llama_server/scripts/gen_uspace_terms.py) ; vérification [verify_uspace_v8.py](../rust_llama_server/scripts/verify_uspace_v8.py).
- Python : [uspace_signals.py](../local_llm_adk/inference/uspace_signals.py), [llama_server_manager.py](../local_llm_adk/inference/llama_server_manager.py), [uspace_gate.py](../local_llm_adk/architectures/uspace_gate.py).
- Résultats : [vérification v8](../output/2026-10-27_1344_uspace_native_v8_verification.json), [baseline v7](../output/2026-10-27_1344_uspace_v7_baseline_logprobs_throughput.json), [bench Python v0/v8](../output/2026-10-27_1344_uspace_python_v0_vs_v8_bench.json) ; cache `models/gguf/.uspace_cache/*.usp4` (4 Mio par modèle, régénérable).
