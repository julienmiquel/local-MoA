# Analyse : faire tourner dans le serveur Rust des modèles qui ne tiennent pas en mémoire, architecture par architecture
**Date**: 2026-10-22 00:21

## 1. Synthèse

Les mesures de cette analyse sont regroupées dans [`2026-10-22_0021_analyse_out_of_core_rust_results.json`](../output/2026-10-22_0021_analyse_out_of_core_rust_results.json). Elles portent sur Apple M4 Pro 48 GiB et sur les GGUF présents localement.

**Ce qui compte n'est pas la taille du fichier, mais les octets lus à chaque token et leur localité.** Ces deux grandeurs dépendent entièrement de l'architecture :

| Architecture | Part du fichier lue à chaque token | Ce qu'on peut sortir de la mémoire | Si le modèle ne tient pas |
| :--- | ---: | :--- | :--- |
| **MoE** (gemma4 26B-A4B) | **20.5 %** (3.2 GiB sur 15.8) | Les experts routés (84.7 %), avec une forte localité temporelle | **Dégradation douce** : avec 48 experts sur 128 par couche, 7.8 GiB au lieu de 16.1 donnent 25.5 t/s, jusqu'à ~49.5 t/s avec préchargement |
| **Dense / hybride attention + SSM** (qwen3.8 27B) | **95.7 %** | Seulement la table d'embeddings (4.3 %) | **Effondrement** : ~1 t/s si 3 GiB manquent ; viable seulement avec batching ou décodage spéculatif |
| **PLE** (gemma3n e4b) | 61.1 % | La table PLE (38.9 %, simple consultation de lignes) | Quasi sans coût |
| **Diffusion MoE** (diffusiongemma) | Chaque pas de débruitage touche la moitié des experts ou plus | Peu de choses | Résidence complète recommandée |

Quatre conclusions pour une implémentation Rust :

1. **Le serveur Rust doit piloter la résidence des poids.** Il ne doit pas la laisser aux fautes de page `mmap`, comme le font aujourd'hui `llama.cpp` et le serveur Rust.
   - Sur ce SSD, les fautes de page plafonnent à **0.70 GiB/s** en séquentiel et 0.15 GiB/s en aléatoire.
   - Des `pread` explicites de tranches d'experts de 4 MiB atteignent **2.0 GiB/s** (1 thread) et **4.1 GiB/s** (4 à 8 threads).
   - À mémoire égale (48 experts par couche), gemma4 décode à 7.6 t/s via `mmap`, contre 25.5 à 49.5 t/s avec un cache explicite.
2. **Le routage MoE est très local** (mesuré sur gemma4) :
   - 44 % des experts d'un token étaient déjà utilisés au token précédent ;
   - 86 % apparaissent dans les 16 derniers tokens ;
   - un cache LRU de 64 experts par couche atteint 95.5 % de succès.
3. **Les options natives `--cpu-moe` / `--n-cpu-moe` de `llama.cpp` sont contre-productives en mémoire unifiée.**
   - Décodage −23 % à −46 % ;
   - **+8.5 GiB** de footprint avec le repacking par défaut ;
   - aucun gain de RAM.
   - Elles ne réduisent que le working set Metal.
4. **Le rôle naturel de la couche Rust est l'orchestration** : planifier la résidence, gérer les E/S, prédire et ordonnancer. Les calculs restent dans `ggml` via FFI. Les points d'accroche nécessaires existent déjà dans `llama.h` (§8).

---

## 2. Contraintes mesurées de la machine

| Ressource | Valeur | Source |
| :--- | :--- | :--- |
| RAM unifiée | 48 GiB, partagée entre CPU, GPU et applications | `sysctl hw.memsize` |
| Mémoire GPU utilisable (working set Metal) | ~37.4 GiB (`38338 MiB of free device memory`), `iogpu.wired_limit_mb = 0` (valeur par défaut) | Logs `llama.cpp --fit` |
| Charge concurrente observée | `whisper-rust-live` ~3.3 GiB, Jetski ~6.5 GiB, Chrome, 3.2 GiB de swap utilisés | `ps`, `sysctl vm.swapusage` |
| Disque libre | **20 GiB** : il n'y a pas de place pour faire grossir le swap | `df -h /` |
| SSD, `pread` séquentiel 64 MiB (`F_NOCACHE`) | **4.09 GiB/s** | Fichier froid |
| SSD, `pread` aléatoire 4 MiB (taille d'une tranche d'expert) | **2.01 GiB/s** (1 thread) ; **4.07–4.11 GiB/s** (4–8 threads) | Fichiers froids |
| SSD, `pread` aléatoire 16 KiB | 0.12 GiB/s (125 µs par lecture) | Fichier froid |
| Fautes de page `mmap` séquentielles | **0.70 GiB/s** (21.8 µs par page, 69 197 page-ins) | qwen3.8, région froide |
| Fautes de page `mmap` aléatoires (`MADV_RANDOM`) | **0.15 GiB/s** (98.6 µs par page) | Idem |
| `mmap` + `MADV_WILLNEED` (préchargement) | **1.95 GiB/s** | Idem |
| Calcul gemma4 tout en mémoire | 49.5 t/s, soit ~160 GiB/s de bande passante mémoire effective | Benchmarks précédents |

> [!IMPORTANT]
> En mémoire unifiée Apple, « charger un expert » revient à le copier du SSD vers la RAM, sans transfert PCIe. Un buffer Metal partagé est lisible directement par le GPU. **Le goulot est donc le SSD (4 GiB/s), pas un bus vers le GPU.**

---

## 3. Ce que chaque architecture lit vraiment à chaque token (inventaire des tenseurs GGUF)

| Modèle (arch GGUF) | Fichier | Experts actifs / total | Doit rester résident (lu à chaque token) | Peut être hiérarchisé | Lu par token en décodage |
| :--- | ---: | :-: | :--- | :--- | ---: |
| **gemma4 26B-A4B** (`gemma4`) | 15.78 GiB | 8 / 128 | Attention 1 125 + embeddings liés à la tête LM 748 + FFN dense 542 + routeur 42 = **2 459 MiB (15.2 %)** | Experts routés : **13 688 MiB (84.7 %)**, tranche moyenne de 3.56 MiB par expert et par couche | **3 315 MiB** |
| **diffusiongemma 26B-A4B** (`diffusion-gemma`) | 15.65 GiB | 8 / 128 | 1 584 MiB (9.9 %) | Experts : 14 429 MiB (90 %) | 2 486 MiB par position, mais la moitié des experts ou plus à chaque pas de bloc |
| **qwen3.8 27B** (`qwen35`, hybride attention + SSM + FFN dense) | 15.66 GiB | — | FFN 10 047 + attention 3 439 + tête 995 + SSM 830 = **15 339 MiB (95.7 %)** | Embeddings (consultation seule) : 682 MiB | **15 339 MiB** |
| **gemma3n e4b** (`gemma3n`) | 4.23 GiB | — | FFN 2 030 + embeddings liés 288 + attention 202 + divers 123 | **Table PLE : 1 680 MiB (38.9 %)**, consultation de lignes | 2 642 MiB |
| **qwen2.5 7B** (`qwen2`) | 4.36 GiB | — | 4 168 MiB (93.4 %) | Embeddings : 292 MiB | 4 168 MiB |
| **qwen2.5 0.5B** (`qwen2`) | 0.37 GiB | — | Tout (embeddings liés) | — | 374 MiB : brouillon idéal pour le décodage spéculatif |

---

## 4. MoE : mesure de la localité du routage (gemma4 26B-A4B)

**Méthode.** Un petit outil C lié à `libllama` intercepte, via le callback de graphe `cb_eval`, les tenseurs `ffn_moe_topk-<couche>` émis par `build_moe_ffn` ([`llama-graph.cpp`](../llama.cpp/src/llama-graph.cpp)).

- Corpus : 4 prompts (maths FR, code FR, architecture FR, réseau EN), 160 tokens générés en greedy chacun.
- Volume : 30 couches × 8 experts, soit 27 540 lignes de routage.
- Aucun patch de `llama.cpp` n'est nécessaire.

| Statistique (par couche) | Valeur |
| :--- | :--- |
| Experts distincts touchés par un prefill de 37 à 84 tokens | Médiane **67 / 128** (min. 50, max. 110) |
| Experts d'un token déjà utilisés au token précédent | **44.3 %** |
| Experts d'un token présents dans les 16 tokens précédents | **86.1 %** |
| Experts distincts sur 160 tokens générés | Médiane 76 (min. 44, max. 116) |
| Couverture par un ensemble chaud **statique** inter-prompts (top-32 / top-64 / top-96) | 55.4 % / 80.1 % / 94.8 % |

Le routage dépend du prompt. Un cache **dynamique** (LRU) bat nettement un ensemble chaud statique : 81 % contre 55 % de succès avec 32 experts par couche.

**Cache d'experts simulé : serveur déjà chaud** (le prompt 1 préchauffe, les prompts 2 à 4 sont mesurés), en décodage.

| Experts gardés par couche | Poids résidents + KV | Succès LRU | Succès optimal (Belady) | t/s, fautes `mmap` (0.70 GiB/s) | t/s, `pread` 1 thread (2.0 GiB/s) | t/s, `pread` parallèle (4.1 GiB/s) | t/s, parallèle + recouvrement calcul/E-S (borne haute) |
| :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 3.6 GiB | 42.6 % | 42.6 % | 1.4 | 3.9 | 7.3 | 8.6 |
| 16 | 4.5 GiB | 62.8 % | 74.8 % | 2.2 | 5.7 | 10.4 | 13.2 |
| 32 | 6.1 GiB | 81.4 % | 90.0 % | 4.1 | 10.2 | 17.2 | 26.4 |
| **48** | **7.8 GiB** | **90.7 %** | 95.3 % | 7.6 | 17.0 | **25.5** | **49.5** |
| **64** | **9.5 GiB** | **95.5 %** | 97.6 % | 13.5 | 25.6 | **34.0** | 49.5 |
| 96 | 12.8 GiB | 99.1 % | 99.4 % | 32.8 | 42.0 | 45.5 | 49.5 |
| 128 (tout) | 16.1 GiB | 99.7 % | 99.7 % | 42.3 | 46.7 | 48.1 | 49.5 |

Lecture du tableau :

- Garder **48 experts sur 128 par couche divise par deux la mémoire des poids**.
- Avec des lectures explicites parallèles, le décodage reste à 25.5 t/s, et peut remonter à 49.5 t/s si le préchargement recouvre le calcul : 80 MiB d'échecs par token à 4.1 GiB/s prennent 19 ms, pour 20 ms de calcul.
- Le chemin `mmap` actuel donne 7.6 t/s avec la même mémoire.

> [!WARNING]
> **Coût caché du prefill.** Un nouveau prompt touche ~67 experts par couche. Avec 48 experts par couche, il faut streamer **~6.1 GiB par nouveau prompt**, soit **~1.5 s de TTFT supplémentaire** à 4.1 GiB/s (4.9 GiB à 64 experts, 1.2 GiB à 96).
>
> La colonne « recouvrement » suppose une prédiction parfaite. La colonne Belady donne la limite théorique d'un prédicteur ; la fenêtre temporelle de 16 tokens couvre 86 % des besoins.

---

## 5. Dense et hybride attention + SSM (qwen3.8 27B) : le cas difficile

Un modèle dense lit **95.7 % de ses poids à chaque token**. Tout octet absent de la mémoire est relu **à chaque token** :

$$\text{t/s}(b) \approx \frac{b}{S / BW_{\text{SSD}} + t_{\text{calcul}}(b)}$$

avec $S$ = octets non résidents par passe, $BW_{\text{SSD}} \approx 4.1$ GiB/s et $b$ = tokens traités par passe (batch ou vérification spéculative).

**Estimations** (débit plein calibré sur la bande passante effective mesurée sur gemma4, ~160 GiB/s) :

| Poids résidents | Streamés par passe | 1 requête | 8 requêtes en batch (proposeurs MoA) | Spéculatif (~3 tokens acceptés par passe) |
| ---: | ---: | ---: | ---: | ---: |
| 15 GiB (tout tient) | 0 | ~10.7 t/s | — | — |
| 12 GiB | 3.0 GiB | **~1.2 t/s** | ~9.5 t/s agrégés | ~3.5 t/s |
| 8 GiB | 7.0 GiB | **~0.55 t/s** | ~4.4 t/s agrégés | ~1.6 t/s |

Un dense qui ne tient pas n'est utilisable qu'en **amortissant chaque lecture sur beaucoup de tokens** :

- prefill ;
- batch de proposeurs MoA d'un même modèle ;
- vérification spéculative avec un brouillon résident (qwen2.5 0.5B, 0.37 GiB) ;
- streaming couche par couche des grands batchs.

Sinon, il vaut mieux le **décharger entièrement** et le recharger en préchargement asynchrone (`MADV_WILLNEED`, 1.95 GiB/s, soit ~8 s pour 15.7 GiB à froid).

---

## 6. Autres architectures du dépôt

| Profil (déduit des métadonnées GGUF) | Exemple local | Épinglé en mémoire | Hiérarchisé ou externalisé | Politique recommandée |
| :--- | :--- | :--- | :--- | :--- |
| **MoE** (`expert_count > 0`) | gemma4 26B-A4B | Attention, routeur, FFN dense, embeddings liés à la tête (2.4 GiB) | Experts routés (13.4 GiB) | Cache d'experts LRU par couche + préchargement (temporel ou pré-gating) |
| **PLE** (`embedding_length_per_layer_input > 0`) | gemma3n e4b | Tout sauf la PLE | Table PLE (1.68 GiB) sur hôte ou SSD | Lecture des seules lignes des tokens courants (quelques Ko par token). `llama.cpp` la garde déjà côté CPU (`CPU_Mapped 1968 MiB`) |
| **SWA** (`sliding_window_pattern`) | gemma4, gemma3n | — | KV des couches à fenêtre | `swa_full=false` sous contrainte (−691 MiB sur gemma4), avec des checkpoints d'état pour la réutilisation du préfixe |
| **Hybride SSM** (tenseurs `ssm_*`) | qwen3.8 27B | Tout ce qui est lu par token | — | États récurrents non tronquables : sauvegarder et restaurer l'état (`llama_state_seq_get_data` / `set_data`) plutôt que tronquer le KV ; sinon même politique que le dense |
| **Diffusion MoE** | diffusiongemma 26B-A4B | ~Tous les experts pendant un pas de bloc | — | Résidence complète ou exécution exclusive : chaque pas se comporte comme un prefill (moitié des experts ou plus) |
| **Brouillon** | qwen2.5 0.5B | Tout (0.37 GiB) | — | Toujours résident pour le spéculatif |

---

## 7. Ce que valent les options existantes de `llama.cpp` sur Mac (`--cpu-moe`)

Mesures sur gemma4, `llama-server` en mode modèle unique, 2e requête de 128 tokens :

| Variante | Décodage | Prefill (prompt court) | Footprint du processus | Résident |
| :--- | ---: | ---: | ---: | ---: |
| Metal complet (référence) | **49.57 t/s** | 163.2 t/s | 458 MiB | 16.6 GB |
| `--n-cpu-moe 15` (repack par défaut) | 38.24 t/s (−23 %) | 135.3 t/s | **4 613 MiB** | 19.6 GB |
| `--n-cpu-moe 15 --no-repack` | 38.01 t/s (−23 %) | 132.0 t/s | 466 MiB | 16.6 GB |
| `--cpu-moe` (repack par défaut) | 26.82 t/s (−46 %) | 116.1 t/s | **8 944 MiB** | 22.3 GB |
| `--cpu-moe --no-repack` | 30.90 t/s (−38 %) | 109.7 t/s | 463 MiB | 16.6 GB |

Ces options ont été conçues pour les GPU à VRAM séparée. En mémoire unifiée, elles **n'économisent aucune RAM** :

- les experts restent les mêmes pages mappées ;
- le repacking par défaut en ajoute une **copie anonyme** (+8.5 GiB) ;
- le calcul CPU coûte 23 à 46 % de débit.

Leur seul usage légitime sur Mac : un modèle plus grand que le working set Metal (~37 GiB) mais plus petit que la RAM, et toujours avec `--no-repack`.

---

## 8. Conception proposée dans le serveur Rust

```mermaid
flowchart LR
    REQ["Requêtes ADK et MoA"] --> SCHED["Ordonnanceur : affinité de modèle, batching, spéculatif"]
    SCHED --> ENG["Moteur libllama : graphe ggml Metal"]
    GGUF["Index GGUF : rôle, offset et taille de chaque tenseur"] --> PLAN["Planificateur de résidence par profil d'architecture"]
    BUDGET["Budget mémoire : RAM libre, working set Metal, page-ins"] --> PLAN
    PLAN --> PIN["Épinglé : attention, routeur, FFN dense, tête LM"]
    PLAN --> CACHE["Cache d'experts chaud : LRU par couche"]
    ENG -->|"routage top-k par couche"| PRED["Prédicteur : fenêtre temporelle, pré-gating, brouillon"]
    PRED --> IO["Moteur E/S : pread parallèle F_NOCACHE, tranches de 4 MiB"]
    SSD["SSD : GGUF froid, 4.1 GiB/s"] --> IO
    IO --> CACHE
    PIN --> ENG
    CACHE --> ENG
```

![Diagramme technique Mermaid : architecture out-of-core du serveur Rust](../output/2026-10-22_0021_analyse_out_of_core_rust_architecture_mermaid.png)

![Infographie 16:9 : serveur Rust out-of-core et streaming d'experts MoE](../output/2026-10-22_0021_analyse_out_of_core_rust_architecture_infographic.jpg)

**Esquisse des abstractions Rust.** Le profil mémoire est déduit des métadonnées GGUF, pas du `ModelFamily` actuel, qui ne sert qu'aux templates de chat :

```rust
/// Profil mémoire déduit du GGUF (expert_count, sliding_window_pattern, tenseurs ssm_*, PLE…).
enum ArchProfile {
    Dense,
    Moe { n_expert: u32, k: u32, slice_bytes: u64 },
    Ple { table_bytes: u64 },
    HybridSsm,
    DiffusionMoe { n_expert: u32 },
}

enum Tier { Pinned, Cached, Streamed, LookupOnly }

trait ResidencyPolicy: Send {
    fn classify(&self, t: &TensorInfo) -> Tier;                    // rôle → niveau de résidence
    fn on_routing(&mut self, layer: u32, experts: &[u16]);         // retour de cb_eval (ffn_moe_topk)
    fn prefetch(&mut self, layer: u32) -> Vec<ByteRange>;          // plages GGUF à lire en avance
    fn evict(&mut self, budget: &MemoryBudget) -> Vec<ByteRange>;  // slots ou plages à libérer
}
```

**Points d'accroche déjà disponibles via FFI** (vérifiés dans [`llama.h`](../llama.cpp/include/llama.h)) :

| Point d'accroche | Usage |
| :--- | :--- |
| `llama_model_params.tensor_buft_overrides` | Placer chaque tenseur (ex. experts) dans un type de buffer |
| `use_mmap`, `use_direct_io`, `use_mlock` | Mode de chargement des poids et épinglage |
| `llama_context_params.cb_eval` | Observer le routage MoE, démontré par l'outil de trace |
| `swa_full`, `n_seq_max`, `offload_kqv`, `op_offload` | Taille du KV et placement des opérations |
| `llama_state_seq_get_data` / `llama_state_seq_set_data` | Sauvegarde et restauration d'états, notamment pour les SSM |
| `ggml_backend_dev_memory` | Budget libre du device Metal |

Côté serveur, les sites à modifier sont `LoadedModel::load`, `ensure_model_loaded` et la boucle de décodage de [`main.rs`](../rust_llama_server/src/main.rs), ainsi que [`c_shim.c`](../rust_llama_server/src/c_shim.c).

---

## 9. Feuille de route

| Phase | Contenu | Effort | Gain attendu | Risque |
| :-: | :--- | :--- | :--- | :--- |
| **0** | Exposer les leviers existants dans le CLI Rust (détail ci-dessous) | Jours | −0.7 à −1.1 GiB sur gemma4 ; bascules de modèles plus rapides ; aucun changement de numérique | Faible |
| **1** | Préchargement guidé par le routage, **sans patch `ggml`** (détail ci-dessous) | Semaines | Entre la courbe `mmap` et la courbe `pread` (§4) selon le taux de prédiction | Moyen : l'observation de toutes les couches par `cb_eval` ralentit le décodage d'environ ×1.7 (~28 t/s pendant la trace contre 49.5), il faut l'échantillonner |
| **2** | **Cache d'experts explicite** (détail ci-dessous) | Mois | 48 experts par couche : **7.8 GiB à 25–50 t/s** ; 64 : 9.5 GiB à 34–50 t/s | Élevé : patch de `ggml`, synchronisation par couche en cas d'échec |
| **3** | **Multi-modèles et denses** (détail ci-dessous) | Mois | Essaim MoA dépassant la RAM sans rechargement complet ; denses utilisables en batch | Élevé |

**Phase 0**
- `--swa-full off` (−691 MiB sur gemma4) et `-np 1` (−417 MiB alloués).
- `mlock` sélectif des 2.4 GiB non experts.
- Passage de `--direct-io` et `--override-tensor` vers `libllama`.
- `--models-max N` avec un budget global (footprint mesuré par `proc_pid_rusage`, page-ins).
- `MADV_WILLNEED` sur le modèle suivant lors d'une bascule.
- Télémétrie des page-ins exposée dans les timings.
- **Pas de `--cpu-moe` sur Mac.**

**Phase 1**
- Index GGUF en Rust : plages d'octets de chaque couple (couche, expert), soit 3 tranches contiguës.
- Observation du routage via `cb_eval`, échantillonnée (1 token sur N ou une couche sur deux).
- Prédicteur sur une fenêtre de 16 tokens.
- `MADV_WILLNEED` sur les experts prédits, `MADV_RANDOM` sur la zone des experts.

**Phase 2**
- Pools de slots `[n_embd, n_ff, C]` par couche dans des buffers Metal partagés (zéro copie).
- Table expert → slot ; remappage des identifiants avant `ggml_mul_mat_id`.
- Chargement par `pread` `F_NOCACHE` parallèle sur un pool de 4 à 8 threads.
- Sortie top-k non bloquante (petit patch de `llama.cpp`) à la place de `cb_eval`.
- Pré-gating de la couche L+1 à partir de l'état caché de la couche L.

**Phase 3**
- Arbitre mémoire global : les experts des modèles inactifs sont évincés en premier.
- Ordonnancement par affinité de modèle.
- Batching continu multi-slots (absent du serveur Rust) pour regrouper les proposeurs MoA.
- Spéculatif avec brouillon résident pour les denses streamés.
- Cache d'états de prompts borné, avec déversement sur SSD.

> [!TIP]
> Approches publiées proches à étudier avant la phase 2 :
> - *LLM in a flash* (Apple, 2023) : fenêtrage et regroupement des lignes et colonnes en flash ;
> - l'offloading des experts de Mixtral (Eliseev et Mazur, 2023) : cache LRU et préchargement spéculatif ;
> - *Pre-gated MoE* (2024) : routage anticipé d'une couche ;
> - FlexGen (2023) : streaming par couche à gros batch.
>
> Si un contrôle complet des noyaux devient nécessaire, des moteurs 100 % Rust existent (`mistral.rs`, `candle`, `mlx-rs`), au prix de l'écart de performance avec les noyaux Metal de `llama.cpp`.

---

## 10. Limites de l'analyse

- **Localité mesurée sur un seul MoE et 4 prompts** (640 tokens générés). Les prompts MoA réels (longs, multilingues, outillés) peuvent avoir une autre localité. La trace est à refaire sur un échantillon `dev` du harnais avant toute décision.
  - **Mise à jour 2026-10-22 09:30 : fait (§11).** Sur 58 prompts DEV (EN + FR), les taux de succès du cache restent à ±1 point de cette estimation. En revanche, le prefill d'un nouveau prompt coûte +27 %, et les contextes longs dégradent nettement le prefill out-of-core.
- **Modèle de coût simplifié.**
  - Le temps de calcul est supposé constant (49.5 t/s), et les synchronisations GPU par couche nécessaires au chargement à la demande sont ignorées.
  - La colonne « recouvrement » et la colonne Belady sont des **bornes hautes**.
  - Le débit plein de qwen3.8 27B est **estimé**, pas mesuré.
- **Débits SSD mesurés une seule fois**, sur des fichiers froids, avec une charge système concurrente. Avec seulement 20 GiB de disque libre, l'out-of-core doit lire les GGUF existants (lecture seule) et ne pas compter sur le swap.
- Le footprint du benchmark v2 ([`2026-10-21_2358_benchmark_v2_memoire_cpp_vs_rust.md`](../output/2026-10-21_2358_benchmark_v2_memoire_cpp_vs_rust.md)) reste valable : le serveur Rust actuel consomme 0.74 GiB de plus que C++ au chargement de gemma4, à cause de `swa_full` et des 2 slots. La phase 0 corrige d'abord cela.

---

## 11. Complément (2026-10-22 09:30) : trace du routage sur un échantillon DEV du harnais

Résultats bruts : [`2026-10-22_0924_trace_routage_dev_gemma4.json`](../output/2026-10-22_0924_trace_routage_dev_gemma4.json).

**Échantillon** (règle G3 : suites DEV uniquement, aucune suite holdout).
- **58 prompts DEV** entrelacés : les 42 de `pdev42` (anglais, Alpaca décontaminé) et 16 de `family_dev` (français, tâches familiales avec état initial). Les 16 sont tirés par quotas stratifiés, graine 42 : LISTE 4, PRIORITES 3, VACANCES 3, AIDE 4, OPTIMISATION 2.
- **Prompt système E2** de `topo_uspace_weighted_swarm`. Cette architecture sélectionne parmi les réponses sans agrégateur LLM. **Ce que gemma4 reçoit en production est donc exactement « système E2 + énoncé »**, et l'échantillon est représentatif de son trafic réel.
- Les prompts outillés ne sont pas couverts : `family_dev` inclut l'état initial dans l'énoncé, mais pas de schémas d'outils.
- **2 prompts longs** de diagnostic, hors suites : 4 373 et 4 901 tokens tirés du corpus FR déjà utilisé pour les tests de contexte long, l'un avec une question FR, l'autre avec une question EN.
- Génération greedy de 192 tokens au plus, avec arrêt sur EOG : 9 136 tokens décodés pour le DEV, 384 pour les prompts longs.
- Outil : `moe_trace2.c`, avec prefill découpé par lots de 2 048 et ubatch de 512.

**Localité par suite.** Les intervalles sont des IC 95 % bootstrap sur les prompts (2 000 tirages).

| Groupe | Prompts | Tokens de prompt (min / méd. / max) | Experts touchés par le prefill (médiane par couche, sur 128) | Réutilisation du token précédent | Réutilisation sur les 16 derniers tokens |
| :--- | -: | :-: | -: | :-: | :-: |
| Trace initiale (§4) | 4 | 37 / – / 84 | 67 | 44.3 % | 86.1 % |
| **DEV complet** | 58 | 77 / 110 / 397 | **82** | **43.6 %** [42.6–44.8] | **85.1 %** [83.5–86.2] |
| `pdev42` (EN) | 42 | 77 / 95 / 397 | 78 | 43.9 % [42.6–45.5] | 85.2 % [83.2–86.6] |
| `family_dev` (FR) | 16 | 111 / 147 / 159 | 91 | 43.0 % [41.5–44.3] | 84.7 % [82.8–86.2] |
| Prompts longs (diagnostic) | 2 | 4 373 / – / 4 901 | 121 | 42.0 % | 83.9 % |

**Cache d'experts chaud** (serveur en service, trafic DEV entrelacé ; le 1er prompt sert de préchauffage). Succès LRU en décodage ; débit estimé avec le même modèle de coût qu'au §4.

| Experts gardés par couche | Succès LRU, 4 prompts (§4) | **Succès LRU, DEV** [IC 95 %] | `pdev42` / `family_dev` | Prompts longs | t/s `pread` parallèle (DEV) | t/s avec recouvrement (DEV, borne haute) | Streamé par nouveau prompt (DEV) |
| :-: | -: | -: | :-: | -: | -: | -: | -: |
| 32 | 81.4 % | **82.2 %** [81.6–82.8] | 82.3 / 82.0 % | 77.5 % | 17.8 | 27.7 | 8.3 GiB |
| **48** | 90.7 % | **91.5 %** [91.1–91.9] | 91.7 / 90.8 % | 87.6 % | **26.7** | 49.5 | **7.8 GiB** |
| **64** | 95.5 % | **96.2 %** [96.0–96.4] | 96.5 / 95.4 % | 94.2 % | **35.8** | 49.5 | 6.7 GiB |
| 96 | 99.1 % | 99.2 % [99.2–99.3] | 99.3 / 99.0 % | 99.3 % | 45.9 | 49.5 | 2.3 GiB |

Avec un cache de 48 experts par couche, l'optimum de Belady passe de 95.3 % à 95.8 % sur le DEV.

**Ce que l'échantillon DEV confirme ou change :**

1. **Le décodage confirme la trace initiale.** La localité est une propriété du modèle plus que des 4 prompts :
   - les taux de succès LRU sont à ±1 point de l'estimation initiale, avec des IC étroits ;
   - la table de coût du §4 tient : **26.7 t/s à 48 experts par couche** (25.5 estimé), 35.8 t/s à 64.
   - Le français est légèrement moins local : 90.8 % contre 91.7 % à 48, soit −1 point, avec des IC disjoints de justesse ([90.3–91.3] contre [91.3–92.2]).
2. **Un ensemble chaud statique ne se transfère pas d'une suite à l'autre.** À 48 experts par couche, la couverture est la suivante :

   | Ensemble appris sur | Testé sur | Couverture |
   | :--- | :--- | -: |
   | `family_dev` (sans le prompt testé) | `family_dev` | 82.7 % |
   | `pdev42` (anglais) | `family_dev` (français) | **51.1 %** |
   | `family_dev` | `pdev42` | 52.8 % |
   | Tout le DEV | Prompts longs | 59.6 % |

   Un LRU dynamique reste à ~91 % sur les deux suites. **Conclusion pour la conception :**
   - épingler seulement les tenseurs non experts (`--mlock-hot`, phase 0) ;
   - laisser les experts à un cache dynamique ;
   - ne jamais figer un ensemble d'experts « chaud » calibré sur une suite.
3. **Le prefill coûte plus cher que prévu.** Les prompts DEV, avec le prompt système, touchent 82 experts par couche au lieu de 67. Il faut donc streamer **7.8 GiB par nouveau prompt** à 48 experts par couche (6.25 GiB estimés au §4), soit **≈1.9 s de TTFT supplémentaire** à 4.1 GiB/s. `family_dev` en demande 1.2 GiB de plus que `pdev42` (8.8 contre 7.6 GiB).
4. **Les contextes longs sont le vrai point faible de l'out-of-core.** Deux effets se combinent :
   - en décodage, le succès tombe à 87.6 % à 48 experts par couche, soit 22 t/s estimés au lieu de 26.7 ;
   - en prefill, chaque ubatch de 512 tokens touche ~95 experts par couche, et le cache est entièrement renouvelé à chaque ubatch.

   Volume streamé en prefill pour un prompt de ~4.6 k tokens, avec 48 experts par couche gardés :

   | `n_ubatch` | Experts touchés par ubatch (médiane par couche) | Volume streamé | Durée d'E/S à 4.1 GiB/s |
   | -: | -: | -: | -: |
   | 512 (défaut) | 95 | **93 GiB** | **22.7 s** |
   | 1 024 | 104 | 53 GiB | 12.8 s |
   | 2 048 | 113 | 33 GiB | 8.0 s |
   | 4 096 | 121 | 22 GiB | 5.4 s |

   Le prefill en mémoire du même prompt prend ~7.8 s (597 t/s mesurés sur 6 k tokens). **Règle de conception pour la phase 2 :**
   - en prefill out-of-core, maximiser `n_ubatch` et streamer chaque expert une fois par ubatch (couche par couche) ;
   - ou garder résidents les modèles qui servent des contextes longs.

**Effet sur la feuille de route (§9).**
- La phase 2 reste justifiée pour le **décodage** de prompts courts ou moyens, le cas de l'essaim MoA.
- Le **prefill de contextes longs** doit devenir un critère d'admission : un modèle out-of-core ne doit pas recevoir de prompts de plus de ~2 k tokens sans `n_ubatch` élevé.
- La phase 0 est réalisée et mesurée dans un rapport séparé.
