# Rust v4 vs C++ : consommation de ressources complète et optimisations implémentées

**Date**: 2026-10-22 11:14

> Suite de [la Phase 0](../output/2026-10-22_0945_phase0_rust_benchmark_faisabilite_moe.md). Demande : « Donne moi une vision complète de la consommation de ressource de rust vs cpp. Implémente ce qu'il manque dans rust pour améliorer les perf. »
> Résultats bruts : [benchmark ressources](../output/2026-10-22_1120_benchmark_ressources_cpp_vs_rust_v3_v4.json) et [tests fonctionnels v4](../output/2026-10-22_1124_rust_v4_tests_fonctionnels.json).

## Résumé

- **Ce qui manquait au Rust (v3) et qui est maintenant implémenté (v4)** :
  - un moteur (thread dédié) par modèle chargé ;
  - le batching continu entre slots (`-np N`) ;
  - un cache de prompts en RAM (`--cache-ram`) ;
  - les checkpoints SWA (`--ctx-checkpoints`), même logique que llama-server ;
  - la tokenisation hors moteur ;
  - l'annulation d'un flux SSE quand le client se déconnecte ;
  - une graine reproductible après redémarrage ;
  - la correction d'un biais de mesure (`prompt_ms` / `predicted_ms`).
- **Mono-flux** : rien ne change, et le C++ ne fait pas mieux. Le débit est identique (50,5 / 50,7 / 50,7 t/s pour C++ / v3 / v4). Sorties gloutonnes v3 = v4 sur 4/4 prompts courts.
  - Par token, le Rust consomme **6 % d'énergie CPU en moins** (6,3 contre 6,7 mJ).
  - Il consomme aussi **3 % de temps GPU en moins** (19,6 contre 20,2 ms).
  - Il a **2 fois moins de réveils** (2,9 contre 5,9).
- **Concurrence** : v4 dépasse maintenant le C++.
  - 4 clients simultanés sur gemma4 : **81,2 t/s agrégés contre 65,8 pour le C++** (et 47,3 pour la v3, qui sérialisait). Accélération ×1,71 contre ×1,43.
  - 3 modèles en parallèle : 89,6 t/s contre 87,2 (C++) et 77,8 (v3).
- **Retour sur un long document** (gemma4, fenêtre glissante SWA) : **53 ms avec v4 contre 2,8 s pour le C++ et 9,8 s pour la v3**. Grâce aux checkpoints, seuls 4 tokens sont recalculés.
- **Le prix de ces gains est de la mémoire** :
  - v4 culmine à 1,53 GiB d'empreinte avec 3 modèles, contre 0,73 GiB pour la v3 et 1,87 GiB pour le C++ ;
  - avec `--cache-ram 0 --ctx-checkpoints 0`, v4 retrouve l'empreinte de la v3.
- **Le Rust reste nettement plus sobre que le C++ au repos et en structure** :
  - un seul processus contre un routeur et un enfant par modèle ;
  - 5 à 8 threads contre 45 à 95 ;
  - 135 réveils par seconde contre 548 avec 3 modèles ;
  - 5,8 MiB de binaire et de bibliothèques contre 17,3 MiB.
- **Où le C++ reste meilleur** :
  - l'isolation des modèles (un plantage n'emporte qu'un enfant) ;
  - les fonctions absentes du Rust : multimodal, grammaires, outils, décodage spéculatif, embeddings ;
  - un chargement de modèle qui ne bloque pas les autres requêtes (le Rust charge sous le verrou global) ;
  - un peu moins de mémoire que v4 après le scénario de cache (1,06 contre 1,32 GiB). Une partie de cet écart vient de la différence de budget de cache.

## 1. Ce qui a été implémenté (v4)

| Brique | Où | Effet |
| :--- | :--- | :--- |
| Moteur par modèle | [engine.rs](../rust_llama_server/src/engine.rs) (`spawn_engine`, `engine_main`) | Chaque modèle chargé a son thread, qui possède le contexte llama. Le verrou global ne sert plus qu'à résoudre le modèle et à appliquer la politique LRU, jamais pendant une génération. Les requêtes vers des modèles différents tournent donc en parallèle. |
| Batching continu | `engine_main` étapes 3 à 5 | Chaque pas fait **un seul** `llama_decode`, qui contient 1 token par séquence en décodage plus des morceaux de prefill. Ces morceaux sont plafonnés à 512 tokens si d'autres séquences décodent. L'admission se fait en FIFO dans les slots libres. |
| Cache de prompts RAM | `PromptCache` | Avant d'écraser un slot, son état KV est sauvegardé avec `llama_state_seq_get_data_ext`, puis restauré si une requête partage un plus long préfixe. Budget LRU de 2 GiB par défaut (`--cache-ram MiB`, `--cache-min-tokens`). |
| Checkpoints SWA | `make_checkpoint`, `reusable`, `checkpoint_bounds` | État partiel (couches SWA seulement, `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`) pris pendant le prefill. Les frontières sont le début du dernier message utilisateur, puis 4 + n_ubatch et 4 tokens avant la fin : ce sont les règles de llama-server ([server-context.cpp](../llama.cpp/tools/server/server-context.cpp)). Pas de checkpoint en dessous de 256 tokens. 8 par slot au maximum (`--ctx-checkpoints`). Les checkpoints sont conservés dans les entrées du cache RAM. |
| Tokenisation hors moteur | [main.rs](../rust_llama_server/src/main.rs) (`tokenize_with`, `acquire_model`) | `/tokenize` et `/detokenize` lisent le vocabulaire directement dans le thread HTTP (1,2 ms pendant une génération), au lieu d'attendre le verrou. |
| Garde « en vol » | `InflightGuard`, `EngineStats::busy` | Un modèle qui a des requêtes en attente n'est jamais évincé. Le compteur est incrémenté sous le verrou global, donc il n'y a pas de course avec l'éviction LRU. |
| Annulation | `sample_and_process` | Si le client SSE se déconnecte, le slot est libéré au token suivant. |
| Graine | [c_shim.c](../rust_llama_server/src/c_shim.c) (`rs_llama_sample_fast`) | Le générateur ne dépend plus de l'adresse des logits : même graine, même sortie, même après redémarrage. Sans graine, la valeur reste 42 comme en v3 (les clients du dépôt n'en envoient pas). Une graine négative donne un tirage aléatoire (convention `-1` de llama-server). |
| Mesure honnête | `engine_main` étape 5 | `llama_decode` est asynchrone sur Metal. On synchronise désormais avant d'horodater la fin du prefill. Sans cela, le temps GPU du prefill comptait dans `predicted_ms`, ce qui faisait croire à tort à un décodage 3 à 10 % plus lent. |
| Gestionnaire ADK | [llama_server_manager.py](../local_llm_adk/inference/llama_server_manager.py) | Nouvelles variables `LLAMA_PARALLEL` (`-np`, 1 par défaut, donc comportement inchangé) et `LLAMA_CACHE_RAM`, valables pour les deux moteurs. |

```mermaid
flowchart LR
    C["Clients HTTP<br/>ADK, MoA, bench"] --> H["Threads HTTP<br/>1 par connexion"]
    H -->|"verrou global bref :<br/>résolution + LRU + budget"| R["Registre des modèles<br/>--models-max, --mem-budget-mib"]
    H -->|"tokenize / detokenize<br/>vocab en lecture seule"| V["Vocabulaire du modèle"]
    R --> E1["Moteur gemma4<br/>thread dédié"]
    R --> E2["Moteur gemma3n<br/>thread dédié"]
    R --> E3["Moteur qwen2.5<br/>thread dédié"]
    E1 --> B["Batching continu<br/>1 llama_decode par pas<br/>N slots -np"]
    B --> K["KV unifié q8_0<br/>+ checkpoints SWA"]
    K <--> P["Cache de prompts RAM<br/>--cache-ram 2 GiB"]
    E1 -.->|"canal mpsc :<br/>Started / Delta / Done"| H
```
![Architecture v4 (rendu Mermaid)](../output/2026-10-22_1114_rust_v4_ressources_vs_cpp_architecture_v4_mermaid.png)
![Architecture v4 (infographie)](../output/2026-10-22_1114_rust_v4_ressources_vs_cpp_architecture_v4_infographic.jpg)

## 2. Validation fonctionnelle (build finale sauf mention)

| Test | Résultat |
| :--- | :--- |
| T1 parité gloutonne v3/v4, 4 prompts, `-np 1` | **4/4 sorties identiques**. Débit 50,7 à 52,9 t/s contre 47,6 à 52,5 (une valeur basse isolée). |
| T1 graines | Graine 1234 : sortie identique après redémarrage (2/2). Sans graine : identique. `seed=-1` : sortie différente à chaque appel. |
| A/B décodage ABAB, 3 × 256 tokens par manche | Avant le correctif d'horodatage : v4 48,7 contre v3 50,5 t/s (artefact). **Après : v4 50,6 contre v3 50,4 t/s.** |
| T5 streaming | SSE 200, 48 morceaux, `[DONE]`, TTFT 132 ms, texte identique au non-stream. La déconnexion après 3 morceaux donne `cancelled=1` et `active=0`. |
| T6 tokenisation pendant une génération | 1,2 ms (tokenize), 0,4 ms (detokenize), aller-retour exact. |
| T7 éviction, `--models-max 1` | gemma4 est occupé quand qwen est demandé. gemma4 n'est pas évincé : dépassement temporaire, 2 modèles, 0 éviction. qwen répond en 1,07 s pendant que gemma4 génère (8,2 s). La requête suivante (gemma3n) évince les deux modèles devenus libres. |
| T8 erreurs | Dépassement de contexte : 400 `exceed_context_size_error` (aussi en stream). Messages vides : 400. |
| T4 cache + checkpoints, gemma4 `-np 1` | Doc A (5,9 k tokens), puis doc B (le slot est écrasé), puis doc A avec **une autre question** : 518 tokens recalculés, **1,03 s contre 9,7 s**. Retour au doc B : 4 tokens, **48 ms contre 3,3 s**. Tour de suivi (continuation) : 196 ms. |
| Exactitude de la réutilisation | Réutilisation gloutonne et recalcul complet donnent des réponses équivalentes et cohérentes, mais pas toujours au caractère près. Preuve que l'écart est numérique et non logique (diagnostic) : v4 sans checkpoints = v3 au caractère près ; le seul découpage du prefill aux frontières de checkpoint, sans aucun cache, change le texte après 75 caractères. llama-server a la même propriété, puisqu'il découpe aux mêmes positions. |
| Fuite mémoire | Aucune : empreinte v4 de 497,5 à 498,3 MiB sur 8 × 256 tokens (v3 : de 496,5 à 497,2). |
| T2 / T3, build intermédiaire (temps murs) | 4 requêtes `-np 4` : 7,96 s en séquentiel, 4,70 s en simultané (×1,69), sorties 4/4 identiques. 3 modèles : ×1,17 contre ×1,03 en v3. Requête courte qwen pendant une génération gemma4 : 34 ms. |

## 3. Vision complète des ressources : C++ / Rust v3 / Rust v4

**Méthode** : [bench_resources.py](../output/2026-10-22_1120_benchmark_ressources_cpp_vs_rust_v3_v4.json) (script `scratch/bench_resources.py`).

- **Lancement** : via le gestionnaire ADK, dans sa configuration réelle : `-c 8192`, `-t/-tb 8`, `-fa on`, KV q8_0, `--jinja`, `--models-preset`, `--reasoning off`.
- **Valeurs par défaut de chaque moteur** :
  - C++ : `--cache-ram` 8192 MiB et 32 checkpoints par slot ;
  - v4 : 2048 MiB et 8 checkpoints ;
  - v3 : ni cache ni checkpoints.
- **Compteurs**, sommés sur tous les processus du moteur (routeur + enfants pour le C++) :
  - `proc_pid_rusage(RUSAGE_INFO_V6)` : CPU, énergie CPU, instructions, réveils, disque, empreinte ;
  - `proc_pidinfo` : threads ;
  - **temps GPU par processus** : `accumulatedGPUTime` des clients `AGXDeviceUserClient` d'ioreg, lisible sans droits root.
- **Deux runs** :
  - run A : `-np 1`, `--models-max 3`, ordre C++ → v3 → v4 ;
  - run B : `-np 4`, `--models-max 1`, ordre inverse.
- **Contexte machine** : swap stable à 3 955 MiB pendant toute la mesure, 16,9 GiB de disque libre au départ.

### 3.1 Mémoire, threads, processus (run A)

Empreinte = `phys_footprint` (mémoire anonyme ; les pages du GGUF projeté, partagées et évictables, n'y figurent pas).

| Étape | C++ : MiB / threads / proc. | v3 | v4 |
| :--- | ---: | ---: | ---: |
| repos sans modèle | 21 / 20 / 1 | 19 / 4 / 1 | 19 / 4 / 1 |
| gemma4 chargé | 467 / 45 / 2 | 495 / 4 / 1 | 497 / 5 / 1 |
| après décodage (3 × 256) | 509 / 45 / 2 | 495 / 4 / 1 | 567 / 6 / 1 |
| après prefill 6 k | 643 / 45 / 2 | 521 / 4 / 1 | 806 / 6 / 1 |
| après scénario cache | 1 060 / 45 / 2 | 523 / 5 / 1 | 1 318 / 6 / 1 |
| 3 modèles chargés | 1 365 / 94 / 4 | 731 / 5 / 1 | 1 522 / 8 / 1 |
| **pic d'empreinte (fin)** | **1 871** | **733** | **1 534** |

- **Écart v3 / v4** : pas de fuite (test dédié : empreinte plate sur 2 048 tokens). Il correspond au cache et aux checkpoints, comme prévu.
  - +70 MiB après décodage : le cache a gardé la génération précédente (prompt + réponse) quand la requête suivante l'a tronquée.
  - +240 MiB après le prefill de 6 k tokens : deux checkpoints SWA d'environ 106 MiB chacun, plus le cache.
  - Fin du run : le moteur gemma4 de v4 tient 792 MiB de cache (4 entrées).
  - Le C++ suit la même logique avec des budgets plus larges.
- **Mémoire GPU système** (« In use system memory ») : identique pour les trois moteurs, à environ ±20 MiB près. Elle vaut +16,6 GiB avec gemma4 et +21,6 GiB avec 3 modèles. Ce sont les mêmes poids projetés.

### 3.2 Repos, chargement, démarrage

| Mesure | C++ | v3 | v4 |
| :--- | ---: | ---: | ---: |
| CPU / réveils au repos, sans modèle | 0,05 % / 135 /s | 0,05 % / 135 /s | 0,05 % / 135 /s |
| CPU / réveils au repos, gemma4 chargé | 0,11 % / 273 /s | 0,08 % / 135 /s | 0,31 % / 149 /s |
| CPU / réveils au repos, 3 modèles | 0,25 % / 548 /s | 0,09 % / 135 /s | 0,10 % / 135 /s |
| Démarrage jusqu'à `/health` | 494 ms | 496 ms | 500 ms |
| Chargement gemma4 à chaud (run B) | 1 906 ms | 1 373 ms | 1 381 ms |
| Chargement gemma4, CPU / énergie CPU (run A) | 1 736 ms / 6,5 J | 1 210 ms / 4,3 J | 1 173 ms / 4,4 J |
| Exécutable / avec dylibs locales | 49 KiB / 17,3 MiB (9 bibliothèques) | 696 KiB / 5,7 MiB (6 bibliothèques) | 773 KiB / 5,8 MiB |

- Le C++ paie un processus enfant par modèle : environ 20 threads, environ 135 réveils par seconde et environ 1 mW par processus au repos. Il lance aussi ce processus à chaque chargement (+530 ms).
- Le chargement du run A n'est pas comparable : le C++, passé en premier, a lu 3 982 MiB sur disque (cache de pages partiellement froid), contre 0 pour les moteurs Rust. Seul le run B, à chaud, est retenu.

### 3.3 Décodage et prefill (gemma4, mono-flux)

| Mesure | C++ | v3 | v4 |
| :--- | ---: | ---: | ---: |
| Débit de décodage (médiane, t/s) | 50,52 | 50,65 | 50,69 |
| CPU ms / token | 1,535 | 1,398 | 1,453 |
| **GPU ms / token** | **20,19** | 19,58 | 19,56 |
| Énergie CPU mJ / token | 6,73 | 6,31 | 6,30 |
| Instructions CPU (M) / token | 20,9 | 20,4 | 20,5 |
| Réveils / token | 5,93 | 2,85 | 2,88 |
| GPU occupé pendant le décodage | 96,9 % | 97,1 % | 96,9 % |
| Prefill 6 k (t/s) | 606,6 | 610,4 | 606,0 |
| Prefill : GPU ms / token de prompt | 1,850 | 1,839 | 1,852 |

- Le décodage est **lié au GPU à 97 %** sur les trois moteurs, ce qui explique le débit identique.
- Le C++ dépense 3 % de GPU, 6 % d'énergie CPU et 2 fois plus de réveils par token. C'est le coût du saut de proxy routeur → enfant et d'une pile serveur plus lourde.
- Le prefill est le même partout, au bruit près.

### 3.4 Concurrence et réutilisation : là où la v4 change la donne

| Scénario | C++ | v3 | v4 |
| :--- | ---: | ---: | ---: |
| 4 clients gemma4 `-np 4` : séquentiel puis simultané (s) | 8,10 → 5,67 | 7,85 → 7,89 | 7,86 → **4,59** |
| ↳ accélération / débit agrégé | ×1,43 / 65,8 t/s | ×0,99 / 47,3 t/s | **×1,71 / 81,2 t/s** |
| ↳ GPU ms / token, CPU ms / token | 14,5 / 1,56 | 20,6 / 1,44 | **12,0 / 0,59** |
| ↳ empreinte (MiB) | 1 045 | 820 | 820 |
| 3 modèles × 128 tokens : séquentiel puis simultané (s) | 3,59 → 3,03 | 3,51 → 3,40 | 3,46 → **2,95** |
| ↳ débit agrégé | 87,2 t/s | 77,8 t/s | **89,6 t/s** |
| Doc B puis retour au doc A (5,96 k tokens) : tokens recalculés | 1 524 | 5 963 | **4** |
| ↳ prefill du retour (ms) / durée du scénario (s) | 2 786 / 7,68 | 9 752 / 14,54 | **53 / 4,95** |

- **`-np 4`** :
  - le batching continu de v4 répartit le coût des poids MoE sur 4 séquences (12 ms GPU par token contre 20 en mono-flux) ;
  - la v3 sérialisait tout ;
  - le C++ batche aussi, mais avec `-np 4` il désactive le KV unifié (4 flux de 2 048 cellules, contre 8 192 partagées en v4), et il garde le saut de proxy.
- **Retour sur un document** : le C++ n'a retrouvé qu'un checkpoint à 4 439 tokens. Cela tient probablement à ses règles d'espacement et à l'intégration de son cache RAM ; la cause n'est pas vérifiée. v4 a restauré l'entrée du doc A et son checkpoint à « fin − 4 ».

## 4. Bilan : qui gagne où

| Domaine | Gagnant | Pourquoi |
| :--- | :--- | :--- |
| Débit mono-flux (décodage, prefill) | égalité | lié au GPU (97 %) |
| Énergie et instructions CPU par token, réveils | Rust (−6 % d'énergie, réveils ÷2) | pas de proxy routeur → enfant |
| Structure au repos (processus, threads, réveils) | Rust | 1 processus, 4 à 8 threads, contre 1 + N processus et 45 à 95 threads |
| Mémoire, configuration minimale | **v3** (ou v4 avec `--cache-ram 0 --ctx-checkpoints 0`) | ni cache ni checkpoints : 733 MiB au pic avec 3 modèles |
| Mémoire, configuration par défaut | v4 < C++ au pic (1,53 contre 1,87 GiB), mais v4 > C++ après le scénario de cache (1,32 contre 1,06 GiB) | budgets de cache différents (2 GiB / 8 ckpts contre 8 GiB / 32 ckpts) |
| Requêtes simultanées, même modèle | **v4** (81 contre 66 t/s) | batching continu + KV unifié |
| Requêtes simultanées, modèles différents | v4 ≈ C++ | un thread par modèle, comme un processus par modèle |
| Retour sur un long contexte (SWA) | **v4** (53 ms contre 2,8 s) | entrées de cache + checkpoints |
| Chargement à chaud | Rust (−28 %) | pas de processus enfant à lancer |
| Isolation et robustesse | **C++** | un plantage n'emporte qu'un enfant ; v4 partage un processus |
| Fonctions | **C++** | multimodal (mtmd), grammaires, appels d'outils, décodage spéculatif et embeddings sont absents du Rust |
| Chargement sans bloquer les autres modèles | **C++** | v4 charge sous le verrou global : les admissions vers d'autres modèles attendent la fin du chargement (≈ 1,4 s à chaud) |

## 5. Limites et biais

- **Une seule passe par phase** pour le benchmark de ressources. Les écarts de moins de 3 % (CPU et GPU par token, prefill) sont à la limite du bruit. Les écarts de concurrence et de cache, de 20 % à 50 fois, sont hors bruit.
- **Énergie** : CPU seulement (`ri_energy_nj`). L'énergie GPU n'est mesurable qu'avec `powermetrics`, qui exige root. Le temps GPU par processus, lui, est mesuré.
- **Chargement du run A** biaisé contre le C++ (page cache froid). Seul le run B, à chaud, est retenu.
- **Exactitude** : la réutilisation (slot, cache, checkpoint) n'est pas identique au bit près à un recalcul complet. C'est un effet numérique du découpage, partagé avec llama-server, et les réponses restent équivalentes.
- **T2 / T3** ont été mesurés sur une build intermédiaire. Les chiffres de concurrence qui font foi sont ceux du §3.4 (build finale, via le gestionnaire).
- **Un seul modèle SWA testé** (gemma4). Les checkpoints sont inactifs sur les modèles sans fenêtre glissante (qwen2.5, gemma3n), où la réutilisation de préfixe suffit.

## 6. Ce qui reste à faire

1. **Charger hors du verrou global.** Le moteur chargerait lui-même son modèle et signalerait la fin du chargement ; les autres modèles continueraient de servir pendant ce temps.
2. **Compter le cache RAM et les checkpoints dans `--mem-budget-mib`.** Aujourd'hui le budget LRU ne voit que les poids et le surcoût du KV.
3. **Décodage spéculatif n-gram.** Il demande `n_outputs_max = slots × (k + 1)` et une vérification par lot.
4. **Équité du prefill entre slots.** Les morceaux sont attribués par indice de slot et non par ancienneté.
5. **Préparer la requête (template + tokenisation) dans le thread HTTP.** Cela retirerait quelques millisecondes au moteur à chaque admission.
6. **Utilisation dans le dépôt** : `LLAMA_PARALLEL=4` permet aux architectures qui interrogent en parallèle (ThreadPoolExecutor) de profiter du batching avec les deux moteurs, sans changer `moa_bench.py`.

## 7. Fichiers et reproduction

- Code :
  - [engine.rs](../rust_llama_server/src/engine.rs) : nouveau, moteur, cache, checkpoints ;
  - [main.rs](../rust_llama_server/src/main.rs) : handlers par canal, CLI `--cache-ram`, `--cache-min-tokens`, `--ctx-checkpoints`, `/v1/engine` ;
  - [c_shim.c](../rust_llama_server/src/c_shim.c) : batch multi-séquences, `logits_idx`, graine ;
  - [llama_server_manager.py](../local_llm_adk/inference/llama_server_manager.py) : `LLAMA_PARALLEL`, `LLAMA_CACHE_RAM`.
- Résultats :
  - [ressources C++ / v3 / v4](../output/2026-10-22_1120_benchmark_ressources_cpp_vs_rust_v3_v4.json) ;
  - [tests fonctionnels v4](../output/2026-10-22_1124_rust_v4_tests_fonctionnels.json) : smoke T1–T8, A/B ABAB, diagnostic des checkpoints, test de fuite.
- Scripts (dossier scratch de la conversation, non versionnés) : `bench_resources.py`, `res/summarize_resources.py`, `phase0/smoke_v4.py`, `phase0/ab_decode.py`, `phase0/diag_ckpt.py`, `phase0/leak_check.py`, `phase0/prof_decode.py`.
- Construction :
  - `cargo build --release --manifest-path rust_llama_server/Cargo.toml` ;
  - lancement par le gestionnaire avec `LLAMA_SERVER_ENGINE=rust`, et au besoin `LLAMA_PARALLEL=4` et `LLAMA_CACHE_RAM=<MiB>` ;
  - `GET /v1/engine` expose par modèle : requêtes en vol, slots actifs, taille moyenne de batch, cache (entrées, MiB, sauvegardes, restaurations) et checkpoints (créés, restaurés, MiB vivants).
