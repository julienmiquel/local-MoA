# Phase 0 du serveur Rust : implémentation, benchmark contre C++ et faisabilité des MoE « 64 Go »
**Date**: 2026-10-22 09:45

Ce rapport fait suite à l'[analyse out-of-core](../output/2026-10-22_0021_analyse_out_of_core_rust.md) (§9, phase 0) et au [benchmark v2](../output/2026-10-21_2358_benchmark_v2_memoire_cpp_vs_rust.md).

**Données**
- Benchmark principal : [`2026-10-22_0929_benchmark_phase0_cpp_vs_rust.json`](../output/2026-10-22_0929_benchmark_phase0_cpp_vs_rust.json).
- Débit entrelacé : [`2026-10-22_0936_benchmark_phase0_debit_entrelace.json`](../output/2026-10-22_0936_benchmark_phase0_debit_entrelace.json).
- Tests complémentaires et faisabilité : [`2026-10-22_0945_phase0_tests_complementaires_faisabilite.json`](../output/2026-10-22_0945_phase0_tests_complementaires_faisabilite.json).
- La trace de routage sur l'échantillon DEV (demande 1) est au **§11** du rapport out-of-core.

**Moteurs comparés**

| Nom | Description |
| :--- | :--- |
| `cpp` | `llama-server` C++, mode routeur |
| `rust_v2` | Serveur Rust avant la phase 0 (copie du binaire) |
| `rust_v3` | Serveur Rust avec la phase 0 ([`main.rs`](../rust_llama_server/src/main.rs), [`c_shim.c`](../rust_llama_server/src/c_shim.c)) |

Configuration commune, passée par le gestionnaire ADK : gemma4 26B-A4B UD-Q4_K_M, `-c 8192 -np 1 -fa on -ctk/-ctv q8_0`.

## 1. Synthèse

| Demande | Résultat |
| :--- | :--- |
| 1. Trace de routage sur un échantillon DEV | **Faite** : 58 prompts DEV (42 `pdev42` EN + 16 `family_dev` FR) et 2 prompts longs. **Le décodage confirme la trace initiale** : succès LRU à ±1 point, 91.5 % à 48 experts par couche. **Le prefill est 27 % plus cher**. **Un contexte long rend le prefill out-of-core prohibitif** avec `n_ubatch` = 512 : 93 GiB streamés pour 4.6 k tokens, contre 22 GiB avec 4 096. Détail au §11 du rapport out-of-core. |
| 2. Phase 0 | **Réalisée** : les 7 points de la feuille de route, une découverte (`n_outputs_max`) et 2 correctifs (§2). |
| 3. Benchmark | Voir le tableau ci-dessous et le §3. |
| 4. Modèles « 64 Go » | **Seul Qwen 3.6 35B-A3B est testable ici, et seulement après avoir libéré du disque** (Q4 = 20.6 GiB, pour 16 GiB libres). Qwen3-Coder-Next ne passe qu'en 3 bits (≤ 32 GiB). Les quatre autres ne tiennent pas (§4). |

Principaux résultats du benchmark (demande 3) :

| Indicateur | `cpp` | `rust_v2` | **`rust_v3`** |
| :--- | ---: | ---: | ---: |
| Footprint après chargement de gemma4 | 374 MiB | 1 199 MiB | **410 MiB** (−789 MiB contre v2) |
| Footprint en fin de charge (36 requêtes + contexte long de 6 k) | 1 562 MiB (pic 1 641) | 1 236 MiB | **524 MiB**, stable |
| Décodage stable, 3 manches entrelacées | 49.48 t/s | 49.57 t/s | **49.92 t/s** (à égalité) |
| Parité avec C++, cache chaud (8 tâches) | — | 7/8 identiques | 7/8 identiques ; **8/8 identiques à v2** |
| 2e tour multi-modèles (3 modèles, `--models-max 3`) | 616 ms | 2 978 ms (rechargements) | **226 ms** |
| Prompt de 7 363 tokens + `max_tokens` 1 600 | répond « BANANE » | tronque la fin et répond hors sujet | **répond « BANANE »** |
| Bascule vers un modèle froid de 4.3 GiB | 3 488 ms | 3 142 ms | 3 214 ms, ou **598 ms** si `/v1/prefetch` a tourné pendant la génération précédente |

> [!IMPORTANT]
> **C++ reste meilleur sur plusieurs points, inchangés par la phase 0 :**
> - grammaires GBNF, `tools` et graine aléatoire par défaut ;
> - restauration de checkpoints SWA et rollback des modèles hybrides SSM, alors que Rust recalcule tout ;
> - plusieurs slots servis en parallèle (batching continu).
>
> Avec un seul slot (`-np 1`), Rust perd aussi l'avantage des 2 slots de la v2 : une requête courte après un document long recalcule son prompt (185–250 ms au lieu de 20–32 ms). **`-np 2` le rétablit pour +105 MiB** (§3.5).

---

## 2. Ce que la phase 0 implémente

| Point de la feuille de route | Implémentation | Effet mesuré |
| :--- | :--- | :--- |
| `--swa-full off` | Défaut `off`, comme `llama.cpp` ; `--swa-full on` reste possible. Réutilisation du préfixe **sensible à la fenêtre SWA**, avec la même règle que `llama-server` : recalcul complet si `pos_min > max(0, lcp − n_swa)`. La cause du recalcul est exposée dans `kv_reset_reason`. | KV SWA : 850 → 159 MiB. Après un prompt de 5 963 tokens, une requête sur le même document réutilise 5 941 tokens en 152 ms. |
| `-np N` | Slots dans un `Vec<KvSlot>` (1 à 8), `n_seq_max = N`. Éviction des autres slots généralisée à N. | Défaut 1, comme le gestionnaire ADK qui passe `-np 1`. |
| *Découverte* : `n_outputs_max` | Fixé à N slots, comme `server_n_outputs_max` de `llama-server` : le moteur ne lit que les logits du dernier token. | Tampon de calcul Metal **523 → 115.6 MiB réservés**. Effet nul sur le footprint (pages jamais écrites). |
| `mlock` sélectif | `--mlock-hot` : lecteur d'en-tête GGUF en Rust, projection `MAP_SHARED` du même fichier et `mlock` des plages non `_exps`. Ce sont les mêmes pages physiques que le `mmap` de `libllama`. | gemma4 : **2 459 MiB épinglés** (61 plages, 140 ms). Wired 2 460 MiB, footprint inchangé (498 MiB), décodage 49.4 t/s. |
| `--direct-io`, `--override-tensor` | `rs_llama_load_model_ex` transmet `use_direct_io`, `tensor_buft_overrides` (`regex=BUFT`, résolu par le registre `ggml`, comme `common/arg.cpp`), `use_extra_bufts` (`--repack`, défaut `off`), `--mlock` et `--no-mmap`. | `-ot exps=CPU` : 30.1–30.9 t/s, footprint 497 MiB sans copie de repack. `--direct-io` : `llama.cpp` répond « direct I/O is not available, using mmap » sur macOS, donc **sans effet sur Mac**. |
| `--models-max N` avec budget global | LRU sur `Vec<LoadedModel>` et budget `--mem-budget-mib` (défaut : 60 % de la RAM, soit 29 491 MiB). Chaque modèle est estimé à sa taille de fichier plus le surcoût anonyme mesuré au chargement. Les évictions sont journalisées et renvoyées au client. | 3 modèles résidents, 2e tour en 226 ms (§3.6). |
| `MADV_WILLNEED` sur le modèle suivant | **Remplacé par `POST /v1/prefetch`**, une lecture parallèle (4 × 8 MiB) hors du verrou global. Sur un fichier froid de 4.4 GiB, `MADV_WILLNEED` atteint 1.1 GiB/s, contre 2.3 GiB/s en `pread` parallèle (3.0 GiB/s sur gemma3n). | Bascule vers un modèle froid : 3.1 s → **0.6 s** (§3.7). |
| Télémétrie des page-ins | `rust_engine` expose `pageins`, `footprint_mib`, `peak_footprint_mib`, `n_seq_slots`, `swa_full`, `kv_reset_reason`, `models_loaded`, et `load` (durée, page-ins, résidence du fichier avant chargement, modèles évincés). `GET /v1/engine` donne l'état complet. | — |
| Pas de `--cpu-moe` sur Mac | `--cpu-moe` et `--n-cpu-moe` sont ignorés avec un avertissement chiffré. `-ot` reste disponible. | — |

**Correctifs ajoutés** (hors phase 0) :
- **Troncature de la fin des prompts longs** : la v2 coupait la fin d'un prompt de plus de `n_ctx − max_tokens − 32` tokens, et donc la question elle-même. Comme `llama.cpp`, la v3 renvoie maintenant **HTTP 400 `exceed_context_size_error`** si le prompt ne tient pas, et **plafonne `max_tokens`** au contexte restant.
- **Test de résidence échantillonné** : un `mincore` complet sur 16 GiB ajoutait ~0.2 s au chargement (v3 en 1 610 ms contre 1 390 ms pour v2 pendant le benchmark). La v3 lit désormais des fenêtres de 1 MiB tous les 64 MiB. Contrôle après correction, 3 manches alternées : **v3 en 1 282 ms, v2 en 1 315 ms**.
- **Résolution des modèles sans verrou** : le premier test de recouvrement montrait que `/v1/prefetch` attendait la fin de la génération en cours, environ 5.4 s, pour résoudre le chemin du modèle. La résolution passe maintenant par un index figé au démarrage.

```mermaid
flowchart TD
    REQ["Requête chat : modèle demandé"] --> RES{"Modèle déjà résident ?"}
    RES -->|oui| TOUCH["LRU : last_used = tick"]
    RES -->|non| ADMIT{"Admission : models_max et budget mémoire"}
    ADMIT -->|dépassement| EVICT["Évince le modèle le moins récemment utilisé"]
    EVICT --> ADMIT
    ADMIT -->|ok| LOAD["Chargement libllama : mmap, -ot, direct-io, repack off, swa_full off, 1 sortie par slot"]
    LOAD --> HOT["Option mlock-hot : tenseurs non experts épinglés"]
    HOT --> TOUCH
    TOUCH --> KV{"Préfixe réutilisable : pos_min inférieur ou égal à lcp moins n_swa ?"}
    KV -->|oui| REUSE["Réutilise le KV jusqu'au préfixe commun"]
    KV -->|non| RESET["Recalcul complet : swa_window_evicted"]
    REUSE --> GEN["Prefill du suffixe puis décodage"]
    RESET --> GEN
    GEN --> TEL["Télémétrie : page-ins, footprint, rapport de chargement"]
    PREF["POST v1 prefetch : modèle suivant"] -.->|"pread parallèle hors verrou"| PC["Cache de pages macOS"]
    PC -.-> LOAD
```

![Diagramme technique Mermaid : chemin d'une requête dans le serveur Rust phase 0](../output/2026-10-22_0945_phase0_rust_benchmark_faisabilite_moe_flux_mermaid.png)

![Infographie 16:9 : admission LRU, cache KV sensible à la fenêtre SWA et préchargement](../output/2026-10-22_0945_phase0_rust_benchmark_faisabilite_moe_flux_infographic.jpg)

---

## 3. Benchmark : `cpp`, `rust_v2` et `rust_v3`

Le harnais est celui du benchmark v2. Le footprint est le `phys_footprint` exact (`proc_pid_rusage`), additionné sur le routeur et l'enfant pour C++.

### 3.1 Mémoire (gemma4)

| Moment | `cpp` | `rust_v2` | `rust_v3` |
| :--- | ---: | ---: | ---: |
| Serveur au repos | 101.6 MiB | 111.2 MiB | 99.6 MiB |
| Après chargement (requête de 4 tokens) | **373.6** | 1 199.3 | **410.3** |
| Après R1 chaud + R1 froid + R3 | 1 012.4 | 1 202.6 | **500.7** |
| Après le contexte long de 6 008 tokens | 1 199.4 | 1 236.0 | **524.0** |
| Fin de la phase gemma4 (pic à vie) | 1 562.2 (1 641.3) | 1 236.1 (1 236.4) | **524.0 (524.8)** |
| Fin des manches de débit (médiane) | 1 013.8 | 1 224.4 | **521.6** |

**Lecture**
- Au chargement, la v3 retrouve le niveau de C++ (+37 MiB) et économise **789 MiB** par rapport à la v2.
- Après la charge, C++ grossit avec son cache de prompts en RAM (`--cache-ram`, 8 GiB par défaut) et ses checkpoints SWA. La v3 reste stable à ~0.5 GiB, soit **−1.0 GiB contre C++ en fin de phase**.

> [!NOTE]
> Le footprint varie d'environ 90 MiB selon le mode de lancement. Lancée directement (tests §3.5), la v3 mesure 497 MiB après chargement, contre 410 MiB via le gestionnaire ADK. Les comparaisons ci-dessus utilisent toutes le même harnais.

### 3.2 Tampons Metal (logs verbeux, gemma4, `n_ctx` 8 192, KV `q8_0`)

| Tampon | `rust_v2` | `rust_v3` (`-np 1`) | `cpp` |
| :--- | ---: | ---: | ---: |
| KV des couches globales (5 couches, 8 192 cellules) | 85.0 MiB | 85.0 MiB | 85.0 MiB |
| KV SWA (25 couches) | 850 MiB (8 192 cellules, `swa_full`) | **159.4 MiB** (1 536 cellules) | 159.4 MiB (1 536 cellules) |
| Calcul Metal réservé | 532.6 MiB | **115.6 MiB** | 115.6 MiB |
| Sorties réservées par ubatch | 2 048 | 1 | 1 |

> [!WARNING]
> **Correction de la feuille de route (§9 du rapport out-of-core).** Les « −417 MiB alloués » attribués à `-np 1` étaient une réservation de logits (512 sorties × 262 k de vocabulaire). Elle vient de `n_outputs_max`, pas de `n_seq_max`.
> - Ces pages ne sont presque jamais écrites : le footprint passe seulement de 494.5 à 494.7 MiB avant/après la correction.
> - **Le gain de footprint vient entièrement du KV SWA**, soit −691 MiB comme prévu.

### 3.3 Qualité : parité token à token (gemma4, 8 tâches de 160 tokens, greedy)

| Comparaison | Tokens identiques | WER moyen |
| :--- | :-: | ---: |
| v3 vs C++, cache chaud | 7/8 | 0.69 % |
| v3 vs C++, sans cache | 6/8 | 16.1 % |
| v2 vs C++, cache chaud | 7/8 | 0.69 % |
| v2 vs C++, sans cache | 5/8 | 19.3 % |
| **v3 vs v2, cache chaud** | **8/8** | 0 % |
| v3 vs v2, sans cache | 7/8 | 3.7 % |
| C++ seul, cache chaud vs sans cache | 5/8 | 16.8 % |
| v2 seul, cache chaud vs sans cache | 7/8 | 3.7 % |
| **v3 seul, cache chaud vs sans cache** | **8/8** | 0 % |

gemma3n e4b et qwen2.5 0.5B donnent 4/4 tokens identiques entre v3 et C++.

**Lecture**
- La phase 0 ne change rien à la numérique en cache chaud : v3 et v2 sont identiques sur 8/8 tâches.
- Les écarts avec C++ sans cache viennent surtout de l'**incohérence interne de C++** entre cache chaud et sans cache (tâches Q2, Q5 et Q8). La sortie sans cache de la v3 reproduit la sortie de C++ en cache chaud sur 7/8 tâches.
- La v3 est la seule des trois à être identique avec ou sans cache sur les 8 tâches.
- *Échantillon de 8 tâches : c'est une indication, pas une preuve.*

### 3.4 Débit : 3 manches entrelacées, ordre tourné (médiane [min–max])

| Mesure | `cpp` | `rust_v2` | `rust_v3` |
| :--- | ---: | ---: | ---: |
| Chargement de gemma4 (fichier en cache) | 1 797 ms [1 780–1 999] | 1 390 ms [1 338–1 397] | 1 610 ms [1 578–1 620] ; **1 282 ms après correction** (contrôle séparé, où v2 fait 1 315 ms) |
| 1re requête | 49.27 t/s | 49.14 t/s | 49.56 t/s |
| Décodage stable | 49.48 [49.32–49.78] | 49.57 [49.53–50.04] | 49.92 [49.55–50.04] |
| Prefill du contexte long (6 k) | 605.0 t/s | 606.0 t/s | 609.3 t/s |
| Décodage du contexte long | 42.61 t/s | 42.47 t/s | 42.77 t/s |
| Décodage après le contexte long | 49.35 t/s | 49.41 t/s | 49.53 t/s |
| Déterminisme (3 requêtes identiques) | 1 sortie distincte | 1 | 1 |

Les écarts de débit sont dans le bruit : les intervalles se recouvrent. **La phase 0 réduit la mémoire sans coût de débit.**

### 3.5 Continuation et contexte long

| Mesure | `cpp` | `rust_v2` | `rust_v3` |
| :--- | :-: | :-: | :-: |
| R3, tour fermé : tokens réutilisés, prefill | 59, 649 ms | 342, 174 ms | 342, 171 ms |
| R3, tour ouvert (prefill assistant) : tokens réutilisés, prefill | 59, 501 ms | 342, 20.7 ms | 342, **20.6 ms** |
| Tour ouvert identique à la génération d'une traite (360 tokens) | non (premier écart au token 204) | non (écart au token 55) | **oui, 360/360** |
| Étape 1 identique sur 2 exécutions sans cache | oui | **non** | oui |
| Prefill de 6 008 tokens | 10.06 s | 9.77 s (63 tokens réutilisés) | 10.05 s |
| Requête courte juste après : tokens réutilisés, prefill | 14, 265 ms | 97, **32 ms** (2e slot) | 0, 250 ms (`swa_window_evicted`) |

La non-reproductibilité de la v2 vient de ses 2 slots dans un KV unifié : selon le slot, les cellules sont placées différemment, ce qui change l'ordre de réduction de l'attention. Avec un seul slot, la v3 est reproductible.

**Rétablir 2 slots en v3** (test complémentaire, lancement direct) :

| v3 | Footprint après chargement | Requête courte après le document long | Retour au document long |
| :--- | ---: | :--- | :--- |
| `-np 1` | 497 MiB | 0 réutilisé, 185 ms | 4 réutilisés, **9.83 s** (tout recalculé) |
| `-np 2` | 602 MiB (+105 MiB) | 56 réutilisés, **20 ms** (slot 1) | 5 986 réutilisés, **139 ms** (slot 0) |

Pour un trafic qui alterne deux familles de prompts, `-np 2` coûte 105 MiB, contre 789 MiB pour l'ancienne configuration v2 (`swa_full` et 2 slots).

### 3.6 Bascule multi-modèles (G4 → G3N → QW → G4 → G3N → QW, `--models-max 3`)

| | `cpp` | `rust_v2` | `rust_v3` |
| :--- | ---: | ---: | ---: |
| Tour 1 (3 chargements) | 6 915 ms | 3 018 ms | **2 696 ms** |
| Tour 2 | 616 ms | 2 978 ms (3 rechargements) | **226 ms** |
| Modèles résidents en fin de test | 3 (3 processus enfants) | 1 | 3 |
| Footprint total | 962 MiB | 256 MiB | 706 MiB |

Le budget mémoire n'a pas été atteint : 21 GiB de fichiers pour 29.5 GiB de budget. L'éviction LRU sur dépassement est implémentée et journalisée, mais **non exercée** dans ce benchmark.

### 3.7 Chargement à froid et préchargement (gemma3n e4b, 4.3 GiB)

Pour mesurer un vrai chargement à froid sans droits root, le fichier est évincé du cache de pages par `msync(MS_INVALIDATE)` sur une projection partagée. L'éviction est vérifiée par `mincore` : résidence de 0.84 à 0.

| Médiane sur 2 répétitions | `cpp` | `rust_v2` | `rust_v3` |
| :--- | ---: | ---: | ---: |
| Froid (fichier évincé, ~270 k page-ins = 4.1 GiB) | 3 488 ms | 3 142 ms | 3 214 ms |
| Chaud (fichier en cache) | 841 ms | 557 ms | 603 ms |
| Froid avec `/v1/prefetch` d'abord | — | — | préchargement 1 561 ms (3.0 GiB/s), puis chargement 606 ms |

**Cas d'usage réel** : gemma4 génère 300 tokens pendant le préchargement de gemma3n, après correction de la résolution sans verrou.

| Mesure | Valeur |
| :--- | :--- |
| Préchargement (pendant la génération) | 1 409 ms, 3.0 GiB/s |
| Décodage de gemma4 | 48.73 t/s, contre 49.83 et 49.64 sans préchargement (**−2 %** sur la requête) |
| Bascule ensuite vers gemma3n | **598 ms**, contre **3 134 ms** à froid (−81 %) |

### 3.8 Cas limites

| Cas | `cpp` | `rust_v2` | `rust_v3` |
| :--- | :-: | :-: | :-: |
| Prompt qwen de 7 363 tokens, `max_tokens` 1 600, `n_ctx` 8 192 | traite tout, répond « BANANE » | coupe à 6 560 tokens, 1 600 tokens hors sujet | **traite tout, répond « BANANE »** |
| Prompt plus long que `n_ctx` | HTTP 400 | troncature silencieuse | **HTTP 400** |
| Grammaire GBNF / `tools` | ✓ / ✓ | ✗ / ✗ | ✗ / ✗ |
| Diversité sans graine (4 tirages à 0.8) | 4/4 | 1/4 | 1/4 (graine 42 par défaut) |

---

## 4. Demande 4 : quels modèles proposés peuvent être testés sur cette machine ?

**Contraintes mesurées de cette machine**
- 48 GiB de RAM unifiée.
- Working set Metal : **37.4 GiB** (`recommendedMaxWorkingSetSize`).
- **16 GiB de disque libre.** Le harnais exige 30 à 50 GiB ; en dessous de 15 GiB, le swap macOS peut bloquer la machine.

Le tableau joint à la demande vise des Mac de 64 Go : ses modèles de 55 à 72 GiB y tiennent, pas ici.

**Méthode**
- Tailles réelles de chaque quantification : API Hugging Face.
- Structure MoE : lecture des **seuls en-têtes GGUF** par requêtes HTTP Range, soit quelques Mo en mémoire. **Aucun poids n'a été téléchargé.**
- Support : les 5 architectures concernées (`qwen35moe` pour deux des modèles, `qwen3next`, `mistral4`, `llama4`, `gpt-oss`) sont présentes dans le `llama.cpp` local (`src/models/`).

| Modèle (arch GGUF) | Experts actifs / total | Taille Q4 réelle (annoncée) | Toujours lu (résident) | Lu par token (Q4) | Tient en Q4 dans 37.4 GiB ? | Plus grosse quantification ≥ 3 bits qui tient (≤ 33.4 GiB) | Disque nécessaire (Q4 + 15 GiB de marge) | Verdict |
| :--- | :-: | :-: | ---: | ---: | :-: | :-: | ---: | :--- |
| **Qwen 3.6 35B-A3B** (`qwen35moe`, hybride SSM) | 8 / 256 | **20.6 GiB** (≈ 21.4 GiB annoncés) | 2.4 GiB | 2.45 GiB | **oui** | UD-Q6_K_XL, 29.7 GiB | 35.6 GiB | ✅ **Testable après libération de disque** |
| **Qwen3-Coder-Next 80B-A3B** (`qwen3next`, hybride SSM) | 10 / 512 | 45.2 GiB (43–54 GiB) | 1.6 GiB | 2.29 GiB | non | Q3_K_S 32.2 GiB (UD-IQ3_XXS 26.5 GiB) | 60.2 GiB | ⚠️ En 3 bits seulement ; meilleur candidat out-of-core |
| Mistral Small 4 119B-A6.5B (`mistral4`) | 4 / 128 + 1 partagé | 68.7 GiB (≈ 56 GiB, ce qui correspond à IQ4_XS) | 2.9 GiB | 4.43 GiB | non | aucune (UD-IQ2_XXS : 32.5 GiB) | 83.7 GiB | ❌ |
| GPT-OSS 120B (`gpt-oss`, experts MXFP4) | 4 / 128 | 58.3 à 60.9 GiB quelle que soit la quantification (≈ 60 GiB) | 4.0 GiB | 4.69 GiB | non | aucune | ≈ 75 GiB | ❌ |
| Llama 4 Scout 109B-A17B (`llama4`) | 1 / 16 + partagé | 60.9 GiB (≈ 51 GiB, ce qui correspond à IQ4_XS) | 6.4 GiB | 9.23 GiB | non | aucune (UD-IQ1_M : 32.6 GiB) | 75.9 GiB | ❌ |
| Qwen 3.5 122B-A10B (`qwen35moe`, hybride SSM) | 8 / 256 | 71.3 GiB (54–60 GiB, ce qui correspond à IQ4_XS) | 6.0 GiB | 7.31 GiB | non | aucune (UD-IQ1_M : 31.9 GiB) | 86.3 GiB | ❌ |

**Estimations de débit** (ordres de grandeur, à mesurer) :
- **Tout en mémoire**, en extrapolant la bande passante effective de gemma4 (3.24 GiB lus par token à 49.5 t/s) : Qwen 3.6 ~65 t/s, Coder-Next ~70 t/s s'il tenait, Mistral 4 ~36, GPT-OSS ~34, Qwen 3.5 122B ~22, Llama 4 Scout ~17.
- **Out-of-core en Q4**, avec 24 GiB résidents et un cache d'experts (phase 2, pas encore implémentée), **en supposant la même localité que gemma4** (hypothèse non vérifiée pour ces modèles) :

  | Modèle | Débit estimé |
  | :--- | :--- |
  | Coder-Next | 46 à 70 t/s : 51 % de ses experts tiennent, et ses tranches d'experts ne font que 1.8 MiB |
  | GPT-OSS | 14 à 23 t/s |
  | Mistral 4 | 11 à 16 t/s |
  | Qwen 3.5 122B | 8 à 13 t/s |
  | Llama 4 Scout | 6 à 10 t/s : top-1 parmi 16 experts, tranches de 73 MiB, peu cachables |

  Avec le `mmap` actuel, un modèle plus grand que le working set paginerait au rythme des fautes de page (0.15 à 0.7 GiB/s, §2 du rapport out-of-core) : bien plus lent.

**Recommandation**
1. **Libérer au moins ~36 GiB de disque avant tout téléchargement** : 20.6 GiB pour le modèle, plus 15 GiB de marge de sécurité. Candidats, **à décider par vous ; rien n'a été supprimé** :
   - le cache HF de `diffusiongemma-26B-A4B` : 16 GiB ;
   - le blob Ollama `qwen3.8:27b` : 15.7 GiB.

   Ensemble, ils porteraient l'espace libre à ~48 GiB. Aucun snapshot Time Machine local n'est présent.
2. Ensuite, **Qwen 3.6 35B-A3B en UD-Q4_K_M** (20.6 GiB) tient dans le working set Metal avec ~15 GiB de marge.
   - Pour cette famille hybride SSM, **le serveur C++ est aujourd'hui préférable** : les états récurrents ne se tronquent pas. Le serveur Rust ne réutilise le KV qu'en cas de prolongement exact (sinon `partial_rm_unsupported` et recalcul complet), alors que C++ gère le rollback par checkpoints.
   - L'évaluation doit suivre le protocole habituel : `preflight.py`, puis `moa_bench.py` sur les suites `dev*`.
3. **Qwen3-Coder-Next** : seulement en ≤ 3 bits (UD-IQ3_XXS 26.5 GiB ou Q3_K_S 32.2 GiB), avec une perte de qualité à mesurer. En Q4, c'est la meilleure cible de la phase 2 (cache d'experts).
4. **Les quatre autres ne sont pas testables sur 48 GiB** à une qualité raisonnable. Leurs seules variantes de moins de 33 GiB sont en 1 à 2 bits, et leur Q4 demande 75 à 86 GiB de disque.

---

## 5. Limites

**Échantillon**
- Parité sur 8 tâches gemma4 et 4 par petit modèle ; R3 et cas limites mesurés une seule fois.
- Les débits sont stables d'une manche à l'autre (écart inférieur à 1 %), mais la machine reste chargée (whisper, Chrome, ~4.5 GiB de swap).

**Fonctions non exercées ou non mesurées**
- L'éviction LRU par budget n'a pas été déclenchée.
- Le bénéfice de `--mlock-hot` **sous pression mémoire n'a pas été mesuré** : provoquer cette pression avec 16 GiB de disque libre est risqué. Seuls son coût (2.46 GiB wired) et sa neutralité en débit sont établis.

**Estimation du budget**
- L'estimation par différence de footprint peut sous-estimer un modèle : 0 MiB mesuré pour gemma3n chargé après une phase de génération. Une lecture directe des tailles de tampons `llama.cpp` serait plus fiable.

**Écarts restants avec C++**
- Pas de checkpoints SWA ni de rollback des modèles hybrides ; grammaire, tools et graine inchangés.
- `n_rs_seq` (snapshots d'états récurrents, expérimental dans `llama.h`) est la piste naturelle pour les modèles hybrides.

**Faisabilité**
- Les débits du §4 sont des bornes et des extrapolations, notamment la localité de gemma4 appliquée à d'autres routeurs.
- Les tailles et la structure MoE, elles, sont mesurées : API HF et en-têtes GGUF.

**Binaire utilisé**
- Le benchmark principal a utilisé la v3 *avant* les deux derniers correctifs (`mincore` échantillonné, résolution sans verrou).
- Ces correctifs ne touchent que le temps de chargement et `/v1/prefetch`, re-mesurés ensuite (§2 et §3.7). La numérique et la mémoire ne changent pas.
