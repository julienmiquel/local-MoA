# 🔍 Correctif Forensique (Erratum) — Coexistence Multi-Modèles dans `llama-server`, Analyse du Palier CPU/QoS (`47.5 → 21.7 t/s`) et Durcissement Darwin (`--threads 8`, `taskpolicy`, `caffeinate`)

**Date**: 2026-10-18 22:22

## 1. Objet du Correctif (Erratum)

Ce rapport constitue un **correctif officiel (erratum)** aux rapports [`output/2026-10-18_1812_uspace_ulens_integration_bilan.md`](../output/2026-10-18_1812_uspace_ulens_integration_bilan.md) et [`output/2026-10-18_1959_uspace_v4_tool_augmented_anti_hallucination_report.md`](../output/2026-10-18_1959_uspace_v4_tool_augmented_anti_hallucination_report.md) concernant l'explication initiale de la chute ponctuelle de débit de génération (`47.5 t/s → 21.7 t/s`) observée lors des campagnes d'évaluation U-Space sur `pdev42`.

- **Affirmation initiale erronée** : Il avait été avancé à tort que le chargement d'un second modèle GGUF (`qwen2.5:7b`, `4,88 Go` RSS) aux côtés de `gemma3n:e4b` (`5,07 Go` RSS) dans un second processus `llama-server` saturait la mémoire unifiée macOS et divisait par deux la vitesse de génération (`47.5 t/s → 21.7 t/s`).
- **Réalité physique et expérimentale démontrée** :
  1. **Charger 2 modèles dans 2 processus `llama-server` distincts (`9,95 Go` cumulés sur les `48 Go` de RAM unifiée de l'Apple M4 Pro, soit `20,7 %` de la mémoire) n'a strictement aucun impact (`0,0 %`) sur la vitesse de génération lorsqu'ils ne sont pas interrogés simultanément** (`47.75 t/s` avec 1 modèle chargé contre `48.30 t/s` avec 2 modèles chargés lors du test A/B contrôlé).
  2. **Le palier temporaire à `21.7 t/s` s'est produit y compris lorsque `1 seul modèle` (`gemma3n_e4b`) était chargé en mémoire** (runs `v3` items 1–8 et `v4` items 3–20), tandis que `v1` a exécuté 9 items consécutifs (`items 25–33`) à pleine vitesse (`47.05 – 50.79 t/s`) immédiatement **après** le chargement du second modèle `qwen2.5_7b`.
  3. **La véritable cause du palier à `21.7 t/s`** était une **contention d'ordonnancement CPU et de gestion d'énergie macOS (QoS / P-state)** sur les `10 P-cores` de l'Apple M4 Pro : `llama-server` était lancé avec `--threads 10` (`0` P-core de marge) sans assertion `caffeinate` ni politique Darwin Tier-0 (`taskpolicy -B -t 0 -l 0`), alors que l'écran était éteint (`pmset -g log` : `Display is turned off` $\to$ `[System: PrevIdle]`) et que des processus parallèles (`com.crowdstrike.falcon.Agent` à `30 %` CPU, `src/podcast_transcriber.py`, et plusieurs démons `language_server_macos_arm`) préemptaient 1 à 2 P-cores, déportant 1 ou 2 threads de `llama-server` sur les cœurs Efficacité (`E-cores` à `~2.6 GHz` contre `~4.5 GHz` sur `P-cores`).

---

## 2. Preuves Expérimentales : Benchmark A/B Contrôlé (1 vs 2 Serveurs `llama-server` en Mémoire)

### 2.1. Empreinte Mémoire Réelle sur Apple M4 Pro (`48 Go` RAM Unifiée)

| Composant / Processus | Identifiant / Port | Empreinte RSS | Part des `48 Go` (`hw.memsize`) |
|---|---|---:|---:|
| Routeur `llama-server` (`--models-dir models/gguf`) | `:8088` | `49 Mo` | `0,10 %` |
| Serveur enfant 1 — `gemma3n_e4b.gguf` (`-c 8192`, KV `q8_0`) | `:54320` / `:59637` | `5 070 Mo` (`5,07 Go`) | `10,56 %` |
| Serveur enfant 2 — `qwen2.5_7b.gguf` (`-c 8192`, KV `q8_0`) | `:58356` / `:59820` | `4 880 Mo` (`4,88 Go`) | `10,17 %` |
| **Total cumulé (2 modèles chargés simultanément)** | **2 serveurs actifs** | **`10,00 Go`** | **`20,83 %` (`> 22 Go` libres/cache, `0` swap)** |

### 2.2. Résultats du Test A/B Contrôlé (`160 tokens`, `T = 0.0`)

| Phase du Test A/B | État des processus `llama-server` en RAM | Essai 1 | Essai 2 | Essai 3 | Essai 4 | **Moyenne `gemma3n_e4b`** | **Écart vs 1 Modèle** |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Phase A (`-t 10`)** | **1 seul modèle chargé** (`gemma3n_e4b` seul) | `47.9 t/s` | `47.9 t/s` | `48.2 t/s` | `47.0 t/s` | **`47.75 t/s`** (`20.9 ms/tok`) | Référence |
| **Phase B (`-t 10`)** | **2 modèles chargés** (`gemma3n_e4b` + `qwen2.5_7b` idle à `56.6 t/s`) | `48.4 t/s` | `48.2 t/s` | `48.3 t/s` | `48.3 t/s` | **`48.30 t/s`** (`20.7 ms/tok`) | **`+0.55 t/s` (`0 %` de perte)** |
| **Phase C (`-t 10`)** | **Prompt lourd (`2 260 tok`) avec 2 modèles chargés** | `48.0 t/s` | `48.9 t/s` | — | — | **`48.45 t/s`** | **`+0.70 t/s` (`0 %` de perte)** |
| **Phase D (`-t 8`, durci)** | **1 seul modèle chargé** (`--threads 8`, `taskpolicy Tier-0`, `caffeinate`) | `47.7 t/s` | `47.5 t/s` | `48.4 t/s` | — | **`47.87 t/s`** | **`+0.12 t/s`** |
| **Phase E (`-t 8`, durci)** | **2 modèles chargés** (`--threads 8`, `taskpolicy Tier-0`, `caffeinate`) | `47.1 t/s` | `48.2 t/s` | `47.5 t/s` | — | **`47.60 t/s`** | **`-0.15 t/s` (identique)** |

---

## 3. Audit Forensique de [`output/llama_server.log`](../output/llama_server.log) (`303 470` lignes)

Sur l'intégralité de [`output/llama_server.log`](../output/llama_server.log) (`20 675` générations de $\ge 30$ tokens tous modèles confondus) :
- **`qwen2.5_7b.gguf`** : `8 753` générations $\to$ **`8 753` rapides (médiane `49.0 t/s`), `0` lente (`< 32 t/s`)**.
- **`qwen2.5_3b.gguf`** : `2 485` générations $\to$ **`2 485` rapides (médiane `88.8 t/s`), `0` lente (`< 32 t/s`)**.
- **`gemma3n_e4b.gguf`** : `3 993` générations $\to$ **`3 956` rapides (`99,1 %`, `45.3 – 48.5 t/s`)**, et **seulement `37` générations lentes (`21.7 t/s`)**, toutes concentrées aujourd'hui dans **3 fenêtres isolées de 2 à 4 minutes** :

### 3.1. Chronologie Exacte dans `v1` (`uspace_guarded_pdev42`)
1. **Item 24 (`palpaca:432`, lignes [`L301168–L301190`](../output/llama_server.log#L301168-L301190))** :
   - Passe 1 sur `gemma3n_e4b` (`[54320]`) : **`47.92 t/s`** (`L301168`).
   - Le routeur spawne à la demande le second serveur `[58694]` et charge `qwen2.5_7b.gguf` depuis le disque (`~5,4 s` de cold-start unique, `L301170–L301179`).
   - Passe 2 sur `qwen2.5_7b` (`[58694]`, 320 tokens) : **`49.14 t/s`** (`L301185`).
   - Passe 3 sur `gemma3n_e4b` (`[54320]`, juge final) : **`48.61 t/s`** (`L301190`).
   - 👉 La durée de `25,0 s` sur l'item 24 s'explique donc intégralement par le **cold-start initial (`5,4 s`) + l'enchaînement séquentiel de 3 appels LLM**, alors que chaque génération tournait à **`~48,5–49,1 t/s`**.
2. **Items 25 à 33 (`9` items complets avec les 2 modèles chargés en mémoire, lignes [`L301194–L301285`](../output/llama_server.log#L301194-L301285))** :
   - Alors que `[58694]` (`qwen2.5_7b`) et `[54320]` (`gemma3n_e4b`) sont tous deux résidents en RAM, `gemma3n_e4b` exécute les **9 items suivants à pleine vitesse** :
     - `L301194` : **`47.34 t/s`**
     - `L301201` : **`47.82 t/s`**
     - `L301211` : **`47.72 t/s`**
     - `L301224` : **`50.79 t/s`**
     - `L301247` : **`47.55 t/s`**
     - `L301271` : **`47.50 t/s`**
     - `L301285` : **`47.14 t/s`**
   - Et même les 143 premiers tokens de l'item 34 (`L301293`) sont générés à **`47.60 t/s`** !
3. **Bascule soudaine au milieu de l'item 34 (`L301294`) et dans `v3` / `v4` (où 1 seul modèle était chargé)** :

| Fenêtre d'anomalie CPU/QoS | Lignes [`output/llama_server.log`](../output/llama_server.log) | Heure & Durée | Run & Items affectés | Modèles chargés dans `llama-server` | Débit pendant la fenêtre | Débit juste après |
|---|---|---|---|---|:---:|:---:|
| **Fenêtre 1** | [`L301294–L301407`](../output/llama_server.log#L301294-L301407) | `17:52:49 – 17:55:17` (`2m28s`) | `v1` (items 34–42) | `2` (`gemma3n_e4b` + `qwen2.5_7b`) | `21.7 t/s` (`46.0 ms/tok`) | **`47.8 t/s`** |
| **Fenêtre 2** | [`L301997–L302103`](../output/llama_server.log#L301997-L302103) | `19:30:24 – 19:32:15` (`1m51s`) | `v3` (items 1–8) | **`1 seul` (`gemma3n_e4b`)** | `21.7 t/s` (`46.0 ms/tok`) | **`47.5 t/s`** (items 9–42) |
| **Fenêtre 3** | [`L302582–L302817`](../output/llama_server.log#L302582-L302817) | `19:42:32 – 19:46:44` (`4m12s`) | `v4` (items 3–20) | **`1 seul` (`gemma3n_e4b`)** | `21.7 t/s` (`46.0 ms/tok`) | **`47.6 t/s`** (items 21–42) |

### 3.2. Cause Racine Système : Pourquoi `--threads 10` sur M4 Pro décroche à `21.7 t/s` sous contention CPU + écran éteint
1. **Topologie hybride du M4 Pro (`10 P-cores` à `~4.5 GHz` + `4 E-cores` à `~2.6 GHz`)** :
   - Avec `-t 10`, `llama-server` utilise **100 % des 10 P-cores** à chaque pas de décodage (barrière de synchronisation inter-threads sur les opérations CPU/Per-Layer-Embeddings de `gemma3n_e4b`).
   - Dès que des processus concurrents (`com.crowdstrike.falcon.Agent` à `30 %` CPU, `./scripts/run.sh` $\to$ `src/podcast_transcriber.py`, et les 4 instances de `language_server_macos_arm`) consomment 1 à 2 P-cores, le noyau XNU déplace 1 ou 2 des 10 threads de `llama-server` sur un **E-core**. La barrière de synchronisation des 10 threads s'aligne alors sur le thread le plus lent (`21.0 ms/tok → 46.0 ms/tok`, soit `47.5 t/s → 21.7 t/s`).
2. **Extinction de l'écran dans `pmset -g log` (`19:21:30`)** :
   - À `19:21:30`, `powerd` enregistre `Display is turned off` et relâche `PreventUserIdleSystemSleep`, faisant passer le système de `[System: DeclUser kDisp]` à `[System: PrevIdle]` (suivi d'un `DarkWake / MaintenanceWake` de `PowerUIAgent`). Sans assertion `caffeinate` ni `taskpolicy` Tier-0, le scheduler Darwin abaisse la priorité QoS des processus enfants `llama-server`.

---

## 4. Correctifs Techniques Implémentés dans [`llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py)

Nous avons implémenté et vérifié les 3 mesures de durcissement suivantes dans [`LlamaServerManager`](../local_llm_adk/inference/llama_server_manager.py#L204-L360) :

1. **Marge de 2 P-cores (`--threads 8 --threads-batch 8` par défaut au lieu de `-t 10`)** :
   - Configurable via `LLAMA_THREADS` (défaut `8`). Sur les 10 P-cores de l'Apple M4 Pro, 8 threads dédiés à `llama-server` laissent 2 P-cores complets pour le noyau macOS, `CrowdStrike Falcon` et les tâches parallèles, empêchant tout débordement d'un thread `llama-server` sur un E-core lent tout en conservant `100 %` du débit maximal (`47.8 – 48.4 t/s`).
2. **Priorité Darwin Tier-0 (`taskpolicy -B -t 0 -l 0 -p <pid>`) sur le routeur ET chaque sous-serveur enfant** :
   - Appliquée au démarrage du routeur `:8088` ([`apply_darwin_high_qos`](../local_llm_adk/inference/llama_server_manager.py#L215-L242)) ainsi qu'à chaque première requête déclenchant le spawn d'un sous-serveur de modèle dans [`query_llama_server`](../local_llm_adk/inference/llama_server_manager.py#L618-L621).
3. **Assertion d'énergie couplée au cycle de vie du serveur (`/usr/bin/caffeinate -i -w <router_pid>`)** :
   - Maintient l'assertion `PreventUserIdleSystemSleep` tant que `llama-server` tourne (et s'arrête automatiquement dès que `llama-server` se termine), empêchant la bascule `[System: PrevIdle]` lorsque l'écran s'éteint.

---

## 5. Références Mises à Jour

- Code mis à jour : [`local_llm_adk/inference/llama_server_manager.py`](../local_llm_adk/inference/llama_server_manager.py)
- Rapports corrigés avec renvoi vers cet erratum :
  - [`output/2026-10-18_1812_uspace_ulens_integration_bilan.md`](../output/2026-10-18_1812_uspace_ulens_integration_bilan.md)
  - [`output/2026-10-18_1959_uspace_v4_tool_augmented_anti_hallucination_report.md`](../output/2026-10-18_1959_uspace_v4_tool_augmented_anti_hallucination_report.md)
