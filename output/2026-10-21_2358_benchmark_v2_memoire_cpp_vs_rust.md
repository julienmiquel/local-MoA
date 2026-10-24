# Benchmark v2 : `llamaserver.cpp` vs `llamaserver.rust` (v1 → v2) — Amélioration, Mémoire et Cas où C++ est Meilleur
**Date**: 2026-10-21 23:58

## 1. Synthèse

Ce rapport répond à trois questions, mesurées sur `gemma4:26b-a4b` (MoE 26B, Q4_K_M), `gemma3n:e4b` et `qwen2.5:0.5b`, avec `n_ctx = 8192`, KV `q8_0`, Flash Attention, 8 threads, sur Apple M4 Pro 48 GiB :

1. **L'amélioration v1 → v2 est confirmée, sans régression.**
   - Parité tokens avec C++ : `6/8` → `7/8` séquences identiques (le token EOG est maintenant compté).
   - Génération inchangée : v2 et v1 produisent `8/8` textes identiques.
   - Continuation en tour ouvert (prefill) : v1 **recommençait toute la réponse**, v2 continue la phrase en **21 ms**.
   - `/detokenize` : `404` → `0.29 ms`.
   - Mémoire et débit identiques entre v1 et v2.
2. **Mémoire : Rust en demande plus au chargement, moins sur une session longue.**
   - Au chargement de gemma4 : **+738 MiB** de footprint mesuré (`1 111` vs `373 MiB`), **+1.1 GiB** de buffers alloués.
   - Deux causes : le cache SWA pleine taille (`swa_full=true`, +691 MiB) et le buffer de logits réservé pour 512 sorties à cause des 2 slots (+417 MiB alloués, en grande partie jamais touchés).
   - Sur la durée, C++ grossit avec son cache de prompts en RAM (`--cache-ram`, plafond 8 GiB par défaut) : `373` → `1 572 MiB` après 36 requêtes. Rust reste borné : `1 111` → `1 236 MiB`.
3. **Oui, `llamaserver.cpp` est meilleur dans plusieurs cas, surtout fonctionnels.**
   - Rust ignore `grammar` (GBNF) et `tools` : il invente même une météo au lieu d'appeler l'outil.
   - Sans `seed`, Rust renvoie toujours le même échantillon à `temp > 0`, et une `seed` explicite n'est pas reproductible après redémarrage.
   - Rust tronque silencieusement la fin des prompts trop longs.
   - Rust ne garde qu'un modèle chargé (rotation multi-modèles 4.7x plus lente).
   - Rust consomme plus de mémoire au chargement.
   - En revanche, **débit et qualité sont équivalents** : 49.6 vs 50.1 t/s stables, 42.9 vs 42.8 t/s à 6 000 tokens, 59.38 % de couverture factuelle pour les trois moteurs.

> [!WARNING]
> Ce benchmark corrige plusieurs conclusions du rapport précédent [`2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust.md`](../output/2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust.md) (voir §9) :
> - « Rust meilleur dans 100 % des cas divergents » : retiré.
> - « 32.15x plus rapide que C++ » : la comparaison était déséquilibrée ; à requête identique, l'écart est de 23.9x.
> - « Débit verrouillé à 49–50 t/s » : retiré.

---

## 2. Protocole

| Élément | Détail |
| :--- | :--- |
| **Moteurs** | `cpp` = `llama-server` en mode routeur (processus routeur + 1 enfant par modèle) ; `rust_v2` = binaire actuel ; `rust_v1` = reconstruit par inversion exacte des 9 patchs v2 (chaque remplacement vérifié à 1 occurrence) |
| **Mémoire** | `phys_footprint`, pic à vie et résident lus par `proc_pid_rusage(RUSAGE_INFO_V4)` sur chaque PID ; tailles exactes des buffers Metal lues dans les logs verbeux de `llama.cpp` |
| **Run principal** | 3 moteurs × (R1 8 tâches avec et sans cache, R3 continuation C2, contexte long, cas limites), puis bascule multi-modèles et seeds après redémarrage — [`2026-10-21_2341_benchmark_v2_memoire_cpp_vs_rust.json`](../output/2026-10-21_2341_benchmark_v2_memoire_cpp_vs_rust.json) |
| **Contre-mesure de débit** | 3 manches × 3 moteurs, ordre tourné à chaque manche, avec page-ins disque (`vm_stat`) — [`2026-10-21_2356_benchmark_v2_debit_entrelace_cpp_vs_rust.json`](../output/2026-10-21_2356_benchmark_v2_debit_entrelace_cpp_vs_rust.json) |
| **Corpus long** | Figé avant le run, calibré avec `llama-tokenize` : 6 033 tokens (gemma4), 7 331 tokens (qwen) |

> [!IMPORTANT]
> La machine n'était pas au repos pendant les mesures :
> - transcription `whisper-rust-live` (~3.3 GiB) en cours ;
> - rendu Jetski à ~99 % CPU et rendu Chrome à ~80 % ;
> - CrowdStrike à ~38 % et une sauvegarde Time Machine active ;
> - 3.2 GiB de swap utilisés.
>
> Des fenêtres de ralentissement (environ ×3) ont touché **4 manches sur 9, y compris une manche C++**. Les débits sont donc comparés sur les fenêtres calmes, et les résultats R3 et cas limites reposent sur un seul essai (n=1).

---

## 3. Benchmark de l'Amélioration v1 → v2

| # | Amélioration | `rust_v1` | `rust_v2` | Verdict |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Token EOG compté dans `logprobs` / `gen_tokens` | Q1 : `157` tokens (`TER = 0.633 %` vs C++), `6/8` séquences identiques à C++ | Q1 : `158/158` tokens, **`7/8`** séquences identiques à C++ | ✅ |
| — | Non-régression de la génération | — | v2 vs v1 : **`8/8` textes identiques** (seul l'EOG de Q1 diffère en tokens) | ✅ |
| 2 | Continuation en tour ouvert (dernier message `assistant`) | Referme le tour et **recommence toute la réponse** (« Voici la conception architecturale complète… »), `prompt_n = 10`, `177 ms` | Continue la phrase (« … La clé » → « ␣de la donnée. »), `prompt_n = 1`, **`21.0 ms`** (sondes 20.2–22.2 ms) | ✅ ×8.4 vs v1 |
| 3 | Espaces préservés à la couture | — | La suite commence bien par un espace | ✅ |
| 4 | `/detokenize`, `/v1/detokenize` | `HTTP 404` | `0.29 ms` médiane (20 appels), contre `0.53 ms` pour C++ | ✅ |
| 5 | QoS Darwin appliquée aussi à `llama-server-rs` | — | Appliquée ; **effet non mesurable** (les ralentissements observés sont d'origine système et touchent les deux moteurs) | ⚪ |
| — | Mémoire gemma4 (chargement → après 25 requêtes) | `1 111.5` → `1 202.7 MiB` | `1 111.4` → `1 202.7 MiB` | identique |
| — | Débit stable gemma4 (fenêtres calmes) | `49.1–49.8 t/s` | `49.3–50.4 t/s` | identique |

> [!NOTE]
> Le débit médian bas de v1 dans le run principal (`31.6 t/s`) vient d'une fenêtre de charge système : lors de sa manche calme, v1 décode à `49.1–49.8 t/s`, comme v2 et C++.

**Écart d'API restant (v2)** : sur une requête prefill, C++ renvoie `content` = texte pré-rempli + suite, alors que Rust v2 ne renvoie que la suite.

---

## 4. Mémoire : Rust en Demande-t-il Plus ou Moins ?

### 4.1 Buffers alloués (valeurs exactes des logs `llama.cpp`, MiB)

| Modèle | Composant | `llamaserver.cpp` | `llamaserver.rust` | Écart Rust |
| :--- | :--- | ---: | ---: | ---: |
| **gemma4 26B-A4B** | KV global (5 couches × 8 192 cellules) | `85.00` | `85.00` | `0` |
| | KV SWA (25 couches) | `159.38` (1 536 cellules) | `850.00` (8 192 cellules, `swa_full`) | **`+690.62`** |
| | Buffer de calcul Metal | `115.55` | `532.62` | **`+417.07`** |
| | Buffer de calcul CPU | `21.80` | `28.30` | `+6.50` |
| | **Total** | **`381.73`** | **`1 495.92`** | **`+1 114.19`** |
| **gemma3n e4b** | KV global (4 couches) | `34.00` | `34.00` | `0` |
| | KV SWA (16 couches) | `17.00` (1 024 cellules) | `136.00` (8 192 cellules) | `+119.00` |
| | Buffers de calcul Metal + CPU | `215.60` | `558.05` | `+342.45` |
| **qwen2.5 0.5B** | KV (24 couches, sans SWA) | `51.00` | `51.00` | `0` |
| | Buffers de calcul Metal + CPU | `53.33` | `310.04` | `+256.71` |

Deux causes expliquent ces écarts :

1. **`swa_full=true`.** Rust alloue le cache des couches à fenêtre glissante sur tout le contexte (8 192 cellules au lieu de `fenêtre + n_ubatch`). C'est ce qui permet le retour arrière en O(1) dans le préfixe et la réutilisation de 342 tokens en continuation (§7).
2. **`n_seq_max = 2` (deux slots KV).** `llama.cpp` réserve alors le graphe avec `n_outputs = 512` au lieu de `1`. Cela crée un buffer de logits de `512 × vocab × 4 octets` : 512 MiB pour un vocabulaire de 262 k, 297 MiB pour 152 k. Rust ne demande qu'une ligne de logits par batch, donc ces pages ne sont presque jamais touchées : elles sont **allouées mais peu comptées dans le footprint**.

Les poids sont identiques dans les deux moteurs : même GGUF mappé en mémoire, pages de fichier partagées et récupérables (15.78 GiB pour gemma4).

### 4.2 Footprint mesuré par l'OS (somme des processus, MiB)

| Moment | `cpp` gemma4 | `rust_v2` gemma4 | `cpp` gemma3n | `rust_v2` gemma3n | `cpp` qwen | `rust_v2` qwen |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Serveur à vide (sans modèle) | `101.4` (routeur) | `111.4` | — | — | — | — |
| Après chargement | **`373.4`** (routeur 21.3 + enfant 352.1) | **`1 111.4`** | `178.8` | `262.6` | `126.0` | `218.1` |
| Après la charge R1 (+ R3 pour gemma4) | `1 022.5` | `1 202.7` | `288.1` | `351.8` | `219.3` | `218.2` |

### 4.3 Évolution sur une session (gemma4, run principal)

| Point de mesure | `llamaserver.cpp` | `llamaserver.rust v2` | Différence |
| :--- | ---: | ---: | :--- |
| Après chargement (1 requête) | `373.4 MiB` | `1 111.4 MiB` | Rust **+738 MiB** |
| Après 25 requêtes (R1 chaud/froid + R3) | `1 022.5 MiB` | `1 202.7 MiB` | Rust +180 MiB |
| Après contexte long 6 000 tokens (28 requêtes) | `1 209.3 MiB` | `1 236.1 MiB` | ≈ égalité |
| Fin de phase (36 requêtes + 20 `/detokenize`) | **`1 572.0 MiB`** | **`1 236.2 MiB`** | C++ **+336 MiB** |

C++ grossit à chaque prompt distinct : il conserve l'état KV des slots inactifs dans un **cache de prompts en RAM**. Son log indique « prompt cache is enabled, size limit: 8192 MiB », et un ancien log montrait des entrées de 243 à 300 MiB évincées une fois le plafond atteint.

Rust préalloue tout au chargement et reste **borné**.

### 4.4 Multi-modèles

- Avec `models-max = 3`, C++ garde gemma4, gemma3n et qwen chargés : **900 MiB** de footprint (routeur 21.9 + enfants 446.5 / 245.3 / 186.3), plus les ~20.7 GB de poids mappés des trois modèles qui restent en cache de pages.
- Rust ne garde qu'un modèle : **253 MiB**.

> [!TIP]
> **Verdict mémoire** :
> - Session courte ou un seul modèle SWA : Rust coûte **plus** (+0.74 GiB sur gemma4, +84 MiB sur gemma3n, +92 MiB sur qwen).
> - Session longue (au-delà d'environ 30 prompts distincts) : Rust coûte **moins**, car C++ peut monter jusqu'à +8 GiB de cache de prompts.
> - Pistes de réduction côté Rust : une option `--swa-full off` (−691 MiB sur gemma4, mais le retour arrière O(1) est perdu) et une option `-np 1` (−417 MiB alloués).

---

## 5. Débit : Contre-mesure Entrelacée (gemma4, 3 manches)

| Manche | Moteur | 1re requête (t/s) | Stable (t/s) | Prefill 6k (t/s) | Décodage 6k (t/s) | Après contexte long (t/s) | Page-ins (1re / long) | Fenêtre |
| :-: | :--- | ---: | :---: | ---: | ---: | ---: | :---: | :--- |
| 1 | cpp | `49.39` | `49.79 / 49.34` | `605.2` | `42.96` | `49.93` | `5 / 527` | calme |
| 1 | rust_v2 | `17.48` | `20.55 / 15.22` | `407.5` | `14.34` | `16.67` | `1 091 / 4 069` | perturbée |
| 1 | rust_v1 | `49.14` | `49.43 / 49.82` | `447.2` | `13.70` | `17.77` | `10 / 15 325` | perturbée dès le contexte long |
| 2 | rust_v2 | `48.77` | `49.29 / 49.99` | `606.5` | `42.83` | `49.57` | `4 / 271` | calme |
| 2 | rust_v1 | `37.78` | `26.49 / 17.03` | `428.8` | `15.78` | `16.63` | `6 447 / 14 829` | perturbée |
| 2 | cpp | `51.50` | `49.75 / 49.32` | `548.7` | `42.80` | `49.41` | `1 / 5 246` | calme |
| 3 | rust_v1 | `19.88` | `17.31 / 15.63` | `426.9` | `14.51` | `47.24` | `5 172 / 2 041` | perturbée |
| 3 | cpp | `17.00` | `20.83 / 16.43` | `424.1` | `16.14` | `24.61` | `17 / 9 871` | **perturbée** |
| 3 | rust_v2 | `49.38` | `50.11 / 50.36` | `605.8` | `42.76` | `49.79` | `431 / 26 370` | calme |

**Médianes sur les fenêtres calmes :**

| Métrique | `cpp` | `rust_v2` |
| :--- | ---: | ---: |
| Décodage stable | `49.55 t/s` | `50.05 t/s` |
| Prefill à 6 000 tokens | `577 t/s` | `606 t/s` |
| Décodage à 6 000 tokens | `42.88 t/s` | `42.80 t/s` |
| Chargement à cache disque chaud (médiane 3 manches) | `2.61 s` | `1.48 s` |
| Surcoût HTTP (R1) | `7.8 ms` (proxy routeur) | `1.2 ms` |

- **Débit équivalent** dans tous les cas mesurés. La perte relative à 6 000 tokens est la même (−13.5 % pour C++, −14.5 % pour Rust) : `swa_full=true` ne pénalise pas le décodage en contexte long jusqu'à 6 000 tokens.
- Le ×2.1 en faveur de C++ vu au contexte long dans le run principal était un artefact : la ligne de base de Rust dans cette même phase n'était qu'à 23.3 t/s.
- Les ralentissements ne s'expliquent pas par le moteur :
  - C++ ralentit en manche 3 avec seulement 17 page-ins ;
  - Rust v2 reste à pleine vitesse en manche 3 malgré 26 370 page-ins.
- **Déterminisme** : 3 requêtes identiques sans cache donnent 1 seule sortie distincte, pour les 3 moteurs et dans les 9 manches.

---

## 6. Qualité et Parité : les Écarts de WER Sont du Bruit Numérique

| Comparaison (gemma4, 8 tâches, 160 tokens, greedy) | Textes identiques | Tokens identiques | WER moyen | TER moyen |
| :--- | :-: | :-: | ---: | ---: |
| `rust_v1` vs `cpp` (cache chaud) | `7/8` | `6/8` | `0.685 %` | `0.548 %` |
| `rust_v2` vs `cpp` (cache chaud) | `7/8` | **`7/8`** | `0.685 %` | `0.469 %` |
| `rust_v2` vs `rust_v1` (cache chaud) | **`8/8`** | `7/8` | `0.000 %` | `0.080 %` |
| `rust_v2` vs `cpp` (sans cache) | `5/8` | `5/8` | `19.34 %` | `16.20 %` |
| **`cpp` cache chaud vs `cpp` sans cache (même moteur)** | **`5/8`** | `5/8` | **`16.77 %`** | `14.30 %` |
| `rust_v2` cache chaud vs `rust_v2` sans cache | `7/8` | `7/8` | `3.73 %` | `2.72 %` |
| gemma3n e4b et qwen2.5 0.5B : `rust_v2` vs `cpp` | `4/4` et `4/4` | `4/4` et `4/4` | `0 %` | `0 %` |

C++ modifie lui-même **3 sorties sur 8** selon que le préfixe vient du cache ou non, avec des WER allant jusqu'à `78.75 %` sur Q8.

Les divergences entre moteurs sont de la même nature. À un token quasi ex æquo, une différence d'ordre de réduction flottante (découpage des batchs, disposition du cache KV) suffit à faire basculer le choix glouton.

La couverture factuelle est **identique pour les trois moteurs (`59.38 %`)**. Aucun moteur n'est meilleur en qualité.

---

## 7. Cas où `llamaserver.cpp` est Meilleur, et Cas où Rust l'Est

### 7.1 Avantages de `llamaserver.cpp` (mesurés)

| Cas testé | `llamaserver.cpp` | `llamaserver.rust v2` | Usage dans le dépôt |
| :--- | :--- | :--- | :--- |
| **Grammaire GBNF** (`{"reponse": true ou false}`) | ✅ `{"reponse": true}` | ❌ ignorée : « Oui, la Tour Eiffel est située à Paris. » | [`adk_reference_moa.py`](../local_llm_adk/architectures/adk_reference_moa.py) (`GBNF_TOOL_ROUTER`, `GBNF_AUDITOR_DECISION`), [`llama_server.py`](../local_llm_adk/models/llama_server.py) |
| **Tools natifs** (`get_weather`, gemma4 et qwen) | ✅ `tool_calls` `{"city": "Lyon"}` (2/2) | ❌ aucun `tool_calls` ; **météo inventée** (« 11°C à Lyon », « 15°C ») | [`google_adk_supreme_moa.py`](../local_llm_adk/architectures/google_adk_supreme_moa.py), [`google_adk_slm_nano_swarm_moa.py`](../local_llm_adk/architectures/google_adk_slm_nano_swarm_moa.py), [`top3_architectures.py`](../local_llm_adk/architectures/top3_architectures.py) |
| **`temp = 0.8` sans seed, 4 requêtes identiques** | 4 sorties distinctes | **1 seule** (`seed = 42` par défaut) | Toute logique qui échantillonne plusieurs fois le même modèle |
| **`seed = 1234` après redémarrage** | ✅ identique | ❌ différente (le générateur aléatoire est initialisé avec l'adresse mémoire du buffer de logits) | Reproductibilité des runs |
| **Prompt 7 363 tokens + `max_tokens = 1600`** (`n_ctx = 8192`) | ✅ traite tout et répond « BANANE » (4 tokens) | ❌ **tronque silencieusement la fin** à 6 560 tokens : la consigne est perdue et 1 600 tokens hors sujet sont générés | `live_anchor_max_tokens = 1600` dans l'architecture combinatoire |
| **Rotation de 3 modèles ×2** | Manche 2 : **0.61 s** (modèles restés chargés) | Manche 2 : 2.89 s (rechargement à chaque bascule, `--models-max` ignoré) | Essaims multi-modèles (défaut ADK `LLAMA_MODELS_MAX = 8`) |
| **Mémoire au chargement** (gemma4) | **373 MiB** | 1 111 MiB | — |
| **Reproductibilité selon l'état du serveur** | 1 slot : requêtes identiques sans cache bit-à-bit identiques | Identiques 9 fois sur 9, mais **1 divergence** observée quand le 2e slot avait changé entre-temps (Stage-1 R3) | — |

Fonctions de `llama.cpp` absentes de Rust (non mesurées ici) : slots parallèles avec batching continu (`-np N`), décodage spéculatif (`--spec-type`), multimodal, embeddings, `/completion`, sauvegarde des slots.

### 7.2 Avantages de `llamaserver.rust v2` (mesurés)

| Cas testé | `llamaserver.cpp` | `llamaserver.rust v2` | Gain |
| :--- | ---: | ---: | :--- |
| **Continuation prefill gemma4** (même requête, dernier message `assistant`) | `cache_n = 59`, 284 tokens réévalués, **500.7 ms** | `cache_n = 342`, 1 token évalué, **21.0 ms** | **×23.9** |
| Continuation tour fermé (« Poursuis… ») | `cache_n = 59`, `647 ms` | `cache_n = 342`, `174 ms` | ×3.7 |
| `prompt_ms` médian R1 (cache chaud) | `242 ms` (`cache_n = 59`) | `191 ms` (`cache_n = 63`) | −21 % |
| Surcoût HTTP par requête | `7.8 ms` | `1.2 ms` | −6.6 ms |
| Chargement d'un modèle (médiane) | `2.61 s` | `1.48 s` | ×1.8 |
| Manche 1 multi-modèles (3 chargements à froid) | `6.85 s` | `2.73 s` | ×2.5 |
| Mémoire sur session longue | Croît (cache de prompts RAM, plafond 8 GiB) | Bornée (~1.24 GiB) | — |

---

## 8. Diagramme de Décision

```mermaid
flowchart TD
    Q["Requête ADK vers le serveur local"] --> G{"Grammaire GBNF ou tools ?"}
    G -->|"Oui"| C1["llamaserver.cpp : Rust ignore grammar et tools"]
    G -->|"Non"| M{"Rotation entre plusieurs modèles ?"}
    M -->|"Oui"| C2["llamaserver.cpp : modèles gardés chargés, manche 2 en 0.61 s contre 2.89 s"]
    M -->|"Non"| S{"temp > 0 répétée, seed reproductible ou prompt proche de n_ctx ?"}
    S -->|"Oui"| C3["llamaserver.cpp : seed aléatoire, seed stable, pas de troncature silencieuse"]
    S -->|"Non"| P{"Continuation multi-tours sur gemma4 ?"}
    P -->|"Oui"| R1["llamaserver.rust v2 : 342 tokens réutilisés, 21 ms contre 501 ms"]
    P -->|"Non"| R2["Équivalents : même débit et même qualité ; Rust +0.74 GiB au chargement mais mémoire bornée"]
```

![Diagramme technique Mermaid : guide de décision llamaserver.cpp ou llamaserver.rust](../output/2026-10-21_2358_benchmark_v2_memoire_cpp_vs_rust_decision_mermaid.png)

![Infographie 16:9 : guide de décision llamaserver.cpp ou llamaserver.rust](../output/2026-10-21_2358_benchmark_v2_memoire_cpp_vs_rust_decision_infographic.jpg)

---

## 9. Errata du Rapport Précédent

Corrections apportées à [`2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust.md`](../output/2026-10-21_2208_benchmark_wer_quality_cpp_vs_rust.md) :

| Affirmation du rapport 2208 | Correction |
| :--- | :--- |
| « Dans 100 % des cas divergents, Rust est de qualité égale ou supérieure » | **Retirée.** C++ change lui-même 3 sorties sur 8 entre cache chaud et sans cache. Les divergences sont du bruit numérique sur des tokens quasi ex æquo, et la couverture factuelle est identique. |
| « Prefill Rust 32.15x plus rapide que C++ » | **Comparaison déséquilibrée** : tour ouvert Rust contre tour fermé C++. `llama.cpp` gère aussi le prefill nativement. À requête identique : **23.9x** (`500.7 ms` vs `21.0 ms`). |
| « Débit verrouillé à 49.3–50.2 t/s sur 100 % des requêtes » | **Retirée.** Sous charge système, les deux moteurs tombent à 15–20 t/s. Au calme, ils sont équivalents (~49.6–50 t/s). |
| « Enfants C++ relégués sur les E-cores (16–21 t/s) » | **Non vérifiée.** Le gestionnaire applique déjà la QoS à l'enfant C++ après sa 1re requête, et les chutes touchent aussi Rust. |
| « +20 pts de couverture factuelle en R3 » | Un seul prompt et un seul fait d'écart (n=1). Ici, le prefill C++ atteint lui aussi 80 %. |
| « Qualité supérieure (U-Space 0.7100 vs 0.7086) » | **Équivalente** : un écart de 0.0014 n'est pas significatif. |

---

## 10. Recommandations

1. **Ne pas basculer l'ADK par défaut sur Rust** tant que `grammar` et `tools` ne sont pas gérés. Deux options :
   - router ces requêtes vers `llamaserver.cpp` ;
   - implémenter `llama_sampler_init_grammar` et le formatage des tools dans [`c_shim.c`](../rust_llama_server/src/c_shim.c) / [`main.rs`](../rust_llama_server/src/main.rs).
2. **Échantillonnage** :
   - utiliser une seed aléatoire quand elle est absente (comme `LLAMA_DEFAULT_SEED`) ;
   - initialiser le générateur uniquement à partir de `seed` (SplitMix64 ou xoshiro), sans l'adresse du buffer de logits.
3. **Dépassement de contexte** : renvoyer une erreur explicite, ou réduire `max_tokens` au contexte restant, au lieu de tronquer la fin du prompt.
4. **`--models-max`** : implémenter un LRU de modèles chargés, ou documenter la limite à un seul modèle.
5. **Options mémoire** : `--swa-full off` et `-np 1` pour les sessions courtes ou les machines contraintes.
6. **Parité d'API prefill** : préfixer `content` avec le texte pré-rempli, comme C++.
7. **Hygiène de benchmark** : suspendre `whisper-rust-live` et Time Machine, et toujours entrelacer les moteurs.
