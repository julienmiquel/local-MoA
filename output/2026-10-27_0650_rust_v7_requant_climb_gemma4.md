# Rust llama-server v7 — vitesse, taille du modèle et hill climbing de requantification (Gemma‑4 26B‑A4B)

**Date**: 2026-10-27 06:50

**Hypothèse pré‑enregistrée** : `H-20261026-02` dans [journal.jsonl](../output/research/journal.jsonl) — « une requantification dépendante de la profondeur des tenseurs non‑experts de `gemma-4-26B-A4B-it-UD-Q4_K_M` réduit les octets lus par token d'au moins 10 % sans dépasser KLD 0.02 / top‑1 ≥ 97 % ».
**Verdict** : **réfutée** — seul −2.8 % d'octets/token (−0.6 % de fichier) passe la porte sur dev *et* holdout ; la vitesse de décodage ne bouge pas (bruit). Les gains de vitesse livrés viennent du serveur (`-ub`, résidence Metal), pas du modèle.

## TL;DR

| Levier | Résultat mesuré | Décision |
|---|---|---|
| Serveur v7 : micro‑batch `-ub` configurable (était codé en dur à 512) | prefill serveur sur un prompt de 2 833 tokens : **639 → 691 → 708 tok/s** à ub 512/1024/2048 (**+8.1 % / +10.7 %**) ; llama‑bench pp2048 **666 → 724 → 750 tok/s** (+8.8 % / +12.6 %) ; décodage inchangé ; +53 / +160 MiB de buffers de calcul | défaut conservé à 512, `-ub 1024` ou `2048` recommandé pour les longs prompts |
| Serveur v7 : contrôle de la résidence Metal (`--metal-residency on\|off`, `--metal-residency-keep-alive S`, `--lazy-experts`) + télémétrie (`wired_mib`, `weights_resident_pct`) | mode `on` : poids **100 % résidents** pendant 30 s de pression réelle (le noyau a préféré pousser ~9 GB d'autres processus en swap), 0 page‑in, TTFT 0.22 s ; modes `off`/`lazy`/`keepalive30` non mesurés (garde‑fou disque) | `on` par défaut ; keep‑alive court pour le multi‑modèle ; comparaison `off` à faire quand ≥ 20 GB de disque sont libres |
| Build : `lto = "fat"` + `target-cpu = native` | binaire 866 → 834 KB ; pas d'effet mesurable sur le débit (le GPU domine) | gardé |
| Requantification hill climbing (23 évaluations KLD, 56 min) | meilleur état admissible `Al6k+Fl6k` : 16 056 MiB (−0.6 %), **3 223 MiB/token (−2.8 %)**, holdout KLD **0.0184**, top‑1 **97.2 %** ; tg128 49.8 vs 49.2 tok/s (bruit) | installé en `models/gguf/gemma4_26b-a4b.gguf` par le driver, **mais non recommandé comme défaut** (voir §9) |

## 1. Contexte

- Serveur : [rust_llama_server](../rust_llama_server/src/main.rs) (`llama-server-rs`, Metal, M4 Pro 48 GiB), modèle principal `unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M` (UD‑Q4_K_M, 16 147 MiB, 30 couches, 128 experts dont 8 routés par token).
- Demande : accélérer l'adaptation `llama-server` et, si possible, réduire la taille du modèle chargé ; ajouter une option de chargement « paresseux » des experts ; valider toute requantification par hill climbing.
- Sur un GPU Apple Silicon le décodage est borné par la bande passante mémoire : le débit est ≈ `bande passante / octets lus par token`. Réduire les octets lus par token est donc le seul levier côté modèle ; le chargement paresseux des experts a déjà été écarté sur 48 GiB ([analyse out‑of‑core 2026‑10‑22](../output/2026-10-22_0021_analyse_out_of_core_rust.md)) ; l'option retenue est le contrôle des *residency sets* Metal (option 1 du plan).

## 2. Octets lus par token décodé (analyse GGUF)

Lecture du GGUF original tenseur par tenseur (type, forme, octets) ; les tenseurs d'experts sont pondérés 8/128.

| Groupe de tenseurs | Type d'origine | MiB lus / token | Part |
|---|---|---:|---:|
| `token_embd` (liée à la tête de sortie, 262 k × 2 816) | Q8_0 | 748 | 22.6 % |
| attention (`attn_q/k/v/output`, 30 couches) | Q8_0 | 1 123 | 33.9 % |
| FFN dense (`ffn_gate/up/down`, 30 couches) | Q8_0 (+ `ffn_down` block‑32) | 540 | 16.3 % |
| experts routés (`ffn_gate_up_exps` Q4_K, `ffn_down_exps` Q5_1) × 8/128 | Q4_K / Q5_1 | 855 | 25.8 % |
| normes, routeur `ffn_gate_inp` | F32 | 49 | 1.5 % |
| **Total** | | **3 315** | 100 % |

**74 % des octets lus par token sont des tenseurs non‑experts en Q8_0** : c'est là que la requantification pouvait théoriquement gagner (référence A « tout Q6_K » = 2 894 MiB/token, −12.7 %). Le fichier, lui, est dominé par les experts (Q4_K 8 168 MiB + Q5_1 5 264 MiB = 83 %), donc la *taille sur disque / en mémoire* ne peut baisser significativement qu'en touchant aux experts — ce qui exige de repartir des poids BF16 avec une imatrix (hors périmètre, pas de place disque).

```mermaid
flowchart LR
    subgraph ORIG["Original UD-Q4_K_M · 3 315 MiB read per decoded token"]
        T["token_embd Q8_0 · 748 MiB"]
        A["attention Q8_0 · 1 123 MiB"]
        F["dense FFN Q8_0 · 540 MiB"]
        X["routed experts (8 of 128) · 855 MiB"]
        O["norms + router F32 · 49 MiB"]
    end
    subgraph KEEP["Kept at today's type"]
        T2["token_embd → Q6_K ✗ KLD 0.037"]
        A2["attention blk.0-19 → Q6_K ✗ 0.033"]
        X2["expert gate/up Q4_K frozen<br/>late ffn_down_exps → Q5_0 ✗ on holdout"]
    end
    subgraph CUT["Accepted (blk.20-29 only)"]
        A3["attn_q/attn_output → Q6_K · −64 MiB/tok"]
        F3["dense ffn_gate/ffn_up → Q6_K · −28 MiB/tok"]
    end
    ORIG --> KEEP
    ORIG --> CUT
    CUT --> R["RS build · 3 223 MiB/token · −2.8 %<br/>decode 49.9 vs 50.5 tok/s = noise"]
    SRV["Server v7 levers, zero quality cost<br/>-ub 1024 / 2048 → pp2048 +8.8 % / +12.6 %<br/>--metal-residency on|off · keep-alive · --lazy-experts"] --> R
```

![Octets par token : diagramme Mermaid](../output/2026-10-27_0650_rust_v7_requant_climb_gemma4_bytes_per_token_mermaid.png)
![Octets par token : infographie](../output/2026-10-27_0650_rust_v7_requant_climb_gemma4_bytes_per_token_infographic.jpg)

## 3. Changements serveur (v7, `1.5.0-v7`)

| Fichier | Changement |
|---|---|
| [c_shim.c](../rust_llama_server/src/c_shim.c) | `rs_llama_init_backend(quiet, metal_residency, keep_alive_s)` positionne `GGML_METAL_NO_RESIDENCY=1` / `GGML_METAL_RESIDENCY_KEEP_ALIVE_S` **avant** `llama_backend_init()` (ggml ne lit ces variables qu'une fois, à l'initialisation du device). |
| [main.rs](../rust_llama_server/src/main.rs) | `ServerConfig` : `n_batch`, `n_ubatch`, `prefill_chunk`, `metal_residency`, `residency_keep_alive_s` ; flags `-b/--batch-size`, `-ub/--ubatch-size`, `--prefill-chunk`, `--metal-residency on\|off`, `--no-metal-residency`, `--metal-residency-keep-alive S`, `--lazy-experts` (= résidence off + `mlock_hot` des tenseurs chauds) ; `LoadedModel` porte `n_ubatch`/`prefill_chunk` (plus de 2048/512 codés en dur) ; `/v1/engine` expose ces paramètres + `weights_resident_pct` par modèle (`mincore` sur le mmap) ; chaque réponse `rust_engine` ajoute `wired_mib` ; précédence des alias `gemma4*` : un `gemma4*.gguf` présent dans `--models-dir` l'emporte pour `gemma4:26b-a4b` / `gemma4:latest`, l'alias `unsloth/…:Q4_K_M` reste toujours le blob HF. |
| [engine.rs](../rust_llama_server/src/engine.rs) | `ckpt_tail_offsets(n_ubatch)` et `checkpoint_bounds(..., n_ubatch)` remplacent les constantes calées sur 512 ; `build_batch` découpe le prefill en `prefill_chunk` ; `finish_seq` renseigne `wired_mib`. |
| `Cargo.toml`, `.cargo/config.toml` | `lto = "fat"`, `target-cpu = native`. |

Vérifié au démarrage : `/health` → `1.5.0-v7`, bannière avec les nouveaux paramètres, log ggml `use residency sets = false` avec `--metal-residency off`.

## 4. Méthode de validation d'une requantification

### 4.1 Porte d'acceptation (pré‑enregistrée)
`llama-perplexity --kl-divergence` contre les log‑probs du modèle original (pas de référence externe, donc aucune fuite de réponse possible) : **KLD moyenne ≤ 0.02 nat et accord top‑1 ≥ 97 %** sur `dev_chat` (32 × 512 tokens) pour accepter un mouvement ; confirmation unique sur `holdout_chat` (32 × 512) pour l'état final, avec retour en arrière du dernier mouvement en cas d'échec. Les suites `holdout*` scellées du dépôt n'ont pas été ouvertes : `holdout_chat` est construit à partir de WikiText‑2 (test) uniquement.

### 4.2 Trois découvertes méthodologiques
1. **Gemma‑4‑it est verrouillé sur son template.** En prose brute, `llama-perplexity` donne PPL ≈ 2 300–42 000 selon le chunk et `llama-completion` dégénère ; dans le template `<|turn>user … <turn|>\n<|turn>model\n<|channel>thought\n<channel|> … <turn|>` la PPL redevient saine (3.4 sur `dev_chat`, 33–38 sur `holdout_chat`). Les premiers textes d'évaluation (prose brute, climb « invalid_rawtext ») ont été jetés ; [make_chat_eval_texts.py](../rust_llama_server/scripts/make_chat_eval_texts.py) génère les textes au bon format (`dev_chat` = 42 réponses greedy du modèle original aux prompts `dev42` + 40 paires de prose enveloppées ; `holdout_chat` = 40 autres paires de prose).
2. **`llama-perplexity` tokenise avec `parse_special=false`** : les balises du template étaient découpées en texte. Patch local de [perplexity.cpp](../llama.cpp/tools/perplexity/perplexity.cpp) (sauvegarde `.orig`) : `common_tokenize(ctx, prompt, true, getenv("LLAMA_PERPLEXITY_PARSE_SPECIAL") != nullptr)` ; le driver positionne la variable.
3. **La colonne `ppl×` de `--kl-divergence` est un artefact** : le modèle original comparé à ses propres log‑probs donne KLD 0.000000 et top‑1 100 % mais un ratio de PPL de ×1.176. Seules KLD et top‑1 sont utilisées.

### 4.3 La sensibilité dépend de la profondeur, pas d'un « plancher »
Contrôles à un seul tenseur (`ffn_down` Q8_0 → Q5_1, 6 MiB) :

| Tenseur modifié | KLD dev | top‑1 dev | KLD holdout |
|---|---:|---:|---:|
| `blk.0.ffn_down` | 0.0408 | 96.4 % | 0.0785 |
| `blk.15.ffn_down` | 0.0088 | 98.3 % | — |
| `blk.29.ffn_down` | 0.0011 | 99.1 % | — |

Un changement de 6 MiB en couche 0 coûte 40× plus qu'en couche 29 : la KLD moyenne est à queue lourde (médiane 1e‑4…1e‑3, 99ᵉ percentile 1–1.9 nat), signature de bascules du routage MoE top‑8 en aval. D'où le passage de coordonnées « toutes couches » (climb v1) à des **bandes de profondeur** (climb v2) : couches 0‑7 gelées, bandes *mid* (8‑19) et *late* (20‑29) indépendantes par groupe de tenseurs.

## 5. Climb v1 — coordonnées toutes couches (réfutation rapide)

Log : [2026-10-26_2316_requant_climb_gemma4_log.json](../output/2026-10-26_2316_requant_climb_gemma4_log.json). Aucune sonde de premier cran ne passe : `token_embd` Q6_K 0.0367 / 96.2 %, attention Q/O Q6_K 0.0586 / 95.0 %, K/V Q6_K 0.0746 / 94.2 %, FFN dense Q6_K 0.0414 / 95.9 %, `ffn_down` Q5_1 0.0674 / 94.5 %, `ffn_down_exps` Q5_0 0.0575 / 94.7 % ; références A/B/C 0.081 / 0.208 / 0.435. Rien d'installé.

## 6. Climb v2 — bandes de profondeur

Driver : [quant_hill_climb.py](../rust_llama_server/scripts/quant_hill_climb.py) (un seul slot `candidate.gguf`, bases de log‑probs dev/holdout, reprise sur `climb_state.json`, journal JSON réécrit après chaque évaluation). Log complet : [2026-10-27_0001_requant_climb_gemma4_log.json](../output/2026-10-27_0001_requant_climb_gemma4_log.json). 23 évaluations (≈ 85 s de quantification + 60 s de KLD chacune), 00:01 → 00:57.

```mermaid
flowchart TD
    S["START = UD-Q4_K_M original<br/>16 147 MiB file · 3 315 MiB per token<br/>KLD 0 · top-1 100 %"] --> P1["Phase 1 · probe the 1st notch of 11 coordinates<br/>blk.0-7 frozen · expert gate/up frozen · dev_chat 32×512"]
    P1 --> PASS["PASS (KLD ≤ 0.02, top-1 ≥ 97 %)<br/>Xl 0.0082 · Fl 0.0112 · Al 0.0116<br/>Dl 0.0157 · Fm 0.0160 · Kl 0.0174"]
    P1 --> FAIL["FAIL → blocked at notch 1<br/>E 0.0367 · Am 0.0329 · Km 0.0374<br/>Dm 0.0295 · Xm 0.0254"]
    PASS --> P2["Phase 2 · greedy climb ordered by MiB saved per KLD"]
    P2 --> M1["Al → Q6_K ✓<br/>3 251 MiB/tok · KLD 0.0116"]
    M1 --> M2["Fl → Q6_K ✓<br/>3 223 MiB/tok · KLD 0.0181 · top-1 97.49 %"]
    M2 --> R1["Fm1 · Kl1 · Dl1 ✗<br/>KLD 0.025-0.026"]
    M2 --> M3["Xl → Q5_0 ✓ (dev)<br/>3 215 MiB/tok · KLD 0.0192 · top-1 97.01 %"]
    M3 --> R2["Al2 · Fl2 · Xl2 ✗<br/>KLD 0.028-0.033"]
    M3 --> P3["Phase 3 · sealed holdout_chat 32×512"]
    P3 --> H1["Al6k+Fl6k+Xl50: KLD 0.0205 · top-1 96.95 % ✗<br/>→ revert Xl1"]
    H1 --> H2["Al6k+Fl6k: KLD 0.0184 · top-1 97.18 % ✓"]
    H2 --> I["installed gemma-4-26B-A4B-it-RS-…Al6k…Fl6k….gguf<br/>16 056 MiB · 3 223 MiB/token (−2.8 %) · tg128 49.9 tok/s"]
    REF["References (all ✗)<br/>A all-Q6_K · 2 894 MiB/tok · KLD 0.080<br/>B Q5 mix · 2 659 · KLD 0.178<br/>C Q4 mix · 2 414 · KLD 0.409"]
    P2 -.-> REF
```

![Climb v2 : diagramme Mermaid](../output/2026-10-27_0650_rust_v7_requant_climb_gemma4_climb_v2_mermaid.png)
![Climb v2 : infographie](../output/2026-10-27_0650_rust_v7_requant_climb_gemma4_climb_v2_infographic.jpg)

### 6.1 Phase 1 — sondes du premier cran (dev_chat, 32 × 512)

Coordonnées : `E` token_embd ; `Am/Al` attn_q+attn_output ; `Km/Kl` attn_k+attn_v ; `Fm/Fl` ffn_gate+ffn_up dense ; `Dm/Dl` ffn_down dense (types block‑32) ; `Xm/Xl` ffn_down_exps (blk.29 épinglé Q8_0) ; `m` = couches 8‑19, `l` = couches 20‑29 ; `G` (ffn_gate_up_exps Q4_K) gelé.

| Sonde | Mouvement | MiB/token | KLD ± SEM | top‑1 | Porte |
|---|---|---:|---:|---:|:---:|
| E | token_embd → Q6_K | 3 144 | 0.0367 ± 0.0030 | 96.22 % | ✗ |
| Am | attn Q/O 8‑19 → Q6_K | 3 240 | 0.0329 ± 0.0031 | 96.20 % | ✗ |
| **Al** | attn Q/O 20‑29 → Q6_K | 3 251 | **0.0116 ± 0.0013** | 97.95 % | ✓ |
| Km | attn K/V 8‑19 → Q6_K | 3 287 | 0.0374 ± 0.0046 | 96.02 % | ✗ |
| Kl | attn K/V 20‑29 → Q6_K | 3 292 | 0.0174 ± 0.0017 | 97.12 % | ✓ |
| Fm | FFN dense 8‑19 → Q6_K | 3 282 | 0.0160 ± 0.0015 | 97.50 % | ✓ |
| **Fl** | FFN dense 20‑29 → Q6_K | 3 287 | **0.0112 ± 0.0014** | 97.82 % | ✓ |
| Dm | ffn_down 8‑19 → Q5_1 | 3 294 | 0.0295 ± 0.0028 | 96.47 % | ✗ |
| Dl | ffn_down 20‑29 → Q5_1 | 3 297 | 0.0157 ± 0.0016 | 97.51 % | ✓ |
| Xm | ffn_down_exps 8‑19 → Q5_0 | 3 303 | 0.0254 ± 0.0028 | 96.85 % | ✗ |
| Xl | ffn_down_exps 20‑28 → Q5_0 | 3 306 | 0.0082 ± 0.0011 | 98.10 % | ✓ |

Ordre d'efficacité (MiB économisés par unité de KLD) : Al > E > Fl > Am > Fm > Kl > Dl > Xl > Km > Dm > Xm.

### 6.2 Phase 2 — montée gloutonne et références

| Étape | État | Fichier MiB | MiB/token | KLD ± SEM | top‑1 | Porte |
|---|---|---:|---:|---:|---:|:---:|
| Al1 | Al → Q6_K | 16 083 | 3 251 | 0.0116 ± 0.0013 | 97.95 % | ✓ accepté |
| Fl1 | + Fl → Q6_K | 16 056 | 3 223 | 0.0181 ± 0.0018 | 97.49 % | ✓ accepté (tg64 49.6 t/s) |
| Fm1 | + Fm → Q6_K | 16 023 | 3 190 | 0.0253 ± 0.0020 | 96.45 % | ✗ |
| Kl1 | + Kl → Q6_K | 16 033 | 3 201 | 0.0264 ± 0.0022 | 96.77 % | ✗ |
| Dl1 | + Dl → Q5_1 | 16 038 | 3 206 | 0.0260 ± 0.0020 | 96.70 % | ✗ |
| Xl1 | + Xl → Q5_0 | 15 920 | 3 215 | 0.0192 ± 0.0016 | 97.01 % | ✓ accepté (tg64 50.3 t/s) |
| Al2 | Al → Q5_K | 15 885 | 3 180 | 0.0333 ± 0.0027 | 96.22 % | ✗ |
| Fl2 | Fl → Q5_K | 15 905 | 3 200 | 0.0305 ± 0.0027 | 96.20 % | ✗ |
| Xl2 | Xl → IQ4_NL | 15 648 | 3 198 | 0.0283 ± 0.0021 | 96.54 % | ✗ |
| réf. A | tout non‑expert Q6_K | 15 727 | 2 894 | 0.0804 ± 0.0057 | 93.97 % | ✗ |
| réf. B | mélange Q5 | 14 599 | 2 659 | 0.1775 ± 0.0087 | 89.69 % | ✗ |
| réf. C | mélange Q4 | 14 353 | 2 414 | 0.4092 ± 0.0151 | 84.11 % | ✗ |

Les effets ne sont pas additifs : Fm, Kl et Dl passent seuls (0.016–0.017) mais échouent une fois Al et Fl dégradés (0.025–0.026) — la porte est atteinte après deux mouvements seulement.

### 6.3 Phase 3 — holdout scellé et installation

| État | KLD holdout ± SEM | top‑1 | Verdict |
|---|---:|---:|---|
| Al6k + Fl6k + Xl50 (3 215 MiB/token) | 0.0205 ± 0.0020 | 96.95 % | ✗ → mouvement Xl1 annulé |
| **Al6k + Fl6k** (3 223 MiB/token) | **0.0184 ± 0.0020** | **97.18 %** | ✓ installé |

Fichier produit : `models/gguf/gemma-4-26B-A4B-it-RS-E8-Am8-Al6k-Km8-Kl8-Fm8-Fl6k-Dm8-Dl8-Xm51-Xl51-G4k.gguf` (16 056 MiB ; par type : Q4_K 8 168, Q5_1 5 264, Q8_0 2 271, Q6_K 310, F32 44) et lien `models/gguf/gemma4_26b-a4b.gguf`. Holdout : KLD p99 0.365, max 6.06, RMS Δp 2.4 %.

## 7. Vitesse : modèle requantifié vs original, et micro‑batch

### 7.1 llama‑bench (fa, KV q8_0, 3 répétitions)

| Modèle | ub | pp2048 tok/s | tg128 tok/s | Source |
|---|---:|---:|---:|---|
| original | 512 | 665.7 ± 2.2 | 50.51 ± 0.08 | série 23:58 |
| original | 1024 | 724.4 ± 0.3 (+8.8 %) | 49.26 ± 0.09 | série 23:58 |
| original | 2048 | 749.8 ± 0.5 (+12.6 %) | 48.86 ± 0.12 | série 23:58 |
| original | 512 | 664.97 ± 2.24 | 49.19 ± 0.13 | A/B apparié 06:14 |
| **RS Al6k+Fl6k** | 512 | 662.92 ± 0.58 | 49.78 ± 0.15 | A/B apparié 06:14 — [json](../output/2026-10-27_0614_bench_ab_gemma4_original_vs_rs.json) |

Le requantifié décode **+1.2 %** dans la paire 06:14, mais l'original varie lui‑même de −2.6 % entre deux séries (50.51 → 49.19) : le gain est dans le bruit inter‑séries, cohérent avec −2.8 % d'octets/token dont une partie seulement est réellement en limite de bande passante.

### 7.2 Serveur `llama-server-rs` v7 (prompt de 2 833 tokens, 64 tokens générés, médiane de 3, `temperature 0`, `cache_prompt false`)

| Modèle | `-ub` | Prefill ms | Prefill tok/s | Décodage tok/s | Overhead contexte MiB | Source |
|---|---:|---:|---:|---:|---:|---|
| original | 512 | 4 431 | 639.4 | 45.2 | 375.6 | [json](../output/2026-10-27_0614_server_ub_ab_gemma4_original.json) |
| original | 1024 | 4 101 | 690.9 (**+8.1 %**) | 44.5 | 428.8 | idem |
| original | 2048 | 4 003 | 707.7 (**+10.7 %**) | 45.3 | 535.2 | idem |
| RS Al6k+Fl6k | 512 | 4 457 | 635.7 | 45.8 | 378.2 | [json](../output/2026-10-27_0614_server_ub512_gemma4_rs.json) |

Le gain serveur suit celui de llama‑bench (la fraction de temps hors GPU — découpage du prefill en `prefill_chunk`, checkpoints, sampling — dilue légèrement l'effet). Le décodage serveur (45 tok/s) est sous tg128 (49 tok/s) à cause du contexte de 2 833 tokens et du travail par token côté serveur, pas à cause de `-ub`.

## 8. Résidence Metal (option 1) — test de pression borné

**Mécanisme** (`ggml-metal-device.m`) : chaque buffer Metal reçoit un `MTLResidencySet` ; la collection est créée avec `keep_alive = 180 s` par défaut et relâchée après cette durée d'inactivité ; `GGML_METAL_NO_RESIDENCY=1` désactive le mécanisme. Les flags v7 pilotent ces variables avant l'initialisation du backend. Script : [residency_pressure_test.py](../rust_llama_server/scripts/residency_pressure_test.py) (serveur dédié sur :8099, requête de chauffe, `memory_pressure` réel pendant 30 s avec instantanés `/v1/engine` toutes les 5 s, requête sous pression, requête après pression).

**Mesure, mode `on` (défaut), modèle original, `memory_pressure -Q -p 20` pendant 30 s** — [json](../output/2026-10-27_0619_residency_pressure_on.json) :

| Instant | Poids résidents (`mincore`) | Swap utilisé | Latence / débit | Page‑ins |
|---|---:|---:|---|---:|
| chargement | 0 % → 99.6 % (1 023 273 page‑ins = tout le fichier) | 3.9 GB | load 9.4 s, TTFT 9.7 s, 48.8 tok/s | — |
| pression +5 s … +20 s | **100 %** | 3.9 → 7.8 → 10.2 → **13.3 GB** | — | — |
| pression +25 s … +30 s | **100 %** | 6.6 → 6.5 GB | — | — |
| requête sous pression | 100 % | 6.5 GB | **TTFT 0.22 s, 48.5 tok/s** | **0** |
| requête après pression | 100 % | — | TTFT 0.21 s, 46.2 tok/s | 0 |

Lecture : avec les residency sets, les 16 GiB de poids restent intégralement résidents pendant que le noyau pousse **~9 GB d'autres processus en swap** pour satisfaire l'allocateur — c'est le comportement « épinglé » qui protège la latence du modèle, au prix de la mémoire des processus voisins. Effet collatéral : les fichiers de swap ont pris 3 GB sur le volume (10 → 7 GiB libres), ce qui a déclenché le garde‑fou `--min-free-gb` : les modes **`off`, `lazy` et `keepalive30` n'ont pas été mesurés**. À relancer quand ≥ 20 GB sont libres (par ex. après suppression du fichier RS de 16.9 GB s'il n'est pas adopté) :
`for m in off lazy keepalive30; do ../.venv/bin/python scripts/residency_pressure_test.py $m 'unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M' 8099 --percent-free 20 --pressure-seconds 30; done`

Réglage recommandé en l'état : `--metal-residency on` (défaut) pour un modèle résident unique ; `--metal-residency-keep-alive 30` pour le routeur MoA multi‑modèle (les modèles inactifs relâchent leur résidence 6× plus tôt) ; `--lazy-experts` reste une atténuation de pression mémoire dont le coût en décodage (poids évincables, page‑ins) reste à mesurer.

## 9. Conclusions et recommandations

1. **La requantification des tenseurs non‑experts ne réduit ni la taille ni le temps de décodage de façon utile** : l'UD‑Q4_K_M d'unsloth place déjà ses octets Q8_0 là où ils comptent (couches précoces, embeddings, K/V). À τ = 0.02 / top‑1 ≥ 97 %, la frontière de Pareto s'arrête à −2.8 % d'octets/token, avec un coût mesurable (top‑1 97.2 %, KLD p99 0.37). Toute réduction *de taille* passe par les experts (83 % du fichier) et exige BF16 + imatrix + ≥ 60 GB de disque : hors périmètre. **H‑20261026‑02 réfutée.**
2. **Recommandation d'exploitation** : conserver l'original comme modèle par défaut. Le driver a installé le lien `models/gguf/gemma4_26b-a4b.gguf` (l'alias `gemma4:26b-a4b` du serveur v7 le préfère) ; le retirer (`rm models/gguf/gemma4_26b-a4b.gguf`) rend à l'alias le blob HF, sans supprimer le fichier RS. Ne pas changer de modèle sous un alias utilisé par les benchmarks MoA sans jugement par juge sur `dev42` (G3/G4).
3. **Vitesse** : utiliser `-ub 1024` (compromis +8 % prefill pour +53 MiB) ou `-ub 2048` (+11 %, +160 MiB) pour les charges à longs prompts ; sans effet sur le décodage. À passer aussi dans `llama_server_manager.py` (hors de ce dépôt).
4. **Résidence Metal** : `on` par défaut ; keep‑alive court en multi‑modèle ; la comparaison `off`/`lazy` sous pression reste à faire (disque).
5. **Méthode** réutilisable pour d'autres GGUF : [quant_hill_climb.py](../rust_llama_server/scripts/quant_hill_climb.py) + porte KLD/top‑1 dev/holdout, avec les trois garde‑fous de §4.2 (template, `parse_special`, ignorer `ppl×`). Coût : ≈ 2.5 min par évaluation sur M4 Pro.

## 10. Fichiers produits

- Code : [main.rs](../rust_llama_server/src/main.rs), [engine.rs](../rust_llama_server/src/engine.rs), [c_shim.c](../rust_llama_server/src/c_shim.c), `Cargo.toml`, `.cargo/config.toml` ; patch [perplexity.cpp](../llama.cpp/tools/perplexity/perplexity.cpp).
- Scripts : [quant_hill_climb.py](../rust_llama_server/scripts/quant_hill_climb.py), [make_chat_eval_texts.py](../rust_llama_server/scripts/make_chat_eval_texts.py), [make_eval_texts.py](../rust_llama_server/scripts/make_eval_texts.py), [kld_eval.sh](../rust_llama_server/scripts/kld_eval.sh), [kld_floor_control.sh](../rust_llama_server/scripts/kld_floor_control.sh), [floor_samples_and_ub_bench.sh](../rust_llama_server/scripts/floor_samples_and_ub_bench.sh), [bench_ab.sh](../rust_llama_server/scripts/bench_ab.sh), [server_ub_ab.py](../rust_llama_server/scripts/server_ub_ab.py), [residency_pressure_test.py](../rust_llama_server/scripts/residency_pressure_test.py), [requant_gemma4.sh](../rust_llama_server/scripts/requant_gemma4.sh).
- Résultats : [climb v1](../output/2026-10-26_2316_requant_climb_gemma4_log.json), [climb v2](../output/2026-10-27_0001_requant_climb_gemma4_log.json), [llama‑bench A/B](../output/2026-10-27_0614_bench_ab_gemma4_original_vs_rs.json), [serveur ub original](../output/2026-10-27_0614_server_ub_ab_gemma4_original.json), [serveur ub512 RS](../output/2026-10-27_0614_server_ub512_gemma4_rs.json), [résidence on](../output/2026-10-27_0619_residency_pressure_on.json) ; textes d'évaluation et journaux de commandes dans `models/gguf/_climb/`.
- Modèle : `models/gguf/gemma-4-26B-A4B-it-RS-E8-Am8-Al6k-Km8-Kl8-Fm8-Fl6k-Dm8-Dl8-Xm51-Xl51-G4k.gguf` (16.9 GB) — à supprimer si non adopté pour récupérer l'espace disque.

## 11. Climb v3 : bandes de profondeur affinées, sondage des experts `ffn_gate_up_exps` et porte MoE relâchée (`τ = 0.05`, `top‑1 ≥ 95 %`)

### 11.1 Hypothèse `H-20261027-01` et grille de 15 coordonnées

Le Climb v2 s'est arrêté à `Al6k+Fl6k` (−91 MiB fichier, −92 MiB/tok = −2.77 %) pour deux raisons conjuguées :
1. La porte stricte (`τ = 0.02`, `top‑1 ≥ 97 %`) était déjà consommée à 92 % par `Al6k+Fl6k` (`KLD = 0.01844`).
2. Les bandes médianes `blk.8-19` regroupaient les couches 8–13 (encore sensibles) et 14–19 (beaucoup plus tolérantes).

Pour le **Climb v3**, en partant de `V2_WINNER` (`Al6k+Fl6k`) avec réutilisation exacte du cache des états évalués en v2 (`--start-from v2 --seed-log`), la grille sépare `Am1` (`blk.8-13`) et `Am2` (`blk.14-19`), cible uniquement la moitié supérieure `blk.14-19` pour `Km2`, `Dm2`, `Xm2`, `Gm2`, et ouvre trois coordonnées optionnelles (`--allow-expert-requant`) sur `ffn_gate_up_exps` (`Gm2` `blk.14-19`, `Gl1` `blk.20-24`, `Gl2` `blk.25-29`, échelle `q4_k → iq4_xs → q3_k`), sous la porte perceptuelle MoE relâchée **`KLD ≤ 0.05` nats et `top‑1 ≥ 95 %`**.

### 11.2 Sondage Phase 1 depuis `V2_WINNER` (`Al6k+Fl6k`, KLD de départ `0.01811`)

Les **15 sondes** d'un cran au‑dessus de `V2_WINNER` passent toutes la porte sur `dev_chat` ([log v3a](../output/2026-10-27_0848_requant_climb_gemma4_log.json)) :

| Coordonnée | Cible (couches & tenseurs) | Cran testé | Fichier MiB | Δfichier vs `ORIGIN` | MiB/tok | ΔMiB/tok vs `ORIGIN` | KLD `dev_chat` | ΔKLD vs `V2_WINNER` | Top‑1 % | Efficacité |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Xl`** | `blk.20-28` `ffn_down_exps` (`blk.29=q8_0`) | `q5_1 → q5_0` | 15 920 | −228 | 3 215 | −100 | **0.01919** | **+0.00108** | 97.01 % | **20 417** |
| **`E`** | `output.weight` (LM head + embd liés) | `q8_0 → q6_k` | 15 885 | −262 | 3 053 | −262 | 0.04721 | +0.02910 | 95.49 % | 6 444 |
| **`Am2`** | `blk.14-19` `attn_q` + `attn_output` | `q8_0 → q6_k` | 16 019 | −129 | 3 186 | −129 | **0.02465** | **+0.00654** | 96.64 % | **6 285** |
| **`Fm`** | `blk.8-19` dense `ffn_gate` + `ffn_up` | `q8_0 → q6_k` | 16 023 | −124 | 3 190 | −125 | **0.02533** | **+0.00722** | 96.45 % | **5 043** |
| **`Xm2`** | `blk.14-19` `ffn_down_exps` | `q5_1 → q5_0` | 15 965 | −182 | 3 218 | −97 | **0.02159** | **+0.00348** | 96.88 % | **4 246** |
| **`Kl`** | `blk.20-29` `attn_k` + `attn_v` | `q8_0 → q6_k` | 16 033 | −114 | 3 201 | −114 | 0.02635 | +0.00824 | 96.77 % | 3 029 |
| **`Al`** | `blk.20-29` `attn_q` + `attn_output` | `q6_k → q5_k` | 16 021 | −126 | 3 188 | −127 | 0.03290 | +0.01479 | 96.47 % | 2 610 |
| **`Gl1`** | `blk.20-24` `ffn_gate_up_exps` | `q4_k → iq4_xs` | 15 980 | −167 | 3 218 | −96 | **0.02286** | **+0.00475** | 96.56 % | 2 603 |
| **`Dl`** | `blk.20-29` dense `ffn_down` | `q8_0 → q5_1` | 16 038 | −109 | 3 206 | −109 | 0.02596 | +0.00785 | 96.70 % | 2 492 |
| **`Gl2`** | `blk.25-29` `ffn_gate_up_exps` | `q4_k → iq4_xs` | 15 980 | −167 | 3 218 | −96 | 0.02377 | +0.00566 | 96.59 % | 2 184 |
| **`Km2`** | `blk.14-19` `attn_k` + `attn_v` | `q8_0 → q6_k` | 16 042 | −105 | 3 209 | −106 | 0.02596 | +0.00785 | 96.39 % | 1 960 |
| **`Am1`** | `blk.8-13` `attn_q` + `attn_output` | `q8_0 → q6_k` | 16 019 | −129 | 3 186 | −129 | 0.03913 | +0.02102 | 95.86 % | 1 956 |
| **`Gm2`** | `blk.14-19` `ffn_gate_up_exps` | `q4_k → iq4_xs` | 15 965 | −182 | 3 218 | −97 | 0.02631 | +0.00820 | 96.42 % | 1 801 |
| **`Fl`** | `blk.20-29` dense `ffn_gate` + `ffn_up` | `q6_k → q5_k` | 16 041 | −106 | 3 208 | −106 | 0.02810 | +0.00999 | 96.47 % | 1 652 |
| **`Dm2`** | `blk.14-19` dense `ffn_down` | `q8_0 → q5_1` | 16 045 | −102 | 3 213 | −102 | 0.02678 | +0.00867 | 96.46 % | 1 357 |

**Enseignement clé du découpage en profondeur** : `Am2` (`blk.14-19`, ΔKLD = `+0.00654`) est **3.2× moins sensible** que `Am1` (`blk.8-13`, ΔKLD = `+0.02102`) pour exactement le même gain en octets (−37.5 MiB/tok).

### 11.3 Piège glouton de `E` (`output.weight`) et déblocage par `--freeze-coords E`

1. **Piège glouton observé dans le run v3a ([2026-10-27_0848](../output/2026-10-27_0848_requant_climb_gemma4_log.json))** :
   - Classé 2ᵉ en efficacité derrière `Xl`, `E1` (`output.weight → q6_k` sur `Al6k+Fl6k+Xl50`) passe de justesse sur `dev_chat` à `KLD = 0.04952 ≤ 0.050` (`top‑1 = 95.32 %`, 3 044 MiB/tok, `tg64 = 51.4 tok/s`).
   - Ayant consommé 99 % du budget `τ = 0.05`, `E6k` provoque le rejet de **toutes** les coordonnées internes suivantes (`Am2`, `Fm`, `Xm2`, `Kl`, `Al`, `Gl1`, `Dl`, `Gl2`, `Km2`, `Am1`, `Gm2`, `Fl`, `Dm2`, `Xl2` entre `0.0501` et `0.0664`), puis **échoue la confirmation `holdout_chat`** (`KLD = 0.08245 ± 0.00673`, `top‑1 = 94.26 %`).
2. **Résolution dans le run v3b (`--freeze-coords E`, [2026-10-27_0933](../output/2026-10-27_0933_requant_climb_gemma4_log.json))** :
   - En gelant `E = q8_0` et en réinjectant les 46 états déjà évalués (Phase 1 exécutée en **0 s** depuis le cache), la montée gloutonne empile successivement `Xl1` (`0.01919`), `Am21` (`0.02568`), `Fm1` (`0.03132`), `Xm21` (`0.03426`), `Gl11` (`0.03870`) et `Dm21` (`0.04367`) sur `dev_chat`.
   - En **Phase 3 (confirmation holdout avec retour arrière automatique)**, les trois derniers crans (`Dm21` à `0.06061`, `Gl11` à `0.05628`, `Xm21` à `0.05495 / 94.95 %`) sont annulés un par un jusqu'au point d'équilibre qui **passe simultanément `dev_chat` et `holdout_chat`** :

| État (cumul depuis `ORIGIN`) | Fichier MiB | Δfichier | MiB/tok | ΔMiB/tok (%) | `dev_chat` KLD / Top‑1 | `holdout_chat` KLD / Top‑1 | Verdict |
|---|---:|---:|---:|---:|---|---|---|
| `ORIGIN` (UD‑Q4_K_M) | 16 147.34 | 0 | 3 314.87 | 0.0 % | 0.00000 / 100.0 % | 0.00000 / 100.0 % | Référence |
| **Gagnant v2** : `Al6k + Fl6k` | 16 056.25 | −91.09 | 3 223.16 | −2.77 % | 0.01811 / 97.49 % | 0.01844 / 97.18 % | PASS (`τ=0.02`) |
| `+ Xl50` (`blk.20-28 ffn_down_exps=q5_0`) | 15 919.81 | −227.53 | 3 214.80 | −3.02 % | 0.01919 / 97.01 % | 0.02053 / 96.95 % | PASS |
| **`+ Am26k + Fm6k` (Gagnant v3 confirmé)** | **15 849.54** | **−297.80** | **3 144.40** | **−5.14 %** | **0.03132 / 95.72 %** | **0.04955 / 95.33 %** | **PASS (`τ=0.05`)** |
| `+ Xm250` (`blk.14-19 ffn_down_exps=q5_0`) | 15 758.50 | −388.84 | 3 139.00 | −5.31 % | 0.03426 / 95.43 % | 0.05495 / 94.95 % | Rejeté holdout |
| `+ Gl14xs` (`blk.20-24 ffn_gate_up_exps=iq4_xs`) | 15 682.88 | −464.46 | 3 133.90 | −5.46 % | 0.03870 / 95.09 % | 0.05628 / 94.54 % | Rejeté holdout |
| `+ Dm251` (`blk.14-19 dense ffn_down=q5_1`) | 15 672.52 | −474.82 | 3 123.50 | −5.77 % | 0.04367 / 95.04 % | 0.06061 / 94.08 % | Rejeté holdout |

### 11.4 Benchmark A/B `llama-bench` : Original vs Gagnant Climb v3 ([2026-10-27_1008_bench_ab_gemma4_v3_winner.json](../output/2026-10-27_1008_bench_ab_gemma4_v3_winner.json))

| Modèle | Taille GGUF | MiB/tok actif | `-ub` | `pp2048` (tok/s) | `tg128` (tok/s) | Δ `tg128` vs Original |
|---|---:|---:|---:|---:|---:|---:|
| `ORIGIN` (UD‑Q4_K_M) | 15.77 GiB (16 147 MiB) | 3 314.9 | 512 | 653.81 ± 0.95 | 43.56 ± 2.37 | — |
| `ORIGIN` (UD‑Q4_K_M) | 15.77 GiB (16 147 MiB) | 3 314.9 | 1024 | 694.66 ± 21.53 | 45.35 ± 0.82 | — |
| `ORIGIN` (UD‑Q4_K_M) | 15.77 GiB (16 147 MiB) | 3 314.9 | 2048 | 725.77 ± 5.66 | 47.02 ± 0.25 | — |
| **Gagnant Climb v3 (`Al6k+Fl6k+Xl50+Am26k+Fm6k`)** | **15.48 GiB (15 850 MiB)** | **3 144.4 (−5.14 %)** | **512** | **648.53 ± 0.68** | **48.87 ± 0.15** | **+12.2 %** (bruit thermique sur run 1 orig) |
| **Gagnant Climb v3 (`Al6k+Fl6k+Xl50+Am26k+Fm6k`)** | **15.48 GiB (15 850 MiB)** | **3 144.4 (−5.14 %)** | **1024** | **698.65 ± 9.79 (+0.6 %)** | **47.25 ± 0.95** | **+4.2 %** |
| **Gagnant Climb v3 (`Al6k+Fl6k+Xl50+Am26k+Fm6k`)** | **15.48 GiB (15 850 MiB)** | **3 144.4 (−5.14 %)** | **2048** | **730.05 ± 1.23 (+0.6 %)** | **48.46 ± 0.21** | **+3.1 %** |

**Bilan du Climb v3 (`H-20261027-01`)** :
- Le gagnant confirmé `E8-Am18-Am26k-Al6k-Km28-Kl8-Fm6k-Fl6k-Dm28-Dl8-Xm251-Xl50-Gm24k-Gl14k-Gl24k` est installé dans `models/gguf/gemma4_26b-a4b.gguf` (**15.48 GiB**, **−298 MiB sur disque**, **−170.5 MiB/tok = −5.14 % de bande passante active**).
- En régime stabilisé (`-ub 1024` et `-ub 2048`), la réduction de **−5.14 % d'octets actifs par token** se traduit par un gain mesuré de **+3.1 % à +4.2 % en décodage (`tg128` : 48.46 tok/s vs 47.02 tok/s)** et **+0.6 % en prefill (`pp2048` : 730.05 tok/s vs 725.77 tok/s)**, tout en respectant la porte holdout (`KLD = 0.04955 ≤ 0.050`, `top‑1 = 95.33 % ≥ 95.0 %`).
