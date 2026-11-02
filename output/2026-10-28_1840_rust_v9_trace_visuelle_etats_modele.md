# llamaserver.rust v9 — trace visuelle des états du modèle (temps réel, relecture pas à pas, fourche)

**Date**: 2026-10-28 18:40

## 1. Résumé

- **Objet** : ajouter au serveur Rust ([rust_llama_server](../rust_llama_server)) la possibilité de **voir en temps réel** et de **capturer / rejouer étape par étape** les états internes d'un modèle pendant une génération — token échantillonné et K meilleurs candidats, entropies (top‑K normalisée et vocabulaire complet), projection U‑Space du pas, drafts spéculatifs acceptés/rejetés, checkpoints SWA, progression du prefill, occupation des slots KV, composition du batch, durée de chaque `llama_decode` et empreinte mémoire — avec une interface embarquée dans le binaire (`GET /viz`) et une **fourche** depuis n'importe quelle étape (`trace_fork`).
- **Implémentation** (zéro dépendance, comme le reste du serveur) : nouveau module [trace.rs](../rust_llama_server/src/trace.rs) (concentrateur de sessions borné en nombre / événements / octets, abonnés SSE), hooks dans [engine.rs](../rust_llama_server/src/engine.rs) (`admit`, `build_batch`, `sample_and_process`, `verify_draft`, `finish_seq`, boucle principale), routes `/v1/trace/*` + `/viz` dans [main.rs](../rust_llama_server/src/main.rs), interface [viz.html](../rust_llama_server/src/viz.html) (HTML/CSS/JS sans bibliothèque, `include_str!`), test de fumée [trace_smoke.py](../rust_llama_server/scripts/trace_smoke.py).
- **Vérification** ([json](../output/2026-10-28_1840_rust_v9_trace_verification.json)) sur `qwen2.5_0.5b`, 2 slots :
  - capture : 47 tokens → 47 `tok` + 47 `step` + `start`/`prefill`/`end`, indices consécutifs, positions KV croissantes, **texte reconstitué depuis les pièces == contenu de la réponse** ;
  - flux live : `hello`, puis `start … end` reçus dans l'ordre pendant la génération (navigateur réel piloté par DevTools : 554 tokens affichés en mode « temps réel » 2,5 s après le clic, suivi automatique, 1 111 événements) ;
  - concurrence : 2 requêtes simultanées → événements `step` partagés montrant `par‑A` en décodage (1 token) et `par‑B` en prefill (39 tokens) **dans le même batch** ;
  - spéculatif : 72 drafts proposés / 59 acceptés tracés (`spec`), 59 tokens marqués `j > 0` ;
  - fourche : prompt = 43 + 10 tokens de la session source, **52 / 53 tokens réutilisés du KV** (prefill 12–16 ms), champ `fork` dans `start` ;
  - surcoût : requêtes non tracées **inchangées** (247,7 tok/s = ligne de base) ; requête tracée top‑10 : +309 µs/token sur ce modèle de 0,5 B, dont **+259 µs viennent du sampler v8 dès qu'on demande des logprobs** (`logprobs: true` seul : +259 µs ; `uspace` seul : +272 µs) — la trace proprement dite (pièces, JSON, concentrateur) coûte **≈ 40 µs/token**, soit ~0,2 % sur gemma4 (20 ms/token).

## 2. Ce qui manquait en v8

| Besoin | v8 | Conséquence |
|---|---|---|
| Voir l'état du modèle pendant la génération | `logprobs` (candidats) et bloc `uspace` agrégé **en fin de réponse** | aucune vue par pas de l'entropie, du cône U‑Space, des drafts, des slots |
| État du moteur (batch continu, slots KV, prefill vs décodage, ms par pas) | compteurs cumulés dans `/v1/engine` | impossible de relier un pas de décodage à ce que faisaient les autres séquences |
| Rejouer une génération | rien | pas de relecture, pas d'export, pas de comparaison de deux générations |
| Repartir d'une étape avec d'autres paramètres | reformuler tout le prompt côté client | re‑templating, perte du préfixe KV exact, pas de lien avec la session d'origine |

## 3. Architecture v9

```mermaid
flowchart LR
    subgraph HTTP["Threads HTTP"]
        R["POST /v1/chat/completions<br/>trace: true | {id, topk}<br/>trace_fork: {id, at}"] --> P["prepare_in_http<br/>tokens du prompt<br/>(fourche : prompt + N tokens<br/>de la session source)"]
    end
    subgraph ENG["Thread moteur (1 par modèle)"]
        P --> A["admit<br/>→ start"]
        A --> B["build_batch<br/>→ ckpt (SWA)"]
        B --> D["llama_decode<br/>(Metal, batch continu)"]
        D --> S["sample_and_process<br/>→ tok : K candidats, H_topK,<br/>H_vocab, z U-Space, j"]
        S --> V["verify_draft<br/>→ spec (d, a)"]
        V --> E["finish_seq<br/>→ end (texte, bilan)"]
        D --> ST["→ step : ms, batch,<br/>slots KV, MiB (partagé)"]
    end
    subgraph HUB["trace::TraceHub (Mutex)"]
        Q[("sessions bornées<br/>--trace-sessions / -events / -mib<br/>événements Arc&lt;str&gt; partagés")]
        SUB["abonnés SSE<br/>try_send, canal 8192"]
    end
    A --> Q
    B --> Q
    S --> Q
    V --> Q
    E --> Q
    ST --> Q
    Q --> SUB
    SUB --> L["GET /v1/trace/live[?id]<br/>SSE + keepalive"]
    Q --> G["GET /v1/trace/session?id<br/>sessions · save · clear · stats"]
    L --> UI["GET /viz (embarquée)<br/>temps réel · relecture pas à pas<br/>· import/export · fourche"]
    G --> UI
    UI -. "trace_fork {id, at}" .-> R
```

![Pipeline de trace v9 (Mermaid)](../output/2026-10-28_1840_rust_v9_trace_visuelle_etats_modele_pipeline_mermaid.png)

![Pipeline de trace v9 (infographie)](../output/2026-10-28_1840_rust_v9_trace_visuelle_etats_modele_pipeline_infographic.jpg)

### 3.1 Concentrateur ([trace.rs](../rust_llama_server/src/trace.rs))

- `TraceHub` global (`OnceLock`), un `Mutex` léger : les événements sont **sérialisés une fois** en JSON (`Arc<str>`) puis partagés par la session (relecture) et par tous les abonnés (live). Un `step` moteur commun à N séquences tracées est stocké N fois par référence, diffusé une fois.
- Bornes : `--trace-sessions` (32), `--trace-events` par session (16 384, au‑delà les événements sont diffusés mais non conservés, compteur `dropped`), `--trace-mib` global (96 MiB, éviction des sessions terminées les plus anciennes). Les tokens du prompt et les tokens générés d'une session sont conservés à part (entiers) pour la fourche, indépendamment du cap.
- Abonnés : canal synchrone de 8 192 événements par abonné, `try_send` (un client lent perd des événements — compteur `subscriber_lost` — sans jamais bloquer le moteur) ; un abonné déconnecté est retiré à la diffusion suivante.
- Modes : `--trace off` (rien, routes en 503), `on` (défaut : capture des requêtes `"trace": true | {id, topk}`), `all` (toutes les requêtes). Env `LLAMA_TRACE`, `LLAMA_TRACE_DIR`.

### 3.2 Hooks moteur ([engine.rs](../rust_llama_server/src/engine.rs))

| Événement | Où | Champs |
|---|---|---|
| `start` | `admit` | `n_ctx`, `n_prompt`, `n_cached`, `kv_reset`, `cache_restored`, `temp`, `seed`, `max_tokens`, `spec`, `topk`, `stream`, `concurrent`, `queue_ms`, `prep_ms`, `uspace_cats`, `fork`, `prompt_preview` (fin du prompt détokenisée, ≤ 1 500 o) |
| `prefill` | pas 5, phase prefill | `n_past`, `n_prompt`, `chunk`, `step`, `t` |
| `ckpt` | `build_batch` | `at`, `bytes` (checkpoint SWA, gemma4 sans `--swa-full`) |
| `tok` | `sample_and_process` | `i`, `t`, `step`, `pos`, `id`, `p`, `lp`, `h` (entropie top‑K), `hf` (entropie vocab. complet, sampler v8), `top` = `[[id, pièce, logprob] × K]`, `z` (projection U‑Space centrée, `USpaceBasis::project_topk_centered`), `j` (rang dans la vérification d'un draft) |
| `spec` | `verify_draft` | `d` proposés, `a` acceptés, `ok` (retrait KV) |
| `step` | fin de pas, **avant** la clôture des séquences | `ms` (pas complet, GPU compris), `n_tok`/`n_decode`/`n_draft`/`n_prefill`, `n_ctx`, `footprint_mib`, `slots[] = {slot, sid, phase, n_past, n_prompt, n_kv, chunk}` |
| `end` / `error` | `finish_seq` / échec `llama_decode` | `finish`, `n_gen`, `prompt_ms`, `predicted_ms`, `tok_s`, `decode_steps`, `spec{}`, `early_stop`, `text` (contenu final) |

- Une séquence non tracée ne paie qu'un test d'`Option` par token et par pas ; une séquence tracée demande au sampler ses K candidats (`k_call = max(top_logprobs, 20 si uspace, topk)`) et l'entropie du vocabulaire complet, puis sérialise ~450 o par token.
- **Fourche** (`"trace_fork": {"id": …, "at": N}`) : `prepare_in_http` remplace le template de chat par `prompt_tokens ⧺ gen_tokens[..N]` de la session source (aucun re‑templating) ; la politique de slot existante (plus long préfixe commun) rend la fourche quasi gratuite quand le KV de la session source est encore dans un slot (52/53 tokens réutilisés mesurés). La nouvelle session est tracée par défaut et porte `fork: {id, at}`.
- `rust_engine.trace_id` est renvoyé dans la réponse (non‑stream et dernier morceau SSE).

### 3.3 API ([main.rs](../rust_llama_server/src/main.rs))

| Route | Rôle |
|---|---|
| `GET /viz` | interface embarquée (`?session=<id>`, `?step=<n>`, `?live=0`) |
| `GET /v1/trace/live[?id=…]` | SSE : `hello` (liste des sessions) puis événements, keepalive 15 s |
| `GET /v1/trace/sessions` | résumés (id, modèle, slot, état, tokens, octets, `start`, `end`) |
| `GET /v1/trace/session?id=…` (ou `/v1/trace/session/<id>`) | session complète : résumé, `prompt_tokens`, `events[]` |
| `POST /v1/trace/save {id, path?}` | écrit `<--trace-dir>/<id>.json` (défaut `output/traces/llama_server_rs/`) |
| `DELETE /v1/trace/session?id=…`, `POST /v1/trace/clear`, `GET /v1/trace/stats` | gestion |
| `/v1/engine` | bloc `trace` (mode, sessions, abonnés, octets, bornes, totaux) ; version `1.7.0-v9` |

Toutes les réponses portent désormais `Access-Control-Allow-Origin: *` (+ `OPTIONS` 204) : l'interface peut être servie depuis une autre origine.

### 3.4 Interface `/viz` ([viz.html](../rust_llama_server/src/viz.html))

- **Temps réel** : `EventSource` sur `/v1/trace/live`, dédoublonnage par clé d'événement (une session peut être vue à la fois par le snapshot `/v1/trace/session` et par le flux), mode « suivre » ; lancement d'une génération tracée depuis le formulaire (modèle, prompt, T°, max, seed, top‑K, spéculatif, porte U‑Space, raisonnement) avec identifiant choisi côté client pour filtrer avant la réponse.
- **Relecture** : transport ⏮ ◀ ▶ ▶| ⏭, curseur, vitesse ×0,25…×32, cadence **temps réel** (écarts `t` enregistrés) ou fixe, raccourcis clavier ; import d'un JSON exporté (glisser‑déposer), export, sauvegarde serveur.
- **Vues** : ruban de tokens coloré par entropie top‑K / entropie vocab. / surprise (bord pointillé = token vérifié dans un draft), distribution top‑K du pas (token échantillonné surligné, cas « hors top‑K »), signaux par pas (canvas, marques ▲ checkpoint et ● drafts, clic pour se déplacer), U‑Space du pas (z_t centré + trace pondérée `(H_t+0,05)`, dominante calculée comme `USpaceAcc::snapshot`), moteur & slots KV (barres `n_kv` / `n_past` / morceau du pas, courbe ms par pas et tokens du batch), texte reconstitué (contenu final à la fin), journal des événements.
- **Fourche** : bouton « Fourcher à l'étape » → `trace_fork` depuis le curseur avec les paramètres du formulaire ; la session fille apparaît avec sa filiation.

![Interface /viz en temps réel pendant une génération (567 tokens suivis, slot 0 en décodage)](../output/2026-10-28_1840_rust_v9_trace_visuelle_etats_modele_ui_temps_reel.png)

![Relecture étape 20/32 : deux séquences concurrentes visibles dans l'état des slots (par‑A et par‑B en décodage dans le même pas)](../output/2026-10-28_1840_rust_v9_trace_visuelle_etats_modele_ui_relecture.png)

![Fourche depuis l'étape 0 d'une session (68/69 tokens réutilisés du KV, T° 1,3, spéculatif)](../output/2026-10-28_1840_rust_v9_trace_visuelle_etats_modele_ui_fourche.png)

## 4. Vérification

Serveur : `llama-server-rs --port 8099 --models-dir models/gguf -np 2 -c 4096 --preload qwen2.5_0.5b --trace on [--spec-type ngram-simple --draft-max 8]` ; détail dans [2026-10-28_1840_rust_v9_trace_verification.json](../output/2026-10-28_1840_rust_v9_trace_verification.json).

| Vérification | Résultat |
|---|---|
| `scripts/trace_smoke.py` (capture, relecture, live, fourche, save, stats, `/viz`, 404) | **18 / 18** ✓ |
| Cohérence d'une session (47 tokens) | `i` consécutifs, `pos` croissants, pièces ⧺ == contenu, 47 `step` avec `slots[]` et `ms` |
| Flux live (abonné connecté avant la requête) | `hello`, `start`, `prefill`, 16 `tok`, 16 `step`, `end` — `end` dernier événement de la session |
| 2 requêtes concurrentes (`-np 2`) | 31 / 32 pas partagés ; pas 91 : `par‑A` décodage (1 token) + `par‑B` prefill (39 tokens), `n_tok = 40` |
| Spéculatif (`ngram-simple`, `n=4`, `n_max=8`, phrase répétée) | 72 proposés / 59 acceptés, 9 événements `spec`, 59 tokens `j > 0` |
| Fourche `at=10` puis `at=545` | prompt 43+10 et 69+545 tokens ; 52/53 puis 613/614 tokens réutilisés du KV ; prefill 12–16 ms |
| Navigateur réel (Chrome headless piloté par DevTools) | génération depuis le formulaire : 554 tokens affichés à t+2,5 s en mode temps réel, 585 à la fin ; ⇧← ×4 → relecture à l'étape 545 ; fourche depuis l'UI OK |
| Surcoût (greedy, 256 tokens, médiane de 3–5 runs) | off 247,7 tok/s (4,037 ms/tok) ; `logprobs` top‑10 seul +259 µs ; `uspace` seul +272 µs ; trace top‑1 +272 µs ; **trace top‑10 +309 µs** → part propre à la trace ≈ 40 µs/token |

## 5. Limites et suites

- Les sessions vivent **en mémoire** du serveur (bornées) : exporter (`POST /v1/trace/save` ou bouton) ce qui doit survivre à un redémarrage ; le répertoire par défaut `output/traces/llama_server_rs/` est exempté des règles de nommage datées (traces).
- Les événements `ckpt` n'apparaissent qu'avec un modèle à fenêtre glissante sans `--swa-full` (gemma4) ; non exercés ici (modèle de test dense).
- Le surcoût visible sur un modèle de 0,5 B vient à 85 % du sampler v8 dès que des logprobs sont demandés (scan top‑K + entropie du vocabulaire) ; une optimisation éventuelle (heap partiel, entropie élaguée plus agressive) profiterait aussi à `logprobs` et à `uspace`.
- Pistes : comparaison côte à côte de deux sessions (mère / fille d'une fourche) dans l'UI, capture optionnelle de l'état KV complet à une étape (`llama_state_seq_get_data`) pour une fourche indépendante du slot, export JSONL en continu vers `--trace-dir`.
