# llamaserver.rust v9.3 — archive des sessions, relecture sans modèle, documentation en ligne

**Date**: 2026-10-29 10:55

Suite de la trace visuelle v9 ([v9/v9.1/v9.2](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique.md)). Demande : *« Persiste les infos des sessions sur disque pour rejeux et analyses plus tard sans avoir besoin de charger le modèle (le modèle peut ne pas être disponible). Documente l'interface graphique et les concepts avec une documentation en ligne. »*

## 1. Persistance et relecture

```mermaid
flowchart LR
  ENG["moteur : fin de session<br/>(end / error)"] -->|"TraceHub.finish"| MEM["sessions en mémoire<br/>(bornées, évinçables)"]
  ENG -->|"corps sérialisé sous verrou,<br/>thread d'écriture atomique"| DISK["archive<br/>trace-dir/&lt;id&gt;.json"]
  API["POST /v1/trace/archive<br/>(session en cours)"] --> DISK
  DISK -->|"GET /v1/trace/archive<br/>en-tête 64 Kio, cache (taille, mtime)"| LIST["liste : id, modèle, tokens,<br/>date, in_memory"]
  MEM -->|"GET /v1/trace/session?id"| UI["viz.html"]
  DISK -->|"repli si absente<br/>de la mémoire"| UI
  LIST --> UI
  DISK -->|"trace_fork<br/>(modèle disponible)"| ENG
  DISK -->|"scripts/trace_analyze.py"| OFF["analyse hors ligne :<br/>métriques, experts inter-sessions, CSV/JSON"]
  VIEW["llama-server-rs --viewer --trace-dir D"] -.->|"aucun modèle chargeable :<br/>archive + /viz + /viz/doc"| UI
```

![Archive des sessions et relecture sans modèle (rendu Mermaid)](../output/2026-10-29_1055_rust_v9_3_archive_relecture_sans_modele_doc_archive_mermaid.png)

![Archive des sessions et relecture sans modèle (infographie)](../output/2026-10-29_1055_rust_v9_3_archive_relecture_sans_modele_doc_archive_infographic.jpg)

### 1.1 Serveur (`src/trace.rs`, `src/main.rs`, `src/engine.rs`)

* **Archivage automatique** (`--trace-persist on`, défaut ; env `LLAMA_TRACE_PERSIST`) : à la clôture d'une session (`end` ou `error`), `TraceHub::finish` sérialise le corps complet sous le verrou puis l'écrit **hors du thread moteur** (thread dédié, fichier temporaire + renommage) dans `<trace-dir>/<id>.json`. Le format est identique à la réponse `GET /v1/trace/session` : `{"session": résumé compact, "prompt_tokens": […], "events": […]}` — `start`/`end` ne sont plus dupliqués dans le résumé (ils sont dans les événements), ce qui permet de lire l'en-tête d'un fichier sans le parser entièrement.
* **Archive consultable** : `GET /v1/trace/archive` liste les fichiers (en-tête lu dans les 64 premiers Kio, métadonnées mises en cache par (taille, mtime)) avec `in_memory` ; `GET /v1/trace/session?id=` sert le fichier quand la session a été évincée ou supprimée de la RAM ; `POST /v1/trace/archive {id}` archive immédiatement une session en cours ; `DELETE /v1/trace/archive?id=` supprime un fichier ; `DELETE /v1/trace/session?id=&disk=1` retire mémoire et fichier ; `/v1/trace/stats` expose `persist` et `archive_files`.
* **Fourche depuis l'archive** : `trace_fork` lit les tokens (prompt + ids des `tok`) dans le fichier si la session n'est plus en mémoire (modèle requis pour générer).
* **Mode `--viewer`** (`--replay-only`, env `LLAMA_VIEWER=1`) : aucun modèle n'est découvert (ni répertoire, ni cache Hugging Face, ni alias) et `acquire_model` refuse tout chargement, même si un GGUF est présent sur la machine ; seules l'archive, `/viz` et `/viz/doc` sont servies. Sans ce drapeau, un serveur lancé sur un répertoire de modèles vide ou absent fonctionne aussi en relecture (le modèle n'est chargé que si une génération le demande).
* Correctif de passage : les nouvelles options CLI doivent avancer l'index d'argument elles-mêmes (boucle `while` à incréments explicites) — une première version bouclait indéfiniment sur `--viewer`.

### 1.2 Interface (`src/viz.html`)

* Section **Archive (disque)** : liste des fichiers (id, tokens, date, taille au survol), clic = chargement de la session (événements servis depuis le fichier), ✕ = suppression du fichier (confirmation) ; badge 💾 sur les sessions en mémoire qui sont aussi archivées ; rafraîchissement automatique 1,5 s après chaque fin de session.
* **Mode relecture** : si `/v1/models` est vide (ou indisponible), le formulaire est désactivé avec le message « aucun modèle disponible : mode relecture (archive, import, comparaison) » ; la **fourche** est désactivée quand le modèle de la session n'est pas servi (info-bulle explicite) ; la résidence RAM reste tentée (elle ne nécessite que le fichier GGUF) et affiche « indisponible » sinon. Les panneaux U-Space et experts fonctionnent entièrement à partir de la trace (`uspace_cats`, `moe`, `z`, `xe/xp/xh` sont dans les événements).
* **Aide** : bouton « ? Aide » dans l'en-tête et lien « ? » dans chaque panneau vers l'ancre correspondante de la documentation.

### 1.3 Analyse hors ligne (`scripts/trace_analyze.py`, stdlib)

Lit un répertoire d'archive ou des fichiers, imprime une table Markdown par session (tokens, fin, tok/s, premier token, prefill, ms/pas, entropies moyennes, surprise, p95, tokens incertains, U-Space serveur ou recalculé, porte, experts), options `--experts --thr` (paires communes / spécifiques, Jaccard, top experts par modèle), `--csv`, `--json`, `--model`.

## 2. Documentation en ligne (`src/viz_doc.html`, `GET /viz/doc`)

Page autonome (même thème), 8 sections ancrées : démarrage rapide (CLI, champs de requête), concepts (session / pas / token, signaux, U-Space : z_t, trace pondérée, cône+, parts a_cone, ulens, porte ; experts MoE : routeur, candidats, couverture, renouvellement, résidence, inter-sessions, Jaccard ; fourche, lignée, divergence), interface panneau par panneau (contrôles, légendes, interactions, raccourcis, disposition), persistance et relecture sans modèle, formats (fichier de session, table des événements et de leurs champs), API HTTP, analyse hors ligne, coûts et limites.

![Relecture sans modèle : serveur --viewer sur l'archive, formulaire désactivé, sessions archivées chargées avec experts et U-Space](../output/2026-10-29_1055_rust_v9_3_archive_relecture_sans_modele_doc_ui_relecture_sans_modele.png)

## 3. Vérification

* `scripts/trace_smoke.py --model gemma4` : **30/30** (nouvelle section [7] : `stats.persist`, archivage automatique de la session de test, relecture identique depuis le disque après retrait de la mémoire, `in_memory=false`, `/viz/doc` servi avec ses ancres).
* Serveur `--viewer --trace-dir <archive>` (6 sessions archivées, Chrome headless, `browser_replay_test.js`) : `/v1/models` vide, génération et fourche refusées (`viewer mode (--viewer): model 'gemma4' cannot be loaded…`), UI en mode relecture, chargement de deux sessions archivées (90 tokens, 30 couches de routage par token, séries U-Space, 1 861 paires d'experts), comparaison (2 sessions, 37 lignes), experts inter-sessions (N = 2, 1 657 paires communes), documentation (8 ancres), **0 exception JS**.
* Analyse hors ligne sur l'archive de test : 3 sessions avec experts — Jaccard **0,81** entre deux seeds du même prompt, **0,51–0,52** entre prompts différents ; 647 paires communes aux trois (45 % des 1 422 utilisées au seuil 5 %), experts permanents (L25:e24, L26:e108, L23:e107, L18:e41… à 100 %). Le routage est donc stable pour un prompt donné mais nettement dépendant du prompt entre sujets différents.
* `cargo build --release` sans avertissement. Détail : [JSON de vérification](../output/2026-10-29_1055_rust_v9_3_verification.json).

## 4. Correctif (11:10) — page interminable et canvas vides en direct sur écran Retina

Symptôme rapporté : pendant une génération tracée, la page s'allonge démesurément avec des graphiques cassés ; tout redevient normal après rechargement depuis la session sauvegardée. Cause : `fitCanvas` relisait la hauteur logique dans l'attribut `height` du canvas **après** l'avoir multipliée par `devicePixelRatio` (`cv.height = h × dpr` réécrit cet attribut) — à ratio 2, chaque rendu doublait la hauteur de tous les canvas (170 → 340 → 680 → …) ; en direct (~25 rendus/s) la taille maximale est atteinte en une seconde (page de plusieurs dizaines de milliers de pixels, canvas non dessinables), en relecture le petit nombre de rendus masquait le défaut. Les tests headless tournaient à ratio 1, d'où l'absence de détection.

Correctif : la hauteur logique est mémorisée une fois (`data-h`) et ne dépend plus de l'attribut ; tous les canvas sont dimensionnés dès le chargement. Non-régression `browser_hidpi_test.js` (Chrome `--force-device-scale-factor=2`) : pendant et après une génération de 220 tokens puis 60 rendus de relecture, bitmap = 2 × hauteur logique, hauteur CSS constante (170/90/280/210/130/220 px), page ≈ 3 600 px, canvas dessinés, 0 exception JS ; page vide à ratio 2 : 1 946 px (au lieu de 4 619 avant le dimensionnement initial).

## 5. Correctif (12:12) — alignement temporel et lignée des fourches dans la comparaison

Symptôme rapporté sur « Comparaison de sessions » : la série `B · viz-ey5h8-f160-eyeyk-f14-eyg20-f45-ez37s-f1-ez4mm` (160 tokens générés, prompt de 249 tokens) apparaissait décalée sur `x = 220..379` alors que `A · viz-f44h5` et `C · viz-f0nwb` (160 tokens générés, prompt de 29 tokens) étaient sur `x = 0..159`, bien que le sélecteur X affichât « index du token ».

Causes racines identifiées dans [viz.html](../rust_llama_server/src/viz.html) :

1. **Décalage automatique inconditionnel sur `X = index du token`** : `renderCmpChart` ajoutait `off = lineage(s).prefix.length` (`160 + 14 + 45 + 1 = 220` tokens hérités des 4 fourches successives de `B`) dès que `divergence(A, o).comparable` était vrai, au lieu de tracer chaque session sur ses propres indices `0…N−1`.
2. **Confusion entre « même prompt initial » et « même lignée de fourches »** : `divergence(a, b)` assimilait deux racines distinctes partageant le même prompt initial (`viz-f44h5` vs `viz-ey5h8`) à une même lignée (`même lignée (A hérite de 0 tokens, B de 220)`), alors que `B` descend de `viz-ey5h8` et non de `A` (`viz-f44h5` et `viz-ey5h8` divergent dès le token #38).
3. **Chargement incomplet des ancêtres archivés** : `lineage(s)` ne parcourait que `state.sessions` déjà chargées en mémoire ; si les sessions parentes n'étaient présentes que sur disque (`state.archive`), la chaîne de fourches était tronquée.

Correctifs appliqués dans [viz.html](../rust_llama_server/src/viz.html) et documentés dans [viz_doc.html](../rust_llama_server/src/viz_doc.html) :

* **`X = index du token (0…N)` (défaut)** : trace toujours chaque session sur `0…N−1` (`off = 0`), alignant immédiatement `A`, `B` et `C` sur `0..159`.
* **Nouveau mode explicite `X = lignée / position`** : décale les fourches de leurs tokens hérités (`+220`) et trace le préfixe ancestral (`0..220`) en pointillés estompés jusqu'au point de branchement afin de visualiser continûment l'arbre de fourches.
* **Distinction stricte lignée vs autre branche + chargement automatique des ancêtres (`ancCache`)** : `loadLineageChain` charge à la demande les ancêtres depuis la mémoire ou l'archive disque sans polluer la liste principale `#sessions`, et `divergenceText` distingue désormais une vraie lignée partageant un ancêtre commun (`même lignée (…)`) d'une fourche issue d'une autre racine du même prompt (`autre branche du même prompt (fourche de viz-ey5h8, +220 tok hérités) · racines divergentes au token #38 …`).

![Comparaison alignée sur 0…159 par défaut (X = index du token) et diagnostic d'autre branche](../output/2026-10-29_1055_rust_v9_3_archive_relecture_sans_modele_doc_ui_comparaison_0_n.png)

![Mode explicite X = lignée / position sur la chaîne viz-ey5h8 → eyg20 → ez4mm avec préfixes hérités en pointillés](../output/2026-10-29_1055_rust_v9_3_archive_relecture_sans_modele_doc_ui_comparaison_lignee.png)

## 6. Fichiers

[trace.rs](../rust_llama_server/src/trace.rs) (archive : `finish`, `session_body`, `archive_*`, `write_file_atomic`, `read_archive_meta`), [main.rs](../rust_llama_server/src/main.rs) (`--trace-persist`, `--viewer`, routes `/v1/trace/archive`, `/viz/doc`, garde `acquire_model`), [engine.rs](../rust_llama_server/src/engine.rs) (fourche depuis l'archive), [viz.html](../rust_llama_server/src/viz.html) (archive, mode relecture, aide), [viz_doc.html](../rust_llama_server/src/viz_doc.html), [trace_analyze.py](../rust_llama_server/scripts/trace_analyze.py), [trace_smoke.py](../rust_llama_server/scripts/trace_smoke.py).
