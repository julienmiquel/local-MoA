# llamaserver.rust v9.1 — experts MoE visibles et U-Space dynamique dans le temps

**Date**: 2026-10-28 19:45

Extension de la trace visuelle v9 ([rapport précédent](../output/2026-10-28_1840_rust_v9_trace_visuelle_etats_modele.md)) répondant à la demande : *« rendre visuel les experts qui sont chargés par le LLM et un visualiseur de U-Space dynamique dans le temps qui permet de visualiser les étapes »*.

Deux panneaux s'ajoutent à `GET /viz`, synchronisés avec le curseur de relecture (temps réel, pas à pas, clavier, fourche) :

| Panneau | Ce qu'il montre | Source des données |
|---|---|---|
| **Experts MoE** | quels experts le routeur active **à chaque token et dans chaque couche** (pas courant), leur **cumul** sur la session (couverture des paires couche × expert), leur **résidence en RAM** (pages réellement chargées de chaque tranche d'expert du GGUF), un bandeau temporel (couverture, entropie du routeur, renouvellement du routage ou code-barres des experts d'une couche) | capture `cb_eval` dans ggml (`ffn_moe_probs-<il>`), `mincore` sur les tenseurs `*_exps` |
| **U-Space dynamique** | l'évolution des états U-Space **au fil des pas** : trajectoire 2D de `z_t`, séries temporelles des 4 axes avec bande de dominante, radar, parts du cône empilées ; `ulens` débiaisé et **points de contrôle de la porte** (`n=32/64/128/256`, décision) | `z` par token déjà tracé, nouvel événement `gate`, bloc `uspace` dans `end` |

## 1. Pipeline

```mermaid
flowchart LR
  subgraph GGML["ggml / llama.cpp (Metal)"]
    G1["graphe du pas : ffn_moe_probs-il<br/>(F32, n_expert × n_tokens)"]
    G2["cb_eval : rs_moe_cb (c_shim.c)<br/>nom exact, recollement des micro-batches"]
    G1 --> G2
  end
  G2 -->|"top-K ids + probs, entropie du routeur<br/>par (couche, token)"| CAP["capture par contexte<br/>rs_moe_caps[ctx]"]
  CAP -->|"rs_llama_moe_token(batch_idx)"| ENG["engine.rs<br/>sample_and_process"]
  ENG -->|"tok {z, h, xe, xp, xh}"| HUB["TraceHub<br/>sessions bornées + SSE"]
  ENG -->|"gate {n, decision, ulens_debiased}"| HUB
  ENG -->|"end {uspace}"| HUB
  GGUF["GGUF : tenseurs *_exps"] -->|"mincore par tranche d'expert"| RES["GET /v1/experts/residency"]
  HUB -->|"GET /v1/trace/live"| UI["viz.html (sans dépendance)"]
  RES --> UI
  UI --> P1["U-Space dynamique<br/>trajectoire · séries · radar · parts"]
  UI --> P2["Experts MoE<br/>pas · cumul · résidence · bandeau temporel"]
```

![Pipeline experts MoE + U-Space dynamique (rendu Mermaid)](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_pipeline_mermaid.png)

![Pipeline experts MoE + U-Space dynamique (infographie)](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_pipeline_infographic.jpg)

### 1.1 Capture du routage (côté C, `src/c_shim.c`)

* Le contexte est créé avec `cb_eval` quand le GGUF contient des tenseurs `*_exps` (`LoadedModel.moe`), que `--trace` n'est pas `off` et que `--trace-experts` est actif (défaut).
* Le rappel `rs_moe_cb` ne réagit qu'aux tenseurs nommés **exactement** `ffn_moe_probs-<il>` (les vues dérivées `… (reshaped)` sont ignorées — sinon le recollement des micro-batches se décale et une seule couche est capturée). Par (couche, token) il conserve les `keep` meilleurs `(id, p)`, l'entropie du routeur et, en mode 2 (`exp_probs_b`, DeepSeek-V3…), les ids exacts lus dans `ffn_moe_topk-<il>`.
* Les micro-batches successifs sont recollés par détection de la redescente d'indice de couche ; chaque cellule porte un tampon de génération pour invalider les lectures périmées.
* **Coût nul quand aucune séquence ne le demande** : `moe_prepare()` arme/désarme la capture avant chaque `llama_decode` selon les séquences du batch (`"trace": {"experts": true}` par requête). Le rappel retourne `false` à la question `ask`, le planificateur ggml calcule alors le graphe d'un bloc.

### 1.2 Côté Rust

* `engine.rs` : `read_expert_routing(ctx, batch_idx)` après chaque décodage pour les séquences tracées ; champs `xe` (ids par couche MoE, ordre décroissant de probabilité, les `n_used` premiers sont les experts actifs), `xp` (probabilités, 3 décimales), `xh` (entropie du routeur par couche), `xs` (ids exacts, mode 2 seulement) ajoutés à l'événement `tok`. L'événement `start` porte `moe` (`n_expert`, `n_used`, `layers`, `biased_selection`), `experts` (candidats capturés) et `uspace_gate` (points de contrôle). Nouvel événement **`gate`** (`n`, `ulens_debiased`, `window32_entropy`, `max_entropy`, `incompleteness`, `dominant`, `cue`, `decision`) à chaque point de contrôle de la porte ; `end.uspace` reprend le bloc complet.
* `main.rs` : `gguf_scan()` (métadonnées `expert_count`, `expert_used_count`, `block_count` + tenseurs), `MoeInfo`, `expert_residency_json()` : `mincore` sur le fichier, fraction de pages résidentes **par tranche d'expert** (dimension expert la plus lente des tenseurs `ffn_*_exps`), résidence du chemin chaud (tenseurs non-experts) et du fichier. Routes `GET /v1/experts/info?model=` et `GET /v1/experts/residency?model=` (sans charger le modèle). Options `--trace-experts on|off`, `--trace-experts-keep N` (défaut 8, porté à `n_used`), env `LLAMA_TRACE_EXPERTS`.
* `trace.rs` : `TraceReq.experts`, parsing `"trace": {"experts": true | N | {"keep": K}}` ou `"trace_experts": true` à la racine.

### 1.3 Interface (`src/viz.html`, toujours sans dépendance)

* Séries incrémentales par session (`udEnsure`) reproduisant les formules de `uspace.rs` : trace pondérée par `H_t + 0,05`, scores centrés, parts `a_cone` (`g_c = log1p(exp(2 z_c/‖z‖))`), dominante (même règle que le serveur), `ulens = a_cone · H̄`, débiaisage en longueur `1 + 0,15·max(0, ln n − ln 32)`. Les valeurs serveur exactes des points de contrôle sont superposées (événements `gate`).
* Quatre vues U-Space : **trajectoire 2D** (axes choisis, traîne réglable 8–512 pas, fondu par âge, trace pondérée en pointillé ambre, point courant étiqueté), **séries** (4 axes, bande de dominante, `ulens` débiaisé, marqueurs de porte vert/rouge, clic = déplacement), **radar** (polygone courant + trace + traîne), **parts du cône** (aires empilées).
* Experts : carte couches × experts en 4 modes (**pas courant** : intensité = probabilité du routeur, gris = candidat non retenu ; **cumul session** jusqu'au curseur, échelle log ; **résidence RAM** rouge → vert ; **résidence + pas courant** : contours des experts actifs), survol = infobulle (p, rang, entropie de la couche, nombre d'utilisations jusqu'au pas, résidence), clic = isoler une couche ; bandeau temporel (couverture cumulée, entropie moyenne du routeur / ln n_expert, renouvellement du routage vs token précédent ou code-barres des experts d'une couche) ; puces de synthèse (couverture, actifs au pas, renouvellement, top-5 paires, résidence) ; bouton ↻ et rafraîchissement auto (10 s) de la résidence.
* Formulaire : case **experts MoE** (cochée) → `trace.experts = true` ; journal : ligne `gate` ; timeline des signaux : marqueurs de porte.

## 2. Captures (gemma4 26B-A4B, 128 experts × 30 couches, 8 actifs)

![Temps réel : trajectoire 2D + experts du pas courant](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_ui_live.png)

![Fin de génération : séries temporelles avec portes n=32/64/128/256 + cumul des experts](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_ui_series_cumul.png)

![Relecture au pas 150 : radar + résidence RAM avec contours des experts actifs](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_ui_radar_residence.png)

![Parts du cône + couche L12 isolée (code-barres des experts) et infobulle](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_ui_parts_couche.png)

## 3. Mesures

### 3.1 Surcoût de la capture des experts (gemma4, 2 répétitions × 96 tokens, `ab_experts.py`)

| Mode | tok/s | ms/token | Δ |
|---|---|---|---|
| sans trace | 49,53 | 20,19 | — |
| trace (top-K, U-Space) | 49,57 | 20,17 | +0,1 % |
| trace + experts | 40,55 | 24,66 | **−18,1 % (+4,47 ms/token)** |

Le surcoût vient des **30 points de synchronisation GPU par pas** imposés par `cb_eval` (le planificateur ggml découpe le graphe à chaque tenseur observé puis `ggml_backend_synchronize`), pas de la copie (128 floats par couche). Il n'est payé que par les requêtes qui demandent les experts ; la trace seule reste gratuite.

### 3.2 Routage observé (300 tokens, T° 0,7)

* 240 experts actifs par token (30 × 8) ; couverture des paires (couche, expert) : 1 692 / 3 840 après 48 tokens, 2 395 après 148, **2 621 (68 %) après 300**.
* Entropie moyenne du routeur ≈ 4,4 nats soit **91–94 % de ln 128** : routage très plat sur gemma4 (p du premier expert ≈ 0,03).
* Renouvellement du routage entre tokens consécutifs : 38–66 % des experts changent.
* Experts quasi permanents (top-5 à 300 tokens) : L0:e123 (282×), L25:e24 (280×), L21:e114 (279×), L24:e84 (278×), L2:e31 (276×).
* Porte U-Space (points 32/64/128/256) : `continue` à chaque fois, `ulens_debiased` 0,065 → 0,083.

### 3.3 Résidence

`mincore` sur 15 865 MiB (pages de 16 KiB) : 3 840 / 3 840 experts entièrement résidents, fichier 100 %, scan **276–295 ms**. En mode `--lazy-experts` ou après éviction, la carte rouge → vert montre les experts réellement chargés.

## 4. Vérification

* `scripts/trace_smoke.py --model gemma4` : **25/25** (nouvelle section [6] : `start.moe`, `xe/xp/xh` sur 30 couches pour chaque token, ≥ 8 experts distincts par couche, probabilités décroissantes, `gate` à n=32, `end.uspace`, forme de la résidence ; sur un modèle dense : 400 sur `/v1/experts/residency`).
* Test navigateur (Chrome headless + DevTools, `browser_panels_test.js`) : génération depuis l'UI avec experts + porte, 131 tokens visibles à t+4 s avec 30 couches de routage chacun, 4 événements `gate`, résidence chargée, infobulle correcte, cohérence cumul/curseur après navigation clavier (`cumN == cur`, couverture identique), **0 exception JS**.
* `cargo build --release` sans avertissement ; A/B relancé pour confirmer que `trace` seule reste à coût nul.
* Détail chiffré : [JSON de vérification](../output/2026-10-28_1945_rust_v9_experts_verification.json).

## 5. Limites et suites

* Le surcoût de +4,5 ms/token (synchronisation par couche) pourrait être réduit en ne capturant qu'une couche sur *k* (`--trace-experts-stride`) ou en lisant `ffn_moe_topk` seul (I32, plus petit) ; non fait.
* Les ids « actifs » sont les `n_used` premiers par probabilité : exact pour gemma4 (softmax sans biais) ; pour les modèles à sélection biaisée le mode 2 lit `ffn_moe_topk` (`xs`), testé uniquement par construction (pas de GGUF DeepSeek-V3 local).
* La trajectoire 2D utilise des échelles différentes en X et Y (canvas large) ; les valeurs sont lisibles sur les axes.

## 6. Correctifs d'ergonomie v9.1 (20:45) — défilement et disposition des panneaux

**Bug corrigé** : pendant une relecture, la page remontait à chaque pas et il était impossible de consulter les panneaux du bas. Cause : `scrollIntoView()` sur le token courant du ruban, qui fait défiler **tous** les conteneurs ancêtres (donc la fenêtre) ; remplacé par un défilement interne au ruban (`scrollTop` calculé depuis `offsetTop`). La carte « Distribution du pas » réserve désormais une hauteur constante (K barres + ligne « hors top-K ») pour éviter les sauts dus à l'ancrage de défilement du navigateur. Mesure (lecture ×32, page descendue à 700 px) : `scrollY` constant sur 8 relevés pendant que le curseur passe de 41 à 300 et que le ruban défile en interne (`scrollTop` 0 → 353).

**Disposition** (persistée dans `localStorage`, bouton « réinitialiser ») :

* section **Panneaux** dans la colonne de gauche : case à cocher pour afficher/masquer chaque panneau, ▲▼ pour l'ordre, ⇔ pleine largeur, clic sur le nom pour replier ;
* dans l'en-tête de chaque panneau : poignée ⠿ (**glisser-déposer** vers l'avant/l'arrière d'un autre panneau, repère bleu), ⇔ largeur, ▾ repli, × masquer ;
* **indicateurs** : chaque élément de légende (signaux : entropie top-K, entropie vocab., surprise, checkpoints, drafts, portes ; moteur : ms, tokens, drafts ; U-Space dynamique : les 4 catégories, bande de dominante, ulens, portes ; experts : couverture, entropie du routeur, barres) se masque/réaffiche d'un clic (barré dans la légende) ;
* les panneaux masqués ou repliés ne sont plus rendus (économie de CPU en direct) ; l'état « fin du prompt » déplié est conservé entre deux pas.

Vérification (`browser_layout_test.js`, Chrome headless) : masquage (`display:none`), ordre par boutons, glisser-déposer synthétique (`DragEvent` + `DataTransfer`), largeur, repli, légendes, persistance après rechargement, réinitialisation — tous validés, 0 exception JS.

![Disposition personnalisée : journal déplacé en tête, « Texte » masqué, « Moteur » replié, « Signaux » en pleine largeur](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_ui_disposition.png)

## 7. v9.2 (21:05) — comparaison de sessions et experts inter-sessions

**Panneau « Comparaison de sessions »** (pleine largeur, jusqu'à 6 sessions, A = session courante, autres ajoutées d'un clic sur les puces ; la session précédemment sélectionnée devient B automatiquement) :

* **table des métriques** côte à côte avec écart vs A (absolu et relatif, en points pour les pourcentages) : génération (tokens, fin, prompt, T°/seed, tok/s, premier token, prefill, génération, pas, ms/pas, drafts acceptés, checkpoints, empreinte, caractères), signaux par token (entropie top-K / vocabulaire / surprise moyennes, p95, max, part de tokens incertains), U-Space (`ulens`, `ulens` débiaisé, `a_cone`, dominante, parts, cône+, décisions de la porte — valeurs **serveur** `end.uspace` quand la session est terminée, recalcul client sinon), experts MoE (couverture, paires distinctes, entropie du routeur, renouvellement). Les sessions peuvent venir de **modèles différents** (les métriques experts n'apparaissent que si un modèle MoE est présent).
* **divergence** : pour des sessions de même prompt, premier token différent (`" influence"` vs `" rôle"` au token #12 entre deux seeds) ; pour une **fourche**, la lignée est remontée jusqu'à la racine (tokens hérités reconstitués) : la fourche se compare à son parent **et** aux sessions sœurs (« A hérite de 40 tokens … divergence au token #61 de la lignée (A #21 / B #61) »).
* **courbes superposées** d'un signal au choix (entropies, surprise, `ulens` débiaisé cumulé, `a_cone`, `z_t` par catégorie, couverture des experts, entropie du routeur, renouvellement, ms du pas moteur), axe X = index du token (fourches **alignées** sur la lignée commune) ou temps depuis l'admission, moyenne glissante 1/5/15/31, ou **histogramme** (part des tokens par classe) ; clic = déplacer le curseur de A.

**Experts inter-sessions** (mode `inter-sessions` du panneau Experts, sur l'ensemble de sessions du panneau de comparaison, même modèle et routage capturé) : carte couches × experts colorée **ambre = utilisé dans toutes les sessions**, cyan = partagé par certaines, magenta = spécifique à une seule ; seuil réglable (≥ 1 token, ≥ 1 %, ≥ 5 %, ≥ 10 % des tokens de la session) ; puces : paires utilisées, communes à toutes, spécifiques, **Jaccard** par paire de sessions, top experts communs (part minimale) et spécifiques ; infobulle : part d'utilisation par session.

Mesure (gemma4, deux seeds du même prompt de 120 tokens + une fourche de 60 tokens, seuil ≥ 1 token) : 1 917 paires utilisées, **1 391 communes aux trois sessions (73 %)**, 130 spécifiques ; Jaccard 0,75 (fourche/seed 1), 0,76 (fourche/parent), 0,93 (seed 1/seed 2) ; au seuil ≥ 5 % : 1 133 utilisées dont 853 communes (75 %). Le routage de gemma4 est donc largement **indépendant du prompt** à ce niveau de granularité, avec un noyau d'experts « toujours actifs » (L18:e41, L20:e101, L21:e114… à 100 % des tokens).

Vérification (`browser_compare_test.js`) : 3 sessions, 37 lignes de métriques, 48 écarts, divergences (même prompt, fourche vs parent, fourche vs sœur), 5 combinaisons signal/axe/vue, histogramme, mode inter-sessions avec deux seuils, infobulle, **0 exception JS**.

![Comparaison de 3 sessions : courbes alignées sur la lignée (la fourche A démarre à l'index 40) et table des métriques avec écarts](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_ui_comparaison.png)

![Experts inter-sessions (seuil ≥ 5 %) : ambre = communs aux 3 sessions, magenta = spécifiques à une seule](../output/2026-10-28_1945_rust_v9_experts_moe_uspace_dynamique_ui_experts_inter_sessions.png)

## 8. Fichiers

* [c_shim.c](../rust_llama_server/src/c_shim.c) (capture `cb_eval`, `rs_file_resident_map`), [engine.rs](../rust_llama_server/src/engine.rs) (`read_expert_routing`, `moe_prepare`, événements `gate`/`end.uspace`), [main.rs](../rust_llama_server/src/main.rs) (`gguf_scan`, `MoeInfo`, `expert_residency_json`, routes `/v1/experts/*`, options), [trace.rs](../rust_llama_server/src/trace.rs) (`experts_fields`, parsing), [uspace.rs](../rust_llama_server/src/uspace.rs) (`last_checkpoint_json`), [viz.html](../rust_llama_server/src/viz.html) (panneaux), [trace_smoke.py](../rust_llama_server/scripts/trace_smoke.py).
