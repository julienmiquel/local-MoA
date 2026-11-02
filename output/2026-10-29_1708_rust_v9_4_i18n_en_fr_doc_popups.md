# llamaserver.rust v9.4 — localisation bilingue EN (défaut) / FR et popups de documentation contextuelle

**Date**: 2026-10-29 17:08

Suite de la trace visuelle v9 ([v9.3](../output/2026-10-29_1055_rust_v9_3_archive_relecture_sans_modele_doc.md)). Demande : *« Ajoute la localisation en Francais et Anglais par default. La documentation doit apparaitre en popup sur chaque elements pour aider a comprendre ce que l'on observe. »*

## 1. Localisation bilingue Anglais (`en`, défaut) / Français (`fr`)

L'interface principale [viz.html](../rust_llama_server/src/viz.html) (`GET /viz`) et la documentation complète [viz_doc.html](../rust_llama_server/src/viz_doc.html) (`GET /viz/doc`) sont désormais intégralement bilingues avec **l'anglais par défaut (`en`)** et bascule instantanée vers le **français (`fr`)** :

* **Ordre de résolution de la langue** : paramètre d'URL `?lang=en|fr` (persisté immédiatement) → `localStorage.getItem('viz.lang.v1')` → `'en'` par défaut.
* **Sélecteur `EN | FR` synchronisé (`#lang-switch`)** : présent dans l'en-tête de `/viz` et de `/viz/doc`, synchronisé entre onglets via l'événement `storage` sans rechargement de page ni perte de l'état courant (session active, curseur temporel `state.cursor`, cohorte de comparaison `state.cmpIds`, popup épinglé).
* **Couverture complète (`289` clés UI par langue, `0` chaîne résiduelle non traduite)** :
  * Attributs statiques `data-i18n`, `data-i18n-html`, `data-i18n-placeholder`, `data-i18n-title` sur l'ensemble du DOM (`<header>`, barre latérale `<aside>`, grille `<main>`, listes déroulantes `<option>`).
  * Rendus dynamiques et canvas : puces `live` / moteur (`#engine-chip` mémorisant `state.engineFull`), statut de requête (`#run-status`), sessions mémoire et archive disque, en-tête de session, ruban de tokens, barres candidates `top-k`, courbes « Signaux par pas » (`#tl`), boussole et axes `U-Space`, dynamique `U-Space` (trajectoire PCA 2D, séries `z_t`, parts `a_cone`, profil radar `z̄`), carte d'experts MoE (statistiques, infobulle `#tip`, bande temporelle, résidence RAM), tableau et graphique de comparaison de sessions (`37` métriques + diagnostic de divergence / lignée), journal d'événements et notifications toast.
* **Documentation autonome sans FOUC ([viz_doc.html](../rust_llama_server/src/viz_doc.html))** : script d'initialisation dans `<head>` positionnant `html[data-lang="en|fr"]` avant le premier rendu, blocs `[data-en]` / `[data-fr]` sur les 8 chapitres et 27 ancres (`#demarrage`, `#signaux`, `#uspace`, `#experts`, `#lignee`, `#interface`, `#persistance`, `#formats`, `#api`, `#analyse`, `#limites`, etc.), et lien retour `/viz?lang=…` localisé.

## 2. Popups de documentation contextuelle (`#doc-pop`) sur chaque élément observable

Un composant natif HTML Popover (`<div class="doc-pop" id="doc-pop" popover="manual">`, 100 % hors ligne sans dépendance CDN) affiche au survol ou à l'épinglage l'explication pédagogique de tout élément de l'interface dans la langue active :

* **Dictionnaire contextuel `DOCS.en` / `DOCS.fr` (`181` entrées par langue)** : chaque entrée structure :
  1. un badge de catégorie (`cat`) et le titre de l'élément observé (`title`),
  2. **ce que l'on observe** (`body` : définition mathématique ou système du signal, de l'axe ou du contrôle),
  3. **comment l'interpréter** (`read` : encadré dédié *How to read* / *Comment lire* donnant les ordres de grandeur et diagnostics visuels),
  4. un lien profond *Full documentation →* / *Documentation complète →* vers `/viz/doc?lang=<en|fr>#<ancre>`.
* **Couverture granulaire de l'interface (`[data-doc]`)** :
  * **En-tête & barre latérale** : statut SSE, puce moteur, bascule `Follow`, sélecteur de langue, aide, gestionnaire de panneaux, modèle, mode `completion`/`chat`, prompt système, prompt utilisateur, `max_tokens`, `seed`, `temperature`, `top_p`, `top_k`, `repeat_penalty`, niveau de trace (`steps`/`tokens`/`none`), `top_k` trace, couches, stride d'états cachés, boutons `Generate`/`Stop`, liste des sessions mémoire, archive disque, import/export JSON, inspecteur du token sélectionné (`step`, `token`, `id`, `p(chosen)`, `entropy H`, `surprisal`, `margin p1−p2`, `effective K`, `H before/after`, `step time`, `KV cache`, `finish_reason`, bouton `Fork from this token`).
  * **Transport & éléments dynamiques** : boutons `⏮`/`◀`/`▶`/`⏭`/`▶ Play`, curseur temporel `#t-range`, compteur de pas, puces de session `sess-chip`, chaque **jeton généré** `.tok[data-i]` du ruban, chaque **barre candidate** `.bar[data-cand]` de la distribution `top-k`.
  * **Panneaux analytiques & graphiques** : outils d'en-tête de chaque carte (`?` qui épingle le popup du panneau, plein écran `⤢`, repli `–`, masquage `✕`), filtres de couches et légendes cliquables de `#tl`, boussole et axes `U-Space`, modes/portées/métriques et canvas de la dynamique `U-Space`, contrôles/statistiques/légende/résidence RAM des experts MoE (sans interférer avec l'infobulle cellule `#tip` de `#xp-map`), sélecteurs/puces de cohorte et **chacune des lignes métriques** du tableau de comparaison (`#cmp-table`), filtres et **chaque événement** du journal (`#log`).
* **Ergonomie d'ouverture, d'ancrage et d'épinglage** :
  * Délai d'intention au survol (`165 ms` à froid, `65 ms` lors du passage d'un contrôle voisin à un autre, grâce de fermeture de `180 ms` permettant d'entrer le pointeur dans le popup pour cliquer sur le lien de documentation ou sur `📌`).
  * Positionnement adaptatif `placeDocPop()` (`getBoundingClientRect()`) avec retournement automatique au-dessus/en dessous de la cible et maintien strict dans les bords de la fenêtre (`viewport`).
  * Épinglage explicite via le bouton `📌` du popup ou le bouton `?` d'un panneau ; fermeture par `×`, touche `Escape` ou clic extérieur ; suspension automatique pendant un glissement de curseur (`pointerdown` sur `<input type="range">` ou `<canvas>`).

![Interface en anglais par défaut (EN) avec popup contextuel au survol d'une barre candidate top-k](../output/2026-10-29_1708_rust_v9_4_i18n_en_fr_doc_popups_ui_en_hover.png)

![Bascule en direct vers le français (FR) avec popup épinglé sur le panneau Signaux par pas sans perte de session](../output/2026-10-29_1708_rust_v9_4_i18n_en_fr_doc_popups_ui_fr_pinned.png)

![Documentation complète bilingue /viz/doc en anglais avec sélecteur EN | FR synchronisé](../output/2026-10-29_1708_rust_v9_4_i18n_en_fr_doc_popups_ui_doc_en.png)

## 3. Vérification et compilation

* **Audit statique JS & dictionnaires** : `node --check` validé sur les blocs `<script>` de [viz.html](../rust_llama_server/src/viz.html) et [viz_doc.html](../rust_llama_server/src/viz_doc.html) ; parité stricte `I18N.en` / `I18N.fr` (`289` clés, différence symétrique vide) et `DOCS.en` / `DOCS.fr` (`181` entrées, `0` clé `data-doc` orpheline, `0` ancre `#sec` absente de `viz_doc.html`). Correctif au passage d'une référence morte `ctx.beginPath` dans `xpTimeStrip` au profit du contexte `ct`.
* **Compilation release** : `cargo build --release` exécuté sans aucun avertissement (`0 warning`), mettant à jour le binaire autonome `./target/release/llama-server-rs` (qui embarque `viz.html` et `viz_doc.html` via `include_str!`).
* **Suite E2E Chrome Headless Retina (`--force-device-scale-factor=2`)** sur archive réelle (`6` sessions dont lignée de fourches et routage MoE) :
  1. Chargement initial en anglais par défaut (`document.documentElement.lang === "en"`, `0` fuite française dans les titres/contrôles).
  2. Survol de `14` familles d'éléments distincts (boutons d'en-tête, hyperparamètres, curseur de transport, puces de session, jeton du ruban, barre candidate `top-k`, inspecteur du token, légende `#tl`, axe `U-Space`, canvas dynamique `U-Space`, statistique MoE, lignes de divergence et `u_deb` de `#cmp-table`, ligne d'événement `#log`) : ouverture systématique de `#doc-pop` dans les bornes du viewport avec lien `/viz/doc?lang=en#<sec>` valide.
  3. Épinglage via `?` (`pinned === true` maintenu malgré le survol d'autres éléments) puis fermeture propre via `Escape`.
  4. Bascule `EN → FR` à chaud : traduction immédiate des `10` panneaux, de la puce moteur, du tableau comparatif et du popup épinglé ouvert, tout en conservant `activeId`, `cursor` et `cmpIds`.
  5. Synchronisation `localStorage` vers `/viz/doc` (`fr` hérité automatiquement, bascule `FR → EN` opérationnelle et lien retour `/viz?lang=en`).
  6. **0 exception JS** et **0 `console.error`**.

## 4. Fichiers modifiés

* [viz.html](../rust_llama_server/src/viz.html) (`I18N` EN/FR, `DOCS` EN/FR, composant `#doc-pop` + `initDocPop()` / `placeDocPop()`, sélecteur `#lang-switch`, attributs `data-i18n*` et `data-doc` statiques et dynamiques).
* [viz_doc.html](../rust_llama_server/src/viz_doc.html) (documentation complète bilingue EN par défaut / FR, sélecteur `#lang-switch`, synchronisation `localStorage`, conservation de toutes les ancres de section).
