# Audit Forensique du Générateur Local SWE & Applications Complètes (`topo_adk_parallel_forge_moa` / `output/generated_apps`)

**Date**: 2026-10-25 08:40

- **Périmètre** :
  - les 8 applications HTML5/JS/Canvas/WebGL générées dans [`output/generated_apps/`](../output/generated_apps) (`4` issues de `complex_dev12` et `4` issues de `complex_holdout10`) ;
  - le générateur local [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py) (`topo_adk_parallel_forge_moa`, `v1` à `v25`, hypothèse `H-20261024-03` du [journal de recherche](../output/research/journal.jsonl)) ;
  - les 28 runs `H20261024_03_*` archivés dans `output/moa_runs/`, les comparaisons [`2026-10-25_0115_compare_complex_dev12_v24_results.json`](../output/2026-10-25_0115_compare_complex_dev12_v24_results.json) et [`2026-10-25_0115_compare_complex_holdout10_v24_results.json`](../output/2026-10-25_0115_compare_complex_holdout10_v24_results.json), ainsi que le rapport [`2026-10-25_0115_adk_parallel_forge_v24_complex_dev12_holdout10_bilan.md`](../output/2026-10-25_0115_adk_parallel_forge_v24_complex_dev12_holdout10_bilan.md).
- **Données brutes de l'audit** : [`2026-10-25_0840_audit_local_swe_app_generator_results.json`](../output/2026-10-25_0840_audit_local_swe_app_generator_results.json).

---

## 1. Synthèse (1 page)

### 1.1. Constat central

**Aucune des 8 applications générées dans `output/generated_apps/` ne fonctionne à l'exécution (`0 / 8` fonctionnelles, soit `0 %`)** :
- **6 applications sur 8 lèvent une exception JavaScript fatale (`Uncaught TypeError`) dès l'initialisation (`Frame 0`, `initGame()`) ou dès la première itération de la boucle de rendu (`Frame 1`, `gameLoop()`)**, interrompant immédiatement `requestAnimationFrame`.
- **Les 2 applications restantes (`retro_mario_1` et `synth_daw_studio`) échouent silencieusement dès la Frame 1** :
  - [`retro_mario_1/07-retro-mario-1/index.html`](../output/generated_apps/retro_mario_1/07-retro-mario-1/index.html) a un corps de boucle `World.draw(ctx)` vide (tronqué à la ligne 220), génère `18` opérations de dessin `NaN` par frame (`World.camX` et `World.width` non définis), fait apparaître le joueur sous le sol (`y = 450` pour une grille de `240 px` de haut) et lève `TypeError: Player.reset is not a function` au moindre contact avec un ennemi ;
  - [`synth_daw_studio/index.html`](../output/generated_apps/synth_daw_studio/index.html) injecte `NaN` dans `Renderer.camera.x`, `Renderer.camera.y` et `Renderer.camera.zoom` dès la Frame 1 (`Player.x` et `Player.vx` non définis), ne possède aucune méthode `Player.update(dt)` (impossible d'interagir ou de lancer le séquenceur) et contient une référence hors portée `if (this.isPlaying && this.step === si)` (`ReferenceError: si is not defined` ligne 245).

### 1.2. Tableau récapitulatif des performances et de la validité réelle (`H-20261024-03`)

| Sous-ensemble évalué | $n$ | `BASE` (`gemma4:26b-a4b`, `1600t`) `Q` | `CAND` (`topo_adk_parallel_forge_moa` `v24`) `Q` | $\Delta Q$ | IC95 $\Delta Q$ / Verdict `compare_runs` | Syntaxe statique (`node --check` / `ast.parse`) | Exécution réelle en sandbox (`Frame 0–1` / tests) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`prompts_complete_apps` (`complex_dev12`)** | 4 | 40.62 | 42.00 | +1.38 | Sous-tranche dev | `4 / 4` (`100 %`) | **`0 / 4` (`0 %`)** |
| **`complex_holdout_apps` (`complex_holdout10`)** | 4 | **41.25** | 33.75 | **-7.50** | Régression holdout | `4 / 4` (`100 %`) | **`0 / 4` (`0 %`)** |
| **Total Applications (`dev4 + holdout4`)** | **8** | **40.94** | **37.88** | **-3.06** | **Régression nette** | `8 / 8` (`100 %`) | **`0 / 8` (`0 %`)** |
| **`deepswe_mini_16` (`complex_dev12` CODE)** | 4 | **92.75** | 89.38 | **-3.38** | Régression dev | `4 / 4` (`100 %`) | **`0 / 4` (`0 %` tests valides)** |
| **`complex_holdout_code` (`holdout10` CODE)** | 3 | 85.17 | 92.50 | +7.33 | Sous-tranche holdout | `3 / 3` (`100 %`) | `2 / 3` Python (`rc=0`), `1` Go non exécuté |
| **`LONG_DOC` (`dev4 + holdout3`)** | 7 | 72.71 | 94.07 | +21.36 | Plafond `1600t` sur `BASE` | N/A | Texte statique |
| **Suite globale `complex_dev12`** | 12 | 68.54 | 75.96 | +7.42 | **$[-2.88 ; +16.75]$ (`p=0.212`, `INCONCLUSIVE`)** | — | — |
| **Suite globale `complex_holdout10`** | 10 | 64.05 | 68.50 | +4.45 | **$[-5.45 ; +13.70]$ (`p=0.395`, `INCONCLUSIVE`)** | — | — |

### 1.3. Ce qui n'est pas établi dans le rapport `2026-10-25_0115`

1. **Aucune supériorité statistique sur `complex_dev12` ni sur `complex_holdout10`** : les deux fichiers JSON de `compare_runs.py` ([`2026-10-25_0115_compare_complex_dev12_v24_results.json`](../output/2026-10-25_0115_compare_complex_dev12_v24_results.json) et [`2026-10-25_0115_compare_complex_holdout10_v24_results.json`](../output/2026-10-25_0115_compare_complex_holdout10_v24_results.json)) concluent `"decision": "INCONCLUSIVE → agrandir la suite"` avec $\sigma_{\text{noise}}$ non mesuré (`sigma_source: "unmeasured"`, défaut `1.0`) et des intervalles de confiance à 95 % traversant largement zéro (`[-2.875, +16.75]` sur `dev12`, `[-5.45, +13.70]` sur `holdout10`). Notons en outre que le rapport [`2026-10-25_0115_adk_parallel_forge_v24_complex_dev12_holdout10_bilan.md`](../output/2026-10-25_0115_adk_parallel_forge_v24_complex_dev12_holdout10_bilan.md) (§5.1, l. 136) transcrit `IC95 [-0.17 ; +15.83]` au lieu de `[-2.875 ; +16.75]`.
2. **Aucun gain du générateur d'applications (`COMPLETE_APP`)** : sur l'ensemble des 8 applications (`4` dev + `4` holdout), `topo_adk_parallel_forge_moa` obtient une moyenne de **`37.88 / 100` contre `40.94 / 100` pour `gemma4:26b-a4b` seul (`-3.06 pts`)**, et régresse de **`-7.50 pts`** sur le holdout scellé (`33.75` vs `41.25`). Le score global positif (`+7.42` sur `dev12`, `+4.45` sur `holdout10`) provient uniquement de la sous-tranche `LONG_DOC` (`+24.25` et `+17.50`), où le modèle de base était bridé à `1 600` tokens (`tok = 1600` sur 100 % des items longs et applicatifs).
3. **Aucune application générée n'est fonctionnelle** : `node --check` ne valide que l'arbre syntaxique statique et laisse passer 100 % des erreurs d'intégration inter-modules (`TypeError`, `ReferenceError`, `NaN`).

---

## 2. Diagnostic Forensique des 8 Applications dans `output/generated_apps`

Chacun des 8 fichiers `index.html` présents dans [`output/generated_apps/`](../output/generated_apps) a été soumis à un harnais d'exécution JavaScript isolé (`vm.runInContext` + DOM/Canvas/WebGL/WebAudio instrumentés) exécutant l'événement `DOMContentLoaded` (`initGame()`) suivi de deux frames de `requestAnimationFrame(gameLoop)`.

| Application (`Item ID`) | Fichier généré | Lignes totales (Octets) | Code LLM réel (Lignes / Octets) | Part du gabarit Python codé en dur | `node --check` | Stade de défaillance runtime | Exception / Défaut bloquant à l'exécution | Note Juge (`BASE` → `CAND`) |
|---|---|:---:|:---:|:---:|:---:|---|---|:---:|
| `app:05_retro_tetris` | [`retro_tetris/05-retro-tetris/index.html`](../output/generated_apps/retro_tetris/05-retro-tetris/index.html) | 349 L (18 636 B) | 82 L (4 301 B) | **76.9 %** | PASS | `initGame()` (Frame 0) | `TypeError: this.spawnBag is not a function` (`Player.init`, l. 226) | `32.5` → `20.0` (`-12.5`) |
| `app:07_retro_mario_1` | [`retro_mario_1/07-retro-mario-1/index.html`](../output/generated_apps/retro_mario_1/07-retro-mario-1/index.html) | 360 L (18 887 B) | 92 L (4 542 B) | **76.0 %** | PASS | `gameLoop()` (Frame 1) | Corps `if (tile > 0)` vide (l. 218, 0 tuile dessinée), `18` dessins `NaN`/frame (`World.camX` indéfini), joueur à `y=450` sous le sol (`240 px`), `TypeError: Player.reset is not a function` (l. 271) | `30.0` → `45.0` (`+15.0`) |
| `app:11_gta1_liberty_city` | [`gta1_liberty_city/11-gta1/index.html`](../output/generated_apps/gta1_liberty_city/11-gta1/index.html) | 364 L (19 296 B) | 95 L (4 933 B) | **74.4 %** | PASS | `gameLoop()` (Frame 1) | `TypeError: Cannot read properties of undefined (reading 'forEach')` sur `World.entities` (`Renderer.updateHUD`, l. 300) | `55.0` → `58.0` (`+3.0`) |
| `app:12_gta5_los_santos` | [`gta5_los_santos/12-gta5/index.html`](../output/generated_apps/gta5_los_santos/12-gta5/index.html) | 366 L (19 604 B) | 93 L (4 949 B) | **74.8 %** | PASS | `initGame()` (Frame 0) | `TypeError: THREE_CORE.BoxGeometry is not a constructor` (`World.init`, l. 230) ; puis `TypeError` sur `Player.pos.x` (l. 308) | `45.0` → `45.0` (`0.0`) |
| `app_holdout:01_synth_daw_studio` | [`synth_daw_studio/index.html`](../output/generated_apps/synth_daw_studio/index.html) | 360 L (18 325 B) | 94 L (4 008 B) | **78.1 %** | PASS | `gameLoop()` (Frame 1) | `Renderer.camera.{x,y,zoom} = NaN` (`Player.x`, `Player.vx` indéfinis, l. 289–291) ; aucune méthode `Player.update(dt)` ; `ReferenceError: si is not defined` (l. 245) | `25.0` → `5.0` (`-20.0`) |
| `app_holdout:02_isometric_city_sim` | [`isometric_city_sim/index.html`](../output/generated_apps/isometric_city_sim/index.html) | 376 L (19 136 B) | 108 L (4 819 B) | **74.8 %** | PASS | `gameLoop()` (Frame 1) | `TypeError: World.screenToIso is not a function` (`Player.draw`, l. 239) ; `Renderer.camera.{x,y} = NaN` (l. 303) | `45.0` → `60.0` (`+15.0`) |
| `app_holdout:03_vector_cad_canvas` | [`vector_cad_canvas/index.html`](../output/generated_apps/vector_cad_canvas/index.html) | 387 L (18 983 B) | 120 L (4 666 B) | **75.4 %** | PASS | `gameLoop()` (Frame 1) | `TypeError: Cannot read properties of undefined (reading 'forEach')` sur `World.layers` (`Gameplay.update`, l. 292) | `30.0` → `25.0` (`-5.0`) |
| `app_holdout:04_roguelike_dungeon_crawler` | [`roguelike_dungeon_crawler/index.html`](../output/generated_apps/roguelike_dungeon_crawler/index.html) | 372 L (19 096 B) | 104 L (4 778 B) | **75.0 %** | PASS | `initGame()` (Frame 0) | `TypeError: World.findSpawn is not a function` (`Player.init`, l. 240) ; `World.update` tronqué (0 tuile visible) ; `World.tiles` indéfini (l. 307) | `65.0` → `45.0` (`-20.0`) |

### 2.1. Analyse détaillée par application

1. **[`retro_tetris/05-retro-tetris/index.html`](../output/generated_apps/retro_tetris/05-retro-tetris/index.html)** (`Q = 20.0`) :
   - **Crash Frame 0** : `Player.init()` (l. 226) appelle `this.spawnBag(); this.spawnPiece();`, mais aucune de ces deux méthodes n'existe sur `Player` (le slot 2 ne contient que `init`, `draw`, `update`).
   - **Crash Frame 1 (si `init` était contourné)** : `Gameplay.update(dt)` (l. 256) appelle `World.dropPiece()`, qui n'existe pas sur `World`.
   - **Rendu inopérant** : `World.draw(ctx)` (l. 213–217) se contente de remplir un rectangle de fond (`ctx.fillRect(0, 0, CONFIG.WIDTH, CONFIG.HEIGHT)`) sans dessiner la grille `World.grid`.
2. **[`retro_mario_1/07-retro-mario-1/index.html`](../output/generated_apps/retro_mario_1/07-retro-mario-1/index.html)** (`Q = 45.0`) :
   - **Amputation du rendu du niveau** : dans `World.draw(ctx)` (l. 218–220), le corps du bloc `if (tile > 0) { const tx = x * this.tileSize - camX, ty = y * this.tileSize; }` a été coupé par `_balance_js_delimiters` juste avant l'appel à `SpriteForge.draw(...)`. Aucune brique, aucun tuyau et aucun sol ne sont dessinés.
   - **Physique incohérente entre slots** : `World` définit une grille de `15` lignes de `16 px` (`240 px` de haut, sol aux lignes 13–14 soit `y = 208..224`), tandis que `Player.init()` (l. 230) place Mario à `this.y = 450` (210 pixels sous le sol). De plus, `this.onGround` (l. 241) n'est jamais mis à `true`, rendant le saut inopérant.
   - **Coordonnées `NaN` et crash de collision** : `Gameplay.draw(ctx)` (l. 260–262) soustrait `World.camX` (`undefined`), envoyant `x = NaN` à `SpriteForge.draw`, et `Gameplay.update(dt)` (l. 271) appelle `Player.reset()` qui n'existe pas.
3. **[`gta1_liberty_city/11-gta1/index.html`](../output/generated_apps/gta1_liberty_city/11-gta1/index.html)** (`Q = 58.0`) :
   - **Crash Frame 1** : `Renderer.updateHUD()` (l. 300) appelle `World.entities.forEach(...)`, alors que `entities` est défini sur `Gameplay.entities` (d'ailleurs laissé vide `[]` à la ligne 257).
   - **Absence de contrôle joueur** : `Player.update(dt)` (l. 238–247) ne contient que la branche `if (this.inVehicle) { ... }` (la branche à pied `else` a été coupée au plafond de tokens), alors que `this.inVehicle` est initialisé à `null` et qu'aucun véhicule n'est créé.
4. **[`gta5_los_santos/12-gta5/index.html`](../output/generated_apps/gta5_los_santos/12-gta5/index.html)** (`Q = 45.0`) :
   - **Crash Frame 0** : `World.init()` (l. 230–240) instancie `new THREE_CORE.BoxGeometry(...)`, `new THREE_CORE.MeshStandardMaterial(...)` et `new THREE_CORE.Mesh(...)` au lieu de `THREE.BoxGeometry`, levant `TypeError: THREE_CORE.BoxGeometry is not a constructor`.
   - **Amputation de `World.init()` et crash caméra Frame 1** : la boucle de création des bâtiments s'arrête à `const b = new THREE_CORE.Mesh(bGeo, bMat);` (l. 240) sans positionner ni ajouter `b` à la scène. Ensuite, `Renderer.updateCamera(dt)` (l. 308) lit `Player.pos.x` alors que le slot 2 a stocké la position dans `Player.data.pos.x` (l. 249).
5. **[`synth_daw_studio/index.html`](../output/generated_apps/synth_daw_studio/index.html)** (`Q = 5.0`) :
   - **Hors-sujet structurel dû au gabarit codé en dur** : au lieu d'un studio DAW / synthétiseur Web Audio, le fichier injecte le squelette de jeu 2D avec `MISSION COMPLETE`, `WEAPON / ACTION WHEEL`, `SMARTPHONE OS` et `DIST:DOWNTOWN`.
   - **Caméra `NaN`, `Player.update` absent et `ReferenceError`** : `Renderer.updateCamera` (l. 289–291) interpole vers `Player.x`, `Player.y` et `Player.vx` (`undefined` $\to$ `NaN`). `Player` n'a pas de méthode `update(dt)` et référence `si` hors de la boucle `t.steps.forEach((s, si) => ...)` à la ligne 245.
6. **[`isometric_city_sim/index.html`](../output/generated_apps/isometric_city_sim/index.html)** (`Q = 60.0`) :
   - **Crash Frame 1** : `Player.draw(ctx)` (l. 239) et `Player.update(dt)` (l. 252) appellent `World.screenToIso(x, y)`, méthode absente de `World`.
   - **Action souris vide et itération 2D erronée** : le bloc `if (Input.mouse.down && this.activeBuilding && STATE.cash >= this.activeBuilding.cost)` (l. 251–253) a été vidé par `_balance_js_delimiters` ; `Gameplay.update` (l. 278) fait `World.grid.forEach(tile => ...)` sur un tableau 2D (où chaque élément est une ligne `Array` et non une case).
7. **[`vector_cad_canvas/index.html`](../output/generated_apps/vector_cad_canvas/index.html)** (`Q = 25.0`) :
   - **Crash Frame 1** : `Gameplay.update(dt)` (l. 292) appelle `World.layers.forEach(...)` alors que `layers` a été déclaré sur `Player.layers` (l. 230).
   - **Crash au relâchement de souris** : `Player.update(dt)` (l. 262) appelle `World.entities.push(...)` alors que `World.entities` est `undefined`. Le HUD (l. 322) affiche `DISTRICT: DOWNTOWN | TIME: 400 | CASH: $0 | HEALTH: 100%` dans un logiciel de CAO vectorielle.
8. **[`roguelike_dungeon_crawler/index.html`](../output/generated_apps/roguelike_dungeon_crawler/index.html)** (`Q = 45.0`) :
   - **Crash Frame 0** : `Player.init()` (l. 240) appelle `World.findSpawn()`, qui n'existe pas sur `World`.
   - **Écran noir et crashs en chaîne** : toutes les cases de `World.grid` sont initialisées avec `explored: false` (l. 209), et la boucle `World.update(dt)` censée calculer le champ de vision (FOV) a été tronquée à `const tile = this.grid[y][x];` (l. 229), de sorte qu'aucune case n'est jamais dessinée. De plus, `Player.update` appelle `Gameplay.endTurn()` (indéfini, l. 258) et `Renderer.updateHUD` appelle `World.tiles.forEach(...)` (indéfini, l. 307).

---

## 3. Causes Racines dans l'Architecture `topo_adk_parallel_forge_moa`

Le diagramme ci-dessous retrace la chaîne causale exacte dans [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py) (lignes 595–1121) qui explique pourquoi 100 % des applications générées passent la validation syntaxique mais échouent à l'exécution :

```mermaid
flowchart TB
    P["App Specification Prompt (dev4 / holdout4)"] --> T["Hardcoded 255-Line Game Kernel (75.7% of HTML bytes: GTA5 Modals, Tetris/Mario/GTA STATE)"]
    P --> F["4-Slot ParallelAgent (max_tokens = 450-470 per slot, zero shared symbol table)"]

    subgraph SLOTS["Uncoordinated Parallel Generation (No AppContractAgent)"]
        F --> S1["Slot 1: World (omits screenToIso, findSpawn, dropPiece, entities, layers)"]
        F --> S2["Slot 2: Player (calls missing World/self methods, truncates update)"]
        F --> S3["Slot 3: Gameplay (calls missing World.dropPiece / World.layers)"]
        F --> S4["Slot 4: Renderer (reads undefined Player.x/pos & World.entities -> NaN / TypeError)"]
    end

    S1 & S2 & S3 & S4 --> B["_balance_js_delimiters (rolls back <=150 chars & closes braces on token cutoff)"]
    T & B --> G["Static Gate: node --check (8/8 Syntax PASS, 0 Runtime Frames Executed)"]
    G --> J["LLM Judge (scores static text 37.88/100; LongDoc +24.25 masks App failure)"]
    G --> R["Browser Runtime: 0/8 Working Apps (6 Crash on Frame 0/1, 2 Render NaN/Blank)"]
```

![Chaîne de défaillance du générateur 4-slots (Mermaid)](../output/2026-10-25_0840_audit_local_swe_app_generator_report_failure_chain_mermaid.png)
![Infographie de la chaîne de défaillance du générateur local SWE/App](../output/2026-10-25_0840_audit_local_swe_app_generator_report_failure_chain_infographic.jpg)

### 3.1. Cause n° 1 — Décomposition parallèle à 4 slots sans contrat d'interface (`AppContractAgent` absent)

Bien que l'en-tête de [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py) (lignes 18–24) décrive un `SequentialAgent` exécutant d'abord un `AppContractAgent` (`window.APP`) puis un `ParallelAgent` suivi d'un `LoopAgent` de réparation, **ni `AppContractAgent`, ni `SequentialAgent`, ni `LoopAgent` ne sont instanciés dans `_execute_complete_app`** (les classes `SequentialAgent` et `LoopAgent` sont importées à la ligne 62 mais jamais utilisées dans tout le fichier).

En réalité, `_execute_complete_app` lance directement 4 `LlmAgent` en parallèle (`slot1_world_coder`, `slot2_player_coder`, `slot3_gameplay_coder`, `slot4_renderer_coder`) qui génèrent simultanément `World`, `Player`, `Gameplay` et `Renderer` en aveugle :
- le Slot 2 (`Player`) appelle des méthodes (`World.findSpawn()`, `World.screenToIso()`, `Gameplay.endTurn()`, `World.entities.push()`) que le Slot 1 (`World`) et le Slot 3 (`Gameplay`) ne connaissent pas ;
- le Slot 3 (`Gameplay`) appelle `World.dropPiece()`, `World.layers.forEach()` ou `Player.reset()`, absents des Slots 1 et 2 ;
- le Slot 4 (`Renderer`) lit `World.entities`, `World.tiles`, `Player.pos.x` ou `Player.x` sans savoir comment les Slots 1 et 2 ont nommé leurs structures de données.

### 3.2. Cause n° 2 — Famine de tokens par slot (`450–470` tokens) et troncature silencieuse par `_balance_js_delimiters`

Chaque slot parallèle est limité à `max_tokens = 470` (`450` pour le Slot 4) avec la consigne `<= 22 lines total` (lignes 642–718 de [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py)). Dès qu'un slot dépasse ce budget au milieu d'une méthode `init()`, `draw()` ou `update()`, la fonction déterministe `_balance_js_delimiters` (lignes 252–347) recule jusqu'au dernier `;` ou `}` et referme toutes les accolades ouvertes (`};`).

Ce mécanisme transforme une troncature franche en **amputation fonctionnelle silencieuse** :
- le code résultant passe `node --check` à 100 %, car les délimiteurs sont équilibrés ;
- mais la dernière méthode ou le corps de la boucle interne est supprimé (corps `if (tile > 0)` vidé dans `retro_mario_1`, méthode `Player.update(dt)` entière supprimée dans `synth_daw_studio`, corps `if (Input.mouse.down)` vidé dans `isometric_city_sim`, boucle FOV vidée dans `roguelike_dungeon_crawler`).

### 3.3. Cause n° 3 — Gabarit « Frankenstein » codé en dur (75.7 % du fichier HTML) et sur-adaptation aux 4 jeux de dev

Entre **74.4 % et 78.1 % des octets** de chaque fichier `index.html` généré (environ `14.3 Ko` sur `19.0 Ko`, soit `255` lignes sur `~365`) proviennent de chaînes Python codées en dur dans `_execute_complete_app` (lignes 758–1069 de [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py)). Ce squelette fusionne en dur des éléments spécifiques aux 4 prompts de `app_dev4` ([`prompts/*.md`](../prompts)) :
- **GTA 5 ([`12-gta5-oneshot.md`](../prompts/12-gta5-oneshot.md))** : `<div id="modalWheel">WEAPON / ACTION WHEEL</div>`, `<div id="modalDevice"><strong>SMARTPHONE OS</strong><hr>[1] Missions<br>[2] Vehicles<br>[3] Weather<br>[4] Stats</div>`, `<div id="bannerAlert">MISSION COMPLETE</div>`, `protagonist: 0, weather: 'CLEAR', health: 100, armor: 100, special: 100` ;
- **GTA 1 ([`11-gta1-oneshot.md`](../prompts/11-gta1-oneshot.md))** : `SpriteForge.drawExtruded25D(...)`, `cash: 0, multiplier: 1, wanted: 0, district: 'DOWNTOWN'` ;
- **Tetris ([`05-retro-tetris-oneshot.md`](../prompts/05-retro-tetris-oneshot.md))** : `lines: 0, combo: 0, b2b: 0`, palette GameBoy (`#0f380f`, `#306230`, `#8bac0f`, `#9bbc0f`) ;
- **Super Mario Bros 1-1 ([`07-retro-mario-1-oneshot.md`](../prompts/07-retro-mario-1-oneshot.md))** : `GRAVITY: 0.55`, `coins: 0, lives: 3, time: 400`, palette NES (`#fcfcfc`, `#3cbcfc`, `#f83800`).

Conséquences :
1. Sur les applications holdout qui ne sont pas des jeux d'arcade (`01_synth_daw_studio`, `03_vector_cad_canvas`), le générateur produit un hybride incohérent (un éditeur CAO ou un synthétiseur doté d'un smartphone GTA 5, d'une roue d'armes et d'un niveau de recherche policier `STATE.wanted`).
2. L'extracteur de titre `_extract_app_title_and_sections` (ligne 487 : `re.search(r"\*\*([^*]{4,80})\*\*", prompt[:400])`) capture le premier texte en gras de l'énoncé. Sur les 4 applications du holdout, ce premier texte en gras est `**Target Folder:**`, ce qui génère `<title>Target Folder:</title>` dans 100 % des applications holdout.
3. Sur les 4 applications de dev, l'énoncé contient `<TARGET_FOLDER>/05-retro-tetris`, ce qui a écrit les fichiers dans un sous-dossier supplémentaire (`output/generated_apps/retro_tetris/05-retro-tetris/index.html`) au lieu de la cible attendue `output/generated_apps/retro_tetris/index.html`.

### 3.4. Cause n° 4 — Angle mort de la validation (`node --check`) et du juge LLM statique

1. **`node --check` ne vérifie que la grammaire lexicale/syntaxique** : il ne charge pas le DOM et n'exécute ni `initGame()` ni `gameLoop()`.
2. **Le juge LLM évalue l'apparence du code source sans l'exécuter** : voyant un bloc HTML complet de 365 lignes doté d'un moteur Web Audio (`AudioEngine`), d'un gestionnaire de particules (`FX`) et d'une boucle `requestAnimationFrame` (tous issus du gabarit Python codé en dur), le juge attribue `60.0 / 100` à `isometric_city_sim`, `58.0 / 100` à `gta1_liberty_city` et `45.0 / 100` à `retro_mario_1` et `gta5_los_santos`, alors qu'aucune de ces applications ne dépasse la Frame 1 dans un navigateur.

---

## 4. Audit du Régime `CODE_MODULE` (Générateur SWE / DeepSWE) et du Protocole Expérimental

### 4.1. Exécution réelle des modules `deepswe` générés (`CODE_MODULE`)

Le régime `CODE_MODULE` (`_execute_code_module`, lignes 1259–1352 de [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py)) a également été audité en exécutant réellement les blocs Python générés dans `H20261024_03_parallel_forge_v24_complex_dev12` et `H20261024_03_parallel_forge_v24_complex_holdout10` :

| Item ID (`CODE_MODULE`) | Suite | Note Juge `BASE` | Note Juge `CAND` (`v24`) | Code retour Python (`CAND`) | Résultat d'exécution réel du code généré par `CAND` (`v24`) |
|---|---|:---:|:---:|:---:|---|
| `deepswe:aiomonitor-task-snapshots-diff` | `complex_dev12` | 95.0 | 95.0 | **`rc = 1`** | **Échec des tests unitaires** (`FAILED (errors=2)`) — non réparé |
| `deepswe:bandit-structured-nosec-directives` | `complex_dev12` | 98.0 | 98.0 | **`rc = 1`** | **`AssertionError`** à l'exécution des auto-tests — non réparé |
| `deepswe:dasel-html-document-format` | `complex_dev12` | **98.0** | 66.5 | **`rc = 1`** | `ModuleNotFoundError: No module named 'bs4'` (ignoré par le filtre ligne 411) |
| `deepswe:dynamodb-toolbox-lazy-recursive-schemas` | `complex_dev12` | 80.0 | **98.0** | `rc = 0` | Affiche `❌ Circular data passed (should have failed).` sans lever d'`AssertionError` |
| `deepswe_holdout:ofetch-per-origin-circuit-breaker` | `complex_holdout10` | 81.5 | 95.0 | `rc = 0` | Auto-tests exécutés sans erreur (`rc = 0`) |
| `deepswe_holdout:prometheus-transactional-reload-status` | `complex_holdout10` | 86.5 | 95.0 | N/A (Go) | Code Go — non exécuté par `_verify_python_blocks_in_sandbox` |
| `deepswe_holdout:prometheus-typed-label-sorting` | `complex_holdout10` | 87.5 | 87.5 | `rc = 0` | Auto-tests exécutés sans erreur (`rc = 0`) |

Pourquoi `_execute_code_module` n'a-t-il réparé aucun des échecs d'exécution sur `complex_dev12` alors que `_verify_python_blocks_in_sandbox` a bien détecté `ok_sandbox = False` ?
- Parce qu'aux lignes 1314–1335 de [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py), la « réparation » en cas d'échec de la sandbox se limite à deux expressions régulières cherchant le message Python `"Did you mean: '...'?"` dans `stderr` (`m_attr` et `m_name`).
- Lorsqu'une `AssertionError` ou une erreur de logique survient dans les tests unitaires (`aiomonitor`, `bandit`), le code ne déclenche aucun agent de correction et renvoie le code défectueux tel quel.

### 4.2. Itérations multiples (`v1` à `v25`) et asymétrie du budget de tokens

L'inspection de `output/moa_runs/` montre **25 versions successives** (`H20261024_03_parallel_forge_complex_dev12` jusqu'à `v25`) exécutées sur `complex_dev12`. Sur la sous-tranche `prompts_complete_apps` ($n=4$), les scores moyens `Q_app` au fil des 25 versions ont oscillé entre `10.00` (`v20`), `12.50` (`v18`), `15.00` (`v6`, `v21`), `37.50` (`v8`, `v22`), `35.88` (`v23`), `42.00` (`v24`) et `33.50` (`v25`), contre `40.62` pour `gemma4:26b-a4b` seul.

Par ailleurs, la comparaison avec `model:gemma4:26b-a4b` (`BASE`) souffre d'une asymétrie de budget :
- `BASE` a été exécuté avec `max_tokens = 1600` (`gen_tokens_mean = 1600.0` sur `complex_dev12` et `1599.9` sur `complex_holdout10`), ce qui tronque systématiquement (`8 / 8` applications sans `</html>` et `7 / 7` documents longs coupés avant la fin du dernier chapitre) ;
- `CAND` (`topo_adk_parallel_forge_moa`) combine 4 appels LLM parallèles (`~1 812` tokens générés en moyenne) auxquels s'ajoutent `~3 500` tokens de gabarit HTML/JS codé en dur dans le script Python.

---

## 5. Recommandations d'Ingénierie et de Rigueur Scientifique

Pour que le générateur local d'applications et de modules SWE produise des applications réellement fonctionnelles et que l'évaluation reflète la réalité d'exécution :

1. **Remplacer la validation statique (`node --check`) par une sonde d'exécution runtime (`headless_app_probe`)** :
   - Exécuter chaque `index.html` généré dans un contexte Node.js/VM ou Playwright headless pendant au moins `initGame()` + `10` frames de `gameLoop()` + événements clavier/souris synthétiques.
   - Rejeter (ou envoyer en boucle de réparation avec la stack trace exacte) tout code qui :
     - lève une `TypeError`, `ReferenceError` ou `SyntaxError` à l'initialisation ou dans `gameLoop` ;
     - produit des coordonnées `NaN` dans la caméra ou les appels Canvas (`fillRect`, `drawImage`, `translate`, `scale`) ;
     - n'émet aucun appel de dessin hors remplissage du fond (`nonBgDraws == 0`).
2. **Supprimer le gabarit de jeu codé en dur et restaurer un vrai contrat d'interface (`AppContractAgent`)** :
   - Retirer de [`adk_parallel_forge_moa.py`](../local_llm_adk/architectures/adk_parallel_forge_moa.py) les éléments spécifiques aux prompts de dev (`SMARTPHONE OS`, `WEAPON / ACTION WHEEL`, `MISSION COMPLETE`, `district: 'DOWNTOWN'`, `wanted`, palettes GameBoy/NES).
   - Si une architecture multi-slots est utilisée, faire générer au préalable un contrat JSON/JS strict (liste fermée des classes/objets, signatures exactes des méthodes publiques et types des propriétés partagées) injecté à tous les slots, ou générer le code applicatif en flux séquentiel/continu avec un budget de tokens adapté (`4 096–8 192` tokens) afin d'éviter les appels inter-slots vers des méthodes inexistantes.
3. **Interdire la troncature destructive dans `_balance_js_delimiters`** :
   - Augmenter le budget de tokens par module (au moins `1 024–1 500` tokens par sous-système au lieu de `450–470`) et utiliser la continuation sans couture (`C2`) lorsqu'un module atteint `finish_reason == "length"`, au lieu de supprimer la fin du bloc et de refermer les accolades à l'aveugle.
4. **Brancher une vraie boucle de réparation (`LoopAgent`, `max_iterations=1`) sur `CODE_MODULE` et `COMPLETE_APP`** :
   - Lorsque `_verify_python_blocks_in_sandbox` ou la sonde runtime JS retourne une stack trace (`AssertionError`, `TypeError`, `ReferenceError`), transmettre la trace d'erreur au modèle pour une passe de correction ciblée au lieu de se limiter au motif regex `"Did you mean: '...'?"`.
5. **Évaluer à budget de tokens équitable et enregistrer la décision `INCONCLUSIVE` / `REJECT` pour `H-20261024-03`** :
   - Ne jamais comparer un mono-modèle plafonné à `1 600` tokens sur des tâches demandant `2 200` mots ou une application HTML5 complète face à un pipeline multi-appels disposant de `~5 000` tokens effectifs.
   - Mettre à jour le statut de `H-20261024-03` dans [`output/research/journal.jsonl`](../output/research/journal.jsonl) conformément au verdict `INCONCLUSIVE` de `compare_runs.py` (et `REJECT` sur la sous-tranche `COMPLETE_APP` où `0 / 8` applications fonctionnent et $\Delta Q_{\text{holdout}} = -7.50$).
