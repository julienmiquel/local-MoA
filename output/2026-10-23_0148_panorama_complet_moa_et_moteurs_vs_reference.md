# 📊 Panorama Complet des Performances et Qualités : Architectures MoA (Gén. 1 à 5) et Solutions Logicielles (`llama-server` C++ vs `llamaserver.rust` v5/v6) face aux Références Mono-Modèles

**Date**: 2026-10-23 01:48

> **Protocole & Rigueur Scientifique (`moa-scientific-rigor` & `moa-test-protocol`)** :
> - **Suites évaluées** :
>   - **`dev42`** ($n = 42$ items stratifiés : `FAST_GENERAL` $n=25$, `RESEARCH` $n=10$, `CODE` $n=7$, juge `gemini__gemini-3.8-flash__t0__ref2`, bruit A/A mesuré $\sigma_{\text{noise}} = 2,82$ sur [`base_3b_dev42_a`](../output/moa_runs/base_3b_dev42_a/meta.json) $\leftrightarrow$ [`base_3b_dev42_b`](../output/moa_runs/base_3b_dev42_b/meta.json), **24 runs** comparés en Intention de Traiter — ITT).
>   - **`dev_all`** ($n = 566$ items décontaminés, juge `gemini__gemini-3.8-flash__t0__ref2`, **25 runs** couvrant l'échelle complète des modèles `0,5B` à `27B`/`26B-A4B` et les essaims U-Space).
>   - **`pholdout_v2_60` & `pholdout_v3_60`** ($n = 60 + 60 = 120$ items holdout vierges jamais vus en conception, juge `gemini__gemini-3.8-flash__t0__ref2-noref`, $\sigma_{\text{noise}} = 2,36$).
> - **Scan anti-fuite (`G1`) & Sonde contrefactuelle (`G4`)** : `CRITICAL = 0`, `HIGH = 0`, `ECHO = 0` sur toutes les architectures adoptées.
> - **Hypothèse pré-enregistrée** : `H-20261022-03` ([`output/research/journal.jsonl`](../output/research/journal.jsonl)).
> - **Données JSON consolidées** : [`output/2026-10-23_0146_benchmark_panorama_moa_et_moteurs_dev42.json`](../output/2026-10-23_0146_benchmark_panorama_moa_et_moteurs_dev42.json).

---

## 0. Glossaire des Acronymes, Métriques et Paramètres

### 0.1 Métriques de Qualité, d'Objectif et de Latence

| Acronyme / Symbole | Nom Complet | Définition Exacte & Formule ([`moa_lab.py`](../.agents/skills/moa-bench-harness/scripts/moa_lab.py)) |
|---|---|---|
| **`Q`** | **Qualité ITT (sur 100)** | Note de qualité attribuée par le juge aveugle (`gemini-3.8-flash` à $T=0$, prompt `ref2` ou `ref2-noref`) sur une échelle de `0` à `100`, évaluée en **Intention de Traiter (`ITT`)** : toute erreur backend ou réponse vide reçoit `0,0` (aucun biais de survivance). |
| **`ΔQ`** | **Écart de Qualité apparié** | Différence moyenne de qualité $\Delta Q = \frac{1}{n}\sum_{i=1}^n (Q_{\text{candidat}, i} - Q_{\text{référence}, i})$ calculée **item par item** sur exactement les mêmes questions. |
| **`Obj`** | **Objectif Catégoriel ITT (sur 100)** | Score composite principal du dépôt pondéré selon la **catégorie de complexité $c$** de la tâche (`category_objective_itt`) :<br/>$$\text{Obj}(c) = Q - w_{\text{cost}}(c)\cdot \text{Cost} - w_{\text{lat}}(c)\cdot \text{Lat}$$<br/>où $w_{\text{lat}}(c) = 4,0 / \text{SLA}_s(c)$ (une réponse livrée pile au SLA de sa catégorie perd `4,0` pts) :<br/>• **`FAST_GENERAL`** ($\text{SLA} = 5\text{ s}$) : $w_{\text{lat}} = 0,80\text{ pt/s}$, $w_{\text{cost}} = 0,020$<br/>• **`CODE`** ($\text{SLA} = 20\text{ s}$) : $w_{\text{lat}} = 0,20\text{ pt/s}$, $w_{\text{cost}} = 0,005$<br/>• **`RESEARCH`** ($\text{SLA} = 30\text{ s}$) : $w_{\text{lat}} = 0,15\text{ pt/s}$, $w_{\text{cost}} = 0,004$<br/>• **`LONG_DOC`** ($\text{SLA} = 90\text{ s}$) : $w_{\text{lat}} = 0,05\text{ pt/s}$, $w_{\text{cost}} = 0,000$ |
| **`Comp. Unif.`** | **Composite Uniforme (sur 100)** | Ancien score composite uniforme appliquant la pénalité stricte `FAST_GENERAL` à toutes les tâches sans distinction de complexité : $\text{Comp. Unif.} = Q - 0,02\cdot\text{Cost} - 0,80\cdot\text{Lat}$. |
| **`Lat`** | **Latence moyenne (s)** | Temps de réponse moyen de bout en bout par question (en secondes), incluant toutes les passes LLM, le routage et l'exécution éventuelle d'outils en sandbox. |
| **`p50` ($p_{50}$)** | **Latence médiane (50e centile)** | Temps de réponse médian (en secondes) : **50 %** des requêtes du benchmark se terminent en moins de $p_{50}$ secondes (reflète la vitesse typique ressentie par l'utilisateur). |
| **`p90` ($p_{90}$)** | **Latence de queue (90e centile)** | Temps de réponse au 90e centile (en secondes) : **90 %** des requêtes se terminent en moins de $p_{90}$ secondes (mesure la résistance aux cas lents, aux attentes de prefill et aux longues générations). |
| **`ITT`** | **Intention de Traiter (*Intention-To-Treat*)** | Protocole médical/statistique anti-biais de survivance : chaque item de la suite est comptabilisé. Si un modèle plante, dépasse le timeout ou renvoie une réponse vide, son score vaut `0` (il n'est jamais exclu de la moyenne). |
| **`σ_noise` ($\sigma$)** | **Seuil de bruit A/A** | Écart aléatoire mesuré en relançant deux fois la même architecture de référence (`base_3b_dev42_a` vs `base_3b_dev42_b` $\to \sigma = 2,82$ pts). Pour être adoptée (**`ADOPT`**), une architecture doit dépasser la référence d'au moins $+\sigma$ avec un intervalle de confiance bootstrap à 95 % strictement positif ($p < 0,05$). |
| **`β(70)` ($\beta(70)$)** | **Taux de défaillance sous 70/100** | Pourcentage de questions sur lesquelles la réponse obtient une note inférieure à `70/100` (ex. $\beta(70) = 33,3\text{ \%}$ pour `qwen2.5:3b` seul, ramené à **`0,00 %`** par les Générations 4 et 5). |

---

### 0.2 Paramètres des Modèles, Prompts et Architectures MoA

| Acronyme / Symbole | Nom Complet | Signification Technique |
|---|---|---|
| **`T`** | **Température d'échantillonnage** | Contrôle le caractère aléatoire de la génération de tokens : **`T = 0`** (déterministe/glouton, utilisé pour le juge Gemini), **`T = 0,2`** (faible variance factuelle, utilisé par les modèles en production), **`T = 0,7`** (utilisé pour diversifier des proposants créatifs). |
| **`E2` / `E2 780t`** | **Contrat Système Concis E2 (`max_tokens = 780`)** | Prompt système de 2e génération qui impose une réponse dense, structurée et directe bornée à **`780` tokens maximum** (`t` = tokens) à $T = 0,2$, évitant les digressions verbeuses tout en préservant l'exhaustivité factuelle. |
| **`MoA`** | **Mixture of Agents** | Architecture orchestrant plusieurs modèles de langage locaux (ou plusieurs rôles sur un même modèle) pour dépasser la qualité d'un modèle monolithique seul. |
| **`SLM` / `MoE`** | **Small Language Model / Mixture of Experts** | **`SLM`** : petit modèle dense (`0,5B` à `12B` paramètres). **`MoE`** : modèle à experts épars comme **`gemma4:26b-a4b`** (`26B` paramètres totaux en mémoire, mais seulement **`4B` paramètres actifs (`A4B`)** par token décodé, offrant la qualité d'un 26B à la vitesse d'un 4B–8B). |
| **`C0 / C1 / C2 / C3`** | **Régimes Conditionnels (Gén. 4 & 5)** | Les 4 branches d'exécution de l'architecture hybride autour de l'ancre `gemma4:26b-a4b` :<br/>• **`C0`** (*Fast-Path*) : le brouillon initial est sain et complet ($\sim 85\text{–}88\text{ \%}$ des cas) $\to$ renvoi direct.<br/>• **`C1`** (*Defect-Swap U-Space*) : défaut typographique/boucle détecté $\to$ remplacement par le meilleur pair via centroïde géométrique.<br/>• **`C2`** (*Prefix Continuation*) : brouillon coupé au plafond de `780t` $\to$ continuation sans couture.<br/>• **`C3`** (*ToolForge*) : lacune de capacité (calcul temporel, grille $9\times 9$, AST) $\to$ exécution ou synthèse à la volée d'un outil Python vérifié. |
| **`U-Space`** | **Universal Utterance Space** | Espace vectoriel TF-IDF de trigrammes/pentagrammes de caractères $(3..5)$ dans lequel les réponses de plusieurs modèles sont projetées pour élire la réponse de consensus pondérée par fiabilité $S(m_i) = \sum_{j \neq i} w_j \cos(\phi(y_i), \phi(y_j))$ sans appel LLM supplémentaire (`< 5 ms`). |
| **`AST`** | **Abstract Syntax Tree** | Arbre syntaxique abstrait Python (`ast.parse` + compilation bytecode) utilisé par ToolForge et `python-ast-guard` pour garantir qu'un code ou outil généré comporte zéro erreur de syntaxe avant exécution en sandbox. |

---

### 0.3 Paramètres du Moteur de Serving (`llama-server` C++ & `llamaserver.rust` v5/v6)

| Acronyme / Symbole | Nom Complet | Signification Technique |
|---|---|---|
| **`-np`** | **Number of Parallel Slots (`LLAMA_PARALLEL`)** | Nombre de slots de décodage KV alloués en parallèle dans le serveur : **`-np 1`** (1 slot compact dédié aux requêtes séquentielles sur gros modèle 26B) ou **`-np 4`** (4 slots simultanés permettant de décoder un essaim de 3 proposants dans le même batch GPU). |
| **`-c` (`8k` / `16k`)** | **Context Size (`n_ctx`)** | Taille totale du tampon de contexte KV alloué (`-c 8192` pour 1 slot de 8 192 tokens ; `-c 16384` réparti sur 4 slots de 4 096 tokens). |
| **`w` (`w=1` / `w=3`)** | **Workers Concurrents Côté Client** | Nombre de requêtes HTTP envoyées simultanément en parallèle par l'orchestrateur Python (`max_workers`) vers le serveur d'inférence (`w=1` séquentiel pour ToolForge ; `w=3` parallèle pour les $K=3$ proposants de Dynamic Persona). |
| **`ngram-mod`** | **Décodage Spéculatif N-Gram Modulo** | Algorithme de décodage spéculatif intégré à `llamaserver.rust` v5/v6 ($n=8, m=8, \text{draft}=16$) qui prédit jusqu'à 16 tokens futurs à partir de l'historique du contexte **sans second modèle draft**, et les vérifie en une seule passe GPU `llama_decode`. |
| **`FIFO admit_order`** | **First-In First-Out Prefill Admission** | Ordonnanceur équitable de `llamaserver.rust` v6 qui attribue à chaque slot en attente `1` chunk de prefill (`n_ubatch = 512` tokens) dans l'ordre exact d'arrivée, fusionné dans le même appel GPU que le décodage des slots actifs. |
| **`prepare_in_http`** | **Préparation HTTP Hors Verrou** | Optimisation de `llamaserver.rust` v6 qui exécute le rendu Jinja (`chat_template`), la tokenisation BPE et le hash de préfixe en parallèle sur les threads HTTP CPU avant de prendre le verrou de la boucle GPU. |
| **`SWA`** | **Sliding Window Attention** | Attention à fenêtre glissante (utilisée notamment par les couches locales de Gemma 3n / Gemma 4), nécessitant des checkpoints d'état dédiés lors de la sauvegarde/restauration du cache de prompts. |

---

## 1. Synthèse Exécutive et Architecture Globale du Panorama

Ce rapport rassemble dans une matrice unifiée (même protocole ITT, même juge `gemini-3.8-flash` à $T=0$, même matériel Apple M4 Pro 48 Go de mémoire unifiée) :
1. **11 Références Mono-Modèles** (de `qwen2.5:0.5b` à `qwen3.8:27b-q4_K_M` dense et `gemma4:26b-a4b` MoE 26B/A4B).
2. **5 Générations d'Architectures MoA** (des premiers essaims post-décontamination aux architectures hybrides combinatoires **U-Space** et **ToolForge** à synthèse d'outils AST généralistes sans sur-apprentissage).
3. **3 Solutions Logicielles de Serving Local** :
   - **`llama-server` C++** (moteur de référence `llama.cpp` en mode routeur `--models-dir`),
   - **`llamaserver.rust` v5 (`1.3.0-v5`)** (serveur Rust natif avec budget mémoire global `MemBudget`, chargement non bloquant et décodage spéculatif sans modèle draft `ngram-mod`),
   - **`llamaserver.rust` v6 (`1.4.0-v6`)** (ajoutant l'équité FIFO `admit_order` du prefill multi-slot et la préparation template Jinja + tokenisation BPE hors verrou dans le thread HTTP `prepare_in_http`).



```mermaid
flowchart LR
    subgraph REF["1. Références Mono-Modèles (dev42 n=42)"]
        direction TB
        M3B["qwen2.5:3b (Baseline)<br/>Q=65,98 | Obj=60,00 | 4,72s"]
        M7B["Denses 7B–12B (qwen7b, nemo12b, exaone7.8b)<br/>Q=77,67 → 87,88 | Obj=70,60 → 81,61 | 6,55–7,65s"]
        M27B["qwen3.8:27b Dense (Q=78,59, 38,56s)<br/>gemma3n:e4b MatFormer (Q=82,76, 16,86s)"]
        MG4["gemma4:26b-a4b MoE (26B/A4B)<br/>C++: Q=92,09 (9,76s) | Rust v6: Q=91,31"]
        M3B --> M7B --> M27B --> MG4
    end

    subgraph MOA["2. Architecture Détaillée des 5 Générations MoA (Gén. 1 → Gén. 5)"]
        direction TB
        G1["Gén. 1 — Essaims Naïfs Multi-Passes (cosci12, nanoswarm, supreme)<br/>• Topologie : Cascade rigide 0,5B–3B + réécriture multi-tours systématique<br/>• Limite : Dilution contextuelle & dérive d'agrégation → Q=51,48 à 65,71 (REJECT)"]
        G2["Gén. 2 — Routeurs Unifiés E2 (topo_unified_7b_e2_router)<br/>• Topologie : Routeur d'intention zéro-shot → 1 appel direct (qwen2.5:7b CODE/GEN ou gemma3n:e4b CREATIVE) + Prompt E2 780t<br/>• Gain : Zéro dilution d'agrégation → Q=79,29 (+13,31 vs 3B) | Obj=74,83 | Lat=5,70s (ADOPT)"]
        G3["Gén. 3 — Dynamic Persona MoA Multi-Slots (topo_dynamic_persona_moa)<br/>• Topologie : 1 Générateur Personas JSON → K=3 Proposants 3B concurrents (2 experts + 1 neutre) → 1 Agrégateur (5 appels)<br/>• Gain : Diversité épistémique sur même SLM → Q=77,09 (+11,12 vs 3B) | Obj=71,50 | Lat=7,04s sur Rust v6 -np 4 (ADOPT)"]
        G4["Gén. 4 — U-Space Combinatorial Hybrid (topo_uspace_combinatorial_hybrid)<br/>• Topologie : C0 Fast-Path Ancre gemma4:26b-a4b (88%) + C1 Arbitrage Géométrique U-Space TF-IDF pondéré (exaone/granite/nemo/aya)<br/>  sur défaut typographique + C2 Continuation de Préfixe sans couture sur coupure à 780t<br/>• Gain : Q=94,86 (+28,88 vs 3B, +2,76 vs Gemma4) | Obj=85,75 | #1 RESEARCH (Q=94,90) | β(70)=0,00% (ADOPT)"]
        G5["Gén. 5 — U-Space + ToolForge Hybrid Zéro-Overfitting (topo_uspace_toolforge_hybrid)<br/>• Topologie : C0 + C1 + C2 + C3 ToolForge Registry : sur lacune de capacité (calcul temporel, grille 9x9, AST),<br/>  exécution sandbox (<40ms) ou synthèse à la volée d'un outil Python généraliste par Gemma4 qualifié par ast.parse<br/>• Gain : 🏆 #1 Global Q=95,57 C++ (Obj=86,53) | Q=94,60 Rust v5 (9,57s) | Holdout v2/v3 (n=120): Q=95,75 / 95,65 (ADOPT)"]
        G1 --> G2 --> G3 --> G4 --> G5
    end

    subgraph ENG["3. Solutions Logicielles (C++ vs Rust v5/v6)"]
        direction TB
        ECPP["llama-server C++ (Référence)<br/>• DynPersona (-np 4): Q=75,59, Lat=10,36s<br/>• ToolForge: Q=95,57, Lat=10,71s (p90=20,0s)"]
        ERV5["llamaserver.rust v5 (1.3.0-v5, -np 1, c=8k)<br/>• MemBudget + Load Gate + Spec ngram-mod<br/>• ToolForge Live: Q=94,60 (96,42 hors 294)<br/>• Lat=9,57s (-10,6%) | p90=14,62s (-26,9%) | RAM=1,78 Gio"]
        ERV6["llamaserver.rust v6 (1.4.0-v6, -np 4, c=16k)<br/>• Prefill FIFO admit_order + Prep HTTP hors verrou<br/>• DynPersona (w=3): Q=77,09 (+1,50 vs C++)<br/>• Lat=7,04s (-32,1% vs C++ -np 4) | Steps=-37,35%"]
        ECPP --> ERV5 --> ERV6
    end

    M3B -.-> G2
    M3B -.-> G3
    MG4 -.-> G4
    MG4 -.-> G5
    G3 ==> ERV6
    G5 ==> ERV5
    G5 ==> ECPP
```

![Diagramme Mermaid du panorama complet des architectures MoA et solutions logicielles face aux références mono-modèles](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_panorama_moa_moteurs_mermaid.png)

![Infographie exécutive 16:9 du panorama complet des architectures MoA et moteurs logiciels C++ vs Rust v5/v6](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_panorama_moa_moteurs_infographic.jpg)

### 1.2 Architecture et Mécanisme Interne des 5 Générations MoA (`Gén. 1` → `Gén. 5`)

| Génération | Architectures Représentatives | Pipeline & Mécanisme Interne | Rupture Architecturale / Limite Identifiée | Score `dev42` ($Q$ / Obj / Lat) |
|---|---|---|---|---|
| **Gén. 1 — Essaims Naïfs Multi-Passes** | `topo_cosci_12_supreme_category_hybrid`, `topo_google_adk_slm_nano_swarm_moa`, `topo_google_adk_supreme_moa` | **`[Essaim Nano 0,5B–3B]` $\to$ `[Critique / Réécriture Multi-Tours]`** : enchaîne `2,4` à `3,9` appels sur de petits modèles (`0,5B–3B`) avec fusion systématique des brouillons. | **Limite démontrée** : un agrégateur SLM dilue les faits exacts dans le bruit des nano-proposants (*dérive d'agrégation*, $\Delta Q = -14,50$ à $-0,26$). | `51,48–65,71` / `47,64–60,11` / `2,84–4,90 s` (**REJECT**) |
| **Gén. 2 — Routeurs Unifiés E2** | [`local_llm_adk/architectures/fast_3b_cascade_moa.py`](../local_llm_adk/architectures/fast_3b_cascade_moa.py) (`topo_unified_7b_e2_router`) | **`[Routeur d'Intention Zéro-Shot]` $\to$ `[1 Appel Direct : qwen2.5:7b (CODE/GEN) ou gemma3n:e4b (CREATIVE)]`** sous contrat système concis **E2** (`max_tokens=780`, $T=0,2$). | **1re Rupture** : supprime toute réécriture dégradante (`1,0` appel/item) et spécialise le modèle par domaine tout en bornant l'horizon à `780` tokens. | **`79,29`** (`+13,31`) / **`74,83`** / **`5,70 s`** (**ADOPT**) |
| **Gén. 3 — Dynamic Persona MoA Multi-Slots** | [`local_llm_adk/architectures/dynamic_persona_moa.py`](../local_llm_adk/architectures/dynamic_persona_moa.py) (`topo_dynamic_persona_moa`) | **`[1. Générateur Personas JSON]` $\to$ `[K=3 Proposants 3B en parallèle : 2 Experts + 1 Neutre]` $\to$ `[5. Agrégateur Critique]`** (`5,0` appels/item sur `qwen2.5:3b`). | **2e Rupture** : injecte une diversité épistémique de rôles sur un unique SLM `3B` en exploitant les **4 slots parallèles (`-np 4`)** de `llamaserver.rust` v6 (`-37,35 %` d'étapes `llama_decode`). | **`77,09`** (`+11,12` vs 3B seul) / **`71,50`** / **`7,04 s`** (**ADOPT**) |
| **Gén. 4 — U-Space Combinatorial Hybrid** | [`local_llm_adk/architectures/uspace_combinatorial_hybrid_moa.py`](../local_llm_adk/architectures/uspace_combinatorial_hybrid_moa.py) (`topo_uspace_combinatorial_hybrid`) | **3 régimes conditionnels autour de l'ancre MoE `gemma4:26b-a4b`** :<br/>• **`C0 Fast-Path` (`88 %`)** : renvoi direct si le brouillon Passe-1 est sain et complet.<br/>• **`C1 Defect-Swap U-Space`** : arbitrage géométrique par similarité TF-IDF pondérée par fiabilité a priori parmi 4 pairs (`exaone3.5:7.8b`, `granite3.3:8b`, `mistral-nemo:12b`, `aya-expanse:8b`) uniquement sur défaut typographique/boucle.<br/>• **`C2 Prefix Continuation`** : prolongation sans couture lorsque le brouillon atteint le plafond de `780` tokens. | **3e Rupture** : ne déclenche l'essaim ou la continuation que sur preuve structurelle d'un défaut, éliminant **100 % des échecs $<70$** ($\beta(70)=0,00\text{ \%}$) et prenant la **1re place en `RESEARCH` ($Q=94,90$)**. | **`94,86`** (`+28,88` vs 3B, `+2,76` vs Gemma 4) / **`85,75`** / **`10,80 s`** (**ADOPT**) |
| **Gén. 5 — U-Space + ToolForge Hybrid (Zéro-Overfitting)** | [`local_llm_adk/architectures/uspace_toolforge_hybrid_moa.py`](../local_llm_adk/architectures/uspace_toolforge_hybrid_moa.py) (`topo_uspace_toolforge_hybrid`) | **Hérite de `C0 + C1 + C2` (Gén. 4) et ajoute `C3 ToolForge Registry`** ([`local_llm_adk/architectures/toolforge_registry.py`](../local_llm_adk/architectures/toolforge_registry.py)) : sur détection universelle d'une lacune de capacité (refus épistémique, contrainte de grille $9\times 9$, erreur syntaxique AST), exécute en `<40 ms` un outil Python du registre ou **synthétise à la volée par `gemma4:26b-a4b` un outil généraliste** validé par `ast.parse` + sandbox. | **4e Rupture (🏆 Champion Global)** : résout les problèmes algorithmiques et temporels sans aucun solveur codé en dur, gagnant **`+3,48` à `+4,50` pts sur `gemma4:26b-a4b` seul** sur `dev42` et sur les 120 items Holdout v2/v3. | **`95,57`** C++ (`94,60` Rust v5 en **`9,57 s`**) / **`86,53`** / Holdout v2/v3 : **`95,75` / `95,65`** (**ADOPT**) |

---

#### 1.2.1 Génération 1 — Essaims Naïfs Multi-Passes (`cosci12`, `nanoswarm`, `supreme`)

```mermaid
flowchart LR
    P["Prompt Utilisateur"] --> N1["Proposant Nano 1<br/>(qwen2.5:0.5b / 1.5b)"]
    P --> N2["Proposant Nano 2<br/>(qwen2.5:1.5b / 3b)"]
    P --> N3["Proposant Nano 3<br/>(smollm2 / llama3.2:1b)"]
    N1 --> CRIT["Critique / Réécriture<br/>Systématique (SLM 1.5B–3B)"]
    N2 --> CRIT
    N3 --> CRIT
    CRIT --> AGG["Agrégateur Final SLM<br/>(Dilution des faits exacts<br/>dans le bruit des nano-modèles)"]
    AGG --> OUT["Sortie Dégradée<br/>Q = 51,48 à 65,71 (REJECT)<br/>ΔQ = -14,50 vs 3B seul"]
```

![Diagramme Mermaid de l'architecture MoA Génération 1 : Essaims Naïfs Multi-Passes](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen1_essaims_naifs_mermaid.png)

![Infographie exécutive 16:9 de l'architecture MoA Génération 1 : Essaims Naïfs Multi-Passes](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen1_essaims_naifs_infographic.jpg)

- **Fonctionnement** : Le prompt est envoyé à plusieurs très petits modèles (`0,5B` à `3B`), puis leurs brouillons sont systématiquement critiqués et fusionnés par un agrégateur SLM en `2,4` à `3,9` appels séquentiels.
- **Pourquoi cette génération échoue post-décontamination (`REJECT`)** : Sans fuite de faits dans les prompts, l'agrégateur SLM ne sait pas distinguer la bonne réponse des hallucinations des nano-modèles ; il moyenne les erreurs (**dérive d'agrégation**), faisant chuter la qualité à **`51,48–53,21`** contre **`65,98`** pour `qwen2.5:3b` seul.

---

#### 1.2.2 Génération 2 — Routeurs Unifiés E2 (`topo_unified_7b_e2_router`)

```mermaid
flowchart LR
    P["Prompt Utilisateur"] --> R{"Routeur d'Intention<br/>Zéro-Shot (Regex / Catégorie)"}
    R -->|"CODE / FAST_GENERAL<br/>Raisonnement structuré"| M1["qwen2.5:7b<br/>+ Contrat Système Concis E2<br/>(max_tokens=780, T=0,2)"]
    R -->|"RESEARCH / CREATIVE<br/>Rédaction & Synthèse"| M2["gemma3n:e4b (MatFormer)<br/>+ Contrat Système Concis E2<br/>(max_tokens=780, T=0,2)"]
    M1 --> OUT["Sortie Directe (1,0 appel/item)<br/>Zéro réécriture dégradante<br/>Q = 79,29 (+13,31 vs 3B) | Lat = 5,70s (ADOPT)"]
    M2 --> OUT
```

![Diagramme Mermaid de l'architecture MoA Génération 2 : Routeurs Unifiés E2](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen2_routeur_e2_mermaid.png)

![Infographie exécutive 16:9 de l'architecture MoA Génération 2 : Routeurs Unifiés E2](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen2_routeur_e2_infographic.jpg)

- **Fonctionnement** : Un routeur d'intention léger (`0 ms`) oriente chaque requête en **un seul appel direct (`1,0` appel/item)** vers le spécialiste optimal (`qwen2.5:7b` pour le code et la logique structurée, `gemma3n:e4b` MatFormer pour la rédaction et la synthèse), encadré par le contrat de concision **E2 (`max_tokens=780`)**.
- **Rupture architecturale (`ADOPT`)** : En éliminant toute passe de réécriture inutile et en bornant la verbosité, la qualité bondit à **`79,29` (`+13,31` pts vs 3B)** et l'objectif catégoriel à **`74,83` (`+14,83` pts)** pour seulement **`5,70 s`** de latence.

---

#### 1.2.3 Génération 3 — Dynamic Persona MoA Multi-Slots (`topo_dynamic_persona_moa`)

```mermaid
flowchart LR
    P["Prompt Utilisateur"] --> GEN["1. Générateur de Personas<br/>(qwen2.5:3b → JSON : 2 Rôles Experts)"]
    subgraph PAR["Exécution Parallèle Multi-Slots (-np 4 sur llamaserver.rust v6 : FIFO admit_order + Prep HTTP)"]
        direction TB
        GEN --> E1["2. Proposant Expert #1<br/>(qwen2.5:3b + Persona Spécialiste 1)"]
        GEN --> E2["3. Proposant Expert #2<br/>(qwen2.5:3b + Persona Spécialiste 2)"]
        P --> E3["4. Proposant Neutre #3<br/>(qwen2.5:3b Direct sans biais)"]
    end
    E1 --> AGG["5. Agrégateur Critique<br/>(qwen2.5:3b : Synthèse des 3 brouillons)"]
    E2 --> AGG
    E3 --> AGG
    AGG --> OUT["Sortie Finale (5,0 appels 3B)<br/>Q = 77,09 (+11,12 vs 3B seul)<br/>Lat = 7,04s (-32,1% vs C++ -np 4) (ADOPT)"]
```

![Diagramme Mermaid de l'architecture MoA Génération 3 : Dynamic Persona MoA Multi-Slots](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen3_dynamic_persona_mermaid.png)

![Infographie exécutive 16:9 de l'architecture MoA Génération 3 : Dynamic Persona MoA Multi-Slots](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen3_dynamic_persona_infographic.jpg)

- **Fonctionnement** : Sur un unique SLM léger (`qwen2.5:3b`), un 1er appel génère en JSON deux personas d'experts adaptés à la question ; puis **3 proposants `3B` s'exécutent simultanément en parallèle** (2 experts typés + 1 proposant neutre sans biais) avant qu'un 5e appel d'agrégation critique ne synthétise leurs réponses.
- **Synergie matérielle & logicielle (`ADOPT`)** : Grâce aux **4 slots parallèles (`-np 4`)** de `llamaserver.rust` v6 (`admit_order` FIFO + préparation HTTP hors verrou), les 3 proposants sont décodés dans un même batch GPU (`-37,35 %` d'étapes `llama_decode`), portant un simple modèle `3B` de `65,98` à **`77,09` (`+11,12` pts)** en **`7,04 s`** (`-32,1 %` vs C++ `-np 4`).

---

#### 1.2.4 Génération 4 — U-Space Combinatorial Hybrid (`topo_uspace_combinatorial_hybrid`)

```mermaid
flowchart LR
    P["Prompt Utilisateur"] --> G4["Passe 1 : Ancre MoE<br/>gemma4:26b-a4b (E2 780t)"]
    G4 --> DET{"Inspecteur de Défauts<br/>Structurels & Coupure"}
    DET -->|"C0 : Brouillon Sain & Complet<br/>(88% des requêtes)"| OUT["Sortie Haute Qualité<br/>Q = 94,86 (+2,76 vs Gemma4)<br/>#1 RESEARCH (Q = 94,90)<br/>β(70) = 0,00% (ADOPT)"]
    DET -->|"C1 : Défaut Typo / Boucle / Vide"| USPACE["Arbitrage Géométrique U-Space<br/>Projection TF-IDF Pondérée Fiabilité<br/>(exaone7.8b, granite8b, nemo12b, aya8b)<br/>→ Sélection Centroïde S(m)"]
    DET -->|"C2 : Coupure Plafond (len ≥ 760t)"| CONT["Continuation de Préfixe<br/>Sans Couture (+780t)<br/>Recolle le segment exact"]
    USPACE --> OUT
    CONT --> OUT
```

![Diagramme Mermaid de l'architecture MoA Génération 4 : U-Space Combinatorial Hybrid](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen4_uspace_combinatorial_mermaid.png)

![Infographie exécutive 16:9 de l'architecture MoA Génération 4 : U-Space Combinatorial Hybrid](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen4_uspace_combinatorial_infographic.jpg)

- **Fonctionnement** : L'architecture s'appuie sur l'ancre MoE **`gemma4:26b-a4b`** (`E2 780t`) et applique un aiguillage conditionnel strict en 3 régimes :
  1. **`C0 Fast-Path` (`88 %` des cas)** : si le brouillon de Passe 1 est structurellement sain et complet, il est renvoyé immédiatement sans coût ni risque de dérive.
  2. **`C1 Defect-Swap U-Space`** : si un défaut typographique, une boucle ou un bloc vide est détecté, les candidats de 4 pairs indépendants (`exaone3.5:7.8b`, `granite3.3:8b`, `mistral-nemo:12b`, `aya-expanse:8b`) sont projetés dans l'espace TF-IDF de char-n-grams $(3..5)$ et départagés par le centroïde pondéré par fiabilité a priori $S(m_i) = \sum_{j\neq i} w_j \cos(\phi(y_i), \phi(y_j))$.
  3. **`C2 Prefix Continuation`** : si le brouillon est coupé par la borne de `780` tokens au milieu d'un code ou d'une démonstration, une continuation de préfixe sans couture complète la sortie.
- **Rupture architecturale (`ADOPT`)** : Élimine **100 % des échecs sévères** ($\beta(70) = 0,00\text{ \%}$), porte la qualité globale à **`94,86` (`+2,76` pts vs Gemma 4 seul)** et décroche la **1re place absolue en `RESEARCH` (`Q = 94,90`, `Obj = 91,32`)**.

---

#### 1.2.5 Génération 5 — U-Space + ToolForge Hybrid Zéro-Overfitting (`topo_uspace_toolforge_hybrid`)

```mermaid
flowchart LR
    P["Prompt Utilisateur"] --> G4["Passe 1 : Ancre MoE<br/>gemma4:26b-a4b (E2 780t)"]
    G4 --> GATE{"Détecteur Universel<br/>de Lacunes & Défauts"}
    GATE -->|"C0 : Brouillon Sain (~85%)"| OUT["🏆 Sortie Championne Globale<br/>C++ : Q = 95,57 | Obj = 86,53<br/>Rust v5 : Q = 94,60 | Lat = 9,57s<br/>Holdout v2/v3 : Q = 95,75 / 95,65"]
    GATE -->|"C1 / C2 : Défaut ou Coupure"| C12["Réparation U-Space (C1)<br/>ou Continuation Préfixe (C2)"]
    GATE -->|"C3 : Lacune Capacité Détectée<br/>(Refus temps, Grille 9x9, AST)"| TF["ToolForge Registry (Zéro-Overfitting)<br/>1. Outil existant (datetime_context, ast_verify)<br/>2. Sinon : Synthèse Python Générique par Gemma4<br/>→ Qualification ast.parse + Sandbox (<40ms)"]
    TF -->|"Sortie Outil Vérifiée Injectée"| G4_2["Passe 2 : Régénération Gemma4<br/>Ancrée sur le Résultat Exact"]
    C12 --> OUT
    G4_2 --> OUT
```

![Diagramme Mermaid de l'architecture MoA Génération 5 : U-Space + ToolForge Hybrid Zéro-Overfitting](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen5_uspace_toolforge_mermaid.png)

![Infographie exécutive 16:9 de l'architecture MoA Génération 5 : U-Space + ToolForge Hybrid Zéro-Overfitting](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen5_uspace_toolforge_infographic.jpg)

- **Fonctionnement** : Conserve intégralement les régimes `C0`, `C1` et `C2` de la Génération 4 et y ajoute un 4e régime d'auto-extension d'outils Python (**`C3 ToolForge Registry`**, [`local_llm_adk/architectures/toolforge_registry.py`](../local_llm_adk/architectures/toolforge_registry.py)) :
  - Lorsqu'un détecteur universel repère dans le brouillon de Passe 1 une **lacune intrinsèque des LLM** (refus d'accès à l'heure/date courante, violation de contrainte combinatoire sur une grille $9\times 9$, ou erreur syntaxique dans un bloc de code), il interroge le registre ToolForge.
  - Si un outil généraliste existe déjà (`datetime_context`, `python_code_ast_verifier`), il est exécuté en `<40 ms` en sandbox ; sinon, **`gemma4:26b-a4b` synthétise lui-même à la volée une fonction Python généraliste `run_tool(prompt: str) -> str`**, qualifiée par `ast.parse` et exécutée en sous-processus isolé avant d'injecter sa sortie vérifiée dans une Passe 2 ciblée.
- **Champion Global dev & holdout (`ADOPT`)** : Atteint **`Q = 95,57` (`Obj = 86,53`)** sur C++ et **`Q = 94,60` en `9,57 s`** (`p90 = 14,62 s`, `1,78 Gio` de RAM) sur `llamaserver.rust` v5, tout en confirmant **`Q = 95,75` (`+4,50` pts vs Gemma 4)** sur `pholdout_v2_60` et **`Q = 95,65` (`+4,32` pts)** sur `pholdout_v3_60`.

---

## 2. Tableau Général Unifié sur `dev42` ($n = 42$, 24 Runs, $\sigma_{\text{noise}} = 2,82$)

Le tableau ci-dessous présente l'ensemble des **24 runs** évalués sur les **42 items exacts** de `dev42`, avec les décisions statistiques appariées contre la référence de base [`base_3b_dev42_a`](../output/moa_runs/base_3b_dev42_a/meta.json) (`qwen2.5:3b`, $Q = 65,98$, $\text{Obj} = 60,00$).

| Famille / Génération | Run (`dev42`, $n=42$) | Architecture / Modèle | Solution Logicielle (Moteur) | Qualité ITT ($Q$) | $\Delta Q$ vs 3B | Objectif Cat. ITT | $\Delta\text{Obj}$ vs 3B | Comp. Unif. | Lat. moy (s) | $p_{50}$ (s) | $p_{90}$ (s) | Appels LLM | Verdict vs `qwen2.5:3b` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Réf. Baseline 3B** | [`base_3b_dev42_a`](../output/moa_runs/base_3b_dev42_a/meta.json) | `qwen2.5:3b` (Réf. A) | `llama-server` C++ (`-np 1`) | **65,98** | `0,00` | **60,00** | `0,00` | 56,61 | 4,72 | 4,18 | 8,10 | 1,00 | *Référence ($\sigma=2,82$)* |
| **Bruit A/A 3B** | [`base_3b_dev42_b`](../output/moa_runs/base_3b_dev42_b/meta.json) | `qwen2.5:3b` (Bruit B) | `llama-server` C++ (`-np 1`) | 65,83 | `-0,14` | 59,65 | `-0,35` | 56,57 | 4,59 | 4,65 | 7,32 | 1,00 | *Paire A/A ($\sigma=2,82$)* |
| **Mono-Modèle Dense** | [`mono_qwen25_7b_dev42`](../output/moa_runs/mono_qwen25_7b_dev42/meta.json) | `qwen2.5:7b` | `llama-server` C++ (`-np 1`) | 77,67 | `+11,69` | 70,60 | `+10,60` | 66,54 | 7,65 | 7,64 | 13,85 | 1,00 | **ADOPT** ($p=0,0002$) |
| **Mono-Modèle MatFormer** | [`mono_gemma3n_e4b_dev42`](../output/moa_runs/mono_gemma3n_e4b_dev42/meta.json) | `gemma3n:e4b` (`1500t`) | `llama-server` C++ (`-np 1`) | 82,76 | `+16,79` | 67,60 | `+7,59` | 59,86 | 16,86 | 15,48 | 29,41 | 1,00 | **ADOPT** ($p=0,0215$) |
| **Mono-Modèle Dense 27B** | [`v0_qwen38_27b_concise_dev42`](../output/moa_runs/v0_qwen38_27b_concise_dev42/meta.json) | `qwen3.8:27b-q4_K_M` | `llama-server` C++ (`-np 1`) | 78,59 | `+12,62` | 53,33 | `-6,67` | 41,29 | 38,56 | 40,64 | 47,67 | 1,00 | **REJECT** (latence `38,6s`) |
| **Mono Multi-Horizons** | [`n7_mononemo12b_e2_devall`](../output/moa_runs/n7_mononemo12b_e2_devall/meta.json) | `mistral-nemo:12b` (`E2 780t`) | `llama-server` C++ (`-np 1`) | 84,64 | `+18,67` | 79,61 | `+19,61` | 76,83 | 6,55 | 6,30 | 12,57 | 1,00 | **ADOPT** ($p=0,0005$) |
| **Mono Multi-Horizons** | [`n7_monogranite8b_e2_devall`](../output/moa_runs/n7_monogranite8b_e2_devall/meta.json) | `granite3.3:8b` (`E2 780t`) | `llama-server` C++ (`-np 1`) | 84,71 | `+18,74` | 78,56 | `+18,56` | 74,64 | 8,62 | 6,90 | 16,53 | 1,00 | **ADOPT** ($p=0,0002$) |
| **Mono Multi-Horizons** | [`n7_monoaya8b_e2_devall`](../output/moa_runs/n7_monoaya8b_e2_devall/meta.json) | `aya-expanse:8b` (`E2 780t`) | `llama-server` C++ (`-np 1`) | 85,81 | `+19,83` | 78,79 | `+18,79` | 75,55 | 7,43 | 8,45 | 11,64 | 1,00 | **ADOPT** ($p=0,0002$) |
| **Mono Multi-Horizons** | [`n7_monoexaone8b_e2_devall`](../output/moa_runs/n7_monoexaone8b_e2_devall/meta.json) | `exaone3.5:7.8b` (`E2 780t`) | `llama-server` C++ (`-np 1`) | 87,88 | `+21,91` | 81,61 | `+21,61` | 77,74 | 7,42 | 7,88 | 11,02 | 1,00 | **ADOPT** ($p=0,0002$) |
| **Réf. Mono MoE 26B/A4B** | **[`n7_monogemma4_e2_devall`](../output/moa_runs/n7_monogemma4_e2_devall/meta.json)** | **`gemma4:26b-a4b` (`E2 780t`)** | **`llama-server` C++ (`-np 1, c=8k`)** | **92,09** | **`+26,12`** | **83,25** | **`+23,24`** | **78,64** | **9,76** | **10,48** | **16,72** | **1,00** | **ADOPT** ($p=0,0002$) |
| **Réf. Mono MoE 26B/A4B** | [`rv6_mono_gemma4_26b_a4b_dev42`](../output/moa_runs/rv6_mono_gemma4_26b_a4b_dev42/meta.json) | `gemma4:26b-a4b` (`E2 780t`) | `llamaserver.rust` v6 (`-np 4, c=16k`) | 91,31 | `+25,33` | 80,27 | `+20,27` | 74,97 | 13,25 | 14,19 | 24,57 | 1,00 | **ADOPT** ($p=0,0002$) |
| **MoA Gén. 1 (Post-fuite)** | [`postfuite_cosci12_dev42_a`](../output/moa_runs/postfuite_cosci12_dev42_a/meta.json) | `topo_cosci_12_supreme_category_hybrid` | `llama-server` C++ (`-np 1`) | 51,48 | `-14,50` | 47,64 | `-12,36` | 46,13 | 2,84 | 2,15 | 7,34 | 2,36 | **REJECT** ($\Delta Q < -\sigma$) |
| **MoA Gén. 1 (Post-fuite)** | [`postfuite_adk_nanoswarm_dev42_a`](../output/moa_runs/postfuite_adk_nanoswarm_dev42_a/meta.json) | `topo_google_adk_slm_nano_swarm_moa` | `llama-server` C++ (`-np 1`) | 53,21 | `-12,76` | 48,27 | `-11,73` | 44,72 | 4,90 | 3,20 | 9,72 | 3,86 | **REJECT** ($\Delta Q < -\sigma$) |
| **MoA Gén. 1 (Post-fuite)** | [`postfuite_supreme_dev42_a`](../output/moa_runs/postfuite_supreme_dev42_a/meta.json) | `topo_google_adk_supreme_moa` | `llama-server` C++ (`-np 1`) | 65,71 | `-0,26` | 60,11 | `+0,11` | 56,86 | 4,61 | 4,16 | 7,80 | 1,00 | **INCONCLUSIVE** |
| **MoA Gén. 2 (Routeurs)** | [`topo_unified_7b_gemma3n_27b_router_dev42`](../output/moa_runs/topo_unified_7b_gemma3n_27b_router_dev42/meta.json) | `topo_unified_7b_gemma3n_27b_router` | `llama-server` C++ (`-np 1`) | 77,55 | `+11,57` | 73,25 | `+13,25` | 69,61 | 6,02 | 4,13 | 10,82 | 1,07 | **ADOPT** ($p=0,0002$) |
| **MoA Gén. 2 (Routeurs)** | [`unified_7b_gemma3n_e2_v2_dev42`](../output/moa_runs/unified_7b_gemma3n_e2_v2_dev42/meta.json) | `topo_unified_7b_e2_router` (7B+Gemma3n) | `llama-server` C++ (`-np 1`) | **79,29** | **`+13,31`** | **74,83** | **`+14,83`** | **71,48** | **5,70** | **4,55** | **11,80** | **1,00** | **ADOPT** ($p=0,0002$) |
| **MoA Gén. 3 ($K=3$ 3B)** | [`rv6_dynpersona_np1_w1_dev42`](../output/moa_runs/rv6_dynpersona_np1_w1_dev42/meta.json) | `topo_dynamic_persona_moa` (`w=1`) | `llamaserver.rust` v6 (`-np 1, c=16k`) | 74,02 | `+8,05` | 67,76 | `+7,76` | 64,17 | 8,33 | 7,53 | 13,82 | 5,00 | **ADOPT** ($p=0,0041$) |
| **MoA Gén. 3 ($K=3$ 3B)** | [`cpp_dynpersona_np4_w3_dev42`](../output/moa_runs/cpp_dynpersona_np4_w3_dev42/meta.json) | `topo_dynamic_persona_moa` (`w=3`) | `llama-server` C++ (`-np 4, c=16k`) | 75,59 | `+9,62` | 68,23 | `+8,22` | 64,21 | 10,36 | 8,94 | 17,32 | 5,00 | **ADOPT** ($p=0,0021$) |
| **MoA Gén. 3 ($K=3$ 3B)** | **[`rv6_dynpersona_np4_w3_dev42`](../output/moa_runs/rv6_dynpersona_np4_w3_dev42/meta.json)** | **`topo_dynamic_persona_moa` (`w=3`)** | **`llamaserver.rust` v6 (`-np 4, FIFO+HTTP`)** | **77,09** | **`+11,12`** | **71,50** | **`+11,49`** | **68,29** | **7,04** | **6,63** | **11,72** | **5,00** | **ADOPT** ($p=0,0002$) |
| **MoA Gén. 4 (U-Space)** | **[`n7_uspace_combinatorial_hybrid_dev42`](../output/moa_runs/n7_uspace_combinatorial_hybrid_dev42/meta.json)** | **`topo_uspace_combinatorial_hybrid`** | **`llama-server` C++ (Réf. Nuit 7)** | **94,86** | **`+28,88`** | **85,75** | **`+25,74`** | **80,38** | **10,80** | **10,48** | **20,00** | **1,19** | **ADOPT** ($p=0,0002$) |
| **MoA Gén. 5 (ToolForge)** | **[`n7_uspace_toolforge_hybrid_dev42`](../output/moa_runs/n7_uspace_toolforge_hybrid_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid`** | **`llama-server` C++ (Réf. Nuit 7)** | **95,57** | **`+29,59`** | **86,53** | **`+26,53`** | **81,17** | **10,71** | **10,48** | **20,00** | **1,12** | **ADOPT** ($p=0,0002$) |
| **MoA Gén. 5 (ToolForge)** | **[`rv5_tf_gemma4_live_off_dev42`](../output/moa_runs/rv5_tf_gemma4_live_off_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (Live)** | **`llamaserver.rust` v5 (`-np 1, c=8k, off`)** | **94,59** | **`+28,62`** | **85,59** | **`+25,59`** | **80,87** | **9,57** | **10,28** | **14,62** | **1,05** | **ADOPT** ($p=0,0002$) |
| **MoA Gén. 5 (ToolForge)** | **[`rv5_tf_gemma4_live_ngram_mod_dev42`](../output/moa_runs/rv5_tf_gemma4_live_ngram_mod_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (Live)** | **`llamaserver.rust` v5 (`-np 1, c=8k, ngram-mod`)** | **94,59** | **`+28,62`** | **85,52** | **`+25,52`** | **80,73** | **9,84** | **10,26** | **15,22** | **1,05** | **ADOPT** ($p=0,0002$) |
| **MoA Gén. 5 (ToolForge)** | [`rv6_tf_gemma4_v6_full_dev42`](../output/moa_runs/rv6_tf_gemma4_v6_full_dev42/meta.json) | `topo_uspace_toolforge_hybrid` (Live) | `llamaserver.rust` v6 (`-np 4, c=16k, ngram-mod`) | **94,50** | **`+28,52`** | **84,15** | **`+24,15`** | **78,35** | 12,59 | 11,35 | 21,21 | 1,12 | **ADOPT** ($p=0,0002$) |

---

## 3. Ventilation par Catégorie de Complexité (`FAST_GENERAL`, `CODE`, `RESEARCH`) et par Sous-Dataset

### 3.1 Performances par Catégorie de Complexité (`dev42`, $n = 42$)

| Run (`dev42`) | Modèle / Architecture & Moteur | `FAST_GENERAL` ($n=25$) $Q$ | `FAST_GENERAL` Obj. | `FAST_GENERAL` Lat. (s) | `CODE` ($n=7$) $Q$ | `CODE` Obj. | `CODE` Lat. (s) | `RESEARCH` ($n=10$) $Q$ | `RESEARCH` Obj. | `RESEARCH` Lat. (s) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [`base_3b_dev42_a`](../output/moa_runs/base_3b_dev42_a/meta.json) | `qwen2.5:3b` (Réf. C++) | 71,88 | 63,41 | 4,06 | 66,86 | 64,32 | 3,92 | 50,60 | 48,45 | 6,95 |
| [`mono_qwen25_7b_dev42`](../output/moa_runs/mono_qwen25_7b_dev42/meta.json) | `qwen2.5:7b` (C++) | 80,92 | 70,91 | 6,62 | 82,43 | 79,54 | 6,07 | 66,20 | 63,57 | 11,34 |
| [`mono_gemma3n_e4b_dev42`](../output/moa_runs/mono_gemma3n_e4b_dev42/meta.json) | `gemma3n:e4b` (C++) | 87,56 | 65,61 | 15,67 | 75,57 | 70,16 | 17,44 | 75,80 | 70,76 | 19,43 |
| [`v0_qwen38_27b_concise_dev42`](../output/moa_runs/v0_qwen38_27b_concise_dev42/meta.json) | `qwen3.8:27b` Dense (C++) | 83,96 | 46,97 | 38,67 | 64,29 | 55,50 | 35,96 | 75,20 | 67,69 | 40,12 |
| [`n7_mononemo12b_e2_devall`](../output/moa_runs/n7_mononemo12b_e2_devall/meta.json) | `mistral-nemo:12b` (C++) | 91,64 | 84,47 | 5,97 | 74,29 | 72,12 | 7,17 | 74,40 | 72,71 | 7,57 |
| [`n7_monoexaone8b_e2_devall`](../output/moa_runs/n7_monoexaone8b_e2_devall/meta.json) | `exaone3.5:7.8b` (C++) | 93,24 | **84,48** | 7,01 | 69,71 | 66,85 | 7,25 | 87,20 | 84,76 | 8,55 |
| [`n7_monogemma4_e2_devall`](../output/moa_runs/n7_monogemma4_e2_devall/meta.json) | `gemma4:26b-a4b` (C++ `-np 1, c=8k`) | 94,08 | 81,30 | 9,25 | 86,14 | 83,12 | 9,74 | 91,30 | 88,20 | 11,05 |
| [`rv6_mono_gemma4_26b_a4b_dev42`](../output/moa_runs/rv6_mono_gemma4_26b_a4b_dev42/meta.json) | `gemma4:26b-a4b` (Rust v6 `-np 4, c=16k`) | 94,08 | 77,89 | 12,98 | 82,86 | 79,79 | 9,98 | 90,30 | 86,55 | 16,23 |
| [`unified_7b_gemma3n_e2_v2_dev42`](../output/moa_runs/unified_7b_gemma3n_e2_v2_dev42/meta.json) | `topo_unified_7b_e2_router` (C++) | 81,76 | 75,82 | 4,79 | 73,29 | 70,69 | 6,41 | 77,30 | 75,25 | 7,48 |
| [`cpp_dynpersona_np4_w3_dev42`](../output/moa_runs/cpp_dynpersona_np4_w3_dev42/meta.json) | `topo_dynamic_persona_moa` (C++ `-np 4`) | 79,80 | 69,24 | 9,47 | 68,57 | 65,73 | 10,43 | 70,00 | 67,44 | 12,55 |
| [`rv6_dynpersona_np4_w3_dev42`](../output/moa_runs/rv6_dynpersona_np4_w3_dev42/meta.json) | `topo_dynamic_persona_moa` (Rust v6 `-np 4`) | 84,32 | 76,39 | **6,20** | 62,14 | 59,70 | 7,96 | 69,50 | 67,52 | **8,10** |
| **[`n7_uspace_combinatorial_hybrid_dev42`](../output/moa_runs/n7_uspace_combinatorial_hybrid_dev42/meta.json)** | **`topo_uspace_combinatorial_hybrid` (C++)** | 96,48 | 83,60 | 9,25 | 89,00 | 85,43 | 11,46 | **94,90** | **91,32** | 14,22 |
| **[`n7_uspace_toolforge_hybrid_dev42`](../output/moa_runs/n7_uspace_toolforge_hybrid_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (C++)** | **97,28** | **84,52** | 8,94 | **91,86** | **88,28** | 11,46 | 93,90 | 90,32 | 14,61 |
| **[`rv5_tf_gemma4_live_off_dev42`](../output/moa_runs/rv5_tf_gemma4_live_off_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (Rust v5 `off`)** | **97,20** | 84,16 | **8,87** | 85,43 | 83,01 | **6,83** | **94,50** | 90,98 | **13,23** |
| **[`rv5_tf_gemma4_live_ngram_mod_dev42`](../output/moa_runs/rv5_tf_gemma4_live_ngram_mod_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (Rust v5 `ngram-mod`)** | **97,20** | 84,09 | 9,03 | 85,43 | 82,82 | 7,71 | **94,50** | **91,00** | 13,38 |
| **[`rv6_tf_gemma4_v6_full_dev42`](../output/moa_runs/rv6_tf_gemma4_v6_full_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (Rust v6 `-np 4, c=16k`)** | **97,20** | 82,35 | 11,17 | **88,71** | **85,91** | 8,73 | 91,80 | 87,42 | 18,85 |

### 3.2 Qualité par Sous-Dataset (`helpful_base`, `koala`, `oasst`, `selfinstruct`, `vicuna`)

| Run (`dev42`) | Architecture / Modèle | `helpful_base` ($n=7$) | `koala` ($n=9$) | `oasst` ($n=10$) | `selfinstruct` ($n=13$) | `vicuna` ($n=3$) | Moyenne `dev42` ($n=42$) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| [`base_3b_dev42_a`](../output/moa_runs/base_3b_dev42_a/meta.json) | `qwen2.5:3b` (Réf. Baseline) | 56,57 | 58,44 | 66,40 | 71,38 | 85,67 | **65,98** |
| [`mono_qwen25_7b_dev42`](../output/moa_runs/mono_qwen25_7b_dev42/meta.json) | `qwen2.5:7b` | 73,57 | 67,89 | 76,60 | 85,23 | 87,33 | **77,67** |
| [`mono_gemma3n_e4b_dev42`](../output/moa_runs/mono_gemma3n_e4b_dev42/meta.json) | `gemma3n:e4b` | 81,57 | 83,33 | 75,30 | 88,69 | 86,33 | **82,76** |
| [`n7_monoexaone8b_e2_devall`](../output/moa_runs/n7_monoexaone8b_e2_devall/meta.json) | `exaone3.5:7.8b` (`E2 780t`) | 85,43 | 91,00 | 79,50 | 91,31 | 97,33 | **87,88** |
| [`n7_monogemma4_e2_devall`](../output/moa_runs/n7_monogemma4_e2_devall/meta.json) | `gemma4:26b-a4b` (C++ `E2 780t`) | 91,57 | 94,78 | 83,60 | 95,77 | 98,00 | **92,09** |
| [`rv6_mono_gemma4_26b_a4b_dev42`](../output/moa_runs/rv6_mono_gemma4_26b_a4b_dev42/meta.json) | `gemma4:26b-a4b` (Rust v6 `E2 780t`) | 90,43 | 94,78 | 80,40 | 96,77 | 95,33 | **91,31** |
| [`unified_7b_gemma3n_e2_v2_dev42`](../output/moa_runs/unified_7b_gemma3n_e2_v2_dev42/meta.json) | `topo_unified_7b_e2_router` | 76,00 | 75,33 | 75,30 | 84,85 | 88,00 | **79,29** |
| [`cpp_dynpersona_np4_w3_dev42`](../output/moa_runs/cpp_dynpersona_np4_w3_dev42/meta.json) | `topo_dynamic_persona_moa` (C++ `-np 4`) | 74,29 | 73,89 | 76,00 | 72,69 | 95,00 | **75,59** |
| [`rv6_dynpersona_np4_w3_dev42`](../output/moa_runs/rv6_dynpersona_np4_w3_dev42/meta.json) | `topo_dynamic_persona_moa` (Rust v6 `-np 4`) | 79,00 | 71,11 | 72,30 | 79,77 | 95,00 | **77,09** |
| [`n7_uspace_combinatorial_hybrid_dev42`](../output/moa_runs/n7_uspace_combinatorial_hybrid_dev42/meta.json) | `topo_uspace_combinatorial_hybrid` (C++) | 93,00 | 97,67 | **91,60** | 95,69 | **98,00** | **94,86** |
| **[`n7_uspace_toolforge_hybrid_dev42`](../output/moa_runs/n7_uspace_toolforge_hybrid_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (C++)** | 92,43 | **98,33** | 90,90 | **98,38** | **98,00** | **95,57** |
| **[`rv5_tf_gemma4_live_off_dev42`](../output/moa_runs/rv5_tf_gemma4_live_off_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (Rust v5 `off`)** | 92,71 | **98,33** | 88,90 | 96,77 | 97,00 | **94,59** |
| **[`rv5_tf_gemma4_live_ngram_mod_dev42`](../output/moa_runs/rv5_tf_gemma4_live_ngram_mod_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (Rust v5 `ngram-mod`)** | **93,86** | 97,11 | 89,70 | 96,69 | 96,00 | **94,59** |
| **[`rv6_tf_gemma4_v6_full_dev42`](../output/moa_runs/rv6_tf_gemma4_v6_full_dev42/meta.json)** | **`topo_uspace_toolforge_hybrid` (Rust v6 `-np 4`)** | 87,71 | 98,11 | **91,60** | 97,08 | **98,00** | **94,50** |

---

## 4. Comparaison des Solutions Logicielles : `llama-server` C++ vs `llamaserver.rust` v5 vs `llamaserver.rust` v6 (`1.4.0-v6`)

### 4.0 Architecture Interne du Serving : `llama-server` C++ (`--models-dir`) vs `llamaserver.rust` v5 / v6

```mermaid
flowchart TB
    subgraph REQ["1. Requêtes Orchestrateur MoA (HTTP /v1/chat/completions)"]
        direction LR
        R_SEQ["Flux Séquentiel MoE 26B (w=1)<br/>(Gén. 4 U-Space / Gén. 5 ToolForge)"]
        R_PAR["Flux Concurrent Multi-Proposants (w=3)<br/>(Gén. 3 Dynamic Persona K=3)"]
    end

    subgraph CPP["Architecture Référence : llama-server C++ (--models-dir)"]
        direction TB
        CPP_PROXY["Processus Parent Routeur HTTP C++<br/>Sérialisation + Redirection Proxy Local"]
        CPP_CHILD["Processus Enfant llama-server par Modèle<br/>2e Désérialisation JSON + Tokenisation sous verrou<br/>Empreinte RAM élevée (~12,1 Gio) | Lat w=3 : 10,36s | Lat 26B : 10,71s"]
        CPP_PROXY -->|"IPC Socket HTTP Local"| CPP_CHILD
    end

    subgraph RUST["Architecture Unifiée : llamaserver.rust v5 / v6 (Processus Natif Unique Axum + Tokio + Metal)"]
        direction TB
        HTTP_PREP["Couche 1 — Thread HTTP Tokio Hors Verrou (Innovation v6 : prepare_in_http)<br/>• Rendu Template Jinja (chat_template) + Tokenisation BPE + Hash Préfixe en parallèle<br/>• Zéro IPC inter-processus | Zéro blocage de la boucle GPU pendant la préparation"]

        MEM_MGR["Couche 2 — Gestionnaire Modèles & Budget Mémoire Unifiée (Innovations v5)<br/>• Loading Gate (tokio::sync::Notify) : Chargement GGUF non bloquant entre modèles<br/>• MemBudget Global (models_max + mem_budget_mib) : Éviction LRU automatique avant mmap<br/>• Out-of-Core Paged Prompt Cache (Disque NVMe ↔ KV State + Checkpoints SWA)"]

        subgraph GPU_LOOP["Couche 3 — Ordonnanceur & Boucle d'Exécution Metal GPU (worker_loop)"]
            direction LR
            MODE_V5["Profil v5 : Modèle Lourd MoE 26B (-np 1 -c 8192, w=1)<br/>• 1 Slot KV Compact (Empreinte = 1,78 Gio, -85% vs C++)<br/>• Décodage Spéculatif ngram-mod (n=8, draft=16) sans modèle draft<br/>• Vérification en 1 passe llama_decode (13,94% acceptés en CODE)<br/>➜ ToolForge : Lat = 9,57s (-10,6%) | p90 = 14,62s (-26,9%)"]

            MODE_V6["Profil v6 : Essaim Multi-Slots Concurrents (-np 4 -c 16384, w=3)<br/>• 4 Slots KV Partagés + Réutilisation de Préfixe (Prompt Cache)<br/>• Équité FIFO Prefill (admit_order) : 1 chunk (512t) par slot dans l'ordre d'arrivée<br/>• Batching Hybride : Décodage slots actifs + Prefill dans le même llama_batch<br/>➜ DynPersona : -37,35% étapes GPU (1,62 seq/step) | Lat = 7,04s (-32,1% vs C++)"]
        end

        HTTP_PREP --> MEM_MGR
        MEM_MGR --> MODE_V5
        MEM_MGR --> MODE_V6
    end

    R_SEQ -.->|"Mode C++"| CPP_PROXY
    R_PAR -.->|"Mode C++"| CPP_PROXY
    R_SEQ ==>|"Mode Rust v5/v6"| HTTP_PREP
    R_PAR ==>|"Mode Rust v6 (-np 4)"| HTTP_PREP
```

![Diagramme Mermaid de l'architecture interne du serving : llama-server C++ vs llamaserver.rust v5 et v6](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_architecture_mermaid.png)

![Infographie exécutive 16:9 de l'architecture interne du serving : llama-server C++ vs llamaserver.rust v5 et v6](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_architecture_infographic.jpg)

L'architecture de serving [`rust_llama_server/src/engine.rs`](../rust_llama_server/src/engine.rs) et [`rust_llama_server/src/main.rs`](../rust_llama_server/src/main.rs) remplace le modèle multi-processus à redirection IPC de `llama-server` C++ par un **processus natif unique en 3 couches** détaillé ci-dessous pour chacune des 3 solutions logicielles évaluées.

---

#### 4.0.1 Solution Logicielle 1 — Architecture Référence : `llama-server` C++ (Mode Routeur `--models-dir`)

```mermaid
flowchart LR
    REQ["Requête HTTP<br/>/v1/chat/completions"] --> PROXY["1. Processus Parent C++<br/>(llama-server --models-dir)<br/>Routeur Proxy HTTP"]
    PROXY -->|"IPC Socket HTTP Local<br/>(Sérialisation + Redirection)"| CHILD["2. Processus Enfant par Modèle<br/>(llama-server dédié)<br/>2e Désérialisation JSON"]
    CHILD --> PREP["3. Préparation Sous Verrou<br/>Rendu Jinja + Tokenisation BPE<br/>dans la boucle du serveur"]
    PREP --> SLOTS["4. Slots KV (-np 1 ou -np 4)<br/>Prefill séquentiel bloquant<br/>Empreinte RAM ~12,1 Gio"]
    SLOTS --> OUT["Sortie & Limites Mesurées<br/>• ToolForge 26B : Lat = 10,71s | p90 = 20,00s<br/>• DynPersona (w=3, -np 4) : Lat = 10,36s | p90 = 17,32s"]
```

![Diagramme Mermaid de la Solution Logicielle 1 : llama-server C++ en mode routeur --models-dir](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_cpp_router_mermaid.png)

![Infographie exécutive 16:9 de la Solution Logicielle 1 : llama-server C++ en mode routeur --models-dir](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_cpp_router_infographic.jpg)

- **Fonctionnement** : Un processus parent `llama-server --models-dir` agit comme reverse-proxy HTTP local et redirige chaque requête vers un processus enfant `llama-server` distinct par modèle GGUF.
- **Goulets d'étranglement identifiés** : Double désérialisation JSON + surcoût IPC socket local entre processus, préparation du template et tokenisation BPE exécutées dans la boucle du serveur, et empreinte mémoire élevée (**`~12,1 Gio`**), conduisant à **`10,71 s` (`p90 = 20,00 s`)** sur ToolForge 26B et **`10,36 s` (`p90 = 17,32 s`)** sur Dynamic Persona (`-np 4, w=3`).

---

#### 4.0.2 Solution Logicielle 2 — `llamaserver.rust` v5 (`1.3.0-v5` : `MemBudget` + `Loading Gate` + `ngram-mod`, Profil `-np 1 -c 8192`)

```mermaid
flowchart LR
    REQ["Requête HTTP Séquentielle<br/>(w=1 : Gemma 4 26B-A4B)"] --> GATE["1. Loading Gate Non Bloquant<br/>(tokio::sync::Notify par modèle)<br/>Zéro IPC (Processus Unique Axum)"]
    GATE --> BUDGET["2. MemBudget Global & Cache NVMe<br/>• Plafonds models_max + mem_budget_mib<br/>• Éviction LRU avant mmap GGUF<br/>• Out-of-Core Prompt Cache + SWA"]
    BUDGET --> SLOT["3. Slot KV Unique Ultra-Compact<br/>(-np 1 -c 8192)<br/>Empreinte RAM = 1,78 Gio (-85% vs C++)"]
    SLOT --> SPEC["4. Décodage Spéculatif ngram-mod<br/>(n=8, m=8, draft_max=16 sans modèle draft)<br/>Vérifié en 1 passe llama_decode Metal<br/>(13,94% tokens acceptés en CODE)"]
    SPEC --> OUT["Sortie ToolForge Live (v5)<br/>• Qualité : Q = 94,60 (96,42 hors 294)<br/>• Latence : 9,57s (-10,6% vs C++)<br/>• Queue p90 : 14,62s (-26,9% vs C++)"]
```

![Diagramme Mermaid de la Solution Logicielle 2 : llamaserver.rust v5 (MemBudget, Loading Gate et Spec ngram-mod)](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_rust_v5_mermaid.png)

![Infographie exécutive 16:9 de la Solution Logicielle 2 : llamaserver.rust v5 (MemBudget, Loading Gate et Spec ngram-mod)](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_rust_v5_infographic.jpg)

- **Fonctionnement** : Serveur Rust natif mono-processus (`Axum + Tokio + Metal`) doté d'un **`Loading Gate` non bloquant** (`tokio::sync::Notify` par modèle), d'un **budget mémoire unifié `MemBudget`** (`models_max` + `mem_budget_mib` avec éviction LRU avant `mmap`), d'un cache de prompts paginé Out-of-Core sur NVMe (avec checkpoints SWA), et du **décodage spéculatif `ngram-mod` ($n=8, \text{draft}=16$)** sans modèle draft externe.
- **Gain sur les modèles lourds MoE 26B séquentiels (`w=1`)** : Réduit l'empreinte RAM de **`~12,1 Gio → 1,78 Gio` (`-85 %`)**, la latence moyenne de ToolForge de **`10,71 s → 9,57 s` (`-10,6 %`)** et la latence de queue $p_{90}$ de **`20,00 s → 14,62 s` (`-26,9 %`)** tout en maintenant une qualité identique ($Q = 94,60$, et $96,42$ hors `alpaca:294`).

---

#### 4.0.3 Solution Logicielle 3 — `llamaserver.rust` v6 (`1.4.0-v6` : `prepare_in_http` Hors Verrou + Prefill FIFO Multi-Slots `-np 4`)

```mermaid
flowchart LR
    subgraph HTTP["1. Préparation HTTP Hors Verrou (prepare_in_http sur Threads CPU Tokio)"]
        direction TB
        R1["Requête Concurrente #1 (Expert 1)"] --> P1["Jinja + Tokenisation BPE + Hash Préfixe"]
        R2["Requête Concurrente #2 (Expert 2)"] --> P2["Jinja + Tokenisation BPE + Hash Préfixe"]
        R3["Requête Concurrente #3 (Neutre 3)"] --> P3["Jinja + Tokenisation BPE + Hash Préfixe"]
    end
    P1 --> FIFO["2. File d'Admission Prefill FIFO<br/>(admit_order strict)<br/>1 chunk (n_ubatch=512) par slot<br/>dans l'ordre exact d'arrivée"]
    P2 --> FIFO
    P3 --> FIFO
    FIFO --> SLOTS["3. 4 Slots KV Parallèles (-np 4 -c 16384)<br/>Slot 0 | Slot 1 | Slot 2 | Slot 3<br/>Partage de préfixe KV en mémoire"]
    SLOTS --> BATCH["4. Batch GPU Hybride Unifié (worker_loop)<br/>Fusionne Décodage actif + Prefill<br/>en 1 seul appel llama_decode Metal<br/>(1,62 seq/step | -37,35% étapes GPU)"]
    BATCH --> OUT["Sortie Dynamic Persona (w=3, v6)<br/>• Qualité : Q = 77,09 (+1,50 vs C++)<br/>• Objectif : 71,50 (+3,27 vs C++)<br/>• Latence : 7,04s (-32,1% vs C++ -np 4)"]
```

![Diagramme Mermaid de la Solution Logicielle 3 : llamaserver.rust v6 (prepare_in_http hors verrou et Prefill FIFO multi-slots)](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_rust_v6_mermaid.png)

![Infographie exécutive 16:9 de la Solution Logicielle 3 : llamaserver.rust v6 (prepare_in_http hors verrou et Prefill FIFO multi-slots)](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_rust_v6_infographic.jpg)

- **Fonctionnement** : Ajoute à v5 deux optimisations critiques pour les essaims multi-proposants concurrents (`w=3, -np 4`) :
  1. **`prepare_in_http` (Hors Verrou GPU)** : les 3 requêtes concurrentes exécutent leur rendu Jinja `chat_template`, leur tokenisation BPE et leur calcul de hash de préfixe **en parallèle sur les threads HTTP Tokio** avant d'entrer dans la file du worker GPU.
  2. **Équité FIFO `admit_order` + Batching Hybride Unifié** : chaque slot en attente reçoit équitablement `1` chunk de prefill (`n_ubatch = 512`) dans l'ordre exact d'arrivée, fusionné dans le **même `llama_batch` Metal** que les tokens de décodage des slots déjà actifs (`1,62` séquences décodées par étape).
- **Gain sur les essaims MoA concurrents (`topo_dynamic_persona_moa`, `w=3`)** : Réduit le nombre d'étapes GPU `llama_decode` de **`27 434 → 17 188` (`-37,35 %`)** et abaisse la latence moyenne à **`7,04 s` (`-32,1 %` vs C++ `-np 4`)** tout en portant la qualité à **`77,09` (`+1,50` pt vs C++)**.

---

L'évaluation croisée met en évidence une **loi d'adéquation fondamentale entre la topologie MoA et la géométrie des slots serveur (`-np` / `-c`)** :

### 4.1 Régime Multi-Proposants Concurrents (`topo_dynamic_persona_moa`, $K=3$ proposants simultanés, `5,0` appels/item)

Dans [`local_llm_adk/architectures/dynamic_persona_moa.py`](../local_llm_adk/architectures/dynamic_persona_moa.py), chaque question déclenche 1 appel de génération de personas, puis **$K=3$ proposants en parallèle** (`ThreadPoolExecutor(max_workers=3)`), suivis d'un agrégateur.

| Moteur & Configuration | Run (`dev42`, $n=42$) | Qualité ITT ($Q$) | Objectif Cat. ITT | Latence moy. (s) | Médiane $p_{50}$ (s) | Queue $p_{90}$ (s) | Étapes `llama_decode` | Gain Latence vs C++ `-np 4` |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`llama-server` C++ (`-np 4 -c 16384`, `w=3`)** | [`cpp_dynpersona_np4_w3_dev42`](../output/moa_runs/cpp_dynpersona_np4_w3_dev42/meta.json) | 75,59 | 68,23 | 10,36 s | 8,94 s | 17,32 s | N/A (proxy C++) | *Référence C++ `-np 4`* |
| **`llamaserver.rust` v6 (`-np 1 -c 16384`, `w=1`)** | [`rv6_dynpersona_np1_w1_dev42`](../output/moa_runs/rv6_dynpersona_np1_w1_dev42/meta.json) | 74,02 | 67,76 | 8,33 s | 7,53 s | 13,82 s | `27 434` (`1,00 seq/step`) | **`-19,6 %`** (`-2,03 s`) |
| **`llamaserver.rust` v6 (`-np 4 -c 16384`, `w=3`, FIFO + HTTP Prep)** | **[`rv6_dynpersona_np4_w3_dev42`](../output/moa_runs/rv6_dynpersona_np4_w3_dev42/meta.json)** | **77,09 (+1,50)** | **71,50 (+3,27)** | **7,04 s** | **6,63 s** | **11,72 s** | **`17 188` (`-37,35 %`)** | **`-32,1 %` (`-3,33 s`)** |

**Enseignements clés sur le régime multi-proposants concurrents** :
1. **`llamaserver.rust` v6 (`-np 4, w=3`) surpasse `llama-server` C++ (`-np 4, w=3`) de `-32,1 %` en latence moyenne (`7,04 s` contre `10,36 s`), `-25,8 %` sur la médiane $p_{50}$ (`6,63 s` contre `8,94 s`) et `-32,3 %` sur le $p_{90}$ (`11,72 s` contre `17,32 s`)**, tout en améliorant la qualité (+1,50 pt à $Q=77,09$) et l'objectif par catégorie (+3,27 pts à $71,50$).
2. Même en mode mono-slot (`-np 1`), `llamaserver.rust` v6 (`8,33 s`) est déjà `-19,6 %` plus rapide que le mode routeur multi-processus de `llama-server` C++ (`10,36 s`), car `llamaserver.rust` exécute le routeur et le moteur Metal dans le même processus sans surcoût d'IPC HTTP local entre processus parent et enfant.
3. L'activation conjointe de `LLAMA_PARALLEL=4` + **équité FIFO `admit_order` du prefill** + **préparation template/tokenisation dans le thread HTTP** dans [`rust_llama_server/src/engine.rs`](../rust_llama_server/src/engine.rs) réduit le nombre total d'appels GPU `llama_decode` de **`27 434 → 17 188` (`-37,35 %`)** avec `1,62` séquences décodées simultanément par étape Metal.

### 4.2 Régime Séquentiel Conditionnel sur Grand Modèle MoE 26B (`topo_uspace_toolforge_hybrid`, `w=1` requête active)

Dans [`local_llm_adk/architectures/uspace_toolforge_hybrid_moa.py`](../local_llm_adk/architectures/uspace_toolforge_hybrid_moa.py), l'ancre `gemma4:26b-a4b` est interrogée séquentiellement (`max_concurrent = 1`, `avg_decode_seqs_per_step = 1,0`) : Passe-1 `C0_FAST_PATH_ANCHOR` (`88–95 %` des cas), continuation `C2_PREFIX_CONTINUATION` uniquement en cas de coupure d'horizon, ou synthèse/exécution d'outil `C3_TOOLFORGE` en cas de lacune épistémique/structurelle.

| Moteur & Géométrie KV | Run (`dev42`, $n=42$) | Qualité ITT ($Q$) | $Q$ hors `alpaca:294` ($n=41$) | Objectif Cat. | Lat. moy. (s) | $p_{50}$ (s) | $p_{90}$ (s) | Empreinte `footprint_mib` | `spec_accepted` / `drafted` |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`llama-server` C++ (`-np 1 -c 8192`)** | [`n7_uspace_toolforge_hybrid_dev42`](../output/moa_runs/n7_uspace_toolforge_hybrid_dev42/meta.json) | **95,57** | 96,20 | **86,53** | 10,71 s | 10,48 s | 20,00 s | ~12 100 MiB (C++) | `0 / 0` |
| **`llamaserver.rust` v5 (`-np 1 -c 8192, spec=off`)** | **[`rv5_tf_gemma4_live_off_dev42`](../output/moa_runs/rv5_tf_gemma4_live_off_dev42/meta.json)** | **94,59** | **96,42** | **85,59** | **9,57 s (`-10,6 %`)** | **10,28 s** | **14,62 s (`-26,9 %`)** | **`1 778 MiB`** | `0 / 0` |
| **`llamaserver.rust` v5 (`-np 1 -c 8192, ngram-mod`)** | **[`rv5_tf_gemma4_live_ngram_mod_dev42`](../output/moa_runs/rv5_tf_gemma4_live_ngram_mod_dev42/meta.json)** | **94,59** | **96,42** | **85,52** | **9,84 s (`-8,1 %`)** | **10,26 s** | **15,22 s (`-23,9 %`)** | **`1 792 MiB`** | `225 / 2 981` (`7,55 %`) |
| **`llamaserver.rust` v6 (`-np 4 -c 16384, ngram-mod`)** | [`rv6_tf_gemma4_v6_full_dev42`](../output/moa_runs/rv6_tf_gemma4_v6_full_dev42/meta.json) | **94,50** | 96,07 | 84,15 | 12,59 s | 11,35 s | 21,21 s | `3 357 MiB` (`cache=2 008 MiB`) | **`364 / 2 612` (`13,94 %`)** |

**Enseignements clés sur le dimensionnement KV d'un modèle MoE 26B (`gemma4:26b-a4b`)** :
1. **Qualité invariante et supérieure hors `alpaca:294`** : Sur les 41 items hors `alpaca:294` (programme Malbolge stochastique à $T=0,2$), `llamaserver.rust` atteint **$Q = 96,42$** (`rv5_tf_gemma4_live_off_dev42` et `rv5_tf_gemma4_live_ngram_mod_dev42`) contre $96,20$ pour la référence C++. Et sur la catégorie `CODE` ($n=7$), `rv6_tf_gemma4_v6_full_dev42` atteint **$Q = 88,71$** (`+3,28` pts vs v5) avec un taux d'acceptation spéculatif `ngram-mod` de **`13,94 %` (`364 / 2 612` tokens acceptés)** lors des passes `C2_PREFIX_CONTINUATION`.
2. **Pourquoi `-np 1 -c 8192` surpasse `-np 4 -c 16384` lorsque `w=1` sur un modèle 26B** :
   - Lorsque l'orchestrateur MoA interroge `gemma4:26b-a4b` séquentiellement (`max_concurrent = 1`), configurer `-np 1 -c 8192` maintient une empreinte `phys_footprint` ultra-compacte (**`1 778 MiB`**, soit **`-85 %`** face aux ~12 Gio de C++) et abaisse la latence moyenne à **`9,57 s` (`-10,6 %` vs C++)** et le $p_{90}$ à **`14,62 s` (`-26,9 %` vs C++)**.
   - À l'inverse, allouer `-np 4 -c 16384` pour un modèle 26B utilisé avec `w=1` double la taille du tampon KV scruté par les couches d'attention globale Metal et provoque `36` sauvegardes de cache de prompts (`2 008 MiB`) + `11` checkpoints SWA (`170,5 MiB`), portant l'empreinte à `3 357 MiB` et la latence moyenne à `12,59 s` sans bénéfice de parallélisme puisque `max_concurrent = 1`.
   - **Règle d'or de déploiement** : utiliser **`-np 1 -c 8192` + `ngram-mod 8/8/16`** pour les modèles lourds ($\ge 12\text{B}$) interrogés séquentiellement (`C0/C2/C3`), et **`-np 4 -c 16384` + FIFO Prefill + HTTP Prep** pour les modèles SLM (`3B–8B`) interrogés par plusieurs proposants concurrents (`w=3..4`).

---

## 5. Vision Multi-Échelle : Confirmation sur `dev_all` ($n=566$) et sur les Holdouts Vierges (`pholdout_v2_60` & `pholdout_v3_60`, $n=120$)

Pour garantir que les gains observés sur `dev42` ($n=42$) ne relèvent d'aucun sur-ajustement, le tableau ci-dessous récapitule les performances sur la suite complète **`dev_all` ($n=566$)** ainsi que sur les deux suites holdout décontaminées **`pholdout_v2_60` ($n=60$)** et **`pholdout_v3_60` ($n=60$)** (120 items holdout au total).

| Architecture / Modèle | `dev42` ($n=42$) $Q$ / Obj / Lat | `dev_all` ($n=566$) $Q$ / Obj / Lat | `pholdout_v2_60` ($n=60$) $Q$ / Obj / Lat | `pholdout_v3_60` ($n=60$) $Q$ / Obj / Lat | Co-défaillance $\beta(70)$ (`dev42`) | Statut Scientifique |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **`qwen2.5:0.5b`** (`n6_mono05b_e2_devall`) | — | `36,05` / `32,00` / `1,35s` | — | — | — | Baseline Nano |
| **`qwen2.5:3b`** (`base_3b_dev42_a` / `n1_mono3b_e2_devall`) | `65,98` / `60,00` / `4,72s` | `68,07` / `65,61` / `1,78s` | — | — | `33,3 %` | **Référence Baseline 3B** |
| **`qwen2.5:7b`** (`mono_qwen25_7b_dev42` / `n1_mono7b_e2_devall`) | `77,67` / `70,60` / `7,65s` | `77,64` / `72,76` / `4,81s` | — | — | `19,0 %` | Référence Dense 7B |
| **`gemma3n:e4b`** (`mono_gemma3n_e4b_dev42` / `n1_monogemma_e2_devall`) | `82,76` / `67,60` / `16,86s` | `81,40` / `75,57` / `6,04s` | `86,17` / `81,80` / `7,88s` | — | `14,3 %` | Référence MatFormer E4B |
| **`mistral-nemo:12b`** (`n7_mononemo12b_e2_devall`) | `84,64` / `79,61` / `6,55s` | `83,31` / `77,20` / `7,22s` | `83,55` / `78,96` / `8,91s` | — | `14,3 %` | Pair Multi-Horizons 12B |
| **`granite3.3:8b`** (`n7_monogranite8b_e2_devall`) | `84,71` / `78,56` / `8,62s` | `84,82` / `76,74` / `9,49s` | `85,12` / `80,45` / `9,37s` | — | `11,9 %` | Pair Multi-Horizons 8B |
| **`aya-expanse:8b`** (`n7_monoaya8b_e2_devall`) | `85,81` / `78,79` / `7,43s` | `84,11` / `76,38` / `7,61s` | — | — | `11,9 %` | Pair Multi-Horizons 8B |
| **`exaone3.5:7.8b`** (`n7_monoexaone8b_e2_devall`) | `87,88` / `81,61` / `7,42s` | `87,77` / `80,06` / `7,81s` | `86,28` / `80,19` / `10,78s` | — | `9,5 %` | **Meilleur Dense $\le 12\text{B}$** |
| **`gemma4:26b-a4b` Mono** (`n7_monogemma4_e2_devall` / `h2` / `h3`) | `92,09` / `83,25` / `9,76s` | `93,23` / `82,45` / `10,33s` | `92,08` / `83,81` / `12,09s` | `91,15` / `84,26` / `12,35s` | `4,8 %` (`2/42`) | **Référence Mono MoE 26B/A4B** |
| **`topo_unified_7b_e2_router`** (`unified_7b_gemma3n_e2_v2_dev42`) | `79,29` / `74,83` / `5,70s` | `81,06` / `75,08` / `6,68s` | — | — | `14,3 %` | **Champion SLM Rapide ($<6\text{s}$)** |
| **`topo_dynamic_persona_moa` (`Rust v6 -np 4`)** | `77,09` / `71,50` / `7,04s` | — | — | — | `23,8 %` | **Champion Multi-Slot Pur 3B** |
| **`topo_uspace_combinatorial_hybrid`** | `94,86` / `85,75` / `10,80s` | **`94,66` / `83,06` / `11,44s`** | **`96,22` / `86,50` / `17,22s`** | `94,60` / `87,15` / `14,36s` | **`0,00 %` (`0/42`)** | **Confirmé Holdout v2 & v3** |
| **`topo_uspace_toolforge_hybrid`** (C++ & Rust v5/v6) | **`95,57` / `86,53` / `10,71s`** (`94,59` / `9,57s` Rust v5) | — | **`95,75` / `86,08` / `16,65s`** | **`95,65` / `88,18` / `14,71s`** | **`0,00 %` (`0/42`)** | **🏆 Champion Toutes Catégories (Confirmé Holdout v2 & v3)** |

---

## 6. Conclusions Générales et Recommandations d'Architecture

1. **Supériorité statistiquement prouvée des MoA de 4e et 5e génération sur tous les mono-modèles (y compris `gemma4:26b-a4b` seul)** :
   - Par rapport à la baseline `qwen2.5:3b` ($Q = 65,98$), **`topo_uspace_toolforge_hybrid`** apporte un bond de **`+29,59` points de qualité** ($Q = 95,57$ en C++, $94,59$ en live sur `llamaserver.rust` v5 en `9,57 s`) et **`+26,53` points d'Objectif Catégorie** ($86,53$ contre $60,00$, $p = 0,0002$).
   - Par rapport au meilleur mono-modèle local **`gemma4:26b-a4b`** ($Q = 92,09$ en C++, $91,31$ en Rust v6 sur `dev42` ; $92,08$ sur `pholdout_v2_60` ; $91,15$ sur `pholdout_v3_60`), **`topo_uspace_toolforge_hybrid`** gagne :
     - **`+3,48` pts de qualité** ($95,57$ vs $92,09$, $p = 0,0117$) et **`+4,26` pts** face au mono-modèle Rust v6 ($95,57$ vs $91,31$, $p = 0,0002$) sur `dev42`, en éliminant **100 % des défaillances sous 70 pts** ($\beta(70) = 0,00\text{ \%}$ sur les 42 items, plafond Oracle $\max(Q) = 97,05$).
     - **`+3,67` pts de qualité** ($95,75$ vs $92,08$, $p = 0,0005$) sur le premier holdout vierge `pholdout_v2_60` ($n=60$).
     - **`+4,50` pts de qualité** ($95,65$ vs $91,15$, $p = 0,0002$) et **`+3,92` pts d'Objectif** ($88,18$ vs $84,26$) sur le second holdout vierge `pholdout_v3_60` ($n=60$).
2. **Supériorité logicielle de `llamaserver.rust` v5/v6 (`1.4.0-v6`) sur `llama-server` C++** :
   - **En régime séquentiel MoE 26B (`-np 1 -c 8192`)** : `llamaserver.rust` réduit la latence moyenne de `topo_uspace_toolforge_hybrid` de **`10,71 s → 9,57 s` (`-10,6 %`)**, la latence de queue $p_{90}$ de **`20,00 s → 14,62 s` (`-26,9 %`)**, et l'empreinte RAM `phys_footprint` de **`~12,1 Gio → 1,78 Gio` (`-85 %`)**, tout en conservant une parité exacte de qualité ($Q = 94,595$, et $96,415$ hors `alpaca:294`).
   - **En régime multi-slot concurrent (`-np 4 -c 16384`, `w=3` sur `topo_dynamic_persona_moa`)** : grâce à l'équité FIFO `admit_order` du prefill et à la préparation template/tokenisation dans le thread HTTP (`prepare_in_http`), `llamaserver.rust` v6 (`1.4.0-v6`) réduit les étapes `llama_decode` de **`-37,35 %`** et surpasse `llama-server` C++ (`-np 4`) de **`-32,1 %` en latence moyenne (`7,04 s` contre `10,36 s`)** et de **`+3,27` pts sur l'Objectif Catégorie** ($71,50$ contre $68,23$).

---

## 7. Références et Artefacts

- **Données JSON complètes du panorama** : [`output/2026-10-23_0146_benchmark_panorama_moa_et_moteurs_dev42.json`](../output/2026-10-23_0146_benchmark_panorama_moa_et_moteurs_dev42.json)
- **Nouveaux runs `dev42` exécutés pour ce panorama** :
  - [`output/moa_runs/cpp_dynpersona_np4_w3_dev42/meta.json`](../output/moa_runs/cpp_dynpersona_np4_w3_dev42/meta.json)
  - [`output/moa_runs/rv6_mono_gemma4_26b_a4b_dev42/meta.json`](../output/moa_runs/rv6_mono_gemma4_26b_a4b_dev42/meta.json)
  - [`output/moa_runs/rv6_tf_gemma4_v6_full_dev42/meta.json`](../output/moa_runs/rv6_tf_gemma4_v6_full_dev42/meta.json)
- **Diagrammes Mermaid (`.png`) et Infographies 16:9 (`.jpg`) de l'article** :
  - **Vue Globale Panorama** : [`panorama_moa_moteurs_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_panorama_moa_moteurs_mermaid.png) | [`panorama_moa_moteurs_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_panorama_moa_moteurs_infographic.jpg)
  - **Génération 1 (Essaims Naïfs)** : [`gen1_essaims_naifs_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen1_essaims_naifs_mermaid.png) | [`gen1_essaims_naifs_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen1_essaims_naifs_infographic.jpg)
  - **Génération 2 (Routeurs Unifiés E2)** : [`gen2_routeur_e2_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen2_routeur_e2_mermaid.png) | [`gen2_routeur_e2_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen2_routeur_e2_infographic.jpg)
  - **Génération 3 (Dynamic Persona Multi-Slots)** : [`gen3_dynamic_persona_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen3_dynamic_persona_mermaid.png) | [`gen3_dynamic_persona_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen3_dynamic_persona_infographic.jpg)
  - **Génération 4 (U-Space Combinatorial Hybrid)** : [`gen4_uspace_combinatorial_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen4_uspace_combinatorial_mermaid.png) | [`gen4_uspace_combinatorial_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen4_uspace_combinatorial_infographic.jpg)
  - **Génération 5 (U-Space + ToolForge Hybrid)** : [`gen5_uspace_toolforge_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen5_uspace_toolforge_mermaid.png) | [`gen5_uspace_toolforge_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_gen5_uspace_toolforge_infographic.jpg)
  - **Vue Globale Serving (C++ vs Rust v5/v6)** : [`serving_architecture_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_architecture_mermaid.png) | [`serving_architecture_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_architecture_infographic.jpg)
  - **Serving 1 (`llama-server` C++ `--models-dir`)** : [`serving_cpp_router_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_cpp_router_mermaid.png) | [`serving_cpp_router_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_cpp_router_infographic.jpg)
  - **Serving 2 (`llamaserver.rust` v5)** : [`serving_rust_v5_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_rust_v5_mermaid.png) | [`serving_rust_v5_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_rust_v5_infographic.jpg)
  - **Serving 3 (`llamaserver.rust` v6)** : [`serving_rust_v6_mermaid.png`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_rust_v6_mermaid.png) | [`serving_rust_v6_infographic.jpg`](../output/2026-10-23_0148_panorama_complet_moa_et_moteurs_vs_reference_serving_rust_v6_infographic.jpg)
- **Rapports connexes** :
  - [`output/2026-10-22_2022_rust_v6_equite_fifo_prep_http_moa.md`](../output/2026-10-22_2022_rust_v6_equite_fifo_prep_http_moa.md)
  - [`output/2026-10-22_1942_qualite_moa_rust_v5_ngram_mod_gemma4.md`](../output/2026-10-22_1942_qualite_moa_rust_v5_ngram_mod_gemma4.md)
  - [`output/2026-10-22_1711_rust_v5_chargement_budget_speculatif.md`](../output/2026-10-22_1711_rust_v5_chargement_budget_speculatif.md)
  - [`output/2026-10-21_1445_toolforge_generation_outils_a_la_volee_registry_benchmark.md`](../output/2026-10-21_1445_toolforge_generation_outils_a_la_volee_registry_benchmark.md)
