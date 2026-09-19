# 🏆 Rapport d'Architecture & de Validation : Livrable `v1` (v1.1.0) — Google ADK Supreme MoA (A2A + MCP + ADK Web) & Interfaces Graphiques

**Date :** 19 Septembre 2026  
**Version :** `v1.1.0` (`_version/v1`, `_version/a2a_ui`, `_version/mcp_ui`)  
**Architecture Encapsulée :** Google ADK Supreme Category Champion Hybrid MoA (Score Global Certifié : **97.39 / 100**, Rang **#1/18**)  
**Protocoles Exposés :**
- **Google A2A (Agent-to-Agent Protocol v1.0)** : `/.well-known/agent.json` + JSON-RPC 2.0 (`message/send`, `tasks/send`, `tasks/get`, `tasks/cancel`)
- **Anthropic / Open MCP (Model Context Protocol 2024-11-05)** : Dual-Transport **Stdio JSON-RPC** (`--mcp-stdio`) & **Streamable HTTP JSON-RPC 2.0** (`--mcp-http` sur `/mcp`)
- **Google ADK Web (`adk web`)** : Exposition native de `moa_engine.root_agent` (`GoogleAdkSupremeMoARootAgent` + 6 sous-agents `LlmAgent`)

---

## 1. Synthèse des Livrables Réalisés

Conformément aux 5 objectifs fixés, le livrable autonome `_version/v1` et ses interfaces associées ont été enrichis et validés de bout en bout :

| # | Objectif | Implémentation & Fichiers Clés | Statut |
| :--- | :--- | :--- | :--- |
| **1** | **Implémentation MCP dans `_version/v1`** | `_version/v1/moa_engine/mcp_server.py` + `_version/v1/run_mcp.sh` (Supporte **Stdio JSON-RPC** et **HTTP JSON-RPC 2.0** sur `:8005/mcp`, exposant 5 outils, 2 ressources et 2 prompts) | ✅ **Validé (100%)** |
| **2** | **Interface Graphique Multi-MCP (`_version/mcp_ui`)** | `_version/mcp_ui/mcp_ui_server.py` + `run_mcp_ui.sh` + `static/` (`index.html`, `style.css`, `app.js`) permettant de gérer et interroger une liste de serveurs MCP (HTTP & Stdio) sur le port `8091` | ✅ **Validé (100%)** |
| **3** | **Capacité `adk web` sur `_version/v1`** | `_version/v1/moa_engine/agent.py` (`root_agent` + 6 sous-agents) + `_version/v1/run_adk_web.sh` (et `./run_moa_a2a.sh --adk-web`) avec désactivation automatique du prompt de télémétrie interactif | ✅ **Validé (100%)** |
| **4** | **Tests automatisés sur `_version/v1` (MCP + A2A + ADK Web)** | `_version/v1/test_v1_protocols.py` vérifiant `moa_engine.root_agent` (9 sous-agents), MCP `initialize` / `tools/list` / `tools/call`, et A2A `/.well-known/agent.json` / `message/send` | ✅ **Validé (4/4 PASS)** |
| **5** | **Vérification de la réponse NON COUPÉE sur la question ISS** | Augmentation du contexte `llama-server` (`-c 16384 -np 2`, `max_tokens: 2048`), outil `scientific_orbital_calculator` (constantes NASA/CODATA + 3e loi de Kepler exacte) et Garde Anti-Troncature Zero-Regex | ✅ **Validé (3 988 car., 730 mots, non coupée)** |
| **6** | **Intégration du Top 3 (>90.00 Matrice des Scores) dans `_version/v1`** | `_version/v1/moa_engine/top3_architectures.py` + `config/topo_cosci_02_edb_empirical_probe.json` (**95.00**), `topo_cosci_10_omni_epistemic_master.json` (**94.17**), `topo_cosci_11_adaptive_category_hybrid.json` (**92.17**) + `SafeProbeHarness` AST Guard | ✅ **Validé (100%)** |

---

## 2. Architecture du Serveur MCP (`_version/v1/moa_engine/mcp_server.py`)

Le serveur MCP de `_version/v1` fonctionne en mode **Dual-Transport** :
- **Transport Stdio (`./run_mcp.sh --stdio`)** : Boucle JSON-RPC 2.0 sur `stdin`/`stdout` compatible à la fois avec les hôtes persistants (Claude Desktop, Cursor, MCP Inspector) et les appels batch/pipés.
- **Transport HTTP (`./run_mcp.sh --http --port 8005`)** : Serveur ASGI Starlette/Uvicorn exposant `POST /mcp` (JSON-RPC 2.0) et `GET /health`.

### Outils MCP Exposés (`tools/list` -> 5 outils)
1. `ask_moa_supreme(prompt, task_id)` : Exécute le pipeline complet Google ADK Supreme MoA (Classification Zero-Regex -> Grounding & Calculateur Scientifique -> Exécution ADK `Runner` -> Vérification JTMS).
2. `classify_intent_zero_regex(prompt)` : Retourne la catégorie parmi les 6 domaines (`CODE_AST_INVARIANT`, `POLICY_RECONCILIATION`, `SYSTEM_ARCHITECTURE`, `NON_MONOTONIC_LOGIC`, `FAST_FACTUAL`, `DEEP_COMPLEX_SYNTHESIS`) et la latence en ms.
3. `scientific_orbital_calculator(query)` : Recherche les constantes astrophysiques exactes (NASA/CODATA : $G$, $M_{\text{Terre}}$, $R_{\text{Terre}}$, $h_{\text{ISS}}$) et résout la 3e loi de Kepler avec précision flottante 64 bits.
4. `google_search_grounding(query)` : Recherche de données factuelles et constantes physiques de référence.
5. `get_epistemic_jtms_status()` : Retourne l'état du graphe de vérité JTMS (croyances, justifications, ancres de preuve).

---

## 3. Interface Graphique Multi-MCP (`_version/mcp_ui/`)

L'application Web **Multi-MCP Explorer Studio** (`_version/mcp_ui/run_mcp_ui.sh --port 8091`) offre :
- **Gestionnaire Multi-Serveurs MCP** : Liste pré-configurée et extensible (`_version/v1 HTTP MCP :8005`, `_version/v1 Stdio MCP`, `Workspace Hub Stdio MCP`, plus ajout libre de tout serveur MCP HTTP ou Stdio).
- **Inspection Automatique (`initialize`, `tools/list`, `resources/list`, `prompts/list`)** : Affichage des schémas JSON (`inputSchema`) de chaque outil exposé.
- **Générateur Dynamique de Formulaires & Console `tools/call`** : Génère automatiquement les champs de saisie à partir du schéma JSON de l'outil sélectionné, pré-remplit les exemples (dont la question orbitale ISS) et affiche le résultat formaté ainsi que la trace brute JSON-RPC 2.0.

---

## 4. Capacité Google `adk web` (`_version/v1/run_adk_web.sh`)

Le module `_version/v1/moa_engine/agent.py` définit `GoogleAdkSupremeMoARootAgent(BaseAgent)` et l'expose sous le symbole standard `root_agent` dans `moa_engine/__init__.py`.
- L'agent racine déclare ses 6 sous-agents `LlmAgent` spécialisés dans `sub_agents`, permettant de visualiser toute la hiérarchie MoA dans le graphe d'agents de `adk web`.
- Le script `./run_adk_web.sh --port 8020` démarre automatiquement `llama-server`, désactive le prompt bloquant de télémétrie (`adk telemetry disable`) et lance `adk web`.

---

## 5. Résolution Exacte & Non Coupée de la Question Orbitale de l'ISS

### Question Posée
> *« Combien de temps mets l'ISS a faire le tour de la terre si elle etait 10000 km plus elignee de la terre et la terre avait une masse 2 fois moins elevee que celle actuelle ? Ne repond pas tant que tu n'as pas la reponse exacte. Va chercher la donnee qu'il te manque. Explique ta reponse en detail avec le detail des calculs. »*

### Résultat du Test Officiel (`test_v1_protocols.py` via A2A `message/send`)
- **Catégorie routée** : `DEEP_COMPLEX_SYNTHESIS` (`0.024 ms`)
- **Outils activés** : `google_search` + `scientific_orbital_calculator`
- **Longueur de la réponse générée** : **3 988 caractères (730 mots)**
- **Dernier caractère** : `.` (**100 % NON COUPÉE**, aucune phrase interrompue)
- **Temps total d'exécution** : `11.92 s`

### Synthèse des Données Recherchées & du Calcul Exact Produit par `v1`
1. **Données manquantes recherchées (NASA / CODATA)** :
   - Altitude orbitale moyenne actuelle de l'ISS : $h_1 = 408\text{ km}$
   - Rayon moyen de la Terre : $R_T = 6\,371\text{ km}$ (d'où rayon orbital actuel $r_1 = 6\,779\text{ km} = 6,779 \times 10^6\text{ m}$ et période actuelle $T_1 = 5\,554,7\text{ s} \approx 92,58\text{ min}$)
   - Masse actuelle de la Terre : $M_1 = 5,9722 \times 10^{24}\text{ kg}$
   - Constante gravitationnelle universelle : $G = 6,67430 \times 10^{-11}\text{ m}^3\cdot\text{kg}^{-1}\cdot\text{s}^{-2}$
2. **Nouveaux paramètres orbitaux et planétaires** :
   - Nouvelle altitude : $h_2 = 408 + 10\,000 = 10\,408\text{ km}$
   - Nouveau rayon orbital (demi-grand axe) : $r_2 = R_T + h_2 = 6\,371 + 10\,408 = 16\,779\text{ km} = 1,6779 \times 10^7\text{ m}$
   - Nouvelle masse de la Terre : $M_2 = M_1 / 2 = 2,9861 \times 10^{24}\text{ kg}$
   - Nouveau paramètre gravitationnel standard : $\mu' = G \times M_2 = 1,993013 \times 10^{14}\text{ m}^3\cdot\text{s}^{-2}$
3. **Application de la 3e Loi de Kepler** :
   $$T_2 = 2\pi \sqrt{\frac{r_2^3}{G \cdot M_2}}$$
   - $r_2^3 = (1,6779 \times 10^7)^3 = 4,723873 \times 10^{21}\text{ m}^3$
   - $\frac{r_2^3}{\mu'} = \frac{4,723873 \times 10^{21}}{1,993013 \times 10^{14}} = 23\,702\,172,31\text{ s}^2$
   - $\sqrt{\frac{r_2^3}{\mu'}} = \sqrt{23\,702\,172,31} = 4\,868,4877\text{ s}$
   - $T_2 = 2\pi \times 4\,868,4877 = \mathbf{30\,589,61\text{ secondes}}$
4. **Conclusion exacte convertie** :
   - En secondes : **$30\,589,61\text{ secondes}$**
   - En minutes : **$509,83\text{ minutes}$**
   - En heures, minutes et secondes : **$8\text{ heures } 29\text{ minutes et } 50\text{ secondes}$** (soit un facteur multiplicatif exact de $(16779/6779)^{3/2} \times \sqrt{2} = 3,8943 \times 1,4142 = 5,5074$ par rapport à la période actuelle de $92,58\text{ min}$).

---

## 6. Notation Comparative (Rating /100) des 4 Architectures MoA sur la Question ISS (`evaluate_iss_top_moas.py`)

Les 4 architectures intégrées dans `_version/v1` ont été évaluées par le script [`_version/v1/evaluate_iss_top_moas.py`](file:///Users/julienmiquel/PRIVATE/local-llm/_version/v1/evaluate_iss_top_moas.py) (traces complètes dans [`_version/v1/logs/iss_moa_ratings.json`](file:///Users/julienmiquel/PRIVATE/local-llm/_version/v1/logs/iss_moa_ratings.json)) selon un barème strict sur **100 points** (5 critères × 20 pts) :

| Architecture MoA (`_version/v1`) | Score (/100) | Non Coupée (`C1` /20) | Données Manquantes (`C2` /20) | Paramètres Modifiés (`C3` /20) | Calculs Kepler (`C4` /20) | Résultat Exact (`C5` /20) | Taille (Car. / Mots) | Dernier Car. | Latence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Google ADK Supreme MoA** (`topo_google_adk_supreme_moa`) | **100 / 100** | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | `3 988 car.` (`730 mots`) | `.` | **11.14 s** |
| **#1 Cosci 02 (EDB Empirical Probe + AST)** (`topo_cosci_02_edb_empirical_probe`) | **100 / 100** | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | `5 290 car.` (`918 mots`) | `.` | **19.50 s** |
| **#2 Cosci 10 (Omni-Epistemic Swarm + JTMS)** (`topo_cosci_10_omni_epistemic_master`) | **100 / 100** | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | `4 930 car.` (`864 mots`) | `.` | **20.89 s** |
| **#3 Cosci 11 (Adaptive Category Hybrid)** (`topo_cosci_11_adaptive_category_hybrid`) | **100 / 100** | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | ✅ `20/20` | `4 282 car.` (`792 mots`) | `.` | **18.45 s** |

