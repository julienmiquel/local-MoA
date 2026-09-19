# 🏆 Livrable `v1` (v1.2.0) — Google ADK Supreme Category Champion Hybrid MoA (A2A + MCP + ADK Web + Workspace FS)

Ce répertoire (`_version/v1`) contient la **version intégrable, autonome et autosuffisante** de l'architecture **Google ADK Supreme Category Champion Hybrid MoA** (Score d'audit global : **97.39 / 100**, Rang #1/18).

Il expose nativement **trois standards d'interopérabilité** + la persistance locale sandboxed :
1. **Protocole A2A (Agent-to-Agent)** : `GET /.well-known/agent.json` + JSON-RPC 2.0 (`message/send`, `tasks/send`, `tasks/get`, `tasks/cancel`) avec support des 4 niveaux de réflexion et sélection d'architecture.
2. **Protocole MCP (Model Context Protocol)** : Serveur dual-transport **Stdio** (`--mcp-stdio`) et **Streamable HTTP JSON-RPC 2.0** (`--mcp-http` sur `/mcp`) exposant 11 outils (`ask_moa_supreme`, `classify_intent_zero_regex`, `scientific_orbital_calculator`, `google_search_grounding`, `get_epistemic_jtms_status`, `execute_top3_architecture`, `adk_sandbox_code_calculator`, `get_score_matrix_top_architectures`, `workspace_read_file`, `workspace_write_file`, `workspace_list_files`), 2 ressources et 2 prompts.
3. **Google ADK Web (`adk web`)** : Découverte native de `moa_engine.root_agent` (`GoogleAdkSupremeMoARootAgent` et ses 11 sous-agents `LlmAgent` spécialisés dont `google_adk_workspace_fs_agent`).
4. **Outil Workspace File System (`workspace_fs`)** : Manipulation sécurisée de fichiers (lecture, écriture, append, listing) strictement bornée au répertoire de travail `work/` avec protection anti-traversal.

---

## 📦 Structure Stricte du Livrable `v1`

```text
_version/v1/
├── run_moa_a2a.sh                        # Point d'entrée Bash unifié (--serve, --ask, --card, --mcp-stdio, --mcp-http, --adk-web, --stop)
├── run_mcp.sh                            # Lanceur dédié au serveur MCP (--stdio ou --http --port 8005)
├── run_adk_web.sh                        # Lanceur dédié à l'interface officielle Google `adk web` (--port 8020)
├── benchmark_808_reflections.py          # Benchmark complet 808 prompts & comparaison 4 niveaux de réflexion
├── test_v1_protocols.py                  # Suite de tests automatisés (ADK Web + MCP + A2A + Question ISS non coupée)
├── requirements.txt                      # Dépendances Python minimales
├── README.md                             # Documentation d'intégration
├── config/
│   └── topo_google_adk_supreme_moa.json  # Topologie certifiée des 6 spécialistes ADK (max_tokens: 2048)
└── moa_engine/
    ├── __init__.py                       # Expose `root_agent` pour `adk web`
    ├── agent.py                          # Définition de `GoogleAdkSupremeMoARootAgent` (BaseAgent ADK + 11 sous-agents)
    ├── llama_server.py                   # Gestionnaire natif C++ llama-server (Metal MPS, -c 16384 -np 4)
    ├── blackboard.py                     # Epistemic Blackboard & JTMS (Justification-Based Truth Maintenance System)
    ├── engine.py                         # Routeur hybride Zero-Regex + Calculateur Scientifique NASA/NIST + Garde Anti-Troncature
    ├── top3_architectures.py             # Intégration Top-3 Architectures Score Matrix (>90) + Moteur Réflexion 4 Niveaux
    ├── workspace_tool.py                 # Outils ADK/MCP Workspace File Manager (read, write, list) anti-traversal
    ├── a2a_server.py                     # Serveur & Client A2A (JSON-RPC 2.0 + /.well-known/agent.json)
    └── mcp_server.py                     # Serveur MCP Dual-Transport (Stdio JSON-RPC + HTTP JSON-RPC 2.0 sur /mcp)
```

---

## 🚀 Utilisation en Ligne de Commande (Bash)

### 1. Protocole A2A (Agent-to-Agent), Sélection d'Architecture (`--arch`) & Niveau de Réflexion (`--reflection`)
```bash
# Démarrer le serveur A2A sur le port 8000 (avec niveau de réflexion par défaut configurable)
./run_moa_a2a.sh --serve --port 8000 --reflection LOW

# Poser une question avec le niveau de réflexion souhaité (NONE, LOW, MEDIUM, HIGH)
./run_moa_a2a.sh --reflection NONE --ask "Explique le théorème CAP dans les systèmes distribués."
./run_moa_a2a.sh --reflection LOW --ask "Combien de temps met l'ISS à faire le tour de la Terre..."
./run_moa_a2a.sh --arch cosci_02 --reflection MEDIUM --ask "Vérifie formellement cette propriété..."
```

#### 🧠 Niveaux de Réflexion Configurables (`--reflection` / `MOA_REFLECTION_LEVEL` / UI `#reflectionSelect`)
- **`NONE` (1 passe — défaut)** : Exécution standard mono-passe identique au comportement initial (1 passe MoA + Sandbox ADK + Grounding).
- **`LOW` (2 passes)** : Exécute une **seconde passe ADK (`adk_reflection_low_verifier` sur `qwen2.5:3b`)** qui prend la **question initiale**, les **preuves certifiées** et la **réponse de 1re passe** pour vérifier point par point chacune des affirmations (`✅ Affirmation vérifiée` / `🔧 Affirmation corrigée`).
- **`MEDIUM` (3 passes)** : Passe 1 (MoA) ➔ Passe 2 Critique contradictoire NLI (`deepseek-r1:1.5b`) ➔ Passe 3 Consolidation certifiée (`qwen2.5:3b`).
- **`HIGH` (4 passes)** : Passe 1 (MoA) ➔ Passe 2 Swarm parallèle ADK (`deepseek-r1:1.5b` + `smollm2:1.7b`) ➔ Passe 3 Sonde d'invariant Sandbox AST ➔ Passe 4 Verdict souverain (`gemma3n:latest`).

### 2. Serveur MCP (Model Context Protocol)
```bash
# Mode Stdio (pour Claude Desktop, Cursor, MCP Inspector ou Multi-MCP UI)
./run_mcp.sh --stdio

# Mode Streamable HTTP JSON-RPC 2.0 (par défaut sur http://127.0.0.1:8005/mcp)
./run_mcp.sh --http --port 8005
```

### 3. Interface Officielle Google `adk web`
```bash
# Démarre llama-server puis lance `adk web` sur http://127.0.0.1:8020
./run_adk_web.sh --port 8020
```

### 4. Interfaces Graphiques Web Dédiées
- **Multi-MCP Explorer Studio UI** (`../mcp_ui/run_mcp_ui.sh --port 8091`) : Permet d'interroger une liste de serveurs MCP (HTTP ou Stdio), d'inspecter leurs outils (`tools/list`), ressources (`resources/list`) et d'exécuter `tools/call` avec génération dynamique de formulaires.
- **A2A Protocol Explorer Studio UI** (`../a2a_ui/run_ui.sh --port 8090`) : Permet d'interroger n'importe quel agent compatible A2A (`/.well-known/agent.json`, `message/send`).

### 5. Exécution des Tests Certifiés (MCP + A2A + ADK Web + Question ISS)
```bash
../../.venv/bin/python test_v1_protocols.py
```
