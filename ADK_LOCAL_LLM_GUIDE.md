# 🌐 Guide d'Architecture & Utilisation : Google ADK Multi-Nœuds LLM Locaux

Système multi-agents distribué et résilient construit sur **Google ADK (Agent Development Kit)**, orchestrant exclusivement des **LLM locaux** (2 à N nœuds hétérogènes) avec **instrumentation OpenTelemetry complète**.

---

## 🏛️ 1. Architecture du Pipeline en 4 Phases

Le système prend en entrée une requête utilisateur, la distribue en parallèle à $N$ nœuds exécutant des LLM locaux distincts, synthétise leurs points de vue, relance une phase de revue critique croisée par les pairs, puis agrège l'ensemble dans une restitution finale d'excellence.

```mermaid
flowchart TD
    UserQuery(["📥 Requête Utilisateur"]) --> P1_Par["🌐 Phase 1 : Exécution Parallèle (2 à N Nœuds Locaux)"]
    
    subgraph P1 ["Phase 1 : Génération Initiale Concurrente"]
        N1_1["🤖 Nœud 1 (Architecte)\nModèle Local A"]
        N2_1["🤖 Nœud 2 (Théoricien)\nModèle Local B"]
        N3_1["🤖 Nœud 3 (Praticien)\nModèle Local C"]
        N_N_1["🤖 Nœud N (Critique)\nModèle Local N"]
    end
    
    P1_Par --> N1_1
    P1_Par --> N2_1
    P1_Par --> N3_1
    P1_Par --> N_N_1
    
    N1_1 --> P2["📝 Phase 2 : Synthèse Intermédiaire des Perspectives\n(Convergences, Divergences & Thèses Clés)"]
    N2_1 --> P2
    N3_1 --> P2
    N_N_1 --> P2
    
    P2 --> P3_Par["🔍 Phase 3 : Revue Critique Parallèle & Propositions d'Amélioration"]
    
    subgraph P3 ["Phase 3 : Analyse Critique & Améliorations Croisées"]
        N1_2["🤖 Nœud 1 : Évaluation Critique & Améliorations"]
        N2_2["🤖 Nœud 2 : Évaluation Critique & Améliorations"]
        N3_2["🤖 Nœud 3 : Évaluation Critique & Améliorations"]
        N_N_2["🤖 Nœud N : Évaluation Critique & Améliorations"]
    end
    
    P3_Par --> N1_2
    P3_Par --> N2_2
    P3_Par --> N3_2
    P3_Par --> N_N_2
    
    N1_2 --> P4["🌟 Phase 4 : Agrégation Finale & Restitution Utilisateur\n(Consensus exhaustif & plan d'action)"]
    N2_2 --> P4
    N3_2 --> P4
    N_N_2 --> P4
    
    P4 --> Output(["📤 Restitution Finale à l'Utilisateur"])
    
    subgraph OTel ["📡 Instrumentation OpenTelemetry Continue"]
        OTel_Tracer["Tracer (Traces, Spans, Événements de cycle de vie)"]
        OTel_Meter["Meter (Latence, Débit TPS, Tokens générés)"]
        OTel_Logs["Live Console Formatter & Export OTLP/In-Memory"]
    end
    
    P1 -.-> OTel
    P2 -.-> OTel
    P3 -.-> OTel
    P4 -.-> OTel
```

---

## 🚀 2. Backends LLM Locaux Supportés

L'adaptateur universel `local_llm_adk.models.BaseLocalLlm` étend `google.adk.models.BaseLlm` et s'enregistre auprès du `LLMRegistry` d'ADK pour router les requêtes vers 5 backends locaux :

| Backend | URI Modèle | Description & Accélération |
| :--- | :--- | :--- |
| **Ollama** | `local:ollama/<modèle>` | Daemon Ollama local HTTP (`gemma3n:latest`, `llama3.2`, `mistral`). |
| **Llama.cpp / GGUF** | `local:gguf/<modèle>` | Inférence GGUF in-process avec accélération **Apple Silicon Metal MPS** (`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`). |
| **PyTorch Transformers** | `local:hf/<modèle>` | Hugging Face Transformers sur GPU Metal MPS (`google/gemma-2-2b-it`, `google/gemma-3-4b-it`). |
| **Diffusion Gemma** | `local:diffusion/diffusion_gemma` | Modèle de diffusion discrète textuelle (`llama-diffusion-cli`). |
| **Emulated / Benchmark** | `local:emulated/<nom>` | Moteur émulé haute fidélité pour tests CI, vérification rapide et benchmarking multi-nœuds (2 à 20+ nœuds). |

---

## 📡 3. Observabilité & OpenTelemetry (OTel)

Chaque étape du cycle de vie est instrumentée nativement :

1. **Hiérarchie des Spans** :
   - `adk.pipeline.run` : Span racine englobant la requête utilisateur et le roster.
   - `invoke_agent phase1_parallel_generation` : Span de la phase concurrente.
     - `invoke_agent p1_node_1`, `p1_node_2`, ... : Spans par agent de Phase 1.
     - `local_llm.<backend>.generate` : Spans fines d'inférence LLM avec mesure du temps, tokens prompt/génération et débit TPS.
   - `invoke_agent phase2_synthesizer` : Span de la synthèse intermédiaire.
   - `invoke_agent phase3_parallel_peer_review` : Span de la revue critique croisée.
     - `invoke_agent p3_review_node_1`, `p3_review_node_2`, ... : Spans individuelles d'évaluation.
   - `invoke_agent phase4_final_aggregator` : Span de l'agrégation finale.

2. **Métriques Collectées** :
   - `adk_pipeline_duration_seconds` (Histogramme de durée globale).
   - `adk_node_execution_seconds` (Histogramme de durée par agent).
   - `adk_tokens_generated_total` (Compteur total de tokens produits).
   - `adk_tokens_per_second` (Histogramme du débit en temps réel).

3. **Formatage Live en Console** :
   Affichage en temps réel des débuts/fins de spans, identifiants de trace (`trace_id`), identifiants de span (`span_id`), durées en millisecondes et attributs.

---

## 🏃 4. Commandes & Utilisation CLI

### Exécution Simple (3 nœuds)
```bash
./main_adk.py --query "Comment concevoir une architecture distribuée résiliente et hautement disponible ?" --nodes 3
```

### Exécution avec N Nœuds (ex: 5 nœuds)
```bash
./main_adk.py --query "Quels sont les mécanismes de consensus dans les systèmes distribués ?" --nodes 5
```

### Exécution avec un Backend Spécifique
```bash
# Backend Ollama (Gemma 3n)
./main_adk.py --query "Explique la récursion en 2 phrases." --nodes 2 --backend ollama

# Backend GGUF (Gemma 4 MoE 26B sur Metal MPS)
./main_adk.py --query "Explique le discrete diffusion pour le texte." --nodes 2 --backend gguf

# Backend Émulé rapide pour tests & validations
./main_adk.py --query "Analyse comparative SQL vs NoSQL." --nodes 4 --backend emulated
```

### Exécution de la Suite de Vérification Automatisée
```bash
./main_adk.py --verify
# ou
python tests/verify_adk.py
```

---

## 💻 5. Utilisation Programmatique en Python

```python
import asyncio
from local_llm_adk import AdkMultiNodePipeline, PipelineConfig
from local_llm_adk.nodes import NodeConfig

# 1. Définir une configuration personnalisée
config = PipelineConfig(
    num_nodes=3,
    backend="hybrid",
    enable_live_telemetry=True,
)

# 2. Instancier le pipeline Google ADK
pipeline = AdkMultiNodePipeline(config)

# 3. Exécuter la requête
result = pipeline.execute("Comment concevoir un pipeline de données temps réel ?")

# 4. Exploiter les résultats
print("Phase 1 (Analyses initiales) :", len(result.phase1_outputs))
print("Phase 2 (Synthèse) :", result.phase2_synthesis)
print("Phase 3 (Revues critiques) :", len(result.phase3_reviews))
print("Phase 4 (Résultat final) :", result.phase4_final_result)
print("Trace ID OTel :", result.otel_trace_id)

# 5. Sauvegarder le rapport Markdown
result.save_markdown_report("work/mon_rapport_adk.md")
```

---

## 🧪 6. Tests & Validation

La suite de tests unitaires et d'intégration couvre l'ensemble des composants :

```bash
# Lancement de tous les tests unitaires
uv run python -m unittest discover -s tests -p "test_*.py"

# Lancement de la matrice de vérification
uv run python tests/verify_adk.py
```

---

## 🤝 7. Communication Inter-Agents (A2A - Agent-to-Agent)

Le système intègre un bus de communication inter-agents A2A asynchrone (`local_llm_adk.a2a.A2ABus`) permettant le dialogue direct et le broadcast entre agents locaux :

- **Protocole de Messages Typés (`A2AMessage`)** :
  - `PROPOSE` : Émission d'hypothèses et analyses initiales (Phase 1 ➜ Phase 2).
  - `SYNTHESIZE` : Diffusion de la synthèse globale consolidée (Phase 2 ➜ Broadcast).
  - `CRITIQUE` & `IMPROVE` : Évaluation critique croisée entre pairs et propositions d'amélioration (Phase 3 ➜ Phase 4).
  - `AGREE` : Consensus final validé et diffusé (Phase 4 ➜ Broadcast).
  - `QUERY` / `RESPONSE` : Requêtes point-à-point directes entre deux agents spécifiques (`node_i ➜ node_j`).

Chaque message A2A est également corrélé dans la trace OpenTelemetry avec un événement `a2a_message_dispatched`.

---

## 🔌 8. Exposition Globale en Serveur MCP (Model Context Protocol)

L'ensemble de la plateforme multi-agents Google ADK est exposé sous forme de **Serveur MCP standardisé** (`server_mcp.py` / `local_llm_adk.mcp_server.py`) sur transport standard `stdio` (JSON-RPC), permettant de connecter le système à Antigravity, Claude Desktop, Cursor ou tout client MCP.

### Outils MCP Exposés (`Tools`) :
1. **`run_adk_local_deliberation`** :
   - Lance la délibération complète en 4 phases avec 2 à N nœuds locaux, communication A2A et traçage OTel.
   - Paramètres : `query` (str), `nodes_count` (int: 2..10), `backend` ("hybrid", "ollama", "gguf", "emulated"), `save_report_path` (str).
2. **`send_a2a_agent_message`** :
   - Envoie un message A2A direct entre deux nœuds locaux sur le bus.
   - Paramètres : `sender_id`, `recipient_id`, `action`, `content`, `phase`.
3. **`list_local_llm_nodes`** :
   - Renvoie le roster des nœuds locaux configurés, leurs rôles, personas et accélérateurs matériels.
4. **`get_opentelemetry_report`** :
   - Renvoie le rapport des traces OTel, latences par phase et métriques de débit (TPS).

### Ressources MCP Exposées (`Resources`) :
- `local-llm://reports/latest` : Dernier rapport complet de délibération Markdown.
- `local-llm://a2a/log` : Journal chronologique des messages A2A échangés.
- `local-llm://telemetry/latest` : Rapport de traces OpenTelemetry et métriques de génération.

### Configuration Client MCP (ex: `claude_desktop_config.json` ou `antigravity.json`) :
```json
{
  "mcpServers": {
    "adk-local-llm-hub": {
      "command": "/Users/julienmiquel/PRIVATE/local-llm/.venv/bin/python",
      "args": ["/Users/julienmiquel/PRIVATE/local-llm/server_mcp.py"]
    }
  }
}
```
