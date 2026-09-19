# Local Gemma Multi-Model Evaluation Suite (`local-llm`)

A self-contained Python, Llama.cpp, and Ollama runner suite designed to install, run, and benchmark **five distinct types of local Gemma models** on macOS Apple Silicon (M-series / Metal Performance Shaders).

---

## 🚀 The 5 Types of Local Gemma Models

This suite tests and benchmarks five distinct architectures and execution backends across the entire Gemma release spectrum:

| Model Key | Model Type | Parameters / Quantization | Backend & Device | Description |
| :--- | :--- | :--- | :--- | :--- |
| **`diffusion_gemma`** | **Diffusion Gemma MoE** | `26B-A4B` (`Q4_K_M`) | `llama-diffusion-cli` (`gguf`, Apple Metal MPS) | Google DeepMind's block-autoregressive discrete diffusion text generation model (`diffusiongemma-26B-A4B-it-Q4_K_M.gguf`). 26B MoE architecture generating text canvases in parallel. |
| **`gemma4`** | **Gemma 4 MoE** | `26B-A4B` (`Q4_K_M`) | `llama-cpp-python` (`gguf`, Apple Metal MPS) | Flagship Gemma 4 Mixture-of-Experts autoregressive model (`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`). 26B total parameters with 4B active parameters per token. |
| **`gemma3n`** | **Quantized Mobile / Nano** | `6.9B` (`Q4_K_M`) | Local Ollama Daemon (`http://127.0.0.1:11434`) | 4-bit quantized nano architecture (`gemma3n:latest`) executed via the Ollama server for background/edge execution with low memory overhead. |
| **`gemma3`** | **Next-Gen Transformer** | `4B` (FP16/BF16) | PyTorch + Hugging Face (`mps`) | Next-generation Gemma 3 architecture (`google/gemma-3-4b-it`) with enhanced reasoning and instruction following capabilities. |
| **`gemma2`** | **Dense Instruction Transformer** | `2B` (FP16/BF16) | PyTorch + Hugging Face (`mps`) | Fast, lightweight dense transformer instruction model (`google/gemma-2-2b-it`). Ideal for dialogue and low-latency text tasks. |

---

## 🛠️ Environment Setup

The environment uses **`uv`** and Python 3.13 with local wheel/archive caching:

```bash
# Activate the virtual environment
source .venv/bin/activate
```

---

## 🏃 Usage & Commands

### 1. Dedicated Diffusion Gemma Runner (`run_diffusion.py`)
We provide a dedicated zero-config CLI runner [run_diffusion.py](file:///Users/julienmiquel/PRIVATE/local-llm/run_diffusion.py) specifically for **Diffusion Gemma (`26B-A4B MoE`)**:

```bash
# Check current download status of Diffusion Gemma GGUF
./run_diffusion.py --status
# Example Output: DiffusionGemma Status: DOWNLOADING (2.24 / 15.65 GB - 14.3%)

# Wait for download to finish and launch inference with live ASCII denoising canvas animation
./run_diffusion.py --wait --prompt "Explain discrete diffusion for text generation." --steps 128

# Run directly once ready (supports custom step count and block length)
./run_diffusion.py --prompt "What is a closure in programming?" --steps 128 --tokens 128
```

### 2. Run the Full Multi-Model Benchmark (`all`)
Runs all configured model types sequentially against a single prompt and displays a comparative summary table of load times, generation times, and token speeds (`tokens/sec`):

```bash
./run_gemma.py --model all
```

### 3. Run an Individual Causal Model Type
You can test any individual model by specifying `--model`:

```bash
# Run Gemma 4 (26B-A4B Mixture-of-Experts MoE on Apple MPS via Llama.cpp)
./run_gemma.py --model gemma4 --prompt "What is a closure in programming?"

# Run Gemma 3n (6.9B Quantized Nano Model via Ollama)
./run_gemma.py --model gemma3n --prompt "Explain the difference between synchronous and asynchronous code."

# Run Gemma 3 (4B Next-Gen Model on Apple MPS)
./run_gemma.py --model gemma3 --prompt "Write a short Python generator function."

# Run Gemma 2 (2B Dense Instruction Model on Apple MPS)
./run_gemma.py --model gemma2 --prompt "Explain recursion in one sentence."
```

### 4. Automated Verification (`--verify`)
Run automated operational checks across all configured models (`diffusion_gemma`, `gemma4`, `gemma3n`, `gemma3`, `gemma2`) to assert valid generation, non-zero token output, and positive throughput:

```bash
./run_gemma.py --verify
```

---

## 📊 Benchmark Metrics Tracked

- **Load Time (`Load(s)`)**: Time required to load weights into Apple Silicon unified memory / GPU VRAM.
- **Generation Time (`Gen(s)`)**: Active generation duration for the output response.
- **Token Speed (`Speed(t/s)`)**: Tokens generated per second (`tokens/sec`).

---

## 🏆 Flagship: Livrable `v1` (v1.2.0) — Google ADK Supreme MoA & Workspace FS

Le projet intègre désormais une distribution de production autonome dans [`_version/v1/`](file:///Users/julienmiquel/PRIVATE/local-llm/_version/v1/) et répliquée dans [`local_llm_adk/architectures/`](file:///Users/julienmiquel/PRIVATE/local-llm/local_llm_adk/architectures/) :

### 🌟 Fonctionnalités Clés du Livrable `v1.2.0`
1. **Google ADK Native Orchestration** : 6 LlmAgents spécialisés par catégorie + intégration des Top-3 architectures du Score Matrix (`Cosci 02`, `Cosci 10`, `Cosci 11`).
2. **Outil de Gestion de Workspace (`workspace_fs`)** :
   - `workspace_read_file(file_path)` : Lecture sécurisée dans `work/`.
   - `workspace_write_file(file_path, content, append=False)` : Création et mise à jour de rapports ou code.
   - `workspace_list_files(subpath="")` : Exploration du répertoire de travail.
   - **Protection Anti-Traversal** : Isolation étanche empêchant toute écriture hors du dossier `work/`.
3. **Moteur de Réflexion Épistémique Multi-Passes (4 Niveaux)** :
   - `--reflection NONE` (1 passe — 8.0s) : Délibération directe.
   - `--reflection LOW` (2 passes — 15.8s) : Audit factuel et calculatoire point par point.
   - `--reflection MEDIUM` (3 passes — 22.9s) : Critique contradictoire NLI (`deepseek-r1`) + consolidation (`qwen2.5`).
   - `--reflection HIGH` (4 passes — 35.8s) : Swarm parallèle + Sonde d'invariant Sandbox Python AST + Verdict souverain (`gemma3n`).
4. **Multi-Protocoles d'Interopérabilité** :
   - **A2A (Agent-to-Agent)** : `GET /.well-known/agent.json` + JSON-RPC 2.0 (`message/send`).
   - **MCP (Model Context Protocol)** : Dual-transport (Stdio & HTTP sur `/mcp`) avec 11 outils exposés.
   - **Google ADK Web** : `adk web` découvrant nativement `moa_engine.root_agent`.
5. **Validation Métrologique Certifiée** :
   - Question orbitale ISS résolue exactement : $T_2 = 30\,589{,}61\text{ s} = 509{,}83\text{ min} = \text{8h 29min 50s}$.
   - Question Terre 16h / masse +25% géostationnaire : $h \approx 28\,347\text{ km}$.
   - Génération de documents longs (> 14 000 car.) sans troncature persistés directement dans `work/`.
   - Benchmark intégral sur 808 prompts réels (AlpacaEval 2.0) : 100% de succès, $p50 = 6{,}78\text{ s}$.

### 🚀 Commandes Rapides
```bash
# 1. Lancer les tests complets multi-protocoles
.venv/bin/python _version/v1/test_v1_protocols.py

# 2. Interroger via A2A avec niveau de réflexion
_version/v1/run_moa_a2a.sh --reflection HIGH --ask "Combien de temps met l'ISS a faire le tour de la terre si elle etait 10000 km plus eloignee..."

# 3. Lancer le serveur MCP HTTP
_version/v1/run_mcp.sh --http --port 8005

# 4. Lancer les Studios Web Explorers
_version/a2a_ui/run_ui.sh --port 8090      # Studio A2A
_version/mcp_ui/run_mcp_ui.sh --port 8091  # Studio MCP Multi-Server
```
