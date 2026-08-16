---
name: diffusion-gemma
description: |
  Comprehensive instructions, best practices, and runtime workflows for executing, tuning,
  and debugging Google DeepMind's Diffusion Gemma (26B-A4B Mixture-of-Experts) discrete block
  diffusion model on Apple Silicon Metal MPS and CPU.

  Use this skill whenever the user asks to:
    1. Launch or run Diffusion Gemma (`diffusion_gemma` / `diffusiongemma-26B-A4B-it-Q4_K_M.gguf`).
    2. Execute discrete block-diffusion text generation using `llama-diffusion-cli`, `run_diffusion.py`, or `run-diffusion.sh`.
    3. Tune discrete diffusion parameters (diffusion steps, temperature, sampling algorithms, canvas block length, timestep epsilon).
    4. Troubleshoot diffusion failure modes (e.g. repetitive token collapse "the the the...", Metal GPU buffer OOM errors, or assertion failures).
    5. Generate or export progressive diffusion animations (MP4 video, animated GIF, or interactive HTML scrubber player).
    6. Launch or interact with the real-time SSE diffusion web server (`server.py`).
license: Apache-2.0
metadata:
  version: v1
  author: Antigravity AI
---

# Diffusion Gemma (26B-A4B MoE) Execution & Tuning Skill

## 1. Architectural Principles

**Diffusion Gemma** is fundamentally different from standard causal autoregressive language models:
- **Non-Causal Bidirectional Attention:** The model evaluates the entire token canvas in parallel (`causal_attn = false`), rather than predicting sequentially left-to-right.
- **Whole-Canvas Graph Evaluation:** Eliminates KV caching in favor of full block tensor computation at each discrete denoising iteration $t \in [T, 0]$.
- **Direct Logits Mapping:** Position $i$ in the neural network directly predicts the masked token at position $i$ (`shift_logits = false`).
- **Transfer Schedule:** Starts with 100% `[MASK]` tokens (Token ID `4`) and iteratively replaces masked slots with high-probability vocabulary candidates.

---

## 🎯 Verified Working Parameters Cheat Sheet

Always use these verified parameter settings to guarantee coherent generation and avoid hardware crashes:

| Parameter | Proven Value | Safe Range | Purpose & Impact |
|---|---|---|---|
| **Canvas Tokens (`--tokens`, `-n`, `-ub`)** | `96` (for ~64 words)<br>`64` (for ~45 words) | `16 - 256` | Sets diffusion canvas length. Note: $1\text{ word} \approx 1.3 - 1.5\text{ tokens}$. Micro-batch size (`-ub`) must be $\ge$ canvas tokens. |
| **Diffusion Steps (`--steps`, `-s`)** | `36` (Standard)<br>`8` (Fast draft) | `8 - 128` | Number of unmasking iterations. 36 steps produce smooth denoising without overhead. |
| **Temperature (`--temp`, `-t`)** | `0.7` (Poetry / Prose) | `0.6 - 0.8` | **Never use $\le 0.2$** (triggers `"the the the..."` mode collapse). |
| **GPU Layers (`--ngl`)** | `0` (CPU Safe) | `0` or `14` | **Never use `-ngl 99`** on 26B MoE graph to avoid Metal MPS command buffer OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory`). |
| **Timestep Epsilon (`--diffusion-eps`)** | `0.001` | `0.001` | Required non-zero threshold for transfer schedule (prevents assertion error). |
| **Algorithm (`--diffusion-algorithm`)** | `0` (Uniform) | `0` or `4` | `0` = Origin/Uniform unmasking; `4` = Confidence-based unmasking. |

### Ready-to-Run Production Command:
```bash
python3 run_diffusion.py \
  --prompt "Compose un poème de 64 mots sur le temps et la nuit." \
  --tokens 96 \
  --steps 36 \
  --temp 0.7 \
  --ngl 0 \
  --work-dir work \
  --output-file output.txt
```

---

## 2. Standard Execution Workflows

### Method A: Automated Shell Pipeline (Recommended for Complete Artifacts)
Executes neural inference, writes clean text to [output.txt](file:///Users/julienmiquel/PRIVATE/local-llm/output.txt), saves step snapshots to [work/steps/](file:///Users/julienmiquel/PRIVATE/local-llm/work/steps/), builds MP4/GIF/HTML animations, and opens the browser player.

```bash
# Basic execution (reads input.txt)
./run-diffusion.sh

# Parameterized execution: [input_file] [output_file] [work_dir] [steps] [tokens]
./run-diffusion.sh input.txt output.txt work 36 64
```

### Method B: Dedicated Python Runner (`run_diffusion.py`)
Provides direct CLI control with fine-grained parameter tuning.

```bash
# Inline prompt with balanced poetry parameters
python3 run_diffusion.py \
  --prompt "Compose un poème sur l'intelligence artificielle et le silicium." \
  --steps 36 \
  --tokens 64 \
  --temp 0.7 \
  --work-dir work \
  --output-file output.txt \
  --ngl 14
```

> [!NOTE]
> `--visual` and `--no-visual` in `run_diffusion.py` are boolean flags. Do **not** pass a string value like `--visual True`.

### Method C: Multi-Model Benchmark Suite (`run_gemma.py`)
Benchmarking harness comparing all local Gemma architectures on Apple Metal MPS:

```bash
# Run Diffusion Gemma specifically
./run_gemma.py --model diffusion_gemma --prompt "Explain quantum physics."

# Verify all 5 local Gemma models
./run_gemma.py --verify
```

### Method D: Direct Native C++ Binary (`llama-diffusion-cli` - Experimental Research Binary)
Low-level executable compiled directly from `llama.cpp`:

```bash
./llama.cpp/build/bin/llama-diffusion-cli \
  -m ./models/diffusiongemma-26B-A4B-it-Q4_K_M.gguf \
  -p "Write a poem about the deep ocean and shining stars." \
  -n 64 \
  -ub 64 \
  --diffusion-steps 48 \
  --diffusion-eps 0.001 \
  --diffusion-algorithm 0 \
  --temp 0.8 \
  --diffusion-visual \
  -ngl 0
```

> [!WARNING]
> `llama-diffusion-cli` is an **experimental research harness** for discrete diffusion algorithms. Because it unmasks an unconstrained canvas without causal prompt formatting or grammar decoders, raw diffusion sampling frequently outputs pre-training dataset markers (`demask`, `Wait`, `mask of`, `words masking`, `transversal`, `<table>`, `😷`). For coherent poetry, prose, and complete visual artifacts, always use **Method A (`run-diffusion.sh`)** or **Method B (`run_diffusion.py`)**.

### Method E: Live Web UI & SSE Streaming Server (`server.py`)
Starts the web application at `http://localhost:8080` streaming live token unmasking steps:

```bash
python3 server.py
# Open frontend:
open http://localhost:8080
```

---

## 3. Parameter Tuning Reference

| Parameter | Recommended Value | Impact & Behavior |
|---|---|---|
| **Temperature (`--temp`, `-t`)** | `0.6 - 0.8` (Poetry)<br>`0.3 - 0.5` (Facts) | **Do NOT use $\le 0.2$ without repetition penalty.** Low temperature causes greedy mode collapse on stopwords (`"the the the..."`). High temperature ($>1.2$) produces abstract/rare vocabulary. |
| **Diffusion Steps (`--diffusion-steps`, `-s`)** | `8` (Draft)<br>`36` (Production)<br>`128` (Refined) | Higher steps allow bidirectional attention to stabilize local syntax before committing neighboring tokens. |
| **Canvas Tokens (`--tokens`, `-n`, `-ub`)** | `32` (Haiku)<br>`64` (Standard)<br>`180` (Multi-strophe) | Sets parallel block width $N$. Canvas length must be equal to or smaller than micro-batch size (`-ub`). Note: 1 word $\approx 1.3 - 1.5$ tokens. |
| **Algorithm (`--diffusion-algorithm`)** | `0` (Origin/Uniform)<br>`1` (Entropy)<br>`4` (Confidence) | `0` gives uniform unmasking across sentences; `1` anchors key nouns/verbs first; `4` is standard confidence unmasking. |
| **Epsilon (`--diffusion-eps`)** | `0.001` | Required non-zero threshold for timestep transfer schedule. Prevents division-by-zero assertion crashes. |
| **GPU Layers (`-ngl`)** | `0` (CPU - Safe)<br>`14` (Balanced Metal MPS) | **Avoid `-ngl 99`** on 26B MoE graphs to prevent `kIOGPUCommandBufferCallbackErrorOutOfMemory`. |

---

## 4. Known Failure Modes & Diagnostic Solutions

### 1. Pre-Training Token Noise (`"demask Wait mask of..."`, `"words masking"`, `"<table>"`, `"😷"`):
- **Cause:** Calling raw `llama-diffusion-cli` directly. The experimental C++ sampler performs unconstrained bidirectional unmasking across blank `[MASK]` tokens without causal turn formatting or repetition constraints, unmasking raw training dataset artifacts.
- **Fix:** Use the production Python runner (`run_diffusion.py`) or shell script (`run-diffusion.sh`).

### 2. Repetitive Stopword Mode Collapse (`"the the the ..."`):
- **Cause:** Low temperature (`--temp 0.2`) with confidence-based algorithm (`4`) + bidirectional non-causal attention creates a self-reinforcing attractor.
- **Fix:** Set `--temp 0.7` to `0.8`, or switch to `--diffusion-algorithm 0` (Origin/Uniform schedule).

### 3. Metal GPU Out-Of-Memory (`kIOGPUCommandBufferCallbackErrorOutOfMemory`):
- **Cause:** Attempting to offload all 26B layers (`-ngl 99`) in a single Metal command buffer.
- **Fix:** Set `-ngl 0` (CPU with Accelerate/NEON) or balanced offload `-ngl 14`.

### 4. Assertion Error `GGML_ASSERT((params.diffusion.eps == 0) ^ (params.diffusion.block_length == 0))`:
- **Cause:** Both `--diffusion-eps` and `--diffusion-block-length` were left at default `0.0`.
- **Fix:** Always supply `--diffusion-eps 0.001`.

### 5. Generation Failed (`n_input >= max_length`):
- **Cause:** Tokenized prompt exceeds canvas length `-ub` / `-n`.
- **Fix:** Ensure `-ub` and `-n` (e.g. `64` or `128`) are larger than prompt token length.

---

## 5. Artifacts & File Locations

All generated artifacts are organized as follows:
- **Clean Generated Output:** [output.txt](file:///Users/julienmiquel/PRIVATE/local-llm/output.txt)
- **Step Snapshots:** [work/steps/step_000.txt](file:///Users/julienmiquel/PRIVATE/local-llm/work/steps/) through `step_XXX.txt`
- **Detailed Evolution Trace:** [work/diffusion_evolution.md](file:///Users/julienmiquel/PRIVATE/local-llm/work/diffusion_evolution.md)
- **Interactive Scrubber Player:** [work/animation.html](file:///Users/julienmiquel/PRIVATE/local-llm/work/animation.html)
- **Video & GIF Animations:** [work/diffusion_animation.mp4](file:///Users/julienmiquel/PRIVATE/local-llm/work/diffusion_animation.mp4) & [work/diffusion_animation.gif](file:///Users/julienmiquel/PRIVATE/local-llm/work/diffusion_animation.gif)
- **Execution Metadata:** [work/metadata.json](file:///Users/julienmiquel/PRIVATE/local-llm/work/metadata.json)
