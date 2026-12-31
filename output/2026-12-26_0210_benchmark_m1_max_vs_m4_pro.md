# Local Hardware & Inference Benchmark: Apple M1 Max (64 GiB) vs Repository Reference Apple M4 Pro (48 GiB)

**Date**: 2026-12-26 02:10

- **Host tested**: Apple M1 Max (MacBookPro18,2, 8P+2E CPU, 24-core GPU, 64 GiB Unified Memory, Metal budget 51.84 GiB, macOS 27.0 (26A428))
- **Repository reference host**: Apple M4 Pro (10P+4E CPU, 20-core GPU, 48 GiB Unified Memory, Metal budget 37.44 GiB, macOS 26.7.1)
- **Inference engine**: Homebrew `llama.cpp` (`version: 1.2.0 (build 13368, commit 7b923e60a)`, Metal GPU `-ngl 99`, Flash Attention, KV `q8_0`, 8 threads)
- **Git SHA**: `ad77df6`
- **Companion data JSON**: [`2026-12-26_0210_benchmark_m1_max_vs_m4_pro.json`](../output/2026-12-26_0210_benchmark_m1_max_vs_m4_pro.json)

---

## Synthèse (1 page)

Running a full local hardware, `llama-bench`, `llama-server` HTTP, `dev42[:5]`, and cold SSD/`mmap` benchmark suite on this **Apple M1 Max (64 GiB, 24-core GPU)** reveals five clear, quantitative differences relative to the repository's reference **Apple M4 Pro (48 GiB, 20-core GPU)** workstation:

1. **Higher memory capacity and Metal GPU budget (+38.5% VRAM), zero swap pressure**: This host provides **64 GiB** unified RAM (**51.84 GiB** Metal working set vs **37.44 GiB** on M4 Pro, **+14.4 GiB**) and **745 GiB** free SSD (vs **17–20 GiB** free on M4 Pro). Multi-model MoA swarms (`LLAMA_MODELS_MAX=4..8`) and large MoE/dense models (26B–35B Q4_K_M) fit comfortably without swap or Watchdog risk.
2. **Unexpected decode-bandwidth inversion on the 24-core M1 Max (-6% to -14% slower single-stream decode than M4 Pro)**: Despite a higher nominal memory bus (**400 GB/s** vs **273 GB/s**), the binned 24-core M1 Max GPU (6 of 8 GPU clusters) achieves **~205 GB/s effective decode bandwidth** (~51% of bus) on a 7B dense Q4_K_M model (`qwen2.5-coder-7b`: **43.84 t/s** bare-metal, **40.25 t/s** over `llama-server`), compared to **46.8 t/s** (~219 GB/s, ~80% of bus) for `qwen2.5:7b` on the 20-core M4 Pro. Similarly, `Llama-3.2-3B` reaches **85.55 t/s** bare-metal (**76.76 t/s** server) vs **99.4 t/s** bare-metal (**95.7 t/s** server) for `qwen2.5:3b` on M4 Pro.
3. **Larger gap on compute-bound prefill (`pp512`)**: The 3-generation older M1 Max GPU trails M4 Pro more noticeably on prompt evaluation: `Llama-3.2-3B` achieves **926.59 t/s** (`fa=1`) vs **1,108.6 t/s** for `qwen2.5:3b` on M4 Pro; `qwen2.5-1.5b` reaches **1925.79 t/s** vs **3,288.6 t/s** (`llama3.2:1b`) and **1,969.1 t/s** (`smollm2:1.7b`, 1.74 GB) on M4 Pro.
4. **Substantially faster cold NVMe SSD (`+41%` sequential, `+51%` parallel 4 MiB random)**: On strictly cold, non-overlapping file reads (`F_NOCACHE`), this host's 1 TB SSD reaches **5.77 GiB/s** sequential 64 MiB (vs **4.09 GiB/s** on M4 Pro, **+41.1%**), **6.13 GiB/s** on 4-thread random 4 MiB expert-sized slices (vs **4.07 GiB/s**, **+50.6%**), and **2.37 GiB/s** on cold `mmap` + `MADV_WILLNEED` (vs **1.95 GiB/s**, **+21.5%**). Cold `mmap` sequential faults remain kernel-limited on both machines (**0.78** vs **0.7 GiB/s**).
5. **Software stack & MoA harness readiness gap**: This clone does not yet have `.venv` (`uv` is installed), `models/gguf/` symlinks, compiled `llama.cpp/build/bin/` or `rust_llama_server`, or Google Cloud ADC credentials for the Gemini cloud judge. Four GGUF models are available externally (1.5B, 3B, 7B Coder, Gemma-4 E4B) plus three 4-bit/8-bit MLX models in the Hugging Face cache.

### Ce qui n'est pas directement comparable / Limites

- **Model-file exactness**: Only the 7B Q4_K_M dense model (`qwen2.5-coder-7b-instruct-q4_k_m.gguf`, 4.68 GB, 7.62B params) has the exact same architecture, layer count, and weight size as M4 Pro's `qwen2.5:7b` (4.68 GB). The 1.5B, 3B (`Llama-3.2-3B` vs `qwen2.5:3b`), and E4B (`Huihui-gemma-4-E4B` 5.29 GB vs `gemma3n:e4b` 4.54 GB) comparisons are size-class comparisons rather than identical-GGUF comparisons.
- **No external LLM quality judge (`gcloud`/ADC absent)**: This benchmark measures hardware throughput, latency, memory footprint, prefix-cache behavior, logprobs overhead, and SSD I/O. No quality scores ($Q$) or ADOPT/REJECT MoA architecture decisions are claimed.
- **Engine version difference**: This computer ran Homebrew `llama.cpp` v1.2.0 (`build 13368`, `ggml 1.3.0`), whereas M4 Pro reference runs used the repository's local C++ build and `llama-server-rs` v4–v6.
- **Background resident process**: An idle `llama-gui` + `llama-server` instance on port `:8080` held ~7.6 GiB RSS (0.0% CPU) throughout testing; all server tests ran on isolated port `:8099` with 0 active GPU contention verified before each sweep.

---

## 1. Hardware & System Specifications Comparison

| Dimension | This Computer (Apple M1 Max) | Reference Workstation (Apple M4 Pro) | Difference (M1 Max vs M4 Pro) |
| :--- | :--- | :--- | :--- |
| **Chip & Architecture** | Apple M1 Max (`MacBookPro18,2`, M1 gen) | Apple M4 Pro (M4 gen) | 3 generations older microarchitecture |
| **CPU Cores** | 10 (8P + 2E) | 14 (10P + 4E) | -2 P-cores, -2 E-cores (-28.6%) |
| **GPU Cores & API** | 24-core GPU (Metal 4, 6/8 clusters) | 20-core GPU (Metal 4) | +4 GPU cores (+20.0%), older shader/cache gen |
| **Unified Memory** | **64 GiB** | 48 GiB | **+16 GiB (+33.3%)** |
| **Metal GPU Working Set** | **51.84 GiB** (`53084 MiB`) | 37.44 GiB (`38338 MiB`) | **+14.4 GiB (+38.5%)** |
| **Nominal Memory Bus** | 400 GB/s (512-bit LPDDR5) | 273 GB/s | +127 GB/s nominal (+46.5%) |
| **Observed Effective Decode BW (7B)** | **~205.2 GB/s** (~51% of bus) | **~219 GB/s** (~80% of bus) | **-6.3% effective on 24C GPU** |
| **Operating System** | macOS 27.0 (26A428) | macOS 26.7.1 | Newer macOS major release |
| **Free SSD Capacity** | **745 GiB** / 926 GiB (2% used) | 17-20 GiB free | **~37x more free disk headroom** |
| **Cold NVMe Seq Read (64 MiB)** | **5.77 GiB/s** | 4.09 GiB/s | **+41.1%** |
| **Cold NVMe 4-Thread Rand 4 MiB** | **6.13 GiB/s** | 4.07 GiB/s | **+50.6%** |

---

## 2. Bare-Metal `llama-bench` Results (M1 Max 24C GPU vs M4 Pro 20C GPU)

All M1 Max measurements were executed with `/opt/homebrew/bin/llama-bench -ngl 99 -t 8 -r 3` (3 repetitions after warmup, zero concurrent GPU load).

### 2.1 Full M1 Max `llama-bench` Matrix (4 Local GGUF Models)

| Model (Q4_K / Q4_K_M) | Size (GB) | Params | `pp512` FA=0 (t/s) | `pp512` FA=1 (t/s) | `pp2048` FA=1 (t/s) | `tg128` FA=0 (t/s) | `tg128` FA=1 (t/s) | `tg128 @ d=2048` q8_0 (t/s) | Eff. BW (`tg128` FA=1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5-1.5b-instruct-q4_k_m` | 1.11 | 1.78B | 1862.37 ± 4.61 | **1925.79** ± 2.46 | 1797.78 ± 0.65 | 122.76 ± 4.29 | **134.42** ± 0.18 | 112.02 ± 0.15 | 149.2 GB/s |
| `Llama-3.2-3B-Instruct-Q4_K_M` | 2.01 | 3.21B | 896.24 ± 0.10 | **926.59** ± 0.44 | 867.37 ± 1.20 | 81.66 ± 0.54 | **85.55** ± 2.29 | 71.31 ± 2.10 | 172.0 GB/s |
| `qwen2.5-coder-7b-instruct-q4_k_m` | 4.68 | 7.62B | 382.88 ± 20.87 | **413.23** ± 0.29 | 399.34 ± 0.10 | 42.14 ± 0.01 | **43.84** ± 0.03 | 40.05 ± 0.06 | 205.2 GB/s |
| `Huihui-gemma-4-E4B` | 5.29 | 7.46B | 1032.99 ± 1.87 | **1028.89** ± 1.47 | 978.20 ± 0.94 | 49.38 ± 0.63 | **50.57** ± 0.46 | 38.00 ± 3.52 | 267.5 GB/s |

**Observations on M1 Max bare-metal scaling:**
- **Flash Attention (`-fa 1`) helps consistently across Qwen and Llama**: `tg128` improves by **+9.5%** on `qwen2.5-1.5b` (122.76 -> 134.42 t/s), **+4.8%** on `Llama-3.2-3B` (81.66 -> 85.55 t/s), **+4.0%** on `qwen2.5-coder-7b` (42.14 -> 43.84 t/s), and **+2.4%** on `Huihui-gemma-4-E4B` (49.38 -> 50.57 t/s).
- **Long-context KV cache (`d=2048`, `q8_0` KV)**: `qwen2.5-coder-7b` retains **91.4%** of its `d=0` decode speed (40.05 vs 43.84 t/s), whereas `Huihui-gemma-4-E4B` drops to **75.1%** (38.0 vs 50.57 t/s) due to its deeper 35-layer hybrid attention + PLE structure.

### 2.2 Head-to-Head Size-Class Comparison: M1 Max (24C) vs M4 Pro (20C)

| Size Class | M1 Max Model (Size) | M1 Max `pp512` (t/s) | M1 Max `tg128` (t/s) | M4 Pro Ref Model (Size) | M4 Pro `pp512` (t/s) | M4 Pro `tg128` (t/s) | `tg128` Delta (M1 Max vs M4 Pro) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **~1.5B** | `qwen2.5-1.5b` (1.11 GB, 1.78B) | 1,925.8 | **134.4** | `smollm2:1.7b` (1.74 GB, 1.71B) | 1,969.1 | 116.7 | +15.2% *(smaller file: 1.11 vs 1.74 GB)* |
| **~1.2B–1.5B** | `qwen2.5-1.5b` (1.11 GB, 1.78B) | 1,925.8 | 134.4 | `llama3.2:1b` (1.26 GB, 1.24B) | **3,288.6** | **165.7** | **-18.9%** *(and -41.4% on `pp512`)* |
| **3B** | `Llama-3.2-3B` (2.01 GB, 3.21B) | 926.6 | 85.6 | `qwen2.5:3b` (1.84 GB, 3.09B) | **1,108.6** | **99.4** | **-13.9%** *(~-6% weight-normalized)* |
| **7B Dense (Exact Size Match)** | `qwen2.5-coder-7b` (4.68 GB, 7.62B) | 413.2 | 43.8 *(40.3 server)* | `qwen2.5:7b` (4.68 GB, 7.62B) | — | **46.8** *(server)* | **-6.3% bare-metal / -14.0% server** |
| **E4B (4.5–5.3 GB)** | `Huihui-gemma-4-E4B` (5.29 GB) | 1,028.9 | 50.6 *(37.8 server)* | `gemma3n:e4b` (4.54 GB) | — | **48.3** *(server)* | **+4.7% bare-metal / -21.8% server** |

```text
Effective Decode Throughput — 7B Dense Q4_K_M (4.68 GB, llama-server Metal)
  M4 Pro (20C GPU, 273 GB/s bus) : [==============================================] 46.8 t/s (~219 GB/s, 80% bus)
  M1 Max (24C GPU, 400 GB/s bus) : [=======================================       ] 40.3 t/s (~188 GB/s, 47% bus)
  M1 Max bare-metal llama-bench  : [===========================================   ] 43.8 t/s (~205 GB/s, 51% bus)
```

> [!IMPORTANT]
> **Why does the 400 GB/s M1 Max trail the 273 GB/s M4 Pro in single-stream decode?**
> This machine is the **binned 24-core GPU M1 Max** (6 GPU clusters instead of 8 on the 32-core M1 Max), running `ggml-metal` single-batch matrix-vector kernels. On M1-generation shaders, 24 GPU cores saturate at ~205 GB/s effective read throughput (~51% of the 512-bit bus), whereas the M4 Pro's 20-core GPU benefits from 3 generations of architectural improvements (Dynamic Caching, higher GPU clocks, larger per-core caches, and higher SIMD utilization) reaching ~210–219 GB/s (~80% of its 273 GB/s bus). Meanwhile, M1 Max keeps its structural advantage in **total unified memory (64 vs 48 GiB)** and **Metal GPU budget (51.8 vs 37.4 GiB)**.

---

## 3. Live `llama-server` HTTP, Prefix Cache, U-Space Logprobs & `dev42[:5]` Results

Executed with production repository flags (`-c 8192 -fa on -ctk q8_0 -ctv q8_0 -t 8 -ngl 99 --jinja -np 1`) on isolated port `127.0.0.1:8099`.

### 3.1 Server Responsiveness, Memory Footprint & Prefix Cache (`W1`, `W2`, `W4`)

| Model | Boot (ms) | `/health` med (ms) | `/tokenize` med (ms) | Cold `pp` (t/s) | Cold `ttft` (ms) | Warm `ttft` (ms) | Warm `cache_n` | Cold `tg` (t/s) | RSS end (MiB) | `phys_footprint` end (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5-1.5b` | 391.9 | 0.296 | 0.390 | 1819.6 | 388.7 | **198.5** | 682/704 | 96.50 | 1395.3 | 251.6 |
| `llama3.2-3b` | 541.2 | 0.304 | 0.323 | 867.8 | 839.4 | **203.6** | 704/726 | 73.47 | 2761.7 | 761.5 |
| `qwen2.5-coder-7b` | 632.6 | 0.357 | 0.464 | 394.3 | 1787.5 | **79.4** | 682/704 | 39.29 | 4959.6 | 417.4 |
| `gemma4-e4b` | 896.6 | 0.371 | 0.525 | 887.2 | 879.8 | **344.6** | 682/701 | 37.77 | 5586.3 | 428.8 |

**Comparison against M4 Pro `llama-server` C++ reference** ([`2026-10-21_1522_benchmark_llamaserver_cpp_vs_rust.md`](../output/2026-10-21_1522_benchmark_llamaserver_cpp_vs_rust.md)):
- **HTTP overhead (`/health`, `/tokenize`)**: M1 Max median `/health` is **0.30–0.37 ms** vs **0.196 ms** on M4 Pro (+50% to +89%, reflecting M4's faster single-core P-core clock). `/tokenize` is **0.32–0.53 ms** vs **0.467 ms** on M4 Pro (comparable).
- **Boot time**: Single-process Homebrew `llama-server` boots in **392–897 ms** (model-size dependent), comparable to M4 Pro C++ router boot (**669.86 ms**).
- **Prefix cache reuse (`W4`)**: All 4 models reuse **682–704 cached tokens** (`>96%` of the 701–726 token prompt). On `qwen2.5-coder-7b`, warm TTFT drops from **1,787.6 ms** to **79.4 ms** (**22.5x speedup**). On `gemma4-e4b`, warm TTFT drops from **879.8 ms** to **344.6 ms** (**2.55x**).
- **Anonymous footprint (`phys_footprint`)**: Only **252–762 MiB** of anonymous RAM is consumed per 1.5B–7B model at `-c 8192` with `q8_0` KV cache (the remaining RSS is clean `mmap`ped GGUF pages). With 64 GiB RAM, co-hosting 4–6 models simultaneously remains well below 25 GiB.

### 3.2 U-Space Logprobs Extraction Overhead (`W3`: `logprobs=True, top_logprobs=5`, 160 tokens)

| Model | No-Logprobs (t/s) | With Logprobs (t/s) | Wall Time Delta (%) | Decode `t/s` Delta (%) |
| :--- | :---: | :---: | :---: | :---: |
| `qwen2.5-1.5b` | 115.10 | 108.92 | +5.69% | -5.37% |
| `llama3.2-3b` | 77.57 | 75.13 | +3.06% | -3.15% |
| `qwen2.5-coder-7b` | 40.48 | 39.67 | +1.95% | -1.98% |
| `gemma4-e4b` | 37.56 | 36.41 | +1.30% | -3.04% |

- Across all 4 local models, U-Space `top_logprobs=5` extraction adds only **+1.3% to +5.7%** wall-time overhead on Homebrew `llama-server` (vs **+10.15%** measured on M4 Pro C++ for the 262k-vocabulary `gemma4:26b-a4b`).

### 3.3 Realistic Decontaminated Prompts (`dev42[:5]`: `alpaca:5, 17, 25, 40, 46`, E2 System Framing)

| Model & Config | Mean Latency (s) | Median `p50` (s) | Max (s) | Mean Tokens | Mean Words | Effective `tok/s` | Decode `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5-1.5b` | 2.549 | 2.298 | 4.462 | 288.2 | 190.6 | 113.06 | 115.17 |
| `llama3.2-3b` | 5.065 | 5.630 | 6.778 | 383.6 | 277.8 | 75.74 | 76.76 |
| `qwen2.5-coder-7b` | 6.965 | 5.467 | 11.931 | 275.4 | 200.0 | 39.54 | 40.25 |
| `gemma4-e4b` (default) | 14.024 | 14.011 | 14.077 | 512.0 | 31.0 | 36.51 | 36.79 |
| `gemma4-e4b` (`--reasoning-budget 0`) | **12.833** | — | 13.864 | 475.4 | **213.2** | 37.04 | 37.35 |

**Key behavioral finding reproduced on M1 Max:**
- Running `Huihui-gemma-4-E4B` without `--reasoning-budget 0` reproduced Mode d'Échec #1 documented in [`empirical_learnings.md`](../.agents/skills/moa-research-loop/references/empirical_learnings.md): all 5 prompts hit the 512-token cap inside internal thinking channels (`words_mean = 31`, with **0 visible words** on `alpaca:40` and `alpaca:46`). Passing `--reasoning-budget 0` immediately restored full visible answers (`words_mean = 213.2`, 0 empty responses, latency reduced from 14.02 s to 12.83 s).
- For `qwen2.5-coder-7b` on `dev42[:5]`, mean latency is **6.97 s** (median **5.47 s**, effective **39.5 t/s**) vs **~4.6–5.7 s** (effective **45.0 t/s**) observed for `qwen2.5:7b` E2 routers on M4 Pro (`dev42` full suite) — consistent with the ~12–14% server decode speed delta.

---

## 4. Cold SSD & `mmap` Page-Fault Benchmark (Out-of-Core MoE Implications)

Measured on untouched 5 GiB cold files with `fcntl(F_NOCACHE)` and non-overlapping random chunks; `mmap` faults were verified via `rusage.ru_majflt` (**65,536 / 65,536** major page faults for 1 GiB sequential and **16,384 / 16,384** for 256 MiB random, confirming 0% OS page-cache hits). Reference M4 Pro data comes from [`2026-10-22_0021_analyse_out_of_core_rust.md`](../output/2026-10-22_0021_analyse_out_of_core_rust.md).

| I/O Workload (100% Cold SSD) | This Computer (M1 Max 1 TB SSD) | Reference (M4 Pro SSD) | Delta (M1 Max vs M4 Pro) |
| :--- | :---: | :---: | :---: |
| **`pread` sequential 64 MiB (`F_NOCACHE`)** | **5.77 GiB/s** | 4.09 GiB/s | **+41.1%** |
| **`pread` random 4 MiB, 1 thread (expert slice)** | **3.99 GiB/s** | 3.28 GiB/s | **+21.6%** |
| **`pread` random 4 MiB, 4 threads** | **6.13 GiB/s** | 4.07 GiB/s | **+50.6%** |
| **`pread` random 4 MiB, 8 threads** | **6.08 GiB/s** | 4.11 GiB/s | **+47.9%** |
| **`pread` random 16 KiB (`F_NOCACHE`)** | **0.34 GiB/s** (44 µs) | 0.12 GiB/s (125 µs) | **+183.3%** |
| **`mmap` sequential page faults (16 KiB pages)** | **0.78 GiB/s** (19.59 µs/pg) | 0.70 GiB/s (21.78 µs/pg) | **+11.4%** |
| **`mmap` random page faults (`MADV_RANDOM`)** | 0.14 GiB/s (108.5 µs/pg) | **0.15 GiB/s** (98.6 µs/pg) | -6.7% |
| **`mmap` + `MADV_WILLNEED` prefetch** | **2.37 GiB/s** (6.44 µs/pg) | 1.95 GiB/s (7.83 µs/pg) | **+21.5%** |

**Implications for model loading & out-of-core MoE streaming:**
- Explicit parallel `pread` (4 MiB expert slices) reaches **6.13 GiB/s** on this M1 Max SSD vs **4.11 GiB/s** on M4 Pro (**+49%**), making cold model loads and explicit Rust out-of-core MoE streaming noticeably faster.
- Even more importantly, with **51.8 GiB** Metal working set (vs 37.4 GiB on M4 Pro), a 16 GiB MoE (`gemma4:26b-a4b`), a 20 GiB MoE (`qwen3.6:35b-a3b`), and a 16 GiB dense model (`qwen3.8:27b`) fit far more comfortably in RAM — and two 20 GiB models can even co-reside simultaneously without spilling to SSD.
- The kernel `mmap` fault ceiling (**0.78 GiB/s** sequential, **0.14 GiB/s** random) behaves nearly identically across both machines, confirming that the repository's out-of-core finding (explicit parallel `pread` beats `mmap` faults by **~7.8x** sequentially and **~43x** randomly) holds on M1 Max as well.

---

## 5. Software Environment & Repository Readiness Differences

| Component | This Computer (Current State) | Reference M4 Pro Workstation | Action Needed to Run Full MoA Harness |
| :--- | :--- | :--- | :--- |
| **Python Environment (`.venv`)** | Absent (system Python 3.9.6 only; `uv` installed at `~/.local/bin/uv`) | `.venv` (Python 3.12+ with `google-adk`, `google-genai`, etc.) | Run `uv sync` to provision `.venv` |
| **C++ `llama-server`** | Homebrew `/opt/homebrew/bin/llama-server` (v1.2.0 b13368) | Repo-local `llama.cpp/build/bin/llama-server` | Symlink or set binary path / build `llama.cpp` |
| **Rust `llama-server-rs`** | Not built (`cargo`/`rustc` are installed) | Built (`rust_llama_server/target/release/llama-server-rs`) | Build with `cargo build --release` in `rust_llama_server/` |
| **Repo GGUF Models (`models/gguf/`)** | Empty (0 files) | 20+ GGUF models (`qwen2.5:0.5b/3b/7b`, `gemma3n:e4b`, `gemma4:26b-a4b`, `qwen3.6:35b`, `qwen3.8:27b`) | Symlink `/Users/Mac/models/*.gguf` into `models/gguf/` and/or download missing reference GGUFs |
| **External Local Models Present** | 4 GGUFs (`qwen2.5-1.5b`, `Llama-3.2-3B`, `qwen2.5-coder-7b`, `Huihui-gemma-4-E4B`) + 3 MLX models (`gemma-4-26b-a4b-4bit`, `gemma-4-31b-4bit`, `DeepSeek-R1-Qwen3-8B-8bit`) | Ollama downloads + HF GGUF cache | Note: MLX cache already holds Gemma-4 26B/31B for MLX, but `llama-server` requires GGUF format |
| **Gemini Cloud Judge (`gcloud` ADC)** | Not installed / no ADC credentials | Vertex AI `global` ADC (`gemini-3.8-flash` / `gemini-2.5-pro`) | Authenticate via `gcloud auth application-default login` or use local/deterministic evaluators (`--judge keywords`, `deepswe`) |

---

## 6. Practical Recommendations for This Computer

1. **Leverage the 64 GiB RAM / 51.8 GiB Metal budget**: Unlike the M4 Pro (48 GiB / 37.4 GiB Metal, 17–20 GiB free SSD), this M1 Max can safely run `LLAMA_MODELS_MAX=4..8` for SLM swarms or co-host a 26B–35B MoE alongside a 7B/E4B model with zero swap risk.
2. **Expect ~6% to 15% higher per-token decode latency and ~15% to 40% slower prompt prefill** than M4 Pro reference numbers when budgeting run times (`dev42`, `dev92`, `holdout60`) — scale M4 Pro ETAs by roughly **1.15x** for generation-heavy workloads and **1.25x** for prefill-heavy workloads.
3. **Always pass `-fa on` and `--reasoning-budget 0` (or bounded budget) for Gemma-4 models**: `-fa on` gives +2.4% to +9.5% free decode speed on M1 Max, and bounding/disabling reasoning prevents empty responses under tight token caps.
4. **Keep `LLAMA_SERVER_ENGINE=rust` as a high-value build step**: Since `cargo` is already installed, compiling `llama-server-rs` will cut multi-model CPU overhead and maximize Metal utilization on the 24-core GPU.
