#!/usr/bin/env python3
"""
Benchmark Comparatif Exhaustif : llama.cpp vs Ollama sur Apple Silicon M4 Pro.
----------------------------------------------------------------------------
Mesure rigoureuse sur les mêmes poids GGUF :
1. Engine Throughput (Prompt Processing t/s et Text Generation t/s)
2. API / Server Latency (TTFT, TTLT, Throughput via streaming)
3. Memory Footprint (RSS) et Context Overhead
4. Décomposition du Proxy Tax (Go Wrapper vs Native C++)
"""

import json
import os
import subprocess
import time
import urllib.request
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LLAMA_BENCH_BIN = os.path.join(BASE_DIR, "llama.cpp", "build", "bin", "llama-bench")
LLAMA_SERVER_BIN = os.path.join(BASE_DIR, "llama.cpp", "build", "bin", "llama-server")

MODELS = [
    {
        "name": "qwen2.5:0.5b",
        "tag": "qwen2.5:0.5b",
        "blob": "/Users/julienmiquel/.ollama/models/blobs/sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515",
        "params": "0.49B",
        "size_mb": 379.4,
    },
    {
        "name": "llama3.2:1b",
        "tag": "llama3.2:1b",
        "blob": "/Users/julienmiquel/.ollama/models/blobs/sha256-74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45",
        "params": "1.24B",
        "size_mb": 1259.9,
    },
    {
        "name": "smollm2:1.7b",
        "tag": "smollm2:1.7b",
        "blob": "/Users/julienmiquel/.ollama/models/blobs/sha256-4d2396b16114669389d7555c15a1592aad584750310f648edad5ca8c4eccda17",
        "params": "1.71B",
        "size_mb": 1736.1,
    },
    {
        "name": "qwen2.5:3b",
        "tag": "qwen2.5:3b",
        "blob": "/Users/julienmiquel/.ollama/models/blobs/sha256-5ee4f07cdb9beadbbb293e85803c569b01bd37ed059d2715faa7bb405f31caa6",
        "params": "3.09B",
        "size_mb": 1840.5,
    },
]

PROMPT_512 = (
    "The quick brown fox jumps over the lazy dog. Artificial intelligence and machine learning "
    "are transforming the world of software development and systems engineering. Distributed "
    "consensus algorithms such as Raft and Paxos provide safety and liveness guarantees across "
    "unreliable networks. When evaluating local large language models, inference engines must "
    "balance memory bandwidth, compute capability, and unified memory architectures. "
) * 10  # ~500 tokens


def get_rss_mb(pid: int) -> float:
    try:
        res = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], stdout=subprocess.PIPE, text=True)
        return round(int(res.stdout.strip()) / 1024.0, 1)
    except Exception:
        return 0.0


def benchmark_llama_bench(model_blob: str) -> Dict[str, Any]:
    """Exécute llama-bench en JSON."""
    cmd = [
        LLAMA_BENCH_BIN,
        "-m", model_blob,
        "-p", "512",
        "-n", "128",
        "-r", "3",
        "-ngl", "-1",
        "-o", "json",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out = res.stdout.strip()
    json_start = out.find("[")
    if json_start != -1:
        data = json.loads(out[json_start:])
        pp_item = next((d for d in data if d.get("n_prompt") == 512 and d.get("n_gen") == 0), {})
        tg_item = next((d for d in data if d.get("n_prompt") == 0 and d.get("n_gen") == 128), {})
        return {
            "pp_tps": round(pp_item.get("avg_ts", 0.0), 1),
            "pp_stddev": round(pp_item.get("stddev_ts", 0.0), 1),
            "tg_tps": round(tg_item.get("avg_ts", 0.0), 1),
            "tg_stddev": round(tg_item.get("stddev_ts", 0.0), 1),
        }
    return {"pp_tps": 0.0, "tg_tps": 0.0}


def benchmark_ollama(model_tag: str) -> Dict[str, Any]:
    """Exécute les requêtes sur l'API Ollama en séparant Cold Prompt (sans cache) et Warm Prompt (avec cache KV)."""
    # 1. Warmup
    warmup_payload = {
        "model": model_tag,
        "prompt": "Hello",
        "options": {"num_predict": 5},
        "stream": False,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(warmup_payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    urllib.request.urlopen(req, timeout=60.0)

    # 2. Cold Prompt Evaluation (prompt unique avec sel pour forcer l'évaluation brute de 512 tokens)
    cold_prompt = PROMPT_512 + f" [Seed: {time.time()}]"
    payload_cold = {
        "model": model_tag,
        "prompt": cold_prompt,
        "options": {"num_predict": 128, "temperature": 0.2},
        "stream": True,
    }
    req_cold = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload_cold).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_cold = None
    meta_cold = {}
    with urllib.request.urlopen(req_cold, timeout=120.0) as resp:
        for line in resp:
            if not line:
                continue
            chunk = json.loads(line.decode())
            if ttft_cold is None and chunk.get("response"):
                ttft_cold = time.perf_counter() - t0
            if chunk.get("done"):
                meta_cold = chunk
    ttlt_cold = time.perf_counter() - t0

    cold_p_cnt = meta_cold.get("prompt_eval_count", 1)
    cold_p_dur_s = meta_cold.get("prompt_eval_duration", 1) / 1e9
    cold_pp_tps = cold_p_cnt / cold_p_dur_s if cold_p_dur_s > 0 else 0
    cold_g_cnt = meta_cold.get("eval_count", 1)
    cold_g_dur_s = meta_cold.get("eval_duration", 1) / 1e9
    tg_tps = cold_g_cnt / cold_g_dur_s if cold_g_dur_s > 0 else 0

    # 3. Warm Prompt Evaluation (réutilisation du même prompt exact -> hit KV-cache)
    req_warm = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload_cold).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_warm = None
    meta_warm = {}
    with urllib.request.urlopen(req_warm, timeout=120.0) as resp:
        for line in resp:
            if not line:
                continue
            chunk = json.loads(line.decode())
            if ttft_warm is None and chunk.get("response"):
                ttft_warm = time.perf_counter() - t0
            if chunk.get("done"):
                meta_warm = chunk
    ttlt_warm = time.perf_counter() - t0

    warm_p_cnt = meta_warm.get("prompt_eval_count", 1)
    warm_p_dur_s = meta_warm.get("prompt_eval_duration", 1) / 1e9
    warm_pp_tps = warm_p_cnt / warm_p_dur_s if warm_p_dur_s > 0 else 0

    return {
        "cold_pp_tps": round(cold_pp_tps, 1),
        "warm_pp_tps": round(warm_pp_tps, 1),
        "tg_tps": round(tg_tps, 1),
        "ttft_cold_s": round(ttft_cold or ttlt_cold, 4),
        "ttft_warm_s": round(ttft_warm or ttlt_warm, 4),
        "ttlt_s": round(ttlt_cold, 3),
        "load_duration_ms": round(meta_cold.get("load_duration", 0) / 1e6, 1),
    }


def benchmark_llama_server(model_blob: str, port: int = 8089) -> Dict[str, Any]:
    """Démarre llama-server, attend son initialisation via polling /health, mesure les performances et le stoppe."""
    cmd = [
        LLAMA_SERVER_BIN,
        "-m", model_blob,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", "2048",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Polling d'attente actif jusqu'à ce que le serveur soit prêt (max 15s)
    ready = False
    for _ in range(35):
        time.sleep(0.4)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            pass

    if not ready:
        proc.terminate()
        proc.wait()
        return {"error": "Server failed to start"}

    try:
        # Warmup
        w_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=json.dumps({"prompt": "Hello", "n_predict": 5}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(w_req, timeout=10.0)

        # Mesure RSS
        rss_mb = get_rss_mb(proc.pid)

        # 1. Cold Prompt
        cold_prompt = PROMPT_512 + f" [Seed: {time.time()}]"
        payload_cold = {
            "prompt": cold_prompt,
            "n_predict": 128,
            "temperature": 0.2,
            "stream": True,
        }
        req_cold = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=json.dumps(payload_cold).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        ttft_cold = None
        timings_cold = {}
        with urllib.request.urlopen(req_cold, timeout=30.0) as resp:
            for line in resp:
                line_str = line.decode().strip()
                if not line_str.startswith("data:"):
                    continue
                data_str = line_str[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                chunk = json.loads(data_str)
                if ttft_cold is None and chunk.get("content"):
                    ttft_cold = time.perf_counter() - t0
                if chunk.get("stop"):
                    timings_cold = chunk.get("timings", {})
        ttlt_cold = time.perf_counter() - t0

        # 2. Warm Prompt (KV cache hit)
        req_warm = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=json.dumps(payload_cold).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        ttft_warm = None
        timings_warm = {}
        with urllib.request.urlopen(req_warm, timeout=30.0) as resp:
            for line in resp:
                line_str = line.decode().strip()
                if not line_str.startswith("data:"):
                    continue
                data_str = line_str[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                chunk = json.loads(data_str)
                if ttft_warm is None and chunk.get("content"):
                    ttft_warm = time.perf_counter() - t0
                if chunk.get("stop"):
                    timings_warm = chunk.get("timings", {})
        ttlt_warm = time.perf_counter() - t0

        cold_pp = timings_cold.get("prompt_per_second", 0.0)
        warm_pp = timings_warm.get("prompt_per_second", 0.0)
        tg = timings_cold.get("predicted_per_second", 0.0)

        return {
            "cold_pp_tps": round(cold_pp, 1),
            "warm_pp_tps": round(warm_pp, 1),
            "tg_tps": round(tg, 1),
            "ttft_cold_s": round(ttft_cold or ttlt_cold, 4),
            "ttft_warm_s": round(ttft_warm or ttlt_warm, 4),
            "ttlt_s": round(ttlt_cold, 3),
            "rss_mb": rss_mb,
        }
    finally:
        proc.terminate()
        proc.wait()


def main():
    print("=" * 70)
    print("🚀 DÉMARRAGE DU BENCHMARK COMPARATIF : LLAMA.CPP vs OLLAMA")
    print("Plateforme : Apple M4 Pro (Metal 4, Unified Memory)")
    print("=" * 70)

    results = []

    for m in MODELS:
        print(f"\n--- Modèle : {m['name']} ({m['params']}, {m['size_mb']} MB) ---")

        # 1. llama-bench (moteur brut)
        print(" [1/3] Exécution de llama-bench (moteur natif C++)...")
        lb_res = benchmark_llama_bench(m["blob"])
        print(f"       -> llama-bench : PP = {lb_res['pp_tps']} t/s | TG = {lb_res['tg_tps']} t/s")

        # 2. Ollama API (Go daemon + llama.cpp runner)
        print(f" [2/3] Exécution d'Ollama API ({m['tag']})...")
        ol_res = benchmark_ollama(m["tag"])
        print(f"       -> Ollama API  : Cold PP = {ol_res['cold_pp_tps']} t/s | Warm PP = {ol_res['warm_pp_tps']} t/s | TG = {ol_res['tg_tps']} t/s | TTFT = {ol_res['ttft_cold_s']}s")

        # 3. llama-server (HTTP natif C++)
        print(" [3/3] Exécution de llama-server (HTTP natif C++)...")
        ls_res = benchmark_llama_server(m["blob"], port=8099)
        print(f"       -> llama-server: Cold PP = {ls_res.get('cold_pp_tps')} t/s | Warm PP = {ls_res.get('warm_pp_tps')} t/s | TG = {ls_res.get('tg_tps')} t/s | TTFT = {ls_res.get('ttft_cold_s')}s | RSS = {ls_res.get('rss_mb')} MB")

        results.append({
            "model": m,
            "llama_bench": lb_res,
            "ollama": ol_res,
            "llama_server": ls_res,
        })

    # Sauvegarde des résultats bruts
    json_path = os.path.join(OUTPUT_DIR, "benchmark_llama_vs_ollama_raw.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Résultats bruts sauvegardés dans : {json_path}")


if __name__ == "__main__":
    main()
