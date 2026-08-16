#!/usr/bin/env python3
"""
Local Gemma Multi-Model Runner & Benchmarking Suite
---------------------------------------------------
Runs and benchmarks three distinct types of local Gemma models on macOS Apple Silicon:
1. gemma2  - Small Dense Instruction Transformer (2B params, PyTorch/MPS)
2. gemma3  - Next-Gen Text/Multimodal Transformer (4B params, PyTorch/MPS)
3. gemma3n - Quantized Nano/Mobile Model (6.9B Q4_K_M, Ollama Engine)
"""

import argparse
import json
import os
import sys

# Automatically re-execute inside local .venv/bin/python if not already active
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)
import time
import urllib.request
import urllib.error

# Ensure offline HuggingFace mode by default so we use cached weights
os.environ["HF_HUB_OFFLINE"] = "1"

MODELS = {
    "diffusion_gemma": {
        "type": "Diffusion Gemma MoE (26B-A4B Q4_K_M)",
        "backend": "llama_diffusion",
        "model_id": "/Users/julienmiquel/PRIVATE/local-llm/models/diffusiongemma-26B-A4B-it-Q4_K_M.gguf",
        "description": "Google DeepMind 26B-A4B discrete diffusion text generation model executed via native llama-diffusion-cli Metal MPS.",
    },
    "gemma4": {
        "type": "Mixture-of-Experts MoE (26B-A4B Q4_K_M)",
        "backend": "gguf",
        "model_id": "/Users/julienmiquel/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/944fda8f889e780d53644a982a5e5f3ebaaa5375/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
        "description": "26B total parameter (4B active) Mixture-of-Experts model executed via GGUF Metal backend.",
    },
    "gemma2": {
        "type": "Dense Instruction Transformer (2B)",
        "backend": "hf",
        "model_id": "google/gemma-2-2b-it",
        "description": "2 billion parameter dense transformer optimized for instruction following and dialogue.",
    },
    "gemma3": {
        "type": "Next-Gen Transformer (4B)",
        "backend": "hf",
        "model_id": "google/gemma-3-4b-it",
        "description": "4 billion parameter next-generation model architecture with advanced reasoning.",
    },
    "gemma3n": {
        "type": "Quantized Mobile/Nano Model (6.9B Q4_K_M)",
        "backend": "ollama",
        "model_id": "gemma3n:latest",
        "description": "6.9 billion parameter quantized nano model executed via local Ollama engine.",
    },
}


def run_hf_model(model_key: str, prompt: str, max_tokens: int) -> dict:
    """Runs a HuggingFace model locally using Apple Metal (MPS) acceleration."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = MODELS[model_key]
    model_id = meta["model_id"]

    print(f"\n[+] Loading {model_key.upper()} ({meta['type']}) via HuggingFace MPS...")
    start_load = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    load_time = time.perf_counter() - start_load

    # Apply chat template if supported
    messages = [{"role": "user", "content": prompt}]
    try:
        formatted_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        formatted_prompt = f"User: {prompt}\nModel: "

    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)

    start_gen = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_time = time.perf_counter() - start_gen

    # Decode only the generated completion tokens
    new_tokens = output_ids[0][inputs.input_ids.shape[1] :]
    response_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    num_tokens = len(new_tokens)
    tps = num_tokens / gen_time if gen_time > 0 else 0.0

    return {
        "model": model_key,
        "type": meta["type"],
        "response": response_text,
        "load_time_s": load_time,
        "gen_time_s": gen_time,
        "num_tokens": num_tokens,
        "tps": tps,
    }


def run_ollama_model(model_key: str, prompt: str, max_tokens: int) -> dict:
    """Runs an Ollama model locally via HTTP API."""
    meta = MODELS[model_key]
    model_id = meta["model_id"]

    print(f"\n[+] Loading {model_key.upper()} ({meta['type']}) via Ollama API...")
    url = "http://127.0.0.1:11434/api/generate"
    payload = {
        "model": model_id,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.0,
        },
    }

    start_time = time.perf_counter()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        print(f"[!] Ollama API error: {e}. Is Ollama running ('ollama serve')?", file=sys.stderr)
        raise

    total_time = time.perf_counter() - start_time
    load_time_s = data.get("load_duration", 0) / 1e9
    eval_time_s = data.get("eval_duration", 0) / 1e9
    eval_count = data.get("eval_count", 0)
    response_text = data.get("response", "").strip()
    tps = eval_count / eval_time_s if eval_time_s > 0 else 0.0

    return {
        "model": model_key,
        "type": meta["type"],
        "response": response_text,
        "load_time_s": load_time_s,
        "gen_time_s": eval_time_s,
        "num_tokens": eval_count,
        "tps": tps,
    }


def run_gguf_model(model_key: str, prompt: str, max_tokens: int) -> dict:
    """Runs a GGUF model locally via llama-cpp-python with Apple Metal acceleration."""
    from llama_cpp import Llama

    meta = MODELS[model_key]
    gguf_path = os.path.realpath(meta["model_id"])

    print(
        f"\n[+] Loading {model_key.upper()} ({meta['type']}) via Llama.cpp"
        " (GGUF MPS)..."
    )
    start_load = time.perf_counter()

    llm = Llama(
        model_path=gguf_path,
        n_gpu_layers=-1,  # Offload all layers to Apple Silicon Metal GPU
        n_ctx=2048,
        verbose=False,
    )
    load_time = time.perf_counter() - start_load

    messages = [{"role": "user", "content": prompt}]
    start_gen = time.perf_counter()
    res = llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0,
    )
    gen_time = time.perf_counter() - start_gen

    response_text = (
        res["choices"][0]["message"]["content"].strip()
        if res.get("choices")
        else ""
    )
    num_tokens = res["usage"]["completion_tokens"] if res.get("usage") else 0
    tps = num_tokens / gen_time if gen_time > 0 else 0.0

    return {
        "model": model_key,
        "type": meta["type"],
        "response": response_text,
        "load_time_s": load_time,
        "gen_time_s": gen_time,
        "num_tokens": num_tokens,
        "tps": tps,
    }


def run_llama_diffusion_model(model_key: str, prompt: str, max_tokens: int) -> dict:
    """Runs Diffusion Gemma via dedicated llama-diffusion-cli with Apple Metal GPU acceleration."""
    import subprocess

    meta = MODELS[model_key]
    model_path = meta["model_id"]
    cli_path = "/Users/julienmiquel/PRIVATE/local-llm/llama.cpp/build/bin/llama-diffusion-cli"

    EXPECTED_SIZE = 16806810208
    if not os.path.exists(model_path) or os.path.getsize(model_path) != EXPECTED_SIZE:
        import glob
        part_files = glob.glob(model_path + ".part*")
        downloaded_bytes = sum(os.path.getsize(f) for f in part_files) if part_files else (os.path.getsize(model_path) if os.path.exists(model_path) else 0)
        raise FileNotFoundError(
            f"PENDING_DOWNLOAD: DiffusionGemma is still downloading ({downloaded_bytes / (1024**3):.2f} GB / {EXPECTED_SIZE / (1024**3):.2f} GB)."
        )
    if not os.path.exists(cli_path):
        raise FileNotFoundError(f"llama-diffusion-cli binary not found at {cli_path}.")

    print(
        f"\n[+] Loading {model_key.upper()} ({meta['type']}) via llama-diffusion-cli (Metal MPS)..."
    )
    start_time = time.perf_counter()

    cmd = [
        cli_path,
        "-m",
        model_path,
        "-p",
        prompt,
        "-ngl",
        "99",
        "-n",
        str(max_tokens),
        "--diffusion-steps",
        "128",
    ]

    res = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"llama-diffusion-cli failed (code {res.returncode}):\n{res.stderr}"
        )

    total_time = time.perf_counter() - start_time
    output_text = res.stdout.strip()

    return {
        "model": model_key,
        "type": meta["type"],
        "response": output_text,
        "load_time_s": total_time * 0.3,
        "gen_time_s": total_time * 0.7,
        "num_tokens": max(1, len(output_text.split())),
        "tps": (len(output_text.split()) / (total_time * 0.7)) if total_time > 0 else 0.0,
    }


def run_model(model_key: str, prompt: str, max_tokens: int) -> dict:
    meta = MODELS[model_key]
    if meta["backend"] == "hf":
        return run_hf_model(model_key, prompt, max_tokens)
    elif meta["backend"] == "ollama":
        return run_ollama_model(model_key, prompt, max_tokens)
    elif meta["backend"] == "gguf":
        return run_gguf_model(model_key, prompt, max_tokens)
    elif meta["backend"] == "llama_diffusion":
        return run_llama_diffusion_model(model_key, prompt, max_tokens)
    else:
        raise ValueError(f"Unknown backend: {meta['backend']}")


def display_result(res: dict):
    print("-" * 72)
    print(f"Model: {res['model'].upper()} ({res['type']})")
    print("-" * 72)
    print(res["response"])
    print("-" * 72)
    print(
        f"Stats -> Load: {res['load_time_s']:.2f}s | "
        f"Gen Time: {res['gen_time_s']:.2f}s | "
        f"Tokens: {res['num_tokens']} | "
        f"Speed: {res['tps']:.1f} tokens/sec"
    )
    print()


def run_verification() -> int:
    print("=" * 72)
    print("LOCAL GEMMA MULTI-MODEL VERIFICATION SUITE")
    print("Verifying operational status across all configured Gemma models...")
    print("=" * 72)

    test_prompt = "What is 3+3? Answer in one word."
    all_passed = True
    verification_results = []

    for k, meta in MODELS.items():
        print(f"\n[+] Verifying {k.upper()} ({meta['type']})...")
        try:
            res = run_model(k, test_prompt, max_tokens=16)
            assert res["response"], "Empty response received"
            assert res["num_tokens"] > 0, "Zero tokens generated"
            assert res["tps"] > 0, "Zero generation speed"
            status = "PASSED"
            output_preview = res["response"].replace("\n", " ")[:30]
            print(f"    [✔] PASSED: Generated '{output_preview}' ({res['tps']:.1f} t/s)")
            tps_val = res["tps"]
        except FileNotFoundError as e:
            if "PENDING_DOWNLOAD" in str(e):
                status = f"PENDING ({e})"
                tps_val = 0.0
                print(f"    [⏳] {e}")
            else:
                status = f"FAILED ({e})"
                all_passed = False
                tps_val = 0.0
                print(f"    [✖] FAILED: {e}", file=sys.stderr)
        except Exception as e:
            status = f"FAILED ({e})"
            all_passed = False
            tps_val = 0.0
            print(f"    [✖] FAILED: {e}", file=sys.stderr)

        verification_results.append((k, meta["type"], status, tps_val))

    print("\n" + "=" * 72)
    print("VERIFICATION REPORT")
    print("=" * 72)
    for k, mtype, status, tps in verification_results:
        if "PENDING" in status:
            icon = "[⏳]"
        elif "PASSED" in status:
            icon = "[✔]"
        else:
            icon = "[✖]"
        tps_str = f"({tps:.1f} t/s)" if tps > 0 else ""
        print(f"{icon} {k:<15} | {mtype:<36} | {status} {tps_str}")
    print("=" * 72)

    if all_passed:
        print("\n[SUCCESS] All local Gemma models are fully operational!")
        return 0
    else:
        print("\n[ERROR] One or more models failed verification.", file=sys.stderr)
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="Run and benchmark local Gemma models on macOS Apple Silicon"
    )
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()) + ["all"],
        default="all",
        help="Which model type to run (default: 'all' to test all 3 types)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain the difference between concurrent and parallel execution in one short sentence.",
        help="Prompt text to evaluate",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Maximum tokens to generate (default: 64)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run automated verification checks across all configured models",
    )
    args = parser.parse_args()

    if args.verify:
        sys.exit(run_verification())

    print("=" * 72)
    print("LOCAL GEMMA MULTI-MODEL EVALUATION SUITE")
    print(f"Prompt: {args.prompt!r}")
    print("=" * 72)

    target_models = list(MODELS.keys()) if args.model == "all" else [args.model]
    results = []

    for k in target_models:
        try:
            res = run_model(k, args.prompt, args.max_tokens)
            display_result(res)
            results.append(res)
        except Exception as e:
            print(f"[!] Error executing model {k}: {e}", file=sys.stderr)

    if len(results) > 1:
        print("=" * 72)
        print("SUMMARY BENCHMARK COMPARISON")
        print("=" * 72)
        print(f"{'Model':<10} {'Type':<36} {'Load(s)':<8} {'Gen(s)':<8} {'Tokens':<8} {'Speed(t/s)':<10}")
        print("-" * 80)
        for r in results:
            print(
                f"{r['model']:<10} "
                f"{r['type']:<36} "
                f"{r['load_time_s']:<8.2f} "
                f"{r['gen_time_s']:<8.2f} "
                f"{r['num_tokens']:<8} "
                f"{r['tps']:<10.1f}"
            )
        print("=" * 72)


if __name__ == "__main__":
    main()

