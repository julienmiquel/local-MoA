#!/usr/bin/env python3
"""Vérification U-Space v8 : parité serveur ↔ Python, logprobs SSE, porte native, débit, micro-bench Python."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path("/Users/julienmiquel/PRIVATE/local-llm")
sys.path.insert(0, str(REPO))
BASE = "http://127.0.0.1:8099"
MODEL = "gemma4:26b-a4b"
OUT = Path([a for a in sys.argv[1:] if not a.startswith("--")][0]) if len([a for a in sys.argv[1:] if not a.startswith("--")]) else Path("/tmp/uspace_v8_results.json")

from local_llm_adk.inference.uspace_signals import compute_uspace_signals, get_uspace_basis, _resolve_gguf_path  # noqa: E402


def post(payload: dict, stream: bool = False):
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        if not stream:
            return json.loads(resp.read().decode()), time.perf_counter() - t0
        chunks = []
        for line in resp:
            line = line.decode("utf-8", errors="replace").strip()
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                chunks.append(json.loads(line[5:].strip()))
        return chunks, time.perf_counter() - t0


results: dict = {}
PROMPT = "Explain in about 150 words why the sky is blue and what Rayleigh scattering is."

# ---------------------------------------------------------------- 1. parity (non-stream)
print("== 1. non-stream: logprobs + uspace (server) vs Python compute_uspace_signals ==")
data, dt = post({"model": MODEL, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 160, "temperature": 0,
                 "logprobs": True, "top_logprobs": 20, "uspace": True})
srv = data["uspace"]
lp = data["choices"][0]["logprobs"]
text = data["choices"][0]["message"]["content"]
py = compute_uspace_signals(lp, model=MODEL, response_text=text, prompt_text=PROMPT, finish_reason=data["choices"][0]["finish_reason"]).to_dict()
keys = ["a_cone", "ulens", "ulens_debiased", "predictive_entropy", "max_entropy", "p95_entropy", "mean_nll", "deepconf",
        "self_certainty", "msp", "focal_numeric_max_entropy", "focal_numeric_mean_entropy", "peak_entropy_token_idx"]
parity = {}
for k in keys:
    a, b = float(srv[k]), float(py[k])
    parity[k] = {"server": a, "python": b, "abs_diff": abs(a - b)}
# Le serveur renvoie le cône géométrique brut ; Python ajoute +1.0 à `incompleteness` quand la réponse est
# tronquée (`abrupt_truncation`, règle textuelle conservée côté Python) : comparer la valeur brute.
trunc_adj = 1.0 if "abrupt_truncation" in py.get("anomaly_flags", []) else 0.0
for cat in ("ambiguity", "incompleteness", "conflicting_evidence", "general_uncertainty"):
    a, b = float(srv["shares"][cat]), float(py["shares"][cat])
    parity[f"shares.{cat}"] = {"server": a, "python": b, "abs_diff": abs(a - b)}
    a, b = float(srv["centered_cone_scores"][cat]), float(py["centered_cone_scores"][cat]) - (trunc_adj if cat == "incompleteness" else 0.0)
    parity[f"centered.{cat}"] = {"server": a, "python": b, "abs_diff": abs(a - b)}
results["python_anomaly_flags"] = py.get("anomaly_flags", [])
parity["dominant_category"] = {"server": srv["dominant_category"], "python": py["dominant_category"],
                               "abs_diff": 0.0 if srv["dominant_category"] == py["dominant_category"] else 1.0}
max_diff = max(v["abs_diff"] for v in parity.values())
n_tok = srv["n_tokens"]
print(f"  tokens={n_tok} server n_tokens={srv['n_tokens']} python n_tokens={py['n_tokens']} basis={srv.get('basis')} py_basis={py['basis_source']}")
for k, v in parity.items():
    flag = "" if v["abs_diff"] <= 2e-3 else "  <-- DIFF"
    print(f"  {k:36s} server={v['server']!s:>12} python={v['python']!s:>12} |d|={v['abs_diff']:.5f}{flag}")
print(f"  max |diff| = {max_diff:.5f}  ; server compute_us={srv['compute_us']} µs for {n_tok} tokens  ({srv['compute_us']/max(1,n_tok):.2f} µs/token)")
results["parity"] = {"n_tokens": n_tok, "max_abs_diff": max_diff, "fields": parity, "server_compute_us": srv["compute_us"],
                     "server_basis": srv.get("basis"), "python_basis_source": py["basis_source"], "wall_s": dt,
                     "logprobs_json_bytes": len(json.dumps(lp))}
basis = get_uspace_basis(MODEL)
results["python_basis"] = {"gguf": _resolve_gguf_path(MODEL), "source": getattr(basis, "source", None),
                           "from_cache": getattr(basis, "from_cache", None), "build_ms": getattr(basis, "build_ms", None),
                           "anchor_pole_stats": getattr(basis, "anchor_pole_stats", None)}
print(f"  python basis: {results['python_basis']}")

if "--parity-only" in sys.argv:
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False)); print(f"saved {OUT}"); sys.exit(0)

# ---------------------------------------------------------------- 2. streaming logprobs
print("== 2. streaming: SSE chunks carry choices[0].logprobs.content ==")
chunks, dt = post({"model": MODEL, "messages": [{"role": "user", "content": "Count from one to twelve in words."}], "max_tokens": 40,
                   "temperature": 0, "logprobs": True, "top_logprobs": 5, "uspace": True, "stream": True}, stream=True)
n_lp = 0
n_content = 0
for c in chunks:
    ch = (c.get("choices") or [{}])[0]
    lpc = (ch.get("logprobs") or {}).get("content") if isinstance(ch.get("logprobs"), dict) else None
    if lpc:
        n_lp += len(lpc)
        assert all(len(e.get("top_logprobs", [])) == 5 for e in lpc), "top_logprobs count != 5"
    if (ch.get("delta") or {}).get("content"):
        n_content += 1
final = chunks[-1]
print(f"  chunks={len(chunks)} content_chunks={n_content} logprob_entries={n_lp} final.finish={final['choices'][0]['finish_reason']} "
      f"final.uspace.n_tokens={(final.get('uspace') or {}).get('n_tokens')} usage={final.get('usage')}")
assert n_lp == final["usage"]["completion_tokens"], f"logprob entries {n_lp} != completion_tokens {final['usage']['completion_tokens']}"
results["streaming"] = {"chunks": len(chunks), "logprob_entries": n_lp, "completion_tokens": final["usage"]["completion_tokens"],
                        "final_has_uspace": isinstance(final.get("uspace"), dict)}

# ---------------------------------------------------------------- 3. native gate
print("== 3. native uspace_gate: external_info_need on a real-time question ==")
data, dt = post({"model": MODEL, "messages": [{"role": "user", "content": "What is the exact Bitcoin price in USD right now, this minute? Answer with the number."}],
                 "max_tokens": 200, "temperature": 0, "uspace_gate": True})
us = data["uspace"]
print(f"  finish_reason={data['choices'][0]['finish_reason']} early_stop={data.get('early_stop_reason')} tokens={us['n_tokens']} wall={dt:.2f}s")
for cp in us["checkpoints"]:
    print(f"    checkpoint n={cp['n']:>3} ulens_d={cp['ulens_debiased']:.4f} w32={cp['window32_entropy']:.4f} cue={cp['cue']!r} -> {cp['decision']}")
print(f"  text: {data['choices'][0]['message']['content'][:160]!r}")
results["gate"] = {"finish_reason": data["choices"][0]["finish_reason"], "early_stop_reason": data.get("early_stop_reason"),
                   "n_tokens": us["n_tokens"], "checkpoints": us["checkpoints"], "wall_s": dt}

# ---------------------------------------------------------------- 4. decode throughput with logprobs (sampler cost)
print("== 4. decode throughput: plain vs logprobs(20)+uspace vs uspace-only (256 tokens, same prompt) ==")
tp = {}
for label, extra in (("plain", {}), ("logprobs20_uspace", {"logprobs": True, "top_logprobs": 20, "uspace": True}), ("uspace_only", {"uspace": True})):
    best = 0.0
    for _ in range(2):
        d, _dt = post({"model": MODEL, "messages": [{"role": "user", "content": "Write a long, detailed essay about the history of the Roman Empire."}],
                       "max_tokens": 256, "temperature": 0, "cache_prompt": False, **extra})
        best = max(best, d["timings"]["predicted_per_second"])
    tp[label] = {"predicted_per_second": best, "predicted_n": d["timings"]["predicted_n"],
                 "compute_us": (d.get("uspace") or {}).get("compute_us")}
    print(f"  {label:20s} tg = {best:6.2f} tok/s  (n={d['timings']['predicted_n']}, uspace compute_us={(d.get('uspace') or {}).get('compute_us')})")
results["throughput"] = tp

# ---------------------------------------------------------------- 5. Python micro-benchmark (old vs new compute_uspace_signals)
print("== 5. Python compute_uspace_signals: v0 (per-token loop) vs v8 (vectorised) on the 160-token payload ==")
spec = importlib.util.spec_from_file_location("uspace_signals_v0", "/Users/julienmiquel/.gemini/jetski/brain/ad447d32-d4e0-4c7b-b4a7-bf04713073e2/scratch/uspace_baseline/uspace_signals_v0.py")
v0 = importlib.util.module_from_spec(spec)
sys.modules["uspace_signals_v0"] = v0  # Python 3.14 : les dataclasses exigent le module dans sys.modules
spec.loader.exec_module(v0)  # type: ignore[union-attr]
def bench(fn, n=20):
    fn()  # warm (basis load)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000.0
t_v0 = bench(lambda: v0.compute_uspace_signals(lp, model=MODEL, response_text=text, prompt_text=PROMPT))
t_v8 = bench(lambda: compute_uspace_signals(lp, model=MODEL, response_text=text, prompt_text=PROMPT))
r0 = v0.compute_uspace_signals(lp, model=MODEL, response_text=text, prompt_text=PROMPT).to_dict()
r8 = compute_uspace_signals(lp, model=MODEL, response_text=text, prompt_text=PROMPT).to_dict()
v0_vs_v8 = max(abs(float(r0[k]) - float(r8[k])) for k in keys)
# cold-start of the basis: v0 parses the GGUF every time; v8 reads the .usp4 cache
t0 = time.perf_counter(); v0.GGUFUSpaceBasis(_resolve_gguf_path(MODEL)); cold_v0 = (time.perf_counter() - t0) * 1000
from local_llm_adk.inference import uspace_signals as u8
t0 = time.perf_counter(); u8.GGUFUSpaceBasis(_resolve_gguf_path(MODEL)); cold_v8 = (time.perf_counter() - t0) * 1000
print(f"  compute: v0 = {t_v0:.2f} ms  v8 = {t_v8:.2f} ms  (x{t_v0/max(t_v8,1e-9):.1f}) ; max|v0-v8| = {v0_vs_v8:.5f}")
print(f"  basis cold start: v0 = {cold_v0:.0f} ms  v8 (.usp4 cache) = {cold_v8:.1f} ms")
results["python_bench"] = {"tokens": n_tok, "v0_ms": t_v0, "v8_ms": t_v8, "speedup": t_v0 / max(t_v8, 1e-9), "max_abs_diff_v0_v8": v0_vs_v8,
                           "basis_cold_v0_ms": cold_v0, "basis_cold_v8_ms": cold_v8}

OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))
print(f"saved {OUT}")
