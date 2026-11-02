#!/usr/bin/env python3
"""Server-side A/B of -ub (micro-batch) on prefill: starts llamaserver.rust with each -ub value, sends the same
~3k-token prompt (cache_prompt=false) three times, reports prompt_ms / prompt_per_second / predicted_per_second.
Usage: server_ub_ab.py [--model gemma4:26b-a4b] [--ubs 512,1024,2048] [--port 8099] [--prompt-chars 12000]
"""
from __future__ import annotations

import argparse
import http.client
import json
import signal
import statistics
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve()
RS_ROOT = HERE.parents[1]
REPO_ROOT = HERE.parents[2]


def http_json(port: int, method: str, path: str, body: dict | None = None, timeout: float = 600.0) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request(method, path, body=json.dumps(body).encode() if body is not None else None,
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = json.loads(resp.read().decode("utf-8", errors="replace"))
    conn.close()
    return data


def wait_health(port: int, timeout_s: float = 60.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if http_json(port, "GET", "/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    raise RuntimeError("server not healthy")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="gemma4:26b-a4b")
    p.add_argument("--ubs", default="512,1024,2048")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--prompt-chars", type=int, default=12000)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--prose", type=Path, default=REPO_ROOT / "models" / "gguf" / "_climb" / "texts" / "wiki_test_prose.txt")
    a = p.parse_args()
    text = a.prose.read_text(encoding="utf-8", errors="replace")[: a.prompt_chars]
    prompt = "Summarize the following text in 3 bullet points:\n\n" + text
    results = {}
    for ub in [int(x) for x in a.ubs.split(",")]:
        cmd = [str(RS_ROOT / "target" / "release" / "llama-server-rs"), "--models-dir", str(REPO_ROOT / "models" / "gguf"),
               "--port", str(a.port), "-ngl", "99", "-c", "8192", "-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
               "-b", "2048", "-ub", str(ub)]
        log = open(f"/tmp/rs_ub_{ub}.log", "w")
        srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(a.port)
            pm, pps, tps, ctx_over = [], [], [], None
            for i in range(a.reps + 1):  # first call loads the model (discarded)
                r = http_json(a.port, "POST", "/v1/chat/completions",
                              {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens,
                               "temperature": 0, "cache_prompt": False})
                t = r.get("timings", {})
                if i == 0:
                    continue
                pm.append(t["prompt_ms"]); pps.append(t["prompt_per_second"]); tps.append(t["predicted_per_second"])
            e = http_json(a.port, "GET", "/v1/engine")
            m = (e.get("models") or [{}])[0]
            ctx_over = m.get("ctx_overhead_mib")
            results[ub] = {"prompt_n": t.get("prompt_n"), "prompt_ms_median": statistics.median(pm),
                           "prompt_tok_s_median": statistics.median(pps), "predicted_tok_s_median": statistics.median(tps),
                           "ctx_overhead_mib": ctx_over}
            print(f"-ub {ub:5d}: prompt_n={t.get('prompt_n')} prompt {statistics.median(pm):.0f} ms "
                  f"({statistics.median(pps):.1f} tok/s), decode {statistics.median(tps):.1f} tok/s, ctx_overhead {ctx_over} MiB")
        finally:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=20)
            except subprocess.TimeoutExpired:
                srv.kill()
            log.close()
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
