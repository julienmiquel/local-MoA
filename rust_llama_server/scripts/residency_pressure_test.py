#!/usr/bin/env python3
"""Metal residency pressure test for llamaserver.rust v7 (option 1 of the implementation plan).

Modes : on          — llama.cpp default (MTLResidencySet, pinned while active + 180 s)
        off         — --metal-residency off (weights evictable)
        lazy        — --lazy-experts (= residency off + --mlock-hot : hot tensors pinned, experts evictable)
        keepalive30 — --metal-residency-keep-alive 30 (pinned while active + 30 s idle)

Protocol: start the server on a spare port with the mode's flags; warm request (loads the model); snapshot
/v1/engine (wired_mib, footprint_mib, weights_resident_pct); for keepalive30 wait for the timer to expire; apply
REAL memory pressure with `memory_pressure -l warn` (killed after --pressure-seconds, memory released) while
sampling /v1/engine and vm.swapusage every 5 s; then a post-pressure request measuring TTFT, tok/s over the first
32 tokens, steady-state tok/s and page-ins. One JSON document per run in output/ (repo naming rule).

Safety: refuses to run below --min-free-gb of disk (swap files grow on the data volume) or when other
llama processes are alive; `critical` level only with --critical.
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve()
RS_ROOT = HERE.parents[1]
REPO_ROOT = HERE.parents[2]
OUTPUT_DIR = REPO_ROOT / "output"
GB = 1000 ** 3

MODE_FLAGS: Dict[str, List[str]] = {
    "on": [],
    "off": ["--metal-residency", "off"],
    "lazy": ["--lazy-experts"],
    "keepalive30": ["--metal-residency-keep-alive", "30"],
}


def sh(cmd: List[str]) -> str:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout


def swap_usage() -> Dict[str, float]:
    out = sh(["sysctl", "-n", "vm.swapusage"])
    vals = {k: float(v) for k, v in re.findall(r"(total|used|free)\s*=\s*([\d.]+)M", out)}
    return {f"swap_{k}_mib": v for k, v in vals.items()}


def http_json(port: int, method: str, path: str, body: Optional[dict] = None, timeout: float = 600.0) -> Any:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return json.loads(data.decode("utf-8", errors="replace"))


def engine_snapshot(port: int) -> Dict[str, Any]:
    e = http_json(port, "GET", "/v1/engine")
    m = (e.get("models") or [{}])[0]
    snap = {
        "t": time.time(),
        "wired_mib": e.get("wired_mib"), "footprint_mib": e.get("footprint_mib"), "resident_mib": e.get("resident_mib"),
        "pageins": e.get("pageins"), "weights_resident_pct": m.get("weights_resident_pct"),
        "hot_locked_mib": m.get("hot_locked_mib"), "metal_residency": e.get("metal_residency"),
        "residency_keep_alive_s": e.get("residency_keep_alive_s"),
    }
    snap.update(swap_usage())
    return snap


def chat_stream(port: int, model: str, prompt: str, max_tokens: int) -> Dict[str, Any]:
    """Streaming request; returns TTFT, tok/s over the first 32 deltas, server timings and rust_engine block."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "seed": 42, "stream": True, "cache_prompt": False}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900.0)
    t0 = time.time()
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    t_first = None
    t_32 = None
    n_delta = 0
    final: Dict[str, Any] = {}
    buf = b""
    while True:
        chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            evt, buf = buf.split(b"\n\n", 1)
            line = evt.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            try:
                obj = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or [{}]
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                n_delta += 1
                now = time.time()
                if t_first is None:
                    t_first = now
                if n_delta == 32:
                    t_32 = now
            if "timings" in obj:
                final = obj
    t_end = time.time()
    conn.close()
    timings = final.get("timings") or {}
    eng = final.get("rust_engine") or {}
    return {
        "ttft_s": round((t_first - t0), 3) if t_first else None,
        "first32_tok_s": round(31 / (t_32 - t_first), 2) if (t_first and t_32 and t_32 > t_first) else None,
        "wall_s": round(t_end - t0, 3),
        "n_deltas": n_delta,
        "prompt_ms": timings.get("prompt_ms"), "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_tok_s": round(timings["predicted_n"] / (timings["predicted_ms"] / 1000.0), 2)
        if timings.get("predicted_ms") else None,
        "pageins": eng.get("pageins"), "footprint_mib": eng.get("footprint_mib"), "wired_mib": eng.get("wired_mib"),
        "load": eng.get("load"),
    }


def wait_health(port: int, timeout_s: float = 60.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if http_json(port, "GET", "/health", timeout=2.0).get("status") == "ok":
                return
        except Exception:  # noqa: BLE001 - server still starting
            time.sleep(0.5)
    raise RuntimeError("server did not become healthy")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=sorted(MODE_FLAGS))
    p.add_argument("model", nargs="?", default="gemma4:26b-a4b")
    p.add_argument("port", nargs="?", type=int, default=8099)
    p.add_argument("--server-bin", type=Path, default=RS_ROOT / "target" / "release" / "llama-server-rs")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models" / "gguf")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--pressure-seconds", type=int, default=30)
    p.add_argument("--critical", action="store_true", help="use memory_pressure -l critical instead of warn")
    p.add_argument("--percent-free", type=int, default=0, help="alternative: memory_pressure -p N (allocate until N %% free)")
    p.add_argument("--warm-tokens", type=int, default=128)
    p.add_argument("--post-tokens", type=int, default=128)
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--allow-busy", action="store_true")
    a = p.parse_args()

    free = shutil.disk_usage(REPO_ROOT).free / GB
    if free < a.min_free_gb:
        sys.exit(f"free disk {free:.1f} GB < {a.min_free_gb} GB: swap growth under pressure is unsafe")
    procs = [ln for ln in sh(["pgrep", "-fl", "llama-server|llama-bench|llama-perplexity"]).splitlines() if ln.strip()]
    if procs and not a.allow_busy:
        sys.exit("other llama processes are running:\n  " + "\n  ".join(procs))
    if not a.server_bin.exists():
        sys.exit(f"missing server binary {a.server_bin}")

    started = dt.datetime.now()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{started:%Y-%m-%d_%H%M}_residency_pressure_{a.mode}.json"
    log_path = OUTPUT_DIR / f"{started:%Y-%m-%d_%H%M}_residency_pressure_{a.mode}.server.log"

    cmd = [str(a.server_bin), "--models-dir", str(a.models_dir), "--port", str(a.port), "-ngl", "99", "-c", str(a.ctx),
           "-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--models-max", "1", "-v", *MODE_FLAGS[a.mode]]
    print(f"[{a.mode}] starting: {' '.join(cmd)}")
    log_fh = log_path.open("w")
    server = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    doc: Dict[str, Any] = {"mode": a.mode, "model": a.model, "started": started.isoformat(timespec="seconds"),
                           "server_cmd": cmd, "flags": MODE_FLAGS[a.mode], "samples": [], "events": []}
    pressure: Optional[subprocess.Popen] = None
    prompt = ("Explique en français, en 400 mots, pourquoi la bande passante mémoire limite le débit de décodage "
              "d'un modèle de langage sur une puce Apple Silicon, puis résume en anglais en 3 points.")
    try:
        wait_health(a.port)
        doc["events"].append({"t": time.time(), "event": "healthy"})
        warm = chat_stream(a.port, a.model, prompt, a.warm_tokens)
        doc["warm_request"] = warm
        print(f"  warm: load={warm.get('load')} predicted {warm.get('predicted_tok_s')} tok/s, ttft {warm.get('ttft_s')} s")
        time.sleep(2)
        doc["after_warm"] = engine_snapshot(a.port)
        print(f"  after warm: wired {doc['after_warm']['wired_mib']} MiB, weights resident {doc['after_warm']['weights_resident_pct']} %")
        if a.mode == "keepalive30":
            print("  waiting 40 s for the residency keep-alive to expire ...")
            time.sleep(40)
            doc["after_keepalive"] = engine_snapshot(a.port)
        level = "critical" if a.critical else "warn"
        pcmd = ["memory_pressure", "-Q"] + (["-p", str(a.percent_free)] if a.percent_free > 0 else ["-l", level])
        doc["pressure_cmd"] = pcmd
        print(f"  applying real memory pressure for {a.pressure_seconds} s: {' '.join(pcmd)}")
        pressure = subprocess.Popen(pcmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t_p = time.time()
        while time.time() - t_p < a.pressure_seconds:
            time.sleep(5)
            s = engine_snapshot(a.port)
            s["since_pressure_s"] = round(time.time() - t_p, 1)
            doc["samples"].append(s)
            print(f"    +{s['since_pressure_s']:>5.1f}s wired {s['wired_mib']} MiB  weights {s['weights_resident_pct']} %  "
                  f"footprint {s['footprint_mib']} MiB  swap used {s.get('swap_used_mib')} MiB")
        doc["under_pressure_request"] = chat_stream(a.port, a.model, prompt, 32)
        print(f"  request under pressure: ttft {doc['under_pressure_request'].get('ttft_s')} s, "
              f"first32 {doc['under_pressure_request'].get('first32_tok_s')} tok/s, pageins {doc['under_pressure_request'].get('pageins')}")
        pressure.send_signal(signal.SIGTERM)
        try:
            pressure.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pressure.kill()
        pressure = None
        time.sleep(3)
        doc["after_pressure"] = engine_snapshot(a.port)
        post = chat_stream(a.port, a.model, prompt, a.post_tokens)
        doc["post_request"] = post
        print(f"  post: ttft {post.get('ttft_s')} s, first32 {post.get('first32_tok_s')} tok/s, "
              f"predicted {post.get('predicted_tok_s')} tok/s, pageins {post.get('pageins')}")
        doc["final"] = engine_snapshot(a.port)
    finally:
        if pressure is not None:
            pressure.kill()
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
        log_fh.close()
        doc["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        doc["swap_after"] = swap_usage()
        out_path.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        print(f"  -> {out_path}")
        try:
            lines = log_path.read_text(errors="replace").splitlines()
            print("  residency log:", [ln for ln in lines if "residency" in ln][:2])
        except OSError:
            pass


if __name__ == "__main__":
    main()
