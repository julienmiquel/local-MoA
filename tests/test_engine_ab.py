"""Tests unitaires de engine_ab.py : A/B llama-server C++ contre llama-server-rs (Rust).

Couverture : construction des deux lignes de commande depuis UNE configuration (parité), signalement des options
non prises en charge, ordre ABBA, statistiques sur échantillons synthétiques, génération du rapport, --dry-run et run
complet de bout en bout avec des FAUX (lanceur, client HTTP, sonde système). Aucun serveur n'est démarré, aucun
processus n'est arrêté, aucune charge GPU n'est lancée.

Lancement : .venv/bin/python -m unittest tests/test_engine_ab.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import engine_ab as ab  # type: ignore  # noqa: E402

MIB = 1024.0 * 1024.0
GIB = 1024.0 * MIB
STAMP = "2026-10-24_1530"
FAKE_MODEL_ID = "org/fake-model-GGUF:Q4_K_M"
FAKE_GGUF = "/nonexistent/engine_ab_tests/fake-model-Q4_K_M.gguf"
PROMPTS = [
    {"id": "t:0", "instruction": "Explique la photosynthèse en trois phrases."},
    {"id": "t:1", "instruction": "Écris une fonction Python qui inverse une chaîne."},
    {"id": "t:2", "instruction": "Donne trois conseils pour bien dormir."},
    {"id": "t:3", "instruction": "Résume le rôle d'un compilateur."},
]
DIVERGING_PROMPT = 1   # à T=0, le faux moteur Rust diverge sur ce prompt…
DIVERGENCE_TOKEN = 5   # … à partir du 6e token (même longueur de sortie)
NO_SUPERLATIVES = re.compile(
    r"\b(meilleur\w*|le plus rapide|la plus rapide|best|fastest|records?|spectaculaire\w*|incroyable\w*|"
    r"révolutionnaire\w*|imbattable\w*|écrasant\w*)\b", re.IGNORECASE)
ROUTER_CTX: Dict[str, Any] = {"server_mode": "router", "models_dir": "/models/gguf", "preset": None, "preset_section": None,
                              "gguf_path": FAKE_GGUF, "alias": FAKE_MODEL_ID}

# Profil des faux moteurs : mémoire par processus (C++ = routeur + enfant, Rust = un processus), coûts CPU/GPU
# par token généré, TTFT et débit de décodage.
PROFILE: Dict[str, Dict[str, Any]] = {
    "cpp": {"rss_mib": [100.0, 17000.0], "phys_mib": [50.0, 1800.0], "vmmap_mib": [110.0, 17010.0],
            "footprint_resident_mib": 17050.0, "footprint_mapped_mib": 15800.0, "gpu_alloc_mib": 16500.0,
            "cpu_ms_per_token": [0.1, 2.0], "gpu_ms_per_token": 18.0, "ttft_s": 0.20, "tok_s": 45.0},
    "rust": {"rss_mib": [16900.0], "phys_mib": [1500.0], "vmmap_mib": [16920.0],
             "footprint_resident_mib": 16850.0, "footprint_mapped_mib": 15800.0, "gpu_alloc_mib": 16400.0,
             "cpu_ms_per_token": [1.6], "gpu_ms_per_token": 17.0, "ttft_s": 0.18, "tok_s": 49.5},
}
EXPECTED_CELL_METRICS: Dict[str, Dict[str, float]] = {
    "cpp": {"rss_max_mib": 17100.0, "phys_footprint_max_mib": 1850.0, "footprint_resident_end_mib": 17050.0,
            "footprint_mapped_file_end_mib": 15800.0, "vmmap_resident_end_mib": 17120.0, "gpu_in_use_delta_mib": 16500.0,
            "cpu_ms_per_token": 2.1, "gpu_ms_per_token": 18.0},
    "rust": {"rss_max_mib": 16900.0, "phys_footprint_max_mib": 1500.0, "footprint_resident_end_mib": 16850.0,
             "footprint_mapped_file_end_mib": 15800.0, "vmmap_resident_end_mib": 16920.0, "gpu_in_use_delta_mib": 16400.0,
             "cpu_ms_per_token": 1.6, "gpu_ms_per_token": 17.0},
}


# ------------------------------------------------------------------------------------------------
# Utilitaires de test
# ------------------------------------------------------------------------------------------------
def fake_token_id(word: str) -> int:
    return int(hashlib.sha256(word.encode("utf-8")).hexdigest()[:6], 16)


def cmd_value(cmd: Sequence[str], flag: str) -> Optional[str]:
    """Valeur qui suit `flag` dans une ligne de commande (None si absent)."""
    for i, a in enumerate(cmd[:-1]):
        if a == flag:
            return cmd[i + 1]
    return None


def row(rows: Sequence[Dict[str, Any]], option: str) -> Dict[str, Any]:
    return next(r for r in rows if r["option"] == option)


def find(rows: Sequence[Dict[str, Any]], metric: str, t: Optional[float]) -> Dict[str, Any]:
    return next(r for r in rows if r["metric"] == metric and r["temperature"] == t)


def write_prompts(directory: Path) -> Path:
    p = Path(directory) / "prompts.jsonl"
    p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in PROMPTS) + "\n", encoding="utf-8")
    return p


def base_argv(directory: Path, *extra: str) -> List[str]:
    d = Path(directory)
    return ["--model", "fake:model", "--prompts-file", str(write_prompts(d)), "--out", str(d / "engine_ab_fake.json"),
            "--work-dir", str(d / "work"), "--no-index", "--sample-interval-s", "0.01", "--cooldown-s", "0",
            "--n-boot", "600", *extra]


def fake_resolve_model(model: str, models_dir: Path) -> Dict[str, Any]:
    return {"requested": model, "gguf_id": FAKE_MODEL_ID, "status": "native", "request_model_id": FAKE_MODEL_ID,
            "gguf_path": FAKE_GGUF, "gguf_realpath": FAKE_GGUF, "gguf_size": int(15.8 * GIB)}


def fake_verify_flags(rows: Any, bins: Any, engines: Any, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return {"ok": True, "problems": [], "warnings": [], "cpp": None, "rust": None}


def fake_binary_info(engine: str, path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"engine": engine, "path": str(path), "exists": True, "size": 1, "mtime": "2026-10-24T00:00:00",
                            "sha256": ("c" if engine == "cpp" else "e") * 64, "rpath_libs": {}}
    if engine == "rust":
        info["source_freshness"] = {"binary_mtime": "2026-10-24T00:00:00", "sources": {}, "stale": False}
    return info


def fake_words(prompt: str, engine: str, temperature: float, server_index: int) -> List[str]:
    """Sortie déterministe : à T=0 identique entre moteurs sauf DIVERGING_PROMPT ; à T>0 tirages propres à chaque serveur."""
    idx = next((i for i, p in enumerate(PROMPTS) if p["instruction"] == prompt), len(prompt) % 7)
    n = 24 + 3 * idx
    if temperature == 0.0:
        words = [f"w{(k * 7 + idx) % 23}" for k in range(n)]
        if engine == "rust" and idx == DIVERGING_PROMPT:
            words = words[:DIVERGENCE_TOKEN] + [f"x{k}" for k in range(n - DIVERGENCE_TOKEN)]
        return words
    rng = random.Random(f"sample|{engine}|{server_index}|{idx}")
    return [f"w{rng.randrange(23)}" for _ in range(n + rng.randint(-4, 4))]


def fake_server_log(engine: str, cmd: Sequence[str], rust_cache_ram: int) -> str:
    spec = cmd_value(cmd, "--spec-type") or "none"
    if engine == "cpp":
        return ("srv    load_models: router mode\n"
                "spawning server instance with args: llama-server --port 49152 -c 8192\n"
                "llama_context: n_ctx         = 8192\n"
                "llama_context: n_batch       = 2048\n"
                "llama_context: n_ubatch      = 512\n"
                "llama_context: flash_attn    = enabled\n"
                "llama_context: kv_unified    = true\n"
                "llama_kv_cache_iswa: using full-size SWA cache\n"
                "llama_kv_cache: size =  120.00 MiB (  8192 cells,   5 layers,  1/1 seqs), "
                "K (q8_0):   60.00 MiB, V (q8_0):   60.00 MiB\n")
    return (f"[llamaserver.rust] v7 listening on 127.0.0.1:8099 n_ctx=8192 seq_slots=1 cache_ram={rust_cache_ram} MiB "
            f"ctx_checkpoints=8 swa_full=true models_max=1 spec={spec} mmap=true\n")


def synth_sample(pid: str, **vals: Any) -> Dict[str, Any]:
    s: Dict[str, Any] = {"prompt_id": pid, "ok": True, "wall_s": None, "ttft_s": None, "decode_tps_client": None,
                         "decode_tps_server": None, "prompt_tps_server": None, "completion_tokens": None, "text": "",
                         "gen_token_ids": None, "prompt_tokens": 30}
    s.update(vals)
    return s


def synth_cell(idx: int, rep: int, t: float, engine: str, samples: List[Dict[str, Any]],
               metrics: Optional[Dict[str, Any]] = None, **extra: Any) -> Dict[str, Any]:
    return {"type": "cell", "cell_index": idx, "rep": rep, "temperature": t, "engine": engine, "samples": samples,
            "metrics": metrics or {}, **extra}


# ------------------------------------------------------------------------------------------------
# Faux monde : lanceur, client HTTP et sonde système (aucun vrai processus, aucun réseau)
# ------------------------------------------------------------------------------------------------
class FakeWorld:
    """État partagé entre faux lanceur, faux client HTTP et fausse sonde."""

    def __init__(self, *, health_failures: int = 1, die_at_start: Optional[int] = None,
                 fail_warmup_at: Optional[int] = None, foreign: Optional[List[Dict[str, Any]]] = None,
                 port_free: bool = True, disk_gb: float = 500.0, rust_log_cache_ram: int = 2048) -> None:
        self.health_failures = health_failures
        self.die_at_start = die_at_start
        self.fail_warmup_at = fail_warmup_at
        self.foreign = list(foreign or [])
        self.port_is_free = port_free
        self.disk_gb = disk_gb
        self.rust_log_cache_ram = rust_log_cache_ram
        self.servers: List[Dict[str, Any]] = []
        self.current: Optional[Dict[str, Any]] = None
        self.violations: List[str] = []
        self.http_calls = 0
        self.cpu_ns: Dict[int, float] = {}
        self.gpu_ns: Dict[int, float] = {}
        self.gpu_baseline = 2.0 * GIB
        self.gpu_in_use = self.gpu_baseline
        self.sleeps: List[float] = []
        self.logs: List[str] = []
        self.lock = threading.Lock()

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))

    def log(self, message: str) -> None:
        self.logs.append(str(message))

    @staticmethod
    def pids_of(server: Dict[str, Any]) -> List[int]:
        return [server["pid"], server["pid"] + 1] if server["engine"] == "cpp" else [server["pid"]]

    def server_of_pid(self, pid: int) -> Optional[Dict[str, Any]]:
        for s in self.servers:
            if int(pid) in self.pids_of(s):
                return s
        return None

    @staticmethod
    def running(server: Optional[Dict[str, Any]]) -> bool:
        return bool(server) and not server["stopped"] and not server["dead"]  # type: ignore[index]


class FakeHandle:
    def __init__(self, world: FakeWorld, server: Dict[str, Any]) -> None:
        self.world, self.server = world, server

    @property
    def pid(self) -> int:
        return int(self.server["pid"])

    def alive(self) -> bool:
        return self.world.running(self.server)

    def returncode(self) -> Optional[int]:
        return None if self.alive() else (1 if self.server["dead"] else 0)

    def stop(self, timeout_s: float = 30.0) -> Dict[str, Any]:
        s = self.server
        s["stop_calls"] += 1
        if self.world.running(s):
            self.world.gpu_in_use -= PROFILE[s["engine"]]["gpu_alloc_mib"] * MIB
        s["stopped"] = True
        return {"signal": "SIGTERM (faux)", "killed": False, "returncode": 0}


class FakeLauncher:
    def __init__(self, world: FakeWorld) -> None:
        self.world = world

    def start(self, cmd: Sequence[str], env: Dict[str, str], log_path: Path, cwd: Path) -> FakeHandle:
        w = self.world
        engine = "rust" if Path(str(cmd[0])).name == "llama-server-rs" else "cpp"
        idx = len(w.servers)
        if w.running(w.current):
            w.violations.append(f"serveur {idx} démarré alors que le serveur {w.current['index']} tourne encore")  # type: ignore[index]
        server: Dict[str, Any] = {"index": idx, "engine": engine, "cmd": [str(c) for c in cmd], "env_keys": sorted(env),
                                  "cwd": str(cwd), "pid": 910000 + 10 * idx, "log_path": Path(log_path), "health_calls": 0,
                                  "requests": [], "stopped": False, "stop_calls": 0, "dead": w.die_at_start == idx}
        w.servers.append(server)
        w.current = server
        if not server["dead"]:
            w.gpu_in_use += PROFILE[engine]["gpu_alloc_mib"] * MIB
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(fake_server_log(engine, server["cmd"], w.rust_log_cache_ram), encoding="utf-8")
        return FakeHandle(w, server)


class FakeHttp:
    def __init__(self, world: FakeWorld) -> None:
        self.world = world

    def _server(self, what: str) -> Optional[Dict[str, Any]]:
        self.world.http_calls += 1
        s = self.world.current
        if not self.world.running(s):
            self.world.violations.append(f"{what} sans serveur actif")
            return None
        return s

    def get_json(self, path: str, timeout: float = 5.0) -> Tuple[int, Any]:
        s = self._server(f"GET {path}")
        if s is None:
            return 0, {"error": "ConnectionRefusedError()"}
        if path == "/health":
            s["health_calls"] += 1
            status = 503 if s["health_calls"] <= self.world.health_failures else 200
            s["requests"].append(("GET", path, status))
            if status != 200:
                return status, {"error": {"code": 503, "message": "Loading model"}}
            return 200, ({"status": "ok", "version": "v7-fake"} if s["engine"] == "rust" else {"status": "ok"})
        s["requests"].append(("GET", path, None))
        if path == "/v1/models":
            return 200, {"object": "list", "data": [{"id": FAKE_MODEL_ID}]}
        if path == "/v1/engine":
            return 200, {"engine": "fake-rust", "slots": 1}
        return 404, {"error": "not found"}

    def post_json(self, path: str, payload: Dict[str, Any], timeout: float = 60.0) -> Tuple[int, Any]:
        s = self._server(f"POST {path}")
        if s is None:
            return 0, {"error": "ConnectionRefusedError()"}
        s["requests"].append(("POST", path, payload))
        if path == "/tokenize":
            return 200, {"tokens": [fake_token_id(w) for w in str(payload.get("content", "")).split()]}
        if path == "/apply-template":
            msgs = payload.get("messages") or []
            return 200, {"prompt": "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in msgs) + "<model>"}
        return 404, {"error": "not found"}

    def stream_chat(self, payload: Dict[str, Any], timeout: float = 900.0) -> Dict[str, Any]:
        base: Dict[str, Any] = {"ok": False, "status": None, "error": None, "first_byte_s": None, "ttft_s": None,
                                "last_token_s": None, "wall_s": None, "text": "", "reasoning_chars": 0, "n_chunks": 0,
                                "finish_reason": None, "timings": {}, "usage": {}, "rust_engine": None}
        s = self._server("POST /v1/chat/completions")
        if s is None:
            return {**base, "error": "ConnectionRefusedError()"}
        s["requests"].append(("STREAM", "/v1/chat/completions", payload))
        content = payload["messages"][-1]["content"]
        engine, prof = s["engine"], PROFILE[s["engine"]]
        if content == ab.WARMUP_PROMPT:
            if self.world.fail_warmup_at == s["index"]:
                return {**base, "status": 500, "first_byte_s": 0.01, "wall_s": 0.01, "error": "HTTP 500: échec simulé"}
            words = ["prêt"]
        else:
            words = fake_words(content, engine, float(payload["temperature"]), s["index"])
        n = len(words)
        rng = random.Random(f"timing|{engine}|{s['index']}|{content}")
        dt_tok = 1.0 / (prof["tok_s"] * (1.0 + rng.uniform(-0.01, 0.01)))
        ttft = prof["ttft_s"] * (1.0 + rng.uniform(-0.02, 0.02))
        last = ttft + (n - 1) * dt_tok
        prompt_n = 20 + len(content) // 4
        timings: Dict[str, Any] = {"prompt_n": prompt_n, "cache_n": 0, "prompt_ms": ttft * 800.0,
                                   "prompt_per_second": prompt_n / (ttft * 0.8), "predicted_n": n,
                                   "predicted_ms": n * dt_tok * 1000.0, "predicted_per_second": 1.0 / dt_tok}
        rust_engine = None
        if (cmd_value(s["cmd"], "--spec-type") or "none") != "none":
            if engine == "cpp":
                timings.update({"draft_n": n // 2, "draft_n_accepted": n // 3})
            else:
                rust_engine = {"spec": {"drafted": n // 2, "accepted": n // 4, "steps": max(1, n // 6)}}
        with self.world.lock:
            for pid, ms in zip(self.world.pids_of(s), prof["cpu_ms_per_token"]):
                self.world.cpu_ns[pid] = self.world.cpu_ns.get(pid, 0.0) + n * ms * 1e6
            main_pid = self.world.pids_of(s)[-1]
            self.world.gpu_ns[main_pid] = self.world.gpu_ns.get(main_pid, 0.0) + n * prof["gpu_ms_per_token"] * 1e6
        return {**base, "ok": True, "status": 200, "first_byte_s": ttft / 2.0, "ttft_s": ttft, "last_token_s": last,
                "wall_s": last + 0.005, "text": " ".join(words), "n_chunks": n, "finish_reason": "stop", "timings": timings,
                "usage": {"completion_tokens": n, "prompt_tokens": prompt_n}, "rust_engine": rust_engine}


class FakeProbe:
    def __init__(self, world: FakeWorld) -> None:
        self.world = world

    def _proc(self, pid: int) -> Optional[Tuple[Dict[str, Any], int]]:
        s = self.world.server_of_pid(pid)
        if not self.world.running(s):
            return None
        return s, self.world.pids_of(s).index(int(pid))  # type: ignore[arg-type]

    def foreign_engine_processes(self, exclude: Any = ()) -> List[Dict[str, Any]]:
        return list(self.world.foreign)

    def port_free(self, host: str, port: int) -> bool:
        return self.world.port_is_free

    def disk_free_gb(self) -> Optional[float]:
        return self.world.disk_gb

    def gpu_stats(self) -> Dict[str, Optional[float]]:
        return {"in_use_bytes": self.world.gpu_in_use, "alloc_bytes": self.world.gpu_in_use + 512 * MIB,
                "device_utilization_pct": 0.0}

    def rusage(self, pid: int) -> Optional[Dict[str, float]]:
        found = self._proc(pid)
        if found is None:
            return None
        s, k = found
        prof = PROFILE[s["engine"]]
        with self.world.lock:
            cpu = self.world.cpu_ns.get(int(pid), 0.0)
        return {"resident_bytes": prof["rss_mib"][k] * MIB, "phys_footprint_bytes": prof["phys_mib"][k] * MIB,
                "lifetime_max_phys_footprint_bytes": prof["phys_mib"][k] * MIB, "wired_bytes": 0.0,
                "user_ns": cpu * 0.75, "system_ns": cpu * 0.25, "child_user_ns": 0.0, "child_system_ns": 0.0,
                "instructions": 0.0, "cycles": 0.0, "pageins": 0.0}

    def process_tree(self, root: int) -> List[int]:
        s = self.world.server_of_pid(root)
        return self.world.pids_of(s) if self.world.running(s) else []  # type: ignore[arg-type]

    def footprint(self, root_pid: int) -> Dict[str, Any]:
        found = self._proc(root_pid)
        if found is None:
            return {"error": "no such process"}
        prof = PROFILE[found[0]["engine"]]
        return {"resident_total_bytes": prof["footprint_resident_mib"] * MIB, "mapped_file_bytes": prof["footprint_mapped_mib"] * MIB,
                "dirty_bytes": 900.0 * MIB, "clean_bytes": 0.0, "reclaimable_bytes": 0.0, "swapped_bytes": 0.0,
                "wired_bytes": 0.0, "total_footprint_bytes": None, "processes": []}

    def vmmap_summary(self, pid: int) -> Dict[str, Any]:
        found = self._proc(pid)
        if found is None:
            return {"error": "no such process"}
        s, k = found
        return {"resident_bytes": PROFILE[s["engine"]]["vmmap_mib"][k] * MIB}

    def gpu_time_by_pid(self, pids: Sequence[int]) -> Dict[int, float]:
        with self.world.lock:
            return {int(p): self.world.gpu_ns.get(int(p), 0.0) for p in pids}

    def open_model_files(self, pids: Sequence[int]) -> List[Dict[str, Any]]:
        return [{"path": FAKE_GGUF, "realpath": FAKE_GGUF, "size": 1}] if pids else []

    def pid_alive(self, pid: int) -> bool:
        return False  # jamais de SIGKILL depuis les tests

    def host_info(self) -> Dict[str, Any]:
        return {"platform": "darwin", "cpu": "Fake Apple M-series", "mem_bytes": int(48 * GIB), "p_cores": 8, "e_cores": 4,
                "os": "26.0", "python": "3"}

    def git_info(self) -> Dict[str, Any]:
        return {"sha": "abc1234", "dirty_entries": 0}

    def thermal(self) -> str:
        return "No thermal warning level has been recorded"

    def swap_used_mib(self) -> float:
        return 0.0

    def other_heavy_processes(self) -> List[str]:
        return []

    def boost_qos(self, pids: Sequence[int]) -> Dict[str, Any]:
        return {"applied": {str(p): 0 for p in pids}, "ok": True}

    def run_version(self, cmd: Sequence[str], env: Dict[str, str]) -> str:
        return "version: 9999 (fake)"

    def prime_page_cache(self, path: Optional[str]) -> Dict[str, Any]:
        return {"skipped": "faux"}

    def start_caffeinate(self) -> None:
        return None


def make_deps(world: FakeWorld, **overrides: Any) -> Dict[str, Any]:
    deps: Dict[str, Any] = {"probe": FakeProbe(world), "launcher": FakeLauncher(world), "http": FakeHttp(world),
                            "resolve_model": fake_resolve_model, "verify_flags": fake_verify_flags,
                            "binary_info": fake_binary_info, "sleep": world.sleep, "log": world.log, "stamp": STAMP}
    deps.update(overrides)
    return deps


def run_main(argv: List[str], deps: Dict[str, Any]) -> Tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = ab.main(argv, deps)
    return rc, out.getvalue(), err.getvalue()


def stream_payloads(server: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [p for kind, _, p in server["requests"] if kind == "STREAM"]


# ------------------------------------------------------------------------------------------------
# 1. Construction des lignes de commande depuis UNE configuration
# ------------------------------------------------------------------------------------------------
class CommandParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ab.make_config()

    def commands(self, cfg: Dict[str, Any], t: float = 0.0, ctx: Optional[Dict[str, Any]] = None) -> Tuple[List[str], List[str]]:
        rows = ab.parity_rows(cfg, t, ctx or ROUTER_CTX)
        return ab.build_command("cpp", rows, "/bin/llama-server"), ab.build_command("rust", rows, "/bin/llama-server-rs")

    def test_commands_are_the_concatenation_of_parity_rows(self) -> None:
        rows = ab.parity_rows(self.cfg, 0.0, ROUTER_CTX)
        self.assertGreaterEqual(len(rows), 30)
        for e, binary in (("cpp", "/bin/llama-server"), ("rust", "/bin/llama-server-rs")):
            cmd = ab.build_command(e, rows, binary)
            self.assertEqual(cmd[0], binary)
            self.assertEqual(cmd[1:], [a for r in rows for a in r[e]["args"]])

    def test_one_config_drives_both_commands(self) -> None:
        cfg = ab.make_config({"ctx_size": 4096, "threads": 6, "threads_batch": 10, "n_gpu_layers": 50, "cache_ram_mib": 1024,
                              "ctx_checkpoints": 4, "port": 8123, "parallel": 2, "host": "127.0.0.2"})
        cpp, rust = self.commands(cfg)
        for flag, val in (("-c", "4096"), ("-t", "6"), ("-tb", "10"), ("-ngl", "50"), ("--cache-ram", "1024"),
                          ("--ctx-checkpoints", "4"), ("--port", "8123"), ("-np", "2"), ("--host", "127.0.0.2")):
            with self.subTest(flag=flag):
                self.assertEqual(cmd_value(cpp, flag), val)
                self.assertEqual(cmd_value(rust, flag), val)

    def test_flags_that_closed_the_review_gaps(self) -> None:
        rows = ab.parity_rows(self.cfg, 0.0, ROUTER_CTX)
        cpp, rust = self.commands(self.cfg)
        # Budget du cache de prompts EXPLICITE des deux côtés (défauts différents : C++ 8192 MiB, Rust 2048 MiB).
        self.assertEqual(cmd_value(cpp, "--cache-ram"), "2048")
        self.assertEqual(cmd_value(rust, "--cache-ram"), "2048")
        self.assertIn("--swa-full", cpp)
        self.assertEqual(cmd_value(rust, "--swa-full"), "on")
        self.assertIn("-kvu", cpp)
        kvu = row(rows, "kv_unified")
        self.assertEqual((kvu["rust"]["status"], kvu["parity"]), ("fixed", "equal_by_construction"))
        for flag, val in (("--reasoning", "off"), ("--spec-type", "none"), ("-fa", "on"), ("-ctk", "q8_0"), ("-ctv", "q8_0"),
                          ("--ctx-checkpoints", "8"), ("--models-max", "1"), ("--models-dir", "/models/gguf")):
            with self.subTest(flag=flag):
                self.assertEqual(cmd_value(cpp, flag), val)
                self.assertEqual(cmd_value(rust, flag), val)
        self.assertIn("--jinja", cpp)
        self.assertEqual(ab.blocking_rows(rows), [])

    def test_sampler_defaults_on_cpp_cli_and_identical_request(self) -> None:
        cpp, rust = self.commands(self.cfg, 0.2)
        for flag, val in (("--temp", "0.2"), ("--seed", "42"), ("--top-k", "40"), ("--top-p", "0.95"), ("--min-p", "0.05"),
                          ("--repeat-penalty", "1.0"), ("--repeat-last-n", "64")):
            self.assertEqual(cmd_value(cpp, flag), val)
        self.assertIsNone(cmd_value(rust, "--top-k"))  # Rust : K_MAX=40 codé en dur, déclaré dans la table
        p = ab.build_payload(self.cfg, FAKE_MODEL_ID, "Bonjour", 0.2)
        self.assertEqual(p["messages"], [{"role": "user", "content": "Bonjour"}])
        expected = {"model": FAKE_MODEL_ID, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 512,
                    "temperature": 0.2, "seed": 42, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1.0,
                    "repeat_last_n": 64, "presence_penalty": 0.0, "frequency_penalty": 0.0, "cache_prompt": True}
        self.assertEqual({k: v for k, v in p.items() if k != "messages"}, expected)
        sys_cfg = ab.make_config({"system_prompt": "Sois bref."})
        self.assertEqual(ab.build_payload(sys_cfg, FAKE_MODEL_ID, "x", 0.0)["messages"][0], {"role": "system", "content": "Sois bref."})

    def test_temperature_only_changes_the_cpp_cli_default(self) -> None:
        cpp0, rust0 = self.commands(self.cfg, 0.0)
        cpp2, rust2 = self.commands(self.cfg, 0.2)
        self.assertEqual(rust0, rust2)  # Rust : température portée par la requête seulement
        self.assertEqual([(a, b) for a, b in zip(cpp0, cpp2) if a != b], [("0.0", "0.2")])

    def test_single_model_mode_uses_the_same_gguf_on_both_engines(self) -> None:
        cpp, rust = self.commands(ab.make_config({"server_mode": "single"}))
        for cmd in (cpp, rust):
            self.assertEqual(cmd_value(cmd, "-m"), FAKE_GGUF)
            self.assertEqual(cmd_value(cmd, "--alias"), FAKE_MODEL_ID)
            self.assertNotIn("--models-dir", cmd)

    def test_speculative_settings_are_identical(self) -> None:
        params = {"ngram-simple": ("--spec-ngram-simple-size-n", "--spec-ngram-simple-size-m", "--spec-ngram-simple-min-hits"),
                  "ngram-mod": ("--spec-ngram-mod-n-match", "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max")}
        for spec, keys in params.items():
            with self.subTest(spec=spec):
                cfg = ab.make_config({"spec_type": spec})
                cpp, rust = self.commands(cfg)
                self.assertEqual(cmd_value(cpp, "--spec-type"), spec)
                self.assertEqual(cmd_value(rust, "--spec-type"), spec)
                for k in keys:
                    self.assertIsNotNone(cmd_value(cpp, k))
                    self.assertEqual(cmd_value(cpp, k), cmd_value(rust, k))
                other = [k for s, ks in params.items() if s != spec for k in ks]
                self.assertFalse(set(other) & (set(cpp) | set(rust)))
                self.assertEqual(ab.blocking_rows(ab.parity_rows(cfg, 0.0, ROUTER_CTX)), [])

    def test_make_config_coerces_and_validates(self) -> None:
        cfg = ab.make_config(sets=["ctx_size=4096", "swa_full=off", "top_p=0.9", "spec_type=none"])
        self.assertEqual(cfg["ctx_size"], 4096)
        self.assertIs(cfg["swa_full"], False)
        self.assertEqual(cfg["top_p"], 0.9)
        self.assertEqual(cfg["spec_type"], "off")
        self.assertEqual(ab.make_config({"port": None})["port"], 8099)
        for bad in (dict(sets=["not_a_key=1"]), dict(sets=["swa_full=maybe"]), dict(sets=["ctx_size"]),
                    dict(overrides={"server_mode": "cluster"}), dict(overrides={"flash_attn": "yes"}),
                    dict(overrides={"unknown": 1})):
            with self.subTest(bad=bad), self.assertRaises(ab.UsageError):
                ab.make_config(**bad)

    def test_server_environment_drops_overriding_variables(self) -> None:
        env, removed = ab.server_env({"PATH": "/bin", "HOME": "/h", "LLAMA_ARG_CTX_SIZE": "1", "LLAMA_SPEC_TYPE": "ngram-mod",
                                      "LLAMA_SPEC_DEFAULT": "1", "LLAMA_RS_PRELOAD": "x"})
        self.assertEqual(sorted(env), ["HOME", "PATH"])
        self.assertEqual(removed, ["LLAMA_ARG_CTX_SIZE", "LLAMA_RS_PRELOAD", "LLAMA_SPEC_DEFAULT", "LLAMA_SPEC_TYPE"])


# ------------------------------------------------------------------------------------------------
# 2. Options non prises en charge : toujours signalées, jamais ignorées en silence
# ------------------------------------------------------------------------------------------------
class UnsupportedOptionTests(unittest.TestCase):
    def test_every_unsupported_side_is_reported(self) -> None:
        rows = ab.parity_rows(ab.make_config(), 0.0, dict(ROUTER_CTX, preset="/x/preset.ini", preset_section={"jinja": "true"}))
        expected = {(r["option"], e) for r in rows for e in ab.ENGINE_KINDS if r[e]["status"] in ab.UNSUPPORTED_STATUSES}
        got = {(u["option"], u["engine"]) for u in ab.unsupported_options(rows)}
        self.assertEqual(got, expected)
        for item in (("top_k", "rust"), ("top_p", "rust"), ("min_p", "rust"), ("kv_unified", "rust"), ("batch_size", "rust"),
                     ("ubatch_size", "rust"), ("chat_template", "rust"), ("repeat_penalty", "rust"), ("models_preset", "rust"),
                     ("fit", "rust"), ("rs_mem_budget_mib", "cpp"), ("cpp_cache_reuse", "rust"), ("sampler_rng", "cpp")):
            self.assertIn(item, got)
        for r in rows:
            for e in ab.ENGINE_KINDS:
                self.assertIn(r[e]["status"], ab.SUPPORTED_STATUSES + ab.UNSUPPORTED_STATUSES)
                if r[e]["status"] not in ("flag",):
                    self.assertTrue(r[e]["detail"], f"{r['option']}/{e} sans explication")

    def test_every_config_key_is_accounted_for(self) -> None:
        aliases = {"cache_type_k": "kv_cache_types", "cache_type_v": "kv_cache_types", "jinja": "chat_template"}
        router_only = {"models_dir", "models_max", "models_preset"}
        spec_keys = {k: ("ngram-simple" if "simple" in k else "ngram-mod") for k in ab.DEFAULT_CONFIG if k.startswith("spec_ngram_")}
        not_rows = {"server_mode": "choisit les lignes routeur / mono-modèle", "system_prompt": "message système du corps de requête"}
        ctx = dict(ROUTER_CTX, preset="/x/preset.ini", preset_section={})
        for mode in ("router", "single"):
            for spec in ab.SPEC_CHOICES:
                options = {r["option"] for r in ab.parity_rows(ab.make_config({"server_mode": mode, "spec_type": spec}), 0.0, ctx)}
                for key in ab.DEFAULT_CONFIG:
                    if key in not_rows or (key in router_only and mode == "single"):
                        continue
                    if key in spec_keys and spec_keys[key] != spec:
                        continue
                    with self.subTest(mode=mode, spec=spec, key=key):
                        self.assertIn(aliases.get(key, key), options)
        handled = set(aliases) | router_only | set(spec_keys) | set(not_rows)
        plain = set(ab.DEFAULT_CONFIG) - handled
        all_options = {r["option"] for r in ab.parity_rows(ab.make_config(), 0.0, ctx)}
        self.assertFalse(plain - all_options, "clé de configuration sans ligne de parité")

    def test_asymmetric_values_are_blocking(self) -> None:
        cases = [({"top_k": 20}, "top_k"), ({"top_p": 0.9}, "top_p"), ({"min_p": 0.1}, "min_p"), ({"kv_unified": False}, "kv_unified"),
                 ({"cache_type_k": "q4_0", "cache_type_v": "q4_0"}, "kv_cache_types"), ({"cache_type_v": "f16"}, "kv_cache_types"),
                 ({"parallel": 16}, "parallel"), ({"flash_attn": "off"}, "flash_attn"), ({"batch_size": 1024}, "batch_size"),
                 ({"ubatch_size": 256}, "ubatch_size"), ({"ctx_size": 1024}, "batch_size"), ({"fit": "on"}, "fit"),
                 ({"cache_ram_mib": -1}, "cache_ram_mib"), ({"repeat_penalty": 1.1}, "repeat_penalty"),
                 ({"repeat_last_n": 128}, "repeat_last_n"), ({"spec_type": "ngram-cache"}, "spec_type"),
                 ({"spec_type": "ngram-map-k4v"}, "spec_type")]
        for over, option in cases:
            with self.subTest(over=over):
                blocking = ab.blocking_rows(ab.parity_rows(ab.make_config(over), 0.0, ROUTER_CTX))
                self.assertIn(option, [r["option"] for r in blocking])

    def test_symmetric_alternatives_are_not_blocking(self) -> None:
        for over in ({"flash_attn": "auto"}, {"cache_type_k": "f16", "cache_type_v": "f16"}, {"swa_full": False}, {"mmap": False},
                     {"parallel": 4}, {"ctx_size": 1024, "batch_size": 1024}, {"spec_type": "ngram-simple"},
                     {"spec_type": "ngram-mod"}, {"cache_ram_mib": 0}):
            with self.subTest(over=over):
                self.assertEqual(ab.blocking_rows(ab.parity_rows(ab.make_config(over), 0.0, ROUTER_CTX)), [])

    def test_speculative_symmetry_rule(self) -> None:
        self.assertTrue(ab.check_spec_symmetry("ngram-simple", ab.ENGINE_KINDS)["symmetric"])
        self.assertTrue(ab.check_spec_symmetry("ngram-mod", ab.ENGINE_KINDS)["symmetric"])
        off = ab.check_spec_symmetry("off", ab.ENGINE_KINDS)
        self.assertEqual((off["spec_type"], off["symmetric"]), ("none", True))
        for mapped in ("ngram-cache", "ngram-map-k4v"):
            res = ab.check_spec_symmetry(mapped, ab.ENGINE_KINDS)
            self.assertFalse(res["symmetric"])
            self.assertTrue(res["per_engine"]["rust"].startswith("MAPPED"))
        self.assertEqual(ab.check_spec_symmetry("eagle3", ab.ENGINE_KINDS)["per_engine"], {"cpp": "ABSENT", "rust": "ABSENT"})
        support = {"cpp": {"none": "natif", "ngram-mod": "natif"}, "rust": {"none": "natif"}}
        res = ab.check_spec_symmetry("ngram-mod", ab.ENGINE_KINDS, support)
        self.assertFalse(res["symmetric"])
        self.assertEqual(res["per_engine"]["rust"], "ABSENT")

    def test_preset_keys_applied_only_to_cpp_are_flagged(self) -> None:
        cfg = ab.make_config()
        ctx = dict(ROUTER_CTX, preset="/x/preset.ini", preset_section={"jinja": "true"})
        r = row(ab.parity_rows(cfg, 0.0, ctx), "models_preset")
        self.assertEqual((r["parity"], r["blocking"]), ("inherent", False))
        self.assertEqual(r["cpp"]["args"], ["--models-preset", "/x/preset.ini"])
        self.assertEqual((r["rust"]["status"], r["rust"]["args"]), ("ignored", []))
        r2 = row(ab.parity_rows(cfg, 0.0, dict(ctx, preset_section={"jinja": "true", "c": "4096"})), "models_preset")
        self.assertEqual((r2["parity"], r2["blocking"]), ("ASYMMETRIC", True))
        self.assertIn("c", r2["note"])

    def test_read_preset_section(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            ini = Path(d) / "preset.ini"
            ini.write_text("; commentaire\nversion = 1\n[org/model:Q4]\njinja = true\nc = 4096\n[autre]\nx=1\n", encoding="utf-8")
            self.assertEqual(ab.read_preset_section(ini, "org/model:Q4"), {"jinja": "true", "c": "4096"})
            self.assertEqual(ab.read_preset_section(ini, "absent"), {})
        self.assertIsNone(ab.read_preset_section(None, "x"))


class PlanRefusalTests(unittest.TestCase):
    def plan(self, *extra: str, **deps_overrides: Any) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory() as d:
            world = FakeWorld()
            deps = make_deps(world, **deps_overrides)
            return ab.build_plan(ab.parse_args(base_argv(Path(d), *extra)), deps["probe"], deps)

    def test_default_plan_has_no_refusal(self) -> None:
        plan = self.plan()
        self.assertEqual(plan["refusals"], [])
        self.assertEqual(plan["blocking"], [])

    def test_asymmetric_option_refused_unless_allowed(self) -> None:
        self.assertTrue(any("options asymétriques" in r and "top_k=20" in r for r in self.plan("--set", "top_k=20")["refusals"]))
        plan = self.plan("--set", "top_k=20", "--allow-asymmetric")
        self.assertFalse(any("options asymétriques" in r for r in plan["refusals"]))
        self.assertEqual([r["option"] for r in plan["blocking"]], ["top_k"])

    def test_speculative_type_without_same_algorithm_refused(self) -> None:
        self.assertTrue(any("décodage spéculatif" in r for r in self.plan("--set", "spec_type=ngram-cache")["refusals"]))
        self.assertEqual(self.plan("--set", "spec_type=ngram-cache", "--allow-asymmetric")["refusals"], [])

    def test_model_binary_and_flag_problems_refused(self) -> None:
        fuzzy = lambda m, d: dict(fake_resolve_model(m, d), status="fuzzy")  # noqa: E731
        self.assertTrue(any("substitution" in r for r in self.plan(resolve_model=fuzzy)["refusals"]))
        self.assertEqual(self.plan("--allow-substitution", resolve_model=fuzzy)["refusals"], [])
        missing = lambda e, p: dict(fake_binary_info(e, p), exists=(e != "rust"))  # noqa: E731
        self.assertTrue(any(r.startswith("binaire rust introuvable") for r in self.plan(binary_info=missing)["refusals"]))

        def stale(e: str, p: Path) -> Dict[str, Any]:
            info = fake_binary_info(e, p)
            if e == "rust":
                info["source_freshness"] = {"stale": True, "sources": {}, "binary_mtime": None}
            return info
        self.assertTrue(any("plus ancien que ses sources" in r for r in self.plan(binary_info=stale)["refusals"]))
        plan = self.plan("--allow-stale-binary", binary_info=stale)
        self.assertEqual(plan["refusals"], [])
        self.assertTrue(any("plus ancien que ses sources" in w for w in plan["warnings"]))

        def problems(*a: Any, **k: Any) -> Dict[str, Any]:
            return {"ok": False, "problems": ["C++ : option --foo introuvable", "Rust : option --bar sans effet"], "warnings": [],
                    "cpp": None, "rust": None}
        self.assertEqual(len(self.plan(verify_flags=problems)["refusals"]), 2)
        self.assertEqual(self.plan("--allow-asymmetric", verify_flags=problems)["refusals"], ["C++ : option --foo introuvable"])


# ------------------------------------------------------------------------------------------------
# 3. Vérification des noms d'options dans les sources (lecture seule)
# ------------------------------------------------------------------------------------------------
SYNTH_ARG_CPP = '''
    add_opt(common_arg(
        {"--host"}, "HOST",
        "ip address to listen",
        [](common_params & params, const std::string & value) { params.hostname = value; }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"-c", "--ctx-size"}, "N",
        "size of the prompt context",
        [](common_params & params, int value) { params.n_ctx = value; }
    ));
    add_opt(common_arg(
        {"-kvu", "--kv-unified"},
        {"-no-kvu", "--no-kv-unified"},
        "use single unified KV buffer",
        [](common_params & params, bool value) { params.kv_unified = value; }
    ).set_examples({LLAMA_EXAMPLE_SERVER, LLAMA_EXAMPLE_BENCH}));
    add_opt(common_arg(
        {"--draft-max"}, "N",
        "the argument has been removed",
        [](common_params &, int) { arg_removed("use --spec-draft-n-max"); }
    ).set_examples({LLAMA_EXAMPLE_SERVER}));
    add_opt(common_arg(
        {"--cli-only"}, "N",
        "option of the CLI example only",
        [](common_params & params, int value) { params.n_print = value; }
    ).set_examples({LLAMA_EXAMPLE_CLI}));
'''

SYNTH_MAIN_RS = '''
fn parse_cli() -> ServerConfig {
    let mut cfg = ServerConfig::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                cfg.host = args[i + 1].clone();
                i += 2;
            }
            "-c" | "--ctx-size" if i + 1 < args.len() => {
                cfg.n_ctx = args[i + 1].parse().unwrap_or(8192);
                i += 2;
            }
            "--models-preset" | "--chat-template-file"
                if i + 1 < args.len() =>
            {
                i += 2;
            }
            "--jinja" => {
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    cfg
}

fn main() {}
'''


class FlagVerificationTests(unittest.TestCase):
    def test_scanners_and_problem_reporting_on_synthetic_sources(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d)
            (dd / "arg.cpp").write_text(SYNTH_ARG_CPP, encoding="utf-8")
            (dd / "main.rs").write_text(SYNTH_MAIN_RS, encoding="utf-8")
            cpp = ab.scan_cpp_arg_source(dd / "arg.cpp")
            self.assertEqual(cpp["--host"], {"removed": False, "server": True})
            self.assertTrue(cpp["-c"]["server"])
            for f in ("--ctx-size", "-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"):
                self.assertIn(f, cpp)
            self.assertTrue(cpp["--draft-max"]["removed"])
            self.assertFalse(cpp["--cli-only"]["server"])
            rs = ab.scan_rust_cli_source(dd / "main.rs")
            self.assertTrue(rs["--host"]["effective"])
            self.assertTrue(rs["--ctx-size"]["effective"])
            self.assertFalse(rs["--models-preset"]["effective"])
            self.assertFalse(rs["--jinja"]["effective"])
            fake_bin = dd / "llama-server"
            fake_bin.write_bytes(b"\x00" + b"\x00".join(f.encode() for f in ("--host", "-c", "-kvu", "--draft-max", "--cli-only")) + b"\x00")
            rows = [
                {"option": "host", "cpp": {"args": ["--host", "127.0.0.1"]}, "rust": {"args": ["--host", "127.0.0.1"]}},
                {"option": "ctx", "cpp": {"args": ["-c", "8192"]}, "rust": {"args": ["-c", "8192"]}},
                {"option": "kvu", "cpp": {"args": ["-kvu"]}, "rust": {"args": []}},
                {"option": "draft", "cpp": {"args": ["--draft-max", "8"]}, "rust": {"args": []}},
                {"option": "cli", "cpp": {"args": ["--cli-only", "1"]}, "rust": {"args": []}},
                {"option": "bogus", "cpp": {"args": ["--does-not-exist"]}, "rust": {"args": ["--jinja"]}},
            ]
            res = ab.verify_flags(rows, {"cpp": fake_bin, "rust": dd / "llama-server-rs"}, ["cpp", "rust"],
                                  cpp_source=dd / "arg.cpp", rust_source=dd / "main.rs")
        self.assertFalse(res["ok"])
        probs = "\n".join(res["problems"])
        for f in ("--draft-max", "--cli-only", "--does-not-exist"):
            self.assertIn(f"C++ : option {f} absente, retirée", probs)
        self.assertIn("C++ : option --does-not-exist introuvable dans le binaire", probs)
        self.assertIn("Rust : option --jinja absente de parse_cli ou sans effet", probs)
        for f in ("--host", "-c", "-kvu"):
            self.assertNotIn(f"option {f} ", probs)
        self.assertEqual({x["flag"]: x["in_binary"] for x in res["cpp"]["flags"]}["--host"], True)


@unittest.skipUnless(ab.CPP_ARG_SOURCE.exists() and ab.RUST_MAIN_SOURCE.exists(), "sources llama.cpp / Rust absentes")
class RealSourceFlagTests(unittest.TestCase):
    def test_every_generated_flag_exists_in_the_real_sources(self) -> None:
        cpp_src = ab.scan_cpp_arg_source(ab.CPP_ARG_SOURCE)
        rust_src = ab.scan_rust_cli_source(ab.RUST_MAIN_SOURCE)
        ctx = dict(ROUTER_CTX, preset="/x/preset.ini", preset_section={"jinja": "true"})
        variants = [{}, {"swa_full": False, "mmap": False, "flash_attn": "auto"}, {"kv_unified": False},
                    {"cache_type_k": "f16", "cache_type_v": "f16"}]
        for mode in ("router", "single"):
            for spec in ab.SPEC_CHOICES:
                for extra in variants:
                    cfg = ab.make_config(dict(extra, server_mode=mode, spec_type=spec))
                    for t in (0.0, 0.2):
                        rows = ab.parity_rows(cfg, t, ctx)
                        for f in ab.flag_tokens(ab.build_command("cpp", rows, "x")[1:]):
                            s = cpp_src.get(f)
                            self.assertTrue(s and not s["removed"] and s["server"], f"C++ {f} ({mode}, {spec}, {extra})")
                        for f in ab.flag_tokens(ab.build_command("rust", rows, "x")[1:]):
                            self.assertTrue(rust_src.get(f, {}).get("effective"), f"Rust {f} ({mode}, {spec}, {extra})")
        # Drapeaux de compatibilité ignorés par Rust : détectés comme sans effet, donc jamais envoyés à Rust.
        self.assertFalse(rust_src["--jinja"]["effective"])
        self.assertFalse(rust_src["--models-preset"]["effective"])
        self.assertTrue(cpp_src["--draft-max"]["removed"])


# ------------------------------------------------------------------------------------------------
# 4. Ordre ABBA
# ------------------------------------------------------------------------------------------------
class AbbaScheduleTests(unittest.TestCase):
    @staticmethod
    def letters(sched: Sequence[Dict[str, Any]], a: str = "cpp") -> str:
        return "".join("A" if c["engine"] == a else "B" for c in sched)

    def test_single_temperature_gives_abba_blocks(self) -> None:
        sched = ab.abba_schedule(4, [0.0], ["cpp", "rust"])
        self.assertEqual(self.letters(sched), "ABBAABBA")
        self.assertEqual([(c["rep"], c["engine"]) for c in sched],
                         [(0, "cpp"), (0, "rust"), (1, "rust"), (1, "cpp"), (2, "cpp"), (2, "rust"), (3, "rust"), (3, "cpp")])
        self.assertEqual([c["cell_index"] for c in sched], list(range(8)))
        self.assertEqual([c["position"] for c in sched], [0, 1] * 4)

    def test_two_temperatures_each_cell_once_and_balanced(self) -> None:
        sched = ab.abba_schedule(4, [0.0, 0.2], ["cpp", "rust"])
        self.assertEqual(len(sched), 16)
        self.assertEqual(len({(c["rep"], c["temperature"], c["engine"]) for c in sched}), 16)
        for t in (0.0, 0.2):
            firsts = [c["engine"] for c in sched if c["temperature"] == t and c["position"] == 0]
            self.assertEqual((firsts.count("cpp"), firsts.count("rust")), (2, 2))
            self.assertTrue(all(x != y for x, y in zip(firsts, firsts[1:])), "l'ordre doit alterner d'une répétition à l'autre")
        pos = {e: sum(i for i, c in enumerate(sched) if c["engine"] == e) for e in ("cpp", "rust")}
        self.assertEqual(pos["cpp"], pos["rust"])  # dérive linéaire (thermique, cache) compensée

    def test_engine_order_follows_the_engines_argument(self) -> None:
        sched = ab.abba_schedule(2, [0.0], ["rust", "cpp"])
        self.assertEqual([c["engine"] for c in sched], ["rust", "cpp", "cpp", "rust"])

    def test_requires_exactly_two_engines(self) -> None:
        for engines in (["cpp"], ["cpp", "rust", "cpp"]):
            with self.subTest(engines=engines), self.assertRaises(ab.UsageError):
                ab.abba_schedule(2, [0.0], engines)

    def test_duration_estimate(self) -> None:
        eta = ab.estimate_duration(20, 10, 512)
        self.assertAlmostEqual(eta["per_prompt_s"], 9.6, places=1)
        self.assertAlmostEqual(eta["per_cell_s"], 140.0, places=0)
        self.assertAlmostEqual(eta["total_s"], 2810, delta=1)
        self.assertEqual(eta["range_s"], [round(eta["total_s"] * 0.75), round(eta["total_s"] * 1.35)])


# ------------------------------------------------------------------------------------------------
# 5. Statistiques sur échantillons synthétiques
# ------------------------------------------------------------------------------------------------
class StatisticsTests(unittest.TestCase):
    def test_quantile_and_median(self) -> None:
        self.assertEqual(ab.median([3.0, 1.0, 2.0]), 2.0)
        self.assertEqual(ab.median([1.0, 2.0, 3.0, 4.0]), 2.5)
        self.assertEqual(ab.quantile([0.0, 10.0], 0.25), 2.5)
        self.assertIsNone(ab.median([]))

    def test_clear_ratio_effect_is_established(self) -> None:
        pairs = []
        for p in range(10):
            a0 = 1.0 + 0.3 * p
            for noise in (-0.02, -0.01, 0.0, 0.01, 0.02):
                a = a0 * (1.0 + noise)
                pairs.append((f"p{p}", a, a * 1.20 * (1.0 - noise / 2.0)))
        st = ab.paired_stats(pairs, "ratio", 2000, 7)
        self.assertEqual((st["n_pairs"], st["n_clusters"], st["tested_on"]), (50, 10, "log_ratio"))
        self.assertEqual(st["verdict"], ab.VERDICT_DIFF)
        self.assertTrue(st["ci_excludes_zero"])
        self.assertTrue(0.18 < st["rel"] < 0.22, st["rel"])
        self.assertGreater(st["rel_ci"][0], 0.0)
        self.assertLess(st["p_boot"], 0.01)

    def test_symmetric_noise_is_no_established_difference(self) -> None:
        pairs = [(f"p{p}", 1.0 + 0.3 * p, (1.0 + 0.3 * p) * math.exp(d)) for p in range(10) for d in (0.10, -0.10, 0.05, -0.05, 0.0)]
        st = ab.paired_stats(pairs, "ratio", 2000, 7)
        self.assertEqual(st["verdict"], ab.VERDICT_NONE)
        self.assertFalse(st["ci_excludes_zero"])
        self.assertLess(st["rel_ci"][0], 0.0)
        self.assertGreater(st["rel_ci"][1], 0.0)
        self.assertAlmostEqual(st["rel"], 0.0, places=9)

    def test_insufficient_data(self) -> None:
        self.assertEqual(ab.paired_stats([], "ratio", 100, 1)["verdict"], ab.VERDICT_INSUFFICIENT)
        one_prompt = [("p0", 1.0, 2.0), ("p0", 1.1, 2.1), ("p0", 0.9, 1.9)]
        self.assertEqual(ab.paired_stats(one_prompt, "ratio", 100, 1)["verdict"], ab.VERDICT_INSUFFICIENT)

    def test_difference_scale(self) -> None:
        st = ab.paired_stats([(f"r{i}", 100.0 + i, 70.0 + i) for i in range(5)], "diff", 1000, 3)
        self.assertEqual(st["tested_on"], "diff")
        self.assertIsNone(st["rel"])
        self.assertAlmostEqual(st["mean_diff"], -30.0)
        self.assertAlmostEqual(st["diff_ci"][0], -30.0)
        self.assertAlmostEqual(st["diff_ci"][1], -30.0)
        self.assertEqual(st["verdict"], ab.VERDICT_DIFF)

    def test_bootstrap_is_deterministic_for_a_seed(self) -> None:
        rng = random.Random(4)
        pairs = [(f"p{i % 6}", 1.0 + rng.random(), 1.05 + rng.random()) for i in range(30)]
        self.assertEqual(ab.paired_stats(pairs, "ratio", 500, 11), ab.paired_stats(pairs, "ratio", 500, 11))

    def test_hierarchical_bootstrap_resamples_prompts_first(self) -> None:
        boot = ab.hierarchical_bootstrap({"a": [0.0, 0.0, 0.0], "b": [10.0, 10.0, 10.0]}, 400, 5)
        self.assertEqual({round(x, 9) for x in boot}, {0.0, 5.0, 10.0})  # un tirage plat donnerait aussi 3,33 ; 6,67…

    def test_holm_step_down(self) -> None:
        self.assertEqual(ab.holm([0.01, 0.04, 0.03, None]), [True, False, False, None])
        self.assertEqual(ab.holm([0.001, 0.002, 0.003]), [True, True, True])

    def test_summary_pairs_by_prompt_and_publishes_every_repetition(self) -> None:
        cells: List[Dict[str, Any]] = []
        for r in range(3):
            for e in ("cpp", "rust"):
                f = 1.10 if e == "rust" else 1.0
                samples = [synth_sample(f"p{p}", wall_s=(1.0 + 0.5 * p + 0.01 * r) * f, ttft_s=0.2, completion_tokens=100)
                           for p in range(4)]
                if e == "rust" and r == 1:
                    samples.append(synth_sample("p9", ok=False))  # échec : compté, jamais apparié
                cells.append(synth_cell(len(cells), r, 0.0, e, samples, {"rss_max_mib": 17000.0 if e == "cpp" else 16000.0}))
        cells.append(synth_cell(len(cells), 3, 0.0, "rust", [synth_sample("p0", wall_s=99.0)], fatal="plantage"))
        summ = ab.compute_summary(cells, ["cpp", "rust"], [0.0], n_boot=500, seed=3)
        wall = find(summ["request_metrics"], "wall_s", 0.0)
        self.assertEqual(wall["reps"], [0, 1, 2])
        self.assertEqual([len(wall["per_rep_medians"][e]) for e in ("cpp", "rust")], [3, 3])
        self.assertEqual((wall["n_pairs"], wall["n_clusters"]), (12, 4))
        self.assertAlmostEqual(wall["rel"], 0.10, places=6)
        self.assertEqual(wall["verdict"], ab.VERDICT_DIFF)
        self.assertGreater(wall["rel_ci"][0], 0.0)
        self.assertTrue(wall["holm_significant"])
        self.assertEqual(len(wall["per_prompt"]), 4)
        ttft = find(summ["request_metrics"], "ttft_s", 0.0)
        self.assertEqual(ttft["verdict"], ab.VERDICT_NONE)
        self.assertAlmostEqual(ttft["rel"], 0.0, places=12)
        self.assertEqual(find(summ["request_metrics"], "decode_tps_server", 0.0)["verdict"], ab.VERDICT_INSUFFICIENT)
        self.assertEqual(summ["failed_requests"]["rust"]["0"], 1)
        rss = find(summ["cell_metrics"], "rss_max_mib", 0.0)
        self.assertEqual((rss["n_pairs"], len(rss["values"])), (3, 3))  # cellule fatale exclue
        self.assertEqual(rss["verdict"], ab.VERDICT_DIFF)
        self.assertEqual(summ["holm_family_size"], 5 + 9)


class OutputParityAnalysisTests(unittest.TestCase):
    def test_exact_text_rate_first_divergence_and_template(self) -> None:
        def cell(idx: int, engine: str, texts: List[str], toks: List[List[int]]) -> Dict[str, Any]:
            samples = [synth_sample(f"p{i}", text=t, gen_token_ids=k) for i, (t, k) in enumerate(zip(texts, toks))]
            return synth_cell(idx, 0, 0.0, engine, samples, templates=[{"prompt_id": f"p{i}", "rendered": f"<u>{i}</u>"} for i in range(3)])
        a = cell(0, "cpp", ["a b c d", "e f g", "h i j k l"], [[1, 2, 3, 4], [5, 6, 7], [8, 9, 10, 11, 12]])
        b = cell(1, "rust", ["a b c d", "e f g", "h i j X Y"], [[1, 2, 3, 4], [5, 6, 7], [8, 9, 10, 99, 98]])
        res = ab.parity_analysis([a, b], ["cpp", "rust"], [0.0])
        pt = res["per_temperature"][0]
        self.assertEqual(pt["n_pairs"], 3)
        self.assertAlmostEqual(pt["exact_text_rate"], 2 / 3)
        self.assertEqual(pt["median_first_divergence_token"], 3)
        self.assertEqual(pt["token_source"], ["tokenize"])
        self.assertEqual(pt["prompt_tokens_equal_rate"], 1.0)
        self.assertAlmostEqual(pt["mean_edit_distance_norm"], (0.0 + 0.0 + 2 / 5) / 3)
        self.assertTrue(pt["parity_expected"])
        self.assertEqual(res["template"], {"n_compared": 3, "equal_rate": 1.0})

    def test_word_fallback_and_no_parity_expected_above_zero(self) -> None:
        a = synth_cell(0, 0, 0.2, "cpp", [synth_sample("p0", text="un deux trois")])
        b = synth_cell(1, 0, 0.2, "rust", [synth_sample("p0", text="un deux quatre")])
        pt = ab.parity_analysis([a, b], ["cpp", "rust"], [0.2])["per_temperature"][0]
        self.assertEqual(pt["token_source"], ["words"])
        self.assertFalse(pt["parity_expected"])
        self.assertEqual(pt["median_first_divergence_token"], 2)
        self.assertIsNone(pt["mean_edit_distance_norm"])

    def test_self_consistency(self) -> None:
        cells = [synth_cell(0, 0, 0.0, "cpp", [synth_sample("p0", text="x")]), synth_cell(1, 0, 0.0, "rust", [synth_sample("p0", text="y")]),
                 synth_cell(2, 1, 0.0, "rust", [synth_sample("p0", text="z")]), synth_cell(3, 1, 0.0, "cpp", [synth_sample("p0", text="x")])]
        self.assertEqual(ab.parity_analysis(cells, ["cpp", "rust"], [0.0])["self_consistency_rate"], {"cpp": {"0": 1.0}, "rust": {"0": 0.0}})

    def test_edit_distance_helpers(self) -> None:
        self.assertEqual(ab.levenshtein("kitten", "sitting"), 3)
        self.assertEqual(ab.levenshtein([], [1, 2]), 2)
        self.assertEqual(ab.common_prefix_len([1, 2, 3], [1, 2, 4]), 2)


# ------------------------------------------------------------------------------------------------
# 6. Normalisation des échantillons et lecture des sondes / journaux
# ------------------------------------------------------------------------------------------------
VMMAP_SAMPLE = """Process:         llama-server [4242]
Physical footprint:         1.5G
Physical footprint (peak):  1.7G
----

                                VIRTUAL RESIDENT    DIRTY  SWAPPED VOLATILE   NONVOL    EMPTY   REGION
REGION TYPE                        SIZE     SIZE     SIZE     SIZE     SIZE     SIZE     SIZE    COUNT (non-coalesced)
===========                     ======= ========    =====  ======= ========   ======    =====  =======
MALLOC_SMALL                      8192K      32K      32K       0K       0K       0K       0K        2
mapped file                       16.0G    15.5G       0K       0K       0K       0K       0K       12
dyld private memory                160K       56       56       0K       0K       0K       0K        4
===========                     ======= ========    =====  ======= ========   ======    =====  =======
TOTAL                             17.2G    16.9G     1.2G    64.0M       0K       0K       0K      262
"""


class SampleAndProbeParsingTests(unittest.TestCase):
    def test_normalize_cpp_sample(self) -> None:
        res = {"ok": True, "status": 200, "error": None, "ttft_s": 0.3, "last_token_s": 2.3, "wall_s": 2.35, "first_byte_s": 0.1,
               "text": "bonjour", "finish_reason": "stop", "n_chunks": 101, "reasoning_chars": 0, "rust_engine": None,
               "timings": {"predicted_n": 101, "predicted_ms": 2000.0, "prompt_n": 20, "cache_n": 5, "prompt_ms": 100.0,
                           "predicted_per_second": 50.5, "prompt_per_second": 200.0, "draft_n": 40, "draft_n_accepted": 30},
               "usage": {"completion_tokens": 101, "prompt_tokens": 25}}
        s = ab.normalize_sample(res, {"engine": "cpp", "prompt_id": "p0"})
        self.assertTrue(s["ok"])
        self.assertEqual((s["engine"], s["prompt_id"], s["completion_tokens"], s["prompt_tokens"]), ("cpp", "p0", 101, 25))
        self.assertAlmostEqual(s["decode_tps_client"], 100 / 2.0)
        self.assertEqual((s["decode_tps_server"], s["prompt_tps_server"]), (50.5, 200.0))
        self.assertEqual((s["spec_drafted"], s["spec_accepted"]), (40, 30))
        self.assertIsNone(s["gen_token_ids"])

    def test_normalize_rust_sample_with_fallbacks(self) -> None:
        res = {"ok": True, "status": 200, "error": None, "ttft_s": 0.1, "last_token_s": 0.6, "wall_s": 0.61, "text": "salut",
               "timings": {"predicted_n": 11, "predicted_ms": 500.0, "prompt_n": 10, "prompt_ms": 50.0},
               "rust_engine": {"spec": {"drafted": 12, "accepted": 9, "steps": 4}}}
        s = ab.normalize_sample(res, {"engine": "rust"})
        self.assertAlmostEqual(s["decode_tps_server"], 22.0)
        self.assertAlmostEqual(s["prompt_tps_server"], 200.0)
        self.assertAlmostEqual(s["decode_tps_client"], 20.0)
        self.assertEqual((s["spec_drafted"], s["spec_accepted"], s["spec_steps"], s["prompt_tokens"]), (12, 9, 4, 10))

    def test_failed_request_is_not_ok(self) -> None:
        s = ab.normalize_sample({"ok": False, "status": 500, "error": "HTTP 500: boom", "text": ""}, {"engine": "cpp"})
        self.assertFalse(s["ok"])
        self.assertEqual(s["error"], "HTTP 500: boom")

    def test_parse_size_and_vmmap(self) -> None:
        self.assertEqual(ab.parse_size("912K"), 912 * 1024.0)
        self.assertEqual(ab.parse_size("56"), 56.0)
        self.assertEqual(ab.parse_size("1.5G"), 1.5 * GIB)
        self.assertIsNone(ab.parse_size("abc"))
        vm = ab.parse_vmmap_summary(VMMAP_SAMPLE)
        self.assertEqual(vm["phys_footprint_bytes"], 1.5 * GIB)
        self.assertAlmostEqual(vm["phys_footprint_peak_bytes"], 1.7 * GIB)
        self.assertAlmostEqual(vm["resident_bytes"], 16.9 * GIB)
        self.assertAlmostEqual(vm["virtual_bytes"], 17.2 * GIB)
        self.assertAlmostEqual(vm["dirty_bytes"], 1.2 * GIB)
        self.assertEqual(vm["swapped_bytes"], 64.0 * MIB)
        self.assertEqual(vm["mapped_file_resident_bytes"], 15.5 * GIB)

    def test_parse_footprint_json_counts_mapped_weights(self) -> None:
        d = {"total footprint": 123, "summary": {"total": {"dirty": 1000, "swapped": 100, "clean": 5000, "reclaimable": 50, "wired": 0},
                                                 "mapped file": {"dirty": 10, "clean": 4900}, "MALLOC_SMALL": {"dirty": 600, "clean": 0}},
             "processes": [{"pid": 1, "name": "llama-server", "footprint": 900,
                            "auxiliary": {"phys_footprint": 950, "phys_footprint_peak": 990}}]}
        fp = ab.parse_footprint_json(d)
        self.assertEqual(fp["resident_total_bytes"], (1000 - 100) + 5000 + 50)
        self.assertEqual(fp["mapped_file_bytes"], 4910)
        self.assertEqual(fp["total_footprint_bytes"], 123)
        self.assertEqual(fp["processes"][0]["phys_footprint"], 950)

    def test_parse_ioreg(self) -> None:
        stats = '| |   "PerformanceStatistics" = {"In use system memory"=17179869184,"Alloc system memory"=18253611008,"Device Utilization %"=37}'
        self.assertEqual(ab.parse_ioreg_gpu_stats(stats),
                         {"in_use_bytes": 17179869184.0, "alloc_bytes": 18253611008.0, "device_utilization_pct": 37.0})
        agx = ('+-o AGXDeviceUserClient  <class AGXDeviceUserClient>\n  {\n    "IOUserClientCreator" = "pid 4242, llama-server"\n'
               '    "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=1000},{"API"="Metal","accumulatedGPUTime"=500})\n  }\n'
               '+-o AGXDeviceUserClient  <class AGXDeviceUserClient>\n  {\n    "IOUserClientCreator" = "pid 7, WindowServer"\n'
               '    "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=999999})\n  }\n')
        self.assertEqual(ab.parse_ioreg_gpu_time(agx, [4242, 4243]), {4242: 1500.0, 4243: 0.0})

    def test_parse_server_log_checks_effective_configuration(self) -> None:
        cfg = ab.make_config()
        cmd = ["x", "--spec-type", "none"]
        rust_ok = ab.parse_server_log(fake_server_log("rust", cmd, 2048), "rust", cfg)
        self.assertEqual(rust_ok["mismatches"], [])
        self.assertEqual(rust_ok["observed"]["banner_version"], "v7")
        rust_bad = ab.parse_server_log(fake_server_log("rust", cmd, 8192), "rust", cfg)
        self.assertEqual([m["key"] for m in rust_bad["mismatches"]], ["cache_ram_mib"])
        cpp = ab.parse_server_log(fake_server_log("cpp", cmd, 0), "cpp", cfg)
        self.assertEqual(cpp["mismatches"], [])
        self.assertEqual(cpp["observed"]["swa_full"], "true")
        self.assertIn("router_child_args", cpp["observed"])
        empty = ab.parse_server_log("", "cpp", cfg)
        self.assertTrue(all(c["ok"] is None for c in empty["checks"]))

    def test_load_prompts_from_files_and_holdout_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d)
            (dd / "p.jsonl").write_text('{"id": "a", "instruction": "Un"}\n{"prompt": "Deux"}\n', encoding="utf-8")
            prompts, src = ab.load_prompts(None, str(dd / "p.jsonl"), None)
            self.assertEqual([p["id"] for p in prompts], ["a", "file:1"])
            self.assertEqual(prompts[0]["sha256"], hashlib.sha256("Un".encode("utf-8")).hexdigest())
            self.assertEqual((prompts[0]["chars"], src["kind"]), (2, "file"))
            (dd / "p.json").write_text(json.dumps(["x", {"id": "k", "text": "y"}]), encoding="utf-8")
            self.assertEqual([p["id"] for p in ab.load_prompts(None, str(dd / "p.json"), None)[0]], ["file:0", "k"])
            (dd / "p.txt").write_text("# commentaire\nligne 1\n\nligne 2\n", encoding="utf-8")
            self.assertEqual([p["text"] for p in ab.load_prompts(None, str(dd / "p.txt"), None)[0]], ["ligne 1", "ligne 2"])
            limited, src = ab.load_prompts(None, str(dd / "p.txt"), 1)
            self.assertEqual(len(limited), 1)
            self.assertIn("(limite 1)", src["label"])
        for suite, pfile in ((None, None), ("dev42", "x.txt")):
            with self.assertRaises(ab.UsageError):
                ab.load_prompts(suite, pfile, None)
        with self.assertRaises(ab.UsageError):  # règle G3 : suite holdout refusée avant tout chargement
            ab.load_prompts("pholdout_v4_60", None, None)


# ------------------------------------------------------------------------------------------------
# 7. Noms de sortie et liens
# ------------------------------------------------------------------------------------------------
class OutputNamingTests(unittest.TestCase):
    def test_output_names_follow_the_repository_convention(self) -> None:
        slug = "engine_ab_fake_model_prompts_r2"
        pattern = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}_[a-z0-9_]+\.json$")
        p = ab.output_paths(ab.parse_args([]), slug, STAMP)
        self.assertEqual(Path(p["results_json"]), ab.OUTPUT_DIR / f"{STAMP}_{slug}.json")
        self.assertRegex(Path(p["results_json"]).name, pattern)
        self.assertEqual(Path(p["report_md"]), Path(p["results_json"]).with_suffix(".md"))
        self.assertEqual(Path(p["work_dir"]), ab.WORK_ROOT / f"{STAMP}_{slug}")
        with tempfile.TemporaryDirectory() as d:
            for given, expected in (("foo.json", f"{STAMP}_foo.json"), ("foo", f"{STAMP}_foo.json"),
                                    ("2026-10-20_foo.json", f"{STAMP}_foo.json"), ("2026-10-20_0930_foo.json", "2026-10-20_0930_foo.json")):
                with self.subTest(given=given):
                    p = ab.output_paths(ab.parse_args(["--out", str(Path(d) / given)]), slug, STAMP)
                    self.assertEqual(Path(p["results_json"]).name, expected)
                    self.assertEqual(Path(p["report_md"]).name, expected[:-5] + ".md")

    def test_slug(self) -> None:
        self.assertEqual(ab.make_slug("gemma4:26b-a4b", {"suite": "dev42", "limit": 10}, 5, "off"), "engine_ab_gemma4_26b_a4b_dev42l10_r5")
        self.assertEqual(ab.make_slug("gemma4:26b-a4b", {"kind": "file", "path": "x/my prompts.jsonl", "limit": None}, 3, "ngram-mod"),
                         "engine_ab_gemma4_26b_a4b_my_prompts_r3_ngram_mod")

    def test_links_are_relative_from_output(self) -> None:
        self.assertEqual(ab._link(ab.SCRIPT_PATH, ab.OUTPUT_DIR / "x.md"), "../.agents/skills/moa-bench-harness/scripts/engine_ab.py")

    def test_disk_threshold_matches_preflight(self) -> None:
        self.assertEqual(ab.min_free_disk_gb(ab.make_config()), 10.0)
        self.assertEqual(ab.min_free_disk_gb(ab.make_config({"models_max": 4})), 15.0)


# ------------------------------------------------------------------------------------------------
# 8. Run complet de bout en bout avec des faux (aucun processus réel)
# ------------------------------------------------------------------------------------------------
class EndToEndFakeRunTests(unittest.TestCase):
    """4 répétitions × 2 températures × 2 moteurs = 16 cellules, 4 prompts, faux moteurs déterministes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.world = FakeWorld()
        cls.argv = base_argv(cls.dir, "--reps", "4", "--temperature", "0.0", "0.2")
        with mock.patch.dict(os.environ, {"LLAMA_ARG_CTX_SIZE": "999", "LLAMA_SPEC_TYPE": "ngram-cache"}):
            cls.rc, cls.out, cls.err = run_main(cls.argv, make_deps(cls.world))
        cls.json_path = cls.dir / f"{STAMP}_engine_ab_fake.json"
        cls.report_path = cls.json_path.with_suffix(".md")
        cls.res = json.loads(cls.json_path.read_text(encoding="utf-8")) if cls.json_path.exists() else {}
        cls.report = cls.report_path.read_text(encoding="utf-8") if cls.report_path.exists() else ""

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_run_completes_without_protocol_violation(self) -> None:
        self.assertEqual(self.rc, 0, self.err + self.out[-2000:])
        self.assertEqual(self.res["status"], "complete")
        self.assertEqual(self.world.violations, [])
        self.assertEqual(self.res["schema"], ab.SCHEMA)

    def test_fresh_server_per_cell_in_abba_order_with_exact_commands(self) -> None:
        sched = self.res["schedule"]
        self.assertEqual(len(self.world.servers), 16)
        self.assertEqual([s["engine"] for s in self.world.servers], [c["engine"] for c in sched])
        for s, c in zip(self.world.servers, sched):
            self.assertEqual(s["cmd"], self.res["commands"][ab._tkey(c["temperature"])][c["engine"]])
            self.assertEqual(s["stop_calls"], 1)

    def test_server_environment_is_sanitized(self) -> None:
        self.assertIn("LLAMA_ARG_CTX_SIZE", self.res["env_removed"])
        self.assertIn("LLAMA_SPEC_TYPE", self.res["env_removed"])
        for s in self.world.servers:
            self.assertFalse([k for k in s["env_keys"] if k.startswith("LLAMA_ARG_") or k == "LLAMA_SPEC_TYPE"])

    def test_health_then_discarded_warmup_then_each_prompt_once(self) -> None:
        texts = [p["instruction"] for p in PROMPTS]
        for s in self.world.servers:
            reqs = s["requests"]
            first_stream = next(i for i, r in enumerate(reqs) if r[0] == "STREAM")
            self.assertIn(("GET", "/health", 503), reqs[:first_stream])
            self.assertIn(("GET", "/health", 200), reqs[:first_stream])
            payloads = stream_payloads(s)
            warm = payloads[0]
            self.assertEqual((warm["messages"][-1]["content"], warm["max_tokens"], warm["temperature"]), (ab.WARMUP_PROMPT, 16, 0.0))
            self.assertEqual([p["messages"][-1]["content"] for p in payloads[1:]], texts)  # première exposition
        for c in self.res["cells"]:
            self.assertEqual([x["prompt_id"] for x in c["samples"]], [p["id"] for p in PROMPTS])

    def test_request_body_identical_for_both_engines(self) -> None:
        by: Dict[Tuple[float, str], Dict[str, set]] = {}
        for s in self.world.servers:
            for p in stream_payloads(s)[1:]:
                key = (p["temperature"], p["messages"][-1]["content"])
                by.setdefault(key, {}).setdefault(s["engine"], set()).add(json.dumps(p, sort_keys=True))
        self.assertEqual(len(by), 8)
        for key, d in by.items():
            self.assertEqual(len(d["cpp"]), 1, key)
            self.assertEqual(d["cpp"], d["rust"], key)

    def test_results_json_keeps_raw_samples_config_commands_and_binaries(self) -> None:
        for k in ("config", "config_hash", "commands", "parity_table", "unsupported", "payload_template", "binaries", "schedule",
                  "cells", "summary", "parity", "qa", "not_proven", "tool", "args", "prompts", "eta"):
            self.assertIn(k, self.res)
        self.assertEqual(self.res["binaries"]["cpp"]["sha256"], "c" * 64)
        self.assertEqual(self.res["binaries"]["rust"]["sha256"], "e" * 64)
        self.assertEqual(self.res["qa"]["versions"], {"cpp_version_output": "version: 9999 (fake)", "rust_self_reported": "v7-fake"})
        self.assertEqual(len(self.res["cells"]), 16)
        for c in self.res["cells"]:
            self.assertEqual(len(c["samples"]), len(PROMPTS))
            for s in c["samples"]:
                for k in ("wall_s", "ttft_s", "decode_tps_client", "decode_tps_server", "prompt_tps_server", "completion_tokens", "text"):
                    self.assertIsNotNone(s[k], k)
                self.assertIsInstance(s["gen_token_ids"], list)

    def test_cell_metrics_include_mapped_weights_cpu_and_gpu(self) -> None:
        for c in self.res["cells"]:
            m = c["metrics"]
            for k, v in EXPECTED_CELL_METRICS[c["engine"]].items():
                self.assertAlmostEqual(m[k], v, places=3, msg=f"{c['engine']} {k}")
            self.assertGreater(m["rss_max_mib"], 5 * m["phys_footprint_max_mib"])  # le RSS compte les poids projetés
            self.assertEqual(m["n_failed"], 0)

    def test_statistics_verdicts(self) -> None:
        req, cell = self.res["summary"]["request_metrics"], self.res["summary"]["cell_metrics"]
        dec = find(req, "decode_tps_client", 0.0)
        self.assertEqual(dec["verdict"], ab.VERDICT_DIFF)
        self.assertGreater(dec["rel_ci"][0], 0.0)
        self.assertAlmostEqual(dec["rel"], 49.5 / 45.0 - 1.0, delta=0.02)
        self.assertEqual(find(req, "wall_s", 0.0)["verdict"], ab.VERDICT_DIFF)
        self.assertLess(find(req, "wall_s", 0.0)["rel"], 0.0)
        toks = find(req, "completion_tokens", 0.0)
        self.assertEqual(toks["verdict"], ab.VERDICT_NONE)
        self.assertAlmostEqual(toks["rel"], 0.0, places=12)
        cpu = find(cell, "cpu_ms_per_token", 0.0)
        self.assertEqual(cpu["verdict"], ab.VERDICT_DIFF)
        self.assertAlmostEqual(cpu["rel"], 1.6 / 2.1 - 1.0, places=4)
        for r in req:
            self.assertEqual(r["reps"], [0, 1, 2, 3])
            self.assertEqual([len(r["per_rep_medians"][e]) for e in ("cpp", "rust")], [4, 4])  # toutes les répétitions publiées
        self.assertEqual(len(find(cell, "rss_max_mib", None)["values"]), 8)

    def test_output_parity_at_zero_temperature(self) -> None:
        par = self.res["parity"]
        t0 = next(p for p in par["per_temperature"] if p["temperature"] == 0.0)
        self.assertEqual(t0["n_pairs"], 16)
        self.assertAlmostEqual(t0["exact_text_rate"], 0.75)
        self.assertEqual(t0["median_first_divergence_token"], DIVERGENCE_TOKEN)
        self.assertEqual(t0["token_source"], ["tokenize"])
        self.assertEqual(t0["prompt_tokens_equal_rate"], 1.0)
        self.assertEqual(set(t0["exact_text_rate_per_rep"].values()), {0.75})
        t2 = next(p for p in par["per_temperature"] if p["temperature"] == 0.2)
        self.assertFalse(t2["parity_expected"])
        self.assertEqual(par["template"], {"n_compared": 4, "equal_rate": 1.0})
        self.assertEqual(par["self_consistency_rate"]["cpp"]["0"], 1.0)
        self.assertEqual(par["self_consistency_rate"]["rust"]["0"], 1.0)

    def test_quality_controls(self) -> None:
        qa = self.res["qa"]
        self.assertEqual(qa["observed_config_mismatches"], [])
        self.assertTrue(qa["same_model_file"])
        self.assertEqual(qa["fatal_cells"], [])
        self.assertEqual(qa["gpu_residual_after_cooldown_mib_max"], 0.0)

    def test_report_structure_one_page_summary_first(self) -> None:
        lines = self.report.splitlines()
        self.assertTrue(lines[0].startswith("# A/B moteurs d'inférence : llama-server C++ (A) contre llama-server-rs (Rust) (B)"))
        self.assertRegex(lines[2], r"^\*\*Date\*\*: \d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
        heads = ["## 1. Synthèse", "### Ce qui n'est PAS prouvé", "## 2. Protocole et configuration", "### Commandes exactes",
                 "### Parité des options", "### Options non prises en charge par un moteur", "## 3. Résultats détaillés",
                 "## 4. Mémoire, CPU et GPU", "## 5. Parité des sorties", "## 7. Contrôles qualité"]
        idx = [self.report.index(h) for h in heads]
        self.assertEqual(idx, sorted(idx))
        summary = self.report[self.report.index("## 1. Synthèse"):self.report.index("## 2. Protocole")]
        self.assertLess(len(summary.splitlines()), 70)
        self.assertIn("B/A − 1 [IC95 %]", summary)
        self.assertIn("écart établi (B plus haut)", summary)
        self.assertIn("Parité des sorties à T=0", summary)
        self.assertNotIn("## 6.", self.report)  # pas de section spéculative sans décodage spéculatif
        self.assertIsNone(NO_SUPERLATIVES.search(self.report))

    def test_report_lists_commands_parity_and_every_unsupported_option(self) -> None:
        section = self.report[self.report.index("### Commandes exactes"):self.report.index("### Parité des options")]
        self.assertIn("--cache-ram 2048 --swa-full -kvu", section)
        self.assertIn("--cache-ram 2048 --swa-full on", section)
        unsupported = self.report[self.report.index("### Options non prises en charge"):self.report.index("### Binaires")]
        for u in self.res["unsupported"]:
            self.assertIn(f"`{u['option']}`", unsupported)
        self.assertIn("aucun écart établi", self.report)

    def test_report_links_resolve(self) -> None:
        targets = re.findall(r"\]\(([^)]+)\)", self.report)
        self.assertTrue(targets)
        for t in targets:
            if "://" in t or t.startswith("#"):
                continue
            self.assertTrue((self.report_path.parent / t.split("#")[0]).resolve().exists(), t)

    def test_report_is_regenerated_identically_from_the_json(self) -> None:
        self.assertEqual(ab.render_report(self.res, self.report_path, self.json_path), self.report)
        rc, out, err = run_main(["--report-from", str(self.json_path), "--no-index"], {})
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.report_path.read_text(encoding="utf-8"), self.report)


class SpeculativeFakeRunTests(unittest.TestCase):
    def test_same_ngram_algorithm_measured_at_first_exposure(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d)
            world = FakeWorld()
            rc, out, err = run_main(base_argv(dd, "--spec", "ngram-simple", "--reps", "2", "--temperature", "0.0"), make_deps(world))
            self.assertEqual(rc, 0, err)
            res = json.loads((dd / f"{STAMP}_engine_ab_fake.json").read_text(encoding="utf-8"))
            report = (dd / f"{STAMP}_engine_ab_fake.md").read_text(encoding="utf-8")
        cpp_cmd, rust_cmd = res["commands"]["0"]["cpp"], res["commands"]["0"]["rust"]
        for k in ("--spec-type", "--spec-ngram-simple-size-n", "--spec-ngram-simple-size-m", "--spec-ngram-simple-min-hits"):
            self.assertIsNotNone(cmd_value(cpp_cmd, k))
            self.assertEqual(cmd_value(cpp_cmd, k), cmd_value(rust_cmd, k))
        self.assertEqual(cmd_value(cpp_cmd, "--spec-type"), "ngram-simple")
        for e in ("cpp", "rust"):
            self.assertGreater(res["spec"][e]["0"]["drafted"], 0)
            self.assertEqual(len(res["spec"][e]["0"]["per_rep"]), 2)
        texts = [p["instruction"] for p in PROMPTS]
        for s in world.servers:  # serveur neuf par cellule et chaque prompt une seule fois : jamais de 2e passe
            self.assertEqual([p["messages"][-1]["content"] for p in stream_payloads(s)[1:]], texts)
        self.assertIn("## 6. Décodage spéculatif (première exposition)", report)
        self.assertTrue(any("première exposition" in x for x in res["not_proven"]))
        self.assertTrue(res["paths"]["results_json"].endswith("_engine_ab_fake.json"))


class FailureModeTests(unittest.TestCase):
    def run_fake(self, world: FakeWorld, *extra: str) -> Tuple[int, str, str, Dict[str, Any], str]:
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d)
            rc, out, err = run_main(base_argv(dd, "--reps", "1", "--temperature", "0.0", *extra), make_deps(world))
            jp = dd / f"{STAMP}_engine_ab_fake.json"
            res = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}
            rep = jp.with_suffix(".md").read_text(encoding="utf-8") if jp.with_suffix(".md").exists() else ""
        return rc, out, err, res, rep

    def test_running_engine_aborts_before_starting_any_server(self) -> None:
        world = FakeWorld(foreign=[{"pid": 4242, "name": "llama-server", "comm": "/opt/llama-server"}])
        rc, out, err, res, rep = self.run_fake(world)
        self.assertEqual(rc, 1)
        self.assertEqual(world.servers, [])
        self.assertEqual(res["status"], "aborted")
        self.assertTrue(res["cells"][0]["fatal"].startswith("contention"))
        self.assertIn("Run aborted", rep)

    def test_allow_contention_runs_and_says_so(self) -> None:
        world = FakeWorld(foreign=[{"pid": 4242, "name": "llama-server", "comm": "/opt/llama-server"}])
        rc, out, err, res, rep = self.run_fake(world, "--allow-contention")
        self.assertEqual((rc, res["status"], len(world.servers)), (0, "complete", 2))
        self.assertTrue(res["qa"]["contention"])
        self.assertTrue(any("moteurs étrangers" in x for x in res["not_proven"]))

    def test_busy_port_aborts_without_touching_the_owner(self) -> None:
        world = FakeWorld(port_free=False)
        rc, out, err, res, rep = self.run_fake(world)
        self.assertEqual((rc, world.servers), (1, []))
        self.assertIn("déjà occupé", res["cells"][0]["fatal"])

    def test_server_dying_at_start_is_fatal_and_stopped(self) -> None:
        world = FakeWorld(die_at_start=0)
        rc, out, err, res, rep = self.run_fake(world)
        self.assertEqual(rc, 1)
        self.assertEqual([s["stop_calls"] for s in world.servers], [1])
        self.assertIn("arrêté au démarrage", res["cells"][0]["fatal"])
        self.assertEqual(world.violations, [])

    def test_low_disk_refuses_before_any_server(self) -> None:
        world = FakeWorld(disk_gb=9.0)
        rc, out, err, res, rep = self.run_fake(world)
        self.assertEqual((rc, world.servers), (2, []))
        self.assertIn("disque libre 9.0 GiB < 10.0 GiB", err)

    def test_effective_configuration_mismatch_is_reported(self) -> None:
        rc, out, err, res, rep = self.run_fake(FakeWorld(rust_log_cache_ram=8192))
        self.assertEqual(rc, 0)
        mism = res["qa"]["observed_config_mismatches"]
        self.assertEqual([m["engine"] for m in mism], ["rust"])
        self.assertEqual(mism[0]["mismatches"][0]["key"], "cache_ram_mib")
        self.assertIn("1 cellule(s) avec écart", rep)

    def test_resume_runs_only_the_missing_cells(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d)
            argv = base_argv(dd, "--reps", "2", "--temperature", "0.0")
            w1 = FakeWorld(fail_warmup_at=2)
            rc1, _, _ = run_main(argv, make_deps(w1))
            res1 = json.loads((dd / f"{STAMP}_engine_ab_fake.json").read_text(encoding="utf-8"))
            self.assertEqual((rc1, res1["status"], len(w1.servers)), (1, "aborted", 3))
            self.assertIn("échauffement en échec", res1["cells"][-1]["fatal"])
            w2 = FakeWorld()
            rc2, _, err2 = run_main(argv + ["--resume", str(dd / "work")], make_deps(w2))
            res2 = json.loads((dd / f"{STAMP}_engine_ab_fake.json").read_text(encoding="utf-8"))
        self.assertEqual(rc2, 0, err2)
        self.assertEqual(res2["status"], "complete")
        self.assertEqual([s["engine"] for s in w2.servers], [c["engine"] for c in res2["schedule"][2:]])
        self.assertEqual(sorted(c["cell_index"] for c in res2["cells"]), [0, 1, 2, 3])
        self.assertFalse([c for c in res2["cells"] if c.get("fatal")])


# ------------------------------------------------------------------------------------------------
# 9. --dry-run de bout en bout
# ------------------------------------------------------------------------------------------------
class DryRunTests(unittest.TestCase):
    def test_dry_run_prints_exact_commands_parity_and_starts_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            world = FakeWorld()
            deps = make_deps(world)
            argv = base_argv(Path(d), "--reps", "2", "--dry-run")
            rc, out, err = run_main(argv, deps)
            plan = ab.build_plan(ab.parse_args(argv), deps["probe"], deps)
            self.assertEqual(rc, 0, err + out)
            self.assertEqual((world.servers, world.http_calls), ([], 0))
            self.assertIn("Ordre ABBA (8 cellules, 1 serveur neuf par cellule) : A B B A B A A B", out)
            for cmds in plan["commands"].values():
                for e in ("cpp", "rust"):
                    self.assertIn(f"[{e}] {shlex.join(cmds[e])}", out)
            for r in plan["parity_table"]:
                self.assertRegex(out, rf"(?m)^{re.escape(r['option'][:28])}\s")
            self.assertIn("--- Options NON prises en charge par un moteur", out)
            for u in plan["unsupported"]:
                self.assertIn(f"- {u['option']}={u['value']} : {u['engine']} {u['status']}", out)
            self.assertIn("Aucun processus démarré (--dry-run).", out)
            self.assertFalse(Path(plan["paths"]["results_json"]).exists())
            self.assertFalse(Path(plan["paths"]["work_dir"]).exists())

    def test_dry_run_exit_code_reports_a_refused_plan(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            world = FakeWorld()
            rc, out, err = run_main(base_argv(Path(d), "--set", "top_k=20", "--dry-run"), make_deps(world))
        self.assertEqual(rc, 2)
        self.assertIn("⛔ Le run réel serait REFUSÉ", out)
        self.assertIn("top_k=20", out)
        self.assertEqual(world.servers, [])

    def test_dry_run_warns_about_running_engines_and_low_disk(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            world = FakeWorld(foreign=[{"pid": 4242, "name": "llama-server", "comm": "/opt/llama-server"}], disk_gb=8.0)
            rc, out, err = run_main(base_argv(Path(d), "--dry-run"), make_deps(world))
        self.assertEqual(rc, 0)
        self.assertIn("⚠ moteur déjà actif : PID 4242", out)
        self.assertIn("le run réel sera refusé au démarrage", out)

    def test_cli_defaults_match_the_specification(self) -> None:
        a = ab.parse_args([])
        self.assertEqual((a.reps, a.temperature, a.engines, a.spec, a.model), (5, [0.0, 0.2], "cpp,rust", None, "gemma4:26b-a4b"))
        with tempfile.TemporaryDirectory() as d:
            world = FakeWorld()
            deps = make_deps(world)
            plan = ab.build_plan(ab.parse_args(base_argv(Path(d))), deps["probe"], deps)
        cfg = plan["config"]
        self.assertEqual((cfg["seed"], cfg["max_tokens"], cfg["spec_type"], cfg["port"]), (42, 512, "off", 8099))
        self.assertEqual((plan["temperatures"], plan["reps"], len(plan["schedule"])), ([0.0, 0.2], 5, 20))

    def test_engine_order_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            world = FakeWorld()
            deps = make_deps(world)
            plan = ab.build_plan(ab.parse_args(base_argv(Path(d), "--engines", "rust,cpp")), deps["probe"], deps)
            self.assertEqual((plan["engines_order"], plan["schedule"][0]["engine"]), (["rust", "cpp"], "rust"))
            for bad in ("cpp,cpp", "cpp,vllm", "cpp"):
                rc, out, err = run_main(base_argv(Path(d), "--engines", bad, "--dry-run"), deps)
                self.assertEqual(rc, 2, bad)
                self.assertIn("--engines", err)
        self.assertEqual(world.servers, [])


@unittest.skipUnless(sys.platform == "darwin", "sonde système macOS")
class RealRepositoryDryRunTest(unittest.TestCase):
    def test_dry_run_on_the_real_repository_starts_nothing(self) -> None:
        r = subprocess.run([sys.executable, str(SCRIPTS / "engine_ab.py"), "--model", "gemma4:26b-a4b", "--suite", "dev42",
                            "--limit", "3", "--reps", "2", "--dry-run", "--no-index"],
                           capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        self.assertIn(r.returncode, (0, 2), r.stderr + r.stdout[-3000:])
        self.assertIn("Aucun processus démarré (--dry-run).", r.stdout)
        self.assertIn("Ordre ABBA (8 cellules", r.stdout)
        self.assertIn("[cpp] ", r.stdout)
        self.assertIn("[rust] ", r.stdout)


if __name__ == "__main__":
    unittest.main()
