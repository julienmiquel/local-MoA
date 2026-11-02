#!/usr/bin/env python3
"""Hill climbing over the quantization recipe of a GGUF (gemma-4 26B-A4B, llamaserver.rust v7).

Objective : minimise the bytes read per decoded token (deterministic, from `llama-quantize --dry-run`,
            routed-expert tensors weighted 8/128) — the proxy for decode speed on a bandwidth-bound GPU —
Constraint: mean KL-divergence vs the original <= tau AND top-1 agreement >= min_top1, both measured with
            `llama-perplexity --kl-divergence` on a DEV text slice; the final state is confirmed ONCE on a
            HOLDOUT text slice (moa-research-loop discipline).

Phases    : 1) probe the first notch of every coordinate from START and rank coordinates by efficiency
               (saved MiB/token per unit of measured KLD);
            2) greedy breadth-first climb, one notch per move, every candidate quantized FROM THE ORIGINAL
               with the full recipe (never chained); a rejected move blocks its coordinate;
            3) confirm the final state on the holdout slice (revert the last accepted move on failure),
               install the winner in models/gguf and point the alias symlink at it.

Disk      : one candidate slot (work/candidate.gguf, ~14 GB) + one base log-prob file at a time.
Usage     : see `--help`; `--plan-only` sizes the whole move table with dry runs only (no GPU, no disk).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve()
RS_ROOT = HERE.parents[1]
REPO_ROOT = HERE.parents[2]
LLAMA_BIN = REPO_ROOT / "llama.cpp" / "build" / "bin"
QUANTIZE = LLAMA_BIN / "llama-quantize"
PERPLEXITY = LLAMA_BIN / "llama-perplexity"
BENCH = LLAMA_BIN / "llama-bench"
OUTPUT_DIR = REPO_ROOT / "output"
MIB = 1024 ** 2
GB = 1000 ** 3
EXPERT_ACTIVE_FRACTION = 8 / 128  # gemma4 26B-A4B : 8 experts routés sur 128

TYPE_SHORT = {
    "q8_0": "8", "q6_k": "6k", "q5_k": "5k", "q4_k": "4k", "q5_1": "51", "q5_0": "50",
    "iq4_nl": "4nl", "iq4_xs": "4xs", "q3_k": "3k",
}


@dataclass(frozen=True)
class Coord:
    key: str
    label: str
    pattern: Optional[str]          # None => token embedding (--token-embedding-type)
    ladder: Tuple[str, ...]         # index 0 = today's type
    pinned: Tuple[str, ...] = ()    # --tensor-type rules placed BEFORE this coordinate's rule (first match wins)
    optional: bool = False


KQ = ("q8_0", "q6_k", "q5_k", "q4_k")            # k-quant ladder (ne0 % 256 == 0)
B32 = ("q8_0", "q5_1", "q5_0", "iq4_nl")          # block-32 ladder (dense ffn_down, ne0 = 2112)
XQ = ("q5_1", "q5_0", "iq4_nl")                   # ffn_down_exps ladder (ne0 = 704)
GXQ = ("q4_k", "iq4_xs", "q3_k")                  # ffn_gate_up_exps ladder (ne0 = 2816)

# Depth bands: early blk.0-7 stay frozen at today's types; Climb v3 splits mid (8-19) into M1 (8-13) + M2 (14-19)
# and late (20-29) into L1 (20-24) + L2 (25-29), plus late/upper-mid expert gate/up coordinates (Gm2, Gl1, Gl2).
MID = r"blk\.(8|9|1[0-9])\."
LATE = r"blk\.(2[0-9])\."
M1 = r"blk\.(8|9|1[0-3])\."
M2 = r"blk\.(1[4-9])\."
L1 = r"blk\.(2[0-4])\."
L2 = r"blk\.(2[5-9])\."

COORDS: List[Coord] = [
    Coord("E", "token_embd (LM head, 262k vocab)", None, KQ),
    Coord("Am1", "attn_q + attn_output, blk.8-13", M1 + r"attn_(q|output)\.weight", KQ),
    Coord("Am2", "attn_q + attn_output, blk.14-19", M2 + r"attn_(q|output)\.weight", KQ),
    Coord("Al", "attn_q + attn_output, blk.20-29", LATE + r"attn_(q|output)\.weight", KQ),
    Coord("Km2", "attn_k + attn_v, blk.14-19", M2 + r"attn_(k|v)\.weight", KQ),
    Coord("Kl", "attn_k + attn_v, blk.20-29", LATE + r"attn_(k|v)\.weight", KQ),
    Coord("Fm", "dense ffn_gate + ffn_up, blk.8-19", MID + r"ffn_(gate|up)\.weight", KQ),
    Coord("Fl", "dense ffn_gate + ffn_up, blk.20-29", LATE + r"ffn_(gate|up)\.weight", KQ),
    Coord("Dm2", "dense ffn_down, blk.14-19 (block-32 types)", M2 + r"ffn_down\.weight", B32),
    Coord("Dl", "dense ffn_down, blk.20-29 (block-32 types)", LATE + r"ffn_down\.weight", B32),
    Coord("Xm2", "ffn_down_exps, blk.14-19", M2 + r"ffn_down_exps", XQ),
    Coord("Xl", "ffn_down_exps, blk.20-29 (blk.29 pinned q8_0)", LATE + r"ffn_down_exps", XQ,
          pinned=(r"blk\.29\.ffn_down_exps=q8_0",)),
    Coord("Gm2", "ffn_gate_up_exps, blk.14-19", M2 + r"ffn_gate_up_exps", GXQ, optional=True),
    Coord("Gl1", "ffn_gate_up_exps, blk.20-24", L1 + r"ffn_gate_up_exps", GXQ, optional=True),
    Coord("Gl2", "ffn_gate_up_exps, blk.25-29", L2 + r"ffn_gate_up_exps", GXQ, optional=True),
]
# Everything not matched by a band rule keeps today's type (first match wins, so these come LAST).
TAIL_PINS: Tuple[str, ...] = (
    r"attn_(q|output)\.weight=q8_0", r"attn_(k|v)\.weight=q8_0", r"ffn_(gate|up)\.weight=q8_0", r"ffn_down\.weight=q8_0",
    r"blk\.29\.ffn_down_exps=q8_0", r"ffn_down_exps=q5_1", r"ffn_gate_up_exps=q4_k",
)
COORD_BY_KEY = {c.key: c for c in COORDS}
ORIGIN: Dict[str, int] = {c.key: 0 for c in COORDS}
# Climb v2 winner: Al (blk.20-29 attn Q/O) and Fl (blk.20-29 dense FFN gate/up) at Q6_K.
V2_WINNER: Dict[str, int] = {**ORIGIN, "Al": 1, "Fl": 1}
START: Dict[str, int] = dict(ORIGIN)

REFERENCES: Dict[str, Dict[str, str]] = {
    "A": {"E": "q6_k", "Am1": "q6_k", "Am2": "q6_k", "Al": "q6_k",
          "Km2": "q6_k", "Kl": "q6_k", "Fm": "q6_k", "Fl": "q6_k"},
    "B": {"E": "q6_k", "Am1": "q5_k", "Am2": "q5_k", "Al": "q5_k",
          "Km2": "q5_k", "Kl": "q5_k", "Fm": "q5_k", "Fl": "q5_k",
          "Dm2": "q5_1", "Dl": "q5_1", "Xm2": "iq4_nl", "Xl": "iq4_nl"},
    "C": {"E": "q5_k", "Am1": "q4_k", "Am2": "q4_k", "Al": "q4_k",
          "Km2": "q4_k", "Kl": "q4_k", "Fm": "q4_k", "Fl": "q4_k",
          "Dm2": "iq4_nl", "Dl": "iq4_nl", "Xm2": "iq4_nl", "Xl": "iq4_nl"},
}


# ----------------------------------------------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------------------------------------------

def state_types(state: Dict[str, int]) -> Dict[str, str]:
    return {k: COORD_BY_KEY[k].ladder[i] for k, i in state.items()}


def state_id(state: Dict[str, int]) -> str:
    return "-".join(f"{k}{TYPE_SHORT[t]}" for k, t in state_types(state).items())


def state_from_types(types: Dict[str, str]) -> Dict[str, int]:
    return {k: COORD_BY_KEY[k].ladder.index(types.get(k, COORD_BY_KEY[k].ladder[0])) for k in START}


def one_notch(state: Dict[str, int], key: str) -> Optional[Dict[str, int]]:
    c = COORD_BY_KEY[key]
    if state[key] + 1 >= len(c.ladder):
        return None
    new = dict(state)
    new[key] += 1
    return new


def quantize_args(state: Dict[str, int], base: Path, out: Path, dry_run: bool) -> List[str]:
    types = state_types(state)
    args = [str(QUANTIZE)]
    if dry_run:
        args.append("--dry-run")
    args += ["--allow-requantize", "--token-embedding-type", types["E"]]
    for c in COORDS:
        if c.pattern is None:
            continue
        for rule in c.pinned:
            args += ["--tensor-type", rule]
        args += ["--tensor-type", f"{c.pattern}={types[c.key]}"]
    for rule in TAIL_PINS:
        args += ["--tensor-type", rule]
    args += [str(base), str(out), "Q4_K_M"]
    return args


# ----------------------------------------------------------------------------------------------------------
# Subprocess helpers
# ----------------------------------------------------------------------------------------------------------

def run(cmd: List[str], log: Optional[Path] = None, timeout: Optional[int] = None) -> Tuple[int, str]:
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    text = proc.stdout or ""
    if log is not None:
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n$ {' '.join(cmd)}\n# rc={proc.returncode} elapsed={time.time() - t0:.1f}s\n")
            fh.write(text)
    return proc.returncode, text


DRY_LINE = re.compile(
    r"^\[\s*\d+/\s*\d+\]\s+(?P<name>\S+)\s+-\s+\[[^\]]*\],\s+type =\s+(?P<type>\S+),\s+size =\s+(?P<size>[\d.]+) MiB"
    r"(?:\s*->\s*(?P<new_size>[\d.]+) MiB \((?P<new_type>\S+)\))?",
    re.M,
)
QUANT_SIZE = re.compile(r"quant size\s*=\s*([\d.]+) MiB")
MODEL_SIZE = re.compile(r"model size\s*=\s*([\d.]+) MiB")


def dry_run_sizes(state: Dict[str, int], base: Path, log: Optional[Path]) -> Dict[str, Any]:
    """Exact output size and bytes-per-token of a recipe, without quantizing (metadata only, ~1 s)."""
    rc, text = run(quantize_args(state, base, Path("/tmp/_quant_dry_run.gguf"), dry_run=True), log)
    if rc != 0:
        raise RuntimeError(f"llama-quantize --dry-run failed (rc={rc}) for {state_id(state)}:\n{text[-2000:]}")
    mib_per_token = 0.0
    n_tensors = 0
    by_type: Dict[str, float] = {}
    for m in DRY_LINE.finditer(text):
        name = m.group("name")
        size = float(m.group("new_size") or m.group("size"))
        ttype = (m.group("new_type") or m.group("type")).lower()
        weight = EXPERT_ACTIVE_FRACTION if "_exps" in name else 1.0
        mib_per_token += size * weight
        by_type[ttype] = by_type.get(ttype, 0.0) + size
        n_tensors += 1
    qs = QUANT_SIZE.search(text)
    ms = MODEL_SIZE.search(text)
    if not qs or n_tensors == 0:
        raise RuntimeError(f"could not parse dry-run output for {state_id(state)}:\n{text[-2000:]}")
    return {
        "file_mib": float(qs.group(1)),
        "source_file_mib": float(ms.group(1)) if ms else None,
        "mib_per_token": round(mib_per_token, 1),
        "n_tensors": n_tensors,
        "by_type_mib": {k: round(v, 1) for k, v in sorted(by_type.items(), key=lambda kv: -kv[1])},
    }


KLD_RE = {
    "kld_mean": re.compile(r"Mean\s+KLD:\s*([-\d.eE+]+)\s*±\s*([-\d.eE+]+)"),
    "kld_p99": re.compile(r"99\.0%\s+KLD:\s*([-\d.eE+]+)"),
    "kld_max": re.compile(r"Maximum KLD:\s*([-\d.eE+]+)"),
    "top1": re.compile(r"Same top p:\s*([\d.]+)\s*±\s*([\d.]+)\s*%"),
    "ppl_ratio": re.compile(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([-\d.eE+]+)\s*±\s*([-\d.eE+]+)"),
    "ppl_q": re.compile(r"Mean PPL\(Q\)\s*:\s*([-\d.eE+]+)"),
    "ppl_base": re.compile(r"Mean PPL\(base\)\s*:\s*([-\d.eE+]+)"),
    "rms_dp": re.compile(r"RMS Δp\s*:\s*([\d.]+)"),
}


def perplexity_cmd(model: Path, text: Path, ctx: int, chunks: int, base_kld: Path, measure: bool) -> List[str]:
    cmd = [str(PERPLEXITY), "-m", str(model), "-f", str(text), "-c", str(ctx), "--chunks", str(chunks),
           "-b", "2048", "-ngl", "99", "--kl-divergence-base", str(base_kld)]
    if measure:
        cmd.append("--kl-divergence")
    return cmd


def make_base(model: Path, text: Path, ctx: int, chunks: int, base_kld: Path, log: Optional[Path]) -> None:
    if base_kld.exists():
        return
    print(f"  · base log-probs ({chunks} x {ctx} ctx) -> {base_kld.name} ...", flush=True)
    rc, out = run(perplexity_cmd(model, text, ctx, chunks, base_kld, measure=False), log)
    if rc != 0 or not base_kld.exists():
        raise RuntimeError(f"base log-prob generation failed (rc={rc}):\n{out[-2000:]}")


def kld_eval(model: Path, text: Path, ctx: int, chunks: int, base_kld: Path, log: Optional[Path]) -> Dict[str, Any]:
    rc, out = run(perplexity_cmd(model, text, ctx, chunks, base_kld, measure=True), log)
    if rc != 0:
        raise RuntimeError(f"llama-perplexity --kl-divergence failed (rc={rc}):\n{out[-2000:]}")
    res: Dict[str, Any] = {}
    for key, rx in KLD_RE.items():
        m = rx.search(out)
        if not m:
            continue
        res[key] = float(m.group(1))
        if key in ("kld_mean", "top1", "ppl_ratio") and m.lastindex and m.lastindex >= 2:
            res[key + "_sem"] = float(m.group(2))
    if "kld_mean" not in res or "top1" not in res:
        raise RuntimeError(f"could not parse KLD statistics:\n{out[-3000:]}")
    return res


def bench_tg(model: Path, log: Optional[Path], n_gen: int = 64, reps: int = 2) -> Optional[float]:
    cmd = [str(BENCH), "-m", str(model), "-p", "0", "-n", str(n_gen), "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0",
           "-r", str(reps), "-o", "json"]
    rc, out = run(cmd, log)
    if rc != 0:
        return None
    m = re.search(r"(\[\s*\{.*\}\s*\])", out, re.S)
    if not m:
        return None
    try:
        rows = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    for row in rows:
        if int(row.get("n_gen", 0)) == n_gen:
            return float(row.get("avg_ts", 0.0))
    return None


# ----------------------------------------------------------------------------------------------------------
# Guards
# ----------------------------------------------------------------------------------------------------------

def free_gb(path: Path) -> float:
    target = path if path.exists() else path.parent
    return shutil.disk_usage(target).free / GB


def other_llama_processes() -> List[str]:
    rc, out = run(["pgrep", "-fl", "llama-server|llama-bench|llama-perplexity|llama-cli|llama-quantize"])
    if rc != 0:
        return []
    me = str(os.getpid())
    return [ln for ln in out.splitlines() if ln.strip() and not ln.startswith(me + " ")]


def check_environment(a: argparse.Namespace, need_gpu: bool) -> None:
    for tool in (QUANTIZE, PERPLEXITY, BENCH):
        if not tool.exists():
            sys.exit(f"missing tool: {tool}")
    if not a.base.exists():
        sys.exit(f"missing base GGUF: {a.base}")
    if not need_gpu:
        return
    if free_gb(a.work) < a.min_free_gb:
        sys.exit(f"free disk {free_gb(a.work):.1f} GB < {a.min_free_gb} GB required (candidate slot + base log-probs)")
    procs = other_llama_processes()
    if procs and not a.allow_busy:
        sys.exit("other llama processes are running (GPU must be exclusive):\n  " + "\n  ".join(procs))


# ----------------------------------------------------------------------------------------------------------
# Climb
# ----------------------------------------------------------------------------------------------------------

def translate_v2_types_to_v3(v2_types: Dict[str, str]) -> Optional[Dict[str, int]]:
    """Map a Climb v2 or v3 state to Climb v3 if tensor-for-tensor identical."""
    if set(v2_types.keys()) == set(START.keys()):
        return state_from_types(v2_types)
    if (v2_types.get("Km", "q8_0") != "q8_0" or v2_types.get("Dm", "q8_0") != "q8_0"
            or v2_types.get("Xm", "q5_1") != "q5_1" or v2_types.get("G", "q4_k") != "q4_k"):
        return None
    mapped = {
        "E": v2_types.get("E", "q8_0"),
        "Am1": v2_types.get("Am", "q8_0"),
        "Am2": v2_types.get("Am", "q8_0"),
        "Al": v2_types.get("Al", "q8_0"),
        "Km2": "q8_0",
        "Kl": v2_types.get("Kl", "q8_0"),
        "Fm": v2_types.get("Fm", "q8_0"),
        "Fl": v2_types.get("Fl", "q8_0"),
        "Dm2": "q8_0",
        "Dl": v2_types.get("Dl", "q8_0"),
        "Xm2": "q5_1",
        "Xl": v2_types.get("Xl", "q5_1"),
        "Gm2": "q4_k",
        "Gl1": "q4_k",
        "Gl2": "q4_k",
    }
    return state_from_types(mapped)


class Climb:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.work: Path = a.work
        self.work.mkdir(parents=True, exist_ok=True)
        self.candidate = self.work / "candidate.gguf"
        self.state_file = self.work / "climb_state.json"
        self.log = self.work / "climb_commands.log"
        self.dev_base = self.work / "dev_base.kld"
        self.holdout_base = self.work / "holdout_base.kld"
        self.started = dt.datetime.now()
        init_cur = dict(V2_WINNER) if a.start_from == "v2" else dict(ORIGIN)
        init_moves = (
            [{"coord": "Al", "notch": 1, "id": state_id({**ORIGIN, "Al": 1}), "seeded": True},
             {"coord": "Fl", "notch": 1, "id": state_id(V2_WINNER), "seeded": True}]
            if a.start_from == "v2" else []
        )
        self.st: Dict[str, Any] = {
            "started": self.started.isoformat(timespec="seconds"),
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
            "phase": "init",
            "cur": init_cur,
            "accepted_moves": init_moves,
            "blocked": [],
            "order": [],
            "evals": {},
            "eval_log": [],
            "final": None,
        }
        if a.resume and self.state_file.exists():
            self.st = json.loads(self.state_file.read_text())
            self.started = dt.datetime.fromisoformat(self.st["started"])
            print(f"resumed from {self.state_file} (phase={self.st['phase']}, evals={len(self.st['evals'])})")
        elif a.seed_log and a.seed_log.exists():
            self._seed_from_v2_log(a.seed_log)
        stamp = self.started.strftime("%Y-%m-%d_%H%M")
        self.out_json = OUTPUT_DIR / f"{stamp}_requant_climb_gemma4_log.json"

    def initial_state(self) -> Dict[str, int]:
        return dict(V2_WINNER) if self.a.start_from == "v2" else dict(ORIGIN)

    def _seed_from_v2_log(self, path: Path) -> None:
        doc = json.loads(path.read_text())
        n_seeded = 0
        for e in doc.get("evals", []):
            v2_types = e.get("types")
            if not isinstance(v2_types, dict):
                continue
            st = translate_v2_types_to_v3(v2_types)
            if st is None:
                continue
            sid = state_id(st)
            if sid in self.st["evals"]:
                continue
            rec = dict(e)
            rec["id"] = sid
            rec["tag"] = f"seed:{e.get('tag', 'v2')}"
            rec["types"] = state_types(st)
            rec["state"] = dict(st)
            rec["pass"] = bool(rec["kld_mean"] <= self.a.tau and rec["top1"] >= self.a.min_top1 * 100.0)
            rec["seeded"] = True
            self.st["evals"][sid] = rec
            self.st["eval_log"].append(rec)
            n_seeded += 1
        print(f"seeded {n_seeded} exact states from {path.name} (re-scored at tau={self.a.tau}, top1>={self.a.min_top1:.0%})")

    # -- persistence ---------------------------------------------------------------------------------------
    def save(self) -> None:
        self.state_file.write_text(json.dumps(self.st, indent=1, ensure_ascii=False))
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        doc = {
            "meta": {
                "started": self.st["started"], "updated": dt.datetime.now().isoformat(timespec="seconds"),
                "base": str(self.a.base), "tau": self.a.tau, "min_top1": self.a.min_top1,
                "start_from": self.a.start_from,
                "ctx": self.a.ctx, "chunks_dev": self.a.chunks_dev, "chunks_holdout": self.a.chunks_holdout,
                "coords": [{"key": c.key, "label": c.label, "pattern": c.pattern, "ladder": list(c.ladder),
                            "optional": c.optional} for c in COORDS],
                "allow_expert_requant": self.a.allow_expert_requant,
            },
            "order": self.st["order"], "blocked": self.st["blocked"], "accepted_moves": self.st["accepted_moves"],
            "current": state_types(self.st["cur"]), "evals": self.st["eval_log"], "final": self.st["final"],
        }
        tmp = self.out_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        os.replace(tmp, self.out_json)

    def cleanup_candidate(self) -> None:
        if self.candidate.exists():
            self.candidate.unlink()

    # -- evaluation ----------------------------------------------------------------------------------------
    def evaluate(self, state: Dict[str, int], tag: str, bench: bool) -> Dict[str, Any]:
        sid = state_id(state)
        if sid in self.st["evals"]:
            rec = self.st["evals"][sid]
            verdict = "PASS" if rec["pass"] else "FAIL"
            print(f"  = {tag:<14s} {sid} cached ({verdict}): {rec['file_mib']:.0f} MiB, {rec['mib_per_token']:.0f} MiB/tok, "
                  f"KLD {rec['kld_mean']:.5f}, top1 {rec['top1']:.2f}%")
            return rec
        t0 = time.time()
        sizes = dry_run_sizes(state, self.a.base, self.log)
        print(f"  > {tag:<14s} {sid} {sizes['file_mib']:.0f} MiB file, {sizes['mib_per_token']:.0f} MiB/tok — quantizing ...",
              flush=True)
        self.cleanup_candidate()
        tq = time.time()
        rc, out = run(quantize_args(state, self.a.base, self.candidate, dry_run=False), self.log)
        if rc != 0 or not self.candidate.exists():
            self.cleanup_candidate()
            raise RuntimeError(f"llama-quantize failed (rc={rc}) for {sid}:\n{out[-2000:]}")
        quant_s = time.time() - tq
        tk = time.time()
        k = kld_eval(self.candidate, self.a.dev_text, self.a.ctx, self.a.chunks_dev, self.dev_base, self.log)
        kld_s = time.time() - tk
        rec: Dict[str, Any] = {
            "id": sid, "tag": tag, "types": state_types(state), "state": dict(state), **sizes, **k,
            "pass": bool(k["kld_mean"] <= self.a.tau and k["top1"] >= self.a.min_top1 * 100.0),
            "quantize_s": round(quant_s, 1), "kld_s": round(kld_s, 1), "tg64": None,
            "elapsed_s": None, "at": dt.datetime.now().isoformat(timespec="seconds"),
        }
        if bench and rec["pass"]:
            rec["tg64"] = bench_tg(self.candidate, self.log)
        rec["elapsed_s"] = round(time.time() - t0, 1)
        self.st["evals"][sid] = rec
        self.st["eval_log"].append(rec)
        self.save()
        verdict = "PASS" if rec["pass"] else "FAIL"
        tg = f" tg64 {rec['tg64']:.1f} t/s" if rec.get("tg64") else ""
        print(f"    {verdict}: KLD {k['kld_mean']:.5f}±{k.get('kld_mean_sem', 0):.5f} top1 {k['top1']:.2f}% "
              f"ppl×{k.get('ppl_ratio', float('nan')):.4f}{tg} ({quant_s:.0f}s quant + {kld_s:.0f}s kld)")
        return rec

    # -- phases --------------------------------------------------------------------------------------------
    def active_coords(self) -> List[Coord]:
        frozen = {k.strip() for k in getattr(self.a, "freeze_coords", "").split(",") if k.strip()}
        return [c for c in COORDS if c.key not in frozen and (not c.optional or self.a.allow_expert_requant)]

    def ensure_dev_base(self) -> None:
        if self.holdout_base.exists() and not self.dev_base.exists():
            self.holdout_base.unlink()
        make_base(self.a.base, self.a.dev_text, self.a.ctx, self.a.chunks_dev, self.dev_base, self.log)

    def phase_probe(self) -> None:
        if self.st["order"]:
            return
        init_st = self.initial_state()
        print(f"phase 1 — probing the next notch of every coordinate from {self.a.start_from.upper()} ({state_id(init_st)})")
        origin_sizes = dry_run_sizes(ORIGIN, self.a.base, self.log)
        self.st["evals"].setdefault(state_id(ORIGIN), {
            "id": state_id(ORIGIN), "tag": "ORIGIN", "types": state_types(ORIGIN), "state": dict(ORIGIN), **origin_sizes,
            "kld_mean": 0.0, "top1": 100.0, "ppl_ratio": 1.0, "pass": True, "tg64": None, "seeded": True,
            "at": dt.datetime.now().isoformat(timespec="seconds")})
        if not any(e["id"] == state_id(ORIGIN) for e in self.st["eval_log"]):
            self.st["eval_log"].append(self.st["evals"][state_id(ORIGIN)])
        base_rec = self.evaluate(init_st, "START_STATE", bench=False)
        self.cleanup_candidate()
        base_tok = base_rec["mib_per_token"]
        base_file = base_rec["file_mib"]
        base_kld = base_rec["kld_mean"]
        effs: List[Tuple[float, str]] = []
        for c in self.active_coords():
            nxt = one_notch(init_st, c.key)
            if nxt is None:
                continue
            rec = self.evaluate(nxt, f"probe:{c.key}", bench=False)
            saved_tok = max(0.0, base_tok - rec["mib_per_token"])
            saved_file = max(0.0, base_file - rec["file_mib"])
            delta_kld = max(rec["kld_mean"] - base_kld, 5e-4)
            # Combine bandwidth MiB/tok savings and 0.10 * file MiB savings per marginal KLD
            eff = (saved_tok + 0.10 * saved_file) / delta_kld
            rec["probe_saved_mib_tok"] = round(saved_tok, 1)
            rec["probe_saved_file_mib"] = round(saved_file, 1)
            rec["probe_delta_kld"] = round(rec["kld_mean"] - base_kld, 5)
            rec["probe_efficiency"] = round(eff, 1)
            effs.append((eff, c.key))
            if not rec["pass"]:
                self.st["blocked"].append(c.key)
            self.cleanup_candidate()
        effs.sort(reverse=True)
        self.st["order"] = [k for _, k in effs]
        self.st["phase"] = "climb"
        self.save()
        print("  efficiency order:", " > ".join(f"{k}({e:.0f})" for e, k in effs),
              f"| blocked at probe: {self.st['blocked'] or '-'}")

    def phase_climb(self) -> None:
        if self.st["phase"] not in ("climb",):
            return
        print(f"phase 2 — greedy climb (tau={self.a.tau}, top1>={self.a.min_top1:.0%}, max_evals={self.a.max_evals})")
        n_evals = lambda: sum(1 for e in self.st["eval_log"] if not e.get("seeded") and e["tag"] != "ORIGIN")  # noqa: E731
        for round_idx in range(1, self.a.max_notches + 1):
            progressed = False
            for key in self.st["order"]:
                if key in self.st["blocked"]:
                    continue
                cur = self.st["cur"]
                cand = one_notch(cur, key)
                if cand is None:
                    continue
                if n_evals() >= self.a.max_evals and state_id(cand) not in self.st["evals"]:
                    print("  eval budget exhausted")
                    break
                notch = cand[key]
                rec = self.evaluate(cand, f"climb:{key}{notch}", bench=self.a.bench_each)
                self.cleanup_candidate()
                if rec["pass"]:
                    self.st["cur"] = cand
                    self.st["accepted_moves"].append({"coord": key, "notch": notch, "id": rec["id"]})
                    progressed = True
                    print(f"    accepted -> current {state_id(cand)} ({rec['file_mib']:.0f} MiB file, {rec['mib_per_token']:.0f} MiB/tok)")
                else:
                    self.st["blocked"].append(key)
                    print(f"    rejected -> coordinate {key} blocked at notch {notch}")
                self.save()
            if not progressed or n_evals() >= self.a.max_evals:
                break
        self.st["phase"] = "references"
        self.save()

    def phase_references(self) -> None:
        if self.st["phase"] != "references":
            return
        for name in [r.strip().upper() for r in self.a.references.split(",") if r.strip()]:
            types = REFERENCES.get(name)
            if not types:
                continue
            st = state_from_types(types)
            if any(COORD_BY_KEY[k].optional and i > 0 for k, i in st.items()) and not self.a.allow_expert_requant:
                continue
            self.evaluate(st, f"ref:{name}", bench=self.a.bench_each)
            self.cleanup_candidate()
        self.st["phase"] = "confirm"
        self.save()

    def phase_confirm(self) -> None:
        if self.st["phase"] != "confirm":
            return
        print("phase 3 — holdout confirmation of the final state")
        if self.dev_base.exists():
            self.dev_base.unlink()
        make_base(self.a.base, self.a.holdout_text, self.a.ctx, self.a.chunks_holdout, self.holdout_base, self.log)
        while True:
            cur = self.st["cur"]
            sid = state_id(cur)
            if cur == ORIGIN:
                print("  current state is ORIGIN: nothing to install (every move was rejected)")
                self.st["final"] = {"id": sid, "installed": None, "holdout": None}
                break
            sizes = dry_run_sizes(cur, self.a.base, self.log)
            print(f"  > final {sid} ({sizes['file_mib']:.0f} MiB, {sizes['mib_per_token']:.0f} MiB/tok) — quantizing ...", flush=True)
            self.cleanup_candidate()
            rc, out = run(quantize_args(cur, self.a.base, self.candidate, dry_run=False), self.log)
            if rc != 0:
                raise RuntimeError(f"final quantize failed:\n{out[-2000:]}")
            k = kld_eval(self.candidate, self.a.holdout_text, self.a.ctx, self.a.chunks_holdout, self.holdout_base, self.log)
            ok = k["kld_mean"] <= self.a.tau and k["top1"] >= self.a.min_top1 * 100.0
            print(f"    holdout KLD {k['kld_mean']:.5f}±{k.get('kld_mean_sem', 0):.5f} top1 {k['top1']:.2f}% -> {'PASS' if ok else 'FAIL'}")
            self.st.setdefault("holdout_checks", []).append({"id": sid, **k, "pass": ok})
            if ok:
                installed = self.install_winner(sid)
                tg = bench_tg(self.candidate if installed is None else installed, self.log, n_gen=128, reps=3)
                self.st["final"] = {"id": sid, "types": state_types(cur), **sizes, "holdout": k, "installed": str(installed) if installed else None,
                                    "tg128": tg}
                break
            # revert the last accepted move and try again (all states are regenerable from their recipe)
            self.cleanup_candidate()
            if not self.st["accepted_moves"]:
                self.st["cur"] = dict(ORIGIN)
                continue
            last = self.st["accepted_moves"].pop()
            self.st["cur"][last["coord"]] -= 1
            self.st["blocked"].append(last["coord"])
            print(f"    reverted move {last['coord']}{last['notch']} -> {state_id(self.st['cur'])}")
            self.save()
        if self.holdout_base.exists():
            self.holdout_base.unlink()
        self.st["phase"] = "done"
        self.save()

    def install_winner(self, sid: str) -> Optional[Path]:
        install_dir: Path = self.a.install_dir
        install_dir.mkdir(parents=True, exist_ok=True)
        target = install_dir / f"gemma-4-26B-A4B-it-RS-{sid}.gguf"
        if target.exists():
            target.unlink()
        shutil.move(str(self.candidate), str(target))
        link = install_dir / self.a.alias_name
        tmp_link = install_dir / (self.a.alias_name + ".tmp")
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()
        os.symlink(target.name, tmp_link)
        os.replace(tmp_link, link)
        print(f"  installed {target.name} ; {link.name} -> {target.name}")
        return target

    # -- driver --------------------------------------------------------------------------------------------
    def run_all(self) -> None:
        try:
            self.ensure_dev_base()
            self.phase_probe()
            self.phase_climb()
            self.phase_references()
            self.phase_confirm()
        finally:
            self.cleanup_candidate()
            self.save()
        self.summary()

    def summary(self) -> None:
        print("\n=== visited states (Pareto log) ===")
        print(f"{'tag':<16s} {'state':<88s} {'file MiB':>9s} {'MiB/tok':>8s} {'KLD':>9s} {'top1%':>7s} {'ppl×':>8s} {'tg64':>6s} pass")
        for e in sorted(self.st["eval_log"], key=lambda r: (r["mib_per_token"], r["file_mib"])):
            tg = f"{e['tg64']:.1f}" if e.get("tg64") else "-"
            print(f"{e['tag']:<16s} {e['id']:<88s} {e['file_mib']:>9.0f} {e['mib_per_token']:>8.0f} {e['kld_mean']:>9.5f} "
                  f"{e['top1']:>7.2f} {e.get('ppl_ratio', float('nan')):>8.4f} {tg:>6s} {'yes' if e['pass'] else 'no'}")
        print(f"\nfinal: {json.dumps(self.st['final'], ensure_ascii=False)}")
        print(f"log: {self.out_json}")


# ----------------------------------------------------------------------------------------------------------
# Plan-only mode
# ----------------------------------------------------------------------------------------------------------

def plan_only(a: argparse.Namespace) -> None:
    init_st = dict(V2_WINNER) if a.start_from == "v2" else dict(ORIGIN)
    rows: List[Tuple[str, Dict[str, int]]] = [("ORIGIN", dict(ORIGIN)), ("V2_WINNER", dict(V2_WINNER))]
    for c in COORDS:
        if c.optional and not a.allow_expert_requant:
            continue
        st = dict(init_st)
        for notch in range(init_st[c.key] + 1, len(c.ladder)):
            st = dict(st)
            st[c.key] = notch
            rows.append((f"{c.key} notch {notch}", st))
    for name, types in REFERENCES.items():
        rows.append((f"ref {name}", state_from_types(types)))
    allmin = {c.key: (len(c.ladder) - 1 if (not c.optional or a.allow_expert_requant) else 0) for c in COORDS}
    rows.append(("all-min", allmin))
    start = dry_run_sizes(ORIGIN, a.base, None)
    print(f"base file: {a.base} ({start['source_file_mib']:.2f} MiB in metadata, ORIGIN recipe -> {start['file_mib']:.2f} MiB)")
    if start["source_file_mib"] and abs(start["source_file_mib"] - start["file_mib"]) > 1.0:
        sys.exit("ORIGIN recipe does not reproduce the source file size: the regexes do not map today's types exactly")
    print(f"{'move':<14s} {'state':<88s} {'file MiB':>9s} {'Δfile':>8s} {'MiB/tok':>8s} {'Δtok':>7s}  {'%tok':>6s}")
    for name, st in rows:
        s = dry_run_sizes(st, a.base, None)
        print(f"{name:<14s} {state_id(st):<88s} {s['file_mib']:>9.0f} {s['file_mib'] - start['file_mib']:>8.0f} "
              f"{s['mib_per_token']:>8.0f} {s['mib_per_token'] - start['mib_per_token']:>7.0f}  "
              f"{100.0 * s['mib_per_token'] / start['mib_per_token']:>5.1f}%")
    print("\nby type (ORIGIN):", start["by_type_mib"])


# ----------------------------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, required=True, help="original GGUF (read-only input)")
    p.add_argument("--work", type=Path, default=REPO_ROOT / "models" / "gguf" / "_climb")
    p.add_argument("--install-dir", type=Path, default=REPO_ROOT / "models" / "gguf")
    p.add_argument("--alias-name", default="gemma4_26b-a4b.gguf")
    p.add_argument("--dev-text", type=Path, help="dev text slice for the climb")
    p.add_argument("--holdout-text", type=Path, help="holdout text slice for the single final confirmation")
    p.add_argument("--start-from", choices=("origin", "v2"), default="v2",
                   help="starting state: 'v2' = Climb v2 winner (Al1=Al2=Fl1=Fl2=q6_k), 'origin' = original UD-Q4_K_M")
    p.add_argument("--seed-log", type=Path, default=OUTPUT_DIR / "2026-10-27_0001_requant_climb_gemma4_log.json",
                   help="seed evaluation cache from a previous climb JSON log when states match tensor-for-tensor")
    p.add_argument("--tau", type=float, default=0.05, help="max mean KLD (nats) accepted on dev and holdout")
    p.add_argument("--min-top1", type=float, default=0.95, help="min top-1 agreement (fraction)")
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--chunks-dev", type=int, default=32)
    p.add_argument("--chunks-holdout", type=int, default=32)
    p.add_argument("--max-evals", type=int, default=32)
    p.add_argument("--max-notches", type=int, default=3)
    p.add_argument("--bench-each", action="store_true", help="llama-bench tg64 for every accepted state")
    p.add_argument("--references", default="", help="named reference recipes to evaluate (comma list, '' = none)")
    p.add_argument("--allow-expert-requant", action="store_true", help="enable coordinates Gm2, Gl1, Gl2 (ffn_gate_up_exps)")
    p.add_argument("--freeze-coords", default="", help="comma-separated coordinate keys to keep frozen at ORIGIN (e.g. 'E')")
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--allow-busy", action="store_true", help="do not refuse to run when other llama processes exist")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plan-only", action="store_true", help="size the move table with dry runs only")
    p.add_argument("--no-parse-special", dest="parse_special", action="store_false",
                   help="do not set LLAMA_PERPLEXITY_PARSE_SPECIAL=1 (locally patched llama-perplexity: parses <|turn> etc.)")
    a = p.parse_args()
    if not a.plan_only and (a.dev_text is None or a.holdout_text is None):
        p.error("--dev-text and --holdout-text are required unless --plan-only")
    return a


def main() -> None:
    a = parse_args()
    if a.parse_special:
        # eval texts are chat-formatted (gemma-4-it is template-locked: raw prose scores PPL > 2000); the control
        # tokens must be parsed as specials, which the stock llama-perplexity never does (local 2-line patch).
        os.environ["LLAMA_PERPLEXITY_PARSE_SPECIAL"] = "1"
    check_environment(a, need_gpu=not a.plan_only)
    if a.plan_only:
        plan_only(a)
        return
    for t in (a.dev_text, a.holdout_text):
        if not t.exists():
            sys.exit(f"missing text: {t}")
    Climb(a).run_all()


if __name__ == "__main__":
    main()
