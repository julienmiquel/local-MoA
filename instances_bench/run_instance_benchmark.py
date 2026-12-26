#!/usr/bin/env python3
"""
Banc de Benchmark Multi-Instances Apple Silicon (M1 Max 64 Go & Mac 48 Go) & Linux
==================================================================================
Zéro dépendance externe (Python 3.9+ stdlib uniquement). Conçu pour tourner à
l'identique sur :
  - Mac M1 Max 64 Go  (`--profile m1max-64gb` ou `auto`)
  - Mac 48 Go         (`--profile mac-48gb`   ou `auto`)
  - Station Linux     (`--profile linux-ddr4` ou `auto`)

Exécute 4 phases standardisées :
  Phase 1 — Audit binaire GGUF v3 (poids totaux, poids actifs/token MoE, KV SWA vs Global).
  Phase 2 — Micro-benchmark pur `llama-bench` (`pp512`, `pp2048`, `tg128`) sous
            `caffeinate -dimsu`, `-ngl 99`, `-t <P-cores>` -> mesure la bande passante
            mémoire effective réelle (Gio/s) et le scaling de prefill.
  Phase 3 — Benchmark serveur `llama-server` de bout en bout (prompts Short / Code / Long,
            KV `q8_0`, gain `draft-mtp` sur Gemma 4 E4B & 26B, empreinte `phys_footprint` Darwin).
  Phase 4 — Échelle progressive de Co-Résidence Multi-Serveurs (Paliers 1 → 4 : 21 Gio,
            29 Gio, 39 Gio Dual-MoE, 50 Gio Pack A complet) avec garde-fou anti-swap
            (`--min-free-gib`) pour matérialiser exactement la frontière 48 Go vs 64 Go !

Sorties :
  - output_instances/results_<profile>_<host>_<timestamp>.json
  - output_instances/report_<profile>_<host>_<timestamp>.md
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IS_DARWIN = sys.platform == "darwin"

GGUF_VAL_TYPES: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}

GGML_QUANT_TABLE: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

WORKLOAD_PROMPTS: Dict[str, Tuple[str, int]] = {
    "short_factual": (
        "Explain in three concise sentences why Mixture-of-Experts models achieve higher token generation throughput than dense models of equal total parameter count.",
        180,
    ),
    "code_swe": (
        "Write a clean, production-ready Python class `LRUTensorCache` with thread-safe `get`, `put`, and `evict_to_budget(max_bytes)` methods tracking byte footprints, followed by 3 unit assertions.",
        420,
    ),
    "long_arch": (
        "Design a local multi-agent truth-maintenance architecture combining two resident MoE models, an AST/compiler verification gate, and a Doyle JTMS dependency graph. Detail failure modes, retraction cascades, and memory budgeting.",
        600,
    ),
}

# Catalogue canonique avec alias de correspondance pour auto-découverte Ollama / dossiers GGUF
CANONICAL_ROLES: List[Dict[str, Any]] = [
    {
        "slot": "fast_e4b",
        "title": "Gemma 4 E4B (Fast Multimodal / MTP)",
        "ollama_tags": ["gemma4:e4b", "gemma4:latest"],
        "file_patterns": ["*gemma*4*e4b*.gguf", "*gemma4*e4b*.gguf"],
    },
    {
        "slot": "peer_exaone",
        "title": "EXAONE 3.5 7.8B (Pair Dense CODE)",
        "ollama_tags": ["exaone3.5:7.8b", "exaone3.5:latest"],
        "file_patterns": ["*exaone*3.5*7.8b*.gguf", "*exaone*8b*.gguf"],
    },
    {
        "slot": "peer_nemo",
        "title": "Mistral-Nemo 12B (Pair Dense Sauvetage / LongDoc)",
        "ollama_tags": ["mistral-nemo:12b", "mistral-nemo:latest"],
        "file_patterns": ["*mistral*nemo*12b*.gguf", "*nemo*12b*.gguf"],
    },
    {
        "slot": "anchor_gemma4_26b",
        "title": "Gemma 4 26B-A4B (Ancre MoE A)",
        "ollama_tags": ["gemma4:26b", "gemma4:26b-a4b"],
        "file_patterns": ["*gemma*4*26b*a4b*.gguf", "*gemma4_26b*.gguf"],
    },
    {
        "slot": "coanchor_qwen36_35b",
        "title": "Qwen 3.6 35B-A3B (Co-Ancre MoE B Hybride SSM)",
        "ollama_tags": ["qwen3.6:35b-a3b", "qwen3.6:35b", "qwen3.6:latest"],
        "file_patterns": ["*qwen*3.6*35b*a3b*.gguf", "*qwen3.6*35b*.gguf"],
    },
    {
        "slot": "swe_coder_80b",
        "title": "Qwen3-Coder-Next 80B-A3B (Spécialiste SWE)",
        "ollama_tags": [
            "qwen3-coder-next:q4_K_M",
            "qwen3-coder-next:latest",
            "hf.co/unsloth/Qwen3-Coder-Next-GGUF:UD-IQ3_XXS",
            "hf.co/unsloth/Qwen3-Coder-Next-GGUF:Q3_K_S",
        ],
        "file_patterns": ["*qwen3*coder*next*.gguf"],
    },
    {
        "slot": "router_nano",
        "title": "Nano Routeur / Décideur (< 3 Gio)",
        "ollama_tags": ["qwen2.5:1.5b", "qwen2.5:3b", "llama3.2:1b"],
        "file_patterns": ["*bosun*0.6b*.gguf", "*jevk5*4b*v0.3*.gguf", "*qwen2.5*1.5b*.gguf"],
    },
]


# ---------------------------------------------------------------------------
# 1. Détection matérielle Darwin / Linux & Working Set Metal
# ---------------------------------------------------------------------------

def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def detect_metal_working_set_gib(total_ram_gib: float, wired_mb: int) -> float:
    if not IS_DARWIN:
        return round(max(total_ram_gib - 5.5, total_ram_gib * 0.85), 2)
    # Lecture directe de MTLDevice.recommendedMaxWorkingSetSize via swift (si disponible, ~0.4s)
    if shutil.which("swift"):
        try:
            out = subprocess.check_output(
                ["swift", "-e", "import Metal; if let d = MTLCreateSystemDefaultDevice() { print(d.recommendedMaxWorkingSetSize) }"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=8,
            ).strip()
            if out.isdigit() and int(out) > 0:
                swift_gib = int(out) / (1024 ** 3)
                if wired_mb > 0:
                    return round(max(swift_gib, wired_mb / 1024.0), 2)
                return round(swift_gib, 2)
        except Exception:
            pass
    if wired_mb > 0:
        return round(wired_mb / 1024.0, 2)
    # Formule standard macOS Apple Silicon (~75-78% par défaut)
    return round(total_ram_gib * 0.78, 2)


def get_free_memory_gib() -> float:
    """Retourne la mémoire disponible (libre + cache réclamable) sans déclencher de swap."""
    if IS_DARWIN:
        try:
            out = subprocess.check_output(["vm_stat"], text=True)
            ps_m = re.search(r"page size of (\d+) bytes", out)
            page_size = int(ps_m.group(1)) if ps_m else 16384
            pages = {}
            for line in out.splitlines():
                m = re.match(r'^"([^":]+)"?:\s+(\d+)\.', line.strip())
                if not m:
                    m = re.match(r"^([^:]+):\s+(\d+)\.", line.strip())
                if m:
                    pages[m.group(1).strip().lower()] = int(m.group(2))
            reclaimable = (
                pages.get("pages free", 0)
                + pages.get("pages inactive", 0)
                + pages.get("pages speculative", 0)
                + pages.get("pages purgeable", 0)
            )
            return round((reclaimable * page_size) / (1024 ** 3), 2)
        except Exception:
            return 8.0
    else:
        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return round(int(line.split()[1]) / (1024 ** 2), 2)
        except Exception:
            pass
        return 4.0


def read_process_memory_mib(pid: int) -> Dict[str, float]:
    """Mesure le phys_footprint réel sur macOS (ou VmRSS/RssAnon sur Linux)."""
    if IS_DARWIN:
        rss_mib = 0.0
        footprint_mib = 0.0
        try:
            out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
            if out.isdigit():
                rss_mib = round(int(out) / 1024.0, 1)
        except Exception:
            pass
        if shutil.which("footprint"):
            try:
                fp_out = subprocess.check_output(
                    ["footprint", "-p", str(pid)], stderr=subprocess.DEVNULL, text=True, timeout=5
                )
                # Ex: "phys_footprint: 524 MB" ou "1.62 GB"
                m = re.search(r"Footprint:\s*([0-9.]+)\s*(KB|MB|GB|KiB|MiB|GiB)", fp_out, re.IGNORECASE)
                if m:
                    val = float(m.group(1))
                    unit = m.group(2).upper()
                    if unit.startswith("G"):
                        footprint_mib = round(val * 1024.0, 1)
                    elif unit.startswith("K"):
                        footprint_mib = round(val / 1024.0, 1)
                    else:
                        footprint_mib = round(val, 1)
            except Exception:
                pass
        return {
            "rss_mib": rss_mib,
            "phys_footprint_mib": footprint_mib or rss_mib,
        }
    else:
        rss = 0.0
        anon = 0.0
        try:
            with open(f"/proc/{pid}/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss = round(int(line.split()[1]) / 1024.0, 1)
                    elif line.startswith("RssAnon:"):
                        anon = round(int(line.split()[1]) / 1024.0, 1)
        except Exception:
            pass
        return {"rss_mib": rss, "phys_footprint_mib": anon or rss}


def detect_hardware(profile_arg: str) -> Dict[str, Any]:
    hostname = socket.gethostname()
    if IS_DARWIN:
        chip = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
        mem_bytes = int(_sysctl("hw.memsize") or 0)
        total_gib = round(mem_bytes / (1024 ** 3), 2)
        p_cores = int(_sysctl("hw.perflevel0.physicalcpu") or _sysctl("hw.physicalcpu") or 8)
        e_cores = int(_sysctl("hw.perflevel1.physicalcpu") or 0)
        wired_mb = int(_sysctl("iogpu.wired_limit_mb") or 0)
        gpu_working_set_gib = detect_metal_working_set_gib(total_gib, wired_mb)
        os_ver = f"macOS {platform.mac_ver()[0]} ({platform.machine()})"
    else:
        chip = "Linux CPU"
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "model name" in line:
                        chip = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass
        mem_kb = 0
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_kb = int(line.split()[1])
        total_gib = round(mem_kb / (1024 ** 2), 2)
        p_cores = 6
        e_cores = 0
        wired_mb = 0
        gpu_working_set_gib = detect_metal_working_set_gib(total_gib, 0)
        os_ver = f"Linux {platform.release()} ({platform.machine()})"

    if profile_arg == "auto":
        if IS_DARWIN and total_gib >= 60:
            profile = "m1max-64gb"
        elif IS_DARWIN and total_gib >= 44:
            profile = "mac-48gb"
        elif IS_DARWIN:
            profile = f"mac-{int(round(total_gib))}gb"
        else:
            profile = f"linux-{int(round(total_gib))}gb"
    else:
        profile = profile_arg

    return {
        "profile": profile,
        "hostname": hostname,
        "os": os_ver,
        "is_darwin": IS_DARWIN,
        "chip": chip,
        "total_ram_gib": total_gib,
        "free_ram_at_start_gib": get_free_memory_gib(),
        "p_cores": p_cores,
        "e_cores": e_cores,
        "recommended_threads": p_cores,
        "iogpu_wired_limit_mb": wired_mb,
        "usable_working_set_gib": gpu_working_set_gib,
    }


def find_llama_binaries(bin_dir_override: str = "") -> Tuple[str, str]:
    candidates = []
    if bin_dir_override:
        candidates.append(bin_dir_override)
    for p in (
        "/opt/homebrew/bin",
        "/usr/local/bin",
        str(Path.home() / "PRIVATE/local-llm/llama.cpp/build/bin"),
        str(Path.home() / "llama.cpp/build/bin"),
        "/home/julien/claude_workspace/llm-experiments/llama.cpp/build/bin",
    ):
        candidates.append(p)

    bench = shutil.which("llama-bench") or ""
    server = shutil.which("llama-server") or ""
    for d in candidates:
        if not bench and os.path.isfile(os.path.join(d, "llama-bench")):
            bench = os.path.join(d, "llama-bench")
        if not server and os.path.isfile(os.path.join(d, "llama-server")):
            server = os.path.join(d, "llama-server")
    if not bench or not server:
        raise RuntimeError(
            f"Binaires llama.cpp introuvables (llama-bench={bench!r}, llama-server={server!r}). "
            "Exécutez ./prepare_mac_instance.sh ou passez --llama-bin-dir."
        )
    return bench, server


# ---------------------------------------------------------------------------
# 2. Découverte multi-plateforme des modèles GGUF (Ollama Mac/Linux + dossiers)
# ---------------------------------------------------------------------------

def discover_ollama_store_models() -> Dict[str, Dict[str, str]]:
    """Mappe tous les tags Ollama installés vers leurs blobs GGUF (model, draft MTP, projector)."""
    roots = []
    if os.environ.get("OLLAMA_MODELS"):
        roots.append(os.environ["OLLAMA_MODELS"])
    roots.extend([
        str(Path.home() / ".ollama/models"),
        "/var/snap/ollama/common/models",
        "/usr/share/ollama/.ollama/models",
    ])

    discovered: Dict[str, Dict[str, str]] = {}
    for root in roots:
        manifest_base = os.path.join(root, "manifests")
        blobs_base = os.path.join(root, "blobs")
        if not os.path.isdir(manifest_base) or not os.path.isdir(blobs_base):
            continue
        for dirpath, _dirnames, filenames in os.walk(manifest_base):
            for fn in filenames:
                full_mf = os.path.join(dirpath, fn)
                rel = os.path.relpath(full_mf, manifest_base).replace("\\", "/")
                parts = rel.split("/")
                # registry.ollama.ai/library/<model>/<tag> ou hf.co/<org>/<repo>/<tag>
                if len(parts) >= 4 and parts[0] == "registry.ollama.ai" and parts[1] == "library":
                    tag_name = f"{parts[2]}:{parts[3]}"
                elif len(parts) >= 4:
                    tag_name = f"{'/'.join(parts[:-1])}:{parts[-1]}"
                else:
                    continue
                try:
                    with open(full_mf, "r") as f:
                        mf_data = json.load(f)
                except Exception:
                    continue
                info: Dict[str, str] = {}
                for layer in mf_data.get("layers", []):
                    mt = layer.get("mediaType", "")
                    bpath = os.path.join(blobs_base, layer.get("digest", "").replace(":", "-"))
                    if not os.path.isfile(bpath):
                        continue
                    if mt.endswith(".model"):
                        info["model"] = bpath
                    elif mt.endswith(".draft"):
                        info["draft"] = bpath
                    elif mt.endswith(".projector"):
                        info["mmproj"] = bpath
                if "model" in info:
                    discovered[tag_name] = info
    return discovered


def resolve_local_roster(extra_dirs: List[str]) -> List[Dict[str, Any]]:
    ollama_map = discover_ollama_store_models()
    search_dirs = [
        str(Path.home() / "PRIVATE/local-llm/models/gguf"),
        str(Path.home() / "PRIVATE/local-llm/models"),
        "/home/julien/claude_workspace/llm-experiments/models",
    ] + extra_dirs

    roster: List[Dict[str, Any]] = []
    used_paths = set()

    for role in CANONICAL_ROLES:
        found_path = ""
        draft_path = ""
        matched_tag = ""

        # 1) Recherche dans Ollama par tag exact ou préfixe
        for t in role["ollama_tags"]:
            if t in ollama_map:
                found_path = ollama_map[t]["model"]
                draft_path = ollama_map[t].get("draft", "")
                matched_tag = t
                break
        if not found_path:
            base_prefix = role["ollama_tags"][0].split(":")[0].lower()
            for k, v in ollama_map.items():
                if k.lower().startswith(base_prefix + ":"):
                    found_path = v["model"]
                    draft_path = v.get("draft", "")
                    matched_tag = k
                    break

        # 2) Recherche dans les dossiers GGUF locaux
        if not found_path:
            for d in search_dirs:
                if not os.path.isdir(d):
                    continue
                for pat in role["file_patterns"]:
                    hits = sorted(glob.glob(os.path.join(d, pat)))
                    if hits:
                        found_path = hits[0]
                        matched_tag = os.path.basename(found_path)
                        break
                if found_path:
                    break

        if found_path and os.path.isfile(found_path) and found_path not in used_paths:
            used_paths.add(found_path)
            roster.append({
                "slot": role["slot"],
                "title": role["title"],
                "tag": matched_tag,
                "path": found_path,
                "draft_path": draft_path,
            })

    return roster


# ---------------------------------------------------------------------------
# 3. Parseur binaire GGUF v3
# ---------------------------------------------------------------------------

def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, vtype: int) -> Any:
    if vtype == 8:
        return _read_str(f)
    if vtype == 9:
        atype, alen = struct.unpack("<IQ", f.read(12))
        if alen > 128 and atype in GGUF_VAL_TYPES:
            f.seek(alen * GGUF_VAL_TYPES[atype][1], 1)
            return f"<array[{alen}]>"
        vals = [_read_val(f, atype) for _ in range(min(alen, 128))]
        if alen > 128:
            for _ in range(alen - 128):
                _read_val(f, atype)
            return f"<array[{alen}]>"
        return vals
    fmt, sz = GGUF_VAL_TYPES[vtype]
    return struct.unpack(fmt, f.read(sz))[0]


def parse_gguf_header(path: str) -> Dict[str, Any]:
    file_bytes = os.path.getsize(path)
    with open(path, "rb") as f:
        magic, _ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Non-GGUF file: {path}")
        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kv[k] = _read_val(f, vt)

        raw_tensors: List[Tuple[str, int, int, int]] = []
        for _ in range(n_tensors):
            tname = _read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndims)]
            gtype, off = struct.unpack("<IQ", f.read(12))
            numel = 1
            for d in dims:
                numel *= d
            raw_tensors.append((tname, numel, gtype, off))

        header_end = f.tell()
        alignment = int(kv.get("general.alignment", 32)) or 32
        data_start = ((header_end + alignment - 1) // alignment) * alignment
        data_section_bytes = max(0, file_bytes - data_start)

        sorted_t = sorted(raw_tensors, key=lambda x: x[3])
        exps_bytes = 0
        non_exps_bytes = 0
        for idx, (tname, numel, gtype, off) in enumerate(sorted_t):
            if idx + 1 < len(sorted_t) and sorted_t[idx + 1][3] >= off:
                nb = sorted_t[idx + 1][3] - off
            elif data_section_bytes > off:
                nb = data_section_bytes - off
            else:
                _qn, bs, ts = GGML_QUANT_TABLE.get(gtype, ("UNK", 1, 2))
                nb = (numel // bs) * ts
            if "_exps" in tname:
                exps_bytes += nb
            else:
                non_exps_bytes += nb

    arch = str(kv.get("general.architecture", "unknown"))
    n_layers = int(kv.get(f"{arch}.block_count", 0))
    n_embd = int(kv.get(f"{arch}.embedding_length", 0))
    n_expert = int(kv.get(f"{arch}.expert_count", 0))
    n_expert_used = int(kv.get(f"{arch}.expert_used_count", 0))
    raw_hkv = kv.get(f"{arch}.attention.head_count_kv", kv.get(f"{arch}.attention.head_count", 0))
    hkv_list = [int(x) for x in raw_hkv] if isinstance(raw_hkv, list) else ([int(raw_hkv)] * n_layers if n_layers else [])
    n_heads = kv.get(f"{arch}.attention.head_count", 1)
    if isinstance(n_heads, list):
        n_heads = n_heads[0] if n_heads else 1
    def_hd = (n_embd // int(n_heads)) if int(n_heads) > 0 else 128
    k_len = int(kv.get(f"{arch}.attention.key_length", def_hd))
    v_len = int(kv.get(f"{arch}.attention.value_length", def_hd))
    k_swa = int(kv.get(f"{arch}.attention.key_length_swa", k_len))
    v_swa = int(kv.get(f"{arch}.attention.value_length_swa", v_len))
    swa_win = int(kv.get(f"{arch}.attention.sliding_window", 0))
    swa_pat = kv.get(f"{arch}.attention.sliding_window_pattern", None)

    def kv_gib(ctx_tok: int, bpe: float = 1.0625) -> float:
        tot = 0.0
        for i in range(n_layers):
            hkv = hkv_list[i] if i < len(hkv_list) else 0
            if hkv == 0:
                continue
            is_swa = isinstance(swa_pat, list) and i < len(swa_pat) and bool(swa_pat[i])
            cells = min(ctx_tok, swa_win + 512) if (is_swa and swa_win > 0) else ctx_tok
            kl, vl = (k_swa, v_swa) if (is_swa and swa_win > 0) else (k_len, v_len)
            tot += cells * hkv * (kl + vl) * bpe
        return round(tot / (1024 ** 3), 3)

    is_moe = n_expert > 1 and exps_bytes > 0
    active_bytes = non_exps_bytes + ((n_expert_used / n_expert) * exps_bytes if is_moe else 0)
    return {
        "arch": arch,
        "file_gib": round(file_bytes / (1024 ** 3), 3),
        "weights_gib": round((non_exps_bytes + exps_bytes) / (1024 ** 3), 3),
        "always_resident_gib": round(non_exps_bytes / (1024 ** 3), 3),
        "expert_pool_gib": round(exps_bytes / (1024 ** 3), 3),
        "is_moe": is_moe,
        "experts": f"{n_expert_used}/{n_expert}" if is_moe else "dense",
        "active_read_gib": round(active_bytes / (1024 ** 3), 3),
        "kv_8k_q8_gib": kv_gib(8192),
        "kv_32k_q8_gib": kv_gib(32768),
    }


# ---------------------------------------------------------------------------
# 4. Exécution `llama-bench` et `llama-server` (durcissement Darwin caffeinate + Metal)
# ---------------------------------------------------------------------------

def wrap_darwin_cmd(cmd: List[str]) -> List[str]:
    if IS_DARWIN and shutil.which("caffeinate"):
        return ["caffeinate", "-dimsu"] + cmd
    return cmd


def run_llama_bench(
    bench_bin: str,
    model_path: str,
    threads: int,
    reps: int,
    include_pp2048: bool,
) -> Dict[str, Any]:
    p_arg = "512,2048" if include_pp2048 else "512"
    cmd = wrap_darwin_cmd([
        bench_bin,
        "-m", model_path,
        "-t", str(threads),
        "-ngl", "99" if IS_DARWIN else "0",
        "-fa", "1",
        "-p", p_arg,
        "-n", "128",
        "-r", str(reps),
        "-o", "json",
    ])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {proc.stderr[-350:]}")
    rows = json.loads(proc.stdout)
    out: Dict[str, Any] = {}
    for r in rows:
        if r["n_prompt"] == 512 and r["n_gen"] == 0:
            out["pp512_tps"] = round(r["avg_ts"], 2)
            out["pp512_std"] = round(r["stddev_ts"], 2)
            out["backends"] = r.get("backends", "")
            out["gpu_info"] = r.get("gpu_info", "")
            out["build_commit"] = r.get("build_commit", "")
        elif r["n_prompt"] == 2048 and r["n_gen"] == 0:
            out["pp2048_tps"] = round(r["avg_ts"], 2)
        elif r["n_gen"] == 128 and r["n_prompt"] == 0:
            out["tg128_tps"] = round(r["avg_ts"], 2)
            out["tg128_std"] = round(r["stddev_ts"], 2)
    return out


def start_server(
    server_bin: str,
    model_path: str,
    port: int,
    threads: int,
    ctx_size: int = 8192,
    draft_path: str = "",
) -> Tuple[subprocess.Popen, float]:
    extra: List[str] = ["--reasoning", "off"]
    if draft_path and os.path.isfile(draft_path):
        extra.extend([
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "3",
            "--spec-draft-backend-sampling",
            "--spec-draft-model", draft_path,
        ])
    cmd = wrap_darwin_cmd([
        server_bin,
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_size),
        "-np", "1",
        "-t", str(threads),
        "-ngl", "99" if IS_DARWIN else "0",
        "--flash-attn", "auto",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--no-webui",
    ] + extra)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            logs = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"llama-server exited ({proc.returncode}): {logs[-500:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                if r.status == 200:
                    return proc, round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception:
            time.sleep(0.2)
    proc.terminate()
    raise TimeoutError(f"Timeout /health sur le port {port}")


def stop_server(proc: Optional[subprocess.Popen]) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=4)


def run_chat_request(port: int, prompt: str, max_tokens: int) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    timings: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            now = time.perf_counter()
            chunk = json.loads(body)
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and t_first is None:
                    t_first = now
            if chunk.get("timings"):
                timings = chunk["timings"]
    t_end = time.perf_counter()
    ttft_ms = round(((t_first - t0) if t_first else (t_end - t0)) * 1000.0, 1)
    draft_n = timings.get("draft_n", 0)
    draft_acc = round(100.0 * timings.get("draft_n_accepted", 0) / draft_n, 1) if draft_n > 0 else None
    return {
        "ttft_ms": ttft_ms,
        "total_s": round(t_end - t0, 2),
        "prompt_tokens": timings.get("prompt_n", 0),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
        "eval_tokens": timings.get("predicted_n", 0),
        "eval_tps": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_accept_pct": draft_acc,
    }


# ---------------------------------------------------------------------------
# 5. Phase 4 : Échelle de Co-Résidence Multi-Serveurs (Paliers 48 Go vs 64 Go)
# ---------------------------------------------------------------------------

def run_coresidency_ladder(
    server_bin: str,
    by_slot: Dict[str, Dict[str, Any]],
    hw: Dict[str, Any],
    min_free_gib: float,
    base_port: int = 18200,
) -> List[Dict[str, Any]]:
    """
    Teste 4 paliers progressifs de co-résidence simultanée en mémoire unifiée :
      Palier 1 (~21 Gio) : Ancre MoE A (Gemma4 26B) + Pair Code (Exaone 7.8B)
      Palier 2 (~29 Gio) : Ancre MoE A + Exaone 7.8B + Mistral-Nemo 12B  [Optimum Mac 48 Go]
      Palier 3 (~39 Gio) : Dual-MoE Gemma4 26B + Qwen3.6 35B-A3B         [Frontière 48 Go / Confort 64 Go]
      Palier 4 (~50 Gio) : Pack A Complet (Gemma4 26B + Qwen3.6 35B + Nemo 12B + Exaone/E4B) [Exclusif 64 Go]
    """
    rungs = [
        ("PALIER_1_21GIB", "Palier 1 (~21 Gio — MoE + 1 Pair)", ["anchor_gemma4_26b", "peer_exaone"]),
        ("PALIER_2_29GIB", "Palier 2 (~29 Gio — MoE + 2 Pairs, Optimum 48 Go)", ["anchor_gemma4_26b", "peer_exaone", "peer_nemo"]),
        ("PALIER_3_39GIB_DUAL_MOE", "Palier 3 (~39 Gio — Dual-MoE Gemma4 26B + Qwen3.6 35B)", ["anchor_gemma4_26b", "coanchor_qwen36_35b"]),
        ("PALIER_4_50GIB_PACK_A", "Palier 4 (~50 Gio — Pack A Complet 4 Serveurs Co-Résidents)", ["anchor_gemma4_26b", "coanchor_qwen36_35b", "peer_nemo", "peer_exaone"]),
        ("PALIER_5_SWE_80B_PAIR", "Palier 5 (Forteresse SWE — Qwen3-Coder-Next 80B + EXAONE 7.8B)", ["swe_coder_80b", "peer_exaone"]),
    ]

    # Fallback mode smoke si les grands MoE ne sont pas présents sur une petite machine de test
    if "anchor_gemma4_26b" not in by_slot and len(by_slot) >= 2:
        avail_slots = list(by_slot.keys())[:3]
        rungs = [("PALIER_SMOKE_LOCAL", f"Palier Smoke ({len(avail_slots)} modèles locaux)", avail_slots)]

    ladder_results: List[Dict[str, Any]] = []
    for rung_id, rung_title, wanted_slots in rungs:
        missing = [s for s in wanted_slots if s not in by_slot]
        if missing:
            ladder_results.append({
                "rung_id": rung_id,
                "title": rung_title,
                "status": "skipped_missing_models",
                "missing_slots": missing,
            })
            continue

        total_weights_gib = round(sum(by_slot[s]["gguf"]["weights_gib"] for s in wanted_slots), 2)
        est_total_gib = round(total_weights_gib + 0.65 * len(wanted_slots), 2)

        # Garde-fou strict pour ne jamais bloquer la machine hôte
        if est_total_gib > hw["total_ram_gib"] - min_free_gib:
            print(f"  [Skip Sécurité] {rung_title} : {est_total_gib} Gio requis > plafond sûr ({hw['total_ram_gib'] - min_free_gib:.1f} Gio)", flush=True)
            ladder_results.append({
                "rung_id": rung_id,
                "title": rung_title,
                "status": "exceeds_physical_ram_guard",
                "estimated_resident_gib": est_total_gib,
                "host_ram_gib": hw["total_ram_gib"],
            })
            continue

        print(f"\n  [Co-Résidence] {rung_title} (poids cumulés = {total_weights_gib} Gio)...", flush=True)
        procs: List[Tuple[str, int, subprocess.Popen]] = []
        aborted_reason = ""
        load_times_ms: Dict[str, float] = {}
        try:
            for idx, slot in enumerate(wanted_slots):
                free_before = get_free_memory_gib()
                need_next = by_slot[slot]["gguf"]["weights_gib"]
                if not IS_DARWIN and free_before < need_next + min_free_gib:
                    aborted_reason = f"MemAvailable insuffisante avant {slot} ({free_before} Gio libres)"
                    break
                port = base_port + idx
                p, lms = start_server(
                    server_bin,
                    by_slot[slot]["path"],
                    port=port,
                    threads=hw["recommended_threads"],
                    ctx_size=8192,
                    draft_path=by_slot[slot].get("draft_path", ""),
                )
                procs.append((slot, port, p))
                load_times_ms[slot] = lms
                # Matérialisation de 24 tokens
                _ = run_chat_request(port, "Reply with the single word READY.", 16)
                print(f"    + {by_slot[slot]['tag']:24s} prêt sur :{port} ({lms} ms) | RAM libre={get_free_memory_gib()} Gio", flush=True)

            if aborted_reason:
                ladder_results.append({
                    "rung_id": rung_id,
                    "title": rung_title,
                    "status": "stopped_by_memory_guard",
                    "reason": aborted_reason,
                    "estimated_resident_gib": est_total_gib,
                })
                continue

            # 2 tours complets d'appels en chaîne A -> B -> ... -> A pour mesurer la bascule à chaud (0 rechargement !)
            round1_tps: Dict[str, float] = {}
            round2_switch_ttft_ms: Dict[str, float] = {}
            t_round2_start = time.perf_counter()
            for round_idx in (1, 2):
                for slot, port, _p in procs:
                    r = run_chat_request(
                        port,
                        "Give two concrete bullet points on memory-bandwidth bottlenecks in local LLM inference.",
                        64,
                    )
                    if round_idx == 1:
                        round1_tps[slot] = r["eval_tps"]
                    else:
                        round2_switch_ttft_ms[slot] = r["ttft_ms"]
            round2_total_s = round(time.perf_counter() - t_round2_start, 2)

            mem_per_proc = {}
            total_rss_mib = 0.0
            total_fp_mib = 0.0
            for slot, _port, p in procs:
                pm = read_process_memory_mib(p.pid)
                mem_per_proc[slot] = pm
                total_rss_mib += pm["rss_mib"]
                total_fp_mib += pm["phys_footprint_mib"]

            ladder_results.append({
                "rung_id": rung_id,
                "title": rung_title,
                "status": "pass",
                "weights_sum_gib": total_weights_gib,
                "total_rss_gib": round(total_rss_mib / 1024.0, 2),
                "total_phys_footprint_gib": round(total_fp_mib / 1024.0, 2),
                "free_ram_during_co_residency_gib": get_free_memory_gib(),
                "load_times_ms": load_times_ms,
                "co_resident_decode_tps": round1_tps,
                "hot_switch_ttft_ms": round2_switch_ttft_ms,
                "round2_full_chain_s": round2_total_s,
                "per_process_memory_mib": mem_per_proc,
            })
            print(
                f"    [PASS] {rung_title} | Débits co-résidents={round1_tps} t/s | "
                f"TTFT bascule chaude={round2_switch_ttft_ms} ms | RSS cumulé={total_rss_mib/1024:.2f} Gio",
                flush=True,
            )
        except Exception as e:
            print(f"    [ÉCHEC PALIER] {rung_title} : {e}", flush=True)
            ladder_results.append({
                "rung_id": rung_id,
                "title": rung_title,
                "status": "failed",
                "error": str(e),
                "weights_sum_gib": total_weights_gib,
            })
        finally:
            for _slot, _port, p in procs:
                stop_server(p)
            time.sleep(1.0)

    return ladder_results


# ---------------------------------------------------------------------------
# 6. Rapport Markdown auto-généré par instance
# ---------------------------------------------------------------------------

def write_instance_markdown(data: Dict[str, Any], md_path: str) -> None:
    hw = data["hardware"]
    md: List[str] = []
    md.append(f"# 🍎 Rapport Benchmark Instance `{hw['profile']}` — {hw['chip']} ({hw['total_ram_gib']} Gio)\n")
    md.append(f"**Date :** {data['timestamp']}  ")
    md.append(f"**Hôte :** `{hw['hostname']}` · {hw['os']}  ")
    md.append(f"**CPU / Threads :** `{hw['p_cores']}` P-cores + `{hw['e_cores']}` E-cores (`-t {hw['recommended_threads']}`)  ")
    md.append(f"**Working Set GPU / RAM utilisable :** **`{hw['usable_working_set_gib']} Gio`** (`iogpu.wired_limit_mb = {hw['iogpu_wired_limit_mb']}`)  ")
    md.append(f"**Bande passante effective mesurée (médiane `tg128`) :** **`{data['calibrated_effective_bw_gib_s']} Gio/s`**\n")

    md.append("## 1. Micro-Benchmark & Bande Passante par Modèle (`llama-bench`)\n")
    md.append("| Modèle | Arch | Poids (Gio) | Lu/tok (Gio) | KV 32K `q8_0` | Prefill `pp512` (t/s) | Prefill `pp2048` (t/s) | Decode `tg128` (t/s) | Bande passante eff. |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in data["models"]:
        g = m["gguf"]
        b = m.get("llama_bench") or {}
        md.append(
            f"| **{m['tag']}** | `{g['arch']}` ({g['experts']}) | {g['weights_gib']:.2f} | **{g['active_read_gib']:.2f}** | "
            f"{g['kv_32k_q8_gib']:.2f} Gio | {b.get('pp512_tps', '—')} | {b.get('pp2048_tps', '—')} | "
            f"**{b.get('tg128_tps', '—')}** | `{m.get('effective_bw_gib_s', '—')} Gio/s` |"
        )

    md.append("\n## 2. Benchmark de Bout en Bout (`llama-server`, KV `q8_0`, MTP inclus si disponible)\n")
    md.append("| Modèle | Mode | Load (ms) | Footprint / RSS | Short (t/s) | Code SWE (t/s) | Long Arch (t/s) | TTFT moyen (ms) | Accept. MTP |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in data["models"]:
        for srv in m.get("server_runs", []):
            wk = srv["workloads"]
            ttfts = [v["ttft_ms"] for v in wk.values()]
            avg_ttft = round(statistics.mean(ttfts), 1) if ttfts else 0.0
            acc = wk.get("code_swe", {}).get("draft_accept_pct")
            acc_s = f"{acc}%" if acc is not None else "—"
            md.append(
                f"| **{m['tag']}** | `{srv['mode']}` | {srv['load_ms']} ms | {srv['memory_mib']['phys_footprint_mib']} Mio | "
                f"**{wk.get('short_factual', {}).get('eval_tps', '—')}** | **{wk.get('code_swe', {}).get('eval_tps', '—')}** | "
                f"**{wk.get('long_arch', {}).get('eval_tps', '—')}** | {avg_ttft} ms | {acc_s} |"
            )

    md.append("\n## 3. Échelle Progressive de Co-Résidence Multi-Serveurs (Frontière 48 Go vs 64 Go)\n")
    md.append("| Palier | Statut | Poids cumulés | RSS / Footprint | Débits co-résidents (t/s) | TTFT bascule chaude (ms) |")
    md.append("| :--- | :---: | :---: | :---: | :--- | :--- |")
    for r in data["coresidency_ladder"]:
        if r["status"] == "pass":
            md.append(
                f"| **{r['title']}** | ✅ PASS | `{r['weights_sum_gib']} Gio` | `{r['total_rss_gib']} Gio` / `{r['total_phys_footprint_gib']} Gio` | "
                f"`{r['co_resident_decode_tps']}` | `{r['hot_switch_ttft_ms']}` |"
            )
        else:
            reason = r.get("reason") or r.get("error") or ", ".join(r.get("missing_slots", []))
            md.append(f"| **{r['title']}** | ⚠️ `{r['status']}` | `{r.get('estimated_resident_gib', r.get('weights_sum_gib', '—'))} Gio` | — | {reason} | — |")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Multi-Instances Mac M1 Max 64 Go / Mac 48 Go / Linux")
    parser.add_argument("--profile", default="auto", help="auto | m1max-64gb | mac-48gb | linux-ddr4")
    parser.add_argument("--llama-bin-dir", default="", help="Dossier optionnel contenant llama-bench et llama-server")
    parser.add_argument("--extra-models-dir", nargs="*", default=[], help="Dossiers GGUF supplémentaires à scanner")
    parser.add_argument("--reps", type=int, default=2, help="Répétitions llama-bench (défaut: 2)")
    parser.add_argument("--min-free-gib", type=float, default=3.5, help="Marge RAM minimale de sécurité anti-blocage")
    parser.add_argument("--output-dir", default="", help="Dossier de sortie (défaut: ./output_instances)")
    parser.add_argument("--quick-smoke", action="store_true", help="Mode validation rapide (1 rep, 1 prompt, petits modèles)")
    args = parser.parse_args()

    hw = detect_hardware(args.profile)
    bench_bin, server_bin = find_llama_binaries(args.llama_bin_dir)
    out_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_instances")
    os.makedirs(out_dir, exist_ok=True)

    print("=======================================================================", flush=True)
    print(f"  BENCHMARK INSTANCE : {hw['profile']} ({hw['chip']} · {hw['total_ram_gib']} Gio)", flush=True)
    print(f"  Working set utilisable : {hw['usable_working_set_gib']} Gio | Threads : -t {hw['recommended_threads']}", flush=True)
    print("=======================================================================", flush=True)

    roster = resolve_local_roster(args.extra_models_dir)
    if not roster:
        print("[-] Aucun modèle GGUF trouvé. Lancez d'abord ./prepare_mac_instance.sh", file=sys.stderr)
        sys.exit(1)

    if args.quick_smoke:
        # En smoke test, ne garder que les 2 plus petits modèles pour valider toute la chaîne en < 45s
        roster = sorted(roster, key=lambda x: os.path.getsize(x["path"]))[:2]

    models_out: List[Dict[str, Any]] = []
    by_slot: Dict[str, Dict[str, Any]] = {}
    bw_samples: List[float] = []

    for item in roster:
        gguf = parse_gguf_header(item["path"])
        item["gguf"] = gguf
        by_slot[item["slot"]] = item

        can_fit_single = (gguf["weights_gib"] + 1.0) <= (hw["total_ram_gib"] - args.min_free_gib)
        print(f"\n>>> Modèle [{item['slot']}] : {item['tag']} ({gguf['weights_gib']} Gio, lu/tok={gguf['active_read_gib']} Gio)", flush=True)
        if not can_fit_single:
            print(f"    [Skip] Dépasse la RAM sûre de cet hôte ({hw['total_ram_gib']} Gio).", flush=True)
            models_out.append({**item, "skipped": True})
            continue

        reps = 1 if args.quick_smoke else args.reps
        bm = run_llama_bench(
            bench_bin,
            item["path"],
            threads=hw["recommended_threads"],
            reps=reps,
            include_pp2048=(not args.quick_smoke),
        )
        eff_bw = round(bm["tg128_tps"] * gguf["active_read_gib"], 2) if bm.get("tg128_tps") else None
        if eff_bw and gguf["active_read_gib"] >= 1.5:
            bw_samples.append(eff_bw)
        print(
            f"    [llama-bench] pp512={bm.get('pp512_tps')} t/s | pp2048={bm.get('pp2048_tps', '—')} t/s | "
            f"tg128={bm.get('tg128_tps')} t/s -> BW eff = {eff_bw} Gio/s",
            flush=True,
        )

        # Phase 3 : llama-server (standard + variante draft-mtp si un blob draft officiel est présent !)
        server_variants = [("base", "")]
        if item.get("draft_path") and os.path.isfile(item["draft_path"]) and not args.quick_smoke:
            server_variants.append(("draft-mtp", item["draft_path"]))

        server_runs = []
        for mode_label, dpath in server_variants:
            proc, load_ms = start_server(
                server_bin,
                item["path"],
                port=18190,
                threads=hw["recommended_threads"],
                ctx_size=4096 if args.quick_smoke else 8192,
                draft_path=dpath,
            )
            try:
                _ = run_chat_request(18190, "Say READY.", 8)
                workloads_res = {}
                active_prompts = (
                    {"short_factual": WORKLOAD_PROMPTS["short_factual"]}
                    if args.quick_smoke
                    else WORKLOAD_PROMPTS
                )
                for w_key, (w_prompt, w_max_tok) in active_prompts.items():
                    workloads_res[w_key] = run_chat_request(18190, w_prompt, 64 if args.quick_smoke else w_max_tok)
                mem_mib = read_process_memory_mib(proc.pid)
                server_runs.append({
                    "mode": mode_label,
                    "load_ms": load_ms,
                    "memory_mib": mem_mib,
                    "workloads": workloads_res,
                })
                print(
                    f"    [llama-server:{mode_label}] load={load_ms} ms | footprint={mem_mib['phys_footprint_mib']} Mio | "
                    f"short={workloads_res['short_factual']['eval_tps']} t/s",
                    flush=True,
                )
            finally:
                stop_server(proc)
                time.sleep(0.5)

        models_out.append({
            "slot": item["slot"],
            "title": item["title"],
            "tag": item["tag"],
            "gguf": gguf,
            "llama_bench": bm,
            "effective_bw_gib_s": eff_bw,
            "server_runs": server_runs,
        })

    print("\n=======================================================================", flush=True)
    print("  PHASE 4 : ÉCHELLE DE CO-RÉSIDENCE MULTI-SERVEURS (48 Go vs 64 Go)", flush=True)
    print("=======================================================================", flush=True)
    ladder = run_coresidency_ladder(server_bin, by_slot, hw, min_free_gib=args.min_free_gib)

    eff_bw_median = round(statistics.median(bw_samples), 2) if bw_samples else (
        round(statistics.median([m["effective_bw_gib_s"] for m in models_out if m.get("effective_bw_gib_s")]), 2)
        if any(m.get("effective_bw_gib_s") for m in models_out) else 0.0
    )

    ts_slug = time.strftime("%Y%m%d_%H%M%S")
    safe_host = re.sub(r"[^a-zA-Z0-9_-]+", "_", hw["hostname"])
    base_name = f"{hw['profile']}_{safe_host}_{ts_slug}"
    json_path = os.path.join(out_dir, f"results_{base_name}.json")
    md_path = os.path.join(out_dir, f"report_{base_name}.md")

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": hw,
        "calibrated_effective_bw_gib_s": eff_bw_median,
        "models": models_out,
        "coresidency_ladder": ladder,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    write_instance_markdown(payload, md_path)

    # Lien stable vers le dernier run du profil pour simplifier compare_instances.py
    latest_json = os.path.join(out_dir, f"latest_{hw['profile']}.json")
    shutil.copyfile(json_path, latest_json)

    print(f"\n[+] JSON sauvegardé     : {json_path}", flush=True)
    print(f"[+] Alias profil        : {latest_json}", flush=True)
    print(f"[+] Rapport Markdown    : {md_path}", flush=True)


if __name__ == "__main__":
    main()
