#!/usr/bin/env python3
"""engine_ab — A/B rigoureux de moteurs d'inférence GGUF : llama-server C++ contre llama-server-rs (Rust).

Réponse à la revue critique du 2026-10-24 (§3.5 et §5 point 7, output/2026-10-24_1421_revue_critique_resultats_21_24_oct.md) :

* mesures en direct uniquement (aucun spool, aucune latence rejouée) ;
* UN seul dictionnaire de configuration génère les deux lignes de commande ; chaque option est classée
  (égale, égale par construction, asymétrique, différence inhérente, propre à un moteur) et toute option
  qu'un moteur ne prend pas en charge est affichée, jamais ignorée en silence ;
* noms d'options vérifiés dans les sources (llama.cpp/common/arg.cpp, rust_llama_server/src/main.rs) et
  dans le binaire C++ (libllama-common) avant tout démarrage ;
* ordre ABBA, un serveur neuf par cellule (répétition × température × moteur) : table n-gram et cache de
  prompts vides, donc décodage spéculatif mesuré en première exposition (jamais de deuxième passe) ;
* une requête d'échauffement écartée, puis tous les prompts en séquence (flux SSE → TTFT) ;
* mémoire poids projetés compris (RSS, footprint, vmmap) en plus de phys_footprint, mémoire GPU (ioreg),
  temps CPU et GPU du processus serveur (routeur + enfants pour le C++) ;
* parité des sorties à T=0 (texte exact, divergence en tokens) ;
* médianes, différences appariées par prompt et IC95 % bootstrap hiérarchique ; verdict « no difference
  established » tant que l'IC contient 0 ; toutes les répétitions publiées (jamais la meilleure seule).

Usage (depuis la racine du dépôt) :
  H=.agents/skills/moa-bench-harness/scripts
  .venv/bin/python $H/engine_ab.py --model gemma4:26b-a4b --suite dev42 --limit 10 --reps 5 --dry-run
  .venv/bin/python $H/engine_ab.py --model gemma4:26b-a4b --suite dev42 --limit 10 --reps 5
  .venv/bin/python $H/engine_ab.py --report-from output/<YYYY-MM-DD_HHMM>_engine_ab_<sujet>.json

Documentation : .agents/skills/moa-bench-harness/references/engine_ab.md
Tests : .venv/bin/python -m unittest tests/test_engine_ab.py
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import http.client
import importlib.util
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# ------------------------------------------------------------------------------------------------
# Chemins et constantes
# ------------------------------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve()
SCRIPTS_DIR = SCRIPT_PATH.parent
SKILL_DIR = SCRIPTS_DIR.parent
REPO_ROOT = SCRIPT_PATH.parents[4]
OUTPUT_DIR = REPO_ROOT / "output"
WORK_ROOT = REPO_ROOT / "work" / "engine_ab"
DOC_PATH = SKILL_DIR / "references" / "engine_ab.md"
REVIEW_PATH = OUTPUT_DIR / "2026-10-24_1421_revue_critique_resultats_21_24_oct.md"
CPP_BIN_DEFAULT = REPO_ROOT / "llama.cpp" / "build" / "bin" / "llama-server"
RUST_BIN_DEFAULT = REPO_ROOT / "rust_llama_server" / "target" / "release" / "llama-server-rs"
CPP_ARG_SOURCE = REPO_ROOT / "llama.cpp" / "common" / "arg.cpp"
RUST_SRC_DIR = REPO_ROOT / "rust_llama_server" / "src"
RUST_MAIN_SOURCE = RUST_SRC_DIR / "main.rs"
RUST_SOURCES = (RUST_SRC_DIR / "main.rs", RUST_SRC_DIR / "engine.rs", RUST_SRC_DIR / "c_shim.c")
MANAGER_PATH = REPO_ROOT / "local_llm_adk" / "inference" / "llama_server_manager.py"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"

SCHEMA = "engine_ab/v1"
ENGINE_KINDS = ("cpp", "rust")
ENGINE_LABELS = {"cpp": "llama-server C++", "rust": "llama-server-rs (Rust)"}
ENGINE_PROCESS_NAMES = ("llama-server", "llama-server-rs")
MIB = 1024.0 * 1024.0
GIB = 1024.0 * MIB
WARMUP_PROMPT = "Réponds uniquement par le mot : prêt."
VERDICT_DIFF = "difference established"
VERDICT_NONE = "no difference established"
VERDICT_INSUFFICIENT = "insufficient data"
VERDICT_FR = {VERDICT_DIFF: "écart établi", VERDICT_NONE: "aucun écart établi", VERDICT_INSUFFICIENT: "données insuffisantes"}
ENV_DROP_KEYS = ("LLAMA_SPEC_TYPE", "LLAMA_SPEC_DEFAULT", "LLAMA_RS_PRELOAD")
ENV_DROP_PREFIXES = ("LLAMA_ARG_",)
SUPPORTED_STATUSES = ("flag", "request", "default")
UNSUPPORTED_STATUSES = ("fixed", "absent", "ignored", "inherent")
MIN_FREE_DISK_GB = 15.0
MIN_FREE_DISK_GB_FEW_MODELS = 10.0  # preflight.py : seuil critique 10 Go quand ≤ 3 modèles résidents (LLAMA_MODELS_MAX ≤ 3)
WARN_FREE_DISK_GB = 40.0

# UN seul dictionnaire de configuration : les deux lignes de commande et la requête en dérivent.
DEFAULT_CONFIG: Dict[str, Any] = {
    # serveur
    "host": "127.0.0.1",
    "port": 8099,                 # ≠ 8088 (serveur de production) ; le run refuse un port occupé
    "server_mode": "router",      # router = configuration de production (--models-dir) ; single = -m <gguf>
    "models_dir": "models/gguf",
    "models_max": 1,
    "models_preset": "local_llm_adk/configs/llama_models_preset.ini",
    # contexte, lots, fils, GPU
    "ctx_size": 8192,
    "parallel": 1,
    "batch_size": 2048,
    "ubatch_size": 512,
    "threads": 8,
    "threads_batch": 8,
    "n_gpu_layers": 99,
    "flash_attn": "on",
    "cache_type_k": "q8_0",
    "cache_type_v": "q8_0",
    "mmap": True,
    "fit": "off",
    # caches
    "cache_ram_mib": 2048,
    "swa_full": True,
    "kv_unified": True,
    "ctx_checkpoints": 8,
    # gabarit de chat et raisonnement
    "jinja": True,
    "reasoning": "off",
    # décodage spéculatif (même algorithme des deux côtés)
    "spec_type": "off",
    "spec_ngram_simple_size_n": 12,
    "spec_ngram_simple_size_m": 48,
    "spec_ngram_simple_min_hits": 1,
    "spec_ngram_mod_n_match": 24,
    "spec_ngram_mod_n_min": 48,
    "spec_ngram_mod_n_max": 64,
    # échantillonneur (champ de requête pour les deux moteurs + défaut CLI côté C++)
    "seed": 42,
    "top_k": 40,
    "top_p": 0.95,
    "min_p": 0.05,
    "repeat_penalty": 1.0,
    "repeat_last_n": 64,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    # requête
    "max_tokens": 512,
    "cache_prompt": True,
    "system_prompt": "",
}

SPEC_CHOICES = ("off", "ngram-simple", "ngram-mod")
SPEC_SUPPORT: Dict[str, Dict[str, str]] = {
    "cpp": {
        "none": "natif",
        "ngram-simple": "natif (common/ngram-map.cpp)",
        "ngram-mod": "natif (common/ngram-mod.cpp)",
        "ngram-map-k": "natif (common/ngram-map.cpp)",
        "ngram-map-k4v": "natif (common/ngram-map.cpp)",
        "ngram-cache": "natif (common/ngram-cache.cpp)",
    },
    "rust": {
        "none": "natif",
        "ngram-simple": "réimplémentation Rust du même algorithme (engine.rs, SpecType::NgramSimple)",
        "ngram-mod": "réimplémentation Rust du même algorithme (engine.rs, NgramMod)",
        "ngram-map-k": "réimplémentation Rust (engine.rs, SpecType::NgramMapK)",
        "ngram-map-k4v": "MAPPED: ramené à ngram-map-k, autre algorithme (engine.rs parse_spec_type)",
        "ngram-cache": "MAPPED: ramené à ngram-map-k, autre algorithme (engine.rs parse_spec_type)",
    },
}

REQUEST_METRICS: List[Dict[str, Any]] = [
    {"key": "wall_s", "label": "Latence murale par requête (s)", "direction": "lower", "scale": "ratio", "primary": True},
    {"key": "ttft_s", "label": "Temps jusqu'au 1er token, TTFT (s)", "direction": "lower", "scale": "ratio", "primary": True},
    {"key": "decode_tps_client", "label": "Débit de décodage mesuré côté client (tok/s)", "direction": "higher", "scale": "ratio", "primary": True},
    {"key": "decode_tps_server", "label": "Débit de décodage déclaré par le serveur (tok/s)", "direction": "higher", "scale": "ratio", "primary": False},
    {"key": "prompt_tps_server", "label": "Débit de prefill déclaré par le serveur (tok/s)", "direction": "higher", "scale": "ratio", "primary": False},
    {"key": "completion_tokens", "label": "Tokens générés par requête", "direction": "neutral", "scale": "ratio", "primary": False},
]
CELL_METRICS: List[Dict[str, Any]] = [
    {"key": "rss_max_mib", "label": "RSS max du serveur, poids projetés compris (MiB)", "direction": "lower", "scale": "ratio", "primary": True},
    {"key": "footprint_resident_end_mib", "label": "footprint résident total (sale + propre + récupérable) en fin de cellule (MiB)", "direction": "lower", "scale": "ratio", "primary": False},
    {"key": "vmmap_resident_end_mib", "label": "vmmap : résident TOTAL en fin de cellule (MiB)", "direction": "lower", "scale": "ratio", "primary": False},
    {"key": "phys_footprint_max_mib", "label": "phys_footprint max, poids projetés EXCLUS (MiB)", "direction": "lower", "scale": "ratio", "primary": False},
    {"key": "gpu_in_use_delta_mib", "label": "Mémoire GPU « In use » − référence avant démarrage (MiB, compteur global)", "direction": "lower", "scale": "diff", "primary": False},
    {"key": "cpu_s_prompts", "label": "Temps CPU du serveur pendant les prompts (s)", "direction": "lower", "scale": "ratio", "primary": False},
    {"key": "cpu_ms_per_token", "label": "Temps CPU du serveur par token généré (ms)", "direction": "lower", "scale": "ratio", "primary": True},
    {"key": "gpu_ms_per_token", "label": "Temps GPU par token généré (ms)", "direction": "lower", "scale": "ratio", "primary": False},
    {"key": "cold_start_s", "label": "Démarrage à froid : lancement → 1re réponse (s)", "direction": "lower", "scale": "ratio", "primary": False},
]


class UsageError(Exception):
    """Paramètres invalides ou run refusé avant tout démarrage."""


class CellError(Exception):
    """Échec d'une cellule (serveur qui ne démarre pas, échauffement en échec…)."""


# ------------------------------------------------------------------------------------------------
# Petits utilitaires
# ------------------------------------------------------------------------------------------------
def _abs(p: Any) -> Path:
    q = Path(str(p)).expanduser()
    return q if q.is_absolute() else (REPO_ROOT / q)


def _rel(p: Any) -> str:
    q = Path(str(p))
    try:
        return q.resolve().relative_to(REPO_ROOT).as_posix()
    except Exception:
        return str(q)


def _num(v: Any) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:.1f}" if v.is_integer() else repr(v)
    return str(v)


def _tkey(t: float) -> str:
    return f"{float(t):g}"


def _int(v: Any) -> Optional[int]:
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None


def _float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def sha256_file(path: Path, chunk: int = 1 << 20) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _mtime_iso(p: Path) -> Optional[str]:
    try:
        return dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return None


def _drop_env(key: str) -> bool:
    return key in ENV_DROP_KEYS or any(key.startswith(pref) for pref in ENV_DROP_PREFIXES)


def server_env(base: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, str], List[str]]:
    """Environnement des serveurs sans variable qui modifierait leur configuration en silence."""
    src = dict(os.environ if base is None else base)
    removed = sorted(k for k in src if _drop_env(k))
    return {k: v for k, v in src.items() if not _drop_env(k)}, removed


def min_free_disk_gb(cfg: Dict[str, Any]) -> float:
    """Seuil BLOQUANT d'espace disque libre, même règle que preflight.py : 10 Go si ≤ 3 modèles résidents, 15 Go sinon."""
    return MIN_FREE_DISK_GB_FEW_MODELS if int(cfg.get("models_max", 1) or 1) <= 3 else MIN_FREE_DISK_GB


def flag_tokens(args: Sequence[str]) -> List[str]:
    return [a for a in args if re.match(r"^--?[A-Za-z]", a)]


# ------------------------------------------------------------------------------------------------
# Configuration et parité des options
# ------------------------------------------------------------------------------------------------
def coerce_like(default: Any, raw: str) -> Any:
    if isinstance(default, bool):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise UsageError(f"valeur booléenne invalide : {raw!r}")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def make_config(overrides: Optional[Dict[str, Any]] = None, sets: Sequence[str] = ()) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    for item in sets:
        if "=" not in item:
            raise UsageError(f"--set attend KEY=VALUE, reçu {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in cfg:
            raise UsageError(f"clé de configuration inconnue : {k!r} (clés : {', '.join(sorted(cfg))})")
        cfg[k] = coerce_like(DEFAULT_CONFIG[k], v)
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        if k not in cfg:
            raise UsageError(f"clé de configuration inconnue : {k!r}")
        cfg[k] = v
    if cfg["spec_type"] == "none":
        cfg["spec_type"] = "off"
    if cfg["server_mode"] not in ("router", "single"):
        raise UsageError("server_mode doit valoir router ou single")
    if cfg["flash_attn"] not in ("on", "off", "auto"):
        raise UsageError("flash_attn doit valoir on, off ou auto")
    return cfg


def _flag(*args: Any, detail: str = "") -> Dict[str, Any]:
    return {"args": [str(a) for a in args], "status": "flag", "detail": detail}


def _side(status: str, detail: str, args: Sequence[Any] = ()) -> Dict[str, Any]:
    return {"args": [str(a) for a in args], "status": status, "detail": detail}


def read_preset_section(path: Optional[Path], section: str) -> Optional[Dict[str, str]]:
    """Section `[section]` d'un fichier de préréglages llama-server (INI simple, clés hors section ignorées)."""
    if path is None or not Path(path).exists():
        return None
    cur: Optional[str] = None
    out: Dict[str, Dict[str, str]] = {}
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        m = re.match(r"^\[(.+)\]$", line)
        if m:
            cur = m.group(1).strip()
            out.setdefault(cur, {})
            continue
        if cur is not None and "=" in line:
            k, v = line.split("=", 1)
            out[cur][k.strip()] = v.strip()
    return out.get(section, {})


def parity_rows(cfg: Dict[str, Any], temperature: float, model_ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Une ligne par option : arguments de chaque moteur, statut de prise en charge, parité, blocage.

    Les lignes de commande sont la concaténation des `args` de ces lignes (cohérence par construction).
    Statuts : flag (option CLI), request (champ de la requête), default (défaut du moteur, égal),
    fixed (codé en dur), absent (n'existe pas), ignored (acceptée puis ignorée), inherent (implémentation différente).
    Parités : equal, equal_by_construction, ASYMMETRIC (bloquant), inherent, engine_specific.
    """
    rows: List[Dict[str, Any]] = []

    def add(option: str, label: str, value: Any, cpp: Dict[str, Any], rust: Dict[str, Any], parity: str,
            note: str = "", blocking: Optional[bool] = None) -> None:
        rows.append({"option": option, "label": label, "value": value, "cpp": cpp, "rust": rust, "parity": parity,
                     "blocking": (parity == "ASYMMETRIC") if blocking is None else bool(blocking), "note": note})

    def by_construction(ok: bool) -> str:
        return "equal_by_construction" if ok else "ASYMMETRIC"

    host, port = cfg["host"], int(cfg["port"])
    add("host", "Adresse d'écoute", host, _flag("--host", host), _flag("--host", host), "equal")
    add("port", "Port HTTP", port, _flag("--port", port), _flag("--port", port), "equal")

    if cfg["server_mode"] == "router":
        md, mm = model_ctx.get("models_dir") or str(_abs(cfg["models_dir"])), int(cfg["models_max"])
        add("models_dir", "Répertoire des modèles (mode routeur)", md, _flag("--models-dir", md), _flag("--models-dir", md), "equal")
        add("models_max", "Modèles résidents au plus", mm, _flag("--models-max", mm), _flag("--models-max", mm), "equal")
        add("process_architecture", "Architecture de processus", "routeur",
            _side("inherent", "processus routeur sans modèle + 1 processus enfant llama-server par modèle (proxy HTTP en boucle locale)"),
            _side("inherent", "1 seul processus (moteur in-process, sans proxy)"),
            "inherent", note="mesurée telle quelle (configuration de production) ; --set server_mode=single isole le cœur d'inférence")
        preset = model_ctx.get("preset")
        if preset:
            section = model_ctx.get("preset_section") or {}
            extra = sorted(k for k in section if k != "jinja")
            add("models_preset", "Préréglages par modèle (INI)", _rel(preset),
                _flag("--models-preset", preset, detail=f"section du modèle : {section or 'absente'}"),
                _side("ignored", "--models-preset accepté puis ignoré par parse_cli (main.rs) : non transmis"),
                "ASYMMETRIC" if extra else "inherent",
                note=("clés appliquées au seul C++ : " + ", ".join(extra)) if extra
                else "la section du modèle ne contient que jinja=true (défaut du C++) : sans effet supplémentaire")
    else:
        gguf, alias = model_ctx.get("gguf_path"), model_ctx.get("alias")
        add("model_path", "Fichier GGUF (mode mono-modèle)", gguf, _flag("-m", gguf, "--alias", alias),
            _flag("-m", gguf, "--alias", alias), "equal")
        add("process_architecture", "Architecture de processus", "mono-modèle",
            _side("default", "1 processus llama-server"), _side("default", "1 processus"), "equal")

    ctx = int(cfg["ctx_size"])
    add("ctx_size", "Taille de contexte (tokens)", ctx, _flag("-c", ctx), _flag("-c", ctx), "equal")
    npar = int(cfg["parallel"])
    add("parallel", "Slots parallèles (-np)", npar, _flag("-np", npar),
        _flag("-np", npar) if npar <= 8 else _side("fixed", "plafonné à 8 (MAX_SEQ_SLOTS, main.rs)", ["-np", npar]),
        "equal" if npar <= 8 else "ASYMMETRIC")
    rb = min(2048, ctx)
    b = int(cfg["batch_size"])
    add("batch_size", "Lot logique (n_batch)", b, _flag("-b", b),
        _side("fixed", f"n_batch = min(2048, n_ctx) = {rb} codé en dur (main.rs, chargement du modèle)"), by_construction(b == rb))
    rub = min(512, rb)
    ub = int(cfg["ubatch_size"])
    add("ubatch_size", "Lot physique (n_ubatch)", ub, _flag("-ub", ub),
        _side("fixed", f"n_ubatch = min(512, n_batch) = {rub} codé en dur (main.rs)"), by_construction(ub == rub))
    add("threads", "Fils de décodage", int(cfg["threads"]), _flag("-t", cfg["threads"]), _flag("-t", cfg["threads"]), "equal")
    add("threads_batch", "Fils de prefill", int(cfg["threads_batch"]), _flag("-tb", cfg["threads_batch"]),
        _flag("-tb", cfg["threads_batch"]), "equal")
    add("n_gpu_layers", "Couches sur GPU", int(cfg["n_gpu_layers"]), _flag("-ngl", cfg["n_gpu_layers"]),
        _flag("-ngl", cfg["n_gpu_layers"]), "equal")

    fa = cfg["flash_attn"]
    if fa == "on":
        add("flash_attn", "Flash Attention", fa, _flag("-fa", "on"), _flag("-fa", "on"), "equal")
    elif fa == "auto":
        add("flash_attn", "Flash Attention", fa, _flag("-fa", "auto"),
            _flag("-fa", "off", detail="c_shim.c : off → LLAMA_FLASH_ATTN_TYPE_AUTO"), "equal")
    else:
        add("flash_attn", "Flash Attention", fa, _flag("-fa", "off"),
            _side("absent", "impossible à désactiver : -fa off donne AUTO (c_shim.c rs_llama_new_context)"), "ASYMMETRIC")

    k, v = str(cfg["cache_type_k"]), str(cfg["cache_type_v"])
    rust_kv_ok = k == v and k in ("q8_0", "f16")
    add("kv_cache_types", "Types du cache KV (K/V)", f"{k}/{v}", _flag("-ctk", k, "-ctv", v),
        _flag("-ctk", k, "-ctv", v, detail="un seul booléen kv_q8 pour K et V (q8_0 ou f16)") if rust_kv_ok
        else _side("fixed", "un seul booléen kv_q8 : K=V et q8_0 ou f16 seulement (main.rs, c_shim.c)"),
        "equal" if rust_kv_ok else "ASYMMETRIC")

    cram = int(cfg["cache_ram_mib"])
    add("cache_ram_mib", "Budget du cache de prompts en RAM (MiB)", cram, _flag("--cache-ram", cram),
        _flag("--cache-ram", cram) if cram >= 0 else _side("fixed", "-1 plafonné à 8192 MiB (main.rs)", ["--cache-ram", cram]),
        "equal" if cram >= 0 else "ASYMMETRIC",
        note="défauts : C++ 8192 MiB, Rust 2048 MiB → valeur passée explicitement aux deux")
    if cfg["swa_full"]:
        add("swa_full", "Cache SWA pleine taille", True, _flag("--swa-full"), _flag("--swa-full", "on"), "equal")
    else:
        add("swa_full", "Cache SWA pleine taille", False, _side("default", "défaut false (aucune option négative)"),
            _flag("--no-swa-full"), "equal")
    if cfg["kv_unified"]:
        add("kv_unified", "Tampon KV unifié (-kvu)", True, _flag("-kvu"),
            _side("fixed", "cparams.kv_unified = true codé en dur (c_shim.c)"), "equal_by_construction")
    else:
        add("kv_unified", "Tampon KV unifié (-kvu)", False, _flag("-no-kvu"),
            _side("fixed", "cparams.kv_unified = true codé en dur (c_shim.c)"), "ASYMMETRIC")
    ck = int(cfg["ctx_checkpoints"])
    add("ctx_checkpoints", "Checkpoints de contexte par slot", ck, _flag("--ctx-checkpoints", ck), _flag("--ctx-checkpoints", ck),
        "equal", note="défauts : C++ 32, Rust 8 → valeur passée explicitement aux deux")
    if cfg["mmap"]:
        add("mmap", "Projection mémoire des poids (mmap)", True, _flag("--mmap"),
            _side("default", "mmap activé par défaut (pas d'option positive)"), "equal")
    else:
        add("mmap", "Projection mémoire des poids (mmap)", False, _flag("--no-mmap"), _flag("--no-mmap"), "equal")
    fit = str(cfg["fit"])
    add("fit", "Ajustement automatique au matériel (-fit)", fit, _flag("-fit", fit),
        _side("fixed", "aucun ajustement automatique (équivaut à -fit off)"), by_construction(fit == "off"))
    add("reasoning", "Raisonnement (thinking)", cfg["reasoning"], _flag("--reasoning", cfg["reasoning"]),
        _flag("--reasoning", cfg["reasoning"]), "equal")
    add("chat_template", "Gabarit de chat", "jinja" if cfg["jinja"] else "non-jinja",
        _flag("--jinja" if cfg["jinja"] else "--no-jinja", detail="gabarit Jinja intégré au GGUF"),
        _side("inherent", "gabarit natif écrit en Rust par famille (format_chat_prompt) ; --jinja accepté puis ignoré"),
        "inherent", note="vérifié à l'exécution : égalité du nombre de tokens de prompt et de /apply-template")

    spec = "none" if cfg["spec_type"] in ("off", "none") else str(cfg["spec_type"])
    sym = check_spec_symmetry(spec, ENGINE_KINDS)
    add("spec_type", "Décodage spéculatif", spec,
        _flag("--spec-type", spec, detail=SPEC_SUPPORT["cpp"].get(spec, "ABSENT")),
        _flag("--spec-type", spec, detail=SPEC_SUPPORT["rust"].get(spec, "ABSENT")),
        "equal" if sym["symmetric"] else "ASYMMETRIC",
        note="" if spec == "none" else "équivalence algorithmique non prouvée : comparer les taux d'acceptation (tableau spéculatif)")
    if spec == "ngram-simple":
        for key, fl in (("spec_ngram_simple_size_n", "--spec-ngram-simple-size-n"),
                        ("spec_ngram_simple_size_m", "--spec-ngram-simple-size-m"),
                        ("spec_ngram_simple_min_hits", "--spec-ngram-simple-min-hits")):
            add(key, f"ngram-simple : {fl}", int(cfg[key]), _flag(fl, cfg[key]), _flag(fl, cfg[key]), "equal")
    if spec == "ngram-mod":
        for key, fl in (("spec_ngram_mod_n_match", "--spec-ngram-mod-n-match"),
                        ("spec_ngram_mod_n_min", "--spec-ngram-mod-n-min"),
                        ("spec_ngram_mod_n_max", "--spec-ngram-mod-n-max")):
            add(key, f"ngram-mod : {fl}", int(cfg[key]), _flag(fl, cfg[key]), _flag(fl, cfg[key]), "equal")
    if spec != "none":
        add("spec_draft_cap", "Plafond de draft (--draft-max)", "non passé",
            _side("absent", "--draft-max retiré dans cette version (arg.cpp : arg_removed)"),
            _side("default", "--draft-max non passé : 0 = sans plafond supplémentaire"), "engine_specific")

    t = float(temperature)
    add("temperature", "Température", t, _flag("--temp", _num(t), detail="défaut CLI + champ de requête"),
        _side("request", "champ de requête (défaut 0.2 si absent ; toujours envoyé)"), "equal")
    seed = int(cfg["seed"])
    add("seed", "Graine de l'échantillonneur", seed, _flag("--seed", seed, detail="défaut CLI + champ de requête"),
        _side("request", "champ de requête (défaut 42 si absent ; toujours envoyé)"), "equal")
    tk = int(cfg["top_k"])
    add("top_k", "top-k", tk, _flag("--top-k", tk, detail="défaut CLI + champ de requête"),
        _side("fixed", "K_MAX = 40 codé en dur (c_shim.c rs_llama_sample_fast) ; champ de requête ignoré"), by_construction(tk == 40))
    tp = float(cfg["top_p"])
    add("top_p", "top-p", tp, _flag("--top-p", _num(tp), detail="défaut CLI + champ de requête"),
        _side("fixed", "0,95 codé en dur (c_shim.c) ; champ de requête ignoré"), by_construction(abs(tp - 0.95) < 1e-9))
    mp = float(cfg["min_p"])
    add("min_p", "min-p", mp, _flag("--min-p", _num(mp), detail="défaut CLI + champ de requête"),
        _side("fixed", "0,05 codé en dur (c_shim.c) ; champ de requête ignoré"), by_construction(abs(mp - 0.05) < 1e-9))
    rp = float(cfg["repeat_penalty"])
    add("repeat_penalty", "Pénalité de répétition multiplicative", rp, _flag("--repeat-penalty", _num(rp)),
        _side("absent", "non implémentée (équivaut à 1.0 = désactivée)"), by_construction(abs(rp - 1.0) < 1e-9))
    rln = int(cfg["repeat_last_n"])
    add("repeat_last_n", "Fenêtre des pénalités (tokens)", rln, _flag("--repeat-last-n", rln),
        _side("fixed", "64 derniers tokens codé en dur (c_shim.c)"), by_construction(rln == 64))
    for key, fl in (("presence_penalty", "--presence-penalty"), ("frequency_penalty", "--frequency-penalty")):
        val = float(cfg[key])
        add(key, key.replace("_", " "), val, _flag(fl, _num(val), detail="défaut CLI + champ de requête"),
            _side("request", "champ de requête"), "equal")
    add("sampler_rng", "Générateur aléatoire de l'échantillonneur", "graine fixe",
        _side("inherent", "llama_sampler_dist (std::mt19937)"),
        _side("inherent", "hachage xorshift de la graine (c_shim.c rs_llama_sample_fast)"),
        "inherent", note="à T>0 les tirages diffèrent par construction ; à T=0 (glouton) non concerné")
    add("sampler_chain", "Chaîne top-k → top-p → min-p → température", "mêmes paramètres",
        _side("inherent", "chaîne de samplers llama.cpp (common/sampling.cpp)"),
        _side("inherent", "pool fixe de 40 candidats, top-p puis min-p en une passe avant la température (c_shim.c)"),
        "inherent", note="équivalence numérique non prouvée à T>0")

    add("max_tokens", "Tokens générés au plus", int(cfg["max_tokens"]), _side("request", "champ de requête"),
        _side("request", "champ de requête"), "equal")
    add("cache_prompt", "Réutilisation du cache de prompts", bool(cfg["cache_prompt"]), _side("request", "champ de requête"),
        _side("request", "champ de requête"), "equal")
    add("stream", "Réponse en flux SSE (TTFT)", True, _side("request", "champ de requête"), _side("request", "champ de requête"), "equal")

    for opt, label, detail in (
        ("rs_mem_budget_mib", "Budget mémoire global (Rust seul)", "--mem-budget-mib non passé : défaut 60 % de la RAM (main.rs parse_cli)"),
        ("rs_cache_min_tokens", "Taille minimale d'une entrée du cache de prompts (Rust seul)", "--cache-min-tokens non passé : défaut 256 tokens"),
        ("rs_spec_reserve", "Capacité spéculative réservée par slot (Rust seul)", "--spec-reserve non passé : défaut 0"),
        ("rs_memory_tuning", "--mlock-hot, --repack, --direct-io, -ot (Rust seul)", "non passés : défauts (désactivés)"),
    ):
        add(opt, label, "défaut", _side("absent", "aucune option équivalente"), _side("default", detail), "engine_specific")
    for opt, label, cpp_detail, rust_detail, parity in (
        ("cpp_checkpoint_min_step", "Écart minimal entre checkpoints de contexte", "-cms non passé : défaut 8192 tokens",
         "CKPT_MIN_STEP = 64 codé en dur (engine.rs)", "inherent"),
        ("cpp_cache_idle_slots", "Sauvegarde des slots inactifs dans le cache", "--cache-idle-slots : défaut activé",
         "pas d'équivalent (cache de prompts propre au moteur Rust)", "inherent"),
        ("cpp_cache_reuse", "Réutilisation de blocs par décalage KV", "--cache-reuse non passé : défaut 0 (désactivé)",
         "absent (équivaut à désactivé)", "engine_specific"),
        ("cpp_warmup", "Passe d'échauffement au chargement", "--warmup : défaut activé (temps de chargement seulement)",
         "absent", "engine_specific"),
        ("cpp_context_shift", "Décalage de contexte", "--context-shift : défaut désactivé", "absent (équivaut à désactivé)",
         "engine_specific"),
        ("cpp_other_samplers", "Autres échantillonneurs C++", "typical_p=1, xtc=0, dry=0, top-nsigma=-1, mirostat=0 (défauts désactivés, non passés)",
         "non implémentés (équivaut à désactivés)", "equal_by_construction"),
    ):
        add(opt, label, "défaut", _side("default", cpp_detail), _side("absent", rust_detail), parity)
    return rows


def build_command(engine: str, rows: Sequence[Dict[str, Any]], binary: Any) -> List[str]:
    cmd = [str(binary)]
    for r in rows:
        cmd.extend(r[engine]["args"])
    return cmd


def blocking_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if r["blocking"]]


def unsupported_options(rows: Sequence[Dict[str, Any]], engines: Sequence[str] = ENGINE_KINDS) -> List[Dict[str, Any]]:
    """Toutes les options qu'au moins un moteur ne peut pas régler (codée en dur, absente, ignorée, inhérente)."""
    out = []
    for r in rows:
        for e in engines:
            if r[e]["status"] in UNSUPPORTED_STATUSES:
                out.append({"option": r["option"], "engine": e, "status": r[e]["status"], "value": r["value"],
                            "detail": r[e]["detail"], "parity": r["parity"], "blocking": r["blocking"], "note": r["note"]})
    return out


def check_spec_symmetry(spec_type: str, engines: Sequence[str], support: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, Any]:
    support = SPEC_SUPPORT if support is None else support
    name = "none" if spec_type in ("off", "none", "") else spec_type
    per: Dict[str, str] = {}
    ok = True
    for e in engines:
        s = support.get(e, {}).get(name)
        per[e] = s if s is not None else "ABSENT"
        if s is None or s.startswith("MAPPED"):
            ok = False
    return {"spec_type": name, "symmetric": ok, "per_engine": per}


def build_payload(cfg: Dict[str, Any], model_id: str, prompt: str, temperature: float,
                  max_tokens: Optional[int] = None, stream: bool = True) -> Dict[str, Any]:
    """Corps de requête IDENTIQUE pour les deux moteurs (chaque moteur ignore les champs qu'il ne gère pas)."""
    messages: List[Dict[str, str]] = []
    if cfg.get("system_prompt"):
        messages.append({"role": "system", "content": str(cfg["system_prompt"])})
    messages.append({"role": "user", "content": prompt})
    return {
        "model": model_id,
        "messages": messages,
        "stream": bool(stream),
        "stream_options": {"include_usage": True},
        "max_tokens": int(cfg["max_tokens"] if max_tokens is None else max_tokens),
        "temperature": float(temperature),
        "seed": int(cfg["seed"]),
        "top_k": int(cfg["top_k"]),
        "top_p": float(cfg["top_p"]),
        "min_p": float(cfg["min_p"]),
        "repeat_penalty": float(cfg["repeat_penalty"]),
        "repeat_last_n": int(cfg["repeat_last_n"]),
        "presence_penalty": float(cfg["presence_penalty"]),
        "frequency_penalty": float(cfg["frequency_penalty"]),
        "cache_prompt": bool(cfg["cache_prompt"]),
    }


# ------------------------------------------------------------------------------------------------
# Vérifications statiques : sources et binaires (lecture seule, rien n'est exécuté)
# ------------------------------------------------------------------------------------------------
def scan_cpp_arg_source(path: Path) -> Dict[str, Dict[str, bool]]:
    """Options déclarées dans common/arg.cpp : {flag: {removed, server}}."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    flags: Dict[str, Dict[str, bool]] = {}
    for chunk in text.split("add_opt(common_arg(")[1:]:
        nxt = chunk.find("add_opt(")
        body = chunk if nxt < 0 else chunk[:nxt]
        head = body[:700]
        groups = re.findall(r'\{((?:\s*"-[^"]*"\s*,?)+)\}', head)
        names: List[str] = []
        for g in groups[:2]:
            names += re.findall(r'"(-[^"]+)"', g)
        removed = "arg_removed(" in body
        server = True
        ex = re.search(r"set_examples\(\{([^}]*)\}\)", body)
        if ex:
            server = "LLAMA_EXAMPLE_SERVER" in ex.group(1) or "LLAMA_EXAMPLE_COMMON" in ex.group(1)
        exc = re.search(r"set_excludes\(\{([^}]*)\}\)", body)
        if exc and "LLAMA_EXAMPLE_SERVER" in exc.group(1):
            server = False
        for n in names:
            flags[n] = {"removed": removed, "server": server}
    return flags


def scan_rust_cli_source(path: Path) -> Dict[str, Dict[str, bool]]:
    """Bras du `match` de parse_cli() (main.rs) : {flag: {effective}} ; effectif = modifie la configuration."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    start = text.find("fn parse_cli()")
    if start < 0:
        return {}
    end = text.find("fn main()", start)
    body = text[start:end if end > 0 else len(text)]
    flags: Dict[str, Dict[str, bool]] = {}
    for m in re.finditer(r'((?:"-[A-Za-z0-9-]+"\s*\|\s*)*"-[A-Za-z0-9-]+")\s*(?:if [^\n=]*)?\s*=>\s*\{', body):
        names = re.findall(r'"(-[A-Za-z0-9-]+)"', m.group(1))
        i = j = m.end()
        depth = 1
        while j < len(body) and depth:
            if body[j] == "{":
                depth += 1
            elif body[j] == "}":
                depth -= 1
            j += 1
        arm = body[i:j]
        effective = ("cfg." in arm) or ("budget_mib" in arm)
        for n in names:
            flags[n] = {"effective": effective}
    return flags


def _otool_rpath_libs(binary: Path) -> Dict[str, Optional[str]]:
    """Dépendances @rpath d'un binaire Mach-O → chemin réel (otool, lecture seule)."""
    out: Dict[str, Optional[str]] = {}
    try:
        deps = subprocess.run(["otool", "-L", str(binary)], capture_output=True, text=True, timeout=20).stdout
        loads = subprocess.run(["otool", "-l", str(binary)], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return out
    rpaths = []
    for m in re.finditer(r"cmd LC_RPATH\s+cmdsize \d+\s+path (\S+)", loads):
        rp = m.group(1).replace("@loader_path", str(binary.parent)).replace("@executable_path", str(binary.parent))
        rpaths.append(Path(rp))
    if not rpaths:
        rpaths.append(binary.parent)
    for line in deps.splitlines()[1:]:
        name = line.strip().split(" ")[0]
        if not name.startswith("@rpath/"):
            continue
        lib = name[len("@rpath/"):]
        found = None
        for rp in rpaths:
            cand = rp / lib
            if cand.exists():
                found = str(cand.resolve())
                break
        out[lib] = found
    return out


def static_flags_in_files(flags: Sequence[str], files: Sequence[Path]) -> Dict[str, bool]:
    blobs = []
    for f in files:
        try:
            blobs.append(Path(f).read_bytes())
        except OSError:
            continue
    return {fl: any((b"\x00" + fl.encode() + b"\x00") in blob for blob in blobs) for fl in flags}


def verify_flags(rows: Sequence[Dict[str, Any]], bins: Dict[str, Path], engines: Sequence[str],
                 cpp_source: Path = CPP_ARG_SOURCE, rust_source: Path = RUST_MAIN_SOURCE) -> Dict[str, Any]:
    """Chaque option passée existe-t-elle vraiment (sources + binaire C++), est-elle effective (Rust) ?"""
    res: Dict[str, Any] = {"ok": True, "problems": [], "warnings": [], "cpp": None, "rust": None}
    if "cpp" in engines:
        flags = sorted({f for r in rows for f in flag_tokens(r["cpp"]["args"])})
        src = scan_cpp_arg_source(cpp_source) if Path(cpp_source).exists() else {}
        if not src:
            res["warnings"].append(f"source C++ absente ({_rel(cpp_source)}) : noms d'options non vérifiés dans le source")
        libs = _otool_rpath_libs(Path(bins["cpp"])) if Path(bins["cpp"]).exists() else {}
        files = [Path(bins["cpp"])] + [Path(p) for p in libs.values() if p]
        in_bin = static_flags_in_files(flags, files)
        items = []
        for f in flags:
            s = src.get(f)
            item = {"flag": f, "in_source": bool(s) if src else None, "removed": bool(s and s["removed"]),
                    "server": bool(s and s["server"]) if src else None, "in_binary": in_bin.get(f)}
            items.append(item)
            if src and (not s or s["removed"] or not s["server"]):
                res["problems"].append(f"C++ : option {f} absente, retirée ou indisponible pour llama-server dans arg.cpp")
            if not in_bin.get(f):
                res["problems"].append(f"C++ : option {f} introuvable dans le binaire et ses bibliothèques (llama-server la refuserait)")
        res["cpp"] = {"flags": items, "n": len(items), "binary_files": [_rel(p) for p in files]}
    if "rust" in engines:
        flags = sorted({f for r in rows for f in flag_tokens(r["rust"]["args"])})
        src = scan_rust_cli_source(rust_source) if Path(rust_source).exists() else {}
        if not src:
            res["warnings"].append(f"source Rust absente ({_rel(rust_source)}) : options non vérifiées")
        items = []
        for f in flags:
            s = src.get(f)
            item = {"flag": f, "in_source": bool(s) if src else None, "effective": bool(s and s["effective"]) if src else None}
            items.append(item)
            if src and (not s or not s["effective"]):
                res["problems"].append(f"Rust : option {f} absente de parse_cli ou sans effet (serait ignorée en silence)")
        res["rust"] = {"flags": items, "n": len(items)}
    res["ok"] = not res["problems"]
    return res


def rust_source_freshness(binary: Path, sources: Sequence[Path] = RUST_SOURCES) -> Dict[str, Any]:
    out: Dict[str, Any] = {"binary_mtime": _mtime_iso(binary), "sources": {}, "stale": False}
    try:
        bm = Path(binary).stat().st_mtime
    except OSError:
        return {**out, "stale": None}
    for s in sources:
        try:
            sm = Path(s).stat().st_mtime
        except OSError:
            continue
        out["sources"][_rel(s)] = _mtime_iso(Path(s))
        if sm > bm + 1.0:
            out["stale"] = True
    return out


def binary_info(engine: str, path: Path) -> Dict[str, Any]:
    p = Path(path)
    info: Dict[str, Any] = {"engine": engine, "path": str(p), "exists": p.exists()}
    if not p.exists():
        return info
    st = p.stat()
    info.update({"size": st.st_size, "mtime": _mtime_iso(p), "sha256": sha256_file(p)})
    libs = _otool_rpath_libs(p)
    info["rpath_libs"] = {k: {"path": v, "sha256": sha256_file(Path(v)) if v else None} for k, v in sorted(libs.items())}
    if engine == "rust":
        info["source_freshness"] = rust_source_freshness(p)
        info["version_note"] = ("llama-server-rs n'a pas d'option --version (une option inconnue est ignorée et le serveur "
                                "démarrerait) : identité = sha256 ; version déclarée lue sur /health pendant le run")
    return info


def shared_core_libs(infos: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not all(e in infos for e in ENGINE_KINDS):
        return {}
    a = infos["cpp"].get("rpath_libs") or {}
    b = infos["rust"].get("rpath_libs") or {}
    common = sorted(set(a) & set(b))
    return {"common": common,
            "identical": all(a[k]["path"] == b[k]["path"] and a[k]["path"] is not None for k in common) if common else None,
            "only_cpp": sorted(set(a) - set(b)), "only_rust": sorted(set(b) - set(a))}


# ------------------------------------------------------------------------------------------------
# Prompts et modèle
# ------------------------------------------------------------------------------------------------
def load_prompts(suite: Optional[str], prompts_file: Optional[str], limit: Optional[int], suite_seed: int = 42,
                 allow_holdout: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if bool(suite) == bool(prompts_file):
        raise UsageError("indiquer exactement une source de prompts : --suite ou --prompts-file")
    prompts: List[Dict[str, Any]] = []
    if prompts_file:
        p = _abs(prompts_file)
        raw = p.read_text(encoding="utf-8")
        if p.suffix == ".jsonl":
            for i, line in enumerate(l for l in raw.splitlines() if l.strip()):
                o = json.loads(line)
                text = o.get("instruction") or o.get("prompt") or o.get("text")
                prompts.append({"id": str(o.get("id", f"file:{i}")), "text": str(text)})
        elif p.suffix == ".json":
            data = json.loads(raw)
            for i, o in enumerate(data):
                if isinstance(o, str):
                    prompts.append({"id": f"file:{i}", "text": o})
                else:
                    prompts.append({"id": str(o.get("id", f"file:{i}")),
                                    "text": str(o.get("instruction") or o.get("prompt") or o.get("text"))})
        else:
            for i, line in enumerate(l for l in raw.splitlines() if l.strip() and not l.startswith("#")):
                prompts.append({"id": f"file:{i}", "text": line.strip()})
        source = {"kind": "file", "path": _rel(p), "label": f"fichier {p.name}"}
    else:
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
        import moa_lab as lab  # noqa: E402 — bibliothèque du harnais (même dossier)
        if lab.is_holdout_suite(suite) and not allow_holdout:
            raise UsageError(f"suite holdout « {suite} » refusée (règle G3 : itérer sur dev*) ; --allow-holdout pour forcer")
        for it in lab.load_suite(suite, seed=suite_seed):
            prompts.append({"id": it["id"], "text": it["instruction"], "category": it.get("category"), "dataset": it.get("dataset")})
        source = {"kind": "suite", "suite": suite, "suite_seed": suite_seed, "label": f"suite {suite}"}
    if not prompts:
        raise UsageError("aucun prompt chargé")
    if limit:
        prompts = prompts[: int(limit)]
        source["label"] += f" (limite {int(limit)})"
    source["limit"] = limit
    for pr in prompts:
        pr["sha256"] = sha256_text(pr["text"])
        pr["chars"] = len(pr["text"])
    return prompts, source


def _load_manager() -> Any:
    """Charge llama_server_manager.py par son chemin (sans exécuter le __init__ lourd du paquet local_llm_adk)."""
    spec = importlib.util.spec_from_file_location("_engine_ab_llama_server_manager", MANAGER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(str(MANAGER_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def locate_gguf(model_id: str, models_dir: Path) -> Optional[Path]:
    direct = Path(models_dir) / f"{model_id}.gguf"
    if direct.exists():
        return direct
    m = re.match(r"^([^/]+)/([^:]+):(.+)$", model_id)
    if not m:
        return None
    org, repo, quant = m.groups()
    base = HF_HUB / f"models--{org}--{repo}"
    snaps: List[Path] = []
    ref = base / "refs" / "main"
    if ref.exists():
        snaps.append(base / "snapshots" / ref.read_text(encoding="utf-8").strip())
    if (base / "snapshots").is_dir():
        snaps += sorted((base / "snapshots").iterdir())
    for s in snaps:
        if not s.is_dir():
            continue
        cands = sorted(c for c in s.glob("*.gguf") if quant.lower() in c.name.lower() and "mmproj" not in c.name.lower())
        if cands:
            return cands[0]
    return None


def resolve_model_info(model: str, models_dir: Path) -> Dict[str, Any]:
    try:
        res = dict(_load_manager().resolve_model(model))
    except Exception as e:  # noqa: BLE001
        res = {"requested": model, "gguf_id": model, "status": "unresolved", "gguf_present": False, "error": repr(e)}
    res["request_model_id"] = res.get("gguf_id") or model
    path = locate_gguf(res["request_model_id"], models_dir)
    res["gguf_path"] = str(path) if path else None
    if path:
        real = Path(os.path.realpath(path))
        res["gguf_realpath"] = str(real)
        try:
            res["gguf_size"] = real.stat().st_size
        except OSError:
            res["gguf_size"] = None
    return res


# ------------------------------------------------------------------------------------------------
# Ordonnancement ABBA et estimation de durée
# ------------------------------------------------------------------------------------------------
def abba_schedule(reps: int, temperatures: Sequence[float], engines: Sequence[str]) -> List[Dict[str, Any]]:
    """Cellules dans l'ordre d'exécution : la paire (A,B) s'inverse à chaque bloc (r + i_T) → A B B A A B B A…"""
    if len(engines) != 2:
        raise UsageError("il faut exactement deux moteurs")
    cells: List[Dict[str, Any]] = []
    for r in range(int(reps)):
        for ti, t in enumerate(temperatures):
            order = list(engines) if (r + ti) % 2 == 0 else list(reversed(engines))
            for pos, e in enumerate(order):
                cells.append({"cell_index": len(cells), "rep": r, "temp_index": ti, "temperature": float(t),
                              "engine": e, "position": pos})
    return cells


def estimate_duration(n_cells: int, n_prompts: int, max_tokens: int, eta_tps: float = 45.0, gen_fraction: float = 0.8,
                      startup_s: float = 15.0, warmup_s: float = 3.0, snapshot_s: float = 8.0, post_s: float = 3.0,
                      stop_s: float = 5.0, cooldown_s: float = 10.0, prefill_s: float = 0.5, prime_s: float = 10.0) -> Dict[str, Any]:
    per_prompt = prefill_s + gen_fraction * max_tokens / max(1e-6, eta_tps)
    per_cell = startup_s + warmup_s + n_prompts * per_prompt + snapshot_s + post_s + stop_s + cooldown_s
    total = prime_s + n_cells * per_cell
    return {"per_prompt_s": round(per_prompt, 1), "per_cell_s": round(per_cell, 1), "total_s": round(total),
            "range_s": [round(total * 0.75), round(total * 1.35)],
            "assumptions": {"decode_tps": eta_tps, "generated_fraction_of_max_tokens": gen_fraction, "startup_s": startup_s,
                            "warmup_s": warmup_s, "snapshot_s": snapshot_s, "post_s": post_s, "stop_s": stop_s,
                            "cooldown_s": cooldown_s, "prefill_s": prefill_s, "page_cache_priming_s": prime_s}}


# ------------------------------------------------------------------------------------------------
# Sonde système macOS (lecture seule ; aucune action sur des processus qui ne sont pas les nôtres)
# ------------------------------------------------------------------------------------------------
_RU_V4_FIELDS = [
    "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
    "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
    "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
    "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten", "ri_cpu_time_qos_default",
    "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background", "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
    "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive", "ri_billed_system_time",
    "ri_serviced_system_time", "ri_logical_writes", "ri_lifetime_max_phys_footprint", "ri_instructions", "ri_cycles",
    "ri_billed_energy", "ri_serviced_energy", "ri_interval_max_phys_footprint", "ri_runnable_time",
]


class _RUsageV4(ctypes.Structure):
    # Disposition RUSAGE_INFO_V4 (sys/resource.h) + marge : le noyau n'écrit que sizeof(rusage_info_v4).
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in _RU_V4_FIELDS] + [("_pad", ctypes.c_uint64 * 64)]


class _MachTimebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_SIZE_RE = re.compile(r"^([\d.]+)([KMGT]?)B?$")


def parse_size(token: str) -> Optional[float]:
    m = _SIZE_RE.match(token.strip())
    if not m:
        return None
    mult = {"": 1.0, "K": 1024.0, "M": MIB, "G": GIB, "T": GIB * 1024.0}[m.group(2)]
    return float(m.group(1)) * mult


def parse_vmmap_summary(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m = re.search(r"^Physical footprint:\s+(\S+)", text, re.M)
    if m:
        out["phys_footprint_bytes"] = parse_size(m.group(1))
    m = re.search(r"^Physical footprint \(peak\):\s+(\S+)", text, re.M)
    if m:
        out["phys_footprint_peak_bytes"] = parse_size(m.group(1))
    m = re.search(r"^TOTAL\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", text, re.M)
    if m:
        out["virtual_bytes"], out["resident_bytes"], out["dirty_bytes"], out["swapped_bytes"] = (parse_size(x) for x in m.groups())
    m = re.search(r"^mapped file\s+(\S+)\s+(\S+)\s+(\S+)", text, re.M)
    if m:
        out["mapped_file_virtual_bytes"], out["mapped_file_resident_bytes"], out["mapped_file_dirty_bytes"] = (parse_size(x) for x in m.groups())
    return out


def parse_footprint_json(d: Dict[str, Any]) -> Dict[str, Any]:
    summ = d.get("summary") or {}
    tot = summ.get("total") or {}
    mapped = {"dirty": 0.0, "clean": 0.0}
    for cat, vals in summ.items():
        if cat.startswith("mapped file") and isinstance(vals, dict):
            mapped["dirty"] += float(vals.get("dirty", 0) or 0)
            mapped["clean"] += float(vals.get("clean", 0) or 0)
    dirty, clean = float(tot.get("dirty", 0) or 0), float(tot.get("clean", 0) or 0)
    recl, swapped, wired = float(tot.get("reclaimable", 0) or 0), float(tot.get("swapped", 0) or 0), float(tot.get("wired", 0) or 0)
    procs = []
    for p in d.get("processes") or []:
        aux = p.get("auxiliary") or {}
        procs.append({"pid": p.get("pid"), "name": p.get("name"), "footprint": p.get("footprint"),
                      "phys_footprint": aux.get("phys_footprint"), "phys_footprint_peak": aux.get("phys_footprint_peak")})
    return {"dirty_bytes": dirty, "clean_bytes": clean, "reclaimable_bytes": recl, "swapped_bytes": swapped, "wired_bytes": wired,
            "resident_total_bytes": max(0.0, dirty - swapped) + clean + recl,
            "mapped_file_bytes": mapped["dirty"] + mapped["clean"], "total_footprint_bytes": d.get("total footprint"),
            "processes": procs}


def parse_ioreg_gpu_stats(text: str) -> Dict[str, Optional[float]]:
    def grab(key: str) -> Optional[float]:
        m = re.search(r'"' + re.escape(key) + r'"=(\d+)', text)
        return float(m.group(1)) if m else None
    return {"in_use_bytes": grab("In use system memory"), "alloc_bytes": grab("Alloc system memory"),
            "device_utilization_pct": grab("Device Utilization %")}


def parse_ioreg_gpu_time(text: str, pids: Sequence[int]) -> Dict[int, float]:
    out = {int(p): 0.0 for p in pids}
    for block in text.split("+-o AGXDeviceUserClient"):
        m = re.search(r'"IOUserClientCreator" = "pid (\d+),', block)
        if not m:
            continue
        pid = int(m.group(1))
        if pid in out:
            out[pid] += sum(float(x) for x in re.findall(r'"accumulatedGPUTime"=(\d+)', block))
    return out


class MacSystemProbe:
    """Mesures système (macOS). Toutes les méthodes sont tolérantes aux erreurs (None/{} si indisponible)."""

    def __init__(self) -> None:
        self._lib: Any = None
        self.tick_ns = 1.0
        if sys.platform == "darwin":
            try:
                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
                lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RUsageV4)]
                lib.proc_pid_rusage.restype = ctypes.c_int
                tb = _MachTimebase()
                lib.mach_timebase_info(ctypes.byref(tb))
                self.tick_ns = (tb.numer / tb.denom) if tb.denom else 1.0
                self._lib = lib
            except Exception:  # noqa: BLE001
                self._lib = None

    @staticmethod
    def _run(cmd: Sequence[str], timeout: float = 30.0) -> Tuple[int, str, str]:
        try:
            p = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
            return p.returncode, p.stdout, p.stderr
        except Exception as e:  # noqa: BLE001
            return -1, "", repr(e)

    def list_processes(self) -> List[Dict[str, Any]]:
        rc, out, _ = self._run(["ps", "-axo", "pid=,ppid=,comm="], 15)
        procs = []
        for line in out.splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
                continue
            procs.append({"pid": int(parts[0]), "ppid": int(parts[1]), "comm": parts[2], "name": os.path.basename(parts[2])})
        return procs

    def process_tree(self, root: int) -> List[int]:
        procs = self.list_processes()
        alive = {p["pid"] for p in procs}
        children: Dict[int, List[int]] = {}
        for p in procs:
            children.setdefault(p["ppid"], []).append(p["pid"])
        out, stack = [], [int(root)]
        while stack:
            pid = stack.pop()
            if pid in alive and pid not in out:
                out.append(pid)
                stack.extend(children.get(pid, []))
        return out

    def foreign_engine_processes(self, exclude: Iterable[int] = ()) -> List[Dict[str, Any]]:
        ex = set(int(p) for p in exclude)
        return [{"pid": p["pid"], "name": p["name"], "comm": p["comm"]} for p in self.list_processes()
                if p["name"] in ENGINE_PROCESS_NAMES and p["pid"] not in ex]

    def pid_alive(self, pid: int) -> bool:
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def rusage(self, pid: int) -> Optional[Dict[str, float]]:
        if self._lib is None:
            return None
        info = _RUsageV4()
        if self._lib.proc_pid_rusage(int(pid), 4, ctypes.byref(info)) != 0:
            return None
        tk = self.tick_ns
        return {"resident_bytes": float(info.ri_resident_size), "phys_footprint_bytes": float(info.ri_phys_footprint),
                "lifetime_max_phys_footprint_bytes": float(info.ri_lifetime_max_phys_footprint),
                "wired_bytes": float(info.ri_wired_size), "user_ns": info.ri_user_time * tk, "system_ns": info.ri_system_time * tk,
                "child_user_ns": info.ri_child_user_time * tk, "child_system_ns": info.ri_child_system_time * tk,
                "instructions": float(info.ri_instructions), "cycles": float(info.ri_cycles), "pageins": float(info.ri_pageins)}

    def footprint(self, root_pid: int) -> Optional[Dict[str, Any]]:
        fd, tmp = tempfile.mkstemp(suffix=".json", prefix="engine_ab_fp_")
        os.close(fd)
        try:
            rc, _, err = self._run(["footprint", "-t", "-f", "bytes", "-j", tmp, "-p", str(int(root_pid))], 120)
            if rc != 0:
                return {"error": err.strip()[:300] or f"rc={rc}"}
            with open(tmp, encoding="utf-8") as f:
                return parse_footprint_json(json.load(f))
        except Exception as e:  # noqa: BLE001
            return {"error": repr(e)}
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def vmmap_summary(self, pid: int) -> Optional[Dict[str, Any]]:
        rc, out, err = self._run(["vmmap", "-summary", str(int(pid))], 120)
        if rc != 0 and not out:
            return {"error": err.strip()[:300] or f"rc={rc}"}
        return parse_vmmap_summary(out)

    def gpu_stats(self) -> Optional[Dict[str, Optional[float]]]:
        rc, out, _ = self._run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], 15)
        return parse_ioreg_gpu_stats(out) if rc == 0 else None

    def gpu_time_by_pid(self, pids: Sequence[int]) -> Dict[int, float]:
        rc, out, _ = self._run(["ioreg", "-r", "-c", "AGXDeviceUserClient", "-d", "1", "-w", "0"], 15)
        return parse_ioreg_gpu_time(out, pids) if rc == 0 else {}

    def open_model_files(self, pids: Sequence[int]) -> List[Dict[str, Any]]:
        if not pids:
            return []
        rc, out, _ = self._run(["lsof", "-n", "-P", "-F", "n", "-p", ",".join(str(int(p)) for p in pids)], 30)
        seen: Dict[str, Dict[str, Any]] = {}
        for line in out.splitlines():
            if not line.startswith("n"):
                continue
            name = line[1:]
            if name.endswith(".gguf") or ("/huggingface/hub/" in name and "/blobs/" in name):
                real = os.path.realpath(name)
                if real not in seen:
                    try:
                        size = os.path.getsize(real)
                    except OSError:
                        size = None
                    seen[real] = {"path": name, "realpath": real, "size": size}
        return list(seen.values())

    def port_free(self, host: str, port: int) -> bool:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, int(port)))
            return True
        except OSError:
            return False
        finally:
            s.close()

    def disk_free_gb(self) -> Optional[float]:
        try:
            return round(shutil.disk_usage("/").free / GIB, 1)
        except OSError:
            return None

    def swap_used_mib(self) -> Optional[float]:
        rc, out, _ = self._run(["sysctl", "-n", "vm.swapusage"], 10)
        m = re.search(r"used = ([\d.]+)M", out)
        return float(m.group(1)) if m else None

    def thermal(self) -> str:
        rc, out, _ = self._run(["pmset", "-g", "therm"], 10)
        return " | ".join(l.strip() for l in out.splitlines() if l.strip())[:400]

    def host_info(self) -> Dict[str, Any]:
        def sysctl(key: str) -> str:
            return self._run(["sysctl", "-n", key], 10)[1].strip()
        return {"platform": sys.platform, "cpu": sysctl("machdep.cpu.brand_string"), "mem_bytes": _int(sysctl("hw.memsize")),
                "p_cores": _int(sysctl("hw.perflevel0.physicalcpu")), "e_cores": _int(sysctl("hw.perflevel1.physicalcpu")),
                "os": self._run(["sw_vers", "-productVersion"], 10)[1].strip(), "python": sys.version.split()[0]}

    def git_info(self) -> Dict[str, Any]:
        rc, sha, _ = self._run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], 10)
        rc2, st, _ = self._run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], 30)
        return {"sha": sha.strip() or None, "dirty_entries": len([l for l in st.splitlines() if l.strip()]) if rc2 == 0 else None}

    def other_heavy_processes(self) -> List[str]:
        rc, out, _ = self._run(["pgrep", "-fl", r"run_.*\.py|benchmark.*\.py|moa_bench\.py|ollama"], 10)
        me = str(os.getpid())
        return [l for l in out.splitlines() if l.strip() and "pgrep" not in l and not l.startswith(me + " ")]

    def boost_qos(self, pids: Sequence[int]) -> Dict[str, Any]:
        res = {}
        for pid in pids:
            rc, _, err = self._run(["/usr/sbin/taskpolicy", "-B", "-t", "0", "-l", "0", "-p", str(int(pid))], 10)
            res[str(pid)] = rc
        return {"applied": res, "ok": all(v == 0 for v in res.values()) if res else False}

    def run_version(self, cmd: Sequence[str], env: Dict[str, str]) -> str:
        try:
            p = subprocess.run(list(cmd), capture_output=True, text=True, timeout=30, env=env, stdin=subprocess.DEVNULL)
            return (p.stdout + p.stderr).strip()[:1000]
        except Exception as e:  # noqa: BLE001
            return f"erreur : {e!r}"

    def prime_page_cache(self, path: Optional[str]) -> Dict[str, Any]:
        if not path:
            return {"skipped": "chemin GGUF inconnu"}
        t0 = time.perf_counter()
        n = 0
        try:
            with open(path, "rb", buffering=0) as f:
                while True:
                    b = f.read(64 << 20)
                    if not b:
                        break
                    n += len(b)
        except OSError as e:
            return {"error": repr(e)}
        return {"bytes": n, "seconds": round(time.perf_counter() - t0, 2)}

    def start_caffeinate(self) -> Optional[subprocess.Popen]:
        try:
            return subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:  # noqa: BLE001
            return None


class TreeSampler:
    """Échantillonne RSS / phys_footprint du processus serveur et de ses descendants (fil d'arrière-plan)."""

    def __init__(self, probe: Any, root_pid: int, interval_s: float = 0.5, now: Callable[[], float] = time.perf_counter) -> None:
        self.probe, self.root, self.interval, self.now = probe, int(root_pid), float(interval_s), now
        self.series: List[List[float]] = []
        self.lifetime_peak_bytes = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pids: List[int] = [self.root]
        self._t0 = now()

    def _sample(self) -> None:
        rss = fp = peak = 0.0
        n = 0
        for pid in self._pids:
            ru = self.probe.rusage(pid)
            if ru:
                rss += ru["resident_bytes"]
                fp += ru["phys_footprint_bytes"]
                peak += ru["lifetime_max_phys_footprint_bytes"]
                n += 1
        if n:
            self.series.append([round(self.now() - self._t0, 2), round(rss / MIB, 1), round(fp / MIB, 1)])
            self.lifetime_peak_bytes = max(self.lifetime_peak_bytes, peak)

    def _loop(self) -> None:
        k = 0
        while not self._stop.wait(self.interval):
            k += 1
            if k % 10 == 0:
                self._pids = self.probe.process_tree(self.root) or self._pids
            self._sample()

    def start(self) -> None:
        self._pids = self.probe.process_tree(self.root) or [self.root]
        self._sample()
        self._thread = threading.Thread(target=self._loop, name="engine_ab_sampler", daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._sample()
        rss = [s[1] for s in self.series]
        fp = [s[2] for s in self.series]
        return {"n_samples": len(self.series), "interval_s": self.interval,
                "rss_max_mib": max(rss) if rss else None, "rss_mean_mib": round(sum(rss) / len(rss), 1) if rss else None,
                "phys_footprint_max_mib": max(fp) if fp else None,
                "phys_footprint_lifetime_peak_mib": round(self.lifetime_peak_bytes / MIB, 1) if self.lifetime_peak_bytes else None,
                "series": self.series}


# ------------------------------------------------------------------------------------------------
# Lancement des serveurs et client HTTP (abstractions injectables pour les tests)
# ------------------------------------------------------------------------------------------------
class ServerHandle:
    def __init__(self, popen: subprocess.Popen, log_file: Any, log_path: Path) -> None:
        self.popen, self.log_file, self.log_path = popen, log_file, log_path

    @property
    def pid(self) -> int:
        return self.popen.pid

    def alive(self) -> bool:
        return self.popen.poll() is None

    def returncode(self) -> Optional[int]:
        return self.popen.poll()

    def stop(self, timeout_s: float = 30.0) -> Dict[str, Any]:
        """Arrête NOTRE groupe de processus (routeur + enfants) : SIGTERM, puis SIGKILL après délai."""
        info: Dict[str, Any] = {"signal": None, "killed": False}
        if self.popen.poll() is None:
            try:
                os.killpg(self.popen.pid, signal.SIGTERM)
                info["signal"] = "SIGTERM (groupe)"
            except Exception:  # noqa: BLE001
                self.popen.terminate()
                info["signal"] = "SIGTERM"
            try:
                self.popen.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.popen.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    self.popen.kill()
                info["killed"] = True
                try:
                    self.popen.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
        info["returncode"] = self.popen.poll()
        try:
            self.log_file.close()
        except Exception:  # noqa: BLE001
            pass
        return info


class SubprocessLauncher:
    def start(self, cmd: Sequence[str], env: Dict[str, str], log_path: Path, cwd: Path) -> ServerHandle:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        f = open(log_path, "ab")
        p = subprocess.Popen(list(cmd), cwd=str(cwd), env=env, stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        return ServerHandle(p, f, Path(log_path))


class HttpClient:
    """Client HTTP minimal (stdlib) : JSON et flux SSE de /v1/chat/completions avec horodatage."""

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, int(port)

    def _decode(self, body: bytes) -> Any:
        txt = body.decode("utf-8", errors="replace")
        try:
            return json.loads(txt)
        except ValueError:
            return txt[:2000]

    def get_json(self, path: str, timeout: float = 5.0) -> Tuple[int, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("GET", path)
            r = conn.getresponse()
            return r.status, self._decode(r.read())
        except Exception as e:  # noqa: BLE001
            return 0, {"error": repr(e)}
        finally:
            conn.close()

    def post_json(self, path: str, payload: Dict[str, Any], timeout: float = 60.0) -> Tuple[int, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, self._decode(r.read())
        except Exception as e:  # noqa: BLE001
            return 0, {"error": repr(e)}
        finally:
            conn.close()

    def stream_chat(self, payload: Dict[str, Any], timeout: float = 900.0) -> Dict[str, Any]:
        res: Dict[str, Any] = {"ok": False, "status": None, "error": None, "first_byte_s": None, "ttft_s": None,
                               "last_token_s": None, "wall_s": None, "text": "", "reasoning_chars": 0, "n_chunks": 0,
                               "finish_reason": None, "timings": {}, "usage": {}, "rust_engine": None}
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        body = json.dumps(payload).encode("utf-8")
        t0 = time.perf_counter()
        parts: List[str] = []
        try:
            conn.request("POST", "/v1/chat/completions", body=body,
                         headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
            resp = conn.getresponse()
            res["status"] = resp.status
            res["first_byte_s"] = time.perf_counter() - t0
            if resp.status != 200:
                res["error"] = f"HTTP {resp.status}: {resp.read()[:500].decode('utf-8', errors='replace')}"
                return res
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("error"):
                    res["error"] = str(obj["error"])[:500]
                    break
                choices = obj.get("choices") or []
                c0 = choices[0] if choices else {}
                delta = c0.get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    tnow = time.perf_counter() - t0
                    if res["ttft_s"] is None:
                        res["ttft_s"] = tnow
                    res["last_token_s"] = tnow
                    parts.append(piece)
                    res["n_chunks"] += 1
                rc = delta.get("reasoning_content") or ""
                if rc:
                    res["reasoning_chars"] += len(rc)
                if c0.get("finish_reason"):
                    res["finish_reason"] = c0["finish_reason"]
                if obj.get("timings"):
                    res["timings"] = obj["timings"]
                if obj.get("usage"):
                    res["usage"] = obj["usage"]
                if obj.get("rust_engine"):
                    res["rust_engine"] = obj["rust_engine"]
        except Exception as e:  # noqa: BLE001
            res["error"] = repr(e)
        finally:
            res["wall_s"] = time.perf_counter() - t0
            res["text"] = "".join(parts)
            conn.close()
        res["ok"] = res["error"] is None and res["status"] == 200
        return res


def normalize_sample(res: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    t = res.get("timings") or {}
    reng = res.get("rust_engine") if isinstance(res.get("rust_engine"), dict) else {}
    spec = reng.get("spec") if isinstance(reng.get("spec"), dict) else None
    usage = res.get("usage") or {}
    pred_n, pred_ms = _int(t.get("predicted_n")), _float(t.get("predicted_ms"))
    prompt_n, prompt_ms, cache_n = _int(t.get("prompt_n")), _float(t.get("prompt_ms")), _int(t.get("cache_n"))
    completion = pred_n if pred_n is not None else _int(usage.get("completion_tokens"))
    prompt_total = ((cache_n or 0) + prompt_n) if prompt_n is not None else _int(usage.get("prompt_tokens"))
    dec_srv = _float(t.get("predicted_per_second"))
    if dec_srv is None and completion and pred_ms:
        dec_srv = completion / (pred_ms / 1000.0)
    pre_srv = _float(t.get("prompt_per_second"))
    if pre_srv is None and prompt_n and prompt_ms:
        pre_srv = prompt_n / (prompt_ms / 1000.0)
    ttft, last = _float(res.get("ttft_s")), _float(res.get("last_token_s"))
    dec_cli = (completion - 1) / (last - ttft) if (completion and completion > 1 and ttft is not None and last and last > ttft) else None
    drafted = _int(spec.get("drafted")) if spec else _int(t.get("draft_n"))
    accepted = _int(spec.get("accepted")) if spec else _int(t.get("draft_n_accepted"))
    ok = bool(res.get("ok")) and res.get("status") == 200 and (bool(res.get("text")) or bool(completion))
    return {**meta, "ok": ok, "error": res.get("error"), "http_status": res.get("status"),
            "wall_s": _float(res.get("wall_s")), "ttft_s": ttft, "first_byte_s": _float(res.get("first_byte_s")),
            "completion_tokens": completion, "prompt_tokens": prompt_total, "prompt_n_eval": prompt_n, "cache_n": cache_n,
            "prompt_ms": prompt_ms, "predicted_ms": pred_ms, "decode_tps_server": dec_srv, "prompt_tps_server": pre_srv,
            "decode_tps_client": dec_cli, "spec_drafted": drafted, "spec_accepted": accepted,
            "spec_steps": _int(spec.get("steps")) if spec else None, "finish_reason": res.get("finish_reason"),
            "reasoning_chars": int(res.get("reasoning_chars") or 0), "n_chunks": int(res.get("n_chunks") or 0),
            "text": res.get("text") or "", "gen_token_ids": None}


# ------------------------------------------------------------------------------------------------
# Lecture des journaux serveur : configuration EFFECTIVE observée
# ------------------------------------------------------------------------------------------------
_CPP_LOG_PATTERNS = {
    "n_ctx": r"n_ctx\s*=\s*(\d+)", "n_batch": r"n_batch\s*=\s*(\d+)", "n_ubatch": r"n_ubatch\s*=\s*(\d+)",
    "flash_attn": r"flash_attn\s*=\s*(\w+)", "kv_unified": r"kv_unified\s*=\s*(\w+)", "n_seq_max": r"n_seq_max\s*=\s*(\d+)",
    "type_k": r"K \((\w+)\)", "type_v": r"V \((\w+)\)",
}
_RUST_LOG_PATTERNS = {
    "n_ctx": r"n_ctx=(\d+)", "seq_slots": r"seq_slots=(\d+)", "cache_ram_mib": r"cache_ram=(\d+) MiB",
    "ctx_checkpoints": r"ctx_checkpoints=(\d+)", "swa_full": r"swa_full=(\w+)", "models_max": r"models_max=(\d+)",
    "spec": r"spec=([\w-]+)", "mmap": r"mmap=(\w+)", "banner_version": r"llamaserver\.rust\] (v\d+) listening",
}


def parse_server_log(text: str, engine: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    pats = _CPP_LOG_PATTERNS if engine == "cpp" else _RUST_LOG_PATTERNS
    obs: Dict[str, Any] = {}
    for k, pat in pats.items():
        m = re.search(pat, text)
        if m:
            obs[k] = m.group(1)
    if engine == "cpp":
        if "full-size SWA cache" in text:
            obs["swa_full"] = "true"
        args_line = re.search(r"spawning server instance with args:(.*?)(?:\n\S|\Z)", text, re.S)
        if args_line:
            obs["router_child_args"] = " ".join(args_line.group(1).split())[:2000]
        expected = {"n_ctx": str(cfg["ctx_size"]), "n_batch": str(cfg["batch_size"]), "n_ubatch": str(cfg["ubatch_size"]),
                    "kv_unified": "true" if cfg["kv_unified"] else "false", "type_k": cfg["cache_type_k"],
                    "type_v": cfg["cache_type_v"]}
        if cfg["swa_full"]:
            expected["swa_full"] = "true"
    else:
        spec = "none" if cfg["spec_type"] == "off" else cfg["spec_type"]
        expected = {"n_ctx": str(cfg["ctx_size"]), "seq_slots": str(cfg["parallel"]), "cache_ram_mib": str(cfg["cache_ram_mib"]),
                    "ctx_checkpoints": str(cfg["ctx_checkpoints"]), "swa_full": "true" if cfg["swa_full"] else "false",
                    "models_max": str(cfg["models_max"]), "spec": spec, "mmap": "true" if cfg["mmap"] else "false"}
    checks = []
    for k, exp in expected.items():
        got = obs.get(k)
        checks.append({"key": k, "expected": exp, "observed": got, "ok": None if got is None else str(got).lower() == str(exp).lower()})
    return {"observed": obs, "checks": checks, "mismatches": [c for c in checks if c["ok"] is False]}


# ------------------------------------------------------------------------------------------------
# Statistiques
# ------------------------------------------------------------------------------------------------
def quantile(xs: Sequence[float], q: float) -> Optional[float]:
    s = sorted(xs)
    if not s:
        return None
    k = (len(s) - 1) * q
    lo = int(math.floor(k))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def median(xs: Sequence[float]) -> Optional[float]:
    return quantile(xs, 0.5)


def hierarchical_bootstrap(clusters: Dict[Any, List[float]], n_boot: int, seed: int) -> List[float]:
    """Distribution bootstrap de la moyenne générale : tirage des grappes (prompts), puis des valeurs (répétitions)."""
    rng = random.Random(seed)
    keys = sorted(clusters, key=str)
    k = len(keys)
    out: List[float] = []
    for _ in range(int(n_boot)):
        tot, cnt = 0.0, 0
        for _ in range(k):
            vals = clusters[keys[rng.randrange(k)]]
            m = len(vals)
            for _ in range(m):
                tot += vals[rng.randrange(m)]
            cnt += m
        out.append(tot / cnt if cnt else 0.0)
    return out


def _grand_mean(clusters: Dict[Any, List[float]]) -> Optional[float]:
    vals = [v for vs in clusters.values() for v in vs]
    return sum(vals) / len(vals) if vals else None


def _boot_p(boot: Sequence[float]) -> float:
    n = len(boot)
    le = sum(1 for b in boot if b <= 0)
    ge = sum(1 for b in boot if b >= 0)
    return min(1.0, 2.0 * (min(le, ge) + 1) / (n + 1))


def paired_stats(pairs: Sequence[Tuple[Any, float, float]], scale: str, n_boot: int, seed: int) -> Dict[str, Any]:
    """pairs = [(grappe, valeur_A, valeur_B)] ; différences B − A et log(B/A) ; IC95 % bootstrap hiérarchique."""
    vals_a = [a for _, a, _ in pairs]
    vals_b = [b for _, _, b in pairs]
    cl_d: Dict[Any, List[float]] = {}
    cl_l: Dict[Any, List[float]] = {}
    for c, a, b in pairs:
        cl_d.setdefault(c, []).append(b - a)
        if a > 0 and b > 0:
            cl_l.setdefault(c, []).append(math.log(b / a))
    out: Dict[str, Any] = {"n_pairs": len(pairs), "n_clusters": len(cl_d), "median_a": median(vals_a), "median_b": median(vals_b),
                           "q25_a": quantile(vals_a, 0.25), "q75_a": quantile(vals_a, 0.75),
                           "q25_b": quantile(vals_b, 0.25), "q75_b": quantile(vals_b, 0.75),
                           "mean_diff": None, "diff_ci": None, "rel": None, "rel_ci": None, "p_boot": None,
                           "ci_excludes_zero": False, "verdict": VERDICT_INSUFFICIENT, "tested_on": None}
    if len(pairs) < 2 or len(cl_d) < 2:
        return out
    boot_d = hierarchical_bootstrap(cl_d, n_boot, seed)
    out["mean_diff"] = _grand_mean(cl_d)
    out["diff_ci"] = [quantile(boot_d, 0.025), quantile(boot_d, 0.975)]
    test = boot_d
    lo, hi = out["diff_ci"]
    out["tested_on"] = "diff"
    if scale == "ratio" and len(cl_l) >= 2 and sum(len(v) for v in cl_l.values()) >= 2:
        boot_l = hierarchical_bootstrap(cl_l, n_boot, seed + 1)
        ml = _grand_mean(cl_l) or 0.0
        llo, lhi = quantile(boot_l, 0.025), quantile(boot_l, 0.975)
        out["rel"] = math.exp(ml) - 1.0
        out["rel_ci"] = [math.exp(llo) - 1.0, math.exp(lhi) - 1.0]
        test, lo, hi = boot_l, llo, lhi
        out["tested_on"] = "log_ratio"
    out["p_boot"] = _boot_p(test)
    out["ci_excludes_zero"] = bool(lo is not None and hi is not None and (lo > 0 or hi < 0))
    out["verdict"] = VERDICT_DIFF if out["ci_excludes_zero"] else VERDICT_NONE
    return out


def holm(pvals: Sequence[Optional[float]], alpha: float = 0.05) -> List[Optional[bool]]:
    idx = sorted([i for i, p in enumerate(pvals) if p is not None], key=lambda i: pvals[i])  # type: ignore[index]
    out: List[Optional[bool]] = [None if p is None else False for p in pvals]
    m = len(idx)
    for rank, i in enumerate(idx):
        if pvals[i] <= alpha / (m - rank):  # type: ignore[operator]
            out[i] = True
        else:
            break
    return out


def _valid_cells(cells: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [c for c in cells if c.get("type") == "cell" and not c.get("fatal")]


def request_pairs(cells: Sequence[Dict[str, Any]], metric: str, t: float, a: str, b: str) -> List[Tuple[Any, Any, float, float]]:
    by: Dict[Tuple[int, str], Dict[str, float]] = {}
    for c in _valid_cells(cells):
        if float(c["temperature"]) != float(t):
            continue
        for s in c.get("samples", []):
            v = _float(s.get(metric))
            if not s.get("ok") or v is None:
                continue
            by.setdefault((int(c["rep"]), str(s["prompt_id"])), {})[c["engine"]] = v
    return [(pid, rep, d[a], d[b]) for (rep, pid), d in sorted(by.items()) if a in d and b in d]


def cell_pairs(cells: Sequence[Dict[str, Any]], metric: str, t: Optional[float], a: str, b: str) -> List[Tuple[Any, Any, float, float]]:
    by: Dict[Tuple[int, float], Dict[str, float]] = {}
    for c in _valid_cells(cells):
        if t is not None and float(c["temperature"]) != float(t):
            continue
        v = _float((c.get("metrics") or {}).get(metric))
        if v is None:
            continue
        by.setdefault((int(c["rep"]), float(c["temperature"])), {})[c["engine"]] = v
    return [(rep, tt, d[a], d[b]) for (rep, tt), d in sorted(by.items()) if a in d and b in d]


def compute_summary(cells: Sequence[Dict[str, Any]], engines: Sequence[str], temperatures: Sequence[float],
                    n_boot: int = 4000, seed: int = 12345) -> Dict[str, Any]:
    a, b = engines
    req_rows: List[Dict[str, Any]] = []
    for m in REQUEST_METRICS:
        for t in temperatures:
            pairs = request_pairs(cells, m["key"], t, a, b)
            st = paired_stats([(pid, va, vb) for pid, _, va, vb in pairs], m["scale"], n_boot, seed)
            reps = sorted({rep for _, rep, _, _ in pairs})
            per_rep: Dict[str, List[Optional[float]]] = {a: [], b: []}
            for rep in reps:
                per_rep[a].append(median([va for _, r, va, _ in pairs if r == rep]))
                per_rep[b].append(median([vb for _, r, _, vb in pairs if r == rep]))
            prompts = sorted({pid for pid, _, _, _ in pairs})
            per_prompt = []
            for pid in prompts:
                pa = [va for p, _, va, _ in pairs if p == pid]
                pb = [vb for p, _, _, vb in pairs if p == pid]
                ma, mb = median(pa), median(pb)
                per_prompt.append({"prompt_id": pid, "median_a": ma, "median_b": mb,
                                   "rel": (mb / ma - 1.0) if (ma and mb and ma > 0) else None})
            req_rows.append({"metric": m["key"], "label": m["label"], "direction": m["direction"], "scale": m["scale"],
                             "primary": m["primary"], "temperature": float(t), "reps": reps, "per_rep_medians": per_rep,
                             "per_prompt": per_prompt, **st})
    cell_rows: List[Dict[str, Any]] = []
    for m in CELL_METRICS:
        for t in list(temperatures) + [None]:
            pairs = cell_pairs(cells, m["key"], t, a, b)
            st = paired_stats([(rep, va, vb) for rep, _, va, vb in pairs], m["scale"], n_boot, seed)
            cell_rows.append({"metric": m["key"], "label": m["label"], "direction": m["direction"], "scale": m["scale"],
                              "primary": m["primary"], "temperature": None if t is None else float(t),
                              "values": [{"rep": rep, "temperature": tt, "a": va, "b": vb} for rep, tt, va, vb in pairs], **st})
    family = [r for r in req_rows + cell_rows if r["direction"] != "neutral" and r.get("temperature") is not None]
    flags = holm([r["p_boot"] for r in family])
    for r, f in zip(family, flags):
        r["holm_significant"] = f
    failures: Dict[str, Dict[str, int]] = {}
    for c in cells:
        if c.get("type") != "cell":
            continue
        key = _tkey(c["temperature"])
        bucket = failures.setdefault(c["engine"], {})
        bucket[key] = bucket.get(key, 0) + sum(1 for s in c.get("samples", []) if not s.get("ok"))
    return {"engines": {"A": a, "B": b}, "n_boot": n_boot, "boot_seed": seed, "alpha": 0.05, "holm_family_size": len(family),
            "request_metrics": req_rows, "cell_metrics": cell_rows, "failed_requests": failures}


# ------------------------------------------------------------------------------------------------
# Parité des sorties
# ------------------------------------------------------------------------------------------------
def levenshtein(a: Sequence[Any], b: Sequence[Any], cap: int = 2048) -> int:
    a, b = list(a[:cap]), list(b[:cap])
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def common_prefix_len(a: Sequence[Any], b: Sequence[Any]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def parity_analysis(cells: Sequence[Dict[str, Any]], engines: Sequence[str], temperatures: Sequence[float]) -> Dict[str, Any]:
    a, b = engines
    valid = _valid_cells(cells)
    per_t = []
    for t in temperatures:
        by: Dict[Tuple[int, str], Dict[str, Dict[str, Any]]] = {}
        for c in valid:
            if float(c["temperature"]) != float(t):
                continue
            for s in c.get("samples", []):
                by.setdefault((int(c["rep"]), str(s["prompt_id"])), {})[c["engine"]] = s
        pairs = [(k, d[a], d[b]) for k, d in sorted(by.items()) if a in d and b in d and d[a].get("ok") and d[b].get("ok")]
        details = []
        for (rep, pid), sa, sb in pairs:
            ta, tb = sa.get("gen_token_ids"), sb.get("gen_token_ids")
            src = "tokenize" if isinstance(ta, list) and isinstance(tb, list) else "words"
            seq_a = ta if src == "tokenize" else (sa.get("text") or "").split()
            seq_b = tb if src == "tokenize" else (sb.get("text") or "").split()
            equal = (sa.get("text") or "") == (sb.get("text") or "")
            lcp = common_prefix_len(seq_a, seq_b)
            edit = None
            if float(t) == 0.0 and not equal:
                edit = levenshtein(seq_a, seq_b) / max(1, len(seq_a), len(seq_b))
            details.append({"rep": rep, "prompt_id": pid, "exact_text": equal, "token_source": src, "lcp_tokens": lcp,
                            "len_a": len(seq_a), "len_b": len(seq_b), "first_divergence": None if equal else lcp,
                            "edit_distance_norm": 0.0 if equal else edit,
                            "prompt_tokens_equal": (sa.get("prompt_tokens") is not None and sa.get("prompt_tokens") == sb.get("prompt_tokens")),
                            "prompt_tokens_a": sa.get("prompt_tokens"), "prompt_tokens_b": sb.get("prompt_tokens")})
        n = len(details)
        reps = sorted({d["rep"] for d in details})
        div = [d["first_divergence"] for d in details if d["first_divergence"] is not None]
        edits = [d["edit_distance_norm"] for d in details if d["edit_distance_norm"] is not None]
        per_t.append({
            "temperature": float(t), "n_pairs": n,
            "exact_text_rate": (sum(1 for d in details if d["exact_text"]) / n) if n else None,
            "exact_text_rate_per_rep": {str(r): (sum(1 for d in details if d["rep"] == r and d["exact_text"]) /
                                                 max(1, sum(1 for d in details if d["rep"] == r))) for r in reps},
            "prompt_tokens_equal_rate": (sum(1 for d in details if d["prompt_tokens_equal"]) / n) if n else None,
            "median_first_divergence_token": median(div) if div else None,
            "mean_edit_distance_norm": (sum(edits) / len(edits)) if edits else None,
            "token_source": sorted({d["token_source"] for d in details}),
            "parity_expected": float(t) == 0.0, "details": details})
    self_cons: Dict[str, Dict[str, Optional[float]]] = {}
    for e in engines:
        self_cons[e] = {}
        for t in temperatures:
            texts: Dict[str, List[str]] = {}
            for c in valid:
                if c["engine"] == e and float(c["temperature"]) == float(t):
                    for s in c.get("samples", []):
                        if s.get("ok"):
                            texts.setdefault(str(s["prompt_id"]), []).append(s.get("text") or "")
            multi = [v for v in texts.values() if len(v) >= 2]
            self_cons[e][_tkey(t)] = (sum(1 for v in multi if len(set(v)) == 1) / len(multi)) if multi else None
    tmpl: Dict[str, Dict[str, str]] = {}
    for c in valid:
        for tp in c.get("templates") or []:
            if tp.get("rendered") is not None:
                tmpl.setdefault(str(tp["prompt_id"]), {}).setdefault(c["engine"], tp["rendered"])
    tcomp = [v[a] == v[b] for v in tmpl.values() if a in v and b in v]
    return {"per_temperature": per_t, "self_consistency_rate": self_cons,
            "template": {"n_compared": len(tcomp), "equal_rate": (sum(tcomp) / len(tcomp)) if tcomp else None}}


def spec_analysis(cells: Sequence[Dict[str, Any]], engines: Sequence[str], temperatures: Sequence[float]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for e in engines:
        out[e] = {}
        for t in temperatures:
            drafted = accepted = 0
            per_rep = []
            for c in _valid_cells(cells):
                if c["engine"] != e or float(c["temperature"]) != float(t):
                    continue
                d = sum(int(s.get("spec_drafted") or 0) for s in c.get("samples", []))
                acc = sum(int(s.get("spec_accepted") or 0) for s in c.get("samples", []))
                drafted += d
                accepted += acc
                per_rep.append({"rep": c["rep"], "drafted": d, "accepted": acc, "rate": (acc / d) if d else None})
            out[e][_tkey(t)] = {"drafted": drafted, "accepted": accepted, "rate": (accepted / drafted) if drafted else None,
                                "per_rep": per_rep}
    return out


# ------------------------------------------------------------------------------------------------
# Plan (commun au --dry-run et au run réel)
# ------------------------------------------------------------------------------------------------
def output_paths(args: argparse.Namespace, slug: str, stamp: str) -> Dict[str, str]:
    if args.out:
        out = _abs(args.out)
        if out.suffix != ".json":
            out = out.with_suffix(".json")
        if not re.match(r"^\d{4}-\d{2}-\d{2}_\d{4}_", out.name):
            out = out.with_name(f"{stamp}_{re.sub(r'^\d{4}-\d{2}-\d{2}_', '', out.name)}")
    else:
        out = OUTPUT_DIR / f"{stamp}_{slug}.json"
    work = _abs(args.resume) if args.resume else (_abs(args.work_dir) if args.work_dir else WORK_ROOT / f"{stamp}_{slug}")
    return {"results_json": str(out), "report_md": str(out.with_suffix(".md")), "work_dir": str(work)}


def make_slug(model: str, source: Dict[str, Any], reps: int, spec: str) -> str:
    m = re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").lower()
    src = source.get("suite") or Path(str(source.get("path", "prompts"))).stem
    src = re.sub(r"[^A-Za-z0-9]+", "_", str(src)).strip("_").lower()
    lim = f"l{source['limit']}" if source.get("limit") else ""
    sp = "" if spec in ("off", "none") else "_" + spec.replace("-", "_")
    return f"engine_ab_{m}_{src}{lim}_r{reps}{sp}"


def build_plan(args: argparse.Namespace, probe: Any, deps: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    deps = deps or {}
    overrides = {"port": args.port, "seed": args.seed, "max_tokens": args.max_tokens,
                 "spec_type": None if args.spec is None else args.spec}
    cfg = make_config(overrides, args.set or [])
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    if len(engines) != 2 or len(set(engines)) != 2 or any(e not in ENGINE_KINDS for e in engines):
        raise UsageError("--engines attend deux moteurs distincts parmi cpp,rust (ex. cpp,rust)")
    temps = [float(t) for t in args.temperature]
    if args.reps < 1:
        raise UsageError("--reps doit être ≥ 1")
    prompts, source = load_prompts(args.suite, args.prompts_file, args.limit, args.suite_seed, args.allow_holdout)
    models_dir = _abs(cfg["models_dir"])
    resolver = deps.get("resolve_model", resolve_model_info)
    model = resolver(args.model, models_dir)
    preset = _abs(cfg["models_preset"]) if cfg.get("models_preset") else None
    model_ctx = {"server_mode": cfg["server_mode"], "models_dir": str(models_dir),
                 "preset": str(preset) if preset is not None and preset.exists() else None,
                 "preset_section": read_preset_section(preset, model["request_model_id"]) if preset is not None and preset.exists() else None,
                 "gguf_path": model.get("gguf_path"), "alias": model["request_model_id"]}
    bins = {"cpp": _abs(args.cpp_bin), "rust": _abs(args.rust_bin)}
    rows_by_t = {_tkey(t): parity_rows(cfg, t, model_ctx) for t in temps}
    rows = rows_by_t[_tkey(temps[0])]
    commands = {k: {e: build_command(e, r, bins[e]) for e in engines} for k, r in rows_by_t.items()}
    verifier = deps.get("verify_flags", verify_flags)
    verification = verifier(rows, bins, engines)
    info_fn = deps.get("binary_info", binary_info)
    binaries = {e: info_fn(e, bins[e]) for e in engines}
    spec = check_spec_symmetry(cfg["spec_type"], engines)
    schedule = abba_schedule(args.reps, temps, engines)
    eta = estimate_duration(len(schedule), len(prompts), int(cfg["max_tokens"]), eta_tps=args.eta_tps, cooldown_s=args.cooldown_s,
                            prime_s=10.0 if args.prime_page_cache else 0.0)
    stamp = deps.get("stamp") or dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    slug = make_slug(args.model, source, args.reps, cfg["spec_type"])
    paths = output_paths(args, slug, stamp)
    _, env_removed = server_env()
    refusals: List[str] = []
    warnings: List[str] = list(verification.get("warnings") or [])
    for e in engines:
        if not binaries[e].get("exists"):
            refusals.append(f"binaire {e} introuvable : {bins[e]}")
    blocking = blocking_rows(rows)
    if blocking and not args.allow_asymmetric:
        refusals.append("options asymétriques : " + ", ".join(f"{r['option']}={r['value']}" for r in blocking)
                        + " (--allow-asymmetric pour comparer quand même, asymétrie publiée dans le rapport)")
    if not spec["symmetric"] and not args.allow_asymmetric:
        refusals.append(f"décodage spéculatif « {spec['spec_type']} » non disponible avec le même algorithme sur les deux moteurs : {spec['per_engine']}")
    for p in verification.get("problems") or []:
        if p.startswith("C++") or not args.allow_asymmetric:
            refusals.append(p)
    if model.get("status") in ("fuzzy", "default", "unresolved") and not args.allow_substitution:
        refusals.append(f"modèle « {args.model} » résolu par substitution ({model.get('status')} → {model.get('gguf_id')}) ; --allow-substitution pour forcer")
    if cfg["server_mode"] == "single" and not model.get("gguf_path"):
        refusals.append("mode single : fichier GGUF introuvable")
    rinfo = binaries.get("rust", {}).get("source_freshness") or {}
    if rinfo.get("stale"):
        msg = "binaire Rust plus ancien que ses sources : la table de parité (lue dans les sources) peut ne pas le décrire"
        if args.allow_stale_binary:
            warnings.append(msg)
        else:
            refusals.append(msg + " (recompiler ou --allow-stale-binary)")
    shared = shared_core_libs(binaries)
    if shared.get("identical") is False:
        warnings.append("les deux moteurs ne chargent pas les mêmes bibliothèques de calcul (libllama/libggml)")
    hash_src = {"config": cfg, "engines": engines, "temperatures": temps, "reps": args.reps,
                "prompts": [(p["id"], p["sha256"]) for p in prompts], "model": model.get("request_model_id"),
                "binaries": {e: binaries[e].get("sha256") for e in engines}}
    config_hash = hashlib.sha256(json.dumps(hash_src, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return {
        "schema": SCHEMA, "created": dt.datetime.now().isoformat(timespec="seconds"), "stamp": stamp, "slug": slug,
        "tool": {"path": _rel(SCRIPT_PATH), "sha256": sha256_file(SCRIPT_PATH)},
        "args": {k: v for k, v in vars(args).items()}, "config": cfg, "config_hash": config_hash,
        "engines_order": engines, "temperatures": temps, "reps": args.reps, "model": model, "model_ctx": model_ctx,
        "prompts": prompts, "prompt_source": source, "bins": {e: str(bins[e]) for e in engines}, "binaries": binaries,
        "shared_core_libs": shared, "parity_table": rows, "unsupported": unsupported_options(rows, engines),
        "blocking": blocking, "spec_symmetry": spec, "verification": verification, "commands": commands,
        "payload_template": build_payload(cfg, model["request_model_id"], "<prompt>", temps[0]),
        "warmup_payload": build_payload(cfg, model["request_model_id"], WARMUP_PROMPT, 0.0, max_tokens=args.warmup_max_tokens),
        "schedule": schedule, "eta": eta, "env_removed": env_removed, "paths": paths, "refusals": refusals, "warnings": warnings,
        "options": {"allow_asymmetric": args.allow_asymmetric, "allow_contention": args.allow_contention,
                    "cooldown_s": args.cooldown_s, "startup_timeout_s": args.startup_timeout_s,
                    "request_timeout_s": args.request_timeout_s, "sample_interval_s": args.sample_interval_s,
                    "heavy_memory": not args.no_heavy_memory, "qos": args.qos, "prime_page_cache": args.prime_page_cache,
                    "caffeinate": args.caffeinate, "n_boot": args.n_boot, "boot_seed": args.boot_seed, "warmup_max_tokens": args.warmup_max_tokens},
    }


def _fmt_args(args: Sequence[str]) -> str:
    return " ".join(shlex.quote(_rel(a)) if a.startswith(str(REPO_ROOT)) else shlex.quote(a) for a in args) or "—"


def print_plan(plan: Dict[str, Any], probe: Any, out: Any = None) -> None:
    out = out or sys.stdout
    A, B = plan["engines_order"]
    w = lambda s="": print(s, file=out)  # noqa: E731
    m = plan["model"]
    w(f"=== engine_ab : plan A/B (A = {A}, B = {B}) — config {plan['config_hash']} ===")
    size = f", {m['gguf_size'] / GIB:.2f} GiB" if m.get("gguf_size") else ""
    w(f"Modèle : {m.get('requested')} → {m.get('request_model_id')} (statut {m.get('status')} ; GGUF {m.get('gguf_realpath') or m.get('gguf_path')}{size})")
    ids = [p["id"] for p in plan["prompts"]]
    w(f"Prompts : {len(ids)} ({plan['prompt_source']['label']}) : {', '.join(ids[:12])}{' …' if len(ids) > 12 else ''}")
    cfg = plan["config"]
    w(f"Températures : {', '.join(_tkey(t) for t in plan['temperatures'])} | répétitions : {plan['reps']} | graine : {cfg['seed']} | "
      f"max_tokens : {cfg['max_tokens']} | spéculatif : {cfg['spec_type']} | mode serveur : {cfg['server_mode']}")
    seq = " ".join(("A" if c["engine"] == A else "B") for c in plan["schedule"])
    w(f"Ordre ABBA ({len(plan['schedule'])} cellules, 1 serveur neuf par cellule) : {seq}")
    eta = plan["eta"]
    w(f"Durée estimée : ~{eta['total_s'] / 60:.0f} min (intervalle {eta['range_s'][0] / 60:.0f}–{eta['range_s'][1] / 60:.0f} min ; "
      f"{eta['per_cell_s']:.0f} s par cellule, {eta['per_prompt_s']:.1f} s par prompt ; hypothèses : {eta['assumptions']['decode_tps']} tok/s, "
      f"{eta['assumptions']['generated_fraction_of_max_tokens']:.0%} de max_tokens générés)")
    for tk, cmds in plan["commands"].items():
        w(f"\n--- Commandes exactes (T={tk}) ---")
        for e in plan["engines_order"]:
            w(f"[{e}] {shlex.join(cmds[e])}")
    w("\n--- Requête par prompt (corps JSON IDENTIQUE pour les deux moteurs) ---")
    w(json.dumps(plan["payload_template"], ensure_ascii=False))
    w("\n--- Parité des options (une seule configuration) ---")
    w(f"{'option':28s} {'valeur':>14s} | {'C++':46s} | {'Rust':46s} | parité")
    for r in plan["parity_table"]:
        def cell(side: Dict[str, Any]) -> str:
            txt = _fmt_args(side["args"]) if side["args"] else f"({side['status']})"
            return (txt if side["status"] in ("flag", "request") else f"{side['status']}: {txt if side['args'] else side['detail']}")[:46]
        w(f"{r['option'][:28]:28s} {str(r['value'])[-14:]:>14s} | {cell(r['cpp']):46s} | {cell(r['rust']):46s} | {r['parity']}{' ⛔' if r['blocking'] else ''}")
    w("\n--- Options NON prises en charge par un moteur (affichées, jamais ignorées en silence) ---")
    for u in plan["unsupported"]:
        mark = "⛔ BLOQUANT" if u["blocking"] else u["parity"]
        w(f"- {u['option']}={u['value']} : {u['engine']} {u['status']} — {u['detail']} [{mark}]{(' — ' + u['note']) if u['note'] else ''}")
    s = plan["spec_symmetry"]
    w(f"\nDécodage spéculatif « {s['spec_type']} » : {'même algorithme déclaré des deux côtés' if s['symmetric'] else 'ASYMÉTRIQUE'} — {s['per_engine']}")
    v = plan["verification"]
    w("\n--- Vérifications statiques (lecture seule) ---")
    if v.get("cpp"):
        c = v["cpp"]
        w(f"C++ : {c['n']} options ; dans arg.cpp : {sum(1 for f in c['flags'] if f['in_source'])}/{c['n']} ; "
          f"retirées : {sum(1 for f in c['flags'] if f['removed'])} ; dans le binaire : {sum(1 for f in c['flags'] if f['in_binary'])}/{c['n']}")
    if v.get("rust"):
        r = v["rust"]
        w(f"Rust : {r['n']} options ; effectives dans parse_cli (main.rs) : {sum(1 for f in r['flags'] if f['effective'])}/{r['n']}")
    for p in v.get("problems") or []:
        w(f"  ✗ {p}")
    for e, bi in plan["binaries"].items():
        w(f"Binaire {e} : {_rel(bi['path'])} sha256={str(bi.get('sha256'))[:16]}… mtime={bi.get('mtime')}")
    sh = plan.get("shared_core_libs") or {}
    if sh:
        w(f"Bibliothèques de calcul communes ({', '.join(sh.get('common') or [])}) : mêmes fichiers = {sh.get('identical')}")
    rf = (plan["binaries"].get("rust") or {}).get("source_freshness") or {}
    if rf:
        w(f"Sources Rust plus récentes que le binaire : {rf.get('stale')}")
    w("\n--- Environnement ---")
    w(f"Variables retirées de l'environnement des serveurs : {', '.join(plan['env_removed']) or '(aucune)'}")
    foreign = probe.foreign_engine_processes()
    if foreign:
        for f in foreign:
            w(f"⚠ moteur déjà actif : PID {f['pid']} {f['name']} ({f['comm']}) → le run réel refusera de démarrer "
              f"(arrêter ce serveur, ou --allow-contention : mesures non comparables)")
    else:
        w("Aucun autre llama-server / llama-server-rs actif.")
    disk = probe.disk_free_gb()
    crit = min_free_disk_gb(cfg)
    w(f"Port {cfg['host']}:{cfg['port']} libre : {probe.port_free(cfg['host'], cfg['port'])} | disque libre : {disk} GiB")
    if disk is not None and disk < crit:
        w(f"⚠ disque libre {disk} GiB < {crit} GiB (seuil de preflight.py) : le run réel sera refusé au démarrage "
          "(risque de saturation du swap)")
    elif disk is not None and disk < WARN_FREE_DISK_GB:
        w(f"⚠ disque libre {disk} GiB < {WARN_FREE_DISK_GB} GiB recommandés (seuil bloquant : {crit} GiB)")
    for x in plan["warnings"]:
        w(f"⚠ {x}")
    w("\n--- Sorties prévues ---")
    w(f"JSON : {_rel(plan['paths']['results_json'])}")
    w(f"Rapport : {_rel(plan['paths']['report_md'])}")
    w(f"Journaux et échantillons : {_rel(plan['paths']['work_dir'])}/")
    if plan["refusals"]:
        w("\n⛔ Le run réel serait REFUSÉ :")
        for x in plan["refusals"]:
            w(f"  - {x}")


# ------------------------------------------------------------------------------------------------
# Exécution
# ------------------------------------------------------------------------------------------------
def _append_jsonl(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _sum_cpu_ns(ru: Dict[str, Any], children: bool = False) -> float:
    tot = float(ru.get("user_ns", 0)) + float(ru.get("system_ns", 0))
    if children:
        tot += float(ru.get("child_user_ns", 0)) + float(ru.get("child_system_ns", 0))
    return tot


def cell_metrics(rec: Dict[str, Any]) -> Dict[str, Any]:
    s0, s1 = rec.get("snap0") or {}, rec.get("snap1") or {}
    r0, r1 = s0.get("rusage") or {}, s1.get("rusage") or {}
    ok = [s for s in rec.get("samples", []) if s.get("ok")]
    tokens = sum(int(s.get("completion_tokens") or 0) for s in ok)
    cpu_prompts = sum(_sum_cpu_ns(r1[p]) - (_sum_cpu_ns(r0[p]) if p in r0 else 0.0) for p in r1) / 1e9 if r1 else None
    cpu_total = sum(_sum_cpu_ns(r1[p], children=True) for p in r1) / 1e9 if r1 else None
    g0, g1 = s0.get("gpu_time_ns") or {}, s1.get("gpu_time_ns") or {}
    gpu_prompts = (sum(float(g1[p]) - float(g0.get(p, 0.0)) for p in g1) / 1e9) if g1 else None
    sampler = rec.get("sampler") or {}
    fp = s1.get("footprint") or {}
    vm = s1.get("vmmap") or {}
    vm_res = [v.get("resident_bytes") for v in vm.values() if isinstance(v, dict) and v.get("resident_bytes") is not None]
    base = (rec.get("gpu_baseline") or {})
    gpu1 = s1.get("gpu") or {}
    def delta(key: str) -> Optional[float]:
        if base.get(key) is None or gpu1.get(key) is None:
            return None
        return round((gpu1[key] - base[key]) / MIB, 1)
    m = {
        "n_ok": len(ok), "n_failed": len(rec.get("samples", [])) - len(ok), "tokens_generated": tokens,
        "prompt_phase_wall_s": rec.get("prompt_phase_wall_s"), "cold_start_s": rec.get("cold_start_s"), "ready_s": rec.get("ready_s"),
        "cpu_s_prompts": round(cpu_prompts, 3) if cpu_prompts is not None else None,
        "cpu_s_total_since_start": round(cpu_total, 3) if cpu_total is not None else None,
        "cpu_ms_per_token": round(cpu_prompts * 1000.0 / tokens, 4) if (cpu_prompts is not None and tokens) else None,
        "gpu_s_prompts": round(gpu_prompts, 3) if gpu_prompts is not None else None,
        "gpu_ms_per_token": round(gpu_prompts * 1000.0 / tokens, 4) if (gpu_prompts is not None and tokens and gpu_prompts > 0) else None,
        "rss_max_mib": sampler.get("rss_max_mib"), "rss_mean_mib": sampler.get("rss_mean_mib"),
        "rss_end_mib": round(sum(float(v.get("resident_bytes", 0)) for v in r1.values()) / MIB, 1) if r1 else None,
        "phys_footprint_max_mib": sampler.get("phys_footprint_max_mib"),
        "phys_footprint_lifetime_peak_mib": sampler.get("phys_footprint_lifetime_peak_mib"),
        "footprint_resident_end_mib": round(fp["resident_total_bytes"] / MIB, 1) if fp.get("resident_total_bytes") is not None else None,
        "footprint_mapped_file_end_mib": round(fp["mapped_file_bytes"] / MIB, 1) if fp.get("mapped_file_bytes") is not None else None,
        "footprint_dirty_end_mib": round(fp["dirty_bytes"] / MIB, 1) if fp.get("dirty_bytes") is not None else None,
        "vmmap_resident_end_mib": round(sum(vm_res) / MIB, 1) if vm_res else None,
        "gpu_in_use_delta_mib": delta("in_use_bytes"), "gpu_alloc_delta_mib": delta("alloc_bytes"),
    }
    return m


class EngineABRunner:
    def __init__(self, plan: Dict[str, Any], launcher: Any, http: Any, probe: Any,
                 sleep: Callable[[float], None] = time.sleep, now: Callable[[], float] = time.perf_counter,
                 log: Callable[[str], None] = print) -> None:
        self.plan, self.launcher, self.http, self.probe = plan, launcher, http, probe
        self.sleep, self.now, self.log = sleep, now, log
        self.cfg = plan["config"]
        self.opts = plan["options"]
        self.model_id = plan["model"]["request_model_id"]
        self.env, self.env_removed = server_env()
        self.work = Path(plan["paths"]["work_dir"])
        self.cells_path = self.work / "cells.jsonl"
        self.samples_path = self.work / "samples.jsonl"
        self.qa: Dict[str, Any] = {"warnings": [], "contention": [], "versions": {}}

    # -- étapes d'une cellule ------------------------------------------------------------------
    def _wait_ready(self, handle: Any) -> float:
        t0 = self.now()
        deadline = float(self.opts["startup_timeout_s"])
        while self.now() - t0 < deadline:
            if not handle.alive():
                raise CellError(f"le serveur s'est arrêté au démarrage (code {handle.returncode()}) — voir le journal")
            status, _ = self.http.get_json("/health", timeout=2.0)
            if status == 200:
                return round(self.now() - t0, 3)
            self.sleep(0.5)
        raise CellError(f"/health sans réponse 200 après {deadline:.0f} s")

    def _snapshot(self, tree: Sequence[int], heavy: bool) -> Dict[str, Any]:
        snap: Dict[str, Any] = {"pids": list(tree), "rusage": {}, "gpu": self.probe.gpu_stats()}
        for pid in tree:
            ru = self.probe.rusage(pid)
            if ru:
                snap["rusage"][str(pid)] = ru
        snap["gpu_time_ns"] = {str(k): v for k, v in (self.probe.gpu_time_by_pid(list(tree)) or {}).items()}
        if heavy:
            snap["footprint"] = self.probe.footprint(tree[0])
            snap["vmmap"] = {str(pid): self.probe.vmmap_summary(pid) for pid in tree}
            self.sleep(0.5)
        return snap

    def _cooldown(self, gpu_base: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        t0 = self.now()
        out: Dict[str, Any] = {}
        for _ in range(60):
            if self.probe.port_free(self.cfg["host"], self.cfg["port"]):
                break
            self.sleep(0.5)
        out["port_free"] = self.probe.port_free(self.cfg["host"], self.cfg["port"])
        base = (gpu_base or {}).get("in_use_bytes")
        if base is not None:
            g = self.probe.gpu_stats() or {}
            for _ in range(30):
                g = self.probe.gpu_stats() or {}
                if g.get("in_use_bytes") is None or g["in_use_bytes"] <= base + 256 * MIB:
                    break
                self.sleep(1.0)
            if g.get("in_use_bytes") is not None:
                out["gpu_in_use_residual_mib"] = round((g["in_use_bytes"] - base) / MIB, 1)
        self.sleep(float(self.opts["cooldown_s"]))
        out["seconds"] = round(self.now() - t0, 2)
        return out

    def _tokenize(self, samples: List[Dict[str, Any]]) -> Dict[str, int]:
        stats = {"ok": 0, "failed": 0}
        for s in samples:
            if not s.get("ok") or not s.get("text"):
                continue
            status, obj = self.http.post_json("/tokenize", {"model": self.model_id, "content": s["text"],
                                                           "add_special": False, "parse_special": False}, timeout=60.0)
            toks = obj.get("tokens") if isinstance(obj, dict) else None
            if status == 200 and isinstance(toks, list):
                s["gen_token_ids"] = [int(t["id"]) if isinstance(t, dict) else int(t) for t in toks]
                stats["ok"] += 1
            else:
                stats["failed"] += 1
        return stats

    def _templates(self) -> List[Dict[str, Any]]:
        out = []
        for p in self.plan["prompts"]:
            payload = build_payload(self.cfg, self.model_id, p["text"], 0.0)
            status, obj = self.http.post_json("/apply-template", {"model": self.model_id, "messages": payload["messages"]}, timeout=60.0)
            rendered = obj.get("prompt") if (status == 200 and isinstance(obj, dict)) else None
            out.append({"prompt_id": p["id"], "status": status, "rendered": rendered})
        return out

    def run_cell(self, cell: Dict[str, Any]) -> Dict[str, Any]:
        e, t, rep, idx = cell["engine"], float(cell["temperature"]), int(cell["rep"]), int(cell["cell_index"])
        cmd = self.plan["commands"][_tkey(t)][e]
        rec: Dict[str, Any] = {"type": "cell", **cell, "command": cmd, "config_hash": self.plan["config_hash"],
                               "started": dt.datetime.now().isoformat(timespec="seconds"), "samples": [], "warnings": []}
        foreign = self.probe.foreign_engine_processes()
        rec["contention"] = foreign
        if foreign:
            self.qa["contention"].append({"cell_index": idx, "processes": foreign})
            if not self.opts["allow_contention"]:
                rec["fatal"] = f"contention : moteur(s) déjà actif(s) {[(f['pid'], f['name']) for f in foreign]} — run arrêté"
                return rec
        if not self.probe.port_free(self.cfg["host"], self.cfg["port"]):
            rec["fatal"] = f"port {self.cfg['port']} déjà occupé — aucun processus n'est arrêté par l'outil"
            return rec
        gpu_base = self.probe.gpu_stats()
        rec["gpu_baseline"] = gpu_base
        log_path = self.work / "server_logs" / f"c{idx:02d}_{e}_r{rep}_t{_tkey(t)}.log"
        rec["server_log"] = _rel(log_path)
        t_launch = self.now()
        self.log(f"[{idx + 1}/{len(self.plan['schedule'])}] rép. {rep} T={_tkey(t)} {e} : démarrage")
        handle = self.launcher.start(cmd, self.env, log_path, REPO_ROOT)
        rec["pid"] = handle.pid
        tree: List[int] = [handle.pid]
        try:
            rec["ready_s"] = self._wait_ready(handle)
            status, health = self.http.get_json("/health", timeout=5.0)
            rec["health"] = health
            if e == "rust" and isinstance(health, dict):
                self.qa["versions"].setdefault("rust_self_reported", health.get("version"))
            warm = self.http.stream_chat(self.plan["warmup_payload"], timeout=float(self.opts["request_timeout_s"]))
            rec["warmup"] = {k: warm.get(k) for k in ("ok", "status", "error", "wall_s", "ttft_s", "text")}
            if not warm.get("ok"):
                raise CellError(f"échauffement en échec : {warm.get('error')}")
            rec["cold_start_s"] = round(self.now() - t_launch, 3)
            tree = self.probe.process_tree(handle.pid) or [handle.pid]
            rec["pids"] = tree
            if self.opts["qos"] == "boost":
                rec["qos"] = self.probe.boost_qos(tree)
            rec["snap0"] = self._snapshot(tree, heavy=self.opts["heavy_memory"])
            sampler = TreeSampler(self.probe, handle.pid, float(self.opts["sample_interval_s"]), self.now)
            sampler.start()
            t_prompts = self.now()
            try:
                for i, p in enumerate(self.plan["prompts"]):
                    if not handle.alive():
                        raise CellError(f"serveur arrêté pendant les prompts (code {handle.returncode()})")
                    res = self.http.stream_chat(build_payload(self.cfg, self.model_id, p["text"], t),
                                                timeout=float(self.opts["request_timeout_s"]))
                    s = normalize_sample(res, {"engine": e, "rep": rep, "temperature": t, "position": cell["position"],
                                               "cell_index": idx, "prompt_id": p["id"], "prompt_index": i})
                    rec["samples"].append(s)
                    _append_jsonl(self.samples_path, {k: v for k, v in s.items() if k != "gen_token_ids"})
            finally:
                rec["prompt_phase_wall_s"] = round(self.now() - t_prompts, 3)
                rec["sampler"] = sampler.stop()
            tree = self.probe.process_tree(handle.pid) or tree
            rec["snap1"] = self._snapshot(tree, heavy=self.opts["heavy_memory"])
            rec["tokenize"] = self._tokenize(rec["samples"])
            rec["templates"] = self._templates()
            rec["model_files"] = self.probe.open_model_files(tree)
            status, models = self.http.get_json("/v1/models", timeout=5.0)
            rec["v1_models"] = models if status == 200 else None
            if e == "rust":
                status, eng = self.http.get_json("/v1/engine", timeout=5.0)
                rec["engine_stats"] = eng if status == 200 else None
            rec["metrics"] = cell_metrics(rec)
        except CellError as ce:
            rec["fatal"] = str(ce)
        except Exception as ex:  # noqa: BLE001
            rec["fatal"] = f"erreur inattendue : {ex!r}"
        finally:
            rec["stop"] = handle.stop(timeout_s=30.0)
            leftovers = [p for p in tree if p != handle.pid and self.probe.pid_alive(p)]
            for p in leftovers:
                try:
                    os.kill(int(p), signal.SIGKILL)
                except OSError:
                    pass
            rec["leftover_pids_killed"] = leftovers
            rec["cooldown"] = self._cooldown(gpu_base)
            try:
                text = Path(log_path).read_text(encoding="utf-8", errors="replace") if Path(log_path).exists() else ""
            except OSError:
                text = ""
            rec["observed_config"] = parse_server_log(text, e, self.cfg)
            rec["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        return rec

    # -- run complet ---------------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        self.work.mkdir(parents=True, exist_ok=True)
        previous = _read_jsonl(self.cells_path)
        header = next((r for r in previous if r.get("type") == "header"), None)
        if header and header.get("config_hash") != self.plan["config_hash"]:
            raise UsageError(f"reprise impossible : configuration différente ({header.get('config_hash')} ≠ {self.plan['config_hash']})")
        done = {int(r["cell_index"]): r for r in previous if r.get("type") == "cell" and not r.get("fatal")}
        if not header:
            _append_jsonl(self.cells_path, {"type": "header", "config_hash": self.plan["config_hash"], "created": self.plan["created"],
                                            "paths": self.plan["paths"]})
        self.qa["host"] = self.probe.host_info()
        self.qa["git"] = self.probe.git_info()
        self.qa["thermal_start"] = self.probe.thermal()
        self.qa["swap_used_mib_start"] = self.probe.swap_used_mib()
        self.qa["disk_free_gb_start"] = self.probe.disk_free_gb()
        self.qa["other_heavy_processes"] = self.probe.other_heavy_processes()
        disk = self.qa["disk_free_gb_start"]
        crit = min_free_disk_gb(self.cfg)
        if disk is not None and disk < crit:
            raise UsageError(f"disque libre {disk} GiB < {crit} GiB (seuil de preflight.py ; risque de saturation du swap) : run refusé")
        if disk is not None and disk < WARN_FREE_DISK_GB:
            self.qa["warnings"].append(f"disque libre {disk} GiB < {WARN_FREE_DISK_GB} GiB recommandés")
        if "cpp" in self.plan["engines_order"]:
            self.qa["versions"]["cpp_version_output"] = self.probe.run_version([self.plan["bins"]["cpp"], "--version"], self.env)
        if self.opts["prime_page_cache"]:
            self.qa["page_cache_priming"] = self.probe.prime_page_cache(self.plan["model"].get("gguf_realpath"))
        caff = self.probe.start_caffeinate() if self.opts["caffeinate"] else None
        status = "complete"
        new: Dict[int, Dict[str, Any]] = {}
        try:
            for cell in self.plan["schedule"]:
                if int(cell["cell_index"]) in done:
                    continue
                rec = self.run_cell(cell)
                new[int(cell["cell_index"])] = rec
                _append_jsonl(self.cells_path, rec)
                if rec.get("fatal"):
                    self.log(f"⛔ cellule {cell['cell_index']} : {rec['fatal']}")
                    status = "aborted"
                    break
        except KeyboardInterrupt:
            status = "interrupted"
        finally:
            if caff is not None:
                try:
                    caff.terminate()
                except Exception:  # noqa: BLE001
                    pass
        self.qa["thermal_end"] = self.probe.thermal()
        self.qa["swap_used_mib_end"] = self.probe.swap_used_mib()
        cells = [r for _, r in sorted({**done, **new}.items())]
        if status == "complete" and len([c for c in cells if not c.get("fatal")]) < len(self.plan["schedule"]):
            status = "incomplete"
        return assemble_results(self.plan, cells, status, self.qa)


def build_not_proven(plan: Dict[str, Any], summary: Dict[str, Any], parity: Dict[str, Any], qa: Dict[str, Any],
                     status: str) -> List[str]:
    A, B = plan["engines_order"]
    cfg = plan["config"]
    n_p, reps = len(plan["prompts"]), plan["reps"]
    out = [
        "Aucune conclusion de qualité : pas de juge ; seule la parité textuelle à T=0 est mesurée.",
        f"Portée limitée à cette machine, au modèle {plan['model'].get('request_model_id')}, à ces binaires (sha256 en annexe) et à "
        f"cette configuration (-np {cfg['parallel']}, contexte {cfg['ctx_size']}, prompts courts en série) : pas de généralisation "
        "aux charges concurrentes, aux contextes longs ni aux autres modèles.",
        f"Puissance limitée : {n_p} prompts × {reps} répétitions. « Aucun écart établi » ne veut pas dire « égalité » : "
        "seulement que l'IC95 % contient 0 (voir sa largeur).",
        "À T>0 les deux moteurs utilisent des générateurs aléatoires différents : sorties et longueurs divergent par construction ; "
        "la latence par requête y mélange donc des longueurs différentes (préférer le débit de décodage et le TTFT).",
        "Mémoire GPU : compteur global IOAccelerator (inclut les autres processus) ; footprint/vmmap sont des instantanés "
        "(après échauffement, en fin de cellule) ; le pic continu est le RSS échantillonné.",
        "Le gabarit de chat de Rust est natif (non Jinja) : l'égalité des prompts n'est établie que si la parité des tokens de "
        "prompt et de /apply-template vaut 100 %.",
    ]
    if cfg["server_mode"] == "router":
        out.append("Le C++ est mesuré en mode routeur (processus parent + enfant, proxy HTTP local) : un écart inclut cette "
                   "architecture et pas seulement le cœur d'inférence (les deux moteurs chargent les mêmes libllama/libggml).")
    if cfg["spec_type"] != "off":
        out.append("Décodage spéculatif : première exposition (serveur neuf par cellule, prompts tous distincts) ; l'équivalence "
                   "des deux implémentations n-gram n'est pas prouvée, d'où le tableau des taux d'acceptation.")
    for r in summary.get("request_metrics", []) + summary.get("cell_metrics", []):
        if r.get("primary") and r.get("temperature") is not None and r.get("verdict") == VERDICT_NONE:
            out.append(f"{r['label']} à T={_tkey(r['temperature'])} : aucun écart établi (IC95 % {fmt_ci(r)}).")
    for pt in parity.get("per_temperature", []):
        if pt["parity_expected"] and pt.get("exact_text_rate") is not None and pt["exact_text_rate"] < 1.0:
            out.append(f"À T=0, {100 * (1 - pt['exact_text_rate']):.0f} % des paires de sorties diffèrent : les écarts de latence par "
                       "requête mêlent des longueurs de génération différentes.")
    if status != "complete":
        out.append(f"Run {status} : seules les cellules terminées sont analysées.")
    if plan.get("blocking"):
        out.append("Comparaison forcée malgré des options asymétriques : " + ", ".join(r["option"] for r in plan["blocking"]) + ".")
    if qa.get("contention"):
        out.append("Des moteurs étrangers tournaient pendant certaines cellules (--allow-contention) : latences non comparables.")
    return out


def assemble_results(plan: Dict[str, Any], cells: List[Dict[str, Any]], status: str, qa: Dict[str, Any]) -> Dict[str, Any]:
    engines, temps = plan["engines_order"], plan["temperatures"]
    summary = compute_summary(cells, engines, temps, n_boot=int(plan["options"]["n_boot"]), seed=int(plan["options"]["boot_seed"]))
    parity = parity_analysis(cells, engines, temps)
    spec = spec_analysis(cells, engines, temps) if plan["config"]["spec_type"] != "off" else None
    mism = [{"cell_index": c["cell_index"], "engine": c["engine"], "mismatches": c["observed_config"]["mismatches"]}
            for c in cells if (c.get("observed_config") or {}).get("mismatches")]
    qa = dict(qa)
    qa["observed_config_mismatches"] = mism
    files: Dict[str, set] = {}
    for c in cells:
        for f in c.get("model_files") or []:
            files.setdefault(c["engine"], set()).add(f["realpath"])
    qa["model_files_by_engine"] = {e: sorted(v) for e, v in files.items()}
    if len(files) == 2:
        sets = list(files.values())
        qa["same_model_file"] = sets[0] == sets[1]
    qa["fatal_cells"] = [{"cell_index": c["cell_index"], "engine": c["engine"], "fatal": c["fatal"]} for c in cells if c.get("fatal")]
    residual = [c["cooldown"].get("gpu_in_use_residual_mib") for c in cells if (c.get("cooldown") or {}).get("gpu_in_use_residual_mib") is not None]
    qa["gpu_residual_after_cooldown_mib_max"] = max(residual) if residual else None
    res = {k: plan[k] for k in ("schema", "created", "stamp", "tool", "args", "config", "config_hash", "engines_order", "temperatures",
                                "reps", "model", "prompts", "prompt_source", "bins", "binaries", "shared_core_libs", "parity_table",
                                "unsupported", "blocking", "spec_symmetry", "verification", "commands", "payload_template",
                                "warmup_payload", "schedule", "eta", "env_removed", "paths", "warnings", "options")}
    res.update({"status": status, "finished": dt.datetime.now().isoformat(timespec="seconds"), "cells": cells, "summary": summary,
                "parity": parity, "spec": spec, "qa": qa})
    res["not_proven"] = build_not_proven(plan, summary, parity, qa, status)
    return res


# ------------------------------------------------------------------------------------------------
# Rapport Markdown (généré depuis le JSON)
# ------------------------------------------------------------------------------------------------
def fr(x: Any, nd: int = 2) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "oui" if x else "non"
    if isinstance(x, int):
        return f"{x:,}".replace(",", " ")
    return f"{float(x):.{nd}f}".replace(".", ",")


def frpct(x: Optional[float], nd: int = 1) -> str:
    return "—" if x is None else f"{100.0 * x:+.{nd}f} %".replace(".", ",")


def frrate(x: Optional[float], nd: int = 1) -> str:
    """Taux (0..1) en pourcentage, sans signe."""
    return "—" if x is None else f"{100.0 * x:.{nd}f} %".replace(".", ",")


def fmt_ci(r: Dict[str, Any]) -> str:
    if r.get("rel_ci"):
        lo, hi = r["rel_ci"]
        return f"[{frpct(lo)} ; {frpct(hi)}]"
    if r.get("diff_ci"):
        lo, hi = r["diff_ci"]
        return f"[{fr(lo)} ; {fr(hi)}]"
    return "—"


def fmt_effect(r: Dict[str, Any]) -> str:
    if r.get("rel") is not None:
        return f"{frpct(r['rel'])} {fmt_ci(r)}"
    if r.get("mean_diff") is not None:
        return f"{fr(r['mean_diff'])} {fmt_ci(r)}"
    return "—"


def fmt_verdict(r: Dict[str, Any]) -> str:
    v = VERDICT_FR.get(r.get("verdict"), r.get("verdict") or "—")
    if r.get("verdict") == VERDICT_DIFF:
        est = r.get("rel") if r.get("rel") is not None else r.get("mean_diff")
        if est is not None:
            v += " (B plus bas)" if est < 0 else " (B plus haut)"
    return v


def _link(target: Path, report_path: Path) -> str:
    target, rdir = Path(target).resolve(), Path(report_path).resolve().parent
    if rdir == OUTPUT_DIR.resolve():
        try:
            return "../" + target.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            pass
    return os.path.relpath(target, rdir).replace(os.sep, "/")


def _md_escape(s: Any) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_report(res: Dict[str, Any], report_path: Path, json_path: Path) -> str:
    A, B = res["engines_order"]
    la, lb = ENGINE_LABELS[A], ENGINE_LABELS[B]
    cfg, model, summ, par = res["config"], res["model"], res.get("summary") or {}, res.get("parity") or {}
    created = str(res.get("created", ""))[:16].replace("T", " ")
    L: List[str] = []
    L.append(f"# A/B moteurs d'inférence : {la} (A) contre {lb} (B) — {model.get('requested')}, "
             f"{res['prompt_source']['label']}, {res['reps']} répétitions")
    L += ["", f"**Date**: {created}", ""]
    L.append(f"Comparaison en direct de {la} et {lb} sur {len(res['prompts'])} prompts, températures "
             f"{', '.join(_tkey(t) for t in res['temperatures'])}, {res['reps']} répétitions en ordre ABBA, un serveur neuf par "
             f"cellule ; configuration unique (`{res['config_hash']}`), différences B − A avec IC95 % bootstrap appariés. "
             f"Statut du run : **{res.get('status')}**.")
    L.append("")
    if res.get("status") != "complete":
        L += ["> [!WARNING]", f"> Run {res.get('status')} : seules les cellules terminées sont analysées.", ""]
    L += ["## 1. Synthèse", ""]
    L += ["| Métrique | T | Paires (prompts) | Médiane A | Médiane B | B/A − 1 [IC95 %] | Verdict | Holm |",
          "|---|---|---|---|---|---|---|---|"]
    prim = [r for r in summ.get("request_metrics", []) if r.get("primary")]
    prim += [r for r in summ.get("cell_metrics", []) if r.get("primary") and r.get("temperature") is not None]
    for r in prim:
        holm_txt = "—" if r.get("holm_significant") is None else ("oui" if r["holm_significant"] else "non")
        L.append(f"| {r['label']} | {_tkey(r['temperature'])} | {r['n_pairs']} ({r['n_clusters']}) | {fr(r['median_a'])} | "
                 f"{fr(r['median_b'])} | {fmt_effect(r)} | {fmt_verdict(r)} | {holm_txt} |")
    L.append("")
    L.append("Lecture : « écart établi » seulement si l'IC95 % exclut 0 ; colonne Holm = significativité après correction "
             f"sur les {summ.get('holm_family_size', 0)} comparaisons du rapport. Toutes les répétitions sont publiées (§3).")
    L.append("")
    for pt in par.get("per_temperature", []):
        if pt["parity_expected"]:
            L.append(f"- **Parité des sorties à T={_tkey(pt['temperature'])}** : texte identique sur {frrate(pt['exact_text_rate'])} "
                     f"des {pt['n_pairs']} paires ; nombre de tokens de prompt égal sur {frrate(pt['prompt_tokens_equal_rate'])} ; "
                     f"1re divergence médiane au token {fr(pt['median_first_divergence_token'], 0)} ; distance d'édition normalisée moyenne "
                     f"{fr(pt['mean_edit_distance_norm'], 3)} (tokens : {', '.join(pt['token_source']) or '—'}).")
    tp = par.get("template") or {}
    if tp.get("n_compared"):
        L.append(f"- **Gabarit de chat** (/apply-template) : identique sur {frrate(tp['equal_rate'])} des {tp['n_compared']} prompts.")
    fails = summ.get("failed_requests") or {}
    if fails:
        L.append("- **Requêtes en échec** : " + " ; ".join(f"{e} : {sum(v.values())}" for e, v in fails.items()))
    else:
        L.append("- **Requêtes en échec** : aucune donnée")
    if res.get("blocking"):
        L.append("- **Asymétries acceptées (--allow-asymmetric)** : " + ", ".join(f"{r['option']}={r['value']}" for r in res["blocking"]))
    L += ["", "### Ce qui n'est PAS prouvé", ""]
    L += [f"- {x}" for x in res.get("not_proven", [])]
    L += ["", "## 2. Protocole et configuration", ""]
    L.append(f"- **Outil** : [engine_ab.py]({_link(SCRIPT_PATH, report_path)}) (sha256 `{str(res['tool']['sha256'])[:16]}`) ; "
             f"documentation : [engine_ab.md]({_link(DOC_PATH, report_path)}) ; données brutes : [{Path(json_path).name}]({_link(json_path, report_path)}).")
    if REVIEW_PATH.exists():
        L.append(f"- **Origine** : [revue critique du 2026-10-24]({_link(REVIEW_PATH, report_path)}) §3.5 et §5 point 7.")
    L.append(f"- **Modèle** : `{model.get('requested')}` → `{model.get('request_model_id')}` (statut {model.get('status')}), "
             f"fichier `{Path(str(model.get('gguf_realpath') or model.get('gguf_path') or '—')).name}` "
             f"({fr((model.get('gguf_size') or 0) / GIB)} Gio).")
    L.append(f"- **Prompts** : {res['prompt_source']['label']} : " + ", ".join(f"`{p['id']}`" for p in res["prompts"]) + ".")
    L.append("- **Protocole** : pour chaque répétition et chaque température, les deux moteurs tournent l'un après l'autre "
             "(ordre inversé à chaque bloc : A B B A …) ; chaque cellule démarre un serveur neuf (cache de prompts et table "
             "n-gram vides), envoie une requête d'échauffement écartée, puis tous les prompts en série (flux SSE), puis "
             "arrête le serveur et attend le retour de la mémoire GPU à sa référence.")
    L.append(f"- **Requête** (identique pour les deux moteurs) : `{json.dumps({k: v for k, v in res['payload_template'].items() if k != 'messages'}, ensure_ascii=False)}`.")
    L.append(f"- **Variables d'environnement retirées** : {', '.join(res.get('env_removed') or []) or 'aucune'}.")
    L += ["", "### Commandes exactes", ""]
    for tk, cmds in res["commands"].items():
        L.append(f"T={tk} :")
        L.append("")
        L.append("```bash")
        for e in res["engines_order"]:
            L.append(" ".join(shlex.quote(_rel(a)) if str(a).startswith(str(REPO_ROOT)) else shlex.quote(str(a)) for a in cmds[e]))
        L.append("```")
        L.append("")
    L += ["### Parité des options", "", "| Option | Valeur | C++ | Rust | Parité | Note |", "|---|---|---|---|---|---|"]
    for r in res["parity_table"]:
        def side(s: Dict[str, Any]) -> str:
            a = " ".join(_rel(x) if str(x).startswith(str(REPO_ROOT)) else str(x) for x in s["args"])
            txt = f"`{a}`" if a else ""
            if s["status"] not in ("flag", "request"):
                txt = f"{s['status']} : {s['detail']}" + (f" {txt}" if txt else "")
            elif s["status"] == "request":
                txt = "requête"
            return _md_escape(txt)
        L.append(f"| {r['option']} | {_md_escape(_rel(r['value']) if str(r['value']).startswith(str(REPO_ROOT)) else r['value'])} | "
                 f"{side(r['cpp'])} | {side(r['rust'])} | {r['parity']}{' (bloquant)' if r['blocking'] else ''} | {_md_escape(r['note'])} |")
    L += ["", "### Options non prises en charge par un moteur", ""]
    for u in res.get("unsupported", []):
        L.append(f"- `{u['option']}` = {_md_escape(u['value'])} — **{u['engine']}** : {u['status']}, {_md_escape(u['detail'])} ({u['parity']}{', bloquant' if u['blocking'] else ''}).")
    L += ["", "### Binaires", "", "| Moteur | Chemin | sha256 | Date | Version |", "|---|---|---|---|---|"]
    vers = (res.get("qa") or {}).get("versions") or {}
    for e, bi in res["binaries"].items():
        ver = vers.get("cpp_version_output") if e == "cpp" else f"/health : {vers.get('rust_self_reported')}"
        L.append(f"| {e} | `{_rel(bi['path'])}` | `{str(bi.get('sha256'))[:16]}…` | {bi.get('mtime')} | {_md_escape(ver or '—')} |")
    sh = res.get("shared_core_libs") or {}
    if sh:
        L.append("")
        L.append(f"Bibliothèques de calcul communes ({', '.join(sh.get('common') or [])}) : mêmes fichiers résolus = {fr(sh.get('identical'))}.")
    L += ["", "## 3. Résultats détaillés", "", "### Métriques par requête (médianes, IQR, répétitions)", ""]
    L += ["| Métrique | T | Médiane A [IQR] | Médiane B [IQR] | B/A − 1 [IC95 %] | p bootstrap | Verdict | Médianes A par rép. | Médianes B par rép. |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in summ.get("request_metrics", []):
        pr = r.get("per_rep_medians") or {}
        L.append(f"| {r['label']} | {_tkey(r['temperature'])} | {fr(r['median_a'])} [{fr(r['q25_a'])} ; {fr(r['q75_a'])}] | "
                 f"{fr(r['median_b'])} [{fr(r['q25_b'])} ; {fr(r['q75_b'])}] | {fmt_effect(r)} | {fr(r.get('p_boot'), 4)} | {fmt_verdict(r)} | "
                 f"{', '.join(fr(x) for x in pr.get(A, []))} | {', '.join(fr(x) for x in pr.get(B, []))} |")
    L += ["", "### Métriques par cellule (une valeur par serveur lancé)", ""]
    L += ["| Métrique | T | Paires | Médiane A | Médiane B | Effet B vs A [IC95 %] | Verdict | Valeurs A | Valeurs B |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in summ.get("cell_metrics", []):
        tlabel = "toutes" if r.get("temperature") is None else _tkey(r["temperature"])
        vals = r.get("values") or []
        L.append(f"| {r['label']} | {tlabel} | {r['n_pairs']} | {fr(r['median_a'])} | {fr(r['median_b'])} | {fmt_effect(r)} | "
                 f"{fmt_verdict(r)} | {', '.join(fr(v['a'], 1) for v in vals)} | {', '.join(fr(v['b'], 1) for v in vals)} |")
    L += ["", "### Écarts par prompt (latence murale, médiane des répétitions)", ""]
    for r in summ.get("request_metrics", []):
        if r["metric"] != "wall_s":
            continue
        L += [f"T={_tkey(r['temperature'])} :", "", "| Prompt | Médiane A (s) | Médiane B (s) | B/A − 1 |", "|---|---|---|---|"]
        for pp in r.get("per_prompt", []):
            L.append(f"| `{pp['prompt_id']}` | {fr(pp['median_a'])} | {fr(pp['median_b'])} | {frpct(pp['rel'])} |")
        L.append("")
    L += ["## 4. Mémoire, CPU et GPU", ""]
    L.append("- **RSS** (proc_pid_rusage, échantillonné toutes les "
             f"{fr(res['options']['sample_interval_s'], 1)} s, somme routeur + enfants pour le C++) : inclut les pages résidentes des poids projetés (mmap).")
    L.append("- **footprint** (`footprint -t`, dédupliqué entre processus) : résident total = sale (hors swap) + propre + récupérable ; "
             "la catégorie « mapped file » contient les poids GGUF.")
    L.append("- **vmmap -summary** : colonne RESIDENT de la ligne TOTAL, sommée sur les processus (sans déduplication).")
    L.append("- **phys_footprint** : mémoire facturée par le noyau, poids projetés EXCLUS (métrique de l'ancien rapport, rappelée pour comparaison).")
    L.append("- **GPU** : `ioreg` IOAccelerator « In use system memory » moins sa valeur avant démarrage (compteur global) ; temps GPU par processus (AGXDeviceUserClient.accumulatedGPUTime).")
    L += ["", "| Cellule | Moteur | Rép. | T | RSS max (MiB) | footprint résident (MiB) | dont mapped file (MiB) | vmmap résident (MiB) | phys_footprint max (MiB) | GPU in use Δ (MiB) | CPU prompts (s) | CPU ms/token | GPU ms/token | Démarrage (s) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res.get("cells", []):
        m = c.get("metrics") or {}
        L.append(f"| {c['cell_index']} | {c['engine']} | {c['rep']} | {_tkey(c['temperature'])} | {fr(m.get('rss_max_mib'), 0)} | "
                 f"{fr(m.get('footprint_resident_end_mib'), 0)} | {fr(m.get('footprint_mapped_file_end_mib'), 0)} | {fr(m.get('vmmap_resident_end_mib'), 0)} | "
                 f"{fr(m.get('phys_footprint_max_mib'), 0)} | {fr(m.get('gpu_in_use_delta_mib'), 0)} | {fr(m.get('cpu_s_prompts'))} | "
                 f"{fr(m.get('cpu_ms_per_token'), 3)} | {fr(m.get('gpu_ms_per_token'), 3)} | {fr(m.get('cold_start_s'), 1)} |"
                 + (f" ⛔ {_md_escape(c['fatal'])}" if c.get("fatal") else ""))
    L += ["", "## 5. Parité des sorties", ""]
    L += ["| T | Paires | Texte identique | Tokens de prompt égaux | 1re divergence médiane (token) | Distance d'édition moyenne | Parité attendue |",
          "|---|---|---|---|---|---|---|"]
    for pt in par.get("per_temperature", []):
        L.append(f"| {_tkey(pt['temperature'])} | {pt['n_pairs']} | {frrate(pt['exact_text_rate'])} | "
                 f"{frrate(pt['prompt_tokens_equal_rate'])} | "
                 f"{fr(pt['median_first_divergence_token'], 0)} | {fr(pt['mean_edit_distance_norm'], 3)} | "
                 f"{'oui (glouton)' if pt['parity_expected'] else 'non (générateurs aléatoires différents)'} |")
    sc = par.get("self_consistency_rate") or {}
    L.append("")
    L.append("Auto-cohérence (même moteur, mêmes sorties sur toutes les répétitions) : " +
             " ; ".join(f"{e} " + ", ".join(f"T={k} : {frrate(v)}" for k, v in d.items()) for e, d in sc.items()) + ".")
    if res.get("spec"):
        L += ["", "## 6. Décodage spéculatif (première exposition)", "", "| Moteur | T | Tokens proposés | Acceptés | Taux | Taux par répétition |", "|---|---|---|---|---|---|"]
        for e, d in res["spec"].items():
            for tk, v in d.items():
                L.append(f"| {e} | {tk} | {fr(v['drafted'])} | {fr(v['accepted'])} | {frrate(v['rate'])} | "
                         f"{', '.join(frrate(x['rate']) for x in v['per_rep'])} |")
    qa = res.get("qa") or {}
    L += ["", "## 7. Contrôles qualité", ""]
    L.append(f"- Machine : {_md_escape((qa.get('host') or {}).get('cpu'))}, {fr(((qa.get('host') or {}).get('mem_bytes') or 0) / GIB, 0)} Gio, macOS {(qa.get('host') or {}).get('os')} ; git `{(qa.get('git') or {}).get('sha')}` ({(qa.get('git') or {}).get('dirty_entries')} entrées non commitées).")
    L.append(f"- Même fichier de poids projeté par les deux moteurs (lsof) : {fr(qa.get('same_model_file'))}.")
    L.append(f"- Configuration effective lue dans les journaux : {len(qa.get('observed_config_mismatches') or [])} cellule(s) avec écart."
             + ("" if not qa.get("observed_config_mismatches") else " Détail : " + _md_escape(json.dumps(qa["observed_config_mismatches"], ensure_ascii=False)[:600])))
    L.append(f"- Contention (autres moteurs actifs) : {len(qa.get('contention') or [])} cellule(s) ; autres processus lourds au départ : {len(qa.get('other_heavy_processes') or [])}.")
    L.append(f"- Mémoire GPU résiduelle max après refroidissement : {fr(qa.get('gpu_residual_after_cooldown_mib_max'), 0)} MiB ; "
             f"disque libre au départ : {fr(qa.get('disk_free_gb_start'), 1)} Gio ; swap {fr(qa.get('swap_used_mib_start'), 0)} → {fr(qa.get('swap_used_mib_end'), 0)} MiB.")
    L.append(f"- État thermique : début « {_md_escape(qa.get('thermal_start') or '—')} », fin « {_md_escape(qa.get('thermal_end') or '—')} ».")
    if qa.get("fatal_cells"):
        L.append(f"- Cellules en échec : {_md_escape(json.dumps(qa['fatal_cells'], ensure_ascii=False))}.")
    for wmsg in (res.get("warnings") or []) + (qa.get("warnings") or []):
        L.append(f"- ⚠ {_md_escape(wmsg)}")
    L.append("")
    return "\n".join(L)


def write_outputs(results: Dict[str, Any], json_path: Path, report_path: Path, index: bool = True) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    report_path.write_text(render_report(results, report_path, json_path), encoding="utf-8")
    if index:
        subprocess.run([str(REPO_ROOT / ".venv" / "bin" / "python"), "build_rapport_index.py"], cwd=REPO_ROOT, check=False)
        idx = REPO_ROOT / "_rapport_index.md"
        if idx.exists():
            ok = report_path.name in idx.read_text(encoding="utf-8")
            print("✓ Rapport indexé dans _rapport_index.md" if ok else "⚠ Rapport absent de _rapport_index.md")


# ------------------------------------------------------------------------------------------------
# Interface en ligne de commande
# ------------------------------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gemma4:26b-a4b", help="nom de modèle (résolu comme llama_server_manager)")
    src = ap.add_argument_group("prompts")
    src.add_argument("--suite", default=None, help="suite du harnais (moa_lab.load_suite), ex. dev42")
    src.add_argument("--prompts-file", default=None, help=".jsonl (id, instruction|prompt), .json (liste) ou .txt (1 par ligne)")
    src.add_argument("--limit", type=int, default=None, help="N premiers prompts de la suite")
    src.add_argument("--suite-seed", type=int, default=42)
    src.add_argument("--allow-holdout", action="store_true", help="autoriser une suite holdout (déconseillé, règle G3)")
    ap.add_argument("--reps", type=int, default=5, help="répétitions (défaut 5)")
    ap.add_argument("--temperature", type=float, nargs="+", default=[0.0, 0.2], help="températures (défaut 0.0 0.2)")
    ap.add_argument("--seed", type=int, default=None, help="graine de l'échantillonneur (défaut 42)")
    ap.add_argument("--max-tokens", type=int, default=None, help="tokens générés au plus (défaut 512)")
    ap.add_argument("--spec", choices=SPEC_CHOICES, default=None, help="décodage spéculatif identique sur les deux moteurs (défaut off)")
    ap.add_argument("--engines", default="cpp,rust", help="A,B dans cet ordre (défaut cpp,rust : différences rust − cpp)")
    ap.add_argument("--port", type=int, default=None, help="port HTTP des serveurs testés (défaut 8099)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="surcharger une clé de la configuration unique (répétable)")
    ap.add_argument("--cpp-bin", default=str(CPP_BIN_DEFAULT))
    ap.add_argument("--rust-bin", default=str(RUST_BIN_DEFAULT))
    ap.add_argument("--out", default=None, help="JSON de résultats (préfixé YYYY-MM-DD_HHMM_ si besoin) ; rapport .md à côté")
    ap.add_argument("--work-dir", default=None, help="journaux serveur et échantillons (défaut work/engine_ab/<horodatage>_<sujet>)")
    ap.add_argument("--resume", default=None, help="reprendre un run interrompu depuis son dossier de travail")
    ap.add_argument("--report-from", default=None, help="régénérer le rapport Markdown depuis un JSON de résultats")
    ap.add_argument("--dry-run", action="store_true", help="afficher commandes, parité et ordre sans rien démarrer")
    ap.add_argument("--allow-asymmetric", action="store_true", help="comparer malgré des options asymétriques (publiées)")
    ap.add_argument("--allow-contention", action="store_true", help="tolérer d'autres llama-server actifs (mesures non comparables)")
    ap.add_argument("--allow-substitution", action="store_true", help="tolérer un modèle résolu par substitution")
    ap.add_argument("--allow-stale-binary", action="store_true", help="tolérer un binaire Rust plus ancien que ses sources")
    ap.add_argument("--cooldown-s", type=float, default=10.0)
    ap.add_argument("--startup-timeout-s", type=float, default=300.0)
    ap.add_argument("--request-timeout-s", type=float, default=900.0)
    ap.add_argument("--warmup-max-tokens", type=int, default=16)
    ap.add_argument("--sample-interval-s", type=float, default=0.5)
    ap.add_argument("--no-heavy-memory", action="store_true", help="sans footprint/vmmap (instantanés plus lents)")
    ap.add_argument("--qos", choices=("boost", "none"), default="boost", help="taskpolicy -B -t 0 -l 0 sur NOS processus (comme la production)")
    ap.add_argument("--no-prime-page-cache", dest="prime_page_cache", action="store_false", help="ne pas lire le GGUF une fois avant la 1re cellule")
    ap.add_argument("--no-caffeinate", dest="caffeinate", action="store_false")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--boot-seed", type=int, default=12345)
    ap.add_argument("--eta-tps", type=float, default=45.0, help="débit supposé pour l'estimation de durée")
    ap.add_argument("--no-index", action="store_true", help="ne pas lancer build_rapport_index.py")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None, deps: Optional[Dict[str, Any]] = None) -> int:
    args = parse_args(argv)
    deps = deps or {}
    if args.report_from:
        jp = _abs(args.report_from)
        res = json.loads(jp.read_text(encoding="utf-8"))
        rp = jp.with_suffix(".md")
        rp.write_text(render_report(res, rp, jp), encoding="utf-8")
        print(f"✓ Rapport régénéré : {_rel(rp)}")
        if not args.no_index:
            subprocess.run([str(REPO_ROOT / ".venv" / "bin" / "python"), "build_rapport_index.py"], cwd=REPO_ROOT, check=False)
        return 0
    if args.suite is None and args.prompts_file is None:
        args.suite = "dev42"
    probe = deps.get("probe") or MacSystemProbe()
    try:
        plan = build_plan(args, probe, deps)
    except UsageError as e:
        print(f"⛔ {e}", file=sys.stderr)
        return 2
    print_plan(plan, probe)
    if args.dry_run:
        print("\nAucun processus démarré (--dry-run).")
        return 2 if plan["refusals"] else 0
    if plan["refusals"]:
        print("\n⛔ Run refusé (voir ci-dessus).", file=sys.stderr)
        return 2
    launcher = deps.get("launcher") or SubprocessLauncher()
    http = deps.get("http") or HttpClient(plan["config"]["host"], plan["config"]["port"])
    runner = EngineABRunner(plan, launcher, http, probe, sleep=deps.get("sleep", time.sleep),
                            log=deps.get("log", lambda s: print(f"{dt.datetime.now():%H:%M:%S} {s}", flush=True)))
    try:
        results = runner.run()
    except UsageError as e:
        print(f"⛔ {e}", file=sys.stderr)
        return 2
    jp, rp = Path(plan["paths"]["results_json"]), Path(plan["paths"]["report_md"])
    write_outputs(results, jp, rp, index=not args.no_index)
    print(f"✓ JSON : {_rel(jp)}\n✓ Rapport : {_rel(rp)}")
    for r in results["summary"]["request_metrics"] + results["summary"]["cell_metrics"]:
        if r.get("primary") and r.get("temperature") is not None:
            print(f"  {r['label']} T={_tkey(r['temperature'])} : {fmt_effect(r)} → {VERDICT_FR.get(r['verdict'], r['verdict'])}")
    return 0 if results["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
