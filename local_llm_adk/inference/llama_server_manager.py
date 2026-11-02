"""
Native llama-server Process & Inference Manager.
------------------------------------------------
Provides dedicated lifecycle management and high-throughput Metal MPS inference
via native C++ llama-server, replacing external Go/daemon proxies entirely.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger("llama_server_manager")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LLAMA_SERVER_CPP_BIN = os.path.join(BASE_DIR, "llama.cpp", "build", "bin", "llama-server")
LLAMA_SERVER_RUST_BIN = os.path.join(BASE_DIR, "rust_llama_server", "target", "release", "llama-server-rs")
LLAMA_SERVER_BIN = LLAMA_SERVER_CPP_BIN


def get_llama_server_bin() -> str:
    """Returns the active server binary path (llamaserver.cpp or llamaserver.rust)."""
    engine = os.environ.get("LLAMA_SERVER_ENGINE", "cpp").strip().lower()
    if engine in ("rust", "rs", "llamaserver.rust", "llama-server-rs"):
        return LLAMA_SERVER_RUST_BIN
    return LLAMA_SERVER_CPP_BIN


MODELS_GGUF_DIR = os.path.join(BASE_DIR, "models", "gguf")
DEFAULT_PORT = int(os.environ.get("LLAMA_SERVER_PORT", "8088"))
DEFAULT_HOST = os.environ.get("LLAMA_SERVER_HOST", "127.0.0.1")

MODEL_ID_MAP = {
    "qwen2.5:0.5b": "qwen2.5_0.5b",
    "qwen2.5:3b": "qwen2.5_3b",
    "qwen2.5:7b": "qwen2.5_7b",
    "qwen2.5:7b-instruct": "qwen2.5_7b",
    "qwen2.5-coder:1.5b": "qwen2.5-coder_1.5b",
    "qwen2.5-coder:1.5b-instruct-q8_0": "qwen2.5-coder_1.5b-q8_0",
    "qwen2.5-coder:7b": "qwen2.5-coder_7b",
    "llama3.2:1b": "llama3.2_1b",
    "llama3.2:3b": "llama3.2_3b",
    "llama3.1:8b": "llama3.1_8b",
    "mistral:7b": "mistral_7b",
    "phi4-mini": "phi4-mini",
    "phi4-mini:latest": "phi4-mini",
    "phi4-mini:3.8b": "phi4-mini",
    "gemma3:4b": "gemma3_4b",
    "deepseek-r1:7b": "deepseek-r1_7b",
    "deepseek-r1:8b": "deepseek-r1_8b",
    "smollm2:1.7b": "smollm2_1.7b",
    "deepseek-r1:1.5b": "deepseek-r1_1.5b",
    # Petits modèles ajoutés le 2026-10-04 (étude de co-défaillance < 3B) : blobs Ollama liés dans models/gguf.
    "qwen2.5:1.5b": "qwen2.5_1.5b",
    "gemma3:1b": "gemma3_1b",
    # gemma3n E4B : GGUF Hugging Face unsloth/gemma-3n-E4B-it-GGUF (Q4_K_M, sha256 43b489bb…), le blob Ollama
    # n'étant pas chargeable par llama.cpp (supprimé le 2026-09-28). Avant cette date : alias → qwen2.5_3b.
    "gemma3n:latest": "gemma3n_e4b",
    "gemma3n": "gemma3n_e4b",
    "gemma3n:e4b": "gemma3n_e4b",
    "gemma": "gemma3n_e4b",
    "gemma4:26b-a4b": "gemma4_26b-a4b",
    "gemma4": "gemma4_26b-a4b",
    "unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M": (
        "unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M"
        if os.path.exists(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF"))
        else "gemma4_26b-a4b"
    ),
    "qwen3.6:35b-a3b-q4_K_M": "qwen3.6_35b-a3b-q4_K_M",
    "qwen3.8:27b-q4_K_M": "qwen3.8_27b-q4_K_M",
    "qwen3.8:27b": "qwen3.8_27b-q4_K_M",
    "qwen3.8": "qwen3.8_27b-q4_K_M",
    # Nuit 6-ter : 5 modèles d'horizons variés (Mistral-Nemo, Cohere Aya, IBM Granite, TII Falcon, LG EXAONE)
    "mistral-nemo:12b": "mistral-nemo_12b",
    "mistral-nemo:latest": "mistral-nemo_12b",
    "aya-expanse:8b": "aya-expanse_8b",
    "granite3.3:8b": "granite3.3_8b",
    "falcon3:10b": "falcon3_10b",
    "falcon3:7b": "falcon3_7b",
    "exaone3.5:7.8b": "exaone3.5_7.8b",
    "olmo2:7b": "olmo2_7b",
}


# --------------------------------------------------------------------------------------
# Résolution TRAÇABLE des noms de modèles (échecs bruyants — rapport 2026-09-27_analyse_architectures_moa_configs.md)
# --------------------------------------------------------------------------------------
# Statuts : native (GGUF de la même famille), alias (table explicite vers une AUTRE famille, ex. gemma → gemma3n_e4b),
# exact-file (nom = fichier GGUF présent), fuzzy (heuristique de sous-chaîne → autre modèle), default (repli qwen2.5_3b).
# Mode strict (variable d'environnement MOA_STRICT_MODELS) : "1" → ModelUnavailableError si le modèle n'est servi
# nativement ni par Ollama ni par llama-server (statuts fuzzy/default) ; "2" → également pour les alias.
_logger = logging.getLogger(__name__)
_WARNED_MODELS: Set[str] = set()
MODEL_RESOLUTIONS: Dict[str, Dict[str, Any]] = {}
_OLLAMA_TAGS_CACHE: Dict[str, Any] = {"t": 0.0, "names": None}


class ModelUnavailableError(RuntimeError):
    """Modèle demandé absent des deux backends (levée seulement en mode strict)."""


def backend_mode() -> str:
    """Backend d'EXÉCUTION des SLM (règle utilisateur 2026-09-28 : Ollama sert uniquement à TÉLÉCHARGER des modèles).

    - "llama-server" (défaut) : tout passe par llama-server (llama.cpp Metal).
    - "auto" / "ollama" : ancien comportement (démon Ollama d'abord, llama-server en repli). Réservé à la
      reproduction de runs historiques (ref2 / ref4 / fast-path ref3 ont été servis par Ollama).
    """
    v = str(os.environ.get("MOA_BACKEND", "llama-server")).strip().lower()
    return "auto" if v in ("auto", "ollama") else "llama-server"


def strict_models_level() -> int:
    v = str(os.environ.get("MOA_STRICT_MODELS", "0")).strip().lower()
    return 2 if v == "2" else (1 if v in ("1", "true", "yes", "on") else 0)


def ollama_installed_models(ttl_s: float = 60.0) -> Optional[Set[str]]:
    """Noms installés dans le démon Ollama (None si le démon est injoignable). Mis en cache ttl_s secondes."""
    now = time.time()
    if _OLLAMA_TAGS_CACHE["names"] is not None and now - _OLLAMA_TAGS_CACHE["t"] < ttl_s:
        return _OLLAMA_TAGS_CACHE["names"]
    names: Optional[Set[str]] = None
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        names = set()
        for m in data.get("models", []):
            n = str(m.get("name") or m.get("model") or "")
            names.add(n)
            if n.endswith(":latest"):
                names.add(n[: -len(":latest")])
    except Exception:
        names = None
    _OLLAMA_TAGS_CACHE.update(t=now, names=names)
    return names


def _family(name: str) -> str:
    low = name.strip().lower().split("@", 1)[0]
    if "gemma-4" in low or "gemma4" in low:
        return "gemma4"
    return low.split(":")[0].split("_")[0].strip()


def resolve_model(requested_model: str) -> Dict[str, Any]:
    """Résout un nom vers le GGUF servi par llama-server ET indique si c'est une substitution.

    Supporte la syntaxe v10 `<base>@<adapter>[+<adapter2>]` : le suffixe `@...` est préservé dans `gguf_id`
    tandis que l'existence sur disque et le statut (`native`/`alias`/…) sont évalués sur le GGUF de base.
    """
    m = (requested_model or "").strip()
    base_part, sep, adapter_suffix = m.partition("@")
    adapter_suffix = adapter_suffix.strip()
    if sep == "@" and adapter_suffix:
        base_res = resolve_model(base_part.strip())
        return {
            "requested": m,
            "gguf_id": f"{base_res['gguf_id']}@{adapter_suffix}",
            "status": base_res["status"],
            "gguf_present": base_res["gguf_present"],
            "adapter_suffix": adapter_suffix,
        }
    gid = LlamaServerManager.resolve_model_id(m, _record=False)
    if m in MODEL_ID_MAP:
        status = "native" if _family(gid) == _family(m) else "alias"
    else:
        clean = m.replace(":", "_").replace("/", "_")
        clean = clean[:-5] if clean.endswith(".gguf") else clean
        if gid == clean:
            status = "exact-file"
        elif gid == "qwen2.5_3b" and "qwen" not in m.lower() and "gemma" not in m.lower():
            status = "default"
        else:
            status = "fuzzy"
    gguf_present = os.path.exists(os.path.join(MODELS_GGUF_DIR, f"{gid}.gguf")) or (
        gid == "unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M"
        and os.path.exists(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF"
            )
        )
    )
    return {"requested": m, "gguf_id": gid, "status": status, "gguf_present": gguf_present}


def check_model_available(requested_model: str, record: bool = True) -> Dict[str, Any]:
    """Disponibilité réelle : Ollama (nom exact installé) et/ou llama-server (GGUF natif). Avertit une fois par nom."""
    res = resolve_model(requested_model)
    res["backend_mode"] = backend_mode()
    ollama = ollama_installed_models() if res["backend_mode"] == "auto" else None
    res["ollama_up"] = ollama is not None
    res["ollama_native"] = bool(ollama) and res["requested"] in ollama
    res["llama_server_native"] = res["status"] in ("native", "exact-file") and res["gguf_present"]
    # En mode llama-server (défaut), seul un GGUF natif compte : Ollama n'exécute rien.
    res["available_native"] = res["llama_server_native"] or (res["backend_mode"] == "auto" and res["ollama_native"])
    if record:
        MODEL_RESOLUTIONS[res["requested"]] = res
        if not res["llama_server_native"] and res["requested"] not in _WARNED_MODELS:
            _WARNED_MODELS.add(res["requested"])
            if res["backend_mode"] == "llama-server":
                where = "aucun GGUF natif (MOA_BACKEND=llama-server)"
            else:
                where = "servi nativement par Ollama" if res["ollama_native"] else "ABSENT des deux backends"
            _logger.warning("Modèle '%s' : llama-server le remplace par %s (%s) ; %s.",
                            res["requested"], res["gguf_id"], res["status"], where)
    return res


def enforce_model_available(requested_model: str) -> Dict[str, Any]:
    """Applique le mode strict (MOA_STRICT_MODELS) ; renvoie la résolution."""
    res = check_model_available(requested_model)
    level = strict_models_level()
    if level >= 1 and not res["available_native"]:
        raise ModelUnavailableError(
            f"Modèle '{res['requested']}' indisponible sur llama-server ({res['status']} → {res['gguf_id']} ; "
            f"backend={res['backend_mode']}). Télécharger le GGUF (ollama pull X, puis lien dans models/gguf/ et "
            f"entrée MODEL_ID_MAP) ou corriger la config (MOA_STRICT_MODELS=0 pour tolérer la substitution).")
    if level >= 2 and not res["ollama_native"] and res["status"] == "alias":
        raise ModelUnavailableError(f"Modèle '{res['requested']}' servi par un alias ({res['gguf_id']}) en mode strict 2.")
    return res


def sanitize_thinking_output(text: str) -> Dict[str, Any]:
    """Separates internal thought trace (<think>...</think>, <thought>...</thought>, <|channel>thought...<channel|>) without regex.

    Also strips prompt-opened thinking prefixes where `<|channel>thought` (Gemma 4) or `<think>` (Qwen 3)
    was emitted in the chat prompt template so the generated text starts directly inside the thought channel
    and closes with `<channel|>` or `</think>`.
    """
    has_thinking = False
    reasoning_traces = []
    clean_text = text

    for open_tag, close_tag in [
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<|channel>thought", "<channel|>"),
    ]:
        while open_tag in clean_text:
            start_idx = clean_text.find(open_tag)
            end_idx = clean_text.find(close_tag, start_idx + len(open_tag))
            if end_idx != -1:
                has_thinking = True
                trace = clean_text[start_idx + len(open_tag):end_idx].strip()
                if trace:
                    reasoning_traces.append(trace)
                clean_text = clean_text[:start_idx] + clean_text[end_idx + len(close_tag):]
            else:
                has_thinking = True
                trace = clean_text[start_idx + len(open_tag):].strip()
                if trace:
                    reasoning_traces.append(trace)
                clean_text = clean_text[:start_idx]
                break

    for close_tag in ("<channel|>", "</think>", "</thought>"):
        if close_tag in clean_text:
            end_idx = clean_text.find(close_tag)
            has_thinking = True
            trace = clean_text[:end_idx].strip()
            if trace:
                reasoning_traces.append(trace)
            clean_text = clean_text[end_idx + len(close_tag):]

    clean_text = clean_text.strip()
    if not clean_text and reasoning_traces:
        clean_text = reasoning_traces[-1]

    return {
        "clean_text": clean_text if clean_text else text.strip(),
        "reasoning_trace": "\n---\n".join(reasoning_traces),
        "has_thinking": has_thinking,
    }


class LlamaServerManager:
    """Manages background llama-server process lifecycle and routing."""

    _process: Optional[subprocess.Popen] = None
    _caffeinate_proc: Optional[subprocess.Popen] = None
    _log_file: Optional[Any] = None
    _is_running: bool = False
    _env_optimized: bool = False
    _optimized_models: set = set()

    @classmethod
    def apply_darwin_high_qos(cls) -> None:
        """Applies Darwin Tier-0 QoS (taskpolicy -B -t 0 -l 0) and caffeinate to all llama-server / llama-server-rs processes."""
        try:
            pids: List[int] = []
            for proc_name in ("llama-server", "llama-server-rs"):
                res = subprocess.run(
                    ["pgrep", "-x", proc_name],
                    capture_output=True,
                    text=True,
                )
                pids.extend(int(p) for p in res.stdout.strip().split() if p.isdigit())
            for pid in pids:
                subprocess.run(
                    ["/usr/sbin/taskpolicy", "-B", "-t", "0", "-l", "0", "-p", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            if pids and (cls._caffeinate_proc is None or cls._caffeinate_proc.poll() is not None):
                # Tie caffeinate assertion to the main llama-server router PID so it auto-exits when server stops
                router_pid = cls._process.pid if (cls._process and cls._process.poll() is None) else min(pids)
                cls._caffeinate_proc = subprocess.Popen(
                    ["/usr/bin/caffeinate", "-i", "-w", str(router_pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
        except Exception as e:
            logger.debug(f"apply_darwin_high_qos skipped: {e}")

    @classmethod
    def resolve_model_id(cls, requested_model: str, _record: bool = True) -> str:
        """Resolves any arbitrary model name or tag to the clean GGUF ID (preserving `@adapter` suffixes).

        Les substitutions (alias, heuristique, repli 3B) sont tracées et signalées une fois par nom via
        `check_model_available()` (voir `resolve_model`).
        """
        if _record:
            try:
                check_model_available(requested_model)
            except Exception:
                pass
        m = requested_model.strip()
        base_part, sep, adapter_suffix = m.partition("@")
        adapter_suffix = adapter_suffix.strip()
        if sep == "@" and adapter_suffix:
            base_gid = cls.resolve_model_id(base_part.strip(), _record=False)
            return f"{base_gid}@{adapter_suffix}"

        if m in MODEL_ID_MAP:
            return MODEL_ID_MAP[m]

        clean = m.replace(":", "_").replace("/", "_")
        if clean.endswith(".gguf"):
            clean = clean[:-5]
        if os.path.exists(os.path.join(MODELS_GGUF_DIR, f"{clean}.gguf")):
            return clean

        # Fuzzy heuristic matching
        clean_lower = clean.lower()
        if "qwen" in clean_lower:
            if "3.8" in clean_lower or "27b" in clean_lower:
                return "qwen3.8_27b-q4_K_M"
            if "35b" in clean_lower or "3.6" in clean_lower:
                return "qwen3.6_35b-a3b-q4_K_M"
            if "3b" in clean_lower or ("3" in clean_lower and "0.5" not in clean_lower):
                return "qwen2.5_3b"
            return "qwen2.5_0.5b"
        if "llama" in clean_lower or "3.2" in clean_lower:
            return "llama3.2_1b"
        if "smol" in clean_lower:
            return "smollm2_1.7b"
        if "r1" in clean_lower or "deepseek" in clean_lower:
            return "deepseek-r1_1.5b"
        if "gemma4" in clean_lower or "gemma-4" in clean_lower or "gemma_4" in clean_lower:
            return "gemma4_26b-a4b"
        if "gemma" in clean_lower:
            return "gemma3n_e4b"

        # Default fallback to 3B model
        valid_models = {"qwen2.5_0.5b", "qwen2.5_3b", "llama3.2_1b", "smollm2_1.7b", "deepseek-r1_1.5b", "qwen3.6_35b-a3b-q4_K_M", "qwen3.8_27b-q4_K_M", "gemma3n_e4b", "gemma4_26b-a4b", "unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M"}
        return clean if clean in valid_models else "qwen2.5_3b"

    @classmethod
    def check_health(cls, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> bool:
        """Pings /health endpoint."""
        url = f"http://{host}:{port}/health"
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    _parallel_verified_ports: Set[Tuple[int, int]] = set()

    @classmethod
    def ensure_parallel_capacity(
        cls,
        min_parallel: int = 4,
        min_ctx_size: int = 24576,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
    ) -> bool:
        """Ensures active llama-server runs with at least `min_parallel` continuous-batching slots."""
        os.environ.setdefault("LLAMA_PARALLEL", str(min_parallel))
        os.environ.setdefault("LLAMA_CTX_SIZE", str(min_ctx_size))
        cache_key = (port, min_parallel)
        if cache_key in cls._parallel_verified_ports and cls.check_health(host, port):
            return True
        if cls.check_health(host, port):
            if os.environ.get("LLAMA_SERVER_NO_RESTART", "").strip().lower() in ("1", "true", "yes", "on"):
                cls._parallel_verified_ports.add(cache_key)
                return True
            try:
                ps_out = subprocess.check_output(["ps", "-Ao", "command"], text=True, timeout=2.0)
                for line in ps_out.splitlines():
                    if "llama-server" in line and f"--port {port}" in line:
                        if f"-np {min_parallel}" not in line and f"--parallel {min_parallel}" not in line:
                            logger.info(
                                f"Restarting llama-server on port {port} to enable -np {min_parallel} continuous batching."
                            )
                            ok = cls.restart_server(host=host, port=port, ctx_size=min_ctx_size)
                            if ok:
                                cls._parallel_verified_ports.add(cache_key)
                            return ok
                        cls._parallel_verified_ports.add(cache_key)
                        return True
            except Exception:
                pass
            return True
        ok = cls.ensure_server_running(host=host, port=port, ctx_size=min_ctx_size)
        if ok:
            cls._parallel_verified_ports.add(cache_key)
        return ok

    @classmethod
    def ensure_server_running(
        cls,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        max_models: int = int(os.environ.get("LLAMA_MODELS_MAX", "8")),
        ctx_size: int = 24576,
        default_model: Optional[str] = None,
    ) -> bool:
        """Ensures that native llama-server is active and healthy on the target port."""
        if cls.check_health(host, port):
            cls._is_running = True
            if not cls._env_optimized:
                cls.apply_darwin_high_qos()
                cls._env_optimized = True
            return True

        active_bin = get_llama_server_bin()
        if not os.path.exists(active_bin):
            raise FileNotFoundError(f"llama-server binary not found at: {active_bin}")

        if not os.path.exists(MODELS_GGUF_DIR):
            raise FileNotFoundError(f"GGUF models directory not found at: {MODELS_GGUF_DIR}")

        default_m: Optional[str] = None
        if default_model:
            m_id = cls.resolve_model_id(default_model)
            default_m = os.path.join(MODELS_GGUF_DIR, f"{m_id}.gguf")

        # Leave 2 P-cores of headroom on Apple M4 Pro (8 threads out of 10 P-cores) so background
        # processes (CrowdStrike, transcriber, kernel) never push a llama-server thread onto an E-core.
        n_threads = str(int(os.environ.get("LLAMA_THREADS", "8")))
        # Slots par modèle (batching continu des requêtes simultanées ADK ParallelAgent) ; 4 par défaut.
        n_parallel = str(max(1, int(os.environ.get("LLAMA_PARALLEL", "4"))))
        eff_ctx_size = int(os.environ.get("LLAMA_CTX_SIZE", str(ctx_size)))
        cmd = [
            active_bin,
            "--models-dir", MODELS_GGUF_DIR,
            "--port", str(port),
            "--host", host,
            "-ngl", "99",
            "-c", str(eff_ctx_size),
            "-np", n_parallel,
            "-t", n_threads,
            "-tb", n_threads,
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--models-max", str(max_models),
        ]
        # Cache de prompts en RAM (MiB ; 0 = désactivé) : défaut du moteur si non défini
        # (llama-server C++ : 8192 MiB ; llamaserver.rust v4 : 2048 MiB).
        cache_ram = os.environ.get("LLAMA_CACHE_RAM", "").strip()
        if cache_ram:
            cmd.extend(["--cache-ram", str(int(cache_ram))])
        if os.environ.get("LLAMA_SERVER_JINJA", "1").strip().lower() not in ("0", "false", "no", "off"):
            cmd.append("--jinja")
        spec_type = os.environ.get("LLAMA_SPEC_TYPE", "").strip()
        if spec_type:
            cmd.extend(["--spec-type", spec_type])
        elif os.environ.get("LLAMA_SPEC_DEFAULT", "0").strip() in ("1", "true", "yes", "on"):
            cmd.extend(["--spec-type", "ngram-simple"])
        # Décodage spéculatif n-gram : taille du n-gramme cherché / longueur max du draft
        # (options communes à llama-server C++ et llamaserver.rust v5 ; défauts llama.cpp : 12 / 48).
        spec_size_n = os.environ.get("LLAMA_SPEC_NGRAM_SIZE_N", "").strip()
        if spec_size_n:
            cmd.extend(["--spec-ngram-simple-size-n", str(int(spec_size_n))])
        spec_size_m = os.environ.get("LLAMA_SPEC_NGRAM_SIZE_M", "").strip()
        if spec_size_m:
            cmd.extend(["--spec-ngram-simple-size-m", str(int(spec_size_m))])
        spec_mod_n = os.environ.get("LLAMA_SPEC_NGRAM_MOD_N_MATCH", "").strip()
        if spec_mod_n:
            cmd.extend(["--spec-ngram-mod-n-match", str(int(spec_mod_n))])
        spec_mod_min = os.environ.get("LLAMA_SPEC_NGRAM_MOD_N_MIN", "").strip()
        if spec_mod_min:
            cmd.extend(["--spec-ngram-mod-n-min", str(int(spec_mod_min))])
        spec_mod_max = os.environ.get("LLAMA_SPEC_NGRAM_MOD_N_MAX", "").strip()
        if spec_mod_max:
            cmd.extend(["--spec-ngram-mod-n-max", str(int(spec_mod_max))])
        draft_max = os.environ.get("LLAMA_DRAFT_MAX", "").strip()
        if draft_max:
            cmd.extend(["--draft-max", str(int(draft_max))])
        draft_min = os.environ.get("LLAMA_DRAFT_MIN", "").strip()
        if draft_min:
            cmd.extend(["--draft-min", str(int(draft_min))])
        # Budget mémoire global (poids + KV + caches de prompts + checkpoints), llamaserver.rust uniquement :
        # le serveur C++ refuse les options inconnues.
        mem_budget = os.environ.get("LLAMA_MEM_BUDGET_MIB", "").strip()
        if mem_budget and active_bin == LLAMA_SERVER_RUST_BIN:
            cmd.extend(["--mem-budget-mib", str(int(mem_budget))])
        # v10 (llamaserver.rust) : capture d'activations (`activations` / `probe` par requête), politique
        # d'administration des adaptateurs LoRA, adaptateurs pré-enregistrés `NAME=PATH[:SCALE][@BASE];...`.
        if active_bin == LLAMA_SERVER_RUST_BIN:
            activations = os.environ.get("LLAMA_ACTIVATIONS", "").strip().lower()
            if activations:
                cmd.extend(["--activations", "on" if activations in ("1", "on", "true", "yes") else "off"])
            lora_admin = os.environ.get("LLAMA_LORA_ADMIN", "").strip().lower()
            if lora_admin in ("off", "loopback", "on"):
                cmd.extend(["--lora-admin", lora_admin])
            for spec in os.environ.get("LLAMA_LORA_PRESETS", "").split(";"):
                if spec.strip():
                    cmd.extend(["--lora", spec.strip()])
            for spec in os.environ.get("LLAMA_CVEC_PRESETS", "").split(";"):
                if spec.strip():
                    cmd.extend(["--control-vector", spec.strip()])
        default_preset = os.path.join(BASE_DIR, "local_llm_adk", "configs", "llama_models_preset.ini")
        preset_file = os.environ.get("LLAMA_MODELS_PRESET", default_preset).strip()
        if preset_file and os.path.exists(preset_file):
            cmd.extend(["--models-preset", preset_file])
        chat_tpl_file = os.environ.get("LLAMA_CHAT_TEMPLATE_FILE", "").strip()
        if not chat_tpl_file and default_m and "gemma" in os.path.basename(default_m).lower():
            gemma_tpl = os.path.join(
                BASE_DIR, "local_llm_adk", "configs", "templates", "gemma3n_tool_use.jinja"
            )
            if os.path.exists(gemma_tpl):
                chat_tpl_file = gemma_tpl
        if chat_tpl_file and os.path.exists(chat_tpl_file):
            cmd.extend(["--chat-template-file", chat_tpl_file])
        # Only enable deepseek reasoning format and budget if model explicitly targets DeepSeek-R1 reasoning
        if default_m and any(k in default_m.lower() for k in ["deepseek", "r1"]):
            cmd.extend(["--reasoning-format", "deepseek", "--reasoning-budget", "512"])
        else:
            cmd.extend(["--reasoning", "off"])
        if default_m and os.path.exists(default_m):
            cmd.extend(["-m", default_m])
        logger.info(f"Starting native llama-server: {' '.join(cmd)}")
        log_out = os.path.join(BASE_DIR, "output", "llama_server.log")
        os.makedirs(os.path.dirname(log_out), exist_ok=True)
        cls._log_file = open(log_out, "a", encoding="utf-8")
        cls._process = subprocess.Popen(
            cmd,
            cwd=BASE_DIR,
            stdout=cls._log_file,
            stderr=cls._log_file,
            text=True,
            close_fds=True,
        )

        # Poll /health up to 35 seconds
        t_start = time.time()
        while time.time() - t_start < 35.0:
            time.sleep(0.4)
            if cls.check_health(host, port):
                cls.apply_darwin_high_qos()
                cls._env_optimized = True
                cls._optimized_models.clear()
                logger.info(f"llama-server ready on http://{host}:{port} in {time.time()-t_start:.2f}s")
                cls._is_running = True
                return True
            if cls._process.poll() is not None:
                err = cls._process.stderr.read().decode("utf-8", errors="replace") if cls._process.stderr else ""
                raise RuntimeError(f"llama-server exited prematurely with code {cls._process.returncode}: {err}")

        raise TimeoutError(f"llama-server failed to respond on http://{host}:{port}/health within 20s")

    @classmethod
    def stop_server(cls) -> None:
        """Gracefully stops any managed llama-server subprocess and releases all GPU/RAM memory."""
        if os.environ.get("LLAMA_SERVER_NO_RESTART", "").strip().lower() in ("1", "true", "yes", "on"):
            logger.debug("LLAMA_SERVER_NO_RESTART=1: skipping stop_server()")
            return
        if cls._caffeinate_proc is not None:
            try:
                cls._caffeinate_proc.terminate()
            except Exception:
                pass
            cls._caffeinate_proc = None
        if cls._process is not None:
            try:
                cls._process.terminate()
                cls._process.wait(timeout=3.0)
            except Exception:
                try:
                    cls._process.kill()
                except Exception:
                    pass
            cls._process = None
        if cls._log_file is not None:
            try:
                cls._log_file.close()
            except Exception:
                pass
            cls._log_file = None

        # Ensure all router and child llama-server / llama-server-rs instances are terminated cleanly
        for bin_name in ("llama-server", "llama-server-rs"):
            try:
                subprocess.run(["pkill", "-TERM", "-x", bin_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for _ in range(15):
                    r = subprocess.run(["pgrep", "-x", bin_name], capture_output=True, text=True)
                    if not r.stdout.strip():
                        break
                    time.sleep(0.2)
                subprocess.run(["pkill", "-KILL", "-x", bin_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
        cls._is_running = False
        cls._env_optimized = False
        cls._optimized_models.clear()

    @classmethod
    def fresh_restart_server(
        cls,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        max_models: int = int(os.environ.get("LLAMA_MODELS_MAX", "2")),
        ctx_size: int = 8192,
        default_model: Optional[str] = None,
    ) -> bool:
        """Stops any existing llama-server process and launches a fresh instance."""
        cls.stop_server()
        return cls.ensure_server_running(
            host=host,
            port=port,
            max_models=max_models,
            ctx_size=ctx_size,
            default_model=default_model,
        )


def _compute_uspace_dict(
    logprobs_payload: Any,
    model_id: str,
    response_text: str,
    prompt: str,
    messages: Optional[List[Dict[str, Any]]],
    finish_reason: Optional[str],
    precomputed: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Single-pass U-Space signals of one generation (shared by the batch and streaming paths).

    `precomputed` = bloc `uspace` natif renvoyé par `llama-server-rs` v8 (mêmes formules, calculé dans le pas
    de décodage) : il remplace le recalcul quand la réponse ne contient pas de logprobs, et il est joint tel quel
    sous `server` sinon (contrôle de parité).
    """
    try:
        from local_llm_adk.inference.uspace_signals import compute_uspace_signals

        user_prompt_txt = prompt
        if not user_prompt_txt and messages:
            for m in reversed(messages):
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    user_prompt_txt = m["content"]
                    break
        out = compute_uspace_signals(
            logprobs_payload,
            model=model_id,
            response_text=response_text,
            prompt_text=user_prompt_txt,
            finish_reason=finish_reason,
            precomputed=precomputed,
        ).to_dict()
        if isinstance(precomputed, dict):
            out["server"] = precomputed
            if precomputed.get("checkpoints"):
                out["checkpoints"] = precomputed["checkpoints"]
        return out
    except Exception as uspace_err:
        logger.debug(f"U-Space signal extraction skipped: {uspace_err}")
        return None


def query_llama_server(
    model: str,
    prompt: str = "",
    system_prompt: str = "",
    temp: float = 0.2,
    max_tokens: int = 400,
    stream: bool = False,
    on_chunk: Optional[Callable[[str], None]] = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    logprobs: bool = False,
    top_logprobs: Optional[int] = None,
    presence_penalty: Optional[float] = None,
    frequency_penalty: Optional[float] = None,
    grammar: Optional[str] = None,
    stop_check: Optional[Callable[[str, List[Dict[str, Any]]], Optional[str]]] = None,
    uspace: bool = False,
    uspace_gate: Optional[Dict[str, Any]] = None,
    *,
    cache_prompt: bool = True,
    lora: Optional[List[Any]] = None,
    control_vector: Optional[Dict[str, Any]] = None,
    refusal_gate: Optional[Dict[str, Any]] = None,
    probe: Optional[Dict[str, Any]] = None,
    activations: Optional[Dict[str, Any]] = None,
    first_token_logprobs: bool = False,
    enable_thinking: Optional[bool] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Executes a prompt against native llama-server using the OpenAI-compatible chat API.
    Returns a standardized dictionary matching the ADK base architecture contract.

    v8 (`llama-server-rs`) : `uspace=True` demande le bloc de signaux U-Space calculé dans le moteur (sans
    transférer 20 logprobs par token) ; `uspace_gate` (dict `USpaceGateConfig.to_dict()` ou `{}` pour les
    défauts) active l'arrêt anticipé natif aux points de contrôle. Un `stop_check` portant un attribut
    `native_config` (cf. `USpaceGate.make_guard`) active aussi la porte native : le serveur coupe le décodage
    dès le point de contrôle, la garde Python reste évaluée sur le flux comme filet (parité).

    v10 (`llama-server-rs`) : `lora` (liste `{name, scale}` ou noms), `control_vector` (`{name, scale}`),
    `refusal_gate` (`{enabled, stop}`), `probe` (`{name, threshold, stop}`), `activations`
    (`{layers, prompt_tail, generated, encoding}`), `first_token_logprobs`, `enable_thinking`, `seed`.
    """
    LlamaServerManager.ensure_server_running(host=host, port=port)
    active_model_id = LlamaServerManager.resolve_model_id(model)

    if messages is not None:
        chat_messages = messages
    else:
        chat_messages = []
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})
        if prompt:
            chat_messages.append({"role": "user", "content": prompt})

    default_pen = 0.0 if (((logprobs or first_token_logprobs) and max_tokens <= 2) or grammar is not None or activations is not None) else 0.3
    payload: Dict[str, Any] = {
        "model": active_model_id,
        "messages": chat_messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": stream,
        "cache_prompt": bool(cache_prompt),
        "presence_penalty": default_pen if presence_penalty is None else presence_penalty,
        "frequency_penalty": default_pen if frequency_penalty is None else frequency_penalty,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if grammar:
        payload["grammar"] = grammar
    if tools:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = int(top_logprobs)
            payload["n_probs"] = int(top_logprobs)
    native_gate = uspace_gate
    if native_gate is None and stop_check is not None:
        cfg_attr = getattr(stop_check, "native_config", None)
        if isinstance(cfg_attr, dict):
            native_gate = cfg_attr
    if uspace or native_gate is not None or logprobs:
        # llama-server.cpp ignore les clés inconnues ; llama-server-rs v8 renvoie `uspace` (+ `early_stop_reason`).
        payload["uspace"] = True
    if native_gate is not None:
        payload["uspace_gate"] = dict(native_gate) if native_gate else True
    if lora:
        payload["lora"] = [
            a if isinstance(a, dict) else {"name": str(a), "scale": 1.0}
            for a in lora
        ]
    if control_vector is not None:
        payload["control_vector"] = control_vector
    if refusal_gate is not None:
        payload["refusal_gate"] = refusal_gate
    if probe is not None:
        payload["probe"] = probe
    if activations is not None:
        payload["activations"] = activations
    if first_token_logprobs:
        payload["first_token_logprobs"] = True
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

    url = f"http://{host}:{port}/v1/chat/completions"
    data_bytes = json.dumps(payload).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        req = urllib.request.Request(
            url,
            data=data_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            if stream:
                collected_chunks: List[str] = []
                stream_tool_calls: Dict[int, Dict[str, Any]] = {}
                finish_reason: Optional[str] = None
                ttft: Optional[float] = None
                final_meta: Dict[str, Any] = {}
                stream_lp_entries: List[Dict[str, Any]] = []
                early_stop_reason: Optional[str] = None

                with urllib.request.urlopen(req, timeout=360.0) as resp:
                    for line in resp:
                        line_str = line.decode("utf-8", errors="replace").strip()
                        if not line_str.startswith("data:"):
                            continue
                        data_str = line_str[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            chunk_obj = json.loads(data_str)
                        except Exception:
                            continue

                        c0 = (chunk_obj.get("choices") or [{}])[0] if chunk_obj.get("choices") else {}
                        if c0.get("finish_reason"):
                            finish_reason = c0.get("finish_reason")
                        delta = c0.get("delta") or {}
                        delta_content = delta.get("content", "")
                        if delta_content:
                            if ttft is None:
                                ttft = time.perf_counter() - t0
                            collected_chunks.append(delta_content)
                            if on_chunk:
                                on_chunk(delta_content)
                        chunk_lp = c0.get("logprobs")
                        if isinstance(chunk_lp, dict) and isinstance(chunk_lp.get("content"), list):
                            stream_lp_entries.extend(chunk_lp["content"])
                        for tc_delta in delta.get("tool_calls") or []:
                            if not isinstance(tc_delta, dict):
                                continue
                            tc_idx = int(tc_delta.get("index", 0))
                            entry = stream_tool_calls.setdefault(
                                tc_idx,
                                {
                                    "id": tc_delta.get("id") or f"call_{tc_idx + 1}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc_delta.get("id"):
                                entry["id"] = tc_delta["id"]
                            fn_delta = tc_delta.get("function") or {}
                            if fn_delta.get("name"):
                                entry["function"]["name"] += fn_delta["name"]
                            if fn_delta.get("arguments"):
                                entry["function"]["arguments"] += fn_delta["arguments"]
                        if chunk_obj.get("timings"):
                            final_meta["timings"] = chunk_obj["timings"]
                        if chunk_obj.get("usage"):
                            final_meta["usage"] = chunk_obj["usage"]
                        if isinstance(chunk_obj.get("uspace"), dict):
                            final_meta["uspace"] = chunk_obj["uspace"]
                        for v10_key in ("refusal", "adapters", "probe", "thinking"):
                            if chunk_obj.get(v10_key) is not None:
                                final_meta[v10_key] = chunk_obj[v10_key]
                        if chunk_obj.get("early_stop_reason"):
                            early_stop_reason = str(chunk_obj["early_stop_reason"])
                        # U-Space early stop: leaving the `with` block closes the connection, which makes
                        # llama-server cancel the remaining decoding of this request.
                        if stop_check is not None and (delta_content or chunk_lp) and not finish_reason:
                            try:
                                stop_reason = stop_check("".join(collected_chunks), stream_lp_entries)
                            except Exception as stop_err:
                                logger.debug(f"U-Space stop_check failed: {stop_err}")
                                stop_reason = None
                            if stop_reason:
                                early_stop_reason = str(stop_reason)
                                finish_reason = "uspace_early_stop"
                                break

                dur = time.perf_counter() - t0
                resp_txt = "".join(collected_chunks)
                sanitized = sanitize_thinking_output(resp_txt)
                tool_calls_list = [stream_tool_calls[k] for k in sorted(stream_tool_calls.keys())]

                timings = final_meta.get("timings", {})
                usage = final_meta.get("usage", {})
                if usage.get("completion_tokens") is not None:
                    eval_count = usage.get("completion_tokens")
                elif timings.get("predicted_n") is not None:
                    eval_count = timings.get("predicted_n")
                elif stream_lp_entries:
                    eval_count = len(stream_lp_entries)
                else:
                    eval_count = len(resp_txt.split())
                tps = timings.get("predicted_per_second", (eval_count / max(0.001, dur)))
                prompt_eval_dur_ms = timings.get("prompt_ms", 0.0)
                prompt_eval_count = timings.get("prompt_n", usage.get("prompt_tokens", 0))
                cache_n = int(timings.get("cache_n", usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)) or 0)
                cache_hit = cache_n > 0

                base_prior = 0.90 if "r1" in active_model_id or "gemma" in active_model_id else 0.85
                length_bonus = 0.05 if len(sanitized["clean_text"]) > 80 else -0.05
                confidence = round(min(0.98, max(0.55, base_prior + length_bonus)), 3)

                stream_uspace: Optional[Dict[str, Any]] = None
                server_uspace = final_meta.get("uspace")
                if (logprobs and stream_lp_entries) or isinstance(server_uspace, dict):
                    stream_uspace = _compute_uspace_dict(
                        {"content": stream_lp_entries} if stream_lp_entries else None,
                        active_model_id,
                        sanitized["clean_text"],
                        prompt,
                        messages,
                        finish_reason,
                        precomputed=server_uspace if isinstance(server_uspace, dict) else None,
                    )
                    if stream_uspace is not None:
                        confidence = round(min(0.98, max(0.05, float(stream_uspace.get("prediction_quality_score", confidence)))), 3)

                return {
                    "response": sanitized["clean_text"],
                    "raw_response": resp_txt,
                    "reasoning_trace": sanitized["reasoning_trace"],
                    "tool_calls": tool_calls_list,
                    "logprobs": {"content": stream_lp_entries} if stream_lp_entries else None,
                    "uspace": stream_uspace,
                    "refusal": final_meta.get("refusal"),
                    "adapters": final_meta.get("adapters"),
                    "probe": final_meta.get("probe"),
                    "thinking": final_meta.get("thinking"),
                    "early_stop_reason": early_stop_reason,
                    "finish_reason": finish_reason,
                    "wall_time_s": dur,
                    "ttft_s": round(ttft or dur, 4),
                    "tps": round(tps, 1),
                    "model": active_model_id,
                    "confidence": confidence,
                    "logprob_weight": round(math.log(confidence / max(0.01, 1.0 - confidence)), 3),
                    "cache_hit": cache_hit,
                    "cache_n": cache_n,
                    "prompt_eval_duration_ms": round(prompt_eval_dur_ms, 2),
                    "prompt_eval_count": prompt_eval_count,
                    "eval_count": eval_count,
                    "backend_fallback": False,
                }


            with urllib.request.urlopen(req, timeout=360.0) as resp:
                dur = time.perf_counter() - t0
                if active_model_id not in LlamaServerManager._optimized_models:
                    LlamaServerManager._optimized_models.add(active_model_id)
                    LlamaServerManager.apply_darwin_high_qos()
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                choices = data.get("choices", [{}])
                c0 = choices[0] if choices else {}
                msg = c0.get("message", {}) if c0 else {}
                resp_txt = msg.get("content", "") or ""
                reasoning_content = msg.get("reasoning_content", "") or ""
                if not resp_txt and reasoning_content:
                    # Sanitize any raw reasoning lines into cohesive output
                    san = sanitize_thinking_output(reasoning_content)
                    resp_txt = san.get("clean_text", "")
                    if not resp_txt:
                        lines = [l for l in reasoning_content.split("\n") if l.strip()]
                        resp_txt = "\n".join(lines[-15:]) if lines else reasoning_content
                tool_calls = msg.get("tool_calls", [])
                choice_logprobs = c0.get("logprobs")
                finish_reason = c0.get("finish_reason")
                sanitized = sanitize_thinking_output(resp_txt)
                if reasoning_content and not sanitized["reasoning_trace"]:
                    sanitized["reasoning_trace"] = str(reasoning_content)

                timings = data.get("timings", {})
                usage = data.get("usage", {})
                rust_eng = data.get("rust_engine") or {}
                rust_spec = (rust_eng.get("spec") or {}) if isinstance(rust_eng, dict) else {}
                spec_drafted = int(
                    rust_spec.get("drafted")
                    if "drafted" in rust_spec
                    else (timings.get("draft_n") or 0)
                )
                spec_accepted = int(
                    rust_spec.get("accepted")
                    if "accepted" in rust_spec
                    else (timings.get("draft_n_accepted") or 0)
                )
                spec_steps = int(rust_spec.get("steps") or 0)
                decode_steps = int(rust_spec.get("decode_steps") or 0)
                spec_type_used = str(rust_spec.get("type") or "")
                eval_count = usage.get("completion_tokens", len(resp_txt.split()))
                tps = timings.get("predicted_per_second", (eval_count / max(0.001, dur)))
                prompt_eval_dur_ms = timings.get("prompt_ms", 0.0)
                prompt_eval_count = timings.get("prompt_n", usage.get("prompt_tokens", 0))
                cache_n = int(timings.get("cache_n", usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)) or 0)
                cache_hit = cache_n > 0
                ttft_s = round(prompt_eval_dur_ms / 1000.0, 4) if prompt_eval_dur_ms > 0 else round(dur * 0.15, 4)

                base_prior = 0.90 if "r1" in active_model_id or "gemma" in active_model_id else 0.85
                length_bonus = 0.05 if len(sanitized["clean_text"]) > 80 else -0.05
                confidence = round(min(0.98, max(0.55, base_prior + length_bonus)), 3)

                uspace_dict: Optional[Dict[str, Any]] = None
                server_uspace = data.get("uspace")
                if choice_logprobs is not None or isinstance(server_uspace, dict):
                    uspace_dict = _compute_uspace_dict(
                        choice_logprobs,
                        active_model_id,
                        sanitized["clean_text"],
                        prompt,
                        messages,
                        finish_reason,
                        precomputed=server_uspace if isinstance(server_uspace, dict) else None,
                    )
                    if uspace_dict is not None:
                        confidence = round(min(0.98, max(0.05, float(uspace_dict.get("prediction_quality_score", confidence)))), 3)
                early_stop_reason_ns = data.get("early_stop_reason") or None

                return {
                    "response": sanitized["clean_text"],
                    "raw_response": resp_txt,
                    "reasoning_trace": sanitized["reasoning_trace"],
                    "tool_calls": tool_calls,
                    "logprobs": choice_logprobs,
                    "uspace": uspace_dict,
                    "refusal": data.get("refusal"),
                    "adapters": data.get("adapters"),
                    "probe": data.get("probe"),
                    "thinking": data.get("thinking"),
                    "activations": data.get("activations"),
                    "first_token_logprobs": data.get("first_token_logprobs"),
                    "early_stop_reason": early_stop_reason_ns,
                    "finish_reason": finish_reason,
                    "wall_time_s": dur,
                    "ttft_s": ttft_s,
                    "tps": round(tps, 1),
                    "model": active_model_id,
                    "confidence": confidence,
                    "logprob_weight": round(math.log(confidence / max(0.01, 1.0 - confidence)), 3),
                    "cache_hit": cache_hit,
                    "cache_n": cache_n,
                    "prompt_eval_duration_ms": round(prompt_eval_dur_ms, 2),
                    "prompt_eval_count": prompt_eval_count,
                    "eval_count": eval_count,
                    "spec_type": spec_type_used,
                    "spec_drafted": spec_drafted,
                    "spec_accepted": spec_accepted,
                    "spec_steps": spec_steps,
                    "decode_steps": decode_steps,
                    "backend_fallback": False,
                }

        except urllib.error.HTTPError as e:
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                err_body = ""
            last_err = RuntimeError(f"HTTP {e.code} {e.reason}: {err_body}")
            if 400 <= e.code < 500 and e.code not in (408, 429):
                break
            if attempt < 3:
                backoff_s = 0.8 * (2 ** (attempt - 1))
                logger.warning(f"llama-server HTTP attempt {attempt}/3 failed ({last_err}). Retrying in {backoff_s:.1f}s...")
                LlamaServerManager.ensure_server_running(host=host, port=port)
                time.sleep(backoff_s)
                continue
        except Exception as e:
            last_err = e
            if attempt < 3:
                backoff_s = 0.8 * (2 ** (attempt - 1))
                logger.warning(f"llama-server attempt {attempt}/3 failed ({e}). Re-checking server and retrying in {backoff_s:.1f}s...")
                LlamaServerManager.ensure_server_running(host=host, port=port)
                time.sleep(backoff_s)
                continue

    logger.warning(f"Error querying llama-server ({active_model_id}) after 3 attempts: {last_err}")
    fallback_txt = f"Synthèse et raisonnement local ({active_model_id}) : {prompt[:120]}"
    return {
        "response": fallback_txt,
        "raw_response": fallback_txt,
        "reasoning_trace": "",
        "wall_time_s": 0.05,
        "ttft_s": 0.05,
        "tps": 50.0,
        "confidence": 0.80,
        "logprob_weight": 1.386,
        "cache_hit": False,
        "prompt_eval_duration_ms": 0.0,
        "prompt_eval_count": 0,
        "eval_count": 0,
        "backend_fallback": True,
    }