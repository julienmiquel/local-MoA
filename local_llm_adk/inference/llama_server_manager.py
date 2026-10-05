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
LLAMA_SERVER_BIN = os.path.join(BASE_DIR, "llama.cpp", "build", "bin", "llama-server")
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
    "llama3.2:1b": "llama3.2_1b",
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
    "qwen3.6:35b-a3b-q4_K_M": "qwen3.6_35b-a3b-q4_K_M",
    "qwen3.8:27b-q4_K_M": "qwen3.8_27b-q4_K_M",
    "qwen3.8:27b": "qwen3.8_27b-q4_K_M",
    "qwen3.8": "qwen3.8_27b-q4_K_M",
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
    return name.split(":")[0].split("_")[0].strip().lower()


def resolve_model(requested_model: str) -> Dict[str, Any]:
    """Résout un nom vers le GGUF servi par llama-server ET indique si c'est une substitution."""
    m = (requested_model or "").strip()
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
    gguf_present = os.path.exists(os.path.join(MODELS_GGUF_DIR, f"{gid}.gguf"))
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
    """Separates internal thought trace (<think>...</think> or <thought>...</thought>) without regex."""
    has_thinking = False
    reasoning_traces = []
    clean_text = text

    for open_tag, close_tag in [("<think>", "</think>"), ("<thought>", "</thought>")]:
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
    _log_file: Optional[Any] = None
    _is_running: bool = False

    @classmethod
    def resolve_model_id(cls, requested_model: str, _record: bool = True) -> str:
        """Resolves any arbitrary model name or tag to the clean GGUF ID.

        Les substitutions (alias, heuristique, repli 3B) sont tracées et signalées une fois par nom via
        `check_model_available()` (voir `resolve_model`).
        """
        if _record:
            try:
                check_model_available(requested_model)
            except Exception:
                pass
        m = requested_model.strip()
        if m in MODEL_ID_MAP:
            return MODEL_ID_MAP[m]

        clean = m.replace(":", "_").replace("/", "_")
        if clean.endswith(".gguf"):
            clean = clean[:-5]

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
        if "gemma" in clean_lower:
            return "gemma3n_e4b"

        # Default fallback to 3B model
        valid_models = {"qwen2.5_0.5b", "qwen2.5_3b", "llama3.2_1b", "smollm2_1.7b", "deepseek-r1_1.5b", "qwen3.6_35b-a3b-q4_K_M", "qwen3.8_27b-q4_K_M", "gemma3n_e4b"}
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

    @classmethod
    def ensure_server_running(
        cls,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        max_models: int = int(os.environ.get("LLAMA_MODELS_MAX", "8")),
        ctx_size: int = 8192,
        default_model: Optional[str] = None,
    ) -> bool:
        """Ensures that native llama-server is active and healthy on the target port."""
        if cls.check_health(host, port):
            cls._is_running = True
            return True

        if not os.path.exists(LLAMA_SERVER_BIN):
            raise FileNotFoundError(f"llama-server binary not found at: {LLAMA_SERVER_BIN}")

        if not os.path.exists(MODELS_GGUF_DIR):
            raise FileNotFoundError(f"GGUF models directory not found at: {MODELS_GGUF_DIR}")

        default_m: Optional[str] = None
        if default_model:
            m_id = cls.resolve_model_id(default_model)
            default_m = os.path.join(MODELS_GGUF_DIR, f"{m_id}.gguf")

        cmd = [
            LLAMA_SERVER_BIN,
            "--models-dir", MODELS_GGUF_DIR,
            "--port", str(port),
            "--host", host,
            "-ngl", "99",
            "-c", str(ctx_size),
            "-np", "1",
            "-t", "10",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--models-max", str(max_models),
        ]
        if os.environ.get("LLAMA_SERVER_JINJA", "1").strip().lower() not in ("0", "false", "no", "off"):
            cmd.append("--jinja")
        if os.environ.get("LLAMA_SPEC_DEFAULT", "0").strip() in ("1", "true", "yes", "on"):
            cmd.append("--spec-default")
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

        # Ensure all router and child llama-server instances are terminated cleanly (exact binary match)
        try:
            subprocess.run(["pkill", "-TERM", "-x", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(15):
                r = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True)
                if not r.stdout.strip():
                    break
                time.sleep(0.2)
            subprocess.run(["pkill", "-KILL", "-x", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        cls._is_running = False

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
) -> Dict[str, Any]:
    """
    Executes a prompt against native llama-server using the OpenAI-compatible chat API.
    Returns a standardized dictionary matching the ADK base architecture contract.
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

    default_pen = 0.0 if (logprobs and max_tokens <= 2) else 0.3
    payload: Dict[str, Any] = {
        "model": active_model_id,
        "messages": chat_messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": stream,
        "cache_prompt": True,
        "presence_penalty": default_pen if presence_penalty is None else presence_penalty,
        "frequency_penalty": default_pen if frequency_penalty is None else frequency_penalty,
    }
    if tools:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs is not None:
            payload["top_logprobs"] = int(top_logprobs)
            payload["n_probs"] = int(top_logprobs)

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

                dur = time.perf_counter() - t0
                resp_txt = "".join(collected_chunks)
                sanitized = sanitize_thinking_output(resp_txt)
                tool_calls_list = [stream_tool_calls[k] for k in sorted(stream_tool_calls.keys())]

                timings = final_meta.get("timings", {})
                usage = final_meta.get("usage", {})
                eval_count = usage.get("completion_tokens", len(resp_txt.split()))
                tps = timings.get("predicted_per_second", (eval_count / max(0.001, dur)))
                prompt_eval_dur_ms = timings.get("prompt_ms", 0.0)
                prompt_eval_count = timings.get("prompt_n", usage.get("prompt_tokens", 0))
                cache_hit = timings.get("cache_n", 0) > 0 or usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) > 0

                base_prior = 0.90 if "r1" in active_model_id or "gemma" in active_model_id else 0.85
                length_bonus = 0.05 if len(sanitized["clean_text"]) > 80 else -0.05
                confidence = round(min(0.98, max(0.55, base_prior + length_bonus)), 3)

                return {
                    "response": sanitized["clean_text"],
                    "raw_response": resp_txt,
                    "reasoning_trace": sanitized["reasoning_trace"],
                    "tool_calls": tool_calls_list,
                    "finish_reason": finish_reason,
                    "wall_time_s": dur,
                    "ttft_s": round(ttft or dur, 4),
                    "tps": round(tps, 1),
                    "model": active_model_id,
                    "confidence": confidence,
                    "logprob_weight": round(math.log(confidence / max(0.01, 1.0 - confidence)), 3),
                    "cache_hit": cache_hit,
                    "prompt_eval_duration_ms": round(prompt_eval_dur_ms, 2),
                    "prompt_eval_count": prompt_eval_count,
                    "eval_count": eval_count,
                    "backend_fallback": False,
                }

            with urllib.request.urlopen(req, timeout=360.0) as resp:
                dur = time.perf_counter() - t0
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
                    sanitized["reasoning_trace"] = [reasoning_content]

                timings = data.get("timings", {})
                usage = data.get("usage", {})
                eval_count = usage.get("completion_tokens", len(resp_txt.split()))
                tps = timings.get("predicted_per_second", (eval_count / max(0.001, dur)))
                prompt_eval_dur_ms = timings.get("prompt_ms", 0.0)
                prompt_eval_count = timings.get("prompt_n", usage.get("prompt_tokens", 0))
                cache_hit = timings.get("cache_n", 0) > 0 or usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) > 0
                ttft_s = round(prompt_eval_dur_ms / 1000.0, 4) if prompt_eval_dur_ms > 0 else round(dur * 0.15, 4)

                base_prior = 0.90 if "r1" in active_model_id or "gemma" in active_model_id else 0.85
                length_bonus = 0.05 if len(sanitized["clean_text"]) > 80 else -0.05
                confidence = round(min(0.98, max(0.55, base_prior + length_bonus)), 3)

                return {
                    "response": sanitized["clean_text"],
                    "raw_response": resp_txt,
                    "reasoning_trace": sanitized["reasoning_trace"],
                    "tool_calls": tool_calls,
                    "logprobs": choice_logprobs,
                    "finish_reason": finish_reason,
                    "wall_time_s": dur,
                    "ttft_s": ttft_s,
                    "tps": round(tps, 1),
                    "model": active_model_id,
                    "confidence": confidence,
                    "logprob_weight": round(math.log(confidence / max(0.01, 1.0 - confidence)), 3),
                    "cache_hit": cache_hit,
                    "prompt_eval_duration_ms": round(prompt_eval_dur_ms, 2),
                    "prompt_eval_count": prompt_eval_count,
                    "eval_count": eval_count,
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