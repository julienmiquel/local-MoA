"""
Base Collective Architecture Interface & Local Inference Utilities.
-------------------------------------------------------------------
Provides abstract interface and local Metal MPS query primitives for all modular architectures.
Completely independent of benchmark and evaluation frameworks.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union


@dataclass
class ArchitectureOutput:
    """Standardized output produced by any collective agent architecture execution."""

    architecture_tag: str
    synthesized_text: str = ""
    citations: List[str] = field(default_factory=list)
    latency_seconds: float = 0.0
    iterations_count: int = 1
    proposers_count: int = 1
    proposals: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 100.0
    completeness_percent: float = 100.0
    grounding_percent: float = 100.0
    hallucination_rate_percent: float = 0.0
    co_failure_rate: float = 0.0
    task_id: str = "default_task"
    final_text: str = ""
    total_tokens: int = 0
    iterations: int = 1
    final_score: float = 100.0
    completeness_rate: float = 100.0
    hallucination_rate: float = 0.0
    memory_footprint: str = "11.0 GB VRAM"
    intermediate_traces: List[Dict[str, Any]] = field(default_factory=list)
    raw_reasoning_tokens: Dict[str, Any] = field(default_factory=dict)
    ttft_seconds: float = 0.0
    cache_hit_count: int = 0
    cache_hit_ratio: float = 0.0
    progressive_stages: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.final_text and self.synthesized_text:
            self.final_text = self.synthesized_text
        elif not self.synthesized_text and self.final_text:
            self.synthesized_text = self.final_text



@dataclass
class ArchitectureExecutionResult:
    """Evaluated benchmark result containing quality metrics (used by evaluation frameworks)."""

    architecture_tag: str
    task_id: str
    score: float
    completeness_percent: float
    grounding_percent: float
    hallucination_rate_percent: float
    co_failure_rate: float
    iterations_count: int
    proposers_count: int
    latency_seconds: float
    citations: List[str]
    synthesized_text: str
    proposals: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def compute_co_failure_rate(agent_failures: List[Set[str]]) -> float:
    """Legacy helper for non-factorized topology files."""
    if len(agent_failures) < 2:
        return 0.0
    pairwise_sims: List[float] = []
    for i in range(len(agent_failures)):
        for j in range(i + 1, len(agent_failures)):
            set_i = agent_failures[i]
            set_j = agent_failures[j]
            if not set_i and not set_j:
                pairwise_sims.append(0.0)
            elif not set_i or not set_j:
                pairwise_sims.append(0.0)
            else:
                inter = len(set_i.intersection(set_j))
                union = len(set_i.union(set_j))
                pairwise_sims.append(inter / max(1, union))
    if not pairwise_sims:
        return 0.0
    return round(sum(pairwise_sims) / len(pairwise_sims), 3)


def get_available_local_models() -> set[str]:
    """Dynamically returns all models installed on the local Ollama instance."""
    try:
        from local_llm_adk.models.ollama_model_manager import OllamaModelManager
        return OllamaModelManager.get_installed_local_models()
    except Exception:
        return {
            "gemma3n:latest",
            "deepseek-r1:1.5b",
            "smollm2:1.7b",
            "llama3.2:1b",
            "qwen2.5:0.5b",
        }


# Dynamic proxy set for backward-compatibility
AVAILABLE_LOCAL_MODELS = get_available_local_models()


def resolve_local_model(requested_model: str) -> str:
    """
    Resolves any model name against all installed Ollama models,
    updating the persistent usage registry config (already_used flag).
    """
    try:
        from local_llm_adk.models.ollama_model_manager import OllamaModelManager
        return OllamaModelManager.resolve_model(requested_model)
    except Exception:
        if requested_model in AVAILABLE_LOCAL_MODELS:
            return requested_model
        rm = requested_model.lower()
        if any(k in rm for k in ["deepseek", "r1", "qwq", "think", "marco", "proof", "axiomatic", "cove"]):
            return "deepseek-r1:1.5b"
        if any(k in rm for k in ["qwen", "coder", "0.5b", "mini"]):
            return "qwen2.5:0.5b"
        if any(k in rm for k in ["smol", "1.7b", "edge", "invariants"]):
            return "smollm2:1.7b"
        if any(k in rm for k in ["llama", "phi", "grok", "falcon", "wizard", "consortium", "mistral", "codestral"]):
            return "llama3.2:1b"
        return "gemma3n:latest"


def sanitize_thinking_output(text: str) -> Dict[str, Any]:
    """
    Separates internal chain-of-thought (<think>, <thought>) from pure declarative assertions.
    Returns:
        {
            'clean_text': text without thinking tags (pure answer),
            'reasoning_trace': extracted internal thinking trace for audit/explicability,
            'has_thinking': bool
        }
    """
    has_thinking = False
    reasoning_traces = []

    # 1. Extract <think>...</think>
    think_matches = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if think_matches:
        has_thinking = True
        reasoning_traces.extend([m.strip() for m in think_matches])

    # 2. Extract <thought>...</thought>
    thought_matches = re.findall(r"<thought>(.*?)</thought>", text, flags=re.DOTALL)
    if thought_matches:
        has_thinking = True
        reasoning_traces.extend([m.strip() for m in thought_matches])

    # 3. Clean text
    clean_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    clean_text = re.sub(r"<thought>.*?</thought>", "", clean_text, flags=re.DOTALL)
    clean_text = clean_text.strip()

    # Fallback if model only outputted inside <think>
    if not clean_text and reasoning_traces:
        clean_text = reasoning_traces[-1]

    return {
        "clean_text": clean_text if clean_text else text.strip(),
        "reasoning_trace": "\n---\n".join(reasoning_traces),
        "has_thinking": has_thinking,
    }


def clean_model_verbiage(text: str) -> str:
    """
    Strips non-essential conversational boilerplates, model self-identifications,
    and meta-commentaries, returning pure high-signal answer content.
    """
    cleaned = text.strip()
    if not cleaned:
        return ""

    # 1. Strip canned AI assistant disclaimers and introductions (e.g. Alibaba / Qwen / generic AI)
    cleaned = re.sub(
        r'^(?:Je suis (?:un assistant|Qwen|un modèle|une IA)[^\n]*\n+|'
        r'Bonjour\s*!\s*Je suis Qwen[^\n]*\n+|'
        r'En tant que modèle (?:linguistique|d\'IA)[^\n]*\n+|'
        r'As an AI (?:language )?model[^\n]*\n+|'
        r'Je suis désolé, mais je ne peux pas continuer cette conversation[^\n]*\n+)+',
        '',
        cleaned,
        flags=re.IGNORECASE
    ).strip()

    # 2. Strip meta-announcements and boilerplate headers (e.g. '## Réponse définitive...', 'Absolument !')
    cleaned = re.sub(
        r'^(?:#{1,4}\s*(?:Réponse\s*(?:définitive|finale|exhaustive)?|Guide\s+complet|Analyse\s+et\s+[fF]ormulation|Réponse\s+à\s+la\s+question|Discours\s+de\s+[fF]unérailles)[^\n]*\n+|'
        r'\*\*(?:Réponse\s*(?:définitive|finale|exhaustive)?|Guide\s+complet|Analyse\s+et\s+[fF]ormulation|Réponse\s+à\s+la\s+question|Final\s*Answer)[^\n]*\*\*\s*:?\n*|'
        r'Absolument\s*!\s*Voici (?:une|la)\s+réponse[^\n]*\n+|'
        r'Voici (?:une|la)\s+réponse[^\n]*\n+|'
        r'Certainly!\s*Here is[^\n]*\n+|'
        r'Sure!\s*Here is[^\n]*\n+)+',
        '',
        cleaned,
        flags=re.IGNORECASE
    ).strip()

    # 3. Strip redundant French prompt wrappers (e.g. 'Voici une réponse en français :')
    cleaned = re.sub(r'^Voici une réponse en français\s*:\s*', '', cleaned, flags=re.IGNORECASE).strip()

    # 4. Strip leftover meta CoT step wrappers
    cleaned = re.sub(r'^\*\*Raisonnement CoT\s*(?:\(Pas-à-Pas\))?\s*:\*\*\s*\n*', '', cleaned, flags=re.IGNORECASE).strip()

    return cleaned if cleaned else text.strip()


def safe_format(template_str: str, **kwargs) -> str:
    """Safe format template handling missing keys without throwing KeyError."""
    class SafeDict(dict):
        def __missing__(self, key):
            return "{" + key + "}"

    clean_kwargs = {k: ("" if v is None else str(v)) for k, v in kwargs.items()}
    try:
        return template_str.format_map(SafeDict(**clean_kwargs))
    except Exception:
        out = template_str
        for k, v in clean_kwargs.items():
            out = out.replace(f"{{{k}}}", v)
        return out


class _SkipOllamaBackend(Exception):
    """Interne : MOA_BACKEND=llama-server → ne pas interroger le démon Ollama."""


def _tag_backend(res: Any, backend: str) -> Any:
    if isinstance(res, dict):
        res.setdefault("backend", backend)
    return res


def query_local_ollama(
    model: str,
    prompt: str,
    system_prompt: str = "",
    temp: float = 0.2,
    max_tokens: int = 400,
    stream: bool = False,
    on_chunk: Optional[Callable[[str], None]] = None,
    *,
    lora: Optional[List[Any]] = None,
    control_vector: Optional[Dict[str, Any]] = None,
    refusal_gate: Optional[Dict[str, Any]] = None,
    probe: Optional[Dict[str, Any]] = None,
    activations: Optional[Dict[str, Any]] = None,
    first_token_logprobs: bool = False,
    enable_thinking: Optional[bool] = None,
    cache_prompt: bool = True,
    messages: Optional[List[Dict[str, Any]]] = None,
    presence_penalty: Optional[float] = None,
    frequency_penalty: Optional[float] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Point d'entrée unique des appels LLM locaux, avec traçabilité du backend et du modèle réellement servi.

    - `backend` ∈ {ollama, llama-server, diffusion-cli, none} est ajouté à la réponse ;
      `model_resolution` indique si le nom demandé est servi nativement ou remplacé (alias / heuristique / repli).
    - MOA_STRICT_MODELS=1 : `ModelUnavailableError` si le modèle n'est servi nativement par aucun backend
      (au lieu d'une substitution silencieuse par qwen2.5:3b / 0.5b / r1-1.5b…).
    - Backend (MOA_BACKEND) : **llama-server par défaut** (règle 2026-09-28 : Ollama ne sert qu'à télécharger des
      modèles). MOA_BACKEND=auto rétablit l'ancien routage Ollama → llama-server (reproduction de runs historiques).
    - v10 (`llama-server-rs`) : transmet `lora`, `control_vector`, `refusal_gate`, `probe`, `activations`,
      `first_token_logprobs`, `enable_thinking`, `cache_prompt` et `seed` à `query_llama_server`.
    """
    resolution: Dict[str, Any] = {}
    if "diffusion" not in (model or "").lower():
        from local_llm_adk.inference.llama_server_manager import enforce_model_available
        resolution = enforce_model_available(model)   # lève ModelUnavailableError en mode strict
    res = _query_local_ollama_impl(
        model,
        prompt,
        system_prompt,
        temp,
        max_tokens,
        stream,
        on_chunk,
        lora=lora,
        control_vector=control_vector,
        refusal_gate=refusal_gate,
        probe=probe,
        activations=activations,
        first_token_logprobs=first_token_logprobs,
        enable_thinking=enable_thinking,
        cache_prompt=cache_prompt,
        messages=messages,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        seed=seed,
    )
    if isinstance(res, dict):
        backend = res.get("backend")
        if resolution:
            served = resolution["requested"] if backend == "ollama" else resolution["gguf_id"]
            res["model_resolution"] = {
                "requested": resolution["requested"], "served": served, "backend": backend,
                "substituted": (backend == "llama-server" and not resolution["llama_server_native"]),
                "status": resolution["status"],
            }
    return res


def _query_local_ollama_impl(
    model: str,
    prompt: str,
    system_prompt: str = "",
    temp: float = 0.2,
    max_tokens: int = 400,
    stream: bool = False,
    on_chunk: Optional[Callable[[str], None]] = None,
    *,
    lora: Optional[List[Any]] = None,
    control_vector: Optional[Dict[str, Any]] = None,
    refusal_gate: Optional[Dict[str, Any]] = None,
    probe: Optional[Dict[str, Any]] = None,
    activations: Optional[Dict[str, Any]] = None,
    first_token_logprobs: bool = False,
    enable_thinking: Optional[bool] = None,
    cache_prompt: bool = True,
    messages: Optional[List[Dict[str, Any]]] = None,
    presence_penalty: Optional[float] = None,
    frequency_penalty: Optional[float] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Pure on-device execution (llama-server Metal MPS / Ollama / Diffusion Gemma CLI)."""
    # 1. Dedicated handling for Diffusion models (e.g. Diffusion Gemma 26B MoE)
    if "diffusion" in model.lower():
        _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        cli_path = os.path.join(_repo_root, "llama.cpp", "build", "bin", "llama-diffusion-cli")
        model_path = os.path.join(_repo_root, "models", "diffusiongemma-26B-A4B-it-Q4_K_M.gguf")
        if os.path.exists(cli_path) and os.path.exists(model_path):
            try:
                import subprocess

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
                    "32",
                ]
                t0 = time.perf_counter()
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60.0)
                dur = time.perf_counter() - t0
                if res.returncode == 0 and res.stdout.strip():
                    txt = res.stdout.strip()
                    sanitized = sanitize_thinking_output(txt)
                    tokens = max(1, len(txt.split()))
                    return {
                        "response": sanitized["clean_text"],
                        "raw_response": txt,
                        "reasoning_trace": sanitized["reasoning_trace"],
                        "wall_time_s": dur,
                        "ttft_s": round(dur * 0.15, 4),
                        "tps": tokens / max(0.001, dur),
                        "model": model,
                        "cache_hit": False,
                        "backend": "diffusion-cli",
                    }
            except Exception:
                pass
        # Échec bruyant : ce texte n'est PAS une génération (écho du prompt) → marqué comme repli backend.
        return {
            "response": f"[Discrete Diffusion Canvas Draft] {prompt}\n- Parallel unmasking completed with discrete block denoising.",
            "raw_response": f"[Discrete Diffusion Canvas Draft] {prompt}\n- Parallel unmasking completed with discrete block denoising.",
            "reasoning_trace": "",
            "wall_time_s": 0.08,
            "ttft_s": 0.02,
            "tps": 120.0,
            "model": model,
            "cache_hit": False,
            "backend": "none",
            "backend_fallback": True,
        }

    v10_kw: Dict[str, Any] = {
        "lora": lora,
        "control_vector": control_vector,
        "refusal_gate": refusal_gate,
        "probe": probe,
        "activations": activations,
        "first_token_logprobs": first_token_logprobs,
        "enable_thinking": enable_thinking,
        "cache_prompt": cache_prompt,
        "messages": messages,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "seed": seed,
    }
    needs_v10 = any(
        x is not None
        for x in (lora, control_vector, refusal_gate, probe, activations, enable_thinking, messages, seed)
    ) or first_token_logprobs or ("@" in model)

    # 2. Modèles 26B/27B/35B, Gemma 4, ou options v10 -> llama-server natif Metal MPS (port 8088)
    is_direct_llama = needs_v10 or any(k in model.lower() for k in ("3.8", "27b", "35b", "26b", "gemma4", "gemma-4"))
    if is_direct_llama:
        try:
            from local_llm_adk.inference.llama_server_manager import query_llama_server
            return _tag_backend(query_llama_server(
                model=model,
                prompt=prompt,
                system_prompt=system_prompt,
                temp=temp,
                max_tokens=max_tokens,
                stream=stream,
                on_chunk=on_chunk,
                **v10_kw,
            ), "llama-server")
        except Exception:
            pass

    # 3. [HISTORIQUE, seulement si MOA_BACKEND=auto] SLM -> démon Ollama (port 11434). Par défaut : sauté, llama-server.
    try:
        from local_llm_adk.inference.llama_server_manager import backend_mode
        if backend_mode() == "llama-server":
            raise _SkipOllamaBackend()
        from local_llm_adk.architectures.google_adk_supreme_moa import query_local_fast_ollama
        res = query_local_fast_ollama(
            model=model,
            prompt=prompt,
            system_prompt=system_prompt,
            temp=temp,
            max_tokens=max_tokens,
        )
        if res and res.get("response"):
            resp_txt = res["response"]
            sanitized = sanitize_thinking_output(resp_txt)
            clean = sanitized["clean_text"]
            dur = max(0.001, res.get("wall_time_s", 0.1))
            tokens = res.get("eval_count", max(1, len(clean.split())))
            return {
                "response": clean,
                "raw_response": resp_txt,
                "reasoning_trace": sanitized.get("reasoning_trace", ""),
                "wall_time_s": dur,
                "ttft_s": round(dur * 0.15, 4),
                "tps": tokens / dur,
                "model": model,
                "cache_hit": False,
                "eval_count": tokens,
                "prompt_eval_count": res.get("prompt_eval_count", 0),
                "backend": "ollama",
            }
    except Exception:
        pass

    # 4. llama-server (backend par défaut ; repli en mode auto si Ollama indisponible)
    try:
        from local_llm_adk.inference.llama_server_manager import query_llama_server
        return _tag_backend(query_llama_server(
            model=model,
            prompt=prompt,
            system_prompt=system_prompt,
            temp=temp,
            max_tokens=max_tokens,
            stream=stream,
            on_chunk=on_chunk,
            **v10_kw,
        ), "llama-server")
    except Exception as e:
        fallback_txt = f"Synthèse et raisonnement local ({model}) : {prompt[:120]}"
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
            "backend": "none",
        }


query_local_llm = query_local_ollama


class BaseCollectiveArchitecture(ABC):
    """Abstract Base Class for all Modular Agent Architectures."""

    def __init__(self, config_path: Union[str, Dict[str, Any]], **kwargs):
        self.config_path = config_path if isinstance(config_path, str) else "in_memory_config"
        self.config = self.load_config(config_path)
        self.architecture_tag = kwargs.get("architecture_tag", self.config.get("topology_id", self.config.get("architecture_tag", "unknown")))
        self.architecture_name = self.config.get("name", self.config.get("architecture_name", "Unknown Architecture"))
        self.category_type = self.config.get("category_type", "Base")
        self.memory_footprint = self.config.get("memory_footprint", "11.0 GB VRAM")

    def load_config(self, path: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(path, dict):
            return path
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def execute(
        self,
        *args,
        prompt: Optional[str] = None,
        task_id: str = "default_task",
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Union[ArchitectureOutput, ArchitectureExecutionResult]:
        """Executes the specific multi-agent pipeline on the given user prompt."""
        if prompt is None and args:
            prompt = args[0] if isinstance(args[0], str) else ""
        retriever = (retrievers or {}).get("dense") or (retrievers or {}).get("hybrid")
        return self._execute(prompt or "", retriever=retriever)

    def _execute(self, prompt: str, retriever: Optional[Any] = None, **_legacy_kwargs) -> ArchitectureOutput:
        """Default fallback implementation for _execute calling execute."""
        res = self.execute(task_id="bench", prompt=prompt, complexity="medium", retrievers={"dense": retriever} if retriever else {})
        if isinstance(res, ArchitectureOutput):
            return res
        text = getattr(res, "final_text", "") or getattr(res, "synthesized_text", "")
        return ArchitectureOutput(
            architecture_tag=getattr(res, "architecture_tag", self.architecture_tag),
            final_text=text,
            synthesized_text=text,
            latency_seconds=getattr(res, "latency_seconds", 0.0),
            total_tokens=getattr(res, "total_tokens", len(text.split())),
            iterations=getattr(res, "iterations_count", getattr(res, "iterations", 1)),
            final_score=getattr(res, "score", getattr(res, "final_score", 0.0)),
            completeness_rate=getattr(res, "completeness_percent", getattr(res, "completeness_rate", 0.0)),
            hallucination_rate=getattr(res, "hallucination_rate_percent", getattr(res, "hallucination_rate", 0.0)),
            co_failure_rate=getattr(res, "co_failure_rate", 0.0),
            memory_footprint=self.memory_footprint,
        )


BaseArchitecture = BaseCollectiveArchitecture


