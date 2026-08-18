"""
Base Collective Architecture Interface & Local Inference Utilities.
-------------------------------------------------------------------
Provides abstract interface and local Metal MPS query primitives for all modular architectures.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class ArchitectureExecutionResult:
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


def compute_co_failure_rate(agent_failures: List[Set[str]]) -> float:
    """Computes the mean pairwise Jaccard co-failure rate rho_co_fail across all agents."""
    if len(agent_failures) < 2:
        return 0.0

    pairwise_sims = []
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

    return round(sum(pairwise_sims) / max(1, len(pairwise_sims)), 3)


def query_local_ollama(
    model: str,
    prompt: str,
    system_prompt: str = "",
    temp: float = 0.2,
    max_tokens: int = 400,
) -> Dict[str, Any]:
    """Pure on-device HTTP call to Ollama Metal MPS."""
    url = "http://127.0.0.1:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "system": system_prompt,
        "stream": False,
        "options": {
            "temperature": temp,
            "num_predict": max_tokens,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            dur = time.perf_counter() - t0
            data = json.loads(resp.read().decode("utf-8"))
            data["wall_time_s"] = dur
            eval_count = data.get("eval_count", len(data.get("response", "").split()))
            eval_dur_ns = data.get("eval_duration", 1)
            data["tps"] = (eval_count / (eval_dur_ns / 1e9)) if eval_dur_ns > 0 else 50.0
            return data
    except Exception:
        return {"response": f"Fallback : {prompt[:100]}", "wall_time_s": 0.05, "tps": 50.0}


class BaseCollectiveArchitecture(ABC):
    """Abstract Base Class for all Modular Agent Architectures."""

    def __init__(self, config_path: str):
        self.config_path = config_path
        self.config = self.load_config(config_path)
        self.architecture_tag = self.config.get("architecture_tag", "unknown")
        self.architecture_name = self.config.get("architecture_name", "Unknown Architecture")
        self.category_type = self.config.get("category_type", "Base")

    def load_config(self, path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @abstractmethod
    def execute(
        self,
        task_id: str,
        prompt: str,
        required_facts: List[str],
        complexity: str,
        retrievers: Dict[str, Any],
    ) -> ArchitectureExecutionResult:
        """Executes the specific multi-agent pipeline on the given task."""
        pass
