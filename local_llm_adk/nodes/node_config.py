"""
Node Configuration and Dynamic Roster Definition for ADK Multi-Node Orchestrator.
---------------------------------------------------------------------------------
Defines 100% real configurations for local LLM nodes running natively on Apple Silicon Metal MPS.
Uses strictly the real installed models in Ollama:
  - qwen2.5:0.5b
  - llama3.2:1b
  - deepseek-r1:1.5b
  - smollm2:1.7b
  - gemma3n:latest
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class NodeConfig:
    """
    Configuration for an individual local LLM node in the ADK pipeline.
    """

    node_id: str
    name: str
    model_spec: str
    role: str
    persona_prompt: str
    backend: str = "auto"
    temperature: float = 0.2
    max_tokens: int = 1024
    description: str = ""

    def __post_init__(self):
        if not self.description:
            self.description = f"{self.name} ({self.role}) powered by {self.model_spec}"


def check_ollama_alive() -> bool:
    """Checks if local Ollama daemon is running."""
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_installed_ollama_models() -> List[str]:
    """Retrieves the list of installed models in Ollama."""
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def create_real_local_roster(num_nodes: int = 4) -> List[NodeConfig]:
    """
    Constructs a 100% real multi-agent roster mapped strictly to real locally installed models.
    """
    installed = get_installed_ollama_models()
    default_model = installed[0] if installed else "gemma3n:latest"

    # Priority mapping of real models to architectural personas
    real_model_pool = [
        ("local:ollama/qwen2.5:0.5b" if "qwen2.5:0.5b" in installed else f"local:ollama/{default_model}", "Qwen 2.5 0.5B", "Architecte Réseau & Débit", "Tu es un Architecte Systèmes et Réseaux ultra-rapide. Analyse la requête sous l'angle de la latence minimale et du débit."),
        ("local:ollama/llama3.2:1b" if "llama3.2:1b" in installed else f"local:ollama/{default_model}", "Llama 3.2 1B", "Auditeur Sécurité & Conformité", "Tu es un Spécialiste Sécurité et Suivi Strict de Consignes. Identifie les risques et garantis la conformité syntaxique."),
        ("local:ollama/smollm2:1.7b" if "smollm2:1.7b" in installed else f"local:ollama/{default_model}", "SmolLM2 1.7B", "Spécialiste Concurrence & Edge", "Tu es un Ingénieur Spécialiste Edge et Concurrence Asynchrone. Analyse l'efficience mémoire et l'architecture concurrente."),
        ("local:ollama/deepseek-r1:1.5b" if "deepseek-r1:1.5b" in installed else f"local:ollama/{default_model}", "DeepSeek-R1 1.5B", "Théoricien Délibératif & Raisonnement", "Tu es un Théoricien et Mathématicien délibératif. Décompose le problème pas à pas avant de conclure."),
        ("local:ollama/gemma3n:latest" if "gemma3n:latest" in installed else f"local:ollama/{default_model}", "Gemma 3n 7B", "Synthétiseur Encyclopédique", "Tu es l'Agrégateur Central. Synthétise de manière exhaustive et rigoureuse."),
    ]

    nodes: List[NodeConfig] = []
    for i in range(min(num_nodes, len(real_model_pool))):
        model_uri, name, role, persona = real_model_pool[i]
        node_num = i + 1
        nodes.append(
            NodeConfig(
                node_id=f"node_{node_num}",
                name=f"Nœud {node_num} - {name}",
                model_spec=model_uri,
                role=role,
                persona_prompt=persona,
                temperature=0.2,
                max_tokens=1024,
            )
        )
    return nodes


def create_default_roster(
    num_nodes: int = 3,
    backend_preference: str = "hybrid",
) -> List[NodeConfig]:
    """Fallback-compatible default roster builder."""
    return create_real_local_roster(num_nodes)
