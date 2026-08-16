"""
Node Configuration and Dynamic Roster Definition for ADK Multi-Node Orchestrator.
---------------------------------------------------------------------------------
Defines configurations for 2 to N heterogeneous local LLM nodes.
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


def create_default_roster(
    num_nodes: int = 3,
    backend_preference: str = "hybrid",
) -> List[NodeConfig]:
    """
    Generates a balanced roster of 2 to N distinct local LLM node configurations.
    
    Args:
        num_nodes: Total number of nodes (2 to N).
        backend_preference: 'hybrid', 'ollama', 'ollama:<model_name>', 'diffusion', 'gguf', 'hf', or 'emulated'.
    """
    if num_nodes < 2:
        raise ValueError("Multi-node pipeline requires at least 2 nodes.")

    ollama_ok = check_ollama_alive()
    installed_models = get_installed_ollama_models() if ollama_ok else []
    default_ollama_model = installed_models[0] if installed_models else "gemma3n:latest"

    # Specific custom model requested (e.g. ollama:llama3.2 or ollama:gemma3n:latest)
    custom_ollama_model = None
    if backend_preference.startswith("ollama:"):
        custom_ollama_model = backend_preference.replace("ollama:", "", 1)
        base_backend = "ollama"
    else:
        base_backend = backend_preference

    # Archetypes with distinct analytical personas and model assignments
    archetypes = [
        {
            "name": "Nœud 1 - Architecte & Système",
            "role": "Architecte Système & Scalabilité",
            "persona": (
                "Tu es un Architecte Logiciel et Système Senior. "
                "Ton rôle est d'analyser la requête sous l'angle de la modularité, de la scalabilité, "
                "de la résilience, du découplage des responsabilités et des contraintes d'infrastructure."
            ),
            "models": {
                "hybrid": f"local:ollama/{default_ollama_model}" if ollama_ok else "local:emulated/gemma4-moe-architect",
                "ollama": f"local:ollama/{custom_ollama_model or default_ollama_model}",
                "diffusion": "local:diffusion/gemma-2b",
                "gguf": "local:gguf/gemma4",
                "hf": "local:hf/google/gemma-3-4b-it",
                "emulated": "local:emulated/gemma4-moe-architect",
            },
        },
        {
            "name": "Nœud 2 - Théoricien & Algorithmique",
            "role": "Théoricien & Modélisation Conceptuelle",
            "persona": (
                "Tu es un Chercheur et Théoricien en Informatique. "
                "Ton rôle est d'analyser la requête sous l'angle des fondements formels, "
                "de la complexité algorithmique, des preuves de convergence et de la rigueur mathématique."
            ),
            "models": {
                "hybrid": f"local:ollama/{default_ollama_model}" if ollama_ok else "local:emulated/gemma3n-theorist",
                "ollama": f"local:ollama/{custom_ollama_model or default_ollama_model}",
                "diffusion": "local:diffusion/gemma-2b",
                "gguf": "local:gguf/gemma4",
                "hf": "local:hf/google/gemma-2-2b-it",
                "emulated": "local:emulated/gemma3n-theorist",
            },
        },
        {
            "name": "Nœud 3 - Praticien & Performance",
            "role": "Ingénieur Terrain & Performance Opérationnelle",
            "persona": (
                "Tu es un Ingénieur Principal d'Optimisation et Déploiement. "
                "Ton rôle est d'analyser la requête sous l'angle de l'efficacité concrète, "
                "de l'optimisation mémoire/Metal MPS, de la latence, de la simplicité de mise en œuvre et des métriques OTel."
            ),
            "models": {
                "hybrid": f"local:ollama/{default_ollama_model}" if ollama_ok else "local:emulated/gemma2-engineer",
                "ollama": f"local:ollama/{custom_ollama_model or default_ollama_model}",
                "diffusion": "local:diffusion/gemma-2b",
                "gguf": "local:gguf/gemma4",
                "hf": "local:hf/google/gemma-2-2b-it",
                "emulated": "local:emulated/gemma2-engineer",
            },
        },
        {
            "name": "Nœud 4 - Critique & Sécurité",
            "role": "Auditeur Critique & Sécurité des Données",
            "persona": (
                "Tu es un Spécialiste en Sécurité et Robustesse. "
                "Ton rôle est d'identifier les failles, les cas limites, les risques de régression, "
                "et de tester la solidité de chaque hypothèse formulée."
            ),
            "models": {
                "hybrid": f"local:ollama/{default_ollama_model}" if ollama_ok else "local:emulated/diffusion-critic",
                "ollama": f"local:ollama/{custom_ollama_model or default_ollama_model}",
                "diffusion": "local:diffusion/gemma-2b",
                "gguf": "local:gguf/gemma4",
                "hf": "local:hf/google/gemma-3-4b-it",
                "emulated": "local:emulated/diffusion-critic",
            },
        },
        {
            "name": "Nœud 5 - Synthétiseur & Ergonomie",
            "role": "Designer d'Expérience & Intégration Produit",
            "persona": (
                "Tu es un Expert en Ergonomie et Expérience Utilisateur. "
                "Ton rôle est d'analyser la clarté, l'accessibilité, l'adéquation au besoin réel de l'utilisateur "
                "et la facilité d'adoption de la solution."
            ),
            "models": {
                "hybrid": f"local:ollama/{default_ollama_model}" if ollama_ok else "local:emulated/gemma-ux-strategist",
                "ollama": f"local:ollama/{custom_ollama_model or default_ollama_model}",
                "diffusion": "local:diffusion/gemma-2b",
                "gguf": "local:gguf/gemma4",
                "hf": "local:hf/google/gemma-2-2b-it",
                "emulated": "local:emulated/gemma-ux-strategist",
            },
        },
    ]

    nodes: List[NodeConfig] = []
    for i in range(num_nodes):
        arch = archetypes[i % len(archetypes)]
        node_num = i + 1
        model_uri = arch["models"].get(base_backend, arch["models"]["emulated"])
        
        node_id = f"node_{node_num}"
        name = f"Nœud {node_num} ({arch['role'].split('&')[0].strip()})"
        
        nodes.append(
            NodeConfig(
                node_id=node_id,
                name=name,
                model_spec=model_uri,
                role=arch["role"],
                persona_prompt=arch["persona"],
                temperature=0.2 + (0.05 * (i % 3)),
                max_tokens=1024,
            )
        )

    return nodes
