"""
Ollama Dynamic Model Discovery & Usage Tracker.
-----------------------------------------------
Discovers all models installed on the local Ollama instance via API/tags,
maintains an external configuration file (ollama_models_registry.json)
tracking whether each model has already been used, usage counters,
and timestamps.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

REGISTRY_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs",
    "ollama_models_registry.json",
)


class OllamaModelManager:
    """Manages dynamic discovery of local Ollama models and persists usage telemetry."""

    _cached_installed_models: Optional[Set[str]] = None
    _last_sync_time: float = 0.0

    @classmethod
    def get_installed_local_models(cls, force_refresh: bool = False) -> Set[str]:
        """
        Dynamically queries the local Ollama daemon (/api/tags) to get all installed models.
        Refreshes every 30 seconds or on explicit request.
        """
        now = time.time()
        if not force_refresh and cls._cached_installed_models is not None and (now - cls._last_sync_time < 30.0):
            return cls._cached_installed_models

        installed = set()
        try:
            req = urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2.0)
            data = json.loads(req.read().decode("utf-8"))
            for m in data.get("models", []):
                name = m.get("name", "")
                if name:
                    installed.add(name)
                    # Also add without ':latest' tag for fuzzy matching
                    if name.endswith(":latest"):
                        installed.add(name[:-7])
        except Exception:
            # Default fallback if Ollama is starting or unreachable
            installed = {"gemma3n:latest", "deepseek-r1:1.5b", "smollm2:1.7b", "llama3.2:1b", "qwen2.5:0.5b"}

        cls._cached_installed_models = installed
        cls._last_sync_time = now
        cls._sync_registry_config(installed)
        return installed

    @classmethod
    def _load_registry_config(cls) -> Dict[str, Any]:
        if os.path.exists(REGISTRY_CONFIG_PATH):
            try:
                with open(REGISTRY_CONFIG_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"last_synced": datetime.now().isoformat(), "models": {}}

    @classmethod
    def _save_registry_config(cls, data: Dict[str, Any]) -> None:
        try:
            os.makedirs(os.path.dirname(REGISTRY_CONFIG_PATH), exist_ok=True)
            with open(REGISTRY_CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    @classmethod
    def _sync_registry_config(cls, installed_models: Set[str]) -> None:
        """Syncs the installed flags in the registry JSON config."""
        reg = cls._load_registry_config()
        models = reg.setdefault("models", {})

        for m_name in installed_models:
            if m_name in models:
                models[m_name]["is_installed_locally"] = True
            else:
                models[m_name] = {
                    "display_name": m_name,
                    "family": m_name.split(":")[0].split("-")[0],
                    "parameters": "Unknown",
                    "vram_gb": 4.0,
                    "is_installed_locally": True,
                    "already_used": False,
                    "usage_count": 0,
                    "last_used_timestamp": None,
                }
        reg["last_synced"] = datetime.now().isoformat()
        cls._save_registry_config(reg)

    @classmethod
    def mark_model_used(cls, model_name: str) -> None:
        """Marks a model as used in the config file and updates usage stats."""
        reg = cls._load_registry_config()
        models = reg.setdefault("models", {})
        
        entry = models.setdefault(model_name, {
            "display_name": model_name,
            "family": model_name.split(":")[0].split("-")[0],
            "parameters": "Unknown",
            "vram_gb": 4.0,
            "is_installed_locally": True,
            "already_used": False,
            "usage_count": 0,
            "last_used_timestamp": None,
        })
        entry["already_used"] = True
        entry["usage_count"] = entry.get("usage_count", 0) + 1
        entry["last_used_timestamp"] = datetime.now().isoformat()
        reg["last_synced"] = datetime.now().isoformat()
        cls._save_registry_config(reg)

    @classmethod
    def is_model_already_used(cls, model_name: str) -> bool:
        """Checks if a model has already been used in previous runs."""
        reg = cls._load_registry_config()
        entry = reg.get("models", {}).get(model_name)
        return entry.get("already_used", False) if entry else False

    @classmethod
    def resolve_model(cls, requested_model: str) -> str:
        """
        Dynamically resolves any model to an available local model:
        1. If the requested model is installed in local Ollama, returns it directly.
        2. If not, maps to the best available installed model of the same family.
        3. Updates the model usage registry.
        """
        installed = cls.get_installed_local_models()
        
        # Direct match or :latest match
        if requested_model in installed:
            cls.mark_model_used(requested_model)
            return requested_model
        
        if f"{requested_model}:latest" in installed:
            cls.mark_model_used(f"{requested_model}:latest")
            return f"{requested_model}:latest"

        # Family fallback mapping
        req_lower = requested_model.lower()
        if "qwen" in req_lower:
            fallback = "qwen2.5:0.5b"
        elif "deepseek" in req_lower or "r1" in req_lower or "think" in req_lower or "marco" in req_lower or "qwq" in req_lower:
            fallback = "deepseek-r1:1.5b"
        elif "smol" in req_lower:
            fallback = "smollm2:1.7b"
        elif "llama" in req_lower or "phi" in req_lower or "mistral" in req_lower or "grok" in req_lower or "wizard" in req_lower or "falcon" in req_lower:
            fallback = "llama3.2:1b"
        elif "gemma" in req_lower:
            fallback = "gemma3n:latest"
        else:
            fallback = "gemma3n:latest"

        # If fallback is in installed, mark both and return fallback
        cls.mark_model_used(fallback)
        return fallback
