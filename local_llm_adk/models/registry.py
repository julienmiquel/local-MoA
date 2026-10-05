"""
Model Registry and Factory for Google ADK Local LLMs.
-----------------------------------------------------
Registers custom local model providers with Google ADK's LLMRegistry
so that LlmAgent can resolve model URIs such as:
  - local:vllm/<model_name> (or vllm:<name>)
  - local:ollama/gemma3n:latest
  - local:gguf/gemma4
  - local:hf/google/gemma-2-2b-it
  - local:diffusion/diffusion_gemma
  - local:emulated/<name>
"""

from __future__ import annotations

import re
from typing import Optional, Type

from google.adk.models import LLMRegistry
from google.adk.models.base_llm import BaseLlm

from local_llm_adk.models.base import BaseLocalLlm
from local_llm_adk.models.diffusion_gemma import DiffusionGemmaLocalLlm
from local_llm_adk.models.emulated import EmulatedLocalLlm
from local_llm_adk.models.llama_cpp import LlamaCppLocalLlm
from local_llm_adk.models.llama_server import LlamaServerLlm
from local_llm_adk.models.ollama import OllamaLocalLlm, OllamaMixtureOfAgents
from local_llm_adk.models.transformers_hf import TransformersLocalLlm
from local_llm_adk.models.vllm_server import VllmLocalLlm


class UnifiedLocalLlmDispatcher(BaseLocalLlm):
    """
    Universal local LLM router that dispatches to the appropriate
    backend implementation based on the model URI prefix or configuration.
    """

    model: str = "local:default"

    @classmethod
    def supported_models(cls) -> list[str]:
        return [
            r"^local:(?!vllm/|ollama/|gguf/|hf/|diffusion/|emulated/|moa/|llama[-_]server/).*",
        ]

    def _resolve_backend_instance(self) -> BaseLocalLlm:
        m = self.model.lower()
        if "llama-server" in m or "llama_server" in m:
            return LlamaServerLlm(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        elif "moa" in m or m.startswith("topo_") or m.endswith(".json"):
            return OllamaMixtureOfAgents(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        elif "vllm" in m:
            return VllmLocalLlm(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        elif "ollama" in m:
            return OllamaMixtureOfAgents(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        elif "gguf" in m or "gemma4" in m:
            return LlamaCppLocalLlm(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        elif "hf" in m or "gemma-2" in m or "gemma-3" in m:
            return TransformersLocalLlm(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        elif "diffusion" in m:
            return DiffusionGemmaLocalLlm(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)
        else:
            return EmulatedLocalLlm(model=self.model, temperature=self.temperature, max_tokens=self.max_tokens)

    async def _execute_inference(self, prompt: str, max_tokens: int, temperature: float):
        delegate = self._resolve_backend_instance()
        return await delegate._execute_inference(prompt, max_tokens, temperature)


def register_local_models() -> None:
    """Registers all local LLM classes with ADK LLMRegistry in explicit priority order."""
    LLMRegistry.register(LlamaServerLlm)
    LLMRegistry.register(VllmLocalLlm)
    LLMRegistry.register(OllamaMixtureOfAgents)
    LLMRegistry.register(LlamaCppLocalLlm)
    LLMRegistry.register(TransformersLocalLlm)
    LLMRegistry.register(DiffusionGemmaLocalLlm)
    LLMRegistry.register(EmulatedLocalLlm)
    LLMRegistry.register(UnifiedLocalLlmDispatcher)


# Auto-register on import
register_local_models()
