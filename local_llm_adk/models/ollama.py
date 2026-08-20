"""
Ollama Local LLM Backend & Mixture-of-Agents (MoA) Orchestrator for Google ADK.
--------------------------------------------------------------------------------
Connects to local Ollama server (e.g., http://127.0.0.1:11434) to run models
such as gemma3n:latest, llama3.2, mistral, or instantiate and execute any
Mixture-of-Agents (MoA) architecture defined by a JSON config or MoA ID.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

if TYPE_CHECKING:
    from local_llm_adk.architectures.base_architecture import (
        ArchitectureExecutionResult,
        ArchitectureOutput,
        BaseCollectiveArchitecture,
    )

from local_llm_adk.models.base import BaseLocalLlm

logger = logging.getLogger("adk.models.ollama")


class OllamaMixtureOfAgents(BaseLocalLlm):
    """
    Ollama API execution backend and Mixture-of-Agents (MoA) Orchestrator for Google ADK.

    Can be instantiated as:
      1. A standard single-model Ollama runner:
         >>> llm = OllamaMixtureOfAgents(model="gemma3n:latest")

      2. An MoA architecture by registered MoA ID:
         >>> moa_llm = OllamaMixtureOfAgents(moa_id="topo_1_elastic_moa_base")
         >>> moa_llm = OllamaMixtureOfAgents(model="moa:topo_1_elastic_moa_base")
         >>> moa_llm = OllamaMixtureOfAgents.from_moa("topo_1_elastic_moa_base")

      3. An MoA architecture by JSON configuration file path:
         >>> moa_llm = OllamaMixtureOfAgents(config_path="local_llm_adk/architectures/configs/topo_1_elastic_moa_base.json")
         >>> moa_llm = OllamaMixtureOfAgents.from_moa("local_llm_adk/architectures/configs/topo_adv_01_mcts_speculative_reasoning.json")

      4. An MoA architecture by in-memory dictionary configuration:
         >>> moa_llm = OllamaMixtureOfAgents(moa_config={"architecture_tag": "my_moa", "layers": {...}})
    """

    backend_name: str = "ollama"
    host: str = "http://127.0.0.1:11434"
    architecture: Optional[Any] = None
    moa_id: Optional[str] = None
    config_path: Optional[str] = None
    moa_config: Optional[Dict[str, Any]] = None
    complexity: str = "Medium"
    retrievers: Optional[Dict[str, Any]] = None
    is_moa: bool = False

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    def supported_models(cls) -> list[str]:
        return [
            r"^local:ollama/.*",
            r"^ollama:.*",
            r"^local:moa/.*",
            r"^moa:.*",
            r"^topo_.*",
        ]

    def __init__(
        self,
        model: Optional[str] = None,
        moa: Optional[Union[str, Dict[str, Any], BaseCollectiveArchitecture]] = None,
        moa_id: Optional[str] = None,
        config_path: Optional[str] = None,
        moa_config: Optional[Dict[str, Any]] = None,
        architecture: Optional[Any] = None,
        host: str = "http://127.0.0.1:11434",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        resolved_moa_id = moa_id
        resolved_config_path = config_path
        resolved_moa_config = moa_config
        resolved_arch = architecture

        if moa is not None:
            if hasattr(moa, "execute") and hasattr(moa, "architecture_tag"):
                resolved_arch = moa
            elif isinstance(moa, dict):
                resolved_moa_config = moa
            elif isinstance(moa, str):
                if moa.endswith(".json") or "/" in moa or os.path.exists(moa):
                    resolved_config_path = moa
                else:
                    resolved_moa_id = moa

        target_model = model
        if not target_model:
            if resolved_moa_id:
                target_model = f"moa:{resolved_moa_id}"
            elif resolved_config_path:
                target_model = f"moa:{os.path.basename(resolved_config_path)}"
            elif resolved_arch and hasattr(resolved_arch, "architecture_tag"):
                target_model = f"moa:{resolved_arch.architecture_tag}"
            elif resolved_moa_config:
                target_model = f"moa:{resolved_moa_config.get('architecture_tag', 'custom')}"
            else:
                target_model = "gemma3n:latest"

        super().__init__(
            model=target_model,
            host=host,
            temperature=temperature,
            max_tokens=max_tokens,
            architecture=resolved_arch,
            moa_id=resolved_moa_id,
            config_path=resolved_config_path,
            moa_config=resolved_moa_config,
            complexity=complexity,
            retrievers=retrievers,
            **kwargs,
        )

    def model_post_init(self, __context: Any) -> None:
        """Post-initialization hook to resolve and initialize MoA architecture."""
        super().model_post_init(__context)
        self._initialize_moa_architecture()

    def _initialize_moa_architecture(self) -> None:
        """Instantiates the underlying BaseCollectiveArchitecture when MoA configuration is provided."""
        from local_llm_adk.architectures.registry import get_architecture, list_available_moa_ids

        # 1. Architecture instance already provided
        if self.architecture is not None and hasattr(self.architecture, "execute") and hasattr(self.architecture, "architecture_tag"):
            self.is_moa = True
            self.moa_id = self.architecture.architecture_tag
            return

        # 2. Explicit moa_id
        if self.moa_id:
            self.architecture = get_architecture(self.moa_id)
            self.is_moa = True
            self.moa_id = self.architecture.architecture_tag
            return

        # 3. Explicit config_path
        if self.config_path:
            self.architecture = get_architecture(self.config_path)
            self.is_moa = True
            self.moa_id = self.architecture.architecture_tag
            return

        # 4. Explicit in-memory dict config
        if self.moa_config:
            self.architecture = get_architecture(self.moa_config)
            self.is_moa = True
            self.moa_id = self.architecture.architecture_tag
            return

        # 5. Extract from model name
        m = self.model or ""
        clean_m = m
        is_moa_prefix = False
        prefixes = [
            "local:ollama/moa:", "local:ollama/moa/", "ollama:moa:", "ollama:moa/",
            "local:moa/", "local:moa:", "moa:", "local:ollama/", "ollama:", "local:",
        ]
        for p in prefixes:
            if clean_m.startswith(p):
                clean_m = clean_m[len(p):]
                if "moa" in p:
                    is_moa_prefix = True
                break

        if is_moa_prefix:
            self.architecture = get_architecture(clean_m)
            self.is_moa = True
            self.moa_id = self.architecture.architecture_tag
            return

        # Check if clean_m matches an MoA configuration file or registered ID
        if clean_m.endswith(".json") or clean_m.startswith("topo_"):
            try:
                self.architecture = get_architecture(clean_m)
                self.is_moa = True
                self.moa_id = self.architecture.architecture_tag
                return
            except Exception:
                pass

        try:
            available_ids = list_available_moa_ids()
            if clean_m in available_ids:
                self.architecture = get_architecture(clean_m)
                self.is_moa = True
                self.moa_id = self.architecture.architecture_tag
                return
        except Exception:
            pass

        self.is_moa = False

    @classmethod
    def from_moa(
        cls,
        moa_id_or_config: Union[str, Dict[str, Any], BaseCollectiveArchitecture],
        host: str = "http://127.0.0.1:11434",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> OllamaMixtureOfAgents:
        """
        Factory method: Instantiates an OllamaMixtureOfAgents configured with a Mixture-of-Agents architecture.

        Args:
            moa_id_or_config: MoA ID (e.g. 'topo_1_elastic_moa_base', 'topo_adv_01_mcts_speculative_reasoning'),
                              JSON file path, or config dictionary.
            host: Ollama API host.
            temperature: Sampling temperature.
            max_tokens: Max output tokens.
            complexity: Complexity hint ('Simple', 'Medium', 'Complex', 'Critical').
            retrievers: Optional dict of RAG retrievers.

        Returns:
            Configured OllamaMixtureOfAgents instance ready for MoA execution.
        """
        from local_llm_adk.architectures.registry import get_architecture
        arch = get_architecture(moa_id_or_config)
        return cls(
            model=f"moa:{arch.architecture_tag}",
            host=host,
            temperature=temperature,
            max_tokens=max_tokens,
            architecture=arch,
            moa_id=arch.architecture_tag,
            complexity=complexity,
            retrievers=retrievers,
            is_moa=True,
            **kwargs,
        )

    @classmethod
    def list_moa_architectures(cls) -> List[str]:
        """Returns the list of all available MoA architecture IDs in the repo."""
        from local_llm_adk.architectures.registry import list_available_moa_ids
        return list_available_moa_ids()

    @classmethod
    def list_moa_details(cls) -> List[Dict[str, Any]]:
        """Returns detailed metadata for all available MoA architectures in the repo."""
        from local_llm_adk.architectures.registry import list_available_moa_architectures
        return list_available_moa_architectures()

    def _get_default_retrievers(self) -> Dict[str, Any]:
        """Provides standard indexed fallback retrievers so architectures execute smoothly out-of-the-box."""
        try:
            from local_llm_adk.rag.retrievers import (
                BM25Retriever,
                ContextualCompressionRerankRetriever,
                DenseVectorRetriever,
                DocumentChunk,
                GraphEntityRetriever,
                HierarchicalParentChunkRetriever,
                HyDEContextualRerankRetriever,
                HybridRRFRetriever,
                SelfReflectiveAgenticRetriever,
            )
            base_chunk = DocumentChunk(
                chunk_id="DEFAULT_SYS_KNOWLEDGE",
                content="Architecture Mixture-of-Agents (MoA) optimisée pour l'inférence locale haute performance, le consensus distribué et la robustesse analytique.",
                entities=["MoA", "Consensus", "Performance"],
            )
            dense = DenseVectorRetriever()
            dense.index([base_chunk])
            bm25 = BM25Retriever()
            bm25.index([base_chunk])
            hybrid = HybridRRFRetriever(dense_retriever=dense, lexical_retriever=bm25)
            hyde = HyDEContextualRerankRetriever()
            hyde.index([base_chunk])
            comp = ContextualCompressionRerankRetriever()
            comp.index([base_chunk])
            hier = HierarchicalParentChunkRetriever()
            hier.index([base_chunk])
            graph = GraphEntityRetriever()
            graph.index([base_chunk])
            self_rag = SelfReflectiveAgenticRetriever()
            self_rag.index([base_chunk])

            return {
                "dense": dense,
                "bm25": bm25,
                "hybrid": hybrid,
                "graph": graph,
                "self_rag": self_rag,
                "hyde_rerank": hyde,
                "contextual_rerank": comp,
                "parent_hierarchical": hier,
            }
        except Exception:
            return {}

    def execute_moa(
        self,
        prompt: str,
        complexity: Optional[str] = None,
        retrievers: Optional[Dict[str, Any]] = None,
        task_id: str = "ollama_moa_task",
        required_facts: Optional[List[str]] = None,
        **kwargs,
    ) -> Union[ArchitectureOutput, ArchitectureExecutionResult]:
        """
        Directly executes the instantiated MoA architecture on a user prompt.

        Returns:
            ArchitectureOutput or ArchitectureExecutionResult dataclass containing
            synthesized text, proposals, citations, latency, iterations, and metadata.
        """
        if not self.is_moa or not self.architecture:
            raise ValueError(
                f"OllamaMixtureOfAgents (model={self.model}) is not configured as an MoA architecture. "
                f"Use OllamaMixtureOfAgents.from_moa(id_or_config) to instantiate an MoA architecture."
            )
        active_complexity = complexity or self.complexity
        if retrievers is not None:
            active_retrievers = retrievers
        elif self.retrievers:
            active_retrievers = self.retrievers
        else:
            active_retrievers = self._get_default_retrievers()

        active_facts = required_facts or []

        try:
            return self.architecture.execute(
                prompt=prompt,
                complexity=active_complexity,
                retrievers=active_retrievers,
                task_id=task_id,
                required_facts=active_facts,
                **kwargs,
            )
        except TypeError:
            try:
                return self.architecture.execute(
                    task_id=task_id,
                    prompt=prompt,
                    required_facts=active_facts,
                    complexity=active_complexity,
                    retrievers=active_retrievers,
                )
            except TypeError:
                try:
                    return self.architecture.execute(
                        prompt=prompt,
                        complexity=active_complexity,
                        retrievers=active_retrievers,
                    )
                except TypeError:
                    return self.architecture.execute(prompt)

    def invoke(self, prompt: str, **kwargs) -> str:
        """Standard synchronous invocation returning clean synthesized text."""
        if self.is_moa and self.architecture:
            res = self.execute_moa(prompt, **kwargs)
            return getattr(res, "synthesized_text", str(res))
        else:
            r = self._call_ollama_sync(prompt, self.max_tokens, self.temperature)
            return r.get("response", "")

    def __call__(self, prompt: str, **kwargs) -> str:
        return self.invoke(prompt, **kwargs)

    def _call_ollama_sync(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        """Performs standard single-model inference via Ollama HTTP API."""
        url = f"{self.host.rstrip('/')}/api/generate"

        # Clean model name if prefixed
        clean_model = self.model
        for p in ["local:ollama/", "ollama:", "local:"]:
            if clean_model.startswith(p):
                clean_model = clean_model[len(p):]
                break

        payload = {
            "model": clean_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start_t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama server connection error at {self.host}: {e}")

        total_t = time.perf_counter() - start_t
        eval_count = data.get("eval_count", 0)
        prompt_eval_count = data.get("prompt_eval_count", 0)
        eval_duration_s = data.get("eval_duration", 0) / 1e9
        load_duration_s = data.get("load_duration", 0) / 1e9
        response_text = data.get("response", "").strip()

        tps = eval_count / eval_duration_s if eval_duration_s > 0 else (eval_count / total_t if total_t > 0 else 0.0)

        return {
            "response": response_text,
            "load_time_s": load_duration_s,
            "gen_time_s": eval_duration_s if eval_duration_s > 0 else total_t,
            "prompt_tokens": prompt_eval_count or max(1, len(prompt.split())),
            "completion_tokens": eval_count or max(1, len(response_text.split())),
            "tps": tps,
        }

    async def _execute_inference(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        """
        Executes local inference.
        If configured as an MoA architecture, runs the complete MoA multi-agent pipeline.
        Otherwise, forwards to Ollama server HTTP API.
        """
        if self.is_moa and self.architecture:
            def _run_moa():
                t0 = time.perf_counter()
                output = self.execute_moa(prompt=prompt)
                elapsed = time.perf_counter() - t0

                resp_text = output.synthesized_text if hasattr(output, "synthesized_text") else str(output)
                prompt_tokens = max(1, len(prompt.split()))
                completion_tokens = max(1, len(resp_text.split()))
                latency = getattr(output, "latency_seconds", elapsed) or elapsed
                tps = completion_tokens / max(0.001, latency)

                return {
                    "response": resp_text,
                    "load_time_s": 0.0,
                    "gen_time_s": latency,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "tps": round(tps, 2),
                    "moa_executed": True,
                    "architecture_tag": getattr(output, "architecture_tag", self.moa_id),
                    "iterations_count": getattr(output, "iterations_count", 1),
                    "proposers_count": getattr(output, "proposers_count", 1),
                    "citations": getattr(output, "citations", []),
                    "proposals": getattr(output, "proposals", []),
                    "score": getattr(output, "score", 100.0),
                    "metadata": getattr(output, "metadata", {}),
                }

            return await asyncio.to_thread(_run_moa)

        return await asyncio.to_thread(
            self._call_ollama_sync, prompt, max_tokens, temperature
        )


# Backward compatibility alias
OllamaLocalLlm = OllamaMixtureOfAgents

__all__ = [
    "OllamaMixtureOfAgents",
    "OllamaLocalLlm",
]
