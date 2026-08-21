"""
Option B - Archétype 4: Mono-Model, Self-MoA & Fast-Path Router MoA Engine.
---------------------------------------------------------------------------
Specialized in single model inferences (with or without RAG), recursive Self-MoA loops,
and entropy-gated multi-tier fast path routers.
COMPLETELY INDEPENDENT of benchmark and evaluation frameworks.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    query_local_ollama,
)
from local_llm_adk.tools.llm_complexity_classifier import LLMComplexityClassifier


class MonoAndRouterMoAEngine(BaseCollectiveArchitecture):
    """Archétype Mono & Routeur : Baselines Mono-Modèle + Self-MoA + Routeurs Entropiques."""

    def _is_complex_query(self, prompt: str, complexity: str) -> bool:
        return LLMComplexityClassifier.is_complex_query(prompt, complexity_hint=complexity)

    def execute(
        self,
        *args,
        prompt: Optional[str] = None,
        task_id: str = "default_task",
        required_facts: Optional[List[str]] = None,
        complexity: str = "Medium",
        retrievers: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ArchitectureOutput:
        if len(args) == 1:
            prompt = args[0]
        elif len(args) == 2:
            task_id, prompt = args[0], args[1]
        elif len(args) == 3:
            task_id, prompt, required_facts = args[0], args[1], args[2]
        elif len(args) == 4:
            task_id, prompt, required_facts, complexity = args[0], args[1], args[2], args[3]
        elif len(args) >= 5:
            task_id, prompt, required_facts, complexity, retrievers = args[0], args[1], args[2], args[3], args[4]

        prompt = prompt or ""
        required_facts = required_facts or []

        t0 = time.perf_counter()
        citations: List[str] = []
        iterations = 1
        cfg = self.config.get("layers", {})
        active_retrievers = retrievers or {}

        # Retrieval
        retriever_type = cfg.get("retriever_type") or cfg.get("tier_2_deliberative_cot", {}).get("retriever_type", "dense")
        ctx = ""
        if retriever_type != "none":
            active_retriever = active_retrievers.get(retriever_type, active_retrievers.get("dense"))
            if active_retriever:
                c = active_retriever.retrieve(prompt, top_k=1)
                if c:
                    ctx = c[0].chunk.content
                    citations.append(c[0].chunk.chunk_id)

        # Case 1: Fast-Path Router (e.g. NextGen 3, CoT 4, Master 4)
        has_fast_path = "tier_1_fast_path" in cfg or "tier_1_fast_nano" in cfg
        if has_fast_path:
            is_complex = self._is_complex_query(prompt, complexity)
            if not is_complex:
                nano_cfg = cfg.get("tier_1_fast_path") or cfg.get("tier_1_fast_nano", {})
                n_tpl = nano_cfg.get("prompt_template", "Réponse directe :\nContexte : {ctx}\nQuestion : {prompt}")
                res = query_local_ollama(
                    model=nano_cfg["model"],
                    prompt=n_tpl.format(ctx=ctx, prompt=prompt),
                    temp=nano_cfg.get("temperature", 0.1),
                    max_tokens=nano_cfg.get("max_tokens", 250),
                )
                final_text = res.get("response", "")
                return ArchitectureOutput(
                    architecture_tag=self.architecture_tag,
                    synthesized_text=final_text,
                    citations=citations,
                    latency_seconds=round(time.perf_counter() - t0, 2),
                    iterations_count=iterations,
                    proposers_count=1,
                    proposals=[final_text],
                )

        # Case 2: Mono-Model or Recursive Self-MoA
        mono_cfg = cfg.get("mono_model") or cfg.get("self_proposer") or cfg.get("master_synthesizer") or cfg.get("synthesizer", {})
        mono_model = mono_cfg.get("model", "gemma3n:latest")
        mono_tpl = mono_cfg.get("prompt_template", "Contexte : {ctx}\nQuestion : {prompt}\nRéponse :")
        mono_prompt = mono_tpl.format(ctx=ctx, prompt=prompt, d1="", d2="", proof="")

        res = query_local_ollama(
            model=mono_model,
            prompt=mono_prompt,
            temp=mono_cfg.get("temperature", 0.2),
            max_tokens=mono_cfg.get("max_tokens", 500),
        )
        final_text = res.get("response", "")

        # Sentinel Loop if enabled
        sent_cfg = cfg.get("completeness_sentinel", {})
        if sent_cfg.get("enabled", False):
            iterations += 1
            active_retriever = active_retrievers.get(retriever_type, active_retrievers.get("dense"))
            gap_chunks = active_retriever.retrieve(f"Points complémentaires pour: {prompt[:100]}", top_k=1) if active_retriever else []
            gap_ctx = gap_chunks[0].chunk.content if gap_chunks else ""
            sent_tpl = sent_cfg.get(
                "prompt_template",
                "{final_text}\nComplément RAG: {gap_ctx}\nComplète et affine pour la question : {prompt}",
            )
            sent_prompt = sent_tpl.format(final_text=final_text, gap_ctx=gap_ctx, prompt=prompt, missed_final="")
            refine_res = query_local_ollama(
                model=sent_cfg.get("refiner_model", "gemma3n:latest"),
                prompt=sent_prompt,
                temp=sent_cfg.get("temperature", 0.2),
                max_tokens=sent_cfg.get("max_tokens", 500),
            )
            final_text = refine_res.get("response", final_text)

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            citations=citations,
            latency_seconds=round(time.perf_counter() - t0, 2),
            iterations_count=iterations,
            proposers_count=1,
            proposals=[final_text],
        )
