"""
Architecture : Design-by-Contract & Invariant-Driven Speculative Code MoA (Topo Code 02)
-----------------------------------------------------------------------------------------
1. Contract Specifier (Llama 3.2 1B): Defines signatures, invariants, preconditions.
2. Invariant Deductive Coder (DeepSeek-R1 1.5B): Formal algorithmic reasoning.
3. Contract Auditor & Synthesizer (Gemma 3n): Production-grade code formatting.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    BaseArchitecture,
    ArchitectureOutput,
    query_local_ollama,
    safe_format,
    clean_model_verbiage,
    sanitize_thinking_output,
)
from local_llm_adk.architectures.prompt_checklist import prompt_checklist_from


class DesignByContractSpeculativeCodeMoA(BaseArchitecture):
    """Design-by-Contract & Invariant-Driven Speculative Code MoA."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_code_02_design_by_contract_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_code_02_design_by_contract_moa",
        )

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        **_legacy_kwargs,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})
        ctx = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            ctx = "\n".join([c.chunk.content for c in chunks])

        # Stage 1: Contract Specifier (Llama 3.2 1B)
        spec_cfg = cfg.get("contract_specifier", {})
        s_res = query_local_ollama(
            model=spec_cfg.get("model", "llama3.2:1b"),
            prompt=safe_format(
                spec_cfg.get("prompt_template", "Task: {prompt}\nContract:"),
                prompt=prompt,
                ctx=ctx,
            ),
            temp=spec_cfg.get("temperature", 0.1),
            max_tokens=spec_cfg.get("max_tokens", 350),
        )
        contract = s_res.get("response", "")

        # Stage 2: Invariant Deductive Coder (DeepSeek-R1)
        coder_cfg = cfg.get("invariant_deductive_coder", {})
        c_res = query_local_ollama(
            model=coder_cfg.get("model", "deepseek-r1:1.5b"),
            prompt=safe_format(
                coder_cfg.get("prompt_template", "Contract:\n{contract}\nTask: {prompt}\nCode:"),
                contract=contract,
                prompt=prompt,
            ),
            temp=coder_cfg.get("temperature", 0.1),
            max_tokens=coder_cfg.get("max_tokens", 550),
        )
        clean_impl = sanitize_thinking_output(c_res.get("response", ""))["clean_text"]

        # Stage 3: Contract Auditor Synthesizer (Gemma 3n)
        auditor_cfg = cfg.get("contract_auditor_synthesizer", {})
        system_cleaner = (
            "You are a Lead Software Architect. "
            "Output clear, robust code adhering strictly to the contract and type invariants."
        )
        a_res = query_local_ollama(
            model=auditor_cfg.get("model", "gemma3n:latest"),
            prompt=safe_format(
                auditor_cfg.get("prompt_template", "Contract:\n{contract}\nImplementation:\n{implementation}\nTask: {prompt}"),
                contract=contract[:1200],
                implementation=clean_impl,
                prompt=prompt,
            ),
            system_prompt=system_cleaner,
            temp=auditor_cfg.get("temperature", 0.1),
            max_tokens=auditor_cfg.get("max_tokens", 800),
        )
        final_text = clean_model_verbiage(a_res.get("response", ""))

        total_lat = round(time.perf_counter() - t0, 2)
        prompt_checklist = prompt_checklist_from(prompt)
        matched = [f for f in prompt_checklist if f.lower() in final_text.lower()]
        completeness = (len(matched) / max(1, len(prompt_checklist))) * 100.0 if prompt_checklist else 88.0
        final_score = min(100.0, completeness * 0.9 + (10.0 if "```" in final_text else 0.0))

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            final_text=final_text,
            latency_seconds=total_lat,
            total_tokens=len(final_text.split()),
            iterations=1,
            final_score=final_score,
            completeness_rate=completeness,
            hallucination_rate=0.0,
            co_failure_rate=0.0,
            memory_footprint=self.memory_footprint,
            metadata={"contract_length": len(contract)},
        )
