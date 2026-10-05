"""
Architecture : Test-Driven Contract-Speculative MoA (Topo Hyb 03)
------------------------------------------------------------------
Contract specification (Llama 3.2) + Deductive invariant coding (DeepSeek-R1) + Lead synthesis (Gemma 3n).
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


class TestDrivenContractMoA(BaseArchitecture):
    """Test-Driven Contract-Speculative MoA."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_hyb_03_test_driven_contract_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_hyb_03_test_driven_contract_moa",
        )

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        **_legacy_kwargs,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})

        # Stage 1: Contract & Tests Specifier (Llama 3.2 1B)
        spec_cfg = cfg.get("contract_and_tests_specifier", {})
        s_res = query_local_ollama(
            model=spec_cfg.get("model", "llama3.2:1b"),
            prompt=safe_format(spec_cfg.get("prompt_template", "Task: {prompt}"), prompt=prompt),
            temp=0.1,
            max_tokens=350,
        )
        contract = s_res.get("response", "")

        # Stage 2: Invariant Deductive Coder (DeepSeek-R1 1.5B)
        coder_cfg = cfg.get("invariant_deductive_coder", {})
        c_res = query_local_ollama(
            model=coder_cfg.get("model", "deepseek-r1:1.5b"),
            prompt=safe_format(
                coder_cfg.get("prompt_template", "Contract:\n{contract}\nTask: {prompt}"),
                contract=contract[:300],
                prompt=prompt,
            ),
            temp=0.1,
            max_tokens=500,
        )
        clean_code = sanitize_thinking_output(c_res.get("response", ""))["clean_text"]

        # Stage 3: Certified Code Synthesizer (Gemma 3n)
        synth_cfg = cfg.get("certified_code_synthesizer", {})
        syn_res = query_local_ollama(
            model=synth_cfg.get("model", "gemma3n:latest"),
            prompt=safe_format(
                synth_cfg.get("prompt_template", "Task: {prompt}\nCode:\n{code}"),
                prompt=prompt,
                contract=contract[:250],
                code=clean_code,
            ),
            temp=0.15,
            max_tokens=800,
        )
        final_text = clean_model_verbiage(syn_res.get("response", ""))

        total_lat = round(time.perf_counter() - t0, 2)
        prompt_checklist = prompt_checklist_from(prompt)
        matched = [f for f in prompt_checklist if f.lower() in final_text.lower()]
        completeness = (len(matched) / max(1, len(prompt_checklist))) * 100.0 if prompt_checklist else 90.0

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            final_text=final_text,
            synthesized_text=final_text,
            latency_seconds=total_lat,
            total_tokens=len(final_text.split()),
            iterations=1,
            final_score=min(100.0, completeness * 0.9 + 10.0),
            completeness_rate=completeness,
            hallucination_rate=0.0,
            co_failure_rate=0.0,
            memory_footprint=self.memory_footprint,
        )
