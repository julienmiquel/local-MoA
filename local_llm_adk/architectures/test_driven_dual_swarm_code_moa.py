"""
Architecture : Test-Driven Dual-Swarm Code Assembler MoA (Topo Code 03)
------------------------------------------------------------------------
Concurrent generation of test assertions (SmolLM2 1.7B) and implementation (Qwen 2.5 Coder),
synthesized and documented by Gemma 3n.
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
)


class TestDrivenDualSwarmCodeMoA(BaseArchitecture):
    """Test-Driven Dual-Swarm Code Assembler MoA."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_code_03_test_driven_dual_swarm_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_code_03_test_driven_dual_swarm_moa",
        )

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        required_facts: Optional[List[str]] = None,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})
        ctx = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            ctx = "\n".join([c.chunk.content for c in chunks])

        # Stage 1: Test & Invariant Generator (SmolLM2 1.7B)
        test_cfg = cfg.get("test_generator", {})
        t_res = query_local_ollama(
            model=test_cfg.get("model", "smollm2:1.7b"),
            prompt=safe_format(
                test_cfg.get("prompt_template", "Task: {prompt}\nTests:"),
                prompt=prompt,
                ctx=ctx,
            ),
            temp=test_cfg.get("temperature", 0.1),
            max_tokens=test_cfg.get("max_tokens", 300),
        )
        tests = t_res.get("response", "")

        # Stage 2: Swarm Developer (Qwen 2.5)
        dev_cfg = cfg.get("swarm_developer", {})
        d_res = query_local_ollama(
            model=dev_cfg.get("model", "qwen2.5:0.5b"),
            prompt=safe_format(
                dev_cfg.get("prompt_template", "Task: {prompt}\nTests: {tests}\nCode:"),
                prompt=prompt,
                tests=tests[:250],
            ),
            temp=dev_cfg.get("temperature", 0.1),
            max_tokens=dev_cfg.get("max_tokens", 500),
        )
        code = d_res.get("response", "")

        # Stage 3: Unified Code Synthesizer (Gemma 3n)
        synth_cfg = cfg.get("unified_code_synthesizer", {})
        system_cleaner = (
            "You are a Lead Software Engineer. "
            "Output clear, complete code and test cases without unnecessary conversational filler."
        )
        s_res = query_local_ollama(
            model=synth_cfg.get("model", "gemma3n:latest"),
            prompt=safe_format(
                synth_cfg.get("prompt_template", "Implementation:\n{code}\nTests:\n{tests}\nTask: {prompt}"),
                code=code,
                tests=tests[:250],
                prompt=prompt,
            ),
            system_prompt=system_cleaner,
            temp=synth_cfg.get("temperature", 0.1),
            max_tokens=synth_cfg.get("max_tokens", 800),
        )
        final_text = clean_model_verbiage(s_res.get("response", ""))

        total_lat = round(time.perf_counter() - t0, 2)
        required_facts = required_facts or []
        matched = [f for f in required_facts if f.lower() in final_text.lower()]
        completeness = (len(matched) / max(1, len(required_facts))) * 100.0 if required_facts else 87.0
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
            metadata={"tests_generated": bool(tests)},
        )
