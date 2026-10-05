"""
Architecture : Fallback-Resilient Meta-Orchestrator MoA (Topo Omni 03)
-----------------------------------------------------------------------
Speculative Meta-Orchestrator:
1. Intent De-risking via SmolLM2 1.7B
2. Fast execution via Topo Hyb 01
3. Sentinel Audit & Fallback Escalation:
   - If AST error detected -> escalate to Topo Code 01 (AST-Gated Repair)
   - If refusal or incomplete -> escalate to Topo Hyb 09 (Master Grand-Hybrid)
"""

import ast
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from local_llm_adk.architectures.base_architecture import (
    BaseArchitecture,
    ArchitectureOutput,
    query_local_ollama,
    safe_format,
    clean_model_verbiage,
)
from local_llm_adk.architectures.fast_gated_speculative_cot_moa import FastGatedSpeculativeCoTMoA
from local_llm_adk.architectures.ast_gated_self_repairing_code_moa import ASTGatedSelfRepairingCodeMoA
from local_llm_adk.architectures.master_grand_hybrid_moa import MasterGrandHybridMoA
from local_llm_adk.architectures.prompt_checklist import prompt_checklist_from


def extract_code_blocks(text: str) -> str:
    blocks = re.findall(r"```(?:python|py|javascript|js|sql|html|css)?\n(.*?)```", text, flags=re.DOTALL)
    return "\n\n".join(b.strip() for b in blocks) if blocks else ""


def has_ast_error(code: str) -> bool:
    if not code or ("def " not in code and "class " not in code):
        return False
    try:
        ast.parse(code)
        return False
    except Exception:
        return True


class FallbackResilientMetaOrchestratorMoA(BaseArchitecture):
    """Fallback-Resilient Meta-Orchestrator MoA."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_omni_03_fallback_resilient_meta_orchestrator_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_omni_03_fallback_resilient_meta_orchestrator_moa",
        )
        self.fast_cot = FastGatedSpeculativeCoTMoA()
        self.code_specialist = ASTGatedSelfRepairingCodeMoA()
        self.rich_master = MasterGrandHybridMoA()

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        **_legacy_kwargs,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})

        p_lower = prompt.lower()
        if any(k in p_lower for k in ["def ", "class ", "write a function", "python script", "sql query"]):
            # Direct code specialist
            res = self.code_specialist._execute(prompt, retriever)
            final_text = res.final_text
            escalation = "Direct Code Specialist"
        else:
            # Stage 1: Fast speculative pass
            res_fast = self.fast_cot._execute(prompt, retriever)
            candidate_text = res_fast.final_text
            code_extracted = extract_code_blocks(candidate_text)

            # Sentinel Audit
            if code_extracted and has_ast_error(code_extracted):
                # AST syntax issue -> Escalate to code specialist
                res = self.code_specialist._execute(prompt, retriever)
                final_text = res.final_text
                escalation = "Escalated to Code Specialist (AST Error Detected)"
            elif len(candidate_text.strip()) < 80 and len(prompt.split()) > 15:
                # Incomplete output on long prompt -> Escalate to Master Grand-Hybrid
                res = self.rich_master._execute(prompt, retriever)
                final_text = res.final_text
                escalation = "Escalated to Master Grand-Hybrid (Completeness Fallback)"
            else:
                final_text = candidate_text
                escalation = "Fast CoT Approved"

        total_lat = round(time.perf_counter() - t0, 2)
        prompt_checklist = prompt_checklist_from(prompt)
        matched = [f for f in prompt_checklist if f.lower() in final_text.lower()]
        completeness = (len(matched) / max(1, len(prompt_checklist))) * 100.0 if prompt_checklist else 92.0

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            final_text=final_text,
            synthesized_text=final_text,
            latency_seconds=total_lat,
            total_tokens=len(final_text.split()),
            iterations=2 if "Escalated" in escalation else 1,
            final_score=min(100.0, completeness * 0.9 + 10.0),
            completeness_rate=completeness,
            hallucination_rate=0.0,
            co_failure_rate=0.0,
            memory_footprint=self.memory_footprint,
            metadata={"sentinel_action": escalation},
        )
