"""
Architecture : Dual-Tier Entropy-Gated Speculative Router MoA (Topo Omni 02)
-----------------------------------------------------------------------------
Dual-Tier Scanner:
- Level 1: Static / Intent code scanner -> ASTGatedSelfRepairingCodeMoA (Topo Code 01)
- Level 2: Entropy / Complexity scanner ->
    * HIGH -> MasterGrandHybridMoA (Topo Hyb 09)
    * MEDIUM -> CoTSpeculativeScaffoldMoAArchitecture (Topo CoT 2)
    * LOW -> FastGatedSpeculativeCoTMoA (Topo Hyb 01 Fast Path)
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    BaseArchitecture,
    ArchitectureOutput,
    query_local_ollama,
    safe_format,
    clean_model_verbiage,
)
from local_llm_adk.architectures.ast_gated_self_repairing_code_moa import ASTGatedSelfRepairingCodeMoA
from local_llm_adk.architectures.master_grand_hybrid_moa import MasterGrandHybridMoA
from local_llm_adk.architectures.cot_speculative_scaffold_moa import CoTSpeculativeScaffoldMoAArchitecture
from local_llm_adk.architectures.fast_gated_speculative_cot_moa import FastGatedSpeculativeCoTMoA


class DualTierEntropySpeculativeRouterMoA(BaseArchitecture):
    """Dual-Tier Entropy-Gated Speculative Router MoA."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_omni_02_dual_tier_entropy_speculative_router_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_omni_02_dual_tier_entropy_speculative_router_moa",
        )
        self.code_arch = ASTGatedSelfRepairingCodeMoA()
        self.rich_arch = MasterGrandHybridMoA()
        self.cot_arch = CoTSpeculativeScaffoldMoAArchitecture()
        self.fast_arch = FastGatedSpeculativeCoTMoA()

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        required_facts: Optional[List[str]] = None,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})

        p_lower = prompt.lower()
        is_code = bool(re.search(r"\b(def|class|python|javascript|typescript|html|css|sql|function|script|algorithm|regex|sqlite)\b", p_lower))

        if is_code:
            route_selected = "CODE (AST-Gated)"
            res = self.code_arch._execute(prompt, retriever, required_facts)
        else:
            # Level 2 Scanner (SmolLM2 1.7B)
            scanner_cfg = cfg.get("intent_and_complexity_scanner", {})
            s_res = query_local_ollama(
                model=scanner_cfg.get("model", "smollm2:1.7b"),
                prompt=safe_format(scanner_cfg.get("prompt_template", "Instruction: {prompt}"), prompt=prompt),
                temp=0.1,
                max_tokens=60,
            )
            resp = s_res.get("response", "").upper()

            if "IS_CODE: YES" in resp:
                route_selected = "CODE (AST-Gated via Scanner)"
                res = self.code_arch._execute(prompt, retriever, required_facts)
            elif "COMPLEXITY: HIGH" in resp or len(prompt.split()) > 20:
                route_selected = "RICH (Master Grand-Hybrid)"
                res = self.rich_arch._execute(prompt, retriever, required_facts)
            elif "COMPLEXITY: MEDIUM" in resp:
                route_selected = "MEDIUM (Speculative CoT Scaffold)"
                res = self.cot_arch._execute(prompt, retriever, required_facts)
            else:
                route_selected = "LOW (Fast Gated Path)"
                res = self.fast_arch._execute(prompt, retriever, required_facts)

        total_lat = round(time.perf_counter() - t0, 2)
        final_text = res.final_text

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            final_text=final_text,
            synthesized_text=final_text,
            latency_seconds=total_lat,
            total_tokens=len(final_text.split()),
            iterations=res.iterations,
            final_score=res.final_score,
            completeness_rate=res.completeness_rate,
            hallucination_rate=res.hallucination_rate,
            co_failure_rate=res.co_failure_rate,
            memory_footprint=self.memory_footprint,
            metadata={"route_selected": route_selected},
        )
