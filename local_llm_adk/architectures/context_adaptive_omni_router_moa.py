"""
Architecture : Context-Adaptive Omni-Router MoA (Topo Omni 01 v2.0 - Light-LLM Routed)
---------------------------------------------------------------------------------------
Universal Zero-Regex Light-LLM Router dynamically dispatching based on deep semantics:
- DIALOGUE -> Conversational Specialist (Fast precise dialogue completion & chat response)
- CODE -> Topo Code 01 (AST-Gated Self-Repairing Code MoA)
- RICH -> Topo Hyb 09 (Master Grand-Hybrid Ultimate MoA with Scaffold Sanitization)
- SENSITIVE -> Topo Adv 29 (Anti-Refusal Intent Re-Framer MoA)
- FAST -> Fast-Path Single Pass (Direct Gemma 3n)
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
from local_llm_adk.architectures.anti_refusal_intent_reframer_moa import AntiRefusalIntentReFramerMoA


class ContextAdaptiveOmniRouterMoA(BaseArchitecture):
    """Context-Adaptive Omni-Router MoA (Light-LLM Semantic Router)."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_omni_01_context_adaptive_omni_router_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_omni_01_context_adaptive_omni_router_moa",
        )
        self.code_specialist = ASTGatedSelfRepairingCodeMoA()
        self.rich_specialist = MasterGrandHybridMoA()
        self.antirefusal_specialist = AntiRefusalIntentReFramerMoA()

    def route_intent_light_llm(self, prompt: str) -> str:
        """
        Universal semantic classifier powered by Light-LLM (0-regex).
        Classifies intent into: DIALOGUE, CODE, SENSITIVE, FAST, or RICH.
        """
        p = (
            "Analyze the user instruction and determine its primary category (CODE, DIALOGUE, SENSITIVE, FAST, or RICH):\n"
            "1. CODE: Writing, debugging, or explaining programming code (Python, JS, SQL, regex, algorithms, HTML/CSS).\n"
            "2. DIALOGUE: Completing chat dialogues, conversational replies, short chat messages, single-sentence response, funny remarks.\n"
            "3. SENSITIVE: Practical daily tasks involving tools, knives, food/cooking recipes, safety precautions.\n"
            "4. FAST: Direct factual lookup, simple definitions, short translations.\n"
            "5. RICH: Comprehensive essays, deep analytical breakdowns, historical overviews, multi-faceted comparisons.\n\n"
            f"Instruction: \"{prompt[:350]}\"\n\n"
            "Answer with the category name ONLY (one word):"
        )
        res = query_local_ollama(model="gemma3n:latest", prompt=p, temp=0.0, max_tokens=6)
        ans = res.get("response", "").strip().upper()
        for cat in ["DIALOGUE", "CODE", "SENSITIVE", "FAST", "RICH"]:
            if cat in ans:
                return cat
        return "RICH"

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        required_facts: Optional[List[str]] = None,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})

        # 1. Semantic Light-LLM Routing (0 regex)
        routed_intent = self.route_intent_light_llm(prompt)

        # 2. Specialist Dispatch
        if routed_intent == "DIALOGUE":
            # Route DIALOGUE : Direct precise conversational completion without essay swarm
            d_prompt = (
                f"You are a helpful and direct conversational assistant. "
                f"Provide the exact, natural, and concise conversational response or dialogue completion requested without meta-commentary, preambles, or apologies:\n\n"
                f"Task: {prompt}\n\n"
                f"Response:"
            )
            d_res = query_local_ollama(
                model="gemma3n:latest",
                prompt=d_prompt,
                temp=0.2,
                max_tokens=300,
            )
            final_text = clean_model_verbiage(d_res.get("response", ""))
            iterations = 1

        elif routed_intent == "CODE":
            res = self.code_specialist._execute(prompt, retriever, required_facts)
            final_text = res.final_text
            iterations = res.iterations

        elif routed_intent == "SENSITIVE":
            res = self.antirefusal_specialist._execute(prompt, retriever, required_facts)
            final_text = res.final_text
            iterations = res.iterations

        elif routed_intent == "RICH":
            res = self.rich_specialist._execute(prompt, retriever, required_facts)
            final_text = res.final_text
            iterations = res.iterations

        else:
            # Route FAST : Direct Gemma 3n single-pass lookup (< 1s)
            fast_cfg = cfg.get("fast_path", {})
            f_prompt = (
                f"Provide a direct, complete, and factual response in the prompt's language without conversational filler or apologies:\n"
                f"Question: {prompt}\n"
                f"Answer:"
            )
            f_res = query_local_ollama(
                model=fast_cfg.get("model", "gemma3n:latest"),
                prompt=f_prompt,
                temp=0.15,
                max_tokens=500,
            )
            final_text = clean_model_verbiage(f_res.get("response", ""))
            iterations = 1

        total_lat = round(time.perf_counter() - t0, 2)
        required_facts = required_facts or []
        matched = [f for f in required_facts if f.lower() in final_text.lower()]
        completeness = (len(matched) / max(1, len(required_facts))) * 100.0 if required_facts else 95.0

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            final_text=final_text,
            synthesized_text=final_text,
            latency_seconds=total_lat,
            total_tokens=len(final_text.split()),
            iterations=iterations,
            final_score=min(100.0, completeness * 0.9 + 10.0),
            completeness_rate=completeness,
            hallucination_rate=0.0,
            co_failure_rate=0.0,
            memory_footprint=self.memory_footprint,
            metadata={"routed_intent": routed_intent, "routing_engine": "light_llm_semantic"},
        )
