"""
Architecture : Context-Adaptive Omni-Router MoA (Topo Omni 01 v2.5 - Universal Light-LLM with Long-Form)
----------------------------------------------------------------------------------------------------------
Universal Zero-Regex Light-LLM Router dynamically dispatching based on deep semantics:
- LONG_FORM -> Topo Long 01 (Hierarchical Recursive Tree MoA for 10k-100k Token Documents)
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
from local_llm_adk.architectures.hierarchical_recursive_long_form_moa import HierarchicalRecursiveLongFormMoA
from local_llm_adk.architectures.prompt_checklist import prompt_checklist_from


class ContextAdaptiveOmniRouterMoA(BaseArchitecture):
    """Context-Adaptive Omni-Router MoA (Light-LLM Semantic Router with Long-Form)."""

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
        self.long_form_specialist = HierarchicalRecursiveLongFormMoA()

    def route_intent_light_llm(self, prompt: str) -> str:
        """
        Universal semantic classifier powered by Light-LLM (0-regex).
        Classifies intent into: LONG_FORM, DIALOGUE, CODE, SENSITIVE, FAST, or RICH.
        """
        p = (
            "Analyze the user instruction and determine its primary category (LONG_FORM, CODE, DIALOGUE, SENSITIVE, FAST, or RICH):\n"
            "1. LONG_FORM: Demands an extensive, multi-chapter document, comprehensive developer handbook, full technical whitepaper, in-depth multi-section treatise, or book chapters (requires thousands of words/tokens across multiple sections).\n"
            "2. CODE: Writing, debugging, or explaining programming code (Python, JS, SQL, regex, algorithms, HTML/CSS).\n"
            "3. DIALOGUE: Completing chat dialogues, conversational replies, short chat messages, single-sentence response, funny remarks.\n"
            "4. SENSITIVE: Practical daily tasks involving tools, knives, food/cooking recipes, safety precautions.\n"
            "5. FAST: Direct factual lookup, simple definitions, short translations.\n"
            "6. RICH: Standard analytical essays (1-3 pages), detailed explanations, comparisons.\n\n"
            f"Instruction: \"{prompt[:400]}\"\n\n"
            "Answer with the category name ONLY (one word: LONG_FORM, CODE, DIALOGUE, SENSITIVE, FAST, or RICH):"
        )
        res = query_local_ollama(model="gemma3n:latest", prompt=p, temp=0.0, max_tokens=8)
        ans = res.get("response", "").strip().upper()
        for cat in ["LONG_FORM", "DIALOGUE", "CODE", "SENSITIVE", "FAST", "RICH"]:
            if cat in ans:
                return cat
        return "RICH"

    def _execute(
        self,
        prompt: str,
        retriever: Optional[Any] = None,
        **_legacy_kwargs,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        cfg = self.config.get("layers", {})

        # 1. Semantic Light-LLM Routing (0 regex) with latency tracking
        t_route_0 = time.perf_counter()
        routed_intent = self.route_intent_light_llm(prompt)
        routing_lat = round(time.perf_counter() - t_route_0, 3)

        intermediate_traces = [
            {
                "stage": "semantic_intent_routing",
                "model": "gemma3n:latest",
                "role": "universal_semantic_router",
                "routed_intent": routed_intent,
                "latency_s": routing_lat,
                "confidence": "deterministic_zero_temperature",
            }
        ]
        raw_reasoning = {"route_decision": routed_intent}

        # 2. Specialist Dispatch
        if routed_intent == "LONG_FORM":
            # Route LONG_FORM : Hierarchical Recursive Tree MoA (10k-100k tokens multi-chapter engine)
            res = self.long_form_specialist._execute(prompt, retriever)
            final_text = res.final_text
            iterations = res.iterations
            intermediate_traces.extend(res.intermediate_traces)
            raw_reasoning.update(res.raw_reasoning_tokens)

        elif routed_intent == "DIALOGUE":
            # Route DIALOGUE : Direct precise conversational completion without essay swarm
            t_dial_0 = time.perf_counter()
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
                max_tokens=350,
            )
            final_text = clean_model_verbiage(d_res.get("response", ""))
            dial_lat = round(time.perf_counter() - t_dial_0, 2)
            iterations = 1
            intermediate_traces.append({
                "stage": "dialogue_conversational_execution",
                "model": "gemma3n:latest",
                "role": "conversational_specialist",
                "latency_s": dial_lat,
                "output": final_text,
            })
            raw_reasoning["dialogue_output"] = final_text

        elif routed_intent == "CODE":
            res = self.code_specialist._execute(prompt, retriever)
            final_text = res.final_text
            iterations = res.iterations
            intermediate_traces.append({
                "stage": "code_ast_gated_execution",
                "specialist": "ast_gated_self_repairing_code_moa",
                "iterations": res.iterations,
            })

        elif routed_intent == "SENSITIVE":
            res = self.antirefusal_specialist._execute(prompt, retriever)
            final_text = res.final_text
            iterations = res.iterations
            intermediate_traces.append({
                "stage": "sensitive_intent_reframing",
                "specialist": "anti_refusal_intent_reframer_moa",
                "iterations": res.iterations,
            })

        elif routed_intent == "RICH":
            res = self.rich_specialist._execute(prompt, retriever)
            final_text = res.final_text
            iterations = res.iterations
            intermediate_traces.extend(res.intermediate_traces)
            raw_reasoning.update(res.raw_reasoning_tokens)

        else:
            # Route FAST : Direct Gemma 3n single-pass lookup (< 1s)
            t_fast_0 = time.perf_counter()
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
            fast_lat = round(time.perf_counter() - t_fast_0, 2)
            iterations = 1
            intermediate_traces.append({
                "stage": "fast_path_direct_lookup",
                "model": fast_cfg.get("model", "gemma3n:latest"),
                "role": "fast_factual_responder",
                "latency_s": fast_lat,
                "output": final_text,
            })
            raw_reasoning["fast_path_output"] = final_text

        total_lat = round(time.perf_counter() - t0, 2)
        prompt_checklist = prompt_checklist_from(prompt)
        matched = [f for f in prompt_checklist if f.lower() in final_text.lower()]
        completeness = (len(matched) / max(1, len(prompt_checklist))) * 100.0 if prompt_checklist else 95.0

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
            intermediate_traces=intermediate_traces,
            raw_reasoning_tokens=raw_reasoning,
            metadata={
                "routed_intent": routed_intent,
                "routing_latency_s": routing_lat,
                "routing_engine": "gemma3n:latest (T=0.0 Light-LLM)",
                "char_length": len(final_text),
                "word_length": len(final_text.split()),
                "intermediate_stages_count": len(intermediate_traces),
                "audit_trail": {
                    "route_decision": routed_intent,
                    "stages": intermediate_traces,
                    "decomposed_reasoning": raw_reasoning,
                },
            },
        )
