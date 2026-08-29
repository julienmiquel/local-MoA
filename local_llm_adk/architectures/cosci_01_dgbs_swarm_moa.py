"""
Architecture Cosci 01: Topo Cosci 01 (DGBS Swarm Orchestrator).
----------------------------------------------------------------
Based on Tournament Idea #1: Dependency-Grounded Blackboard Swarm (DGBS).
Combines:
- Light-LLM Front-Door Semantic Routing.
- Disjunctive JTMS DAG with AND / OR / K_OF_N gates.
- Localized Multi-Worker ReAct Swarm (Deductive, Boundary, Evidence) with isolated contexts.
- Dual-Tier NLI Critic evaluating findings to trigger deterministic cascade invalidations.
- Master Sovereign Synthesis on Certified Knowledge Core.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    sanitize_thinking_output,
)
from local_llm_adk.epistemic.blackboard import EpistemicBlackboard
from local_llm_adk.epistemic.jtms import GateType, EpistemicStatus
from local_llm_adk.speculative.nli_auditor import DualTierNLIAuditor, NLIVerdict


class Cosci01DGBSSwarmMoA(BaseArchitecture):
    """
    Topo Cosci 01: Dependency-Grounded Blackboard Swarm Orchestrator.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_01_dgbs_swarm.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_01_dgbs_swarm",
        )

    def route_intent_light_llm(self, prompt: str) -> str:
        """Light-LLM Semantic Router (0 regex)."""
        p = (
            "Analyze the user instruction and determine its primary category (LONG_FORM, CODE, DIALOGUE, SENSITIVE, FAST, or RICH):\n"
            "1. LONG_FORM: Demands an extensive, multi-chapter document, comprehensive handbook, or full whitepaper.\n"
            "2. CODE: Writing, debugging, or explaining programming code.\n"
            "3. DIALOGUE: Completing chat dialogues, conversational replies, short chat messages.\n"
            "4. SENSITIVE: Daily tasks involving tools, knives, cooking, safety precautions.\n"
            "5. FAST: Direct factual lookup, simple definitions, short translations.\n"
            "6. RICH: Standard analytical essays, detailed explanations, comparisons.\n\n"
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
        required_facts: Optional[List[str]] = None,
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        citations: List[str] = []
        intermediate_traces: List[Dict[str, Any]] = []
        raw_reasoning: Dict[str, Any] = {}

        # 1. Front-Door Routing
        t_route_0 = time.perf_counter()
        routed_intent = self.route_intent_light_llm(prompt)
        routing_lat = round(time.perf_counter() - t_route_0, 3)

        intermediate_traces.append({
            "stage": "front_door_semantic_routing",
            "model": "gemma3n:latest",
            "routed_intent": routed_intent,
            "latency_s": routing_lat,
        })
        raw_reasoning["route_decision"] = routed_intent

        if routed_intent == "FAST":
            f_res = query_local_ollama(
                model="gemma3n:latest",
                prompt=f"Answer directly and precisely with no fluff:\n\nTask: {prompt}\n\nAnswer:",
                temp=0.1,
                max_tokens=250,
            )
            final_text = clean_model_verbiage(f_res.get("response", ""))
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=final_text,
                final_text=final_text,
                latency_seconds=round(time.perf_counter() - t0, 3),
                iterations=1,
                intermediate_traces=intermediate_traces,
                raw_reasoning_tokens=raw_reasoning,
            )

        # 2. Epistemic DAG Setup
        blackboard = EpistemicBlackboard(session_id=f"dgbs_01_{int(time.time()*1000)%10000}")
        root_goal = blackboard.add_goal("root", f"Synthesize: {prompt[:120]}")

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Localized Worker Swarm Dispatch (3 isolated workers)
        # Worker 1: Deductive Logic Worker (Qwen 0.5B)
        t_w1_0 = time.perf_counter()
        w1_prompt = f"Analyze core logical premises and direct answers for the task:\nTask: {prompt}\nContext: {rag_context[:250]}\nPremises & Steps:"
        w1_res = query_local_ollama(model="qwen2.5:0.5b", prompt=w1_prompt, temp=0.3, max_tokens=220)
        w1_text = clean_model_verbiage(w1_res.get("response", ""))
        blackboard.add_hypothesis("hyp_deductive", w1_text[:250], parent_goal_id="root", gate_type=GateType.OR)

        # Worker 2: Boundary Constraint Worker (SmolLM2 1.7B)
        t_w2_0 = time.perf_counter()
        w2_prompt = f"Identify critical edge cases, boundary conditions, or counter-hypotheses:\nTask: {prompt}\nProposed Core: {w1_text[:180]}\nBoundary Analysis:"
        w2_res = query_local_ollama(model="smollm2:1.7b", prompt=w2_prompt, temp=0.3, max_tokens=220)
        w2_text = clean_model_verbiage(w2_res.get("response", ""))
        blackboard.add_hypothesis("hyp_boundary", w2_text[:250], parent_goal_id="root", gate_type=GateType.OR)

        # Worker 3: Evidence Grounding Worker (Llama 3.2 1B)
        t_w3_0 = time.perf_counter()
        w3_prompt = f"Extract factual evidence, concrete examples, and validation checks:\nTask: {prompt}\nContext: {rag_context[:250]}\nValidation Evidence:"
        w3_res = query_local_ollama(model="llama3.2:1b", prompt=w3_prompt, temp=0.2, max_tokens=220)
        w3_text = clean_model_verbiage(w3_res.get("response", ""))
        blackboard.add_hypothesis("hyp_evidence", w3_text[:250], parent_goal_id="root", gate_type=GateType.OR)

        # 4. NLI Critic Translation Layer
        t_nli_0 = time.perf_counter()
        verdict_1, conf_1, reason_1 = DualTierNLIAuditor.audit_fast_matrix(w1_text, w2_text)
        nli_lat = round(time.perf_counter() - t_nli_0, 4)

        if verdict_1 == NLIVerdict.CONTRADICTION:
            blackboard.record_evidence("nli_critic", reason_1, evidence_type="NLI_AUDIT", verified=False, linked_node_id="hyp_boundary")
            blackboard.record_conflict_log("hyp_boundary", reason_1, "Adhere to non-contradicting premise.")
        else:
            blackboard.record_evidence("nli_critic", "Hypotheses mutually consistent", evidence_type="NLI_AUDIT", verified=True, linked_node_id="hyp_deductive")
            blackboard.record_evidence("nli_critic", "Evidence aligned", evidence_type="NLI_AUDIT", verified=True, linked_node_id="hyp_evidence")

        intermediate_traces.append({
            "stage": "localized_swarm_and_nli_critic",
            "workers_dispatched": 3,
            "nli_verdict": verdict_1.value,
            "nli_confidence": conf_1,
            "latency_s": round(time.perf_counter() - t_w1_0, 3),
        })

        # 5. Master Sovereign Synthesis
        knowledge_core = blackboard.get_knowledge_core_context()
        neg_memory = blackboard.get_negative_memory_prompt_prefix()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 01 DGBS).\n"
            f"Synthesize the definitive, high-accuracy response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"[Deductive Worker Findings]: {w1_text}\n"
            f"[Boundary Constraints]: {w2_text}\n"
            f"[Evidence Grounding]: {w3_text}\n"
            f"{knowledge_core}\n"
            f"{neg_memory}\n\n"
            f"Provide the complete, exhaustive, and rigorously verified answer without preambles or meta-commentary:\n\n"
            f"Response:"
        )

        t_synth_0 = time.perf_counter()
        synth_res = query_local_ollama(model="gemma3n:latest", prompt=synth_prompt, temp=0.1, max_tokens=1200)
        synth_text = clean_model_verbiage(synth_res.get("response", ""))
        synth_lat = round(time.perf_counter() - t_synth_0, 3)

        intermediate_traces.append({
            "stage": "master_sovereign_synthesis",
            "model": "gemma3n:latest",
            "latency_s": synth_lat,
            "jtms_summary": blackboard.jtms.to_dict(),
        })

        total_lat = round(time.perf_counter() - t0, 3)

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=synth_text,
            final_text=synth_text,
            latency_seconds=total_lat,
            iterations=1,
            citations=citations,
            intermediate_traces=intermediate_traces,
            raw_reasoning_tokens=raw_reasoning,
            metadata={
                "blackboard_summary": blackboard.to_summary_dict(),
            },
        )
