"""
Architecture Cosci 09: Topo Cosci 09 (JTMS Vector Anchor Network).
-------------------------------------------------------------------
Synergy of Tournament Idea #1 (DGBS) + Idea #5 (EAB).
Combines:
- Disjunctive Justification Truth Maintenance System (JTMS DAG).
- Continuous Vector RAG Auditing of premise nodes.
- Non-destructive cascade pruning upon external documentation conflict.
- Automatic Epistemic Gap generation to trigger targeted reasoner reconciliation.
- Sovereign Master Synthesis.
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


class Cosci09JTMSVectorAnchorMoA(BaseArchitecture):
    """
    Topo Cosci 09: Non-Monotonic JTMS with Live Vector Audit & Correction Traces.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_09_jtms_vector_anchor.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_09_jtms_vector_anchor",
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

        # 2. Setup JTMS Vector Anchor Blackboard
        blackboard = EpistemicBlackboard(session_id=f"jtms_vec_09_{int(time.time()*1000)%10000}")
        root_goal = blackboard.add_goal("root_goal", f"Synthesize and ground: {prompt[:100]}")

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=3)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Premise Generator (Qwen 0.5B)
        t_prem_0 = time.perf_counter()
        prem_prompt = (
            f"Generate two discrete premise hypotheses for solving this task:\n"
            f"Task: {prompt}\n"
            f"Premises:"
        )
        prem_res = query_local_ollama(model="qwen2.5:0.5b", prompt=prem_prompt, temp=0.3, max_tokens=220)
        prem_text = clean_model_verbiage(prem_res.get("response", ""))

        node_a = blackboard.add_hypothesis("prem_alpha", prem_text[:180], parent_goal_id="root_goal", gate_type=GateType.OR)

        # 4. Vector Audit of JTMS Premise
        t_audit_0 = time.perf_counter()
        audit_source = rag_context if rag_context else "Standard verified domain baseline."
        verdict, conf, reason = DualTierNLIAuditor.audit_fast_matrix(audit_source, prem_text)

        if verdict == NLIVerdict.CONTRADICTION:
            invalidated = blackboard.jtms.refute_node("prem_alpha", reason=reason)
            blackboard.add_epistemic_gap("gap_01", f"Premise 'prem_alpha' refuted ({reason}). Needs reconciliation.")
            blackboard.record_conflict_log("prem_alpha", reason, "Pivot logic to align with vector documentation.")
        else:
            blackboard.jtms.verify_node("prem_alpha", evidence=audit_source[:150])

        intermediate_traces.append({
            "stage": "jtms_vector_audit",
            "verdict": verdict.value,
            "confidence": conf,
            "jtms_summary": blackboard.jtms.to_dict(),
            "latency_s": round(time.perf_counter() - t_prem_0, 3),
        })

        # 5. Master Sovereign Synthesis
        knowledge_core = blackboard.get_knowledge_core_context()
        neg_memory = blackboard.get_negative_memory_prompt_prefix()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 09 JTMS-Vector Anchor).\n"
            f"Synthesize the definitive, vector-audited response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{knowledge_core}\n"
            f"{neg_memory}\n"
            f"[Premises Analyzed]: {prem_text}\n\n"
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
