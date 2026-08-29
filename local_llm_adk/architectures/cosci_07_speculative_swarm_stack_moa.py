"""
Architecture Cosci 07: Topo Cosci 07 (Speculative Swarm Stack).
----------------------------------------------------------------
Synergy of Tournament Idea #3 (SEB) + Idea #4 (RSB).
Combines:
- Decentralized ReAct Swarm exploring Goal Tree branches.
- Versioned Speculative Checkpoint Stack per branch.
- Cross-branch NLI consistency auditor.
- Localized branch rollbacks with negative conflict broadcasting to peer workers.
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
from local_llm_adk.speculative.context_manager import SpeculativeContextManager
from local_llm_adk.speculative.nli_auditor import DualTierNLIAuditor, NLIVerdict


class Cosci07SpeculativeSwarmStackMoA(BaseArchitecture):
    """
    Topo Cosci 07: Decentralized ReAct Swarm with Speculative Checkpoint Rollbacks.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_07_speculative_swarm_stack.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_07_speculative_swarm_stack",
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
        rollbacks_executed = 0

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

        # 2. Speculative Swarm Blackboard Setup
        blackboard = EpistemicBlackboard(session_id=f"swarm_stack_07_{int(time.time()*1000)%10000}")
        context_mgr = SpeculativeContextManager(max_rollbacks=3)

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Parallel Swarm Proposing on Goal Branches
        t_swarm_0 = time.perf_counter()
        # Worker Alpha: Principal Hypothesis Path
        p1_prompt = f"Propose the primary direct path and key arguments for the task:\nTask: {prompt}\nContext: {rag_context[:250]}\nPrimary Path:"
        p1_res = query_local_ollama(model="qwen2.5:0.5b", prompt=p1_prompt, temp=0.4, max_tokens=220)
        p1_text = clean_model_verbiage(p1_res.get("response", ""))
        context_mgr.push_checkpoint("branch_alpha", p1_text[:180], p1_text, snapshot_prompt=prompt, active_hypotheses=["alpha"])

        # Worker Beta: Alternative / Contrarian Hypothesis Path
        p2_prompt = f"Propose an alternative complementary or contrarian solution path:\nTask: {prompt}\nAlpha Path: {p1_text[:180]}\nAlternative Path:"
        p2_res = query_local_ollama(model="smollm2:1.7b", prompt=p2_prompt, temp=0.3, max_tokens=220)
        p2_text = clean_model_verbiage(p2_res.get("response", ""))
        context_mgr.push_checkpoint("branch_beta", p2_text[:180], p2_text, snapshot_prompt=f"{prompt}\n\n{p1_text}", parent_id="branch_alpha", active_hypotheses=["beta"])

        # 4. Cross-Branch NLI Consistency Audit
        t_audit_0 = time.perf_counter()
        verdict, conf, reason = DualTierNLIAuditor.audit_fast_matrix(p1_text, p2_text)

        conflict_prefix = ""
        if verdict == NLIVerdict.CONTRADICTION:
            blackboard.record_conflict_log("branch_beta", reason, "Avoid refuted premise and reconcile with principal trajectory.")
            truncated_prompt, conflict_prefix = context_mgr.rollback("branch_beta", reason, "Cross-branch contradiction resolved.")
            rollbacks_executed += 1
            branch_summary = f"Retained Alpha Path: {p1_text}\n[Pruned Beta Contradiction]: {reason}"
        else:
            context_mgr.mark_verified("branch_alpha")
            context_mgr.mark_verified("branch_beta")
            branch_summary = f"Alpha Path: {p1_text}\nBeta Path: {p2_text}"

        intermediate_traces.append({
            "stage": "cross_branch_swarm_audit",
            "verdict": verdict.value,
            "confidence": conf,
            "rollbacks_executed": rollbacks_executed,
            "latency_s": round(time.perf_counter() - t_swarm_0, 3),
        })

        # 5. Master Sovereign Synthesis
        neg_memory = blackboard.get_negative_memory_prompt_prefix()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 07 Swarm-Stack).\n"
            f"Synthesize the definitive, high-accuracy response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{branch_summary}\n"
            f"{neg_memory}\n"
            f"{conflict_prefix}\n\n"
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
            iterations=1 + rollbacks_executed,
            citations=citations,
            intermediate_traces=intermediate_traces,
            raw_reasoning_tokens=raw_reasoning,
            metadata={
                "blackboard_summary": blackboard.to_summary_dict(),
                "rollbacks_executed": rollbacks_executed,
            },
        )
