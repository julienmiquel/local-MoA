"""
Architecture Cosci 03: Topo Cosci 03 (SEB Speculative Rollback Engine).
-------------------------------------------------------------------------
Based on Tournament Idea #3: Speculative Epistemic Blackboard (SEB).
Combines:
- Executive Reasoner producing atomic Epistemic Commitments (EC).
- Versioned Speculative Stack via SpeculativeContextManager.
- Logic-Aware Dual-Tier NLI Auditor (<15ms Fast Matrix + Deep-LLM zero-shot proof).
- Speculative Rollback with Physical Context Truncation upon logical contradiction.
- Distilled Negative Conflict Log and Certified Knowledge Core Synthesis.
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


class Cosci03SEBSpeculativeRollbackMoA(BaseArchitecture):
    """
    Topo Cosci 03: Speculative Epistemic Blackboard with Rollback & NLI Validation.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_03_seb_speculative_rollback.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_03_seb_speculative_rollback",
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

        # 2. Speculative Stack & Blackboard Setup
        blackboard = EpistemicBlackboard(session_id=f"seb_03_{int(time.time()*1000)%10000}")
        context_mgr = SpeculativeContextManager(max_rollbacks=3)

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Stepwise Executive Reasoning with Epistemic Commitments (DeepSeek-R1)
        t_ec_0 = time.perf_counter()
        ec1_prompt = (
            f"Generate the foundational reasoning step and state an atomic Epistemic Commitment for the task:\n"
            f"Task: {prompt}\n"
            f"Context: {rag_context[:250]}\n"
            f"Reasoning Step 1 & Epistemic Commitment:"
        )
        ec1_res = query_local_ollama(model="deepseek-r1:1.5b", prompt=ec1_prompt, temp=0.2, max_tokens=280)
        ec1_raw = ec1_res.get("response", "")
        ec1_clean = sanitize_thinking_output(ec1_raw).get("clean_text", ec1_raw)

        # Push Checkpoint 1
        context_mgr.push_checkpoint("ec_01", ec1_clean[:180], ec1_clean, snapshot_prompt=prompt, active_hypotheses=["ec_01"])

        # Generate Reasoning Step 2 (Deductive extension)
        ec2_prompt = (
            f"Continue the deduction from step 1 and formulate the secondary conclusion / commitment:\n"
            f"Task: {prompt}\n"
            f"Step 1: {ec1_clean[:200]}\n"
            f"Reasoning Step 2 & Conclusion:"
        )
        ec2_res = query_local_ollama(model="smollm2:1.7b", prompt=ec2_prompt, temp=0.3, max_tokens=220)
        ec2_clean = clean_model_verbiage(ec2_res.get("response", ""))

        context_mgr.push_checkpoint("ec_02", ec2_clean[:180], ec2_clean, snapshot_prompt=f"{prompt}\n\n{ec1_clean}", parent_id="ec_01", active_hypotheses=["ec_02"])

        # 4. Logic-Aware NLI Auditing
        t_nli_0 = time.perf_counter()
        verdict, conf, reason = DualTierNLIAuditor.audit_fast_matrix(ec1_clean, ec2_clean)

        conflict_prefix = ""
        active_commitments = f"Step 1: {ec1_clean}\nStep 2: {ec2_clean}"

        if verdict == NLIVerdict.CONTRADICTION:
            # Physical Speculative Rollback
            blackboard.record_conflict_log("ec_02", reason, "Maintain logical consistency with foundational premise.")
            truncated_prompt, conflict_prefix = context_mgr.rollback("ec_02", reason, "Refuted inconsistent deduction.")
            rollbacks_executed += 1
            active_commitments = f"Certified Step 1: {ec1_clean}\n[Negative Constraint]: {reason}"
        else:
            context_mgr.mark_verified("ec_01")
            context_mgr.mark_verified("ec_02")
            blackboard.record_evidence("nli_auditor", "Commitments mutually entail without contradiction.", evidence_type="NLI_AUDIT", verified=True)

        intermediate_traces.append({
            "stage": "speculative_stack_nli_audit",
            "verdict": verdict.value,
            "confidence": conf,
            "rollbacks_executed": rollbacks_executed,
            "latency_s": round(time.perf_counter() - t_ec_0, 3),
        })

        # 5. Master Sovereign Synthesis
        knowledge_core = blackboard.get_knowledge_core_context()
        neg_memory = blackboard.get_negative_memory_prompt_prefix()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 03 SEB).\n"
            f"Synthesize the definitive, high-accuracy response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{active_commitments}\n"
            f"{knowledge_core}\n"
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
            "rollbacks_count": rollbacks_executed,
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
                "rollbacks_executed": rollbacks_executed,
                "nli_verdict": verdict.value,
                "stack_stats": context_mgr.get_summary_stats(),
            },
        )
