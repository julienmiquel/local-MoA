"""
Architecture Option A: Topo DSEB-A (Fast-NLI Matrix & Disjunctive Epistemic Blackboard MoA).
---------------------------------------------------------------------------------------------
Combines:
- Front-Door Light-LLM Semantic Router (from Topo Omni 01 v2.5).
- Disjunctive JTMS with Soft Bayesian Belief propagation (AND / OR / K_OF_N gates).
- Ultra-Fast Tier-1 Heuristic NLI Matrix (< 15ms per Epistemic Commitment).
- Speculative Physical Context Truncation with Negative Conflict Log Injection.
- Safe AST Read-Only Empirical Grounding.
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
    safe_format,
    sanitize_thinking_output,
)
from local_llm_adk.epistemic.blackboard import EpistemicBlackboard
from local_llm_adk.epistemic.jtms import GateType, EpistemicStatus
from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness
from local_llm_adk.speculative.context_manager import SpeculativeContextManager
from local_llm_adk.speculative.nli_auditor import DualTierNLIAuditor, NLIVerdict


class DSEBOptionAFastMatrixMoA(BaseArchitecture):
    """
    Topo DSEB-A: Disjunctive Speculative Epistemic Blackboard with Fast NLI Matrix.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_dseb_01_fast_matrix_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_dseb_01_fast_matrix_moa",
        )

    def route_intent_light_llm(self, prompt: str) -> str:
        """Light-LLM Semantic Router (0 regex) from Topo Omni 01 v2.5."""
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

        # Step 1: Front-Door Semantic Routing (Topo Omni 01 v2.5 legacy)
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

        # Fast Paths Preservation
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

        elif routed_intent == "DIALOGUE":
            d_res = query_local_ollama(
                model="gemma3n:latest",
                prompt=f"You are a helpful conversational assistant. Respond naturally and concisely:\n\nTask: {prompt}\n\nResponse:",
                temp=0.3,
                max_tokens=200,
            )
            final_text = clean_model_verbiage(d_res.get("response", ""))
            return ArchitectureOutput(
                architecture_tag=self.architecture_tag,
                synthesized_text=final_text,
                final_text=final_text,
                latency_seconds=round(time.perf_counter() - t0, 3),
                iterations=1,
                intermediate_traces=intermediate_traces,
                raw_reasoning_tokens=raw_reasoning,
            )

        # Step 2: DSEB Epistemic Engine Execution
        blackboard = EpistemicBlackboard(session_id=f"dseb_a_{int(time.time()*1000)%10000}")
        context_mgr = SpeculativeContextManager(max_rollbacks=3)

        root_goal = blackboard.add_goal("root", f"Resolve: {prompt[:120]}")

        # Optional RAG Context
        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # Phase A1: Dual Hypotheses Generation (Qwen 0.5B + SmolLM2 1.7B)
        t_prop_0 = time.perf_counter()
        h1_prompt = f"Propose concrete solution hypotheses for the task:\nTask: {prompt}\nContext: {rag_context[:300]}\nHypotheses:"
        h1_res = query_local_ollama(model="qwen2.5:0.5b", prompt=h1_prompt, temp=0.4, max_tokens=220)
        h1_text = clean_model_verbiage(h1_res.get("response", ""))

        h2_prompt = f"Propose an alternative technical approach or edge-case constraints:\nTask: {prompt}\nInitial Thoughts: {h1_text[:200]}\nAlternative:"
        h2_res = query_local_ollama(model="smollm2:1.7b", prompt=h2_prompt, temp=0.3, max_tokens=220)
        h2_text = clean_model_verbiage(h2_res.get("response", ""))

        # Post Hypotheses into JTMS under OR Gate
        h1_node = blackboard.add_hypothesis("hyp_1", h1_text[:250], parent_goal_id="root", gate_type=GateType.OR)
        h2_node = blackboard.add_hypothesis("hyp_2", h2_text[:250], parent_goal_id="root", gate_type=GateType.OR)

        context_mgr.push_checkpoint("cp_01", h1_text[:200], h1_text, snapshot_prompt=prompt, active_hypotheses=["hyp_1"])
        context_mgr.push_checkpoint("cp_02", h2_text[:200], h2_text, snapshot_prompt=f"{prompt}\n\n{h1_text}", parent_id="cp_01", active_hypotheses=["hyp_2"])

        # Phase A2: Tier-1 Fast NLI Matrix Audit (< 15ms)
        t_nli_0 = time.perf_counter()
        verdict, conf, reason = DualTierNLIAuditor.audit_fast_matrix(h1_text, h2_text)
        nli_lat = round(time.perf_counter() - t_nli_0, 4)

        intermediate_traces.append({
            "stage": "tier1_fast_nli_matrix",
            "verdict": verdict.value,
            "confidence": conf,
            "reason": reason,
            "latency_s": nli_lat,
        })

        conflict_prefix = ""
        active_hypotheses_text = f"Hypothesis A: {h1_text}\nHypothesis B: {h2_text}"

        if verdict == NLIVerdict.CONTRADICTION:
            # Epistemic Rollback & Cascade Invalidation on OR-Gate
            blackboard.record_evidence("nli_auditor", reason, evidence_type="NLI_AUDIT", verified=False, linked_node_id="hyp_2")
            blackboard.record_conflict_log("hyp_2", reason, "Maintain logical consistency and prioritize non-conflicting deductions.")
            truncated_prompt, conflict_prefix = context_mgr.rollback("cp_02", reason, "Resolve polarity contradiction.")
            rollbacks_executed += 1
            active_hypotheses_text = f"Hypothesis A (Retained): {h1_text}\n[Negative Constraint]: {reason}"
        else:
            blackboard.record_evidence("nli_auditor", "Hypotheses mutually consistent", evidence_type="NLI_AUDIT", verified=True, linked_node_id="hyp_1")
            blackboard.record_evidence("nli_auditor", "Hypotheses mutually consistent", evidence_type="NLI_AUDIT", verified=True, linked_node_id="hyp_2")

        # Phase A3: Read-Only Empirical Grounding if Code / Math detected
        if routed_intent == "CODE" or "```" in prompt or "def " in prompt or "calculate" in prompt.lower():
            t_probe_0 = time.perf_counter()
            code_extract = ""
            for text in [h1_text, h2_text]:
                match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
                if match:
                    code_extract = match.group(1)
                    break

            if code_extract:
                probe_res = SafeProbeHarness.execute_python_probe(code_extract, timeout_seconds=1.5)
                if probe_res.success:
                    blackboard.record_evidence("safe_probe", f"Output: {probe_res.output}", evidence_type="EMPIRICAL_PROBE", verified=True)
                else:
                    blackboard.record_evidence("safe_probe", f"Error: {probe_res.error}", evidence_type="EMPIRICAL_PROBE", verified=False)
                    blackboard.record_conflict_log("code_probe", probe_res.error[:150], "Fix syntax / runtime exception.")
                    conflict_prefix += f"\n[PROBE ERROR FIX]: {probe_res.error[:150]}\n"

        # Phase A4: Certified Sovereign Synthesis (Gemma 3n)
        knowledge_core = blackboard.get_knowledge_core_context()
        negative_memory = blackboard.get_negative_memory_prompt_prefix()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo DSEB-A).\n"
            f"Synthesize the definitive, high-accuracy response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{active_hypotheses_text}\n"
            f"{knowledge_core}\n"
            f"{negative_memory}\n"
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
            "jtms_summary": blackboard.jtms.to_dict(),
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
                "nli_latency_s": nli_lat,
                "blackboard_summary": blackboard.to_summary_dict(),
            },
        )
