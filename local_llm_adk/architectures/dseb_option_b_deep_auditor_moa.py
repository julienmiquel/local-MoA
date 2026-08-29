"""
Architecture Option B: Topo DSEB-B (Deep-LLM Deliberative Proof State Machine & Disjunctive MoA).
--------------------------------------------------------------------------------------------------
Combines:
- Front-Door Light-LLM Semantic Router (from Topo Omni 01 v2.5).
- Disjunctive JTMS with Soft Bayesian Belief propagation (AND / OR / K_OF_N gates).
- Tier-2 Deep-LLM (DeepSeek-R1 / Gemma 3n) Zero-Shot Deliberative NLI Auditing with <think> lemmes.
- Speculative Physical Context Truncation with Formal Refutation Conflict Log.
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


class DSEBOptionBDeepAuditorMoA(BaseArchitecture):
    """
    Topo DSEB-B: Disjunctive Speculative Epistemic Blackboard with Deep-LLM Deliberative Auditor.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_dseb_02_deep_auditor_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_dseb_02_deep_auditor_moa",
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

        # Step 2: DSEB Deep-Auditor Epistemic Engine Execution
        blackboard = EpistemicBlackboard(session_id=f"dseb_b_{int(time.time()*1000)%10000}")
        context_mgr = SpeculativeContextManager(max_rollbacks=3)

        root_goal = blackboard.add_goal("root", f"Formalize: {prompt[:120]}")

        # Optional RAG Context
        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # Phase B1: Deductive Reasoning with Formal Thought Chains (DeepSeek-R1)
        t_prop_0 = time.perf_counter()
        h1_prompt = (
            f"Analyze and prove the core solution steps for the task with explicit deductive lemmes:\n"
            f"Task: {prompt}\n"
            f"Context: {rag_context[:300]}\n"
            f"Deduction:"
        )
        h1_res = query_local_ollama(model="deepseek-r1:1.5b", prompt=h1_prompt, temp=0.2, max_tokens=300)
        h1_raw = h1_res.get("response", "")
        h1_clean = sanitize_thinking_output(h1_raw).get("clean_text", h1_raw)

        # Phase B1b: Counter-Perspective / Edge-Case Proposer (SmolLM2)
        h2_prompt = (
            f"Identify critical boundary conditions, potential edge cases, or counter-examples:\n"
            f"Task: {prompt}\n"
            f"Primary Deductions: {h1_clean[:220]}\n"
            f"Edge Cases & Constraints:"
        )
        h2_res = query_local_ollama(model="smollm2:1.7b", prompt=h2_prompt, temp=0.3, max_tokens=220)
        h2_clean = clean_model_verbiage(h2_res.get("response", ""))

        # Post Hypotheses into JTMS DAG
        h1_node = blackboard.add_hypothesis("hyp_proof_1", h1_clean[:250], parent_goal_id="root", gate_type=GateType.OR)
        h2_node = blackboard.add_hypothesis("hyp_edge_2", h2_clean[:250], parent_goal_id="root", gate_type=GateType.OR)

        context_mgr.push_checkpoint("cp_b01", h1_clean[:200], h1_clean, snapshot_prompt=prompt, active_hypotheses=["hyp_proof_1"])
        context_mgr.push_checkpoint("cp_b02", h2_clean[:200], h2_clean, snapshot_prompt=f"{prompt}\n\n{h1_clean}", parent_id="cp_b01", active_hypotheses=["hyp_edge_2"])

        # Phase B2: Tier-2 Deep-LLM Zero-Shot Deliberative NLI Audit (DeepSeek-R1)
        t_nli_0 = time.perf_counter()
        verdict, conf, reason = DualTierNLIAuditor.audit_deep_llm(
            premise=h1_clean,
            hypothesis=h2_clean,
            model="deepseek-r1:1.5b",
        )
        nli_lat = round(time.perf_counter() - t_nli_0, 3)

        intermediate_traces.append({
            "stage": "tier2_deep_llm_nli_audit",
            "model": "deepseek-r1:1.5b",
            "verdict": verdict.value,
            "confidence": conf,
            "reason": reason,
            "latency_s": nli_lat,
        })

        conflict_prefix = ""
        active_hypotheses_text = f"Primary Formal Proof: {h1_clean}\nEdge-Case Boundary Analysis: {h2_clean}"

        if verdict == NLIVerdict.CONTRADICTION:
            # Epistemic Rollback & Cascade Invalidation
            blackboard.record_evidence("deep_nli_auditor", reason, evidence_type="THEOREM_PROOF", verified=False, linked_node_id="hyp_edge_2")
            blackboard.record_conflict_log("hyp_edge_2", reason, "Adhere to the mathematically proven invariant and avoid contradiction.")
            truncated_prompt, conflict_prefix = context_mgr.rollback("cp_b02", reason, "Refuted inconsistent edge case hypothesis.")
            rollbacks_executed += 1
            active_hypotheses_text = f"Validated Primary Proof: {h1_clean}\n[Formal Conflict Refutation]: {reason}"
        else:
            blackboard.record_evidence("deep_nli_auditor", f"Formal Entailment Certified (Conf: {conf})", evidence_type="THEOREM_PROOF", verified=True, linked_node_id="hyp_proof_1")
            blackboard.record_evidence("deep_nli_auditor", f"Edge Cases Harmonized", evidence_type="THEOREM_PROOF", verified=True, linked_node_id="hyp_edge_2")

        # Phase B3: Safe Empirical Grounding for Mathematical / Code properties
        if routed_intent == "CODE" or "def " in prompt or "```" in prompt or "calculate" in prompt.lower() or "gcd" in prompt.lower():
            code_extract = ""
            for text in [h1_clean, h2_clean]:
                match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
                if match:
                    code_extract = match.group(1)
                    break

            if code_extract:
                probe_res = SafeProbeHarness.execute_python_probe(code_extract, timeout_seconds=2.0)
                if probe_res.success:
                    blackboard.record_evidence("safe_probe", f"Output: {probe_res.output}", evidence_type="EMPIRICAL_PROBE", verified=True)
                else:
                    blackboard.record_evidence("safe_probe", f"Error: {probe_res.error}", evidence_type="EMPIRICAL_PROBE", verified=False)
                    blackboard.record_conflict_log("code_probe", probe_res.error[:150], "Fix syntax / exception.")
                    conflict_prefix += f"\n[PROBE ERROR FIX]: {probe_res.error[:150]}\n"

        # Phase B4: Certified Sovereign Synthesis (Gemma 3n)
        knowledge_core = blackboard.get_knowledge_core_context()
        negative_memory = blackboard.get_negative_memory_prompt_prefix()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo DSEB-B).\n"
            f"Synthesize the definitive, logically proven, and high-accuracy response for the user instruction:\n\n"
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
