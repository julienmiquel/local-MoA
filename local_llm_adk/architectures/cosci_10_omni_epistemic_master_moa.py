"""
Architecture Cosci 10: Topo Cosci 10 (Omni-Epistemic Master Engine).
---------------------------------------------------------------------
Grand 5-Pattern Unified Sovereign MoA:
Combines ALL 5 Tournament Patterns:
1. Disjunctive JTMS DAG with Soft Bayesian Belief Propagation (DGBS - Idea 1).
2. Safe AST-Gated Empirical Discovery Probing (EDB - Idea 2).
3. Speculative Checkpoint Rollbacks with Physical Context Truncation (SEB - Idea 3).
4. Decentralized ReAct Goal Tree Swarm with Stigmergic Event Broker (RSB - Idea 4).
5. Structured Vector Evidence Anchoring with Mid-Stream Correction Traces (EAB - Idea 5).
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
from local_llm_adk.epistemic.dispatcher import StigmergicDispatcher
from local_llm_adk.epistemic.jtms import GateType, EpistemicStatus
from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness
from local_llm_adk.speculative.context_manager import SpeculativeContextManager
from local_llm_adk.speculative.nli_auditor import DualTierNLIAuditor, NLIVerdict


class Cosci10OmniEpistemicMasterMoA(BaseArchitecture):
    """
    Topo Cosci 10: Omni-Epistemic Master Autonomous Engine (Grand 5-Pattern Unified MoA).
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_10_omni_epistemic_master.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_10_omni_epistemic_master",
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

        # 2. Setup 4-Zone Unified Epistemic Blackboard
        blackboard = EpistemicBlackboard(session_id=f"omni_master_10_{int(time.time()*1000)%10000}")
        dispatcher = StigmergicDispatcher(blackboard)
        context_mgr = SpeculativeContextManager(max_rollbacks=3)

        root_goal = blackboard.add_goal("root_goal", f"Omni Execute: {prompt[:120]}")

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=3)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Multi-Worker Swarm Execution (Formal Reasoner + Boundary Analyst)
        t_swarm_0 = time.perf_counter()
        # Worker 1: Formal Logic Proof (DeepSeek-R1)
        w1_prompt = (
            f"Analyze and prove the core deductive steps for the task:\n"
            f"Task: {prompt}\n"
            f"Context: {rag_context[:250]}\n"
            f"Formal Proof:"
        )
        w1_res = query_local_ollama(model="deepseek-r1:1.5b", prompt=w1_prompt, temp=0.2, max_tokens=300)
        w1_raw = w1_res.get("response", "")
        w1_clean = sanitize_thinking_output(w1_raw).get("clean_text", w1_raw)

        # Worker 2: Boundary & Edge-Case Specialist (SmolLM2 1.7B)
        w2_prompt = (
            f"Identify critical edge cases, boundary conditions, or constraints:\n"
            f"Task: {prompt}\n"
            f"Formal Steps: {w1_clean[:200]}\n"
            f"Edge Cases:"
        )
        w2_res = query_local_ollama(model="smollm2:1.7b", prompt=w2_prompt, temp=0.3, max_tokens=220)
        w2_clean = clean_model_verbiage(w2_res.get("response", ""))

        # Register in JTMS DAG & Speculative Stack
        blackboard.add_hypothesis("h_formal_1", w1_clean[:200], parent_goal_id="root_goal", gate_type=GateType.OR, initial_belief=0.85)
        blackboard.add_hypothesis("h_boundary_2", w2_clean[:200], parent_goal_id="root_goal", gate_type=GateType.OR, initial_belief=0.75)

        context_mgr.push_checkpoint("cp_omni_01", w1_clean[:180], w1_clean, snapshot_prompt=prompt, active_hypotheses=["h_formal_1"])
        context_mgr.push_checkpoint("cp_omni_02", w2_clean[:180], w2_clean, snapshot_prompt=f"{prompt}\n\n{w1_clean}", parent_id="cp_omni_01", active_hypotheses=["h_boundary_2"])

        # 4. Dual-Tier NLI Auditing & Cascade Rollback
        t_nli_0 = time.perf_counter()
        verdict, conf, reason = DualTierNLIAuditor.audit_fast_matrix(w1_clean, w2_clean)

        conflict_prefix = ""
        if verdict == NLIVerdict.CONTRADICTION:
            blackboard.record_evidence("omni_nli", reason, evidence_type="NLI_AUDIT", verified=False, linked_node_id="h_boundary_2")
            blackboard.record_conflict_log("h_boundary_2", reason, "Maintain logical consistency and prune contradicting boundary assertion.")
            truncated_prompt, conflict_prefix = context_mgr.rollback("cp_omni_02", reason, "Refuted inconsistent boundary claim.")
            rollbacks_executed += 1
            active_hypotheses_text = f"Primary Formal Proof: {w1_clean}\n[Pruned Contradiction]: {reason}"
        else:
            blackboard.record_evidence("omni_nli", "Formally Entailed & Harmonized", evidence_type="NLI_AUDIT", verified=True, linked_node_id="h_formal_1")
            blackboard.record_evidence("omni_nli", "Boundary Harmonized", evidence_type="NLI_AUDIT", verified=True, linked_node_id="h_boundary_2")
            active_hypotheses_text = f"Primary Formal Proof: {w1_clean}\nBoundary Analysis: {w2_clean}"

        # 5. Safe AST Empirical Grounding Probe (if Code / Math detected)
        probe_output = ""
        if routed_intent == "CODE" or "```" in prompt or "def " in prompt or "calculate" in prompt.lower() or "gcd" in prompt.lower():
            code_extract = ""
            for text in [w1_clean, w2_clean]:
                match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL)
                if match:
                    code_extract = match.group(1)
                    break

            if code_extract:
                p_res = SafeProbeHarness.execute_python_probe(code_extract, timeout_seconds=2.0)
                probe_output = p_res.output if p_res.success else p_res.error
                blackboard.record_evidence("safe_probe", probe_output, evidence_type="EMPIRICAL_PROBE", verified=p_res.success)
                if not p_res.success:
                    conflict_prefix += f"\n[AST PROBE FIX]: {p_res.error[:150]}\n"

        intermediate_traces.append({
            "stage": "swarm_audit_and_empirical_grounding",
            "nli_verdict": verdict.value,
            "nli_confidence": conf,
            "rollbacks_executed": rollbacks_executed,
            "probe_output": probe_output[:120],
            "latency_s": round(time.perf_counter() - t_swarm_0, 3),
        })

        # 6. Master Sovereign Synthesis
        knowledge_core = blackboard.get_knowledge_core_context()
        neg_memory = blackboard.get_negative_memory_prompt_prefix()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 10 Omni-Epistemic Master).\n"
            f"Synthesize the definitive, high-accuracy, and empirically grounded response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{active_hypotheses_text}\n"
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
                "blackboard_summary": blackboard.to_summary_dict(),
                "rollbacks_executed": rollbacks_executed,
                "nli_verdict": verdict.value,
            },
        )
