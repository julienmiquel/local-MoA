"""
Architecture Cosci 06: Topo Cosci 06 (Neuro-Symbolic JTMS Empirical Prober).
-----------------------------------------------------------------------------
Synergy of Tournament Idea #1 (DGBS) + Idea #2 (EDB).
Combines:
- Disjunctive Justification Truth Maintenance System (JTMS DAG).
- Automated AST Python unit probe generation from hypothesis nodes.
- Safe in-memory execution via SafeProbeHarness.
- Deterministic truth-flipping in the JTMS DAG triggering algebraic cascade evaluations.
- Sovereign Master Synthesis on the verified proof graph.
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
from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness


class Cosci06JTMSEmpiricalProberMoA(BaseArchitecture):
    """
    Topo Cosci 06: Neuro-Symbolic JTMS with Safe AST Empirical Probing.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_06_jtms_empirical_prober.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_06_jtms_empirical_prober",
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

        # 2. Setup JTMS DAG
        blackboard = EpistemicBlackboard(session_id=f"jtms_probe_06_{int(time.time()*1000)%10000}")
        root_goal = blackboard.add_goal("root_goal", f"Formulate and verify: {prompt[:100]}")

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Propose Hypotheses with Python Unit Probes
        t_prop_0 = time.perf_counter()
        hyp_prompt = (
            f"Formulate a solution hypothesis and a concise Python verification probe (in ```python ```) to test its mathematical/algorithmic validity:\n"
            f"Task: {prompt}\n"
            f"Hypothesis & Python Probe:"
        )
        hyp_res = query_local_ollama(model="qwen2.5:0.5b", prompt=hyp_prompt, temp=0.3, max_tokens=280)
        hyp_text = clean_model_verbiage(hyp_res.get("response", ""))

        node_1 = blackboard.add_hypothesis("hyp_emp_1", hyp_text[:200], parent_goal_id="root_goal", gate_type=GateType.OR)

        # 4. AST-Safe Empirical Execution
        probe_code = ""
        match = re.search(r"```python\s*(.*?)\s*```", hyp_text, re.DOTALL)
        if match:
            probe_code = match.group(1).strip()

        probe_output = ""
        probe_passed = True
        if probe_code:
            exec_res = SafeProbeHarness.execute_python_probe(probe_code, timeout_seconds=2.0)
            probe_passed = exec_res.success
            probe_output = exec_res.output if exec_res.success else exec_res.error
            blackboard.record_evidence("jtms_probe", probe_output, evidence_type="EMPIRICAL_PROBE", verified=exec_res.success, linked_node_id="hyp_emp_1")

        intermediate_traces.append({
            "stage": "jtms_empirical_probe",
            "probe_executed": bool(probe_code),
            "probe_passed": probe_passed,
            "probe_output": probe_output[:120],
            "jtms_summary": blackboard.jtms.to_dict(),
            "latency_s": round(time.perf_counter() - t_prop_0, 3),
        })

        # 5. Master Sovereign Synthesis
        knowledge_core = blackboard.get_knowledge_core_context()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 06 JTMS-Prober).\n"
            f"Synthesize the definitive, empirically proven response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{knowledge_core}\n"
            f"[Empirical Probe Output]: {probe_output}\n"
            f"[Hypothesis]: {hyp_text}\n\n"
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
