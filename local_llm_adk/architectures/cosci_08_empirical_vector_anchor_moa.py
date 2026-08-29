"""
Architecture Cosci 08: Topo Cosci 08 (Empirical Vector Anchor Blackboard).
---------------------------------------------------------------------------
Synergy of Tournament Idea #2 (EDB) + Idea #5 (EAB).
Combines:
- Dual-channel ground truth validation (Vector RAG + AST Python Probes).
- Structured Assertion Log and Evidence Anchor on Epistemic Blackboard.
- In-flight discrepancy detection across empirical or semantic channels.
- Mid-stream Correction Traces reconciling contradictory assertions.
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
from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness
from local_llm_adk.speculative.nli_auditor import DualTierNLIAuditor, NLIVerdict


class Cosci08EmpiricalVectorAnchorMoA(BaseArchitecture):
    """
    Topo Cosci 08: Executable Code Grounding + Vector Evidence Anchoring Blackboard.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_08_empirical_vector_anchor.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_08_empirical_vector_anchor",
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

        # 2. Setup Dual-Anchor Blackboard
        blackboard = EpistemicBlackboard(session_id=f"emp_vec_08_{int(time.time()*1000)%10000}")

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Reasoner: Formulate Assertions and Invariant Probes
        t_reason_0 = time.perf_counter()
        r_prompt = (
            f"Provide the core solution assertions and include a Python validation probe in ```python ``` to verify empirical properties:\n"
            f"Task: {prompt}\n"
            f"Context: {rag_context[:250]}\n"
            f"Assertions & Code Probe:"
        )
        r_res = query_local_ollama(model="qwen2.5:3b", prompt=r_prompt, temp=0.2, max_tokens=350)
        r_text = clean_model_verbiage(r_res.get("response", ""))

        blackboard.record_assertion("ass_dual_01", r_text[:200], source_step=1)

        # 4. Channel 1: Safe AST Empirical Grounding
        probe_code = ""
        match = re.search(r"```python\s*(.*?)\s*```", r_text, re.DOTALL)
        if match:
            probe_code = match.group(1).strip()

        probe_output = ""
        probe_ok = True
        if probe_code:
            p_res = SafeProbeHarness.execute_python_probe(probe_code, timeout_seconds=2.0)
            probe_ok = p_res.success
            probe_output = p_res.output if p_res.success else p_res.error
            blackboard.record_evidence_anchor(
                assertion_id="ass_dual_01",
                evidence_text=probe_output[:180],
                source_type="SAFE_PROBE",
                confidence=1.0 if p_res.success else 0.2,
                contradicts=not p_res.success,
            )

        # 5. Channel 2: Vector RAG Grounding
        if rag_context:
            blackboard.record_evidence_anchor(
                assertion_id="ass_dual_01",
                evidence_text=rag_context[:180],
                source_type="VECTOR_RAG",
                confidence=0.90,
                contradicts=False,
            )

        intermediate_traces.append({
            "stage": "dual_anchor_grounding",
            "has_probe": bool(probe_code),
            "probe_success": probe_ok,
            "latency_s": round(time.perf_counter() - t_reason_0, 3),
        })

        # 6. Master Sovereign Synthesis
        anchor_context = blackboard.get_evidence_anchor_context()
        knowledge_core = blackboard.get_knowledge_core_context()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 08 Empirical-Vector Anchor).\n"
            f"Synthesize the definitive, multi-anchored response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{knowledge_core}\n"
            f"{anchor_context}\n"
            f"[Reasoner Output]: {r_text}\n"
            f"[Empirical Probe Output]: {probe_output}\n\n"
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
