"""
Architecture Cosci 02: Topo Cosci 02 (EDB Empirical Sandbox Grounder).
-----------------------------------------------------------------------
Based on Tournament Idea #2: Empirical Discovery Blackboard (EDB).
Combines:
- Shared Blackboard (Objective, Fact Base, Hypothesis Queue, Plan Sketch).
- Code-as-Reasoning Probe Generator writing self-contained Python unit probes.
- AST-guarded SafeProbeHarness in-memory sandbox execution.
- Reflexion-driven opportunistic planning updating the Fact Base.
- Sovereign Master Synthesis on empirically certified truth state.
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


class Cosci02EDBEmpiricalProbeMoA(BaseArchitecture):
    """
    Topo Cosci 02: Empirical Discovery Blackboard with Active AST Probing & Reflexion.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_02_edb_empirical_probe.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_02_edb_empirical_probe",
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

        # 2. Setup EDB Blackboard
        blackboard = EpistemicBlackboard(session_id=f"edb_02_{int(time.time()*1000)%10000}")
        blackboard.add_plan_task("task_01", f"Analyze and prove: {prompt[:100]}")

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Probe Generator (Code-as-Reasoning)
        t_probe_gen_0 = time.perf_counter()
        probe_prompt = (
            f"You are a code-as-reasoning probe generator.\n"
            f"Write a tiny, self-contained, read-only Python probe script (under 12 lines) to compute, test, or verify the core logic/invariants for the task.\n"
            f"Only use built-in math/string logic. Print the exact computed result.\n\n"
            f"Task: {prompt}\n\n"
            f"Python Script (in ```python ``` block):"
        )
        probe_res = query_local_ollama(model="qwen2.5:0.5b", prompt=probe_prompt, temp=0.2, max_tokens=250)
        probe_raw = probe_res.get("response", "")
        clean_probe = sanitize_thinking_output(probe_raw).get("clean_text", probe_raw)

        # Extract Python probe
        probe_code = ""
        match = re.search(r"```python\s*(.*?)\s*```", clean_probe, re.DOTALL)
        if match:
            probe_code = match.group(1).strip()

        # 4. AST-Guarded Sandbox Execution
        probe_output = ""
        probe_success = False
        if probe_code:
            exec_res = SafeProbeHarness.execute_python_probe(probe_code, timeout_seconds=2.0)
            probe_success = exec_res.success
            probe_output = exec_res.output if exec_res.success else f"Error: {exec_res.error[:150]}"
            blackboard.record_evidence("ast_sandbox", probe_output, evidence_type="EMPIRICAL_PROBE", verified=exec_res.success)
            blackboard.update_plan_task_probe("task_01", probe_output, exec_res.success)

        intermediate_traces.append({
            "stage": "empirical_probe_execution",
            "probe_code_extracted": bool(probe_code),
            "probe_success": probe_success,
            "probe_output": probe_output[:150],
            "latency_s": round(time.perf_counter() - t_probe_gen_0, 3),
        })

        # 5. Reflexion Planner: Adjust Plan Sketch & Fact Base
        t_refl_0 = time.perf_counter()
        refl_prompt = (
            f"Evaluate the empirical probe results and provide a refined solution breakdown:\n"
            f"Task: {prompt}\n"
            f"Empirical Output: {probe_output}\n"
            f"Reflexion & Refined Solution Structure:"
        )
        refl_res = query_local_ollama(model="smollm2:1.7b", prompt=refl_prompt, temp=0.3, max_tokens=250)
        refl_text = clean_model_verbiage(refl_res.get("response", ""))

        # 6. Master Sovereign Synthesis
        knowledge_core = blackboard.get_knowledge_core_context()
        plan_context = blackboard.get_plan_sketch_context()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 02 EDB).\n"
            f"Synthesize the definitive, empirically grounded response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{knowledge_core}\n"
            f"{plan_context}\n"
            f"[Reflexion Breakdown]: {refl_text}\n\n"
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
                "probe_success": probe_success,
            },
        )
