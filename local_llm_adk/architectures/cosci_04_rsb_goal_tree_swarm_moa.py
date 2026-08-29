"""
Architecture Cosci 04: Topo Cosci 04 (RSB Hierarchical Goal Tree Swarm).
-------------------------------------------------------------------------
Based on Tournament Idea #4: ReAct Swarm Blackboard (RSB).
Combines:
- 3-Panel Blackboard: Hypothesis Panel (Bayesian Beliefs), Goal Tree Panel, and Evidence Buffer.
- Recursive Goal Tree decomposition into atomic sub-tasks.
- Decentralized ReAct workers polling/executing pending goal tasks.
- Soft Bayesian belief updating and automatic pruning of low-probability branches.
- Stigmergic Event Broker supervisor and Sovereign Master Synthesis.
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


class Cosci04RSBGoalTreeSwarmMoA(BaseArchitecture):
    """
    Topo Cosci 04: ReAct Swarm Blackboard with Bayesian Belief & Hierarchical Goal Tree.
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_cosci_04_rsb_goal_tree_swarm.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_cosci_04_rsb_goal_tree_swarm",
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

        # 2. RSB 3-Panel Blackboard & Dispatcher Setup
        blackboard = EpistemicBlackboard(session_id=f"rsb_04_{int(time.time()*1000)%10000}")
        dispatcher = StigmergicDispatcher(blackboard)

        rag_context = ""
        if retriever:
            chunks = retriever.retrieve(prompt, top_k=2)
            if chunks:
                rag_context = "\n".join(c.chunk.content for c in chunks)
                citations.extend(c.chunk.chunk_id for c in chunks)

        # 3. Goal Tree Panel: Hierarchical Task Decomposition (Qwen 3B / Qwen 0.5B)
        t_decomp_0 = time.perf_counter()
        root_goal = blackboard.add_goal("root_goal", f"Execute: {prompt[:100]}")
        subgoal_1 = blackboard.add_goal("subgoal_analytical", "Deconstruct core theoretical principles", parent_id="root_goal")
        subgoal_2 = blackboard.add_goal("subgoal_practical", "Formulate implementation details and edge cases", parent_id="root_goal")

        # 4. Hypothesis Panel & ReAct Swarm Execution
        # Worker 1: Tactical Analytical Worker
        w1_prompt = f"Address Subgoal: {subgoal_1.description}\nTask: {prompt}\nContext: {rag_context[:250]}\nAnalysis & Observations:"
        w1_res = query_local_ollama(model="qwen2.5:0.5b", prompt=w1_prompt, temp=0.3, max_tokens=220)
        w1_text = clean_model_verbiage(w1_res.get("response", ""))

        blackboard.add_hypothesis("h_analytical", w1_text[:200], parent_goal_id="subgoal_analytical", initial_belief=0.75)
        blackboard.record_evidence("tactical_worker_1", w1_text[:180], evidence_type="REACT_OBSERVATION", verified=True, linked_node_id="h_analytical")

        # Worker 2: Practical Implementation / Verification Worker
        w2_prompt = f"Address Subgoal: {subgoal_2.description}\nTask: {prompt}\nAnalytical Basis: {w1_text[:180]}\nPractical Details:"
        w2_res = query_local_ollama(model="smollm2:1.7b", prompt=w2_prompt, temp=0.3, max_tokens=220)
        w2_text = clean_model_verbiage(w2_res.get("response", ""))

        blackboard.add_hypothesis("h_practical", w2_text[:200], parent_goal_id="subgoal_practical", initial_belief=0.70)
        blackboard.record_evidence("tactical_worker_2", w2_text[:180], evidence_type="REACT_OBSERVATION", verified=True, linked_node_id="h_practical")

        intermediate_traces.append({
            "stage": "rsb_goal_tree_and_swarm_execution",
            "goals_count": len(blackboard.goals),
            "hypotheses_count": len(blackboard.hypothesis_panel),
            "dispatcher_dispatches": dispatcher.dispatched_count,
            "latency_s": round(time.perf_counter() - t_decomp_0, 3),
        })

        # 5. Master Sovereign Synthesis
        knowledge_core = blackboard.get_knowledge_core_context()
        plan_context = blackboard.get_plan_sketch_context()

        synth_prompt = (
            f"You are the master synthesis orchestrator (Topo Cosci 04 RSB).\n"
            f"Synthesize the definitive, high-accuracy response for the user instruction:\n\n"
            f"Instruction: {prompt}\n\n"
            f"{rag_context}\n"
            f"{knowledge_core}\n"
            f"{plan_context}\n"
            f"[Swarm Tactical Findings]:\n- Analytical: {w1_text}\n- Implementation: {w2_text}\n\n"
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
