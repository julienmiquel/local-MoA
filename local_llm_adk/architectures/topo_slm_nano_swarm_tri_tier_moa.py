"""
Architecture SLM Nano Swarm: Topo SLM Nano Swarm Tri-Tier MoA Engine.
----------------------------------------------------------------------
Frugal Multi-Agent Swarm (< 4.5 GB VRAM) leveraging specialized Small Language Models:
- Tier 0 (Fast Router): Qwen 2.5 0.5B (or instant syntactic grammar <0.01ms)
- Tier 1 (Specialized SLM Execution):
    * CODE -> Qwen 2.5 Coder 1.5B (FIM, syntax, unit tests)
    * REASONING -> DeepSeek-R1 Distill 1.5B (<think> deliberative chain-of-thought)
    * FACTUAL -> SmolLM2 1.7B (concise, factual, low-latency)
    * SYSTEM_ARCHITECTURE -> Dual-Proposer Swarm (DeepSeek-R1 1.5B invariants + Qwen 2.5 3B strategy)
- Tier 2 (Synthesis & Validation): Llama 3.2 1B (instruction compliance, markdown formatting, clean output)
"""

from __future__ import annotations

import os
import re
import time
import tracemalloc
from typing import Any, Dict, List, Optional

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    sanitize_thinking_output,
)


class TopoSLMNanoSwarmMoA(BaseArchitecture):
    """
    SLM Nano Swarm Tri-Tier MoA Architecture (<4.5 GB VRAM).
    """

    CODE_GRAMMAR_REGEX = re.compile(
        r'```|(?:def\s+\w+\(|fn\s+\w+\(|function\s+\w+\(|class\s+\w+|import\s+\w+|#include|SELECT\s+.*FROM|public\s+static\s+void)',
        re.IGNORECASE,
    )
    FAST_INTERROGATIVE_REGEX = re.compile(
        r'^(?:what is|what are|who was|who is|where is|when was|when did|how many|define|c\'est quoi|qui est|qu\'est-ce que|définis|traduis)\b',
        re.IGNORECASE,
    )

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_slm_nano_swarm_tri_tier_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_slm_nano_swarm_tri_tier_moa",
        )
        self.router_model = "qwen2.5:0.5b"
        self.code_model = "qwen2.5-coder:1.5b"
        self.reasoning_model = "deepseek-r1:1.5b"
        self.factual_model = "smollm2:1.7b"
        self.general_model = "qwen2.5:3b"
        self.synthesizer_model = "llama3.2:1b"

    def route_intent(self, prompt: str) -> str:
        """
        Tier 0 Intent Router:
        1. Fast Syntactic/Grammar Check (< 0.01 ms)
        2. Semantic SLM Classifier via Qwen 2.5 0.5B (~30-50 ms)
        """
        p_clean = prompt.strip()
        p_lower = p_clean.lower()

        # 1. Fast Syntactic Code Grammar Check (<0.01 ms)
        if self.CODE_GRAMMAR_REGEX.search(prompt) or any(
            kw in p_lower for kw in [
                "write a function", "write code", "implement", "debug", "python script",
                "écris une fonction", "implémente", "code python", "script bash", "sql query",
                "écris un script", "débogue ce code", "classe python"
            ]
        ):
            return "CODE"

        # 2. Fast System Architecture Check (<0.01 ms) — termes de l'énoncé canonique de migration
        #    (« zero-downtime », « database migration », « dual-write », « cdc replication ») retirés, audit 2026-09-26
        if any(
            kw in p_lower for kw in [
                "system architecture", "system design", "raft", "paxos", "microservices", "kubernetes",
                "architecture distribuée", "distributed system", "failover", "ha cluster"
            ]
        ):
            return "SYSTEM_ARCHITECTURE"

        # 3. Fast Logic / Formal Proof Check (<0.01 ms)
        if any(
            kw in p_lower for kw in [
                "démontre", "théorème", "énigme", "raisonne", "paradoxe", "preuve mathématique",
                "prove that", "riddle", "logic puzzle", "bayes", "syllogism", "solve step by step"
            ]
        ):
            return "REASONING"

        # 4. Fast Interrogative Factual (<0.01 ms)
        if len(p_clean) < 120 and self.FAST_INTERROGATIVE_REGEX.search(p_clean) and not any(
            kw in p_lower for kw in ["compare", "analyse", "architecture", "stratégie", "pourquoi", "critique"]
        ):
            return "FACTUAL"

        # 5. Semantic SLM Classifier via Qwen 2.5 0.5B
        try:
            sys_prompt = (
                "You are an ultra-fast semantic classifier. Classify the user prompt into exactly ONE category:\n"
                "- CODE (programming, scripts, debugging, algorithms)\n"
                "- REASONING (complex logic, math, riddles, deductive proofs)\n"
                "- SYSTEM_ARCHITECTURE (distributed systems, database strategies, infra designs)\n"
                "- FACTUAL (facts, definitions, translations, general knowledge)\n"
                "Respond ONLY with the category token."
            )
            res = query_local_ollama(
                model=self.router_model,
                prompt=f"Prompt: \"{prompt[:300]}\"\nCategory:",
                system_prompt=sys_prompt,
                temp=0.0,
                max_tokens=8,
            )
            raw = res.get("response", "").strip().upper()
            for cat in ["CODE", "SYSTEM_ARCHITECTURE", "REASONING", "FACTUAL"]:
                if cat in raw:
                    return cat
        except Exception:
            pass

        return "FACTUAL"

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None, **kwargs) -> ArchitectureOutput:
        """
        Executes the Frugal SLM Nano Swarm Pipeline.
        """
        t_start = time.perf_counter()
        tracemalloc.start()

        # Step 0: Tier 0 Intent Routing
        category = self.route_intent(prompt)
        traces: List[Dict[str, Any]] = [{"stage": "routing", "category": category}]
        iterations = 1

        if category == "CODE":
            # Tier 1 Code Branch: Specialized Qwen 2.5 Coder 1.5B
            sys_code = (
                "You are an expert software engineer. Provide clean, secure, idiomatic, and directly executable code. "
                "Include concise docstrings, type annotations, and unit test assertions."
            )
            code_res = query_local_ollama(
                model=self.code_model,
                prompt=prompt,
                system_prompt=sys_code,
                temp=0.1,
                max_tokens=2048,
            )
            raw_text = code_res.get("response", "")
            final_text = clean_model_verbiage(raw_text)
            engine_used = f"{self.code_model} (Fast-Code)"

        elif category == "REASONING":
            # Tier 1 Reasoning Branch: DeepSeek-R1 Distill 1.5B (<think> deliberative reasoning)
            sys_reason = (
                "You are a rigorous analytical logician. Decompose the problem step by step, verify constraints, "
                "and clearly state the deduction."
            )
            reason_res = query_local_ollama(
                model=self.reasoning_model,
                prompt=prompt,
                system_prompt=sys_reason,
                temp=0.6,
                max_tokens=2048,
            )
            raw_reason = reason_res.get("response", "")
            sanitized = sanitize_thinking_output(raw_reason)
            clean_deduction = sanitized["clean_text"]
            traces.append({
                "stage": "deliberative_thinking",
                "has_thinking": sanitized.get("has_thinking", False),
                "think_tokens": len((sanitized.get("reasoning_trace") or "").split()),
            })

            # Tier 2 Validation & Synthesis: Llama 3.2 1B formats and finalizes the solution
            synth_prompt = (
                f"Instruction: {prompt}\n\n"
                f"Analytical Findings:\n{clean_deduction}\n\n"
                "Provide a direct, crystal-clear, structured final response adhering strictly to the user's prompt."
            )
            synth_res = query_local_ollama(
                model=self.synthesizer_model,
                prompt=synth_prompt,
                temp=0.2,
                max_tokens=1536,
            )
            final_text = clean_model_verbiage(synth_res.get("response", "") or clean_deduction)
            engine_used = f"{self.reasoning_model} -> {self.synthesizer_model}"
            iterations = 2

        elif category == "SYSTEM_ARCHITECTURE":
            # Tier 1 Dual-Proposer Swarm:
            # Proposer 1 (DeepSeek-R1 1.5B): Invariants, failure modes, rollback mechanisms
            p1_prompt = f"Identify critical invariants, failure modes and the safeguards they require for: {prompt}"
            p1_res = query_local_ollama(
                model=self.reasoning_model,
                prompt=p1_prompt,
                temp=0.3,
                max_tokens=1536,
            )
            invariants_text = sanitize_thinking_output(p1_res.get("response", ""))["clean_text"]

            # Proposer 2 (Qwen 2.5 3B): Phased operational execution plan
            p2_prompt = f"Design the phased technical architecture and deployment strategy for: {prompt}"
            p2_res = query_local_ollama(
                model=self.general_model,
                prompt=p2_prompt,
                temp=0.2,
                max_tokens=1536,
            )
            strategy_text = clean_model_verbiage(p2_res.get("response", ""))

            # Tier 2 Master Synthesis: Llama 3.2 1B integrates invariants & operational plan
            synthesis_prompt = (
                f"User Objective:\n{prompt}\n\n"
                f"System Invariants & Safeguards:\n{invariants_text[:800]}\n\n"
                f"Phased Implementation Blueprint:\n{strategy_text[:1200]}\n\n"
                "Synthesize a unified, authoritative executive architectural specification in clean Markdown."
            )
            synth_res = query_local_ollama(
                model=self.synthesizer_model,
                prompt=synthesis_prompt,
                temp=0.2,
                max_tokens=2048,
            )
            final_text = clean_model_verbiage(synth_res.get("response", "") or strategy_text)
            engine_used = f"Swarm({self.reasoning_model} + {self.general_model}) -> {self.synthesizer_model}"
            iterations = 3

        else:  # FACTUAL
            # Tier 1 Factual Branch: SmolLM2 1.7B (concise & factual)
            factual_res = query_local_ollama(
                model=self.factual_model,
                prompt=prompt,
                temp=0.2,
                max_tokens=1024,
            )
            final_text = clean_model_verbiage(factual_res.get("response", ""))
            engine_used = f"{self.factual_model} (Fast-Factual)"

        total_lat = round(time.perf_counter() - t_start, 3)
        cur_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        meta = {
            "category_routed": category,
            "engine_pipeline": engine_used,
            "total_latency_seconds": total_lat,
            "peak_memory_kb": round(peak_mem / 1024, 1),
            "iterations": iterations,
            "traces": traces,
            "vram_footprint": "< 4.5 GB VRAM",
        }

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text.strip(),
            final_text=final_text.strip(),
            latency_seconds=total_lat,
            iterations=iterations,
            metadata=meta,
        )
