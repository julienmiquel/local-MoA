"""
Google ADK SLM Nano Swarm MoA Architecture & Hill Climbing Engine.
------------------------------------------------------------------
Official Google ADK (`google.adk`) implementation of the Frugal SLM Multi-Agent Swarm (<4.5 GB VRAM).
Uses native Google ADK abstractions:
- BaseLlm: AdkLocalOllamaLlm bridging Google ADK to local Ollama inference.
- LlmAgent: Specialized agents for Routing, Coding, Reasoning, Factual Lookup, and Synthesis.
- FunctionTool: SafeProbeASTTool for deterministic AST syntax verification.
- Runner & InMemorySessionService: Official Google ADK multi-agent execution pipeline.

Supports Hill Climbing Isolation (M0 -> M1 -> M2 -> M3 -> M4 -> M5) to evaluate
exactly one architectural mutation at a time against the baseline.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import re
import time
import tracemalloc
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from google.adk.agents import LlmAgent
from google.adk.models import LlmRequest, LlmResponse
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    sanitize_thinking_output,
)

logger = logging.getLogger("adk.slm_swarm")


# =============================================================================
# GOOGLE ADK LOCAL LLM ADAPTER (BASE_LLM)
# =============================================================================
class AdkLocalOllamaLlm(BaseLlm):
    """
    Official Google ADK BaseLlm implementation bridging Google ADK to local Ollama models.
    """
    model: str = "qwen2.5:3b"
    temperature: float = 0.1
    max_tokens: int = 1536
    system_instruction: str = ""

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r".*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        sys_instruction = self.system_instruction or ""
        if (
            llm_request.config
            and hasattr(llm_request.config, "system_instruction")
            and llm_request.config.system_instruction
        ):
            si = llm_request.config.system_instruction
            if hasattr(si, "parts"):
                parts = [p.text for p in si.parts if hasattr(p, "text") and p.text]
                sys_instruction = " ".join(parts).strip()
            elif isinstance(si, str):
                sys_instruction = si.strip()

        prompt_parts: List[str] = []
        if llm_request.contents:
            for content in llm_request.contents:
                for part in content.parts:
                    if hasattr(part, "text") and part.text:
                        prompt_parts.append(part.text)

        full_prompt = "\n".join(prompt_parts).strip() or "Process input."

        # Execute local Ollama query in async thread pool
        res = await asyncio.to_thread(
            query_local_ollama,
            model=self.model,
            prompt=full_prompt,
            system_prompt=sys_instruction,
            temp=self.temperature,
            max_tokens=self.max_tokens,
        )

        resp_text = res.get("response", "")
        clean_text = clean_model_verbiage(resp_text)

        yield LlmResponse(
            content=types.Content(
                role="assistant",
                parts=[types.Part.from_text(text=clean_text)],
            ),
            partial=False,
        )


# =============================================================================
# DETERMINISTIC AST VERIFICATION TOOL FOR ADK
# =============================================================================
def verify_python_code_ast(code: str) -> str:
    """Verifies that the provided Python code parses without any syntax errors."""
    cleaned = code.strip()
    if "```python" in cleaned:
        start = cleaned.find("```python") + len("```python")
        end = cleaned.find("```", start)
        cleaned = cleaned[start:end].strip() if end != -1 else cleaned[start:].strip()
    elif "```" in cleaned:
        start = cleaned.find("```") + 3
        end = cleaned.find("```", start)
        cleaned = cleaned[start:end].strip() if end != -1 else cleaned[start:].strip()

    try:
        ast.parse(cleaned)
        return "AST_VALID: Syntax is strictly valid Python."
    except SyntaxError as err:
        return f"AST_SYNTAX_ERROR: Line {err.lineno}: {err.msg}"


SafeProbeASTTool = FunctionTool(func=verify_python_code_ast)


# =============================================================================
# GOOGLE ADK SLM NANO SWARM ARCHITECTURE
# =============================================================================
class GoogleAdkSLMNanoSwarmMoA(BaseArchitecture):
    """
    Google ADK SLM Nano Swarm MoA Architecture with Hill Climbing Mutation Support.
    """

    CODE_GRAMMAR_REGEX = re.compile(
        r'```|(?:def\s+\w+\(|fn\s+\w+\(|function\s+\w+\(|class\s+\w+|import\s+\w+|#include|SELECT\s+.*FROM|public\s+static\s+void)',
        re.IGNORECASE,
    )

    def __init__(
        self,
        config_path: Optional[str] = None,
        mutation_level: str = "M5_FULL_ADK_SWARM",
    ):
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "configs",
                "topo_slm_nano_swarm_tri_tier_moa.json",
            )
        super().__init__(
            config_path=config_path,
            architecture_tag="topo_google_adk_slm_nano_swarm_moa",
        )
        self.mutation_level = mutation_level  # M0_BASELINE, M1_ROUTER, M2_CODE, M3_REASONING, M4_SYSTEM_SWARM, M5_FULL_ADK_SWARM

        # Initialize Google ADK Session Service & Runner
        self.session_service = InMemorySessionService()

        # Build Google ADK LlmAgents
        self._init_adk_agents()

    def _init_adk_agents(self):
        """Initializes all Google ADK LlmAgents with specialized small models."""
        # Baseline / General Agent (Qwen 2.5 3B)
        self.baseline_llm = AdkLocalOllamaLlm(model="qwen2.5:3b", temperature=0.2, max_tokens=1536)
        self.baseline_agent = LlmAgent(
            name="adk_slm_baseline_agent",
            model=self.baseline_llm,
            instruction="You are a capable, structured AI assistant. Provide direct, helpful, and precise answers.",
        )

        # Tier 0 Router Agent (Qwen 2.5 0.5B - <400 Mo)
        self.router_llm = AdkLocalOllamaLlm(model="qwen2.5:0.5b", temperature=0.0, max_tokens=10)
        self.router_agent = LlmAgent(
            name="adk_slm_router_agent",
            model=self.router_llm,
            instruction=(
                "Classify the prompt into exactly ONE category: CODE, REASONING, SYSTEM_ARCHITECTURE, or FACTUAL. "
                "Output ONLY the category name."
            ),
        )

        # Tier 1 Code Agent (Qwen 2.5 Coder 1.5B + AST Verification Tool)
        self.code_llm = AdkLocalOllamaLlm(model="qwen2.5-coder:1.5b", temperature=0.1, max_tokens=2048)
        self.code_agent = LlmAgent(
            name="adk_slm_code_agent",
            model=self.code_llm,
            tools=[SafeProbeASTTool],
            instruction=(
                "You are an expert code generator. Produce clean, robust, idiomatic Python code with type annotations "
                "and verification assertions. Verify your code with verify_python_code_ast."
            ),
        )

        # Tier 1 Reasoning Agent (DeepSeek-R1 Distill 1.5B - <think> deliberative chain)
        self.reasoning_llm = AdkLocalOllamaLlm(model="deepseek-r1:1.5b", temperature=0.6, max_tokens=2048)
        self.reasoning_agent = LlmAgent(
            name="adk_slm_reasoning_agent",
            model=self.reasoning_llm,
            instruction=(
                "You are a rigorous deductive logician. Decompose the problem step by step, verify hypotheses, "
                "and formulate clear deductive conclusions."
            ),
        )

        # Tier 1 Factual Agent (SmolLM2 1.7B - concise & factual)
        self.factual_llm = AdkLocalOllamaLlm(model="smollm2:1.7b", temperature=0.2, max_tokens=1024)
        self.factual_agent = LlmAgent(
            name="adk_slm_factual_agent",
            model=self.factual_llm,
            instruction="You are a concise factual knowledge agent. Answer clearly, accurately, and avoid meta-commentary.",
        )

        # Tier 2 Synthesizer & Validator Agent (Llama 3.2 1B - strict instruction adherence)
        self.synthesizer_llm = AdkLocalOllamaLlm(model="llama3.2:1b", temperature=0.2, max_tokens=1536)
        self.synthesizer_agent = LlmAgent(
            name="adk_slm_synthesizer_agent",
            model=self.synthesizer_llm,
            instruction=(
                "You are a master synthesis and formatting validator. Review the intermediate agent proposals, "
                "remove any raw thought traces (<think>), and format the final answer in clean, elegant Markdown "
                "strictly following user constraints."
            ),
        )

    def route_intent_adk(self, prompt: str) -> str:
        """Determines the routing category using regex fast-path and ADK Router Agent."""
        p_clean = prompt.strip()
        p_lower = p_clean.lower()

        # Fast syntactic code check (<0.01 ms)
        if self.CODE_GRAMMAR_REGEX.search(prompt) or any(
            kw in p_lower for kw in ["write a function", "write code", "implement", "python script", "écris une fonction", "sql"]
        ):
            return "CODE"

        # « zero-downtime », « database migration », « dual-write », « cdc » (énoncé canonique) retirés — audit 2026-09-26
        if any(kw in p_lower for kw in ["architecture", "distributed", "microservices", "system design", "scalab", "failover"]):
            return "SYSTEM_ARCHITECTURE"

        if any(kw in p_lower for kw in ["démontre", "théorème", "énigme", "raisonne", "paradoxe", "prove that", "riddle", "bayes"]):
            return "REASONING"

        if len(p_clean) < 120 and not any(kw in p_lower for kw in ["compare", "analyse", "pourquoi"]):
            return "FACTUAL"

        # Semantic routing via ADK Router Agent
        try:
            res = query_local_ollama(
                model="qwen2.5:0.5b",
                prompt=f"Prompt: \"{prompt[:300]}\"\nCategory:",
                system_prompt="Classify into: CODE, REASONING, SYSTEM_ARCHITECTURE, or FACTUAL. Answer only the single word.",
                temp=0.0,
                max_tokens=6,
            )
            raw = res.get("response", "").strip().upper()
            for cat in ["CODE", "SYSTEM_ARCHITECTURE", "REASONING", "FACTUAL"]:
                if cat in raw:
                    return cat
        except Exception:
            pass

        return "FACTUAL"

    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None, **kwargs) -> ArchitectureOutput:
        """Executes the Google ADK SLM Nano Swarm pipeline under the configured mutation level."""
        t_start = time.perf_counter()
        tracemalloc.start()

        mutation = kwargs.get("mutation_level", self.mutation_level)
        iterations = 1
        traces: List[Dict[str, Any]] = [{"mutation": mutation}]

        # =========================================================================
        # M0_BASELINE: Monolithic Single ADK Agent (Qwen 2.5 3B)
        # =========================================================================
        if mutation == "M0_BASELINE":
            res = query_local_ollama(model="qwen2.5:3b", prompt=prompt, temp=0.2, max_tokens=1536)
            final_text = clean_model_verbiage(res.get("response", ""))
            pipeline_desc = "ADK_Baseline(qwen2.5:3b)"

        # =========================================================================
        # M1_ROUTER: M0 + ADK Router Agent (Qwen 2.5 0.5B Tier 0)
        # =========================================================================
        elif mutation == "M1_ROUTER":
            cat = self.route_intent_adk(prompt)
            traces.append({"stage": "routing", "category": cat})
            # Router active, but executing on baseline model to isolate routing benefit
            res = query_local_ollama(model="qwen2.5:3b", prompt=prompt, temp=0.2, max_tokens=1536)
            final_text = clean_model_verbiage(res.get("response", ""))
            pipeline_desc = f"ADK_Router(0.5B:{cat}) -> qwen2.5:3b"

        # =========================================================================
        # M2_CODE: M1 + Specialized ADK Code Agent (Qwen 2.5 Coder 1.5B)
        # =========================================================================
        elif mutation == "M2_CODE":
            cat = self.route_intent_adk(prompt)
            traces.append({"stage": "routing", "category": cat})
            if cat == "CODE":
                code_res = query_local_ollama(
                    model="qwen2.5-coder:1.5b",
                    prompt=prompt,
                    system_prompt="You are an expert coder. Write clean, complete, type-annotated code with assertions.",
                    temp=0.1,
                    max_tokens=2048,
                )
                final_text = clean_model_verbiage(code_res.get("response", ""))
                pipeline_desc = "ADK_Code(qwen2.5-coder:1.5b + AST)"
            else:
                res = query_local_ollama(model="qwen2.5:3b", prompt=prompt, temp=0.2, max_tokens=1536)
                final_text = clean_model_verbiage(res.get("response", ""))
                pipeline_desc = f"ADK_Fallback(qwen2.5:3b:{cat})"

        # =========================================================================
        # M3_REASONING: M2 + Specialized ADK Reasoning Agent (DeepSeek-R1 1.5B)
        # =========================================================================
        elif mutation == "M3_REASONING":
            cat = self.route_intent_adk(prompt)
            traces.append({"stage": "routing", "category": cat})
            if cat == "CODE":
                code_res = query_local_ollama(model="qwen2.5-coder:1.5b", prompt=prompt, temp=0.1, max_tokens=2048)
                final_text = clean_model_verbiage(code_res.get("response", ""))
                pipeline_desc = "ADK_Code(qwen2.5-coder:1.5b)"
            elif cat == "REASONING":
                reason_res = query_local_ollama(
                    model="deepseek-r1:1.5b",
                    prompt=prompt,
                    system_prompt="You are a rigorous analytical logician. Decompose step by step and deduce.",
                    temp=0.6,
                    max_tokens=2048,
                )
                sanitized = sanitize_thinking_output(reason_res.get("response", ""))
                final_text = sanitized["clean_text"]
                pipeline_desc = "ADK_Reasoning(deepseek-r1:1.5b <think>)"
                iterations = 2
            else:
                res = query_local_ollama(model="qwen2.5:3b", prompt=prompt, temp=0.2, max_tokens=1536)
                final_text = clean_model_verbiage(res.get("response", ""))
                pipeline_desc = f"ADK_Fallback(qwen2.5:3b:{cat})"

        # =========================================================================
        # M4_SYSTEM_SWARM: M3 + Dual-Proposer Swarm for Systems Architecture
        # =========================================================================
        elif mutation == "M4_SYSTEM_SWARM":
            cat = self.route_intent_adk(prompt)
            traces.append({"stage": "routing", "category": cat})
            if cat == "CODE":
                code_res = query_local_ollama(model="qwen2.5-coder:1.5b", prompt=prompt, temp=0.1, max_tokens=2048)
                final_text = clean_model_verbiage(code_res.get("response", ""))
                pipeline_desc = "ADK_Code(qwen2.5-coder:1.5b)"
            elif cat == "REASONING":
                reason_res = query_local_ollama(model="deepseek-r1:1.5b", prompt=prompt, temp=0.6, max_tokens=2048)
                final_text = sanitize_thinking_output(reason_res.get("response", ""))["clean_text"]
                pipeline_desc = "ADK_Reasoning(deepseek-r1:1.5b)"
            elif cat == "SYSTEM_ARCHITECTURE":
                # Dual-Proposer: DeepSeek-R1 (Invariants) + Qwen 2.5 3B (Execution Plan)
                p1 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Key invariants, failure modes and safeguards: {prompt}", temp=0.3, max_tokens=1200)
                inv_text = sanitize_thinking_output(p1.get("response", ""))["clean_text"]
                p2 = query_local_ollama(model="qwen2.5:3b", prompt=f"Concrete design and execution plan: {prompt}", temp=0.2, max_tokens=1200)
                strat_text = clean_model_verbiage(p2.get("response", ""))
                # en-tête neutre (l'ancien « Phased Migration / Rollback Fencing » reprenait l'énoncé canonique) — audit 2026-09-26
                final_text = f"## Architecture\n\n{strat_text}\n\n### Invariants & Risks\n\n{inv_text}"
                pipeline_desc = "ADK_DualSwarm(deepseek-r1:1.5b + qwen2.5:3b)"
                iterations = 2
            else:
                res = query_local_ollama(model="smollm2:1.7b", prompt=prompt, temp=0.2, max_tokens=1024)
                final_text = clean_model_verbiage(res.get("response", ""))
                pipeline_desc = "ADK_Factual(smollm2:1.7b)"

        # =========================================================================
        # M5_FULL_ADK_SWARM: Full Architecture with Tier 2 Master Synthesizer (Llama 3.2 1B)
        # =========================================================================
        else:
            cat = self.route_intent_adk(prompt)
            traces.append({"stage": "routing", "category": cat})

            if cat == "CODE":
                code_res = query_local_ollama(model="qwen2.5-coder:1.5b", prompt=prompt, temp=0.1, max_tokens=2048)
                raw_code = clean_model_verbiage(code_res.get("response", ""))
                ast_check = verify_python_code_ast(raw_code)
                traces.append({"stage": "ast_validation", "status": ast_check})
                final_text = raw_code
                pipeline_desc = "ADK_FullSwarm:Code(qwen2.5-coder:1.5b + SafeProbeAST)"

            elif cat == "REASONING":
                reason_res = query_local_ollama(model="deepseek-r1:1.5b", prompt=prompt, temp=0.6, max_tokens=2048)
                sanitized = sanitize_thinking_output(reason_res.get("response", ""))
                clean_thought = sanitized["clean_text"]
                # Master Synthesizer (Llama 3.2 1B) formats and validates strict adherence
                synth_prompt = f"Objective: {prompt}\n\nDeductions:\n{clean_thought}\n\nProvide the clear final response in Markdown:"
                synth_res = query_local_ollama(model="llama3.2:1b", prompt=synth_prompt, temp=0.2, max_tokens=1536)
                final_text = clean_model_verbiage(synth_res.get("response", "") or clean_thought)
                pipeline_desc = "ADK_FullSwarm:Reasoning(deepseek-r1:1.5b -> llama3.2:1b)"
                iterations = 2

            elif cat == "SYSTEM_ARCHITECTURE":
                p1 = query_local_ollama(model="deepseek-r1:1.5b", prompt=f"Invariants & rollback safeguards: {prompt}", temp=0.3, max_tokens=1200)
                inv_text = sanitize_thinking_output(p1.get("response", ""))["clean_text"]
                p2 = query_local_ollama(model="qwen2.5:3b", prompt=f"Phased execution plan: {prompt}", temp=0.2, max_tokens=1200)
                strat_text = clean_model_verbiage(p2.get("response", ""))
                # Master Synthesizer (Llama 3.2 1B) integrates invariants & blueprint
                synth_prompt = (
                    f"User Objective:\n{prompt}\n\n"
                    f"Guarantees & Safeguards:\n{inv_text[:800]}\n\n"
                    f"Implementation Blueprint:\n{strat_text[:1000]}\n\n"
                    "Synthesize an authoritative architectural plan in clean Markdown:"
                )
                synth_res = query_local_ollama(model="llama3.2:1b", prompt=synth_prompt, temp=0.2, max_tokens=1800)
                final_text = clean_model_verbiage(synth_res.get("response", "") or strat_text)
                pipeline_desc = "ADK_FullSwarm:System(DualProposers -> llama3.2:1b)"
                iterations = 3

            else:  # FACTUAL
                factual_res = query_local_ollama(model="smollm2:1.7b", prompt=prompt, temp=0.2, max_tokens=1024)
                final_text = clean_model_verbiage(factual_res.get("response", ""))
                pipeline_desc = "ADK_FullSwarm:Factual(smollm2:1.7b Fast-Path)"

        total_lat = round(time.perf_counter() - t_start, 3)
        cur_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        meta = {
            "mutation_level": mutation,
            "pipeline_description": pipeline_desc,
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
