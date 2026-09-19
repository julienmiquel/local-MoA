"""
Official Google ADK Web (`adk web`) Root Agent Definition for `_version/v1`.
----------------------------------------------------------------------------
Exposes `root_agent` so that `adk web /Users/julienmiquel/PRIVATE/local-llm/_version/v1`
discovers `moa_engine` as a full Google ADK application with:
- Its 6 specialized category LlmAgents (`CODE_AST_INVARIANT`, `POLICY_RECONCILIATION`, etc.)
- The 3 Top-Ranked Score Matrix Architectures (`> 90.00`) converted to native Google ADK
  with their exact original models preserved:
  1. `google_adk_cosci_02_edb_empirical_probe_agent` (#1 — 95.00/100: `gemma3n:latest`, `qwen2.5:0.5b`, `smollm2:1.7b`, `gemma3n:latest`)
  2. `google_adk_cosci_10_omni_epistemic_master_agent` (#2 — 94.17/100: `gemma3n:latest`, `deepseek-r1:1.5b`, `smollm2:1.7b`, `qwen2.5:0.5b`, `gemma3n:latest`)
  3. `google_adk_cosci_11_adaptive_category_hybrid_agent` (#3 — 92.17/100: `smollm2:1.7b`, `gemma3n:latest`)
"""

from __future__ import annotations

from typing import AsyncGenerator, List, Optional

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types
from pydantic import PrivateAttr

from .engine import GoogleAdkSupremeCategoryHybridMoA
from .llama_server import LlamaServerManager
from .top3_architectures import get_sandbox_code_calculator
from .workspace_tool import get_workspace_tools
from google.adk.agents import LlmAgent


def _build_top3_adk_subagents(moa_engine: GoogleAdkSupremeCategoryHybridMoA) -> List[BaseAgent]:
    workspace_agent = LlmAgent(
        name="google_adk_workspace_fs_agent",
        description="Google ADK Sandboxed Workspace File Manager with read, write, append, and list operations in `work/`.",
        instruction="Manage files and reports in the authorized `work/` directory using provided tools.",
        tools=get_workspace_tools(),
    )
    return [
        workspace_agent,
        get_sandbox_code_calculator().generator_agent,
        BaseAgent(
            name="google_adk_cosci_02_edb_empirical_probe_agent",
            description=(
                "Rank #1 in Score Matrix (95.00/100) — Google ADK Edition: Topo Cosci 02 (EDB Empirical Probe). "
                "Models preserved: front_door_router (gemma3n:latest), probe_generator (qwen2.5:0.5b), "
                "reflexion_planner (smollm2:1.7b), master_synthesizer (gemma3n:latest)."
            ),
            sub_agents=list(moa_engine.cosci_02.adk_sub_agents),
        ),
        BaseAgent(
            name="google_adk_cosci_10_omni_epistemic_master_agent",
            description=(
                "Rank #2 in Score Matrix (94.17/100) — Google ADK Edition: Topo Cosci 10 (Omni-Epistemic Master). "
                "Models preserved: front_door_router (gemma3n:latest), ParallelAgent swarm "
                "(deepseek-r1:1.5b, smollm2:1.7b, qwen2.5:0.5b), nli_auditor (deepseek-r1:1.5b), "
                "master_synthesizer (gemma3n:latest)."
            ),
            sub_agents=list(moa_engine.cosci_10.adk_sub_agents),
        ),
        BaseAgent(
            name="google_adk_cosci_11_adaptive_category_hybrid_agent",
            description=(
                "Rank #3 in Score Matrix (92.17/100) — Google ADK Edition: Topo Cosci 11 (Adaptive Category Hybrid). "
                "Models preserved: stage_0_adaptive_router (smollm2:1.7b), stage_2_master_synthesis (gemma3n:latest)."
            ),
            sub_agents=list(moa_engine.cosci_11.adk_sub_agents),
        ),
    ]


class GoogleAdkSupremeMoARootAgent(BaseAgent):
    """
    Root orchestrator agent for `adk web` that delegates to the full
    `GoogleAdkSupremeCategoryHybridMoA` pipeline while exposing the 6 category
    LlmAgents and the 3 Top-Ranked Score Matrix ADK Architectures (`Cosci 02`, `Cosci 10`, `Cosci 11`)
    with their full sub-agent trees and unmodified models in the ADK Developer UI graph.
    """

    _moa_engine: Optional[GoogleAdkSupremeCategoryHybridMoA] = PrivateAttr(default=None)

    def __init__(self, moa_engine: GoogleAdkSupremeCategoryHybridMoA):
        sub_agents_list = list(moa_engine.agents.values()) + _build_top3_adk_subagents(moa_engine)
        super().__init__(
            name="google_adk_supreme_moa_v1",
            description=(
                "Google ADK Supreme Category Champion Hybrid MoA (v1.2.0 Standalone). "
                "Integrates the 6 Category Champion LlmAgents + the Top 3 Score Matrix ADK Architectures "
                "(>90.00): #1 Cosci 02 (EDB Empirical Probe, 95.00), #2 Cosci 10 (Omni-Epistemic Master, 94.17), "
                "and #3 Cosci 11 (Adaptive Category Hybrid, 92.17)."
            ),
            sub_agents=sub_agents_list,
        )
        self._moa_engine = moa_engine

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        LlamaServerManager.ensure_server_running()

        prompt = ""
        if ctx.user_content and ctx.user_content.parts:
            prompt = "\n".join(
                p.text for p in ctx.user_content.parts if hasattr(p, "text") and p.text
            ).strip()

        if not prompt and ctx.session and ctx.session.events:
            for ev in reversed(ctx.session.events):
                if ev.author == "user" and ev.content and ev.content.parts:
                    prompt = "\n".join(
                        p.text for p in ev.content.parts if hasattr(p, "text") and p.text
                    ).strip()
                    if prompt:
                        break

        if not prompt:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Veuillez saisir une question pour démarrer la délibération MoA.")],
                ),
            )
            return

        arch_override: Optional[str] = None
        for tag in (
            "cosci_02",
            "cosci_10",
            "cosci_11",
            "topo_cosci_02_edb_empirical_probe",
            "topo_cosci_10_omni_epistemic_master",
            "topo_cosci_11_adaptive_category_hybrid",
        ):
            prefix = f"[{tag}]"
            if prompt.lower().startswith(prefix):
                arch_override = tag
                prompt = prompt[len(prefix) :].strip()
                break

        out = await self._moa_engine.execute_async(
            prompt=prompt, task_id=ctx.invocation_id, architecture_id=arch_override
        )
        meta = out.metadata
        cat = meta.get("routed_category", "DEEP_COMPLEX_SYNTHESIS")
        agent_name = meta.get("active_architecture", meta.get("adk_agent", self.name))

        footer = (
            f"\n\n---\n"
            f"🧭 **Catégorie Routée** : `{cat}` (`{meta.get('route_latency_ms', 0)} ms`) | "
            f"🏛️ **Architecture Active** : `{agent_name}` | "
            f"🏆 **Top-3 ADK Intégrés (>90.00)** : `Cosci 02 (95.00)`, `Cosci 10 (94.17)`, `Cosci 11 (92.17)` | "
            f"⏱️ **Latence** : `{out.latency_seconds} s` | "
            f"✔️ **JTMS** : `{meta.get('jtms_verified_nodes', 0)} nœuds vérifiés`"
        )

        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            content=types.Content(
                role="model",
                parts=[types.Part(text=out.final_text + footer)],
            ),
        )


_engine_singleton = GoogleAdkSupremeCategoryHybridMoA()
root_agent = GoogleAdkSupremeMoARootAgent(_engine_singleton)
