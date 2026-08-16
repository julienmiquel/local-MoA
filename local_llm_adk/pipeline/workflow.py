"""
Workflow Orchestrator for Google ADK Multi-Node Local LLM Pipeline.
-------------------------------------------------------------------
Runs the 4-phase architecture via Google ADK Runner, A2A Bus, and OpenTelemetry.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from local_llm_adk.a2a.bus import A2ABus
from local_llm_adk.a2a.protocol import A2AAction, A2AMessage
from local_llm_adk.models.registry import register_local_models
from local_llm_adk.nodes.node_config import NodeConfig, create_default_roster
from local_llm_adk.pipeline.phases import build_adk_pipeline_agent
from local_llm_adk.telemetry import TelemetryManager, get_meter, get_tracer, init_telemetry

logger = logging.getLogger("adk.workflow")


@dataclass
class PipelineConfig:
    """Configuration options for ADK Multi-Node Pipeline."""

    num_nodes: int = 3
    nodes: Optional[List[NodeConfig]] = None
    backend: str = "hybrid"
    app_name: str = "adk_local_llm_app"
    user_id: str = "local_user"
    enable_live_telemetry: bool = True
    synthesizer_index: int = 0
    aggregator_index: int = 0


@dataclass
class PipelineResult:
    """Structured result containing outputs, A2A message log, and telemetry."""

    query: str
    num_nodes: int
    nodes_roster: List[Dict[str, str]]
    phase1_outputs: Dict[str, str]
    phase2_synthesis: str
    phase3_reviews: Dict[str, str]
    phase4_final_result: str
    total_duration_s: float
    phase_durations_s: Dict[str, float]
    otel_trace_id: str
    otel_report: str
    a2a_log: str = ""
    a2a_messages: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "num_nodes": self.num_nodes,
            "nodes_roster": self.nodes_roster,
            "phase1_outputs": self.phase1_outputs,
            "phase2_synthesis": self.phase2_synthesis,
            "phase3_reviews": self.phase3_reviews,
            "phase4_final_result": self.phase4_final_result,
            "total_duration_s": self.total_duration_s,
            "phase_durations_s": self.phase_durations_s,
            "otel_trace_id": self.otel_trace_id,
            "a2a_messages": self.a2a_messages,
        }

    def save_markdown_report(self, filepath: str) -> None:
        """Saves a complete Markdown report of all phases, A2A communications, and OpenTelemetry metrics."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# 🚀 Rapport d'Exécution Google ADK Multi-Nœuds Locaux\n\n")
            f.write(f"**Requête :** {self.query}\n\n")
            f.write(f"- **Nombre de nœuds :** {self.num_nodes}\n")
            f.write(f"- **Durée totale :** {self.total_duration_s:.2f}s\n")
            f.write(f"- **Trace ID OpenTelemetry :** `{self.otel_trace_id}`\n\n")
            
            f.write("## 👥 Roster des Nœuds Locaux\n\n")
            f.write("| Nœud ID | Nom | Rôle | Modèle Local |\n| :--- | :--- | :--- | :--- |\n")
            for n in self.nodes_roster:
                f.write(f"| `{n['node_id']}` | {n['name']} | {n['role']} | `{n['model_spec']}` |\n")
            f.write("\n---\n\n")

            f.write("## 🌐 Phase 1 : Génération Parallèle Initiale\n\n")
            for node_id, output in self.phase1_outputs.items():
                f.write(f"### {node_id}\n\n{output}\n\n")
            f.write("\n---\n\n")

            f.write("## 📝 Phase 2 : Synthèse Intermédiaire des Perspectives\n\n")
            f.write(f"{self.phase2_synthesis}\n\n")
            f.write("\n---\n\n")

            f.write("## 🔍 Phase 3 : Revue Critique Parallèle & Propositions d'Amélioration\n\n")
            for node_id, review in self.phase3_reviews.items():
                f.write(f"### {node_id}\n\n{review}\n\n")
            f.write("\n---\n\n")

            f.write("## 🌟 Phase 4 : Résultat Final Agrégé\n\n")
            f.write(f"{self.phase4_final_result}\n\n")
            f.write("\n---\n\n")

            if self.a2a_log:
                f.write("## 💬 Journal des Communications Inter-Agents (A2A)\n\n")
                f.write(self.a2a_log)
                f.write("\n\n---\n\n")

            f.write("## 📊 Rapport OpenTelemetry Traces\n\n```text\n")
            f.write(self.otel_report)
            f.write("\n```\n")


class AdkMultiNodePipeline:
    """
    High-level runner managing ADK Multi-Node Parallel execution and OpenTelemetry.
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        register_local_models()
        self.telemetry = init_telemetry(
            service_name="google-adk-local-llm",
            enable_live_console=self.config.enable_live_telemetry,
        )

        # Initialize node roster
        if self.config.nodes is None:
            self.nodes = create_default_roster(
                num_nodes=self.config.num_nodes,
                backend_preference=self.config.backend,
            )
        else:
            self.nodes = self.config.nodes

        self.root_agent, self.phases = build_adk_pipeline_agent(
            nodes=self.nodes,
            synthesizer_index=self.config.synthesizer_index,
            aggregator_index=self.config.aggregator_index,
        )

    async def execute_async(
        self,
        query: str,
        progress_callback: Optional[Callable[[str, Any], None]] = None,
    ) -> PipelineResult:
        """
        Executes the entire 4-phase pipeline asynchronously with A2A message routing.
        """
        tracer = get_tracer("adk.pipeline")
        session_service = InMemorySessionService()
        a2a_bus = A2ABus.get_instance()
        A2ABus.reset()

        phase1_outputs: Dict[str, str] = {}
        phase2_synthesis: str = ""
        phase3_reviews: Dict[str, str] = {}
        phase4_final_result: str = ""
        phase_durations: Dict[str, float] = {}

        t_start = time.perf_counter()

        with tracer.start_as_current_span("adk.pipeline.run") as root_span:
            trace_id = format(root_span.get_span_context().trace_id, "032x")
            root_span.set_attribute("pipeline.query", query)
            root_span.set_attribute("nodes.count", len(self.nodes))
            root_span.set_attribute("backend.mode", self.config.backend)
            root_span.add_event("pipeline_started", {"nodes_count": len(self.nodes)})

            session = await session_service.create_session(
                app_name=self.config.app_name, user_id=self.config.user_id
            )
            runner = Runner(
                agent=self.root_agent,
                session_service=session_service,
                app_name=self.config.app_name,
            )

            user_content = types.Content(
                role="user",
                parts=[types.Part(text=query)],
            )

            if progress_callback:
                progress_callback("pipeline_start", {"query": query, "nodes": self.nodes})

            # Execute full ADK graph via runner
            async for event in runner.run_async(
                session_id=session.id,
                user_id=self.config.user_id,
                new_message=user_content,
            ):
                author = getattr(event, "author", "") or ""
                actions = getattr(event, "actions", None)
                state_delta = actions.state_delta if actions and hasattr(actions, "state_delta") else {}
                
                # Extract event content text
                text_content = ""
                if event.content and hasattr(event.content, "parts"):
                    for p in event.content.parts:
                        if hasattr(p, "text") and p.text:
                            text_content += p.text + "\n"
                text_content = text_content.strip()

                # Map outputs to phases and record A2A messages
                if author.startswith("p1_"):
                    node_id = author.replace("p1_", "")
                    output_text = state_delta.get(f"p1_{node_id}_output", text_content)
                    phase1_outputs[node_id] = output_text
                    
                    # Post A2A PROPOSE message
                    await a2a_bus.post_message(
                        A2AMessage(
                            sender_id=node_id,
                            recipient_id="phase2_synthesizer",
                            action=A2AAction.PROPOSE,
                            content=output_text,
                            phase="phase1_parallel_generation",
                        )
                    )
                    if progress_callback:
                        progress_callback("phase1_node_complete", {"node_id": node_id, "output": output_text})

                elif author == "phase2_synthesizer":
                    phase2_synthesis = state_delta.get("phase2_synthesis", text_content)
                    # Post A2A SYNTHESIZE broadcast message
                    await a2a_bus.post_message(
                        A2AMessage(
                            sender_id="phase2_synthesizer",
                            recipient_id="agent://broadcast",
                            action=A2AAction.SYNTHESIZE,
                            content=phase2_synthesis,
                            phase="phase2_synthesis",
                        )
                    )
                    if progress_callback:
                        progress_callback("phase2_complete", {"synthesis": phase2_synthesis})

                elif author.startswith("p3_review_"):
                    node_id = author.replace("p3_review_", "")
                    review_text = state_delta.get(f"p3_{node_id}_review", text_content)
                    phase3_reviews[node_id] = review_text
                    # Post A2A CRITIQUE & IMPROVE message
                    await a2a_bus.post_message(
                        A2AMessage(
                            sender_id=node_id,
                            recipient_id="phase4_final_aggregator",
                            action=A2AAction.CRITIQUE,
                            content=review_text,
                            phase="phase3_parallel_peer_review",
                        )
                    )
                    if progress_callback:
                        progress_callback("phase3_node_complete", {"node_id": node_id, "review": review_text})

                elif author == "phase4_final_aggregator":
                    phase4_final_result = state_delta.get("phase4_final_result", text_content)
                    # Post A2A AGREE broadcast message
                    await a2a_bus.post_message(
                        A2AMessage(
                            sender_id="phase4_final_aggregator",
                            recipient_id="agent://broadcast",
                            action=A2AAction.AGREE,
                            content=phase4_final_result,
                            phase="phase4_final_aggregation",
                        )
                    )
                    if progress_callback:
                        progress_callback("phase4_complete", {"result": phase4_final_result})

            total_duration = time.perf_counter() - t_start
            root_span.set_attribute("pipeline.duration_s", round(total_duration, 3))
            root_span.set_attribute("phase1.nodes_completed", len(phase1_outputs))
            root_span.set_attribute("phase3.reviews_completed", len(phase3_reviews))
            root_span.set_attribute("a2a.messages_count", len(a2a_bus.get_all_history()))
            root_span.set_status(Status(StatusCode.OK))
            root_span.add_event("pipeline_completed", {"duration_s": round(total_duration, 3)})

        # Prepare roster metadata
        nodes_roster = [
            {
                "node_id": n.node_id,
                "name": n.name,
                "role": n.role,
                "model_spec": n.model_spec,
            }
            for n in self.nodes
        ]

        otel_report = self.telemetry.format_span_report()
        a2a_log = a2a_bus.get_formatted_log()
        a2a_messages = [m.to_dict() for m in a2a_bus.get_all_history()]

        result = PipelineResult(
            query=query,
            num_nodes=len(self.nodes),
            nodes_roster=nodes_roster,
            phase1_outputs=phase1_outputs,
            phase2_synthesis=phase2_synthesis,
            phase3_reviews=phase3_reviews,
            phase4_final_result=phase4_final_result,
            total_duration_s=total_duration,
            phase_durations_s=phase_durations,
            otel_trace_id=trace_id,
            otel_report=otel_report,
            a2a_log=a2a_log,
            a2a_messages=a2a_messages,
        )

        return result

    def execute(self, query: str) -> PipelineResult:
        """Synchronous wrapper for execute_async."""
        return asyncio.run(self.execute_async(query))
