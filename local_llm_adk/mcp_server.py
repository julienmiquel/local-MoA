"""
MCP (Model Context Protocol) Server for Google ADK Local LLM Multi-Node Orchestrator.
------------------------------------------------------------------------------------
Exposes the multi-node deliberation pipeline, A2A communication, and OpenTelemetry
observability to any MCP client (IDE, Claude Desktop, Antigravity, etc.).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from local_llm_adk.a2a.bus import A2ABus
from local_llm_adk.a2a.protocol import A2AAction, A2AMessage
from local_llm_adk.nodes.node_config import create_default_roster
from local_llm_adk.pipeline.workflow import AdkMultiNodePipeline, PipelineConfig, PipelineResult
from local_llm_adk.telemetry import TelemetryManager

# Configure logging to stderr to prevent breaking stdio JSON-RPC protocol
logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("adk.mcp")

# Shared state for latest results
_latest_result: Optional[PipelineResult] = None


def create_adk_mcp_server() -> MCPServer:
    """Creates and configures the MCP Server instance."""
    app = MCPServer(
        name="google-adk-local-llm-hub",
        instructions="Hub MCP pour l'orchestration multi-agents Google ADK et LLMs locaux.",
    )

    @app.tool()
    async def run_adk_local_deliberation(
        query: str,
        nodes_count: int = 3,
        backend: str = "hybrid",
        save_report_path: str = "work/adk_pipeline_report.md",
    ) -> str:
        """
        Exécute une délibération multi-agents sur Google ADK en 4 phases avec 2 à N nœuds locaux :
        1) Génération Parallèle Initiale, 2) Synthèse des Perspectives,
        3) Revue Critique Croisée & Améliorations, 4) Agrégation Finale & Observabilité OpenTelemetry.
        """
        global _latest_result

        config = PipelineConfig(
            num_nodes=nodes_count,
            backend=backend,
            enable_live_telemetry=False,
        )
        pipeline = AdkMultiNodePipeline(config)
        result = await pipeline.execute_async(query)
        _latest_result = result

        if save_report_path:
            result.save_markdown_report(save_report_path)

        summary = {
            "status": "SUCCESS",
            "trace_id": result.otel_trace_id,
            "duration_seconds": round(result.total_duration_s, 3),
            "nodes_count": result.num_nodes,
            "phase1_contributions": list(result.phase1_outputs.keys()),
            "phase2_synthesis_preview": result.phase2_synthesis[:200] + "..." if len(result.phase2_synthesis) > 200 else result.phase2_synthesis,
            "phase3_reviews_count": len(result.phase3_reviews),
            "a2a_messages_count": len(result.a2a_messages),
            "report_saved_to": save_report_path,
        }

        output = (
            f"### 🌟 Résultat Final de la Délibération Multi-Agents Google ADK\n\n"
            f"{result.phase4_final_result}\n\n"
            f"---\n\n"
            f"### 📊 Métriques & Observabilité OpenTelemetry\n"
            f"- **Trace ID** : `{result.otel_trace_id}`\n"
            f"- **Durée totale** : `{result.total_duration_s:.2f}s`\n"
            f"- **Messages A2A échangés** : `{len(result.a2a_messages)}`\n\n"
            f"```json\n{json.dumps(summary, indent=2, ensure_ascii=False)}\n```"
        )
        return output

    @app.tool()
    async def send_a2a_agent_message(
        sender_id: str,
        recipient_id: str,
        content: str,
        action: str = "query",
        phase: str = "adk_manual_a2a",
    ) -> str:
        """
        Dispatche un message direct Agent-to-Agent (A2A) entre deux agents sur le bus inter-agents.
        """
        act_enum = A2AAction(action) if action in [a.value for a in A2AAction] else A2AAction.QUERY
        msg = A2AMessage(
            sender_id=sender_id,
            recipient_id=recipient_id,
            action=act_enum,
            content=content,
            phase=phase,
        )
        bus = A2ABus.get_instance()
        await bus.post_message(msg)
        return f"✅ Message A2A `{msg.message_id}` dispatché avec succès de `{sender_id}` vers `{recipient_id}`."

    @app.tool()
    def list_local_llm_nodes(nodes_count: int = 5, backend: str = "hybrid") -> str:
        """
        Liste l'ensemble des nœuds LLM locaux disponibles, leurs rôles, modèles et configurations.
        """
        roster = create_default_roster(num_nodes=nodes_count, backend_preference=backend)
        roster_dict = [
            {
                "node_id": n.node_id,
                "name": n.name,
                "role": n.role,
                "model_spec": n.model_spec,
                "temperature": n.temperature,
                "description": n.description,
            }
            for n in roster
        ]
        return f"### 👥 Roster des Nœuds Locaux ADK ({len(roster)} nœuds)\n\n```json\n{json.dumps(roster_dict, indent=2, ensure_ascii=False)}\n```"

    @app.tool()
    def get_opentelemetry_report() -> str:
        """
        Renvoie le rapport complet des traces OpenTelemetry et des métriques de performance.
        """
        if _latest_result:
            report = _latest_result.otel_report
            trace_id = _latest_result.otel_trace_id
        else:
            telemetry = TelemetryManager.get_instance()
            report = telemetry.format_span_report()
            trace_id = "N/A"

        return f"### 📊 Rapport OpenTelemetry Traces (Trace ID: `{trace_id}`)\n\n```text\n{report}\n```"

    @app.resource("local-llm://reports/latest")
    def get_latest_report() -> str:
        """Dernier rapport complet de délibération multi-agents."""
        if _latest_result:
            return _latest_result.phase4_final_result
        return "_Aucun rapport généré pour l'instant._"

    @app.resource("local-llm://a2a/log")
    def get_a2a_log() -> str:
        """Journal chronologique de toutes les communications inter-agents (A2A)."""
        bus = A2ABus.get_instance()
        return bus.get_formatted_log()

    @app.resource("local-llm://telemetry/latest")
    def get_latest_telemetry() -> str:
        """Traces OpenTelemetry et métriques de débit TPS."""
        if _latest_result:
            return _latest_result.otel_report
        telemetry = TelemetryManager.get_instance()
        return telemetry.format_span_report()

    @app.prompt()
    def multi_agent_consensus_deliberation(topic: str, nodes_count: str = "3") -> str:
        """Modèle de prompt pour démarrer une délibération multi-agents Google ADK."""
        return (
            f"Lancer une délibération multi-agents Google ADK sur le sujet suivant :\n\n"
            f"« {topic} »\n\n"
            f"Configuration recommandée : {nodes_count} nœuds locaux en parallèle avec communication A2A "
            f"et observabilité OpenTelemetry."
        )

    return app


async def run_stdio_server():
    """Runs the MCP server over standard input/output (stdio JSON-RPC)."""
    server = create_adk_mcp_server()
    await server.run_stdio_async()


def main():
    """CLI entrypoint for running the MCP server."""
    logger.info("Starting Google ADK Local LLM MCP Server on stdio transport...")
    asyncio.run(run_stdio_server())


if __name__ == "__main__":
    main()
