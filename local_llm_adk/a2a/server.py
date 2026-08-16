"""
Official A2A (Agent-to-Agent) Protocol Server for Google ADK.
--------------------------------------------------------------
Converts Google ADK Local LLM Multi-Node Agents into an open-source A2A Starlette service
conforming to the official A2A Protocol (a2a-sdk / google.adk.a2a).
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from google.adk.a2a.utils.agent_to_a2a import to_a2a

from local_llm_adk.models.registry import register_local_models
from local_llm_adk.nodes.node_config import create_default_roster
from local_llm_adk.pipeline.phases import build_adk_pipeline_agent

logger = logging.getLogger("adk.a2a.server")


def create_adk_a2a_app(
    num_nodes: int = 3,
    backend: str = "hybrid",
    host: str = "localhost",
    port: int = 8000,
    protocol: str = "http",
):
    """
    Creates an official A2A Starlette Application from the ADK multi-node pipeline.
    """
    register_local_models()
    roster = create_default_roster(num_nodes=num_nodes, backend_preference=backend)
    root_agent, _ = build_adk_pipeline_agent(roster)

    agent_card = AgentCard(
        name="google-adk-local-llm-orchestrator",
        description="Google ADK Multi-Node Local LLM Deliberation and Consensus Pipeline",
        url=f"{protocol}://{host}:{port}",
        version="1.0.0",
        capabilities=AgentCapabilities(),
        skills=[
            AgentSkill(
                id="multi-agent-deliberation",
                name="Local LLM Multi-Agent Deliberation",
                description="Runs a 4-phase consensus deliberation across 2 to N local LLM nodes.",
            )
        ],
    )

    app = to_a2a(
        agent=root_agent,
        host=host,
        port=port,
        protocol=protocol,
        agent_card=agent_card,
    )
    return app


def main():
    import uvicorn
    port = int(os.environ.get("A2A_PORT", 8000))
    host = os.environ.get("A2A_HOST", "127.0.0.1")
    app = create_adk_a2a_app(host=host, port=port)
    print(f"🚀 Démarrage du serveur officiel A2A Google ADK sur http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
