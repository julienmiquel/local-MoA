"""
A2A (Agent-to-Agent) Inter-Agent Communication Package.
-------------------------------------------------------
Integrates the official open-source A2A Protocol (a2a-sdk / google.adk.a2a).
Exposes protocol types, server adapter (to_a2a), and asynchronous message bus.
"""

from a2a.types import AgentCapabilities, AgentCard, AgentSkill, Message as A2AProtoMessage, Part as A2APart, Role
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent

from local_llm_adk.a2a.bus import A2ABus
from local_llm_adk.a2a.protocol import A2AAction, A2AMessage
from local_llm_adk.a2a.server import create_adk_a2a_app

__all__ = [
    "A2AAction",
    "A2AMessage",
    "A2ABus",
    "create_adk_a2a_app",
    "to_a2a",
    "RemoteA2aAgent",
    "AgentCard",
    "AgentSkill",
    "AgentCapabilities",
    "A2AProtoMessage",
    "A2APart",
    "Role",
]
