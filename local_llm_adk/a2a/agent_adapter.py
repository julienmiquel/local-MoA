"""
A2A Agent Adapter & Google ADK Integration.
--------------------------------------------
Provides A2A message posting callbacks and direct agent communication tools.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from google.adk.agents.callback_context import CallbackContext
from local_llm_adk.a2a.bus import A2ABus
from local_llm_adk.a2a.protocol import A2AAction, A2AMessage
from local_llm_adk.nodes.node_config import NodeConfig


def record_a2a_step(
    sender_id: str,
    recipient_id: str,
    action: A2AAction,
    content: str,
    phase: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> A2AMessage:
    """Synchronously creates and posts an A2A message to the global bus."""
    bus = A2ABus.get_instance()
    msg = A2AMessage(
        sender_id=sender_id,
        recipient_id=recipient_id,
        action=action,
        content=content,
        phase=phase,
        metadata=metadata or {},
    )
    # Post asynchronously or schedule
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.create_task(bus.post_message(msg))
        else:
            loop.run_until_complete(bus.post_message(msg))
    except Exception:
        # Fallback direct sync append
        bus._history.append(msg)
    return msg


def get_a2a_context_for_agent(agent_id: str, phase: Optional[str] = None) -> str:
    """Returns a structured summary of relevant A2A messages for an agent."""
    bus = A2ABus.get_instance()
    history = bus.get_all_history()
    relevant = []
    for m in history:
        if phase and m.phase != phase:
            continue
        if m.is_broadcast or m.recipient_id == agent_id or m.sender_id == agent_id:
            relevant.append(f"[{m.sender_id} ➜ {m.recipient_id}] ({m.action.value}): {m.content}")
    return "\n\n".join(relevant)
