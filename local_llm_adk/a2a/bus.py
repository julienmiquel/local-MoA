"""
A2A (Agent-to-Agent) Distributed Message Bus for Google ADK.
------------------------------------------------------------
Provides message dispatching, mailboxes, pub/sub channels, and OTel event logging.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

from opentelemetry import trace
from local_llm_adk.a2a.protocol import A2AAction, A2AMessage
from local_llm_adk.telemetry import get_tracer

logger = logging.getLogger("adk.a2a.bus")


class A2ABus:
    """
    In-memory asynchronous A2A message bus.
    Allows local LLM agents to communicate peer-to-peer or broadcast to all agents.
    """

    _instance: Optional[A2ABus] = None

    def __init__(self):
        self._history: List[A2AMessage] = []
        self._mailboxes: Dict[str, List[A2AMessage]] = defaultdict(list)
        self._subscribers: Dict[str, List[Callable[[A2AMessage], Any]]] = defaultdict(list)
        self._lock = asyncio.Lock()

    @classmethod
    def get_instance(cls) -> A2ABus:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        if cls._instance:
            cls._instance._history.clear()
            cls._instance._mailboxes.clear()
            cls._instance._subscribers.clear()

    def subscribe(self, agent_id: str, handler: Callable[[A2AMessage], Any]) -> None:
        """Registers a listener for messages sent to agent_id or broadcast."""
        self._subscribers[agent_id].append(handler)

    async def post_message(self, message: A2AMessage) -> None:
        """
        Posts an A2A message, adds it to history, routes to recipient mailbox,
        notifies subscribers, and logs an OpenTelemetry span event.
        """
        tracer = get_tracer("adk.a2a")
        current_span = trace.get_current_span()

        # Record OTel event
        if current_span and current_span.is_recording():
            current_span.add_event(
                "a2a_message_dispatched",
                {
                    "a2a.sender": message.sender_id,
                    "a2a.recipient": message.recipient_id,
                    "a2a.action": str(message.action),
                    "a2a.phase": message.phase,
                    "a2a.message_id": message.message_id,
                    "a2a.is_broadcast": message.is_broadcast,
                },
            )
            span_ctx = current_span.get_span_context()
            if span_ctx and span_ctx.is_valid:
                message.trace_id = format(span_ctx.trace_id, "032x")
                message.span_id = format(span_ctx.span_id, "016x")

        async with self._lock:
            self._history.append(message)
            
            if message.is_broadcast:
                for agent_id in list(self._mailboxes.keys()):
                    if agent_id != message.sender_id:
                        self._mailboxes[agent_id].append(message)
            else:
                self._mailboxes[message.recipient_id].append(message)

        # Notify subscribers
        recipients = list(self._subscribers.keys()) if message.is_broadcast else [message.recipient_id]
        for r_id in recipients:
            for handler in self._subscribers.get(r_id, []):
                try:
                    res = handler(message)
                    if asyncio.iscoroutine(res):
                        await res
                except Exception as e:
                    logger.error(f"Error in A2A message subscriber for {r_id}: {e}")

    def get_messages_for(self, agent_id: str, clear: bool = False) -> List[A2AMessage]:
        """Retrieves unread messages for a specific agent."""
        msgs = list(self._mailboxes[agent_id])
        if clear:
            self._mailboxes[agent_id].clear()
        return msgs

    def get_all_history(self) -> List[A2AMessage]:
        """Returns the full chronological history of all A2A messages."""
        return list(self._history)

    def get_formatted_log(self) -> str:
        """Returns a formatted markdown summary of all A2A communications."""
        if not self._history:
            return "_Aucune communication A2A enregistrée._"

        lines = ["| Horodatage | Action | Émetteur | Destinataire | Phase | Aperçu |",
                 "| :--- | :--- | :--- | :--- | :--- | :--- |"]
        for m in self._history:
            t_str = time.strftime("%H:%M:%S", time.localtime(m.timestamp))
            action_name = m.action.value.upper() if isinstance(m.action, A2AAction) else str(m.action).upper()
            content_preview = m.content.replace("\n", " ").strip()[:80] + ("..." if len(m.content) > 80 else "")
            lines.append(f"| `{t_str}` | **{action_name}** | `{m.sender_id}` | `{m.recipient_id}` | `{m.phase}` | {content_preview} |")
        
        return "\n".join(lines)
