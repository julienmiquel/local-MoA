"""
A2A (Agent-to-Agent) Inter-Agent Communication Protocol for Google ADK.
-----------------------------------------------------------------------
Integrates the official open-source A2A Protocol (a2a-sdk / google.adk.a2a).
Provides structured message envelopes, actions, and conversions to/from official a2a.types.
"""

from __future__ import annotations

import enum
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from a2a.types import AgentCapabilities, AgentCard, AgentSkill, Message as A2AProtoMessage, Part as A2APart, Role


class A2AAction(str, enum.Enum):
    """Semantic action tags for A2A communications."""
    PROPOSE = "propose"          # Initial proposition/viewpoint
    SYNTHESIZE = "synthesize"    # Intermediate synthesis of perspectives
    CRITIQUE = "critique"        # Peer review / weakness identification
    IMPROVE = "improve"          # Proposed improvements
    AGREE = "agree"              # Consensus agreement
    DISAGREE = "disagree"        # Documented divergence
    DELEGATE = "delegate"        # Task delegation to peer agent
    QUERY = "query"              # Direct question from agent to agent
    RESPONSE = "response"        # Direct response to an A2A query


@dataclass
class A2AMessage:
    """
    Structured Agent-to-Agent message conforming to the open-source A2A Protocol.
    """
    sender_id: str
    recipient_id: str             # Specific node_id or 'agent://broadcast'
    action: A2AAction
    content: str
    phase: str
    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    trace_id: Optional[str] = None
    span_id: Optional[str] = None

    @property
    def is_broadcast(self) -> bool:
        return self.recipient_id in ("agent://broadcast", "all", "*")

    def to_proto(self) -> A2AProtoMessage:
        """Converts this message to the official open-source A2A Protobuf Message."""
        return A2AProtoMessage(
            message_id=self.message_id,
            role=Role.ROLE_AGENT,
            parts=[A2APart(text=self.content)],
        )

    @classmethod
    def from_proto(
        cls,
        proto_msg: A2AProtoMessage,
        sender_id: str = "remote_a2a_agent",
        recipient_id: str = "agent://broadcast",
        action: A2AAction = A2AAction.QUERY,
        phase: str = "a2a_network",
    ) -> A2AMessage:
        """Creates an A2AMessage from an official A2A Proto Message."""
        text_parts = [p.text for p in proto_msg.parts if p.text]
        content = "\n".join(text_parts)
        return cls(
            sender_id=sender_id,
            recipient_id=recipient_id,
            action=action,
            content=content,
            phase=phase,
            message_id=proto_msg.message_id or str(uuid.uuid4())[:8],
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["action"] = self.action.value if isinstance(self.action, A2AAction) else str(self.action)
        return d

    def format_log(self) -> str:
        """Formats a human-readable log entry for the message."""
        t_str = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        action_icons = {
            A2AAction.PROPOSE: "💡 PROPOSE",
            A2AAction.SYNTHESIZE: "📝 SYNTHESIZE",
            A2AAction.CRITIQUE: "🔍 CRITIQUE",
            A2AAction.IMPROVE: "⚡ IMPROVE",
            A2AAction.AGREE: "🤝 AGREE",
            A2AAction.DISAGREE: "⚡ DIVERGE",
            A2AAction.DELEGATE: "🔄 DELEGATE",
            A2AAction.QUERY: "❓ QUERY",
            A2AAction.RESPONSE: "💬 RESPONSE",
        }
        icon_str = action_icons.get(self.action, f"📨 {self.action}")
        return f"[{t_str}] [A2A {icon_str}] {self.sender_id} ➜ {self.recipient_id} ({self.phase}): {self.content[:100]}..."
