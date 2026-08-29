"""
Reactive Stigmergic Event Dispatcher & Watchdog Supervisor.
------------------------------------------------------------
Eliminates stateless polling loops by routing blackboard state transitions
directly to specialized tactical worker agents via reactive push events.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

from local_llm_adk.epistemic.blackboard import EpistemicBlackboard

logger = logging.getLogger("adk.epistemic.dispatcher")


class StigmergicDispatcher:
    """
    Push-based Event Broker connecting Blackboard mutations to Tactical Agents.
    Includes Watchdog Sentinel logic to prevent deadlocks and endless cycles.
    """

    def __init__(self, blackboard: EpistemicBlackboard):
        self.blackboard = blackboard
        self.handlers: Dict[str, List[Callable[[Dict[str, Any]], Any]]] = {}
        self.blackboard.subscribe(self._on_blackboard_event)
        self.dispatched_count: int = 0
        self.last_activity_time: float = time.time()

    def register_handler(
        self,
        event_type: str,
        handler: Callable[[Dict[str, Any]], Any],
    ) -> None:
        """Subscribes an agent execution callback to a specific blackboard event."""
        if event_type not in self.handlers:
            self.handlers[event_type] = []
        self.handlers[event_type].append(handler)

    def _on_blackboard_event(self, event: Dict[str, Any]) -> None:
        """Internal dispatch hook triggered on every blackboard mutation."""
        event_type = event.get("event_type", "")
        self.last_activity_time = time.time()
        self.dispatched_count += 1

        handlers = self.handlers.get(event_type, [])
        for handler in handlers:
            try:
                handler(event.get("data", {}))
            except Exception as e:
                logger.error(f"Error in stigmergic event handler for '{event_type}': {e}")

    def check_watchdog_health(self, max_idle_seconds: float = 30.0) -> Dict[str, Any]:
        """
        Watchdog Sentinel check.
        Detects stagnation, deadlocks, or unanswered hypotheses.
        """
        now = time.time()
        idle_time = now - self.last_activity_time
        is_stagnant = idle_time > max_idle_seconds

        unresolved_hypotheses = [
            nid for nid, node in self.blackboard.jtms.nodes.items()
            if node.status.value == "speculative"
        ]

        return {
            "is_healthy": not is_stagnant,
            "idle_duration_s": round(idle_time, 2),
            "total_dispatches": self.dispatched_count,
            "unresolved_hypotheses_count": len(unresolved_hypotheses),
            "unresolved_hypotheses": unresolved_hypotheses,
        }
