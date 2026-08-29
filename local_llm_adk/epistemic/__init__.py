"""
Epistemic Reasoning Subsystem for Local LLM ADK.
------------------------------------------------
Provides Disjunctive JTMS (Truth Maintenance System), Epistemic Blackboard,
and Stigmergic Event Dispatcher.
"""

from local_llm_adk.epistemic.jtms import (
    DisjunctiveJTMS,
    EpistemicNode,
    EpistemicStatus,
    GateType,
)
from local_llm_adk.epistemic.blackboard import EpistemicBlackboard
from local_llm_adk.epistemic.dispatcher import StigmergicDispatcher

__all__ = [
    "DisjunctiveJTMS",
    "EpistemicNode",
    "EpistemicStatus",
    "GateType",
    "EpistemicBlackboard",
    "StigmergicDispatcher",
]
