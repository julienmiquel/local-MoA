"""
Option B: Archetypes Engine Module.
"""

from local_llm_adk.architectures.engines.archetypes.engine_cot_deliberative_moa import CoTDeliberativeMoAEngine
from local_llm_adk.architectures.engines.archetypes.engine_dag_voting_moa import DAGVotingMoAEngine
from local_llm_adk.architectures.engines.archetypes.engine_mono_and_router_moa import MonoAndRouterMoAEngine
from local_llm_adk.architectures.engines.archetypes.engine_speculative_moa import SpeculativeDraftTargetMoAEngine

__all__ = [
    "SpeculativeDraftTargetMoAEngine",
    "DAGVotingMoAEngine",
    "CoTDeliberativeMoAEngine",
    "MonoAndRouterMoAEngine",
]
