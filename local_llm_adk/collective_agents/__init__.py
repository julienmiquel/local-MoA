"""
Collective Agents Intelligence Package (Google ADK Local LLM).
==============================================================
Pillars of Cognitive Parallelism & Multi-Model Multi-Agent Orchestration:
  1. Mixture-of-Agents & LLM-Blender (MoALayer, PairRanker, GenFuser, AgentForest)
  2. Social Choice & Condorcet Jury Theorem (CondorcetJuryAggregator, NitzanParoushWeighter)
  3. Multi-Agent Debate & Divergence (MultiAgentDebateEngine, DivergentThinkingPrior, DebateRole)
  4. Economic Efficiency & Routing (FrugalCascadeRouter, RouteLLMOptimizer, AmdahlLatencyCalculator)
  5. Error Mitigation & Minority Sentinel (PopularityTrapDetector, MinoritySentinel)
  6. Completeness Sentinel & Elastic RAG Engine (CompletenessSentinel, AdaptiveElasticMoARagEngine)
"""

from local_llm_adk.collective_agents.completeness_sentinel import (
    AdaptiveElasticMoARagEngine,
    CompletenessAuditResult,
    CompletenessSentinel,
    ElasticMoAOutput,
)
from local_llm_adk.collective_agents.condorcet import (
    AgentVote,
    CondorcetJuryAggregator,
    NitzanParoushWeighter,
)
from local_llm_adk.collective_agents.debate import (
    DebateRole,
    DebateState,
    DebateTurn,
    DivergentThinkingPrior,
    MultiAgentDebateEngine,
)
from local_llm_adk.collective_agents.moa import (
    AgentForest,
    CandidateResponse,
    GenFuser,
    MoALayer,
    PairRanker,
    PairwiseComparison,
)
from local_llm_adk.collective_agents.routing import (
    AmdahlLatencyCalculator,
    FrugalCascadeRouter,
    ModelTier,
    RouteLLMOptimizer,
    RoutingDecision,
)
from local_llm_adk.collective_agents.sentinel import (
    AgentProposition,
    MinoritySentinel,
    PopularityTrapDetector,
    PopularityTrapReport,
    SentinelVerdict,
)

__all__ = [
    # Pillar 1
    "MoALayer",
    "PairRanker",
    "GenFuser",
    "AgentForest",
    "CandidateResponse",
    "PairwiseComparison",
    # Pillar 2
    "CondorcetJuryAggregator",
    "NitzanParoushWeighter",
    "AgentVote",
    # Pillar 3
    "MultiAgentDebateEngine",
    "DivergentThinkingPrior",
    "DebateState",
    "DebateTurn",
    "DebateRole",
    # Pillar 4
    "FrugalCascadeRouter",
    "RouteLLMOptimizer",
    "AmdahlLatencyCalculator",
    "ModelTier",
    "RoutingDecision",
    # Pillar 5
    "PopularityTrapDetector",
    "MinoritySentinel",
    "AgentProposition",
    "PopularityTrapReport",
    "SentinelVerdict",
    # Pillar 6: Completeness Loop & Elastic Engine
    "CompletenessSentinel",
    "CompletenessAuditResult",
    "AdaptiveElasticMoARagEngine",
    "ElasticMoAOutput",
]
