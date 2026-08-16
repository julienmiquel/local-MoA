"""
Pipeline Phases Definition for Google ADK.
------------------------------------------
Constructs the 4-phase multi-agent graph:
  Phase 1: Parallel Initial Generation (ParallelAgent: 2 to N nodes)
  Phase 2: Synthesis of Points of View (LlmAgent)
  Phase 3: Parallel Peer Review & Improvement Analysis (ParallelAgent: 2 to N nodes)
  Phase 4: Final Consensus Aggregation & Presentation (LlmAgent)
"""

from __future__ import annotations

import logging
import warnings
from typing import List, Optional, Tuple

# Suppress ADK deprecation notice for ParallelAgent/SequentialAgent in favor of Workflow
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*ParallelAgent.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*SequentialAgent.*")

from google.adk.agents import BaseAgent, LlmAgent, ParallelAgent, SequentialAgent

from local_llm_adk.nodes.agent_factory import (
    create_phase1_agent,
    create_phase2_synthesis_agent,
    create_phase3_review_agent,
    create_phase4_aggregation_agent,
)
from local_llm_adk.nodes.node_config import NodeConfig

logger = logging.getLogger("adk.pipeline.phases")


def build_adk_pipeline_agent(
    nodes: List[NodeConfig],
    synthesizer_index: int = 0,
    aggregator_index: int = 0,
) -> Tuple[SequentialAgent, List[BaseAgent]]:
    """
    Builds the complete SequentialAgent pipeline containing the 4 phases.

    Returns:
        (root_sequential_agent, list_of_phases)
    """
    if len(nodes) < 2:
        raise ValueError("Pipeline requires at least 2 distinct local LLM nodes.")

    # 1. Phase 1: Parallel Initial Generation
    p1_subagents = [create_phase1_agent(n) for n in nodes]
    phase1_parallel = ParallelAgent(
        name="phase1_parallel_generation",
        description=f"Phase 1: Concurrent execution across {len(nodes)} distinct local LLM nodes",
        sub_agents=p1_subagents,
    )

    # 2. Phase 2: Synthesis of Points of View
    synth_node = nodes[synthesizer_index % len(nodes)]
    phase2_synthesis = create_phase2_synthesis_agent(synth_node, nodes)

    # 3. Phase 3: Parallel Peer Review & Improvement
    p3_subagents = [create_phase3_review_agent(n, nodes) for n in nodes]
    phase3_parallel_review = ParallelAgent(
        name="phase3_parallel_peer_review",
        description=f"Phase 3: Concurrent peer critique and improvement analysis across {len(nodes)} nodes",
        sub_agents=p3_subagents,
    )

    # 4. Phase 4: Final Consensus Aggregation
    agg_node = nodes[aggregator_index % len(nodes)]
    phase4_aggregation = create_phase4_aggregation_agent(agg_node, nodes)

    # Assemble Root Sequential Pipeline
    root_agent = SequentialAgent(
        name="adk_local_llm_orchestrator",
        description="Google ADK 4-Phase Multi-Node Local LLM Orchestrator",
        sub_agents=[
            phase1_parallel,
            phase2_synthesis,
            phase3_parallel_review,
            phase4_aggregation,
        ],
    )

    all_phases = [
        phase1_parallel,
        phase2_synthesis,
        phase3_parallel_review,
        phase4_aggregation,
    ]

    return root_agent, all_phases
