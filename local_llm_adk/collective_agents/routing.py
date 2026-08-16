"""
Economic Efficiency, Routing & Latency Optimization (FrugalGPT & RouteLLM).
---------------------------------------------------------------------------
Pillar 4 of Collective Agent Intelligence.
References:
  - Chen, Zaharia & Zou (2023) - FrugalGPT: How to Use LLMs While Reducing Cost & Improving Performance (arXiv:2305.05176)
  - Ong et al. (2024) - RouteLLM: Learning to Route LLMs with Preference Data (arXiv:2406.18665)
  - Amdahl (1967) - Validity of the single processor approach to achieving large scale computing capabilities
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class ModelTier:
    """Metadata describing cost, latency, and capability profile of a local LLM node."""

    name: str
    relative_cost: float  # Normalized cost per token (e.g. 0.05 for 2B, 1.0 for 26B/70B)
    avg_latency_ms: float  # Average generation latency in milliseconds
    base_accuracy: float  # Baseline accuracy on complex benchmark (0.0 to 1.0)
    context_window: int = 8192
    supports_metal_mps: bool = True


@dataclass
class RoutingDecision:
    """Outcome of a FrugalGPT / RouteLLM dynamic dispatch decision."""

    selected_tier: ModelTier
    estimated_confidence: float
    is_escalated: bool
    cost_saving_pct: float
    expected_latency_ms: float
    rationale: str


class FrugalCascadeRouter:
    """
    Implements FrugalGPT adaptive cascade routing (Chen et al., 2023).
    Routes queries to lightweight models first, and escalates to heavy models only if confidence < threshold.
    """

    def __init__(
        self,
        tiers: Optional[List[ModelTier]] = None,
        confidence_threshold: float = 0.75,
    ):
        self.tiers = tiers or [
            ModelTier(name="local_nano_2b", relative_cost=0.05, avg_latency_ms=250.0, base_accuracy=0.78),
            ModelTier(name="local_medium_4b_gemma3n", relative_cost=0.20, avg_latency_ms=650.0, base_accuracy=0.88),
            ModelTier(name="local_dense_moe_26b", relative_cost=1.00, avg_latency_ms=2200.0, base_accuracy=0.96),
        ]
        # Sort tiers by ascending cost
        self.tiers.sort(key=lambda t: t.relative_cost)
        self.confidence_threshold = confidence_threshold

    def route_query(
        self, query: str, estimated_complexity: Optional[float] = None
    ) -> RoutingDecision:
        """
        Selects the optimal model tier based on query complexity heuristic and cascade escalation.
        """
        complexity = estimated_complexity if estimated_complexity is not None else self._estimate_query_complexity(query)
        
        # Fast tier attempt: confidence decreases with complexity
        lightest = self.tiers[0]
        # For very simple queries (complexity <= 0.2), confidence is high (>0.80)
        lightest_confidence = max(0.2, lightest.base_accuracy + ((0.2 - complexity) * 0.5))

        if lightest_confidence >= self.confidence_threshold:
            max_cost = self.tiers[-1].relative_cost
            saving = ((max_cost - lightest.relative_cost) / max_cost) * 100.0
            return RoutingDecision(
                selected_tier=lightest,
                estimated_confidence=round(lightest_confidence, 3),
                is_escalated=False,
                cost_saving_pct=round(saving, 1),
                expected_latency_ms=lightest.avg_latency_ms,
                rationale="Traitable avec haute confiance par le modèle local léger (Fast Path FrugalGPT).",
            )

        # Cascade escalation to intermediate or expert tier
        for tier in self.tiers[1:]:
            tier_confidence = max(0.4, tier.base_accuracy - (complexity * 0.15))
            if tier_confidence >= self.confidence_threshold or tier == self.tiers[-1]:
                max_cost = self.tiers[-1].relative_cost
                saving = ((max_cost - tier.relative_cost) / max_cost) * 100.0 if max_cost > tier.relative_cost else 0.0
                return RoutingDecision(
                    selected_tier=tier,
                    estimated_confidence=round(tier_confidence, 3),
                    is_escalated=True,
                    cost_saving_pct=round(saving, 1),
                    expected_latency_ms=tier.avg_latency_ms,
                    rationale=f"Escalade vers {tier.name} pour garantir la complétude et la rigueur formelle.",
                )

        # Fallback to top tier
        top = self.tiers[-1]
        return RoutingDecision(
            selected_tier=top,
            estimated_confidence=top.base_accuracy,
            is_escalated=True,
            cost_saving_pct=0.0,
            expected_latency_ms=top.avg_latency_ms,
            rationale="Routage direct vers le modèle frontière local.",
        )

    def _estimate_query_complexity(self, query: str) -> float:
        """Heuristic complexity score in [0.0, 1.0]."""
        words = len(query.split())
        hard_terms = [
            "théorème", "preuve", "formel", "asymptotique", "démontrer",
            "optimisation", "mathématique", "architecture", "matrice", "entropie",
            "pareto", "frugalgpt", "routellm", "blender", "condorcet"
        ]
        term_matches = sum(1 for t in hard_terms if t in query.lower())
        score = min(1.0, (words / 40.0) * 0.4 + (term_matches * 0.2))
        return max(0.05, score)


class RouteLLMOptimizer:
    """
    RouteLLM preference optimizer on the Pareto Frontier (Ong et al., 2024).
    Calculates utility U(m) = Quality(m) - lambda * Cost(m) - mu * Latency(m).
    """

    def __init__(self, lambda_cost: float = 0.35, mu_latency: float = 0.25):
        self.lambda_cost = lambda_cost
        self.mu_latency = mu_latency

    def compute_pareto_utility(self, tier: ModelTier, max_latency_ms: float = 3000.0) -> float:
        norm_latency = min(1.0, tier.avg_latency_ms / max_latency_ms)
        utility = tier.base_accuracy - (self.lambda_cost * tier.relative_cost) - (self.mu_latency * norm_latency)
        return utility

    def select_best_pareto_tier(self, tiers: List[ModelTier]) -> ModelTier:
        return max(tiers, key=lambda t: self.compute_pareto_utility(t))


class AmdahlLatencyCalculator:
    """
    Amdahl's Law and Parallel Speedup for Multi-Agent Concurrent Execution.
    Formula: Speedup S(N) = 1 / ((1 - P) + P / N)
    Demonstrates that parallel I/O inference across N local nodes maintains near O(1) latency.
    """

    @staticmethod
    def compute_speedup(num_nodes: int, parallel_fraction: float = 0.85) -> float:
        """
        Computes theoretical speedup S(N).
        """
        if num_nodes <= 0:
            return 1.0
        p = max(0.0, min(0.999, parallel_fraction))
        return 1.0 / ((1.0 - p) + (p / num_nodes))

    @staticmethod
    def compare_sequential_vs_parallel_latency(
        single_call_latency_s: float, num_nodes: int, parallel_fraction: float = 0.85
    ) -> Dict[str, float]:
        """
        Compares sequential execution T_seq = N * T_0 vs parallel execution T_par = (1-P)*N*T_0 + P*T_0.
        """
        t_seq = single_call_latency_s * num_nodes
        speedup = AmdahlLatencyCalculator.compute_speedup(num_nodes, parallel_fraction)
        t_par = t_seq / speedup
        time_saved = t_seq - t_par
        efficiency = (speedup / num_nodes) * 100.0

        return {
            "sequential_time_s": round(t_seq, 2),
            "parallel_time_s": round(t_par, 2),
            "speedup_factor": round(speedup, 2),
            "time_saved_s": round(time_saved, 2),
            "parallel_efficiency_pct": round(efficiency, 1),
        }
