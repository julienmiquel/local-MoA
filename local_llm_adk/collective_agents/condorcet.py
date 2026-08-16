"""
Social Choice Theory, Condorcet Jury Theorem & Nitzan-Paroush Optimal Weighting.
--------------------------------------------------------------------------------
Pillar 2 of Collective Agent Intelligence.
References:
  - Condorcet (1785) - Essai sur l'application de l'analyse à la probabilité des décisions
  - Nitzan & Paroush (1982) - Optimal Decision Rules in Uncertain Dichotomous Choice
  - Wang et al. (ICLR 2023) - Self-Consistency Improves Chain of Thought Reasoning (arXiv:2203.11171)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class AgentVote:
    """Represents a discrete or continuous vote/decision from an agent."""

    agent_id: str
    decision: int  # +1 (Yes/Accept/Option A) or -1 (No/Reject/Option B)
    competence_p: float = 0.7  # Probability p_i in (0.5, 1.0] of being correct
    confidence_score: float = 0.8
    justification: str = ""


class CondorcetJuryAggregator:
    """
    Mathematical and algorithmic modeling of Condorcet's Jury Theorem.
    Demonstrates that as N -> inf with p > 0.5, collective probability P_N -> 1.
    """

    @staticmethod
    def homogeneous_jury_probability(n: int, p: float) -> float:
        """
        Calculates exact Condorcet collective accuracy P_N for N independent agents
        with identical competence p > 0.5 under simple majority rule.
        Formula: P_N = sum_{k=floor(N/2)+1}^N C(N, k) * p^k * (1-p)^(N-k)
        """
        if n <= 0:
            return 0.0
        if n % 2 == 0:
            # For even N, assume tie-breaking with 0.5 prob
            n_eff = n
        else:
            n_eff = n

        k_min = (n_eff // 2) + 1
        prob_total = 0.0

        for k in range(k_min, n_eff + 1):
            comb = math.comb(n_eff, k)
            prob_k = comb * (p ** k) * ((1.0 - p) ** (n_eff - k))
            prob_total += prob_k

        return prob_total

    @staticmethod
    def heterogeneous_jury_probability(competences: List[float]) -> float:
        """
        Calculates exact collective accuracy for heterogeneous agents using
        the Poisson Binomial distribution (via dynamic programming).
        """
        n = len(competences)
        if n == 0:
            return 0.0

        # dp[k] represents the probability of exactly k agents being correct
        dp = [0.0] * (n + 1)
        dp[0] = 1.0

        for p_i in competences:
            new_dp = [0.0] * (n + 1)
            new_dp[0] = dp[0] * (1.0 - p_i)
            for k in range(1, n + 1):
                new_dp[k] = (dp[k - 1] * p_i) + (dp[k] * (1.0 - p_i))
            dp = new_dp

        # Sum probabilities for strict majority
        k_min = (n // 2) + 1
        return sum(dp[k_min:])

    @classmethod
    def aggregate_simple_majority(cls, votes: List[AgentVote]) -> Tuple[int, float]:
        """
        Performs unweighted majority vote and computes the theoretical Condorcet posterior confidence.
        """
        if not votes:
            return 0, 0.0

        tally = sum(v.decision for v in votes)
        outcome = 1 if tally > 0 else (-1 if tally < 0 else 0)
        
        competences = [v.competence_p for v in votes]
        collective_p = cls.heterogeneous_jury_probability(competences)
        
        return outcome, collective_p


class NitzanParoushWeighter:
    """
    Implements the Nitzan & Paroush (1982) Optimal Decision Rule for heterogeneous juries.
    Optimal weight: w_i = ln(p_i / (1 - p_i)) (the log-odds of agent competence).
    """

    @staticmethod
    def compute_optimal_weight(p_i: float) -> float:
        """
        Computes the information-theoretically optimal weight w_i = ln(p_i / (1 - p_i)).
        """
        p_clamped = max(0.501, min(0.999, p_i))
        return math.log(p_clamped / (1.0 - p_clamped))

    def aggregate_weighted_jury(
        self, votes: List[AgentVote]
    ) -> Dict[str, Any]:
        """
        Executes Nitzan-Paroush optimal weighted majority aggregation.
        Decision: sgn( sum_{i=1}^N w_i * decision_i )
        """
        if not votes:
            return {
                "decision": 0,
                "weighted_score": 0.0,
                "confidence": 0.5,
                "weights": {},
                "is_unanimous": False,
            }

        weights: Dict[str, float] = {}
        weighted_sum = 0.0
        decisions = [v.decision for v in votes]

        for v in votes:
            w_i = self.compute_optimal_weight(v.competence_p)
            weights[v.agent_id] = w_i
            weighted_sum += w_i * v.decision

        outcome = 1 if weighted_sum > 0 else (-1 if weighted_sum < 0 else 0)
        
        # Bayesian posterior probability of correctness
        abs_score = abs(weighted_sum)
        posterior_prob = 1.0 / (1.0 + math.exp(-abs_score))

        is_unanimous = all(d == decisions[0] for d in decisions)

        return {
            "decision": outcome,
            "weighted_score": weighted_sum,
            "confidence": posterior_prob,
            "weights": weights,
            "is_unanimous": is_unanimous,
        }
