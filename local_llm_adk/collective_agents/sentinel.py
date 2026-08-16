"""
Correlated Error Mitigation, Selection Bottleneck & Minority Sentinel Protocols.
--------------------------------------------------------------------------------
Pillar 5 of Collective Agent Intelligence.
References:
  - When Agents Disagree: The Selection Bottleneck in Multi-Agent LLM Pipelines (arXiv:2603.20324)
  - Minority Sentinel: Safeguarding High-Conviction Dissenting Opinions (arXiv:2606.29270)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class AgentProposition:
    """Represents a statement or stance with supporting evidence density."""

    agent_id: str
    model_family: str  # e.g., 'gemma', 'llama', 'mistral', 'qwen'
    claim: str
    stance: int  # +1 (support) or -1 (oppose)
    evidence_count: int = 1
    has_counter_example: bool = False
    confidence: float = 0.8


@dataclass
class PopularityTrapReport:
    """Diagnosis of correlated bias and false consensus risk."""

    is_trap_detected: bool
    correlation_index: float  # 0.0 (independent) to 1.0 (highly correlated)
    dominant_model_family_share: float
    warning_message: str


@dataclass
class SentinelVerdict:
    """Decision produced by the Minority Sentinel referee."""

    selected_claim: str
    is_minority_protected: bool
    majority_stance: int
    sentinel_stance: int
    evidentiary_margin: float
    rationale: str


class PopularityTrapDetector:
    """
    Detects the 'Popularity Trap' (arXiv:2603.20324):
    When multiple homogeneous agents agree on a false conclusion due to correlated pre-training data.
    """

    @staticmethod
    def analyze_diversity_and_correlation(
        propositions: List[AgentProposition],
    ) -> PopularityTrapReport:
        if not propositions:
            return PopularityTrapReport(
                is_trap_detected=False,
                correlation_index=0.0,
                dominant_model_family_share=0.0,
                warning_message="Aucune proposition à analyser.",
            )

        n = len(propositions)
        family_counts: Dict[str, int] = {}
        for p in propositions:
            family_counts[p.model_family] = family_counts.get(p.model_family, 0) + 1

        max_family_count = max(family_counts.values()) if family_counts else 0
        family_share = max_family_count / n

        # Check stance unanimity
        stances = [p.stance for p in propositions]
        is_unanimous_stance = len(set(stances)) == 1

        # Correlation index increases with family homogeneity and superficial unanimity without evidence
        avg_evidence = sum(p.evidence_count for p in propositions) / n
        
        # High homogeneity + low evidence = high risk of popularity trap
        correlation_idx = min(1.0, (family_share * 0.7) + (0.3 if avg_evidence < 2 else 0.0))
        
        is_trap = family_share >= 0.75 and is_unanimous_stance and avg_evidence < 1.5

        if is_trap:
            warning = (
                f"🚨 ALERTE POPULARITY TRAP : {family_share*100:.0f}% des agents appartiennent à la même famille "
                f"({list(family_counts.keys())[0]}) avec une faible densité d'évidence. Risque d'erreur corrélée."
            )
        else:
            warning = "✅ Diversité architecturale satisfaisante. Risque d'erreurs corrélées sous contrôle."

        return PopularityTrapReport(
            is_trap_detected=is_trap,
            correlation_index=round(correlation_idx, 3),
            dominant_model_family_share=round(family_share, 3),
            warning_message=warning,
        )


class MinoritySentinel:
    """
    Minority Sentinel Implementation (arXiv:2606.29270).
    Safeguards high-conviction, evidence-rich minority arguments from being silenced by majority voting.
    """

    def __init__(self, evidence_weight: float = 2.5, counter_example_bonus: float = 3.0):
        self.evidence_weight = evidence_weight
        self.counter_example_bonus = counter_example_bonus

    def arbitrate(
        self,
        propositions: List[AgentProposition],
        topic_summary: str = "",
    ) -> SentinelVerdict:
        """
        Arbitrates between majority and minority propositions based on evidentiary rigor.
        """
        if not propositions:
            return SentinelVerdict(
                selected_claim="Aucune proposition",
                is_minority_protected=False,
                majority_stance=0,
                sentinel_stance=0,
                evidentiary_margin=0.0,
                rationale="Pas de données soumises à la sentinelle.",
            )

        positive_props = [p for p in propositions if p.stance > 0]
        negative_props = [p for p in propositions if p.stance < 0]

        pos_count = len(positive_props)
        neg_count = len(negative_props)

        # Standard majority stance
        majority_stance = 1 if pos_count >= neg_count else -1

        # Calculate evidentiary strength for each stance
        pos_strength = sum(
            (p.evidence_count * self.evidence_weight)
            + (self.counter_example_bonus if p.has_counter_example else 0.0)
            + (p.confidence * 1.5)
            for p in positive_props
        )

        neg_strength = sum(
            (p.evidence_count * self.evidence_weight)
            + (self.counter_example_bonus if p.has_counter_example else 0.0)
            + (p.confidence * 1.5)
            for p in negative_props
        )

        # Determine winner based on evidentiary density
        sentinel_stance = 1 if pos_strength >= neg_strength else -1
        margin = abs(pos_strength - neg_strength)

        # Check if minority was protected against majority
        is_minority_protected = (
            (pos_count < neg_count and sentinel_stance == 1)
            or (neg_count < pos_count and sentinel_stance == -1)
        )

        if is_minority_protected:
            protected_props = positive_props if sentinel_stance == 1 else negative_props
            best_prop = max(protected_props, key=lambda p: p.evidence_count)
            rationale = (
                f"🛡️ Protection de la Sentinelle Minoritaire : La minorité ({len(protected_props)} nœud(s)) "
                f"l'emporte grâce à une densité d'évidence supérieure ({margin:.2f} pts) "
                f"et des contre-exemples formels irréfutables face à la majorité numérique brute."
            )
            selected_claim = best_prop.claim
        else:
            winning_props = positive_props if sentinel_stance == 1 else negative_props
            best_prop = max(winning_props, key=lambda p: p.evidence_count) if winning_props else propositions[0]
            rationale = "Accord entre le vote majoritaire et la force probante des évidences."
            selected_claim = best_prop.claim

        return SentinelVerdict(
            selected_claim=selected_claim,
            is_minority_protected=is_minority_protected,
            majority_stance=majority_stance,
            sentinel_stance=sentinel_stance,
            evidentiary_margin=round(margin, 2),
            rationale=rationale,
        )
