"""
Multi-Agent Debate, Consensus Emergence & Divergent Thinking Protocols.
-----------------------------------------------------------------------
Pillar 3 of Collective Agent Intelligence.
References:
  - Du et al. (2023) - Improving Factuality and Reasoning in LLMs through Multiagent Debate (arXiv:2305.14325)
  - Liang et al. (2023) - Encouraging Divergent Thinking in LLMs through Multi-Agent Debate (arXiv:2305.19118)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class DebateRole(str, Enum):
    PROPONENT = "proponent"          # Defends the primary hypothesis
    OPPONENT = "opponent"            # Challenges assumptions and identifies edge cases
    FORMALIST = "formalist"          # Tests rigorous proofs and mathematical bounds
    EMPIRICIST = "empiricist"        # Focuses on operational benchmarks and reality check
    MODERATOR = "moderator"          # Synthesizes debate rounds and guides convergence


@dataclass
class DebateTurn:
    """Represents a single utterance or argument in a multi-turn debate."""

    round_number: int
    speaker_id: str
    role: DebateRole
    thesis: str
    critiques: List[str] = field(default_factory=list)
    concessions: List[str] = field(default_factory=list)
    evidence_points: List[str] = field(default_factory=list)


@dataclass
class DebateState:
    """State of an ongoing multi-round epistemic debate."""

    topic: str
    turns: List[DebateTurn] = field(default_factory=list)
    current_round: int = 1
    has_reached_consensus: bool = False
    consensus_summary: str = ""
    dissenting_views: List[str] = field(default_factory=list)


class DivergentThinkingPrior:
    """
    Enforces cognitive divergence among agents to avoid anchoring bias (Liang et al., 2023).
    Assigns complementary, orthogonal analytical priors to participating models.
    """

    ORTHOGONAL_PERSPECTIVES = {
        "architectural": "Privilégie le découplage, l'invariance aux pannes, la modularité et la scalabilité des systèmes.",
        "formal_mathematical": "Exige des preuves rigoureuses, des bornes de complexité O(n), et des théorèmes vérifiables.",
        "empirical_operational": "Vérifie les métriques réelles de terrain : latence, throughput, profil mémoire et ratios coût/bénéfice.",
        "adversarial_security": "Recherche activement les failles, les cas pathologiques, les biais cachés et les attaques par déni de service.",
        "socio_ergonomic": "Évalue l'adéquation au besoin utilisateur, la clarté cognitive, l'éthique et la gouvernance.",
    }

    @classmethod
    def get_perspective_prompt(cls, perspective_key: str) -> str:
        desc = cls.ORTHOGONAL_PERSPECTIVES.get(
            perspective_key, "Analyse le problème sous un angle critique et indépendant."
        )
        return (
            f"[POSTURE COGNITIVE DIVERGENTE : {perspective_key.upper()}]\n"
            f"Consigne d'indépendance de jugement : {desc}\n"
            f"Ne valide pas une proposition par simple conformisme. Exprime tes réserves légitimes."
        )


class MultiAgentDebateEngine:
    """
    Multi-round multi-agent debate orchestrator (Du et al., 2023).
    Executes iterative rounds of argument, cross-examination, and convergence.
    """

    def __init__(self, max_rounds: int = 3, convergence_threshold: float = 0.85):
        self.max_rounds = max_rounds
        self.convergence_threshold = convergence_threshold

    def format_round_prompt(
        self,
        state: DebateState,
        agent_id: str,
        role: DebateRole,
        perspective_key: str = "architectural",
    ) -> str:
        """
        Builds the context-rich prompt for an agent participating in Round R of debate.
        """
        divergence_prior = DivergentThinkingPrior.get_perspective_prompt(perspective_key)
        
        history_lines: List[str] = []
        if state.turns:
            history_lines.append("### 📜 Historique des interventions précédentes :\n")
            for t in state.turns:
                history_lines.append(
                    f"• [Tour {t.round_number}] **{t.speaker_id}** ({t.role.value}) : {t.thesis[:300]}..."
                )

        history_text = "\n".join(history_lines) if history_lines else "Aucune intervention préalable (Début du débat)."

        prompt = (
            f"=== 🏛️ DÉBAT MULTI-AGENTS (Tour {state.current_round}/{self.max_rounds}) ===\n"
            f"Sujet de délibération : « {state.topic} »\n\n"
            f"{divergence_prior}\n\n"
            f"{history_text}\n\n"
            f"Ta mission en tant que **{agent_id}** ({role.value}) :\n"
            f"1. Réfute ou affine les arguments avancés par tes pairs au tour précédent.\n"
            f"2. Expose tes arguments forts étayés par des faits ou des preuves.\n"
            f"3. Si un consensus se dégage sur un point, acte-le formellement tout en précisant tes conditions."
        )
        return prompt

    def assess_consensus(self, state: DebateState) -> Tuple[bool, str, List[str]]:
        """
        Evaluates whether semantic consensus has been achieved across participating debate turns.
        """
        if state.current_round < 2 or not state.turns:
            return False, "Débat en cours d'exploration initiale", []

        recent_turns = [t for t in state.turns if t.round_number == state.current_round]
        if not recent_turns:
            recent_turns = state.turns[-len(DebateRole):]

        concessions_count = sum(len(t.concessions) for t in recent_turns)
        critiques_count = sum(len(t.critiques) for t in recent_turns)

        # Ratio of convergence: high concessions / low unresolved hard critiques
        if critiques_count == 0 or (concessions_count / max(1, critiques_count)) >= self.convergence_threshold:
            state.has_reached_consensus = True
            summary = f"Consensus robuste atteint au tour {state.current_round} ({concessions_count} convergences formelles)."
            return True, summary, []
        else:
            dissenting = [f"Contradiction soulevée par {t.speaker_id}" for t in recent_turns if t.critiques]
            state.dissenting_views = dissenting
            return False, f"Divergences résiduelles en discussion ({len(dissenting)} points ouverts)", dissenting
