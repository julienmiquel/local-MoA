"""
Mixture-of-Agents (MoA), LLM-Blender (PairRanker + GenFuser) & Agent Forest.
-----------------------------------------------------------------------------
Pillar 1 of Collective Agent Intelligence.
References:
  - Wang et al. (2024) - Mixture-of-Agents Enhances Large Language Model Capabilities (arXiv:2406.04692)
  - Jiang, Ren & Lin (ACL 2023) - LLM-Blender: Ensembling LLMs with Pairwise Ranking & Generative Fusion (arXiv:2306.02561)
  - Li et al. (TMLR 2024) - More Agents Is All You Need (arXiv:2402.05120)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class CandidateResponse:
    """Represents a generated candidate response from an individual LLM agent."""

    agent_id: str
    content: str
    confidence: float = 0.8
    metadata: Dict[str, Any] = field(default_factory=dict)
    rank_score: float = 0.0


@dataclass
class PairwiseComparison:
    """Result of a pairwise comparison between two candidate responses."""

    candidate_a_id: str
    candidate_b_id: str
    winner_id: str
    margin: float
    rationale: str = ""


class PairRanker:
    """
    PairRanker implementation inspired by LLM-Blender (Jiang et al., ACL 2023).
    Performs all-pairs tournament ranking or Swiss-system comparisons with Bradley-Terry modeling.
    """

    def __init__(self, criteria_weights: Optional[Dict[str, float]] = None):
        self.criteria_weights = criteria_weights or {
            "factual_density": 0.30,
            "logical_coherence": 0.30,
            "argumentative_depth": 0.25,
            "conciseness_clarity": 0.15,
        }

    def evaluate_pairwise(
        self,
        candidate_a: CandidateResponse,
        candidate_b: CandidateResponse,
        evaluator_fn: Optional[Callable[[str, str], Tuple[float, str]]] = None,
    ) -> PairwiseComparison:
        """
        Compares two candidates and returns a PairwiseComparison.
        """
        if evaluator_fn:
            margin, rationale = evaluator_fn(candidate_a.content, candidate_b.content)
        else:
            # Heuristic multi-criteria baseline evaluation
            score_a = self._compute_heuristic_score(candidate_a)
            score_b = self._compute_heuristic_score(candidate_b)
            diff = score_a - score_b
            margin = math.tanh(diff)
            rationale = (
                f"Candidate {candidate_a.agent_id} (score {score_a:.2f}) vs "
                f"Candidate {candidate_b.agent_id} (score {score_b:.2f})"
            )

        winner_id = candidate_a.agent_id if margin >= 0 else candidate_b.agent_id
        return PairwiseComparison(
            candidate_a_id=candidate_a.agent_id,
            candidate_b_id=candidate_b.agent_id,
            winner_id=winner_id,
            margin=abs(margin),
            rationale=rationale,
        )

    def _compute_heuristic_score(self, cand: CandidateResponse) -> float:
        text = cand.content.strip()
        length = len(text.split())
        
        # Penalize too short (<20 words) or empty
        length_score = min(1.0, length / 120.0) if length >= 20 else 0.2
        
        # Factual density: presence of structured markers, technical depth
        has_structure = 1.0 if ("\n-" in text or "\n1." in text or "\n*" in text) else 0.5
        technical_density = min(1.0, (text.count(":") + text.count("(") + text.count(".")) / 15.0)
        
        score = (
            self.criteria_weights["factual_density"] * technical_density
            + self.criteria_weights["logical_coherence"] * has_structure
            + self.criteria_weights["argumentative_depth"] * length_score
            + self.criteria_weights["conciseness_clarity"] * (1.0 if length < 500 else 0.7)
        )
        return score + (cand.confidence * 0.2)

    def rank_candidates(
        self, candidates: List[CandidateResponse]
    ) -> List[CandidateResponse]:
        """
        Ranks all candidates via round-robin tournament with Bradley-Terry preference aggregation.
        """
        if not candidates:
            return []
        if len(candidates) == 1:
            candidates[0].rank_score = 1.0
            return candidates

        scores: Dict[str, float] = {c.agent_id: 0.0 for c in candidates}
        n = len(candidates)

        for i in range(n):
            for j in range(i + 1, n):
                comp = self.evaluate_pairwise(candidates[i], candidates[j])
                # Bradley-Terry style probability update
                diff_sign = 1.0 if comp.winner_id == candidates[i].agent_id else -1.0
                prob_a_wins = 1.0 / (1.0 + math.exp(-comp.margin * diff_sign))
                scores[candidates[i].agent_id] += prob_a_wins
                scores[candidates[j].agent_id] += (1.0 - prob_a_wins)

        # Normalize scores to [0, 1]
        max_score = max(scores.values()) if scores else 1.0
        min_score = min(scores.values()) if scores else 0.0
        score_range = max_score - min_score if max_score > min_score else 1.0

        for c in candidates:
            c.rank_score = (scores[c.agent_id] - min_score) / score_range

        return sorted(candidates, key=lambda x: x.rank_score, reverse=True)


class GenFuser:
    """
    GenFuser implementation inspired by LLM-Blender (Jiang et al., ACL 2023).
    Extracts non-redundant insights and synthesizes a high-fidelity fusion from ranked candidates.
    """

    def fuse(
        self,
        ranked_candidates: List[CandidateResponse],
        topic_title: str = "",
        max_sources: int = 5,
    ) -> str:
        """
        Fuses the top-k candidates into a structured synthesis.
        """
        top_candidates = ranked_candidates[:max_sources]
        if not top_candidates:
            return ""
        if len(top_candidates) == 1:
            return top_candidates[0].content

        sections: List[str] = []
        if topic_title:
            sections.append(f"### 🔀 Synthèse Générative par Fusion (LLM-Blender GenFuser) : {topic_title}\n")

        # Collect distinct key arguments across top candidates
        aggregated_points: List[str] = []
        for rank, cand in enumerate(top_candidates, 1):
            lines = [l.strip() for l in cand.content.splitlines() if l.strip()]
            for line in lines:
                if line.startswith(("-", "*", "1.", "2.", "3.", "•", "###")) and len(line) > 15:
                    if not any(self._is_near_duplicate(line, p) for p in aggregated_points):
                        aggregated_points.append(f"[{cand.agent_id} | R{rank}] {line}")

        sections.append(f"**Convergences et éléments saillants extraits ({len(top_candidates)} sources d'inférence) :**\n")
        for pt in aggregated_points[:8]:
            sections.append(f"{pt}")

        return "\n".join(sections)

    @staticmethod
    def _is_near_duplicate(text_a: str, text_b: str, threshold: float = 0.65) -> bool:
        words_a = set(text_a.lower().split())
        words_b = set(text_b.lower().split())
        if not words_a or not words_b:
            return False
        jaccard = len(words_a & words_b) / len(words_a | words_b)
        return jaccard >= threshold


class MoALayer:
    """
    Mixture-of-Agents (MoA) Layer (Wang et al., 2024).
    Each layer aggregates outputs from previous layers and feeds them to current layer proposers.
    """

    def __init__(self, layer_index: int, num_agents: int):
        self.layer_index = layer_index
        self.num_agents = num_agents
        self.ranker = PairRanker()
        self.fuser = GenFuser()

    def build_layer_prompt(
        self, original_query: str, previous_layer_outputs: List[CandidateResponse]
    ) -> str:
        """
        Constructs the augmented prompt for the current MoA layer,
        providing the synthesis and ranked context of previous agents.
        """
        ranked = self.ranker.rank_candidates(previous_layer_outputs)
        fused_context = self.fuser.fuse(ranked, max_sources=len(ranked))
        
        prompt = (
            f"[COUCHE MOA #{self.layer_index} - MIXTURE-OF-AGENTS]\n"
            f"Requête initiale : {original_query}\n\n"
            f"--- Perspectives des pairs de la couche précédente (MoA Layer {self.layer_index - 1}) ---\n"
            f"{fused_context}\n\n"
            f"Consigne : En t'appuyant sur ces perspectives complémentaires, affine, corrige et approfondis l'analyse."
        )
        return prompt


class AgentForest:
    """
    Agent Forest Scaling Architecture (Li et al., TMLR 2024 - 'More Agents Is All You Need').
    Models parallel agent swarm expansion and predicts scaling performance gains.
    """

    @staticmethod
    def compute_theoretical_gain(
        num_agents: int, base_single_agent_acc: float = 0.65, task_complexity: float = 0.8
    ) -> float:
        """
        Calculates theoretical performance gain based on Agent Forest scaling laws.
        Performance scales logarithmically/asymptotically with the number of parallel agents.
        """
        if num_agents <= 1:
            return base_single_agent_acc
        scaling_factor = 1.0 - math.exp(-0.45 * (num_agents - 1))
        max_possible_gain = (1.0 - base_single_agent_acc) * task_complexity
        return min(0.99, base_single_agent_acc + (max_possible_gain * scaling_factor))
