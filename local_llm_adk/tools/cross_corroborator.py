"""
Cross-Corroborator & Bi-Directional Contradiction Matrix.
----------------------------------------------------------
Detects logical contradictions between multiple proposer streams and triggers
targeted micro-RAG retrieval to arbitrate disputed invariants before synthesis.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


class CrossCorroborator:
    """Bi-Directional Alignment & Contradiction Resolution Engine."""

    @staticmethod
    def extract_key_claims(text: str) -> List[str]:
        """Extracts bullet points, equations, or key declarative sentences."""
        sentences = [s.strip() for s in re.split(r"[.\n]", text) if len(s.strip()) > 15]
        return sentences[:6]

    @classmethod
    def compute_mutual_consistency(
        cls, proposals: List[str]
    ) -> Tuple[float, List[str]]:
        """
        Computes consensus score [0..1] and extracts conflicting statements.
        """
        if len(proposals) < 2:
            return 1.0, []

        conflicts: List[str] = []
        token_sets = [set(re.findall(r"\b\w{4,}\b", p.lower())) for p in proposals]

        pairwise_overlaps = []
        for i in range(len(token_sets)):
            for j in range(i + 1, len(token_sets)):
                s1, s2 = token_sets[i], token_sets[j]
                if s1 and s2:
                    inter = len(s1.intersection(s2))
                    union = len(s1.union(s2))
                    overlap = inter / max(1, union)
                    pairwise_overlaps.append(overlap)
                    if overlap < 0.15:
                        conflicts.append(f"Divergence sémantique entre Proposer {i+1} et Proposer {j+1}")

        avg_consistency = sum(pairwise_overlaps) / max(1, len(pairwise_overlaps))
        return round(avg_consistency, 3), conflicts

    @classmethod
    def arbitrate_and_enrich(
        cls,
        proposals: List[str],
        prompt: str,
        retriever: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Calculates consistency, detects contradictions, and optionally fetches
        targeted micro-RAG chunks if consistency is low.
        """
        consistency_score, conflicts = cls.compute_mutual_consistency(proposals)
        needs_micro_rag = consistency_score < 0.20 and len(conflicts) > 0
        micro_rag_ctx = ""

        if needs_micro_rag and retriever:
            dispute_query = f"Arbitrage et faits précis pour : {prompt[:120]}"
            chunks = retriever.retrieve(dispute_query, top_k=1)
            if chunks:
                micro_rag_ctx = f"\n\n[Arbitrage RAG Ciblé Contradiction] :\n{chunks[0].chunk.content}"

        return {
            "consistency_score": consistency_score,
            "conflicts": conflicts,
            "has_conflicts": len(conflicts) > 0,
            "micro_rag_ctx": micro_rag_ctx,
        }
