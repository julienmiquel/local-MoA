"""
Unit Tests for CompletenessSentinel and AdaptiveElasticMoARagEngine.
---------------------------------------------------------------------
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.collective_agents.completeness_sentinel import (
    AdaptiveElasticMoARagEngine,
    CompletenessSentinel,
)
from local_llm_adk.rag.retrievers import DocumentChunk


class TestCompletenessSentinel(unittest.TestCase):
    def setUp(self):
        self.sentinel = CompletenessSentinel(completeness_threshold=85.0)
        self.kb = [
            DocumentChunk(
                chunk_id="KB-1",
                content="Raft quorum for N=5 nodes is 3. ElectionTimeout must be 150-300ms.",
                entities=["Raft", "quorum", "electionTimeout"],
            ),
        ]

    def test_completeness_audit_complete(self):
        prompt = "Explique le quorum Raft et le timeout."
        text = "Le quorum Raft pour 5 nœuds est de 3 nœuds. Le timeout est de 150ms à 300ms."
        required = ["quorum", "raft", "timeout", "3"]
        audit = self.sentinel.audit_completeness(prompt, text, required)
        self.assertTrue(audit.is_complete)
        self.assertGreaterEqual(audit.completeness_score, 85.0)
        self.assertEqual(len(audit.missing_requirements), 0)

    def test_completeness_audit_incomplete_gap_detection(self):
        prompt = "Explique le quorum Raft et le code d'erreur nonce."
        text = "Le quorum Raft est 3."
        required = ["quorum", "raft", "ERR_NONCE_REPLAY", "Ed25519"]
        audit = self.sentinel.audit_completeness(prompt, text, required)
        self.assertFalse(audit.is_complete)
        self.assertIn("ERR_NONCE_REPLAY", audit.missing_requirements)
        self.assertGreater(len(audit.gap_delta_prompt), 0)

    def test_elastic_engine_complexity_scaling(self):
        engine = AdaptiveElasticMoARagEngine(self.kb)
        # Short simple prompt -> N=3
        h1, n1 = engine.estimate_complexity("Question simple sur Raft.")
        self.assertEqual(n1, 3)

        # Highly complex technical prompt -> N=5
        complex_prompt = (
            "Concevoir une architecture distribuée multi-agents tolérante aux pannes byzantines, "
            "optimisant le consensus sous Apple Silicon Metal MPS avec calcul formel de lemmes bayésiens et code asynchrone."
        )
        h2, n2 = engine.estimate_complexity(complex_prompt)
        self.assertGreaterEqual(n2, 4)
        self.assertGreater(h2, h1)


if __name__ == "__main__":
    unittest.main()
