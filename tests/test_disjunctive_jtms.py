"""
Unit Tests for Disjunctive JTMS (Truth Maintenance System with Soft Disjunctive Support).
"""

import unittest
from local_llm_adk.epistemic.jtms import (
    DisjunctiveJTMS,
    EpistemicNode,
    EpistemicStatus,
    GateType,
)


class TestDisjunctiveJTMS(unittest.TestCase):
    """Test suite verifying non-destructive OR gates, AND cascades, and belief updates."""

    def setUp(self):
        self.jtms = DisjunctiveJTMS()

    def test_direct_node_lifecycle(self):
        node = self.jtms.add_node("fact_1", "Base Fact 1", gate_type=GateType.DIRECT)
        self.assertEqual(node.status, EpistemicStatus.UNTESTED)

        self.jtms.verify_node("fact_1", evidence="Empirical probe success", confidence=0.95)
        self.assertEqual(self.jtms.nodes["fact_1"].status, EpistemicStatus.VERIFIED)
        self.assertEqual(self.jtms.nodes["fact_1"].belief_score, 0.95)

    def test_and_gate_cascade_invalidation(self):
        """Under AND gate, if any premise fails, the conclusion must be REFUTED."""
        self.jtms.add_node("premise_a", "Premise A", gate_type=GateType.DIRECT)
        self.jtms.add_node("premise_b", "Premise B", gate_type=GateType.DIRECT)
        self.jtms.add_node(
            "conclusion_and",
            "Joint Conclusion",
            gate_type=GateType.AND,
            dependencies=["premise_a", "premise_b"],
        )

        self.jtms.verify_node("premise_a", "Proof A", confidence=1.0)
        self.jtms.verify_node("premise_b", "Proof B", confidence=1.0)
        self.assertEqual(self.jtms.nodes["conclusion_and"].status, EpistemicStatus.VERIFIED)

        # Refute premise_b -> conclusion_and should cascade to REFUTED
        invalidated = self.jtms.refute_node("premise_b", reason="Contradiction in measurement")
        self.assertIn("premise_b", invalidated)
        self.assertIn("conclusion_and", invalidated)
        self.assertEqual(self.jtms.nodes["conclusion_and"].status, EpistemicStatus.REFUTED)

    def test_or_gate_preserves_alternate_valid_branches(self):
        """Under OR gate, if one premise fails but another holds, conclusion remains VERIFIED."""
        self.jtms.add_node("method_1", "Algorithm 1 (Greedy)", gate_type=GateType.DIRECT)
        self.jtms.add_node("method_2", "Algorithm 2 (Dynamic Programming)", gate_type=GateType.DIRECT)
        self.jtms.add_node(
            "problem_solved",
            "Problem Solved Successfully",
            gate_type=GateType.OR,
            dependencies=["method_1", "method_2"],
        )

        self.jtms.verify_node("method_1", "Passed quick tests", confidence=0.8)
        self.jtms.verify_node("method_2", "Passed all tests", confidence=1.0)
        self.assertEqual(self.jtms.nodes["problem_solved"].status, EpistemicStatus.VERIFIED)

        # Refute method_1 (greedy fails on counter-example)
        invalidated = self.jtms.refute_node("method_1", reason="Counter-example found")
        self.assertIn("method_1", invalidated)
        # CRITICAL TEST: problem_solved must NOT be invalidated because method_2 is still VERIFIED!
        self.assertNotIn("problem_solved", invalidated)
        self.assertEqual(self.jtms.nodes["problem_solved"].status, EpistemicStatus.VERIFIED)
        self.assertEqual(self.jtms.nodes["problem_solved"].belief_score, 1.0)

        # Now refute method_2 as well -> problem_solved should now fail
        invalidated_2 = self.jtms.refute_node("method_2", reason="Memory limit exceeded")
        self.assertIn("problem_solved", invalidated_2)
        self.assertEqual(self.jtms.nodes["problem_solved"].status, EpistemicStatus.REFUTED)


if __name__ == "__main__":
    unittest.main()
