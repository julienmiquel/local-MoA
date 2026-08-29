"""
Unit Tests for Speculative Execution & Epistemic Context Rollback.
"""

import unittest
from local_llm_adk.speculative.context_manager import SpeculativeContextManager
from local_llm_adk.speculative.nli_auditor import DualTierNLIAuditor, NLIVerdict


class TestSpeculativeRollback(unittest.TestCase):
    """Test suite verifying context truncation, negative memory logs, and NLI matrices."""

    def test_nli_fast_matrix_polar_opposites(self):
        verdict, conf, reason = DualTierNLIAuditor.audit_fast_matrix(
            premise="Access to this resource is strictly allowed for all users.",
            hypothesis="Access to this resource is completely forbidden for all users.",
        )
        self.assertEqual(verdict, NLIVerdict.CONTRADICTION)
        self.assertGreater(conf, 0.85)

    def test_nli_fast_matrix_entailment(self):
        verdict, conf, reason = DualTierNLIAuditor.audit_fast_matrix(
            premise="The algorithm runs in linear time with optimal memory efficiency.",
            hypothesis="The algorithm exhibits linear time complexity and optimal efficiency.",
        )
        self.assertEqual(verdict, NLIVerdict.ENTAILMENT)

    def test_physical_context_truncation(self):
        mgr = SpeculativeContextManager(max_rollbacks=3)
        base_prompt = "User Prompt: Compute Euclidean distance."
        mgr.push_checkpoint("cp_1", "Assume Cartesian coordinates", "Deduce sqrt(dx^2 + dy^2)", snapshot_prompt=base_prompt)

        step2_prompt = f"{base_prompt}\n\nStep 1: Cartesian coordinates confirmed."
        mgr.push_checkpoint("cp_2", "Assume Manhattan L1 metric is identical to Euclidean L2", "Formula is abs(dx) + abs(dy)", snapshot_prompt=step2_prompt, parent_id="cp_1")

        self.assertEqual(len(mgr.stack), 2)

        # Trigger rollback on cp_2
        truncated_prompt, neg_memory = mgr.rollback(
            refuted_commitment_id="cp_2",
            conflict_reason="L1 Manhattan metric is not Euclidean L2 metric.",
            anti_pattern_hint="Use Pythagorean sum of squares.",
        )

        self.assertEqual(len(mgr.stack), 1)
        self.assertEqual(mgr.rollback_count, 1)
        self.assertIn("NEGATIVE MEMORY", neg_memory)
        self.assertIn("L1 Manhattan metric is not Euclidean L2 metric", neg_memory)
        self.assertEqual(truncated_prompt, base_prompt)


if __name__ == "__main__":
    unittest.main()
