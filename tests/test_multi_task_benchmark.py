"""
Unit Tests for the Cross-Task Multi-Domain Generalization Benchmark.
-------------------------------------------------------------------
Verifies the dataset of 5 tasks, stability metrics, Kendall tau computation,
and G-Score calculations.
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.benchmarks import (
    CrossTaskStabilityEvaluator,
    MultiTaskGeneralizationRunner,
    get_standard_multi_task_dataset,
)


class TestMultiTaskBenchmark(unittest.TestCase):
    def test_multi_task_dataset(self):
        tasks = get_standard_multi_task_dataset()
        self.assertEqual(len(tasks), 5)
        task_ids = [t.task_id for t in tasks]
        self.assertIn("task_systems", task_ids)
        self.assertIn("task_math_logic", task_ids)
        self.assertIn("task_software_code", task_ids)
        self.assertIn("task_epistemic_science", task_ids)
        self.assertIn("task_dialectic_policy", task_ids)

        for t in tasks:
            self.assertGreater(len(t.key_concepts), 5)
            self.assertGreater(len(t.prompt), 50)

    def test_kendall_tau_computation(self):
        evaluator = CrossTaskStabilityEvaluator()
        # Perfect concordance
        rank_a = [1, 2, 3, 4, 5]
        rank_b = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(evaluator._calculate_kendall_tau(rank_a, rank_b), 1.0)

        # Inversion
        rank_c = [5, 4, 3, 2, 1]
        self.assertAlmostEqual(evaluator._calculate_kendall_tau(rank_a, rank_c), -1.0)

        # Partial concordance
        rank_d = [1, 3, 2, 4, 5]
        tau = evaluator._calculate_kendall_tau(rank_a, rank_d)
        self.assertGreater(tau, 0.7)

    def test_small_multi_task_run(self):
        runner = MultiTaskGeneralizationRunner(backend_preference="emulated", selected_combos=[20, 18, 1])
        # Limit to 2 tasks for fast unit testing
        runner.tasks = runner.tasks[:2]
        analysis = runner.run_multi_task_benchmark()
        self.assertEqual(analysis.num_tasks, 2)
        self.assertEqual(analysis.num_topologies, 3)
        self.assertGreater(analysis.mean_kendall_tau, 0.0)


if __name__ == "__main__":
    unittest.main()
