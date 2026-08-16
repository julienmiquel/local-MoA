"""
Unit Tests for the 30 Combinatorial Topologies Benchmark Module.
----------------------------------------------------------------
Verifies that all 30 combinatorial configurations are properly structured,
executable, and evaluate correctly.
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.benchmarks import (
    BenchmarkRunner,
    CombinatorialEvaluator,
    build_30_combinatorial_configs,
)


class TestBenchmarksCombinatorics(unittest.TestCase):
    def test_build_30_configs(self):
        configs = build_30_combinatorial_configs(backend_preference="emulated")
        self.assertEqual(len(configs), 30)

        # Check unique IDs
        ids = [c.combo_id for c in configs]
        self.assertEqual(len(set(ids)), 30)
        self.assertEqual(sorted(ids), list(range(1, 31)))

        # Verify variety of categories
        categories = set(c.category for c in configs)
        self.assertGreaterEqual(len(categories), 10)

        # Verify variety of prompt paradigms
        paradigms = set(c.prompt_paradigm for c in configs)
        self.assertIn("standard", paradigms)
        self.assertIn("socratic", paradigms)
        self.assertIn("adversarial", paradigms)
        self.assertIn("formal_proof", paradigms)
        self.assertIn("frugal", paradigms)
        self.assertIn("minority_sentinel", paradigms)

    def test_run_small_benchmark_subset(self):
        runner = BenchmarkRunner(backend_preference="emulated")
        # Run first 2 configurations to verify end-to-end execution
        runner.configs = runner.configs[:2]
        evaluations = runner.run_all()
        self.assertEqual(len(evaluations), 2)
        for ev in evaluations:
            self.assertGreater(ev.composite_score, 40.0)
            self.assertGreater(ev.factual_density_score, 40.0)
            self.assertGreater(ev.epistemic_diversity_score, 0.0)


if __name__ == "__main__":
    unittest.main()
