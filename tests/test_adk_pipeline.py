"""
End-to-End Tests for Google ADK Multi-Node Parallel Orchestrator.
----------------------------------------------------------------
Tests 2 to N nodes, 4 phases, and OpenTelemetry instrumentation.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import unittest
from local_llm_adk.nodes.node_config import create_default_roster
from local_llm_adk.pipeline.workflow import AdkMultiNodePipeline, PipelineConfig


class TestAdkMultiNodePipeline(unittest.TestCase):
    def test_pipeline_2_nodes(self):
        config = PipelineConfig(
            num_nodes=2,
            backend="emulated",
            enable_live_telemetry=False,
        )
        pipeline = AdkMultiNodePipeline(config)
        result = pipeline.execute("Comment concevoir un système hautement disponible ?")

        self.assertEqual(result.num_nodes, 2)
        self.assertEqual(len(result.phase1_outputs), 2)
        self.assertTrue("node_1" in result.phase1_outputs)
        self.assertTrue("node_2" in result.phase1_outputs)
        
        # Phase 2 Synthesis
        self.assertIsNotNone(result.phase2_synthesis)
        self.assertGreater(len(result.phase2_synthesis), 20)

        # Phase 3 Peer Reviews
        self.assertEqual(len(result.phase3_reviews), 2)
        self.assertTrue("node_1" in result.phase3_reviews)
        self.assertTrue("node_2" in result.phase3_reviews)

        # Phase 4 Aggregation
        self.assertIsNotNone(result.phase4_final_result)
        self.assertGreater(len(result.phase4_final_result), 50)

        # OpenTelemetry
        self.assertTrue(bool(result.otel_trace_id))
        self.assertIn("OPENTELEMETRY DISTRIBUTED TRACE REPORT", result.otel_report)

    def test_pipeline_3_nodes(self):
        config = PipelineConfig(
            num_nodes=3,
            backend="emulated",
            enable_live_telemetry=False,
        )
        pipeline = AdkMultiNodePipeline(config)
        result = pipeline.execute("Quels sont les avantages et inconvénients des microservices ?")

        self.assertEqual(result.num_nodes, 3)
        self.assertEqual(len(result.phase1_outputs), 3)
        self.assertEqual(len(result.phase3_reviews), 3)
        self.assertGreater(len(result.phase4_final_result), 50)

    def test_pipeline_5_nodes(self):
        config = PipelineConfig(
            num_nodes=5,
            backend="emulated",
            enable_live_telemetry=False,
        )
        pipeline = AdkMultiNodePipeline(config)
        result = pipeline.execute("Optimisation du débit d'inférence LLM sur Apple Silicon Metal MPS.")

        self.assertEqual(result.num_nodes, 5)
        self.assertEqual(len(result.phase1_outputs), 5)
        self.assertEqual(len(result.phase3_reviews), 5)
        self.assertGreater(len(result.phase4_final_result), 50)


if __name__ == "__main__":
    unittest.main()
