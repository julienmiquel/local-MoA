"""
Unit Tests for A2A (Agent-to-Agent) Inter-Agent Communication Bus.
-------------------------------------------------------------------
"""

import asyncio
import unittest

from local_llm_adk.a2a.bus import A2ABus
from local_llm_adk.a2a.protocol import A2AAction, A2AMessage
from local_llm_adk.pipeline.workflow import AdkMultiNodePipeline, PipelineConfig


class TestA2ACommunication(unittest.TestCase):
    def setUp(self):
        A2ABus.reset()
        self.bus = A2ABus.get_instance()

    def test_direct_and_broadcast_messaging(self):
        async def run_test():
            # 1. Direct message
            msg1 = A2AMessage(
                sender_id="node_1",
                recipient_id="node_2",
                action=A2AAction.QUERY,
                content="Quelle est ton hypothèse de consensus ?",
                phase="phase1",
            )
            await self.bus.post_message(msg1)

            # 2. Broadcast message
            msg2 = A2AMessage(
                sender_id="phase2_synthesizer",
                recipient_id="agent://broadcast",
                action=A2AAction.SYNTHESIZE,
                content="Voici la synthèse des 3 nœuds.",
                phase="phase2",
            )
            await self.bus.post_message(msg2)

            history = self.bus.get_all_history()
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0].sender_id, "node_1")
            self.assertEqual(history[0].recipient_id, "node_2")
            self.assertTrue(history[1].is_broadcast)

            # Check formatted log
            log_table = self.bus.get_formatted_log()
            self.assertIn("QUERY", log_table)
            self.assertIn("SYNTHESIZE", log_table)
            self.assertIn("node_1", log_table)
            self.assertIn("phase2_synthesizer", log_table)

        asyncio.run(run_test())

    def test_pipeline_a2a_integration(self):
        """Validates that running the ADK pipeline populates the A2A bus."""
        config = PipelineConfig(
            num_nodes=3,
            backend="emulated",
            enable_live_telemetry=False,
        )
        pipeline = AdkMultiNodePipeline(config)
        result = pipeline.execute("Comment concevoir un pipeline asynchrone ?")

        self.assertGreater(len(result.a2a_messages), 0)
        self.assertIn("PROPOSE", result.a2a_log)
        self.assertIn("SYNTHESIZE", result.a2a_log)
        self.assertIn("CRITIQUE", result.a2a_log)
        self.assertIn("AGREE", result.a2a_log)

        # Check that phase1, phase2, phase3, phase4 A2A messages were recorded
        actions = [m["action"] for m in result.a2a_messages]
        self.assertIn("propose", actions)
        self.assertIn("synthesize", actions)
        self.assertIn("critique", actions)
        self.assertIn("agree", actions)


if __name__ == "__main__":
    unittest.main()
