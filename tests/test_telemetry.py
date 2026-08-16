"""
Unit tests for OpenTelemetry Instrumentation in Google ADK Local LLM Suite.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import unittest
from opentelemetry.trace import StatusCode
from local_llm_adk.telemetry import TelemetryManager, get_tracer, get_meter, trace_span, record_step_event


class TestTelemetry(unittest.TestCase):
    def setUp(self):
        self.mgr = TelemetryManager.init(
            service_name="test-adk-telemetry",
            enable_live_console=False,
        )
        self.mgr.clear_spans()

    def test_span_creation_and_events(self):
        tracer = get_tracer("test.tracer")
        with tracer.start_as_current_span("test_node_span") as span:
            span.set_attribute("node.id", "node_1")
            span.set_attribute("tokens.generated", 42)
            record_step_event(span, "test_event", {"info": "step completed"})

        spans = self.mgr.get_collected_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].name, "test_node_span")
        self.assertEqual(spans[0].attributes["node.id"], "node_1")
        self.assertEqual(spans[0].attributes["tokens.generated"], 42)
        self.assertEqual(len(spans[0].events), 1)
        self.assertEqual(spans[0].events[0].name, "test_event")

    def test_trace_decorator(self):
        @trace_span("decorated_operation", attributes={"custom.attr": "value_123"})
        def sample_function(x, y):
            return x + y

        res = sample_function(10, 20)
        self.assertEqual(res, 30)

        spans = self.mgr.get_collected_spans()
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].name, "decorated_operation")
        self.assertEqual(spans[0].attributes["custom.attr"], "value_123")

    def test_span_report_formatting(self):
        tracer = get_tracer()
        with tracer.start_as_current_span("phase1_test") as span:
            span.set_attribute("node.id", "node_test")
            span.set_attribute("tokens.generated", 100)
            span.set_attribute("tokens_per_second", 45.2)

        report = self.mgr.format_span_report()
        self.assertIn("OPENTELEMETRY DISTRIBUTED TRACE REPORT", report)
        self.assertIn("phase1_test", report)
        self.assertIn("node.id=node_test", report)


if __name__ == "__main__":
    unittest.main()
