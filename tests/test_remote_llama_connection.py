#!/usr/bin/env python3
"""
Unit/integration tests for remote LLM server connectivity diagnostic suite.
"""

import unittest
from test_llama_server_connection import LlamaServerDiagnostic


class TestRemoteLlamaServerDiagnostic(unittest.TestCase):
    def setUp(self):
        self.diag = LlamaServerDiagnostic(
            base_url="https://192.168.86.250:1234/",
            timeout=1.5,
            insecure=True,
            auto_fallback=True,
        )

    def test_url_parsing(self):
        self.assertEqual(self.diag.scheme, "https")
        self.assertEqual(self.diag.host, "192.168.86.250")
        self.assertEqual(self.diag.port, 1234)

    def test_icmp_reachability(self):
        ok, latency, msg = self.diag.test_ping()
        # Host is verified to be on the local LAN
        self.assertTrue(ok, f"Host should respond to ping: {msg}")
        self.assertGreater(latency, 0.0)

    def test_tcp_port_detection(self):
        # Checks that port test executes cleanly and returns boolean + description
        ok, latency, msg = self.diag.test_tcp_socket()
        self.assertIsInstance(ok, bool)
        self.assertIsInstance(latency, float)
        self.assertIsInstance(msg, str)


if __name__ == "__main__":
    unittest.main()
