"""
Unit Tests for Safe Probe Harness and ReadOnlyASTGuard.
"""

import unittest
from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness


class TestSafeProbeHarness(unittest.TestCase):
    """Test suite verifying AST security invariants and sandbox execution."""

    def test_safe_math_probe_execution(self):
        code = "import math\nres = math.gcd(48, 18)\nprint(f'GCD={res}')"
        res = SafeProbeHarness.execute_python_probe(code, timeout_seconds=1.0)
        self.assertTrue(res.success)
        self.assertTrue(res.is_safe)
        self.assertIn("GCD=6", res.output)

    def test_prohibited_system_call_rejection(self):
        dangerous_code = "import os\nos.system('rm -rf /tmp/test')"
        res = SafeProbeHarness.execute_python_probe(dangerous_code, timeout_seconds=1.0)
        self.assertFalse(res.success)
        self.assertFalse(res.is_safe)
        self.assertIn("system()", res.error)

    def test_prohibited_subprocess_import(self):
        dangerous_code = "import subprocess\nsubprocess.run(['ls', '-la'])"
        res = SafeProbeHarness.execute_python_probe(dangerous_code, timeout_seconds=1.0)
        self.assertFalse(res.success)
        self.assertFalse(res.is_safe)
        self.assertIn("Prohibited import of system/network module: 'subprocess'", res.error)

    def test_prohibited_mutating_file_open(self):
        dangerous_code = "f = open('test.txt', 'w')\nf.write('hello')"
        res = SafeProbeHarness.execute_python_probe(dangerous_code, timeout_seconds=1.0)
        self.assertFalse(res.success)
        self.assertFalse(res.is_safe)
        self.assertIn("Prohibited mutating file open mode: 'w'", res.error)

    def test_prohibited_sql_drop_table(self):
        dangerous_code = "query = 'DROP TABLE users;'\nprint(query)"
        res = SafeProbeHarness.execute_python_probe(dangerous_code, timeout_seconds=1.0)
        self.assertFalse(res.success)
        self.assertFalse(res.is_safe)
        self.assertIn("Dangerous SQL mutation query detected", res.error)


if __name__ == "__main__":
    unittest.main()
