"""Unit tests for ADKParallelForgeMoA (topo_adk_parallel_forge_moa) and complex_suites_dataset."""
from __future__ import annotations

import unittest
from local_llm_adk.architectures.adk_parallel_forge_moa import (
    _balance_js_delimiters,
    _check_js_syntax,
    _verify_python_blocks_in_sandbox,
    classify_structural_regime,
)
from local_llm_adk.benchmarks.complex_suites_dataset import (
    load_complex_suite,
    verify_and_load_complex_holdout10,
)


class ADKParallelForgeTests(unittest.TestCase):
    def test_structural_regime_routing(self) -> None:
        apps = load_complex_suite("app_dev4")
        for it in apps:
            self.assertEqual(classify_structural_regime(it["instruction"]), "COMPLETE_APP")

        longdocs = load_complex_suite("longdoc_dev8")
        for it in longdocs:
            self.assertEqual(classify_structural_regime(it["instruction"]), "LONG_DOC")

        codes = load_complex_suite("code_dev8")
        for it in codes:
            self.assertEqual(classify_structural_regime(it["instruction"]), "CODE_MODULE")

        self.assertEqual(
            classify_structural_regime("Explain the difference between fiscal and monetary policy in 3 paragraphs."),
            "CONCISE_ANALYTICAL",
        )

    def test_js_balancer_and_syntax_check(self) -> None:
        truncated_js = "window.APP = window.APP || {};\nAPP.init = function() {\n  const x = [1, 2, 3];\n  if (x.length > 0) {\n    APP.state = { ok: true "
        balanced = _balance_js_delimiters(truncated_js)
        ok, err = _check_js_syntax(balanced)
        self.assertTrue(ok, msg=f"Balanced JS failed node --check: {err}\n{balanced}")

    def test_python_sandbox_verifier(self) -> None:
        good_md = "Here is the solution:\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\nassert add(2, 3) == 5\n```"
        ok, err = _verify_python_blocks_in_sandbox(good_md)
        self.assertTrue(ok, msg=err)

        bad_md = "Here is a buggy solution:\n```python\ndef add(a: int, b: int) -> int:\n    return a - b\nassert add(2, 3) == 5\n```"
        ok2, err2 = _verify_python_blocks_in_sandbox(bad_md)
        self.assertFalse(ok2)
        self.assertIn("AssertionError", err2)

    def test_sealed_complex_holdout10_integrity(self) -> None:
        seal, items = verify_and_load_complex_holdout10()
        self.assertEqual(len(items), 10)
        self.assertEqual(seal["count"], 10)


if __name__ == "__main__":
    unittest.main()
