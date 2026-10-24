"""
Unit tests for U-Space & U-Lens single-pass uncertainty signal detection
(`local_llm_adk/inference/uspace_signals.py`) and `topo_adk_uspace_guarded`.
"""

from __future__ import annotations

import math
import os
import unittest
import numpy as np

from local_llm_adk.architectures.registry import get_architecture
from local_llm_adk.inference.uspace_signals import (
    CONE_D,
    USPACE_CATEGORIES,
    USPACE_TERMS,
    a_cone,
    compute_uspace_signals,
    get_uspace_basis,
    lowdin,
    sanitize_corrupted_script_spans,
    unit,
)


class TestUSpaceSignals(unittest.TestCase):
    def test_uspace_terms_completeness(self) -> None:
        self.assertEqual(len(USPACE_CATEGORIES), CONE_D)
        for cat in USPACE_CATEGORIES:
            self.assertIn(cat, USPACE_TERMS)
            self.assertGreaterEqual(len(USPACE_TERMS[cat]["anchors"]), 10)
            self.assertGreaterEqual(len(USPACE_TERMS[cat]["poles"]), 50)

    def test_lowdin_orthonormalization(self) -> None:
        rng = np.random.default_rng(42)
        M = unit(rng.standard_normal((128, CONE_D)))
        # Normalize columns
        M = M / np.linalg.norm(M, axis=0, keepdims=True)
        U = lowdin(M)
        self.assertEqual(U.shape, (128, CONE_D))
        gram = U.T @ U
        np.testing.assert_allclose(gram, np.eye(CONE_D), atol=1e-6)
        diag_align = np.einsum("hc,hc->c", U, M)
        self.assertTrue(np.all(diag_align > 0.0))

    def test_a_cone_and_simplex_shares(self) -> None:
        z_pos = np.array([0.8, 0.1, 0.1, 0.1], dtype=np.float64)
        z_neg = np.array([-0.8, -0.8, -0.8, -0.8], dtype=np.float64)
        ac_pos, sh_pos = a_cone(z_pos)
        ac_neg, sh_neg = a_cone(z_neg)
        self.assertGreater(float(ac_pos), float(ac_neg))
        self.assertAlmostEqual(float(np.sum(sh_pos)), 1.0, places=6)
        self.assertAlmostEqual(float(np.sum(sh_neg)), 1.0, places=6)
        self.assertEqual(int(np.argmax(sh_pos)), 0)

    def test_gguf_basis_extraction_and_corner_alignment(self) -> None:
        basis = get_uspace_basis("gemma3n:e4b")
        if basis is None:
            self.skipTest("gemma3n_e4b.gguf not available locally")
        self.assertIsNotNone(basis.U)
        gram = basis.U.T @ basis.U
        np.testing.assert_allclose(gram, np.eye(CONE_D), atol=1e-5)

        expected_corners = {
            "ambiguous": "ambiguity",
            "unknown": "incompleteness",
            "contradictory": "conflicting_evidence",
            "doubtful": "general_uncertainty",
        }
        for word, expected_cat in expected_corners.items():
            tid = basis.find_single_token_id(word)
            self.assertIsNotNone(tid, f"Expected single token for {word}")
            z = basis.project_token_id(int(tid))
            _, sh = a_cone(z)
            dom_cat = USPACE_CATEGORIES[int(np.argmax(sh))]
            self.assertEqual(dom_cat, expected_cat)

    def test_single_pass_estimators_ordering(self) -> None:
        # Confident trace (near-zero entropy)
        confident_lp = {
            "content": [
                {
                    "id": 100,
                    "token": "210",
                    "logprob": -1e-5,
                    "top_logprobs": [
                        {"id": 100, "token": "210", "logprob": -1e-5},
                        {"id": 101, "token": "200", "logprob": -14.0},
                        {"id": 102, "token": "220", "logprob": -15.0},
                    ],
                }
            ]
        }
        # Uncertain trace (flat distribution over competing numbers/words)
        uncertain_lp = {
            "content": [
                {
                    "id": 200,
                    "token": "170",
                    "logprob": -1.4,
                    "top_logprobs": [
                        {"id": 200, "token": "170", "logprob": -1.4},
                        {"id": 201, "token": "17", "logprob": -1.5},
                        {"id": 202, "token": "180", "logprob": -1.6},
                        {"id": 203, "token": "160", "logprob": -1.7},
                        {"id": 204, "token": "150", "logprob": -1.8},
                    ],
                }
            ]
        }
        sig_conf = compute_uspace_signals(
            confident_lp, model="gemma3n:e4b", response_text="210", prompt_text="What is 15 * 14?"
        )
        sig_unc = compute_uspace_signals(
            uncertain_lp,
            model="gemma3n:e4b",
            response_text="This is 170 parsecs.",
            prompt_text="Convert 55 million light-years to parsecs.",
        )
        self.assertLess(sig_conf.predictive_entropy, 0.05)
        self.assertGreater(sig_unc.predictive_entropy, 1.2)
        self.assertGreater(sig_unc.ulens, sig_conf.ulens)
        self.assertGreater(sig_unc.focal_numeric_max_entropy, 1.2)
        self.assertIn("high_numeric_uncertainty", sig_unc.anomaly_flags)
        self.assertEqual(sig_unc.recommended_action, "llm_epistemic_audit")
        self.assertEqual(sig_conf.recommended_action, "accept")

    def test_anomaly_detectors_and_sanitizer(self) -> None:
        dirty = "The Smilodon is extinct. The Giant Short-faced Cat (* প্রোটিউসের* *Proட்டியूस*) is another extinct feline."
        clean = sanitize_corrupted_script_spans(dirty, prompt="Name extinct felines.")
        self.assertEqual(
            clean,
            "The Smilodon is extinct. The Giant Short-faced Cat is another extinct feline.",
        )
        sig_script = compute_uspace_signals(None, response_text=dirty, prompt_text="Name extinct felines.")
        self.assertIn("corrupted_script_span", sig_script.anomaly_flags)

        sig_trunc = compute_uspace_signals(
            None,
            response_text="1. First point\n2. Second point\n3. Third",
            prompt_text="List 5 points.",
            finish_reason="length",
        )
        self.assertIn("abrupt_truncation", sig_trunc.anomaly_flags)
        self.assertEqual(sig_trunc.recommended_action, "llm_epistemic_audit")

    def test_zero_regex_in_architecture(self) -> None:
        import ast
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        for rel in (
            "local_llm_adk/inference/uspace_signals.py",
            "local_llm_adk/architectures/adk_reference_moa.py",
        ):
            tree = ast.parse((root / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "re", f"Forbidden import re in {rel}")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "re", f"Forbidden from re import in {rel}")

    def test_peak_entropy_span_localization_imp06(self) -> None:
        resp_text = (
            "First paragraph is completely certain and clear.\n\n"
            "Second paragraph contains a high-uncertainty guessed number 999.\n\n"
            "Third paragraph concludes the explanation cleanly."
        )
        lp_payload = {
            "content": [
                {"id": 10, "token": "First ", "logprob": -0.01, "top_logprobs": [{"id": 10, "token": "First ", "logprob": -0.01}]},
                {"id": 11, "token": "paragraph ", "logprob": -0.01, "top_logprobs": [{"id": 11, "token": "paragraph ", "logprob": -0.01}]},
                {"id": 12, "token": "certain.\n\n", "logprob": -0.01, "top_logprobs": [{"id": 12, "token": "certain.\n\n", "logprob": -0.01}]},
                {
                    "id": 20,
                    "token": "999",
                    "logprob": -1.5,
                    "top_logprobs": [
                        {"id": 20, "token": "999", "logprob": -1.5},
                        {"id": 21, "token": "888", "logprob": -1.5},
                        {"id": 22, "token": "777", "logprob": -1.5},
                        {"id": 23, "token": "666", "logprob": -1.5},
                    ],
                },
                {"id": 30, "token": "\n\nThird ", "logprob": -0.01, "top_logprobs": [{"id": 30, "token": "\n\nThird ", "logprob": -0.01}]},
                {"id": 31, "token": "paragraph.", "logprob": -0.01, "top_logprobs": [{"id": 31, "token": "paragraph.", "logprob": -0.01}]},
            ]
        }
        sig = compute_uspace_signals(lp_payload, model="gemma3n:e4b", response_text=resp_text)
        self.assertEqual(sig.peak_entropy_token_idx, 3)
        self.assertEqual(sig.uncertain_paragraph_idx, 1)
        self.assertIn("Second paragraph", sig.uncertain_span_text)
        self.assertLess(sig.first_paragraph_max_entropy, 0.05)

    def test_gbnf_grammars_defined_imp03(self) -> None:
        from local_llm_adk.architectures.adk_reference_moa import (
            GBNF_AUDITOR_DECISION,
            GBNF_TOOL_ROUTER,
        )

        self.assertIn("ACCEPT", GBNF_AUDITOR_DECISION)
        self.assertIn("SANDBOX", GBNF_AUDITOR_DECISION)
        self.assertIn("SEARCH", GBNF_AUDITOR_DECISION)
        self.assertIn("REWRITE", GBNF_AUDITOR_DECISION)
        self.assertIn("DIRECT", GBNF_TOOL_ROUTER)

    def test_architecture_registry_resolution(self) -> None:
        arch = get_architecture("topo_adk_uspace_guarded")
        self.assertEqual(arch.config.get("architecture_tag"), "topo_adk_uspace_guarded")
        self.assertTrue(arch.config.get("flags", {}).get("use_uspace_guard"))


if __name__ == "__main__":
    unittest.main()
