"""Unit tests for sanitized ToolForge registry, provenance, forge partition, and ablation flags (R3 & R4)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from local_llm_adk.architectures import toolforge_registry as tf
from local_llm_adk.architectures import uspace_combinatorial_hybrid_moa as uch
from local_llm_adk.architectures import uspace_toolforge_hybrid_moa as uth

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import moa_lab  # type: ignore  # noqa: E402


class ToolForgeSanitizationTests(unittest.TestCase):
    def test_no_hardcoded_9x9_solver_or_grid_gap(self) -> None:
        self.assertFalse(hasattr(tf, "_solve_9x9_grid_from_prompt"))
        self.assertFalse(hasattr(uch, "_solve_9x9_grid_from_prompt"))
        # A 9x9 pipe grid with duplicate digits must NOT trigger any grid-specific gap
        grid_text = "\n".join(["| 1 | 1 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |"] * 9)
        gap = tf.detect_capability_gap(grid_text)
        self.assertEqual(gap, "")

    def test_synthesis_prompts_are_capability_level_only(self) -> None:
        texts = "\n".join(tf.synthesis_prompt_texts()).lower()
        for banned in (
            "christmas",
            "halloween",
            "valentine",
            "new year",
            "sudoku",
            "latin square",
            "9x9",
            "stitch boundary",
            "3x3 box",
        ):
            self.assertNotIn(banned, texts, f"Banned item-specific term '{banned}' found in synthesis prompts")

    def test_forge_partition_is_disjoint_from_dev42_dev92_and_holdouts(self) -> None:
        pfile = ROOT / "data" / "forge_partition_ids.json"
        self.assertTrue(pfile.is_file())
        data = json.loads(pfile.read_text(encoding="utf-8"))
        forge_ids = set(data["ids"])
        dev42_ids = {x["id"] for x in moa_lab.load_suite("dev42")}
        dev92_ids = {x["id"] for x in moa_lab.load_suite("dev92")}
        holdout_ids = {x["id"] for x in moa_lab.load_suite("holdout_all")}
        self.assertEqual(len(forge_ids), 346)
        self.assertEqual(forge_ids & dev42_ids, set())
        self.assertEqual(forge_ids & dev92_ids, set())
        self.assertEqual(forge_ids & holdout_ids, set())

    def test_quarantine_and_provenance_filtering_in_lookup(self) -> None:
        sample_code = (
            "import math\n"
            "TOOL_META = {'tool_id': 't1', 'name': 't1', 'description': 'generic math helper', 'capability_tags': ['math']}\n"
            "def can_handle(prompt: str, draft: str) -> bool:\n"
            "    return 'compute' in prompt.lower() or len(draft) > 0\n"
            "def execute_tool(prompt: str, draft: str) -> dict:\n"
            "    return {'status': 'ok', 'output': str(len(prompt)), 'direct_answer': 'Result is 42.'}\n"
        )
        code_sha = tf.sha256_text(sample_code)
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "reg.json"
            reg_path.write_text(
                json.dumps(
                    {
                        "registry_kind": "forge",
                        "registry_version": "2.0",
                        "tools": [
                            {
                                "tool_id": "quarantined_tool",
                                "gap_type": "epistemic_capability_refusal",
                                "python_code": sample_code,
                                "quarantined": True,
                                "quarantine_reason": "contaminated",
                                "code_sha256": code_sha,
                                "provenance": tf.make_provenance("alpaca:0", "p", "forge", "r1", sample_code),
                            },
                            {
                                "tool_id": "dev42_tool",
                                "gap_type": "epistemic_capability_refusal",
                                "python_code": sample_code,
                                "code_sha256": code_sha,
                                "provenance": tf.make_provenance("alpaca:1", "p", "eval_or_runtime", "r1", sample_code),
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            reg = tf.ToolForgeRegistry(reg_path)
            self.assertEqual(reg.eligible_tools(), [])
            res = reg.lookup_and_execute(
                "Please compute this",
                "I do not have access to real-time data.",
                "epistemic_capability_refusal",
            )
            self.assertIsNone(res)

            # Add a valid forge tool with complete provenance -> eligible
            reg.tools.append(
                {
                    "tool_id": "valid_forge_tool",
                    "gap_type": "epistemic_capability_refusal",
                    "python_code": sample_code,
                    "code_sha256": code_sha,
                    "provenance": tf.make_provenance("alpaca:0", "p", "forge", "r1", sample_code),
                }
            )
            reg.save()
            eligible = reg.eligible_tools()
            self.assertEqual([t["tool_id"] for t in eligible], ["valid_forge_tool"])

    def test_ablation_flags_normalized_in_hybrid(self) -> None:
        arch = uth.USpaceToolForgeHybridMoA()
        flags = arch._ablation_flags({"disable_c1": True, "disable_ast": True})
        self.assertTrue(flags["disable_c1"])
        self.assertFalse(flags["disable_c2"])
        self.assertFalse(flags["disable_c3"])
        self.assertTrue(flags["disable_ast"])


if __name__ == "__main__":
    unittest.main()
