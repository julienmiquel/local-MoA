"""Unit tests for transitive import closure, registry scanning, and R8 prompt entity detection in leak_scan.py (R4)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents" / "skills" / "moa-scientific-rigor" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import leak_scan  # type: ignore  # noqa: E402


class LeakScanTransitiveAndR8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.idx = leak_scan.CorpusIndex(leak_scan.load_corpus(), leak_scan.load_fingerprints())

    def test_local_import_closure_includes_toolforge_registry(self) -> None:
        mod = leak_scan.arch_module_file("topo_adk_uspace_toolforge_hybrid")
        self.assertIsNotNone(mod)
        closure = leak_scan.local_import_closure([mod])
        names = {p.name for p in closure}
        self.assertIn("uspace_toolforge_hybrid_moa.py", names)
        self.assertIn("toolforge_registry.py", names)
        self.assertIn("uspace_combinatorial_hybrid_moa.py", names)

    def test_r8_flags_pre_sanitization_holiday_and_grid_prompts_and_quarantined_registry(self) -> None:
        # 1) Quarantined registry must produce R8 findings
        q_reg = ROOT / "output" / "tool_registry" / "2026-10-24_1514_generalist_tools_registry_quarantine.json"
        findings = leak_scan.scan_registry_file(q_reg, self.idx)
        r8_rules = [f for f in findings if f.rule == "R8_BENCH_NGRAM_IN_PROMPT"]
        self.assertTrue(len(r8_rules) >= 2)
        self.assertTrue(any("QUARANTAINE" in f.message for f in r8_rules))

        # 2) Pre-sanitization holiday prompt snippet must trigger HIGH R8
        old_src = (
            "def _build_synthesis_prompt():\n"
            "    return (\n"
            "        'Map recurring calendar events/holidays (e.g. christmas->(12,25), '\n"
            "        'new year->(1,1), halloween->(10,31), valentine->(2,14)) and Sudoku 9x9 grids.'\n"
            "    )\n"
        )
        src_findings = leak_scan.scan_source(old_src, "old_toolforge.py", "SUT", self.idx)
        high_r8 = [f for f in src_findings if f.rule == "R8_BENCH_NGRAM_IN_PROMPT" and f.severity == "HIGH"]
        self.assertTrue(len(high_r8) >= 1)

    def test_sanitized_architectures_have_zero_critical_and_zero_high(self) -> None:
        for tag in (
            "topo_adk_uspace_toolforge_hybrid",
            "topo_adk_uspace_toolforge_hybrid_v2",
            "topo_uspace_toolforge_hybrid",
            "topo_uspace_combinatorial_hybrid",
        ):
            rc = leak_scan.main(["--arch", tag, "--fail-on", "HIGH", "--min-severity", "HIGH"])
            self.assertEqual(rc, 0, f"Architecture {tag} failed leak_scan at HIGH threshold")


if __name__ == "__main__":
    unittest.main()
