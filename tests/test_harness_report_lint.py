"""Unit tests for report_lint.py and 1-page summary / JSON-backed tables in compare_runs.py (R8)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import report_lint  # type: ignore  # noqa: E402


class ReportLintTests(unittest.TestCase):
    def test_detects_superlatives_fr_and_en(self) -> None:
        txt = (
            "# Rapport\n\n"
            "Un gain drastique et spectaculaire sur l'architecture suprême.\n"
            "This is a revolutionary and flawless Tier-S result 🏆.\n"
        )
        hits = report_lint.lint_text(txt)
        labels = {h["label"] for h in hits}
        self.assertIn("drastique", labels)
        self.assertIn("spectaculaire", labels)
        self.assertIn("suprême", labels)
        self.assertIn("révolutionnaire", labels)
        self.assertIn("parfait", labels)
        self.assertIn("Tier S", labels)
        self.assertIn("emoji de palmarès", labels)

    def test_ignores_negated_and_quoted_and_code(self) -> None:
        txt = (
            "# Rapport\n\n"
            "Ce qui n'est pas prouvé : aucune amélioration n'est garantie.\n"
            "It is not proven and never guaranteed.\n"
            "L'étiquette « Tier S » ou \"record\" était utilisée auparavant.\n"
            "Inline `topo_supreme_moa` and [lien](file:///tmp/supreme.py).\n"
            "```python\n"
            "print('drastique spectaculaire parfait 🏆')\n"
            "```\n"
            "<!-- report-lint: off -->\n"
            "Citation verbatim : gain spectaculaire.\n"
            "<!-- report-lint: on -->\n"
        )
        hits = report_lint.lint_text(txt)
        self.assertEqual(hits, [])

    def test_cli_warn_vs_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.md"
            p.write_text("Un résultat spectaculaire.\n", encoding="utf-8")
            r_warn = subprocess.run(
                [sys.executable, str(SCRIPTS / "report_lint.py"), str(p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_warn.returncode, 0)
            self.assertIn("spectaculaire", r_warn.stdout)

            r_strict = subprocess.run(
                [sys.executable, str(SCRIPTS / "report_lint.py"), "--strict", str(p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_strict.returncode, 1)

            r_json = subprocess.run(
                [sys.executable, str(SCRIPTS / "report_lint.py"), "--json", str(p)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_json.returncode, 0)
            payload = json.loads(r_json.stdout)
            self.assertEqual(len(payload[str(p)]), 1)


if __name__ == "__main__":
    unittest.main()
