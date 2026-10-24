"""Unit tests for engine_ab.py (R7a): flag parity table, ABBA schedule, dry-run, and report generation."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import engine_ab  # type: ignore  # noqa: E402


class EngineABTests(unittest.TestCase):
    def test_abba_schedule_balances_order(self) -> None:
        sched = engine_ab.abba_schedule(4, [0.0], ["cpp", "rust"])
        self.assertEqual(len(sched), 8)
        orders = [(c["rep"], c["engine"]) for c in sched]
        self.assertEqual(
            orders,
            [
                (0, "cpp"),
                (0, "rust"),
                (1, "rust"),
                (1, "cpp"),
                (2, "cpp"),
                (2, "rust"),
                (3, "rust"),
                (3, "cpp"),
            ],
        )

    def test_parity_rows_and_commands_from_single_config(self) -> None:
        cfg = engine_ab.make_config({"port": 8099, "ctx_size": 8192})
        mctx = {"model_id": "gemma4:26b-a4b", "gguf_path": "/tmp/fake.gguf"}
        rows = engine_ab.parity_rows(cfg, 0.0, mctx)
        self.assertTrue(len(rows) >= 10)
        cpp_cmd = engine_ab.build_command("cpp", rows, "/bin/llama-server")
        rust_cmd = engine_ab.build_command("rust", rows, "/bin/llama-server-rs")
        self.assertEqual(cpp_cmd[0], "/bin/llama-server")
        self.assertEqual(rust_cmd[0], "/bin/llama-server-rs")
        self.assertIn("--port", cpp_cmd)
        self.assertIn("8099", cpp_cmd)
        self.assertIn("--port", rust_cmd)
        self.assertIn("8099", rust_cmd)

    def test_dry_run_cli_succeeds_without_starting_servers(self) -> None:
        r = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "engine_ab.py"),
                "--model",
                "gemma4:26b-a4b",
                "--suite",
                "dev42",
                "--limit",
                "3",
                "--reps",
                "2",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr + "\n" + r.stdout)
        self.assertIn("ABBA", r.stdout)


if __name__ == "__main__":
    unittest.main()
