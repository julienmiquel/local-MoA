"""leak_scan extensions (review 2026-10-24 §5 point 4): rule R8 (benchmark entities in prompt-building code and
tool registries), ToolForge registry scanning (incl. quarantined tools and registries referenced by a config), static
transitive closure of local imports, `--arch` scope, and the snapshot regression (pre-sanitization ToolForge is
flagged, the sanitized one is not)."""
from __future__ import annotations

import contextlib
import io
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

SNAPSHOT_TAG = "audit-snapshot-2026-10-24"
FORGE_REGISTRY = ROOT / "output" / "tool_registry" / "2026-10-24_1506_forge_tools_registry.json"
TAGS = (
    "topo_uspace_toolforge_hybrid",
    "topo_adk_uspace_toolforge_hybrid",
    "topo_adk_uspace_toolforge_hybrid_v2",
    "topo_uspace_combinatorial_hybrid",
)
HOLIDAY_TOOL = {
    "registry_kind": "forge",
    "tools": [
        {
            "tool_id": "unit_holiday_tool",
            "description": "Maps Christmas, Halloween and New Year to calendar dates.",
            "python_code": (
                "HOLIDAYS = {'christmas': (12, 25), 'halloween': (10, 31), 'new year': (1, 1)}\n\n\n"
                "def can_handle(prompt, draft):\n    return bool(prompt)\n"
            ),
            "quarantined": True,
            "quarantine_reason": "unit test",
        }
    ],
}


def _git_show(rev_path: str) -> bytes:
    try:
        return subprocess.run(["git", "show", rev_path], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise unittest.SkipTest(f"git show {rev_path} unavailable: {exc}")


class R8RuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.idx = leak_scan.CorpusIndex(leak_scan.load_corpus(), leak_scan.load_fingerprints())

    def test_entities_are_benchmark_proper_nouns_not_common_words(self) -> None:
        terms = self.idx.benchmark_entity_terms("Count the days until Christmas, Halloween or New Year.")
        self.assertEqual(set(terms), {"christmas", "halloween", "new year"})
        self.assertIn("alpaca:461", terms["christmas"] & terms["halloween"])
        self.assertIn("alpaca:607", self.idx.benchmark_entity_terms("Solve the Sudoku grid.")["sudoku"])
        # capitalised somewhere in the benchmark but mostly lowercase → common words, not entities
        self.assertEqual(self.idx.benchmark_entity_terms("Check the clock, shift the agents, follow best practices."), {})
        # twins of a perturbed item count once (source item)
        for items in terms.values():
            self.assertFalse(any(i.startswith(("p2", "p3", "palpaca")) for i in items))

    def test_severity_tiers_and_item_ranking(self) -> None:
        self.assertIsNone(leak_scan.r8_severity({}))
        self.assertEqual(leak_scan.r8_severity({"sudoku": {"alpaca:606", "alpaca:607"}}), "LOW")
        self.assertEqual(leak_scan.r8_severity({"new year": {"alpaca:16"}}), "MEDIUM")
        self.assertEqual(leak_scan.r8_severity({"kepler": {"alpaca:1"}, "tableau": {"alpaca:529"}}), "MEDIUM")
        self.assertEqual(leak_scan.r8_severity({"christmas": {"alpaca:461"}, "halloween": {"alpaca:461"}}), "HIGH")
        self.assertEqual(leak_scan.r8_severity({"a": {"x:1"}, "b": {"x:2"}, "c": {"x:3"}}), "HIGH")
        ranked = leak_scan.r8_ranked_items({"christmas": {"alpaca:14", "alpaca:461"}, "halloween": {"alpaca:461"}})
        self.assertEqual(ranked[0], "alpaca:461")

    def test_r8_only_scans_prompt_building_units_and_honours_suppression(self) -> None:
        holidays = "['Christmas is on December 25', 'Halloween is on October 31', 'New Year is on January 1']"
        data_src = f"def compute_dates():\n    return {holidays}\n"
        self.assertEqual([f for f in leak_scan.scan_source(data_src, "data.py", "SUT", self.idx)
                          if f.rule.startswith("R8")], [])
        prompt_src = f"def build_synthesis_prompt():\n    return ' '.join({holidays})\n"
        r8 = [f for f in leak_scan.scan_source(prompt_src, "prompt.py", "SUT", self.idx) if f.rule.startswith("R8")]
        self.assertEqual(len(r8), 1)
        self.assertEqual(r8[0].severity, "HIGH")
        self.assertIn("build_synthesis_prompt", r8[0].message)
        self.assertIsNone(r8[0].suppressed)
        suppressed_src = (f"def build_synthesis_prompt():\n    # leak-scan: ok calendar names are generic here\n"
                          f"    return ' '.join({holidays})\n")
        r8s = [f for f in leak_scan.scan_source(suppressed_src, "prompt.py", "SUT", self.idx) if f.rule.startswith("R8")]
        self.assertTrue(r8s and all(f.suppressed for f in r8s))
        # evaluation code (benchmarks/, evaluators/) is out of R8 scope
        self.assertEqual([f for f in leak_scan.scan_source(prompt_src, "eval.py", "EVAL", self.idx)
                          if f.rule.startswith("R8")], [])


class RegistryScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.idx = leak_scan.CorpusIndex(leak_scan.load_corpus(), leak_scan.load_fingerprints())

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.registry = self.tmp / "unit_registry.json"
        self.registry.write_text(json.dumps(HOLIDAY_TOOL), encoding="utf-8")

    def test_registry_payload_detection(self) -> None:
        self.assertTrue(leak_scan.is_registry_payload(HOLIDAY_TOOL))
        self.assertTrue(leak_scan.is_registry_payload({"registry_kind": "forge", "tools": []}))
        self.assertFalse(leak_scan.is_registry_payload({"layers": {"tools": ["x"]}}))
        self.assertFalse(leak_scan.is_registry_payload({"tools": [{"name": "no code"}]}))

    def test_tool_code_and_text_fields_are_scanned_and_quarantine_is_reported(self) -> None:
        findings = leak_scan.scan_registry_file(self.registry, self.idx)
        r8 = {f.file.rsplit(".", 1)[-1]: f for f in findings if f.rule == "R8_BENCH_NGRAM_IN_PROMPT"}
        self.assertEqual(set(r8), {"python_code", "description"})
        for f in r8.values():
            self.assertEqual(f.severity, "HIGH")
            self.assertIn("QUARANTAINE", f.message)
            self.assertIn("alpaca:461", f.items)

    def test_config_referenced_registries_are_followed_by_run_scan(self) -> None:
        cfg = self.tmp / "unit_config.json"
        cfg.write_text(json.dumps({
            "architecture_tag": "unit",
            "system_prompt": "You are a careful assistant.",
            "tool_registry_path": str(self.registry),
            "nested": {"aux_registry": "output/tool_registry/does_not_exist_registry.json"},
        }), encoding="utf-8")
        paths = leak_scan.config_registry_paths(cfg)
        self.assertEqual(paths[0], self.registry.resolve())
        self.assertEqual(paths[1].name, "does_not_exist_registry.json")
        findings = leak_scan.run_scan([str(cfg)])
        self.assertTrue(any(f.rule == "R8_BENCH_NGRAM_IN_PROMPT" and f.severity == "HIGH" and "#tools[0]" in f.file
                            for f in findings))
        self.assertTrue(any(f.rule == "PARSE" and "introuvable" in f.message and "unit_config.json" in f.message
                            for f in findings))

    def test_cli_registry_flag_fails_on_high(self) -> None:
        out_json = self.tmp / "findings.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = leak_scan.main(["--registry", str(self.registry), "--min-severity", "HIGH", "--fail-on", "HIGH",
                                 "--json", str(out_json)])
        self.assertEqual(rc, 2)
        rows = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(rows and all(r["severity"] == "HIGH" for r in rows))
        self.assertTrue(any(r["rule"] == "R8_BENCH_NGRAM_IN_PROMPT" for r in rows))


class ImportClosureTests(unittest.TestCase):
    def test_closure_follows_absolute_relative_and_lazy_imports_in_the_snapshot_tree_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "local_llm_adk" / "architectures"
            pkg.mkdir(parents=True)
            (pkg.parent / "__init__.py").write_text("from local_llm_adk.architectures import b  # noqa\n", encoding="utf-8")
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "a.py").write_text(
                "from local_llm_adk.architectures import b\n"
                "from . import c as _c\n\n\n"
                "def lazy():\n"
                "    from .d import thing\n"
                "    import local_llm_adk.architectures.uspace_gate\n"
                "    return thing\n",
                encoding="utf-8",
            )
            (pkg / "b.py").write_text("import json\n", encoding="utf-8")
            (pkg / "c.py").write_text("X = 1\n", encoding="utf-8")
            (pkg / "d.py").write_text("thing = 2\n", encoding="utf-8")
            closure = leak_scan.local_import_closure([pkg / "a.py"])
            tmp_names = {p.name for p in closure if str(p).startswith(str(Path(tmp).resolve()))}
            self.assertEqual(tmp_names, {"a.py", "b.py", "c.py", "d.py"})
            repo_files = [p for p in closure if ROOT.resolve() in p.parents]
            self.assertIn("uspace_gate.py", {p.name for p in repo_files})  # absent from the snapshot → repository
            self.assertFalse(any(p.name == "__init__.py" for p in closure))
            with_inits = leak_scan.local_import_closure([pkg / "a.py"], include_package_inits=True)
            self.assertIn((pkg / "__init__.py").resolve(), with_inits)

    def test_arch_scope_covers_module_imports_config_and_forge_registry(self) -> None:
        for tag in TAGS:
            with contextlib.redirect_stderr(io.StringIO()):
                targets = leak_scan.arch_scan_targets(tag)
            self.assertIsNotNone(targets, tag)
            paths, registries = targets
            names = {Path(p).name for p in paths}
            self.assertIn(f"{tag}.json", names)
            self.assertIn("toolforge_registry.py", names)
            self.assertIn("uspace_gate.py", names)
            self.assertNotIn("__init__.py", names)
            self.assertEqual([Path(r) for r in registries], [FORGE_REGISTRY.resolve()])


class SnapshotRegressionTests(unittest.TestCase):
    """(a) the pre-sanitization ToolForge (git tag) is flagged by R8 ; (b) the sanitized code is not."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.idx = leak_scan.CorpusIndex(leak_scan.load_corpus(), leak_scan.load_fingerprints())

    def test_snapshot_synthesis_prompt_and_registry_are_flagged(self) -> None:
        src = _git_show(f"{SNAPSHOT_TAG}:local_llm_adk/architectures/toolforge_registry.py")
        reg = _git_show(f"{SNAPSHOT_TAG}:output/tool_registry/2026-10-21_1408_generalist_tools_registry.json")
        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp) / "local_llm_adk" / "architectures" / "toolforge_registry.py"
            mod.parent.mkdir(parents=True)
            mod.write_bytes(src)
            findings = leak_scan.scan_file(mod, self.idx)
            reg_path = Path(tmp) / "snapshot_registry.json"
            reg_path.write_bytes(reg)
            reg_findings = leak_scan.scan_registry_file(reg_path, self.idx)
        high = [f for f in findings if f.rule == "R8_BENCH_NGRAM_IN_PROMPT" and f.severity == "HIGH"]
        self.assertEqual(len(high), 1)
        self.assertIn("_build_tool_synthesis_prompt", high[0].message)
        for term in ("christmas", "halloween", "new year", "valentine", "sudoku"):
            self.assertIn(f"'{term}'", high[0].message)
        self.assertIn("alpaca:461", high[0].items)
        by_tool: dict = {}
        for f in reg_findings:
            if f.rule == "R8_BENCH_NGRAM_IN_PROMPT":
                tool = f.message.split(" : ")[0]
                if leak_scan.SEV_RANK[f.severity] > leak_scan.SEV_RANK.get(by_tool.get(tool, "INFO"), 0):
                    by_tool[tool] = f.severity
        self.assertEqual(by_tool.get("outil temporal_math_env_001"), "HIGH")
        self.assertEqual(by_tool.get("outil combinatorial_grid_constraint_solver"), "MEDIUM")

    def test_sanitized_toolforge_sources_have_no_r8_and_no_high(self) -> None:
        arch = ROOT / "local_llm_adk" / "architectures"
        for name in ("toolforge_registry.py", "uspace_toolforge_hybrid_moa.py", "uspace_combinatorial_hybrid_moa.py"):
            findings = [f for f in leak_scan.scan_file(arch / name, self.idx) if not f.suppressed]
            self.assertEqual([f.message for f in findings if f.rule.startswith("R8")], [], name)
            self.assertEqual([f.rule for f in findings if f.severity in ("HIGH", "CRITICAL")], [], name)
        forge = [f for f in leak_scan.scan_registry_file(FORGE_REGISTRY, self.idx) if f.severity != "INFO"]
        self.assertEqual(forge, [])


if __name__ == "__main__":
    unittest.main()
