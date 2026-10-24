"""Tests de provenance.py et de la garde de provenance de moa_bench (revue critique 2026-10-24, R1b).

Dépôt git TEMPORAIRE (jamais le dépôt du projet), faux binaires pour la sonde `--version`.
Lancer : .venv/bin/python -m unittest discover -s tests -p 'test_harness_*.py'
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_harness_fixtures import git, init_repo  # noqa: E402

import provenance as P  # noqa: E402
import moa_bench as MB  # noqa: E402


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o755)
    return path


class GitStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = init_repo(Path(self.tmp.name) / "repo")

    def tearDown(self):
        self.tmp.cleanup()

    def prov(self):
        return P.collect_provenance(self.repo, env={}, probe_version=False, include_processes=False,
                                    binary_path=str(self.repo / "no-such-binary"))

    def test_clean_tree(self):
        p = self.prov()
        self.assertIs(p["git_dirty"], False)
        self.assertEqual(p["diff_sha256"], P.EMPTY_SHA256)
        self.assertEqual(len(p["git_sha"]), 40)
        self.assertEqual(p["git_sha_short"], p["git_sha"][:7])
        self.assertIsNotNone(p["branch"])
        self.assertEqual(p["dirty_files"], [])

    def test_tracked_modification_is_dirty(self):
        (self.repo / "src" / "a.py").write_text("x = 2\n")
        p = self.prov()
        self.assertTrue(p["git_dirty"])
        self.assertIn("M src/a.py", p["dirty_files"])
        self.assertNotEqual(p["diff_sha256"], P.EMPTY_SHA256)

    def test_untracked_file_changes_hash(self):
        (self.repo / "src" / "a.py").write_text("x = 2\n")
        h1 = self.prov()["diff_sha256"]
        (self.repo / "src" / "new_arch.py").write_text("y = 1\n")
        p2 = self.prov()
        self.assertNotEqual(p2["diff_sha256"], h1)
        entry = [u for u in p2["untracked_files"] if u["path"] == "src/new_arch.py"][0]
        self.assertEqual(entry["sha256"], hashlib.sha256(b"y = 1\n").hexdigest())
        (self.repo / "src" / "new_arch.py").write_text("y = 2\n")     # même chemin, contenu différent
        self.assertNotEqual(self.prov()["diff_sha256"], p2["diff_sha256"])

    def test_ignored_files_do_not_count(self):
        (self.repo / "ignored").mkdir()
        (self.repo / "ignored" / "big.bin").write_bytes(b"\0" * 10)
        self.assertIs(self.prov()["git_dirty"], False)

    def test_neutral_paths_are_ignored(self):
        (self.repo / "output" / "research" / "holdout_access.jsonl").write_text("{}\n{\"a\": 1}\n")
        (self.repo / "output" / "2026-10-24_1500_new.md").write_text("# rapport\n")
        (self.repo / "output" / "2026-10-24_1500_new.json").write_text("{}\n")
        (self.repo / "output" / "judge_cache").mkdir()
        (self.repo / "output" / "judge_cache" / "sig.jsonl").write_text("{}\n")
        (self.repo / "output" / "moa_runs" / "r").mkdir(parents=True)
        (self.repo / "output" / "moa_runs" / "r" / "meta.json").write_text("{}\n")
        p = self.prov()
        self.assertIs(p["git_dirty"], False, p["dirty_files"])
        self.assertEqual(p["diff_sha256"], P.EMPTY_SHA256)
        self.assertGreaterEqual(p["neutral_changes"], 4)

    def test_registry_and_seal_are_not_neutral(self):
        (self.repo / "output" / "tool_registry").mkdir()
        (self.repo / "output" / "tool_registry" / "reg.json").write_text("{}\n")
        self.assertTrue(self.prov()["git_dirty"])
        shutil.rmtree(self.repo / "output" / "tool_registry")
        (self.repo / "output" / "research" / "holdout_v4_seal.json").write_text("{}\n")
        self.assertTrue(self.prov()["git_dirty"])

    def test_tags(self):
        git(self.repo, "tag", "snap-1")
        p = self.prov()
        self.assertEqual(p["nearest_tag"], "snap-1")
        self.assertEqual(p["tags_at_head"], ["snap-1"])

    def test_not_a_git_repo(self):
        plain = Path(self.tmp.name) / "plain"
        plain.mkdir()
        p = P.collect_provenance(plain, env={}, probe_version=False, include_processes=False,
                                 binary_path=str(plain / "nobin"))
        self.assertIsNone(p["git_dirty"])
        self.assertTrue(p["git_error"])

    def test_dirty_artifacts_apply_on_a_clean_clone(self):
        (self.repo / "src" / "a.py").write_text("x = 3\n")
        (self.repo / "src" / "new.py").write_text("print('new')\n")
        (self.repo / "src" / "blob.bin").write_bytes(b"\x00\x01binary\xff")
        run_dir = Path(self.tmp.name) / "run"
        art = P.write_dirty_artifacts(run_dir, self.repo)
        patch = run_dir / "code_diff.patch"
        listing = run_dir / "untracked_files.txt"
        self.assertEqual(art["code_diff_patch"]["sha256"], hashlib.sha256(patch.read_bytes()).hexdigest())
        self.assertEqual(art["untracked_files_txt"]["sha256"], hashlib.sha256(listing.read_bytes()).hexdigest())
        self.assertEqual(art["untracked_files_txt"]["n"], 2)
        self.assertIn("src/new.py", listing.read_text())
        clone = Path(self.tmp.name) / "clone"
        subprocess.run(["git", "clone", "-q", str(self.repo), str(clone)], check=True, capture_output=True)
        subprocess.run(["git", "apply", "--check", str(patch)], cwd=clone, check=True, capture_output=True)
        subprocess.run(["git", "apply", str(patch)], cwd=clone, check=True, capture_output=True)
        self.assertEqual((clone / "src" / "a.py").read_text(), "x = 3\n")
        self.assertEqual((clone / "src" / "new.py").read_text(), "print('new')\n")
        self.assertEqual((clone / "src" / "blob.bin").read_bytes(), b"\x00\x01binary\xff")

    def test_dirty_artifacts_rotation_keeps_previous(self):
        run_dir = Path(self.tmp.name) / "run"
        (self.repo / "src" / "a.py").write_text("x = 4\n")
        first = P.write_dirty_artifacts(run_dir, self.repo)["code_diff_patch"]["sha256"]
        P.write_dirty_artifacts(run_dir, self.repo)                       # contenu identique : pas de rotation
        self.assertEqual(len(list(run_dir.glob("code_diff__*.patch"))), 0)
        (self.repo / "src" / "a.py").write_text("x = 5\n")
        P.write_dirty_artifacts(run_dir, self.repo)
        self.assertTrue((run_dir / f"code_diff__{first[:12]}.patch").exists())

    def test_provenance_changes(self):
        p1 = self.prov()
        self.assertEqual(P.provenance_changes(p1, self.prov()), [])
        self.assertTrue(P.provenance_changes(None, p1))                  # méta héritée sans provenance
        (self.repo / "src" / "a.py").write_text("x = 9\n")
        changes = P.provenance_changes(p1, self.prov())
        self.assertEqual(len(changes), 1)
        self.assertTrue(changes[0].startswith("diff_sha256"))


class EngineInfoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_version_probe_with_fake_cpp_binary(self):
        b = _script(self.root / "llama-server", 'echo "version: 4242 (deadbee)" >&2\necho "built with test" >&2')
        e = P.engine_info({"LLAMA_SERVER_ENGINE": "cpp"}, self.root, binary_path=str(b))
        self.assertEqual(e["name"], "cpp")
        self.assertEqual(e["version_probe"], "ok")
        self.assertIn("version: 4242 (deadbee)", e["version"])
        self.assertEqual(e["sha256"], hashlib.sha256(b.read_bytes()).hexdigest())

    def test_version_probe_timeout_is_tolerated(self):
        b = _script(self.root / "slow-server", "exec sleep 30")
        e = P.engine_info({}, self.root, binary_path=str(b), version_timeout=1.0)
        self.assertTrue(e["version_probe"].startswith("timeout"), e["version_probe"])
        self.assertIsNone(e["version"])

    def test_version_probe_failure_is_tolerated(self):
        b = _script(self.root / "bad-server", "exit 3")
        e = P.engine_info({}, self.root, binary_path=str(b))
        self.assertEqual(e["version_probe"], "exit 3")

    def test_rust_binary_is_never_executed(self):
        marker = self.root / "EXECUTED"
        b = _script(self.root / "llama-server-rs", f'touch "{marker}"')
        (self.root / "rust_llama_server").mkdir()
        (self.root / "rust_llama_server" / "Cargo.toml").write_text('[package]\nname = "x"\nversion = "1.4.2"\n')
        e = P.engine_info({"LLAMA_SERVER_ENGINE": "rust"}, self.root, binary_path=str(b))
        self.assertEqual(e["name"], "rust")
        self.assertTrue(e["version_probe"].startswith("skipped"))
        self.assertEqual(e["crate_version"], "1.4.2")
        self.assertFalse(marker.exists())

    def test_missing_binary(self):
        e = P.engine_info({}, self.root, binary_path=str(self.root / "absent"))
        self.assertFalse(e["exists"])
        self.assertEqual(e["version_probe"], "binary missing")

    def test_probe_can_be_disabled(self):
        b = _script(self.root / "llama-server", 'echo "version: 1"')
        e = P.engine_info({"MOA_PROVENANCE_NO_VERSION": "1"}, self.root, binary_path=str(b))
        self.assertEqual(e["version_probe"], "disabled")

    def test_env_capture_and_masking(self):
        p = P.collect_provenance(self.root, env={"LLAMA_PARALLEL": "4", "MOA_API_KEY": "secret",
                                                 "LLAMA_SPEC_TYPE": "ngram-mod", "HOME": "/x"},
                                 probe_version=False, include_processes=False, binary_path=str(self.root / "nb"))
        env = p["env"]
        self.assertEqual(env["LLAMA_PARALLEL"], "4")
        self.assertEqual(env["LLAMA_SPEC_TYPE"], "ngram-mod")
        self.assertEqual(env["MOA_API_KEY"], "***")
        self.assertIn("LLAMA_MODELS_MAX", env)
        self.assertIsNone(env["LLAMA_MODELS_MAX"])
        self.assertNotIn("HOME", env)
        self.assertIn("moa_bench.py", p["harness_scripts"])
        self.assertIn("provenance.py", p["harness_scripts"])
        self.assertFalse(p["preset"]["exists"])

    def test_preset_hash_from_env(self):
        ini = self.root / "preset.ini"
        ini.write_text("[x]\n")
        info = P.preset_info({"LLAMA_MODELS_PRESET": str(ini)}, self.root)
        self.assertEqual(info["sha256"], hashlib.sha256(b"[x]\n").hexdigest())
        self.assertEqual(info["source"], "LLAMA_MODELS_PRESET")


def _ns(**kw):
    return argparse.Namespace(**{"allow_dirty": False, "allow_code_change": False, **kw})


CLEAN = {"git_dirty": False, "git_sha": "a" * 40, "diff_sha256": P.EMPTY_SHA256, "dirty_files": [], "n_dirty_files": 0,
         "engine": {"name": "cpp", "sha256": "e1"}, "env": {"LLAMA_PARALLEL": "1"}, "preset": {"sha256": "p"}}
DIRTY = {**CLEAN, "git_dirty": True, "diff_sha256": "d" * 64, "dirty_files": ["M src/a.py"], "n_dirty_files": 1}


class RunProvenanceGateTests(unittest.TestCase):
    """moa_bench.provenance_gate : refus d'un arbre sale, reprise refusée si le code a changé."""

    def test_dirty_tree_refused_without_flag(self):
        err, _, _ = MB.provenance_gate(_ns(), "r", {}, DIRTY, dry_run=False)
        self.assertTrue(err and err.startswith("✗") and "--allow-dirty" in err)

    def test_dirty_tree_allowed_with_flag(self):
        err, _, hist = MB.provenance_gate(_ns(allow_dirty=True), "r", {}, DIRTY, dry_run=False)
        self.assertIsNone(err)
        self.assertIsNone(hist)

    def test_dirty_tree_dry_run_only_warns(self):
        err, warnings, _ = MB.provenance_gate(_ns(), "r", {}, DIRTY, dry_run=True)
        self.assertIsNone(err)
        self.assertTrue(any("REFUSÉ" in w for w in warnings))

    def test_resume_with_code_change_refused_then_traced(self):
        prev = {"provenance": CLEAN, "git_sha": "aaaaaaa"}
        changed = {**CLEAN, "git_sha": "b" * 40}
        err, _, _ = MB.provenance_gate(_ns(), "r", prev, changed, dry_run=False)
        self.assertTrue(err and "--allow-code-change" in err)
        err, _, hist = MB.provenance_gate(_ns(allow_code_change=True), "r", prev, changed, dry_run=False)
        self.assertIsNone(err)
        self.assertEqual(hist["kind"], "code_change")
        self.assertEqual(hist["previous"]["git_sha"], "a" * 40)
        self.assertEqual(hist["current"]["git_sha"], "b" * 40)

    def test_resume_of_legacy_run_requires_flag(self):
        err, _, _ = MB.provenance_gate(_ns(), "r", {"git_sha": "3c5c6cd"}, CLEAN, dry_run=False)
        self.assertTrue(err and "provenance absente" in err)

    def test_resume_same_code_with_env_change_is_traced(self):
        prev = {"provenance": CLEAN}
        err, warnings, hist = MB.provenance_gate(_ns(), "r", prev, {**CLEAN, "env": {"LLAMA_PARALLEL": "4"}},
                                                 dry_run=False)
        self.assertIsNone(err)
        self.assertEqual(hist["kind"], "environment_change")
        self.assertTrue(any("LLAMA_PARALLEL" in w for w in warnings))

    def test_resume_identical_provenance_is_silent(self):
        err, warnings, hist = MB.provenance_gate(_ns(), "r", {"provenance": CLEAN}, dict(CLEAN), dry_run=False)
        self.assertIsNone(err)
        self.assertIsNone(hist)
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
