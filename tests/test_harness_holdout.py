"""Tests des holdouts contaminés, du holdout scellé v4 et de la politique d'accès (revue critique 2026-10-24, R2a).

Le chargeur v4 est testé sur des fichiers SYNTHÉTIQUES temporaires (jamais sur le vrai holdout scellé) ; la politique
d'accès est une fonction pure (aucune écriture dans output/research/holdout_access.jsonl).
"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_harness_fixtures  # noqa: E402,F401  (chemins du harnais)

import moa_lab as L  # noqa: E402
import compare_runs as C  # noqa: E402
import holdout_policy as HP  # noqa: E402
import provenance as P  # noqa: E402

CONTAMINATED = (L.HOLDOUT_V2_MAIN_SUITES + tuple(L.HOLDOUT_V2_SLICE_SUITES)
                + L.HOLDOUT_V3_MAIN_SUITES + tuple(L.HOLDOUT_V3_SLICE_SUITES))


class ContaminationTests(unittest.TestCase):
    def test_v2_v3_family_is_contaminated(self):
        self.assertIn("pholdout_v2_60", CONTAMINATED)
        self.assertIn("pholdout_v3_60", CONTAMINATED)
        for s in CONTAMINATED + ("pids2:work/slices/x.ids", "pids3:work/slices/y.ids"):
            st = L.contamination_status(s)
            self.assertTrue(st["contaminated"], s)
            self.assertEqual(st["category"], "holdout_reused")
            self.assertTrue(st["holdout"], s)
            self.assertIn("2026-10-21", st["reason"])

    def test_compare_runs_list(self):
        for s in CONTAMINATED + ("canonical8", "strat50", "strat100", "s408", "s808", "smoke5"):
            self.assertIn(s, C.CONTAMINATED_SUITES)
        self.assertEqual(L.contamination_status("strat50")["category"], "canonical")

    def test_clean_suites(self):
        for s in ("dev42", "dev92", "pdev_all", "holdout60", "pholdout_fresh"):
            self.assertFalse(L.contamination_status(s)["contaminated"], s)

    def test_v4_is_sealed_holdout(self):
        for s in L.HOLDOUT_V4_MAIN_SUITES:
            st = L.contamination_status(s)
            self.assertTrue(st["sealed"] and st["holdout"] and not st["contaminated"], s)
            self.assertTrue(L.is_perturbed_suite(s))          # juge sans référence (-noref)
        self.assertFalse(L.is_sealed_holdout("pholdout_v3_60"))

    def test_help_marks_contamination(self):
        self.assertTrue(L.SUITES_HELP["pholdout_v2_60"].startswith("⚠ CONTAMINÉ"))
        self.assertTrue(L.SUITES_HELP["pholdout_v3_numeric"].startswith("⚠ CONTAMINÉ"))
        self.assertIn("pholdout_v4_60", L.SUITES_HELP)

    def test_partition_of_p4_prefix(self):
        for i in range(30):
            self.assertEqual(L.partition_of(f"p4alpaca:{i}"), L.partition_of(f"alpaca:{i}"))


class SealedV4LoaderTests(unittest.TestCase):
    """pholdout_v4_* : fichier synthétique + sceau temporaires (constantes du module redirigées)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data_f = root / "alpaca_perturbed_v4_holdout.json"
        self.seal_f = root / "holdout_v4_seal.json"
        self._saved = (L.PERTURBED_V4_FILE, L.HOLDOUT_V4_SEAL_FILE)
        L.PERTURBED_V4_FILE, L.HOLDOUT_V4_SEAL_FILE = self.data_f, self.seal_f
        alpaca = [x for x in L._alpaca_items() if x["dataset"] != "long_form_bench"]
        self.base_ids = [x["id"] for x in alpaca if L.partition_of(x["id"]) == "holdout"][:80]
        self.items = {b: {"orig_id": b, "instruction": f"synthetic variant of {b}", "kind": "test_v4",
                          "target_slice": "STANDARD"} for b in self.base_ids}
        self._write(self.items, self.base_ids)

    def tearDown(self):
        L.PERTURBED_V4_FILE, L.HOLDOUT_V4_SEAL_FILE = self._saved
        self.tmp.cleanup()

    def _write(self, items, base_ids, seal_extra=None):
        raw = json.dumps({"items": items, "meta": {"version": "v4-test"}}).encode()
        self.data_f.write_bytes(raw)
        seal = {"version": "v4", "sha256": hashlib.sha256(raw).hexdigest(), "base_ids": base_ids}
        seal.update(seal_extra or {})
        self.seal_f.write_text(json.dumps(seal))

    def test_missing_seal_is_refused_clearly(self):
        self.seal_f.unlink()
        with self.assertRaisesRegex(ValueError, "sceau absent"):
            L.load_suite("pholdout_v4_60")

    def test_missing_data_is_refused_clearly(self):
        self.data_f.unlink()
        with self.assertRaisesRegex(ValueError, "fichier de variantes absent"):
            L.load_suite("pholdout_v4_all")

    def test_modified_file_breaks_the_seal(self):
        raw = self.data_f.read_bytes().replace(b"synthetic", b"Synthetic", 1)
        self.data_f.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "empreinte"):
            L.load_suite("pholdout_v4_60")

    def test_invalid_base_ids(self):
        self._write(self.items, self.base_ids, {"base_ids": None})
        with self.assertRaisesRegex(ValueError, "base_ids"):
            L.load_suite("pholdout_v4_all")

    def test_base_without_variant(self):
        items = dict(self.items)
        items.pop(self.base_ids[0])
        self._write(items, self.base_ids)
        with self.assertRaisesRegex(ValueError, "sans variante"):
            L.load_suite("pholdout_v4_all")

    def test_load_all_and_60(self):
        all_items = L.load_suite("pholdout_v4_all")
        self.assertEqual(len(all_items), 80)
        self.assertTrue(all(it["id"].startswith("p4alpaca:") for it in all_items))
        self.assertTrue(all(it["reference"] is None and it["expected_keywords"] == [] for it in all_items))
        self.assertEqual({it["orig_id"] for it in all_items}, set(self.base_ids))
        self.assertTrue(all(it["category"].endswith("_PERTURBED_V4") for it in all_items))
        s60 = L.load_suite("pholdout_v4_60")
        self.assertEqual(len(s60), 60)
        self.assertEqual([it["id"] for it in s60], [it["id"] for it in L.load_suite("pholdout_v4_60")])
        self.assertTrue({it["orig_id"] for it in s60} <= set(self.base_ids))
        alpaca_by_id = {x["id"]: x for x in L._alpaca_items()}
        expected = L._stratified([alpaca_by_id[b] for b in self.base_ids], 60, 42 + L.HOLDOUT_V4_SEED_OFFSET)
        self.assertEqual([it["orig_id"] for it in s60], [x["id"] for x in expected])
        self.assertTrue(all(L.partition_of(it["id"]) == "holdout" for it in s60))


PROV_CLEAN = {"git_dirty": False, "git_sha": "a" * 40, "git_sha_short": "aaaaaaa", "diff_sha256": P.EMPTY_SHA256,
              "n_dirty_files": 0}
PROV_DIRTY = {**PROV_CLEAN, "git_dirty": True, "diff_sha256": "d" * 64, "n_dirty_files": 3}
TK = HP.target_key("model:x", {}, 1600, 0.2)


def _call(suite, **kw):
    args = {"hypothesis": "H-20261024-09", "confirm_holdout": True, "diagnostic_contaminated": False,
            "allow_dirty": False, "prov": PROV_CLEAN, "target_name": "model:x", "target_key": TK, "arch_kwargs": {},
            "run_id": "run_a", "access_records": [], "hypothesis_exists": True}
    args.update(kw)
    return HP.evaluate_access(suite, **args)


class AccessPolicyTests(unittest.TestCase):
    def test_open_suite(self):
        d = _call("dev42", hypothesis="", confirm_holdout=False)
        self.assertTrue(d["allowed"])
        self.assertIsNone(d["record"])

    def test_contaminated_confirmation_refused(self):
        d = _call("pholdout_v2_60")
        self.assertFalse(d["allowed"])
        self.assertIn("--confirm-holdout refusé", d["errors"][0])

    def test_contaminated_requires_diagnostic_flag(self):
        d = _call("pholdout_v3_60", confirm_holdout=False)
        self.assertFalse(d["allowed"])
        self.assertIn("--diagnostic-contaminated", d["errors"][0])

    def test_contaminated_diagnostic_is_logged(self):
        d = _call("pholdout_v3_60", confirm_holdout=False, diagnostic_contaminated=True, hypothesis="",
                  prov=PROV_DIRTY, allow_dirty=True)
        self.assertTrue(d["allowed"])
        self.assertEqual(d["mode"], "diagnostic")
        self.assertTrue(d["record"]["diagnostic"])
        self.assertFalse(d["record"]["sealed"])

    def test_sealed_requires_hypothesis_and_confirmation(self):
        self.assertFalse(_call("pholdout_v4_60", hypothesis="")["allowed"])
        self.assertFalse(_call("pholdout_v4_60", confirm_holdout=False)["allowed"])

    def test_sealed_requires_journal_hypothesis(self):
        for exists in (False, None):
            d = _call("pholdout_v4_60", hypothesis_exists=exists)
            self.assertFalse(d["allowed"])
            self.assertIn("absente du journal", " ".join(d["errors"]))

    def test_sealed_requires_clean_tree(self):
        d = _call("pholdout_v4_all", prov=PROV_DIRTY)
        self.assertFalse(d["allowed"])
        self.assertIn("arbre de travail sale", " ".join(d["errors"]))
        d = _call("pholdout_v4_all", allow_dirty=True)
        self.assertFalse(d["allowed"])
        self.assertIn("--allow-dirty interdit", " ".join(d["errors"]))
        d = _call("pholdout_v4_all", prov={**PROV_CLEAN, "git_dirty": None})
        self.assertFalse(d["allowed"])

    def test_sealed_one_run_per_hypothesis_suite_target(self):
        prev = [{"hypothesis": "H-20261024-09", "suite": "pholdout_v4_60", "target": "model:x", "target_key": TK,
                 "run_id": "run_a", "ts": "2026-10-25T10:00:00"}]
        d = _call("pholdout_v4_60", run_id="run_b", access_records=prev)
        self.assertFalse(d["allowed"])
        self.assertIn("un seul run", d["errors"][0])
        d = _call("pholdout_v4_60", run_id="run_a", access_records=prev)              # reprise du même run
        self.assertTrue(d["allowed"])
        self.assertTrue(d["record"]["resume"])
        other_tk = HP.target_key("model:x", {}, 780, 0.2)                               # autre réglage = autre cible
        self.assertTrue(_call("pholdout_v4_60", run_id="run_c", target_key=other_tk, access_records=prev)["allowed"])
        self.assertTrue(_call("pholdout_v4_all", run_id="run_d", access_records=prev)["allowed"])
        self.assertTrue(_call("pholdout_v4_60", run_id="run_e", hypothesis="H-20261024-10",
                              access_records=prev)["allowed"])
        diag = [{**prev[0], "diagnostic": True}]
        self.assertTrue(_call("pholdout_v4_60", run_id="run_b", access_records=diag)["allowed"])

    def test_sealed_record_carries_provenance(self):
        d = _call("pholdout_v4_60")
        self.assertTrue(d["allowed"])
        rec = d["record"]
        self.assertEqual(rec["git_sha"], "a" * 40)
        self.assertEqual(rec["git"], "aaaaaaa")
        self.assertEqual(rec["diff_sha256"], P.EMPTY_SHA256)
        self.assertTrue(rec["sealed"])
        self.assertEqual(rec["run_id"], "run_a")
        self.assertEqual(rec["target_key"], TK)

    def test_legacy_holdout_policy_unchanged(self):
        self.assertFalse(_call("holdout60", hypothesis="")["allowed"])
        prev = [{"hypothesis": "H-20261024-09", "suite": "holdout60"}]
        d = _call("holdout60", access_records=prev, prov=PROV_DIRTY)
        self.assertTrue(d["allowed"])
        self.assertEqual(d["mode"], "holdout")
        self.assertTrue(any("déjà consulté" in w for w in d["warnings"]))

    def test_target_key_includes_settings(self):
        self.assertNotEqual(HP.target_key("model:x", {}, 1600, 0.2), HP.target_key("model:x", {}, 780, 0.2))
        self.assertNotEqual(HP.target_key("arch:t", {"variant": 1}), HP.target_key("arch:t", {}))
        self.assertEqual(HP.target_key("arch:t", {"b": 1, "a": 2}), HP.target_key("arch:t", {"a": 2, "b": 1}))


if __name__ == "__main__":
    unittest.main()
