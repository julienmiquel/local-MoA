"""Tests de la discipline du journal de recherche (revue critique 2026-10-24, R5).

Journal TEMPORAIRE via MOA_RESEARCH_JOURNAL / --journal (jamais output/research/journal.jsonl).
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_harness_fixtures import H, J, aa_runs, make_run, run_cli  # noqa: E402

import research_journal as RJ  # noqa: E402

RJ_SCRIPT = J / "research_journal.py"
CMP_SCRIPT = H / "compare_runs.py"


def _compare_doc(decision="ADOPT", sigma_source="measured", n_cands=1, suite="dev92"):
    cands = [{"run_id": f"cand_{k}", "target": f"model:c{k}", "n": 92, "dq": 3.0, "ci_q": [1.0, 5.0], "dc": 2.5,
              "ci_c": [0.8, 4.2], "dl": -0.3, "p": 0.002, "p_holm": 0.004, "holm_significant": True,
              "decision": decision, "status": RJ.status_from_decision(decision), "sigma": 1.2,
              "sigma_source": sigma_source, "not_proven": []} for k in range(n_cands)]
    return {"schema": "compare_runs/v1", "suite": suite, "baseline": {"run_id": "base", "target": "model:b"},
            "noise_runs": ["base_bis"], "judge_signature": "gemini__x__t0__ref2", "objective": "category",
            "valid_only": False, "allow_judge_mismatch": False,
            "contamination": {"contaminated": False, "reason": None},
            "sigma": {"source": sigma_source, "transposed": False}, "candidates": cands, "runs": [],
            "not_proven_global": [], "report_path": "output/2026-10-24_1600_x.md"}


class JournalCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.journal = self.dir / "journal.jsonl"
        self.env = {"MOA_RESEARCH_JOURNAL": str(self.journal)}

    def tearDown(self):
        self.tmp.cleanup()

    def rj(self, *args):
        return run_cli(RJ_SCRIPT, *args, env_extra=self.env)

    def add(self, title="Hypothèse de test"):
        out = self.rj("add", "--title", title, "--component", "c", "--metric", "m", "--constraint", "k",
                      "--mechanism", "x", "--force")
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout.split()[1]

    def events(self):
        return [json.loads(line) for line in self.journal.read_text().splitlines() if line.strip()]

    def test_add_list_and_schema(self):
        hid = self.add()
        self.assertTrue(hid.startswith("H-"))
        self.assertIn(hid, self.rj("list").stdout)
        for ev in self.events():
            self.assertEqual(set(ev), {"type", "id", "ts", "data"})

    def test_decide_requires_compare_or_manual_reason(self):
        hid = self.add()
        out = self.rj("decide", hid, "--suite", "dev42", "--dq", "1", "--dc", "1", "--decision", "ADOPT")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("--from-compare", out.stderr)
        self.assertEqual(len(self.events()), 1)

    def test_manual_decision_is_flagged(self):
        hid = self.add()
        out = self.rj("decide", hid, "--manual-reason", "mesure externe documentée", "--suite", "dev42",
                      "--dq", "1.5", "--dc", "1.2", "--decision", "ADOPT")
        self.assertEqual(out.returncode, 0, out.stderr)
        d = self.events()[-1]["data"]
        self.assertTrue(d["manual"])
        self.assertEqual(d["manual_reason"], "mesure externe documentée")
        self.assertEqual(d["sigma_source"], "unmeasured")
        self.assertEqual(d["status"], "adopted")
        out = self.rj("decide", hid, "--manual-reason", "x", "--suite", "dev42", "--sigma", "1.0", "--decision", "REJECT")
        self.assertEqual(self.events()[-1]["data"]["sigma_source"], "imposed")

    def test_from_compare_adopt_requires_measured_sigma(self):
        hid = self.add()
        f = self.dir / "cmp_imposed.json"
        f.write_text(json.dumps(_compare_doc(sigma_source="imposed")))
        out = self.rj("decide", hid, "--from-compare", str(f))
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("ADOPT refusé", out.stderr)
        self.assertEqual(len(self.events()), 1)
        f2 = self.dir / "cmp_measured.json"
        f2.write_text(json.dumps(_compare_doc(sigma_source="measured")))
        out = self.rj("decide", hid, "--from-compare", str(f2))
        self.assertEqual(out.returncode, 0, out.stderr)
        d = self.events()[-1]["data"]
        self.assertEqual(d["source"], "compare_runs")
        self.assertFalse(d["manual"])
        self.assertEqual(d["sigma_source"], "measured")
        self.assertEqual((d["n"], d["ci_c"], d["p_holm"]), (92, [0.8, 4.2], 0.004))
        self.assertEqual(d["judge_signature"], "gemini__x__t0__ref2")
        self.assertEqual(d["candidate_run"], "cand_0")
        self.assertEqual(len(d["compare_sha256"]), 64)

    def test_from_compare_inconclusive_with_unmeasured_sigma_is_accepted(self):
        hid = self.add()
        f = self.dir / "cmp.json"
        f.write_text(json.dumps(_compare_doc(decision="INCONCLUSIVE (σ non mesuré)", sigma_source="unmeasured")))
        out = self.rj("decide", hid, "--from-compare", str(f))
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(self.events()[-1]["data"]["status"], "inconclusive")

    def test_from_compare_guards(self):
        hid = self.add()
        f = self.dir / "cmp.json"
        f.write_text(json.dumps(_compare_doc(n_cands=2)))
        out = self.rj("decide", hid, "--from-compare", str(f))
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("--candidate", out.stderr)
        out = self.rj("decide", hid, "--from-compare", str(f), "--candidate", "cand_1", "--decision", "REJECT")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("contredit", out.stderr)
        out = self.rj("decide", hid, "--from-compare", str(f), "--candidate", "cand_1")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(self.events()[-1]["data"]["candidate_run"], "cand_1")

    def test_benchmark_kind_stays_out_of_the_hypothesis_journal(self):
        hid = self.add()
        out = self.rj("add", "--kind", "benchmark", "--title", "Panorama dev42", "--report", "output/x.md")
        self.assertEqual(out.returncode, 0, out.stderr)
        bench = self.dir / "benchmarks.jsonl"
        recs = [json.loads(line) for line in bench.read_text().splitlines()]
        self.assertEqual(recs[0]["type"], "benchmark")
        self.assertEqual(set(recs[0]), {"type", "id", "ts", "data"})
        self.assertTrue(recs[0]["id"].startswith("B-"))
        self.assertEqual(len(self.events()), 1)
        listing = self.rj("list").stdout
        self.assertIn(hid, listing)
        self.assertNotIn("Panorama", listing)
        self.assertIn("Panorama dev42", self.rj("list-benchmarks").stdout)
        self.assertIn("Panorama dev42", self.rj("show", recs[0]["id"]).stdout)

    def test_hypothesis_requires_its_fields(self):
        out = self.rj("add", "--title", "incomplète")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("--component", out.stderr)

    def test_requalify_latest_record_wins(self):
        hid = self.add()
        self.rj("decide", hid, "--manual-reason", "historique", "--suite", "dev42", "--decision", "ADOPT")
        out = self.rj("requalify", hid, "--status", "rejected", "--reason", "ΔObjectif recalculé, IC contenant 0")
        self.assertEqual(out.returncode, 0, out.stderr)
        ev = self.events()[-1]
        self.assertEqual(ev["type"], "requalification")
        self.assertEqual(ev["data"]["previous_status"], "adopted")
        line = [x for x in self.rj("list").stdout.splitlines() if hid in x][0]
        self.assertIn("[rejected", line)
        self.assertIn("requalifiée", line)
        shown = json.loads(self.rj("show", hid).stdout)
        self.assertEqual(shown["effective_status"], "rejected")
        self.assertEqual(shown["last"]["kind"], "requalification")
        out = self.rj("requalify", hid, "--status", "adopted", "--reason", "sans preuve")
        self.assertNotEqual(out.returncode, 0)
        out = self.rj("requalify", hid, "--status", "benchmark", "--reason", "panorama, pas une intervention")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn(hid, self.rj("list").stdout)
        self.assertIn(hid, self.rj("list", "--all").stdout)
        self.assertIn(hid, self.rj("list-benchmarks").stdout)

    def test_requalify_evidence_must_exist(self):
        hid = self.add()
        out = self.rj("requalify", hid, "--status", "rejected", "--reason", "x", "--evidence", "output/absent_x.md")
        self.assertNotEqual(out.returncode, 0)
        ev = self.dir / "evidence.md"
        ev.write_text("# preuve\n")
        out = self.rj("requalify", hid, "--status", "adopted", "--reason", "confirmé", "--evidence", str(ev))
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_legacy_offschema_record_is_tolerated_and_flagged(self):
        hid = self.add()
        with open(self.journal, "a") as f:
            f.write(json.dumps({"ts": "2026-10-23T15:51:20+00:00", "event": "decision", "id": hid,
                                "verdict": "ADOPTED_ON_DEV", "summary": "hors schéma"}) + "\n")
            f.write("{tronqué\n")
        line = [x for x in self.rj("list").stdout.splitlines() if hid in x][0]
        self.assertIn("hors schéma", line)
        self.assertIn("[adopted", line)
        shown = json.loads(self.rj("show", hid).stdout)
        self.assertEqual(shown["offschema_lines"], [2])
        self.assertTrue(shown["decisions"][-1]["offschema"])
        st = json.loads(self.rj("stats", "--json").stdout)
        self.assertEqual(st["offschema_records"], 1)
        self.assertEqual(st["adopt_without_measured_sigma"], 1)

    def test_stats_counts_hypotheses_only(self):
        ids = [self.add(f"H{k}") for k in range(4)]
        self.rj("decide", ids[0], "--manual-reason", "r", "--suite", "dev42", "--decision", "ADOPT")
        self.rj("decide", ids[1], "--manual-reason", "r", "--suite", "dev42", "--decision", "REJECT")
        self.rj("decide", ids[2], "--manual-reason", "r", "--suite", "dev42", "--decision", "INCONCLUSIVE")
        self.rj("requalify", ids[3], "--status", "benchmark", "--reason", "panorama")
        self.rj("add", "--kind", "benchmark", "--title", "B")
        st = json.loads(self.rj("stats", "--json").stdout)
        self.assertEqual((st["hypotheses"], st["adopted"], st["rejected"], st["inconclusive"]), (3, 1, 1, 1))
        self.assertEqual(st["decisions_manual"], 3)
        self.assertEqual(st["benchmarks"], 2)
        self.assertIn("adopted 1", self.rj("stats").stdout)

    def test_global_journal_option(self):
        other = self.dir / "other.jsonl"
        out = run_cli(RJ_SCRIPT, "--journal", other, "add", "--title", "T", "--component", "c", "--metric", "m",
                      "--constraint", "k", "--mechanism", "x")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue(other.exists())
        self.assertFalse(self.journal.exists())


class CompareRunsDecideTests(unittest.TestCase):
    """compare_runs --decide : décision écrite avec ses champs calculés ; ADOPT seulement si σ mesuré."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.journal = self.dir / "journal.jsonl"
        self.ids, self.true_q, self.runs = aa_runs(self.dir, n=92, sd=10.0)
        self.better = make_run(self.dir, "cand", "dev92", self.ids, [min(100, q + 20) for q in self.true_q],
                               [7.0] * len(self.ids), target="model:cand")
        RJ.append({"type": "create", "id": "H-20991231-01", "ts": "2099-12-31T00:00:00",
                   "data": {"title": "test", "status": "proposed"}}, self.journal)

    def tearDown(self):
        self.tmp.cleanup()

    def cmp(self, *extra):
        return run_cli(CMP_SCRIPT, "--baseline", self.runs[0], "--candidate", self.better, "--no-integrity",
                       "--no-index", "--decide", "H-20991231-01", "--journal", self.journal, *extra)

    def last(self):
        return json.loads(self.journal.read_text().splitlines()[-1])

    def test_measured_sigma_adopt_is_journaled_with_fields(self):
        out = self.cmp("--noise", self.runs[1], "--noise", self.runs[2])
        self.assertEqual(out.returncode, 0, out.stderr)
        ev = self.last()
        self.assertEqual((ev["type"], ev["id"]), ("decision", "H-20991231-01"))
        d = ev["data"]
        self.assertEqual(d["source"], "compare_runs")
        self.assertEqual(d["sigma_source"], "measured")
        self.assertTrue(d["decision"].startswith("ADOPT (provisoire, dev)"))
        self.assertEqual(d["status"], "adopted")
        self.assertEqual(d["n"], 92)
        self.assertEqual(d["suite"], "dev92")
        self.assertEqual(len(d["ci_c"]), 2)
        self.assertIsNotNone(d["p"])
        self.assertEqual(d["p_holm"], d["p"])
        self.assertEqual(d["judge_signature"], "gemini__test__t0__ref2")
        self.assertFalse(d["contaminated"])
        self.assertEqual(d["candidate_run"], "cand")
        self.assertEqual(d["baseline_run"], "aa_0")
        self.assertEqual(sorted(d["noise_runs"]), ["aa_1", "aa_2"])
        self.assertTrue(d["not_proven"])

    def test_imposed_sigma_cannot_adopt(self):
        out = self.cmp("--sigma", "1.0")
        self.assertEqual(out.returncode, 0, out.stderr)
        d = self.last()["data"]
        self.assertEqual(d["decision"], "INCONCLUSIVE (σ imposé)")
        self.assertEqual((d["status"], d["sigma_source"]), ("inconclusive", "imposed"))

    def test_unmeasured_sigma_cannot_adopt(self):
        out = self.cmp()
        self.assertEqual(out.returncode, 0, out.stderr)
        d = self.last()["data"]
        self.assertEqual(d["decision"], "INCONCLUSIVE (σ non mesuré)")
        self.assertEqual(d["sigma_source"], "unmeasured")

    def test_unknown_hypothesis_is_refused_before_anything(self):
        before = self.journal.read_text()
        out = run_cli(CMP_SCRIPT, "--baseline", self.runs[0], "--candidate", self.better, "--no-integrity",
                      "--no-index", "--decide", "H-20000101-99", "--journal", self.journal)
        self.assertEqual(out.returncode, 1)
        self.assertIn("absente du journal", out.stderr)
        self.assertEqual(self.journal.read_text(), before)

    def test_decide_with_json_records_compare_file(self):
        jp = self.dir / "2026-10-24_1600_cmp.json"
        out = self.cmp("--noise", self.runs[1], "--json", jp)
        self.assertEqual(out.returncode, 0, out.stderr)
        d = self.last()["data"]
        self.assertEqual(len(d["compare_sha256"]), 64)
        self.assertTrue(str(d["from_compare"]).endswith("2026-10-24_1600_cmp.json"))
        # même décision relue par research_journal --from-compare
        rec = RJ.decision_from_compare(jp)
        self.assertEqual(rec["decision"], d["decision"])
        self.assertEqual(rec["sigma_source"], "measured")


if __name__ == "__main__":
    unittest.main()
