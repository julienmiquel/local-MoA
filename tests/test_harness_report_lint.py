"""Unit tests for report_lint.py and 1-page summary / JSON-backed tables in compare_runs.py (R8).

Revue critique du 2026-10-24 (§3.8 / §5.8) : pas de superlatifs, tables identiques à leur JSON, « Ce qui n'est pas
prouvé » généré automatiquement, décisions bornées (σ mesuré, suite contaminée, partition dev).
Aucun vrai modèle ni vrai juge : faux runs écrits dans des dossiers temporaires (test_harness_fixtures).
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import report_lint  # type: ignore  # noqa: E402
import compare_runs as C  # type: ignore  # noqa: E402
from test_harness_fixtures import SIG, aa_runs, make_run, run_cli  # noqa: E402

CMP_SCRIPT = SCRIPTS / "compare_runs.py"
DATE_LINE = re.compile(r"^\*\*Date\*\*: \d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
DATED_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}_")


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

    def test_line_numbers_context_and_format(self) -> None:
        txt = "# T\n\nligne neutre\nUn record absolu.\n"
        hits = report_lint.lint_text(txt)
        self.assertEqual([(h["line"], h["label"], h["match"]) for h in hits], [(4, "record", "record")])
        self.assertEqual(hits[0]["context"], "Un record absolu.")
        out = report_lint.format_hits(hits, "r.md")
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("r.md:4: [record]"), out[0])
        self.assertTrue(report_lint.format_hits(hits)[0].startswith("l.4: "))

    def test_multiline_html_comment_and_tilde_fence_are_skipped(self) -> None:
        txt = (
            "avant <!-- début\n"
            "gain spectaculaire caché\n"
            "fin --> \n"
            "~~~\n"
            "drastique\n"
            "~~~\n"
            "après : drastique\n"
        )
        hits = report_lint.lint_text(txt)
        self.assertEqual([(h["line"], h["label"]) for h in hits], [(7, "drastique")])

    def test_negation_only_neutralizes_claims_of_proof(self) -> None:
        # « non garanti » / « pas prouvé » sont des réserves (ignorées) ; un superlatif nié reste signalé.
        self.assertEqual(report_lint.lint_text("Gain non garanti, pas prouvé, not proven.\n"), [])
        labels = [h["label"] for h in report_lint.lint_text("Le gain garantit la qualité. Ce n'est pas spectaculaire.\n")]
        self.assertCountEqual(labels, ["spectaculaire", "garantit"])


def _p(dc=5.0, lo=1.0, hi=9.0, dq=3.0, n=92, fail_base=0.0, fail_cand=0.0):
    return {"n": n, "dc": dc, "ci_c": (lo, hi), "dq": dq, "fail_base": fail_base, "fail_cand": fail_cand}


class DecideRulesTests(unittest.TestCase):
    """compare_runs.decide : ADOPT seulement avec σ mesuré, hors suite contaminée ; dev → ADOPT provisoire."""

    PROVISIONAL = "ADOPT (provisoire, dev) → confirmer sur holdout*"

    def test_measured_sigma_on_clean_holdout_adopts(self):
        for suite in ("pholdout_v4_60", "holdout60", "pholdout_fresh"):
            self.assertEqual(C.decide(_p(), 1.0, suite=suite, sigma_source="measured"), "ADOPT", suite)

    def test_unmeasured_or_imposed_sigma_never_adopts(self):
        self.assertEqual(C.decide(_p(), 1.0, suite="pholdout_v4_60", sigma_source="unmeasured"),
                         "INCONCLUSIVE (σ non mesuré)")
        self.assertEqual(C.decide(_p(), 1.0, suite="pholdout_v4_60", sigma_source="imposed"),
                         "INCONCLUSIVE (σ imposé)")

    def test_contaminated_suites_are_diagnostic_only(self):
        for suite in ("pholdout_v2_60", "pholdout_v3_60", "pids2:work/slices/x.ids", "canonical8", "s408", "s808"):
            self.assertEqual(C.decide(_p(), 1.0, suite=suite, sigma_source="measured"),
                             "INCONCLUSIVE (suite contaminée : diagnostic seulement)", suite)

    def test_dev_partition_is_provisional(self):
        for suite in ("dev42", "dev92", "pdev_all", "ids:work/slices/numeric_dev.ids"):
            self.assertEqual(C.decide(_p(), 1.0, suite=suite, sigma_source="measured"), self.PROVISIONAL, suite)

    def test_guard_order_holm_then_failures(self):
        self.assertEqual(C.decide(_p(), 1.0, holm_ok=False, suite="holdout60", sigma_source="measured"),
                         "INCONCLUSIVE (non significatif après correction de Holm)")
        self.assertEqual(C.decide(_p(fail_base=2.0, fail_cand=8.0), 1.0, suite="holdout60", sigma_source="measured"),
                         "INCONCLUSIVE (taux d'échec candidat > baseline + 5 pts)")
        # σ non mesuré prime sur tous les autres garde-fous
        self.assertEqual(C.decide(_p(), 1.0, holm_ok=False, suite="pholdout_v2_60", sigma_source="unmeasured"),
                         "INCONCLUSIVE (σ non mesuré)")

    def test_reject_inconclusive_and_quality_flag(self):
        self.assertEqual(C.decide(_p(dc=-0.5, lo=-2.0, hi=1.0), 1.0, sigma_source="measured"), "REJECT")
        self.assertEqual(C.decide(_p(dc=0.8, lo=-0.5, hi=2.0), 1.0, sigma_source="measured"),
                         "INCONCLUSIVE → agrandir la suite")
        self.assertEqual(C.decide(_p(n=4), 1.0, sigma_source="measured"), "INCONCLUSIVE (trop peu de paires valides)")
        self.assertTrue(C.decide(_p(dq=-3.0), 1.0, suite="holdout60", sigma_source="measured")
                        .endswith("⚠ régression de qualité"))

    def test_legacy_callers_without_sigma_source(self):
        # Appelant historique (sigma_source=None) : pas de règle σ ; garde-fous de suite toujours appliqués.
        self.assertEqual(C.decide(_p(), 1.0, suite="holdout60"), "ADOPT")
        self.assertEqual(C.decide(_p(), 1.0, suite="dev92"), self.PROVISIONAL)
        self.assertEqual(C.decide(_p(), 1.0, suite="s808"), "INCONCLUSIVE (suite contaminée : diagnostic seulement)")

    def test_status_of(self):
        self.assertEqual(C.status_of(self.PROVISIONAL), "adopted")
        self.assertEqual(C.status_of("REJECT ⚠ régression de qualité"), "rejected")
        self.assertEqual(C.status_of("INCONCLUSIVE (σ imposé)"), "inconclusive")
        self.assertEqual(C.status_of(""), "inconclusive")


def _data(**over):
    """Dict de données minimal de compare_runs pour not_proven_global()."""
    d = {"suite": "holdout60", "candidates": [{"run_id": "c"}], "judge_mismatch_runs": [], "valid_only": False,
         "suite_mismatch_runs": [], "runs": [], "integrity": [],
         "sigma": {"source": "measured", "forced": None, "transposed": False},
         "contamination": {"contaminated": False, "reason": None}}
    d.update(over)
    return d


def _run_entry(run_id, verified=True, issue=None, declared=0, role="candidate"):
    return {"run_id": run_id, "role": role, "provenance": {"verified": verified, "issue": issue},
            "declared_latency": {"n": declared, "total": 92}}


class NotProvenTests(unittest.TestCase):
    """« Ce qui n'est pas prouvé » : généré depuis le dict de données, jamais rédigé à la main."""

    def test_clean_case_has_no_global_reserve(self):
        self.assertEqual(C.not_proven_global(_data()), [])

    def test_sigma_reserves(self):
        self.assertIn("σ non mesuré", C.not_proven_global(_data(sigma={"source": "unmeasured", "forced": None,
                                                                         "transposed": False}))[0])
        self.assertIn("--sigma 2", C.not_proven_global(_data(sigma={"source": "imposed", "forced": 2.0,
                                                                      "transposed": False}))[0])
        self.assertIn("transposition", C.not_proven_global(_data(sigma={"source": "measured", "forced": None,
                                                                          "transposed": True}))[0])

    def test_suite_and_comparison_reserves(self):
        out = C.not_proven_global(_data(suite="pholdout_v2_60",
                                        contamination={"contaminated": True, "reason": "réutilisé"}))
        self.assertTrue(any("contaminée" in x for x in out), out)
        self.assertTrue(any("partition dev" in x for x in C.not_proven_global(_data(suite="dev92"))))
        self.assertTrue(any("--allow-judge-mismatch" in x for x in C.not_proven_global(_data(judge_mismatch_runs=["c"]))))
        self.assertTrue(any("--valid-only" in x for x in C.not_proven_global(_data(valid_only=True))))
        self.assertTrue(any("paires communes" in x for x in C.not_proven_global(_data(suite_mismatch_runs=["c"]))))

    def test_provenance_latency_and_integrity_reserves(self):
        runs = [_run_entry("b", role="baseline"), _run_entry("c", verified=False, issue="arbre sale", declared=40),
                _run_entry("aa", declared=92, role="noise")]
        out = C.not_proven_global(_data(runs=runs, integrity=[{"tag": "x_moa", "critical": 2}]))
        joined = "\n".join(out)
        self.assertIn("Provenance du code non vérifiable pour : `c` (arbre sale)", joined)
        self.assertIn("`c` (40/92)", joined)
        self.assertNotIn("`aa` (92/92)", joined)          # runs de bruit exclus des latences déclarées
        self.assertIn("CRITICAL", joined)

    def test_candidate_reserves(self):
        base = {"run_id": "c", "status": "adopted", "decision": "ADOPT", "n": 92}
        self.assertEqual(C.not_proven_candidate(base), [])
        self.assertIn("non confirmé sur holdout scellé",
                      C.not_proven_candidate({**base, "decision": DecideRulesTests.PROVISIONAL})[0])
        out = C.not_proven_candidate({**base, "status": "inconclusive", "decision": "INCONCLUSIVE (σ imposé)", "n": 42})
        self.assertIn("aucun gain établi", out[0])
        self.assertIn("puissance limitée", out[1])


def _scores(run_dir):
    f = Path(run_dir) / f"judgements__{SIG}.jsonl"
    return {r["id"]: r["score"] for r in map(json.loads, f.read_text().splitlines())}


def _add_critiques(run_dir, critiques):
    f = Path(run_dir) / f"judgements__{SIG}.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    for r in rows:
        if r["id"] in critiques:
            r["critique"] = critiques[r["id"]]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _section(lines, title):
    """Lignes de la section `title` (jusqu'au titre de même niveau suivant)."""
    start = lines.index(title)
    level = title.split(" ", 1)[0]
    out = []
    for line in lines[start + 1:]:
        if line.startswith(level + " ") or (level == "###" and line.startswith("## ")):
            break
        out.append(line)
    return out


def _cells(row):
    return [x.strip() for x in row.strip().strip("|").split("|")]


class CompareReportTests(unittest.TestCase):
    """Rapport compare_runs : nom daté, Synthèse d'abord, tables = rendu exact du JSON écrit à côté, lint propre."""

    HYPE = "Réponse spectaculaire et parfaite 🏆 mais hors sujet"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.ids, cls.true_q, cls.runs = aa_runs(cls.dir / "runs", n=92, sd=10.0)
        q = [max(0.0, t - 30) if i < 3 else min(100.0, t + 20) for i, t in enumerate(cls.true_q)]
        cls.cand = make_run(cls.dir / "runs", "cand", "dev92", cls.ids, q, [7.0] * len(cls.ids), target="model:cand")
        _add_critiques(cls.cand, {i: cls.HYPE for i in cls.ids[:3]})
        out = run_cli(CMP_SCRIPT, "--baseline", cls.runs[0], "--noise", cls.runs[1], "--noise", cls.runs[2],
                      "--candidate", cls.cand, "--report", cls.dir / "cmp_report.md", "--no-index", "--no-integrity")
        assert out.returncode == 0, out.stderr
        cls.stdout = out.stdout
        reports = sorted(cls.dir.glob("*_cmp_report.md"))
        assert len(reports) == 1, reports
        cls.rp = reports[0]
        cls.jp = cls.rp.with_suffix(".json")
        cls.md = cls.rp.read_text(encoding="utf-8")
        cls.data = json.loads(cls.jp.read_text(encoding="utf-8"))
        cls.lines = cls.md.splitlines()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_dated_names_and_json_next_to_report(self):
        self.assertRegex(self.rp.name, DATED_NAME)
        self.assertTrue(self.jp.exists())
        self.assertEqual(self.data["schema"], "compare_runs/v1")
        self.assertTrue(str(self.data["report_path"]).endswith(self.rp.name))
        self.assertTrue(str(self.data["json_path"]).endswith(self.jp.name))
        self.assertIn(f"`{self.data['json_path']}`", self.md)       # le rapport cite son JSON

    def test_header_and_one_page_summary_first(self):
        self.assertTrue(self.lines[0].startswith("# "))
        self.assertTrue(any(DATE_LINE.match(x) for x in self.lines[:4]), self.lines[:4])
        h2 = [x for x in self.lines if x.startswith("## ")]
        self.assertEqual(h2[0], "## Synthèse (1 page)")
        synth = _section(self.lines, "## Synthèse (1 page)")
        self.assertIn("### Ce qui n'est pas prouvé", synth)
        self.assertTrue(next(x for x in synth if x.strip()).startswith("Verdict : `cand` → **ADOPT (provisoire, dev)"))
        reserves = _section(self.lines, "### Ce qui n'est pas prouvé")
        self.assertTrue(any("partition dev" in x for x in reserves), reserves)
        self.assertTrue(any("non confirmé sur holdout scellé" in x for x in reserves), reserves)

    def test_markdown_is_exact_rendering_of_its_json(self):
        self.assertEqual(C.render_markdown(self.data), self.md)

    def test_tables_match_json_values(self):
        c = self.data["candidates"][0]
        self.assertEqual((c["run_id"], c["sigma_source"], c["status"]), ("cand", "measured", "adopted"))
        row = next(x for x in _section(self.lines, "## Synthèse (1 page)") if x.startswith("| `cand`"))
        cells = _cells(row)
        self.assertEqual(cells[1], f"**{c['decision']}**")
        self.assertEqual(cells[2], f"{C._fmt(c['dq'], sign=True)} {C._ci(c['ci_q'], ' ; ')}")
        self.assertEqual(cells[5], str(c["n"]))
        self.assertEqual(cells[6], f"{c['sigma']:.2f} (mesuré A/A)")
        row = next(x for x in _section(self.lines, "## Décisions appariées") if x.startswith("| `cand`"))
        cells = _cells(row)
        self.assertEqual(cells[1], str(c["n"]))
        self.assertEqual(cells[2], f"{C._fmt(c['dq'], sign=True)} {C._ci(c['ci_q'])}")
        self.assertEqual(cells[3], f"{C._fmt(c['dc'], sign=True)} {C._ci(c['ci_c'])}")
        self.assertEqual(cells[4], f"{c['sigma']:.2f}")
        self.assertEqual(cells[-1], f"**{c['decision']}**")
        summ = next(r["summary"] for r in self.data["runs"] if r["run_id"] == "cand")
        row = next(x for x in _section(self.lines, "## Classement") if x.startswith("| `cand`"))
        self.assertEqual(_cells(row)[4], f"**{C._fmt(summ['itt_composite_category_mean'])}**")

    def test_json_values_match_raw_judgements(self):
        base, cand = _scores(self.runs[0]), _scores(self.cand)
        c = self.data["candidates"][0]
        self.assertEqual(c["n"], len(self.ids))
        self.assertAlmostEqual(c["dq"], round(statistics.fmean(cand[i] - base[i] for i in self.ids), 3), places=6)
        self.assertEqual(sorted(w["id"] for w in c["worst"])[:3], sorted(self.ids[:3]))
        self.assertEqual(sorted(self.data["noise_runs"]), ["aa_1", "aa_2"])

    def test_lint_is_clean_and_judge_critiques_are_quoted(self):
        self.assertIn("spectaculaire", self.md)                       # critique verbatim du juge…
        self.assertEqual(report_lint.lint_text(self.md), [])          # …dans une zone report-lint: off
        self.assertEqual(self.data["lint"], {"n": 0, "hits": []})
        self.assertNotIn("report_lint :", self.stdout)

    def test_noise_only_report_is_json_backed(self):
        out = run_cli(CMP_SCRIPT, "--baseline", self.runs[0], "--noise", self.runs[1], "--noise", self.runs[2],
                      "--report", self.dir / "noise_report.md", "--no-index", "--no-integrity")
        self.assertEqual(out.returncode, 0, out.stderr)
        rp = next(self.dir.glob("*_noise_report.md"))
        md = rp.read_text(encoding="utf-8")
        data = json.loads(rp.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(data["candidates"], [])
        self.assertEqual(C.render_markdown(data), md)
        synth = _section(md.splitlines(), "## Synthèse (1 page)")
        self.assertTrue(next(x for x in synth if x.strip()).startswith("Bruit A/A de `model:toy`"))
        row = next(x for x in synth if re.match(r"^\| \d", x))
        self.assertEqual(_cells(row)[0], f"{data['noise']['s_aa']:.2f}")
        self.assertEqual(_cells(row)[3], f"{data['noise']['sigma_by_n']['92']:.2f}")

    def test_unmeasured_sigma_on_contaminated_suite(self):
        sub = self.dir / "cont"
        b = make_run(sub, "b", "pholdout_v2_60", self.ids[:60], self.true_q[:60], [7.0] * 60)
        c = make_run(sub, "c", "pholdout_v2_60", self.ids[:60], [min(100.0, t + 20) for t in self.true_q[:60]],
                     [7.0] * 60, target="model:cand")
        jp = sub / "2026-10-25_0000_cont.json"
        out = run_cli(CMP_SCRIPT, "--baseline", b, "--candidate", c, "--json", jp, "--no-index", "--no-integrity")
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads(jp.read_text(encoding="utf-8"))
        cand = data["candidates"][0]
        self.assertEqual((cand["decision"], cand["status"]), ("INCONCLUSIVE (σ non mesuré)", "inconclusive"))
        self.assertTrue(data["contamination"]["contaminated"])
        joined = "\n".join(data["not_proven_global"])
        self.assertIn("σ non mesuré", joined)
        self.assertIn("contaminée", joined)
        self.assertTrue(any("CONTAMINÉE" in w for w in data["warnings"]), data["warnings"])
        self.assertIn("## Synthèse (1 page)", out.stdout)


if __name__ == "__main__":
    unittest.main()
