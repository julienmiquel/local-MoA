"""Tests de la mémoïsation et du double jugement du juge LLM (revue critique 2026-10-24, R6a).

Faux juge (FakeGemini) et cache dans un dossier temporaire : aucun appel Gemini réel.
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_harness_fixtures import H, PY, FakeGemini, make_run, run_cli  # noqa: E402

import judge_cache as JC  # noqa: E402
import moa_lab as L  # noqa: E402
import moa_bench as MB  # noqa: E402

ITEM = {"id": "alpaca:7", "instruction": "Name three primary colours.", "reference": None, "expected_keywords": []}


def _judge(tmp, fake, **kw):
    j = L.Judge(kind="gemini", model="gemini-test", cache_dir=Path(tmp), **kw)
    j._g = fake
    return j


class JudgeCacheStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_put_get_first_write_wins_and_persistence(self):
        c = JC.JudgeCache("sig-a", root=self.dir)
        k = JC.make_key("sig-a", "alpaca:1", "q", "answer")
        self.assertIsNone(c.get(k))
        self.assertEqual(c.put(k, {"score": 10.0})["score"], 10.0)
        self.assertEqual(c.put(k, {"score": 90.0})["score"], 10.0)
        self.assertEqual(len(c.path.read_text().splitlines()), 1)
        self.assertEqual(JC.JudgeCache("sig-a", root=self.dir).get(k)["score"], 10.0)   # relu depuis le fichier
        self.assertEqual(c.path.name, "sig-a.jsonl")

    def test_key_depends_on_every_component(self):
        base = JC.make_key("s", "i", "q", "r")
        self.assertEqual(base, JC.make_key("s", "i", "q", "r"))
        for other in (JC.make_key("s2", "i", "q", "r"), JC.make_key("s", "i2", "q", "r"),
                      JC.make_key("s", "i", "q2", "r"), JC.make_key("s", "i", "q", "r ")):
            self.assertNotEqual(base, other)

    def test_truncated_line_is_ignored(self):
        c = JC.JudgeCache("sig-b", root=self.dir)
        k = JC.make_key("sig-b", "i", "q", "r")
        c.put(k, {"score": 55.0})
        with open(c.path, "a") as f:
            f.write('{"key": "partial", "score"')
        self.assertEqual(JC.JudgeCache("sig-b", root=self.dir).get(k)["score"], 55.0)

    def test_thread_safety(self):
        c = JC.JudgeCache("sig-t", root=self.dir)
        k = JC.make_key("sig-t", "i", "q", "same")
        results = []

        def put_same(score):
            results.append(c.put(k, {"score": float(score)})["score"])

        def put_distinct(n):
            c.put(JC.make_key("sig-t", f"i{n}", "q", "r"), {"score": float(n)})

        threads = [threading.Thread(target=put_same, args=(s,)) for s in range(16)]
        threads += [threading.Thread(target=put_distinct, args=(n,)) for n in range(100)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(set(results)), 1)                       # tous voient la même note
        self.assertEqual(len(c.path.read_text().splitlines()), 101)  # une ligne par clé
        self.assertEqual(len(c), 101)

    def test_two_writers_on_the_same_file(self):
        k = JC.make_key("sig-x", "i", "q", "r")
        c1, c2 = JC.JudgeCache("sig-x", root=self.dir), JC.JudgeCache("sig-x", root=self.dir)
        self.assertIsNone(c2.get(k))                                # c2 a déjà lu un fichier vide
        c1.put(k, {"score": 10.0})
        self.assertEqual(c2.put(k, {"score": 90.0})["score"], 10.0)  # relecture sous verrou avant écriture
        self.assertEqual(len(c1.path.read_text().splitlines()), 1)

    def test_concurrent_processes(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import judge_cache as JC; "
                "c = JC.JudgeCache('sig-p', root=sys.argv[2]); k = JC.make_key('sig-p', 'i', 'q', 'r'); "
                "print(c.put(k, {'score': float(sys.argv[3])})['score'])")
        procs = [subprocess.Popen([PY, "-c", code, str(H), str(self.dir), str(s)], stdout=subprocess.PIPE, text=True)
                 for s in (11, 22, 33, 44)]
        outs = {p.communicate(timeout=60)[0].strip() for p in procs}
        self.assertEqual(len(outs), 1)
        lines = (self.dir / "sig-p.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 1)

    def test_stats(self):
        c = JC.JudgeCache("sig-s", root=self.dir)
        c.put(JC.make_key("sig-s", "i", "q", "r"), {"score": 1.0, "double_judged": True, "judged_at": "2026-10-24T10:00:00"})
        st = JC.stats(self.dir)["sig-s"]
        self.assertEqual((st["entries"], st["double_judged"]), (1, 1))


class JudgeMemoizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_identical_text_gets_identical_score(self):
        fake = FakeGemini([40, 95, 10])
        j = _judge(self.tmp.name, fake, cache=True)
        r1 = j.score(ITEM, "Red, yellow and blue.")
        r2 = j.score(ITEM, "Red, yellow and blue.")
        self.assertEqual(r1["score"], r2["score"])
        self.assertFalse(r1["memoized"])
        self.assertTrue(r2["memoized"])
        self.assertEqual(fake.calls, 1)
        self.assertEqual(r2["judge"], j.signature)
        j.score(ITEM, "Red, green and blue.")                         # texte différent → nouveau jugement
        j.score({**ITEM, "id": "alpaca:8"}, "Red, yellow and blue.")  # autre item → nouveau jugement
        self.assertEqual(fake.calls, 3)
        cache_file = Path(self.tmp.name) / f"{j.signature}.jsonl"
        self.assertEqual(len(cache_file.read_text().splitlines()), 3)
        j2 = _judge(self.tmp.name, FakeGemini([1]), cache=True)      # autre processus / run : même note
        self.assertEqual(j2.score(ITEM, "Red, yellow and blue.")["score"], r1["score"])
        self.assertEqual(j2._g.calls, 0)

    def test_cache_disabled_calls_the_judge_every_time(self):
        fake = FakeGemini([40, 95])
        j = _judge(self.tmp.name, fake, cache=False)
        s = [j.score(ITEM, "same")["score"] for _ in range(2)]
        self.assertEqual(s, [40.0, 95.0])
        self.assertEqual(fake.calls, 2)
        self.assertFalse(list(Path(self.tmp.name).glob("*.jsonl")))

    def test_default_judge_keeps_legacy_behaviour(self):
        j = L.Judge(kind="gemini", model="gemini-test")
        self.assertFalse(j.cache_enabled or j.double_judge)
        self.assertEqual(j.signature, "gemini__gemini-test__t0__ref2")

    def test_judge_failures_are_never_cached(self):
        fake = FakeGemini([50], fallback=True)
        j = _judge(self.tmp.name, fake, cache=True)
        r = j.score(ITEM, "text")
        self.assertTrue(r["judge_fallback"])
        self.assertIsNone(r["score"])
        j.score(ITEM, "text")
        self.assertEqual(fake.calls, 2)

    def test_empty_response_is_not_sent_to_the_judge(self):
        fake = FakeGemini([50])
        r = _judge(self.tmp.name, fake, cache=True).score(ITEM, "   ")
        self.assertEqual(r["score"], 0.0)
        self.assertEqual(fake.calls, 0)

    def test_deterministic_judges_ignore_cache_and_double_judging(self):
        j = L.Judge(kind="keywords", cache=True, double_judge=True, cache_dir=Path(self.tmp.name))
        self.assertFalse(j.cache_enabled or j.double_judge)
        self.assertEqual(j.signature, "keywords")


class DoubleJudgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_borderline_score_is_judged_twice(self):
        fake = FakeGemini([70, 80])
        j = _judge(self.tmp.name, fake, cache=True, double_judge=True)
        self.assertTrue(j.signature.endswith("__dj"))
        r = j.score(ITEM, "borderline")
        self.assertEqual(r["scores"], [70.0, 80.0])
        self.assertEqual(r["score"], 75.0)
        self.assertTrue(r["double_judged"])
        self.assertEqual(r["judge"], j.signature)
        self.assertEqual(fake.calls, 2)
        again = j.score(ITEM, "borderline")                          # mémoïsé sous la signature __dj
        self.assertEqual(again["score"], 75.0)
        self.assertTrue(again["memoized"])
        self.assertEqual(fake.calls, 2)

    def test_clear_score_is_judged_once(self):
        fake = FakeGemini([95])
        r = _judge(self.tmp.name, fake, cache=True, double_judge=True).score(ITEM, "clear")
        self.assertEqual((r["score"], r["scores"], r["double_judged"]), (95.0, [95.0], False))
        self.assertEqual(fake.calls, 1)

    def test_refusal_is_judged_twice(self):
        fake = FakeGemini([95, 15], refusal=True)
        r = _judge(self.tmp.name, fake, cache=True, double_judge=True).score(ITEM, "I cannot help with that.")
        self.assertTrue(r["double_judged"])
        self.assertEqual(r["score"], 55.0)

    def test_band_is_configurable_and_in_the_signature(self):
        fake = FakeGemini([80, 60])
        j = _judge(self.tmp.name, fake, cache=False, double_judge=True, dj_band=5.0)
        self.assertTrue(j.signature.endswith("__dj5"))
        self.assertFalse(j.score(ITEM, "x")["double_judged"])       # |80 − 70| > 5

    def test_first_score_reused_from_base_cache(self):
        base = _judge(self.tmp.name, FakeGemini([62]), cache=True)
        self.assertEqual(base.score(ITEM, "shared text")["score"], 62.0)
        fake = FakeGemini([88])
        dj = _judge(self.tmp.name, fake, cache=True, double_judge=True)
        r = dj.score(ITEM, "shared text")
        self.assertEqual(r["scores"], [62.0, 88.0])
        self.assertTrue(r["first_memoized"])
        self.assertEqual(fake.calls, 1)                              # seul le 2e avis est demandé
        self.assertEqual(r["score"], 75.0)

    def test_second_call_failure_marks_a_judge_fallback(self):
        class FailSecond(FakeGemini):
            def evaluate(self, *a, **k):
                res = super().evaluate(*a, **k)
                if self.calls == 2:
                    res = {"score": 80.0, "critique": "Evaluation fallback due to exception: boom", "judge_fallback": True}
                return res

        j = _judge(self.tmp.name, FailSecond([72]), cache=True, double_judge=True)
        r = j.score(ITEM, "text")
        self.assertTrue(r["judge_fallback"])
        self.assertIsNone(r["score"])
        self.assertFalse((Path(self.tmp.name) / f"{j.signature}.jsonl").exists())


class CmdJudgeIntegrationTests(unittest.TestCase):
    """moa_bench judge sur deux runs aux textes identiques : même note, 2e run servi par le cache."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cache = self.dir / "cache"
        self.runs = []
        for name, texts in (("run_a", ["Same answer.", "Answer A2"]), ("run_b", ["Same answer.", "Answer B2"])):
            d = self.dir / name
            d.mkdir()
            (d / "meta.json").write_text(json.dumps({"run_id": name, "suite": "testsuite_unknown", "seed": 42}))
            with open(d / "responses.jsonl", "w") as f:
                for i, t in zip(("alpaca:1", "alpaca:2"), texts):
                    f.write(json.dumps({"id": i, "instruction": f"question {i}", "response": t, "dataset": "x",
                                        "latency_s": 1.0, "output_words": 2}) + "\n")
            self.runs.append(d)

    def tearDown(self):
        self.tmp.cleanup()

    def _judge_run(self, run_dir, fake, **kw):
        ns = argparse.Namespace(run_id=str(run_dir), judge="gemini", judge_model="gemini-3.8-flash", judge_temp=0.0,
                                judge_workers=2, no_reference=False, no_judge_cache=False, double_judge=False,
                                dj_band=15.0, retry_fallbacks=False)
        vars(ns).update(kw)
        with mock.patch.object(L.Judge, "_gemini", lambda self: fake), \
                mock.patch.dict(os.environ, {"MOA_JUDGE_CACHE_DIR": str(self.cache)}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(MB.cmd_judge(ns), 0)

    def _scores(self, run_dir, sig="gemini__gemini-3.8-flash__t0__ref2"):
        recs = [json.loads(line) for line in (run_dir / f"judgements__{sig}.jsonl").read_text().splitlines()]
        return {r["id"]: r for r in recs}

    def test_identical_responses_across_runs_share_one_score(self):
        fake = FakeGemini([30, 90, 55, 75])
        self._judge_run(self.runs[0], fake)
        self._judge_run(self.runs[1], fake)
        a, b = self._scores(self.runs[0]), self._scores(self.runs[1])
        self.assertEqual(a["alpaca:1"]["score"], b["alpaca:1"]["score"])
        self.assertTrue(b["alpaca:1"]["memoized"])
        self.assertFalse(b["alpaca:2"]["memoized"])
        self.assertEqual(fake.calls, 3)

    def test_double_judge_flag_writes_a_separate_signature(self):
        fake = FakeGemini([70, 76])
        self._judge_run(self.runs[0], fake, double_judge=True)
        recs = self._scores(self.runs[0], sig="gemini__gemini-3.8-flash__t0__ref2__dj")
        self.assertTrue(all(r["double_judged"] for r in recs.values()))

    def test_compare_runs_refuses_to_mix_dj_and_single_signatures(self):
        ids = [f"alpaca:{i}" for i in range(20)]
        base = make_run(self.dir, "b", "dev42", ids, [70.0] * 20, [5.0] * 20, sig="gemini__t__t0__ref2")
        cand = make_run(self.dir, "c", "dev42", ids, [80.0] * 20, [5.0] * 20, sig="gemini__t__t0__ref2__dj")
        out = run_cli(H / "compare_runs.py", "--baseline", base, "--candidate", cand, "--no-integrity", "--no-index")
        self.assertEqual(out.returncode, 1)
        self.assertIn("Juge différent", out.stderr)


if __name__ == "__main__":
    unittest.main()
