import tempfile
import unittest
from pathlib import Path

from local_llm_adk.skillforge_moa.jtms import IN, OUT, DisjunctiveAdapter, DoyleJTMS, load_tms, make_tms


class DoyleJTMSTest(unittest.TestCase):
    def test_premise_and_justification(self):
        t = DoyleJTMS()
        t.premise("file:a.py@1", "a.py version 1", "file_version")
        t.justify("syntax_ok:a.py@1", "a.py v1 compiles", ["file:a.py@1"], informant="check_syntax", kind="tool_result")
        self.assertTrue(t.is_in("syntax_ok:a.py@1"))

    def test_new_file_version_retracts_dependents(self):
        t = DoyleJTMS()
        t.premise("file:a.py@1")
        t.justify("syntax_ok:a.py@1", in_list=["file:a.py@1"], informant="check_syntax")
        t.justify("project_runs@x", in_list=["syntax_ok:a.py@1"], informant="run_project")
        self.assertTrue(t.is_in("project_runs@x"))
        t.retract("file:a.py@1")
        self.assertFalse(t.is_in("syntax_ok:a.py@1"))
        self.assertFalse(t.is_in("project_runs@x"))

    def test_assumption_with_out_list_is_restored(self):
        t = DoyleJTMS()
        t.assume("assume:canvas_800", "canvas is 800 px wide", unless=["evidence:canvas_other"])
        self.assertTrue(t.is_in("assume:canvas_800"))
        t.premise("evidence:canvas_other", "spec says 960 px")
        self.assertFalse(t.is_in("assume:canvas_800"))
        t.retract("evidence:canvas_other")
        self.assertTrue(t.is_in("assume:canvas_800"))  # non monotone : restauration automatique

    def test_contradiction_defeats_latest_assumption(self):
        t = DoyleJTMS()
        t.premise("fact:spec")
        t.assume("assume:x", unless=["nogood:assume:x"])
        t.assume("assume:y", unless=["nogood:assume:y"])
        defeated = t.contradiction("contra:x_y", ["assume:x", "assume:y", "fact:spec"], informant="test")
        self.assertEqual(defeated, ["assume:y"])
        self.assertFalse(t.is_in("contra:x_y"))
        self.assertTrue(t.is_in("assume:x"))
        self.assertFalse(t.is_in("assume:y"))

    def test_odd_loop_marked_unstable(self):
        t = DoyleJTMS()
        t.justify("p", in_list=[], out_list=["p"], informant="odd")
        self.assertEqual(t.label("p"), OUT)
        self.assertIn("p", t.stats()["unstable"])

    def test_persistence_roundtrip(self):
        t = DoyleJTMS()
        t.premise("rel:skill:code-writer", "code-writer output parsed", "reliability")
        t.justify("b", in_list=["rel:skill:code-writer"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "j.json"
            t.save(p)
            t2 = load_tms("doyle", p)
        self.assertTrue(t2.is_in("b"))
        self.assertEqual(t2.label("rel:skill:code-writer"), IN)

    def test_context_prefers_relevant_beliefs(self):
        t = DoyleJTMS()
        t.premise("f1", "renderer.js draws the grid", "tool_result")
        t.premise("f2", "unrelated belief about audio", "tool_result")
        ctx = t.context(["renderer.js"], limit=1)
        self.assertIn("renderer.js", ctx)


class DisjunctiveAdapterTest(unittest.TestCase):
    def test_same_interface_basic(self):
        t = make_tms("disjunctive")
        t.premise("file:a.py@1")
        t.justify("syntax_ok:a.py@1", in_list=["file:a.py@1"])
        self.assertTrue(t.is_in("syntax_ok:a.py@1"))
        t.retract("file:a.py@1")
        self.assertFalse(t.is_in("syntax_ok:a.py@1"))

    def test_out_list_is_not_restored(self):
        t = DisjunctiveAdapter()
        t.assume("assume:x", unless=["evidence:not_x"])
        self.assertTrue(t.is_in("assume:x"))
        t.premise("evidence:not_x")
        self.assertFalse(t.is_in("assume:x"))
        t.retract("evidence:not_x")
        self.assertFalse(t.is_in("assume:x"))  # limite connue : pas de restauration

    def test_persistence_replay(self):
        t = DisjunctiveAdapter()
        t.premise("a")
        t.justify("b", in_list=["a"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "j.json"
            t.save(p)
            t2 = load_tms("disjunctive", p)
        self.assertTrue(t2.is_in("b"))


if __name__ == "__main__":
    unittest.main()
