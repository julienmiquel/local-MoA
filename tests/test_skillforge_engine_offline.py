"""Tests hors ligne du moteur SkillForge (sans LLM) : utilitaires, skills, workflow, plan, ToolForge, forge, moteur.

Le test d'intégration remplace seulement les appels LLM (`AdkRuntime.run_one` / `run_parallel`) par des réponses
fixes ; la boucle de complétude passe par le vrai `LoopAgent` ADK, l'écriture et l'exécution par le vrai ToolForge.
"""
import asyncio
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from local_llm_adk.skillforge_moa import textutil
from local_llm_adk.skillforge_moa.adk_runtime import AdkRuntime, AgentResult
from local_llm_adk.skillforge_moa.config import REPO_ROOT, load_config
from local_llm_adk.skillforge_moa.jtms import make_tms
from local_llm_adk.skillforge_moa.orchestrators import join_continuation
from local_llm_adk.skillforge_moa.planning import dependency_levels, validate_plan
from local_llm_adk.skillforge_moa.skills import SkillRepository, parse_skill_text, render_text
from local_llm_adk.skillforge_moa.toolforge_bridge import ToolForge, ToolRepository
from local_llm_adk.skillforge_moa.workflow import load_workflow, validate_workflow
from local_llm_adk.skillforge_moa.workspace import Workspace

ARCH_CFG = "local_llm_adk/architectures/configs/topo_adk_skillforge_moa.json"


def _tmp_repo() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="sf_repo_"))
    shutil.copytree(REPO_ROOT / "moa_repo", tmp / "moa_repo", ignore=shutil.ignore_patterns("quarantine", "jtms"))
    (tmp / "moa_repo" / "jtms").mkdir()
    return tmp / "moa_repo"


class FakeCtx:
    def __init__(self, cfg, repo_dir: Path, ws: Workspace):
        self.cfg = cfg
        self.skills = SkillRepository(repo_dir, allow_quarantine=False)
        self.tools = ToolRepository(cfg, allow_quarantine=False)
        self.ws = ws
        self.plan = None
        self.deliverable = None
        self.iteration = 1


class TextUtilTests(unittest.TestCase):
    def test_extract_json_variants(self):
        self.assertEqual(textutil.extract_json('x ```json\n{"a": 1,}\n``` y'), {"a": 1})
        self.assertEqual(textutil.extract_json('Result: {"b": [1, 2]} done'), {"b": [1, 2]})
        self.assertEqual(textutil.extract_json("[1, 2, 3]"), [1, 2, 3])
        self.assertIsNone(textutil.extract_json("no json here"))

    def test_largest_block_and_unclosed(self):
        self.assertEqual(textutil.largest_block("a\n```py\nx=1\n```\n```py\nyy=22\n```"), "yy=22")
        self.assertEqual(textutil.largest_block("```js\nlet a = 1;\nlet b"), "let a = 1;\nlet b")

    def test_join_continuation(self):
        partial = "```python\ndef f():\n    return 1\n"
        joined = join_continuation(partial, "```python\n    return 1\nprint(f())\n```", closed=True)
        self.assertIn("print(f())", joined)
        self.assertEqual(joined.count("return 1"), 1)
        self.assertEqual(joined.count("```") % 2, 0)
        restart = join_continuation("```js\nclass A {\n  m() { return\n", "```js\nclass A {\n  m() { return 42; }\n}\n```", closed=True)
        self.assertEqual(restart.count("class A"), 1)
        self.assertIn("return 42;", restart)
        overlap = join_continuation("```js\nconst X = 1;\nif (ok) {\n  run(\n", "```js\nif (ok) {\n  run(123);\n}\n```", closed=True)
        self.assertEqual(overlap.count("if (ok)"), 1)
        self.assertIn("run(123);", overlap)


class SkillAndWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ARCH_CFG)

    def test_repo_and_workflow_valid(self):
        repo = SkillRepository(self.cfg.repo_dir, allow_quarantine=False)
        wf = load_workflow(self.cfg.repo_path(self.cfg.require("workflow")))
        self.assertEqual(validate_workflow(wf, repo), [])
        self.assertTrue(wf.applies_analysis("tool:write_file"))
        self.assertFalse(wf.applies_analysis("control"))

    def test_workflow_invariant_violations(self):
        repo = SkillRepository(self.cfg.repo_dir, allow_quarantine=False)
        wf = load_workflow(self.cfg.repo_path(self.cfg.require("workflow")))
        wf.hooks = {"after_step": {"skill": "triage", "applies_to": ["skill"]}}
        wf.phases = [p for p in wf.phases if p["type"] != "plan"]
        errs = validate_workflow(wf, repo)
        self.assertTrue(any("analysis" in e for e in errs))
        self.assertTrue(any("plan" in e for e in errs))

    def test_render_and_budget(self):
        sk = parse_skill_text("---\nname: x\ndescription: d\nkind: generation\nmodel_role: main\n"
                              "budget: {min: 10, default: 20, max: 30}\ntemperature: 0.1\noutput: code\n---\n"
                              "Do {{goal}} in {{budget}} tokens; keep {braces} and {{unknown}}.\n", Path("x"))
        self.assertEqual(sk.clamp_budget(5), 10)
        self.assertEqual(sk.clamp_budget(99), 30)
        out = sk.render({"goal": "G", "budget": 20})
        self.assertIn("Do G in 20 tokens", out)
        self.assertIn("{braces}", out)
        self.assertIn("{{unknown}}", out)
        self.assertEqual(render_text("n={{n}}", {"n": 2}), "n=2")


class PlanValidationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ARCH_CFG)
        self.ws = Workspace.create(Path(tempfile.mkdtemp(prefix="sf_ws_")), "task")
        self.ctx = FakeCtx(self.cfg, self.cfg.repo_dir, self.ws)

    def test_valid_plan_budget_fitting_and_levels(self):
        raw = {"deliverable": "files", "summary": "s", "contract": "c",
               "steps": [{"id": "a", "action": "skill", "skill": "code-writer", "inputs": {"goal": "g1"}, "writes": ["m.py"], "budget": 7000},
                         {"id": "b", "action": "skill", "skill": "code-writer", "inputs": {"goal": "g2"}, "writes": ["n.py"], "budget": 7000},
                         {"id": "c", "action": "skill", "skill": "test-writer", "inputs": {"goal": "g3"}, "writes": ["test_m.py"],
                          "depends_on": ["a", "b"], "budget": 99999},
                         {"id": "d", "action": "tool", "tool": "run_project", "depends_on": ["c"]}]}
        self.ctx.cfg.raw["budgets"]["task_total_tokens"] = 9000
        plan, errors = validate_plan(raw, self.ctx)
        self.assertEqual(errors, [])
        total = sum(s["budget"] for s in plan["steps"])
        self.assertLessEqual(total, 9000)
        self.assertEqual(plan["steps"][3]["budget"], 0)
        levels = [[s["id"] for s in lv] for lv in dependency_levels(plan["steps"])]
        self.assertEqual(levels, [["a", "b"], ["c"], ["d"]])
        self.assertEqual(plan["deliver"]["order"], ["m.py", "n.py", "test_m.py"])

    def test_invalid_plans(self):
        bad = {"deliverable": "files", "steps": [
            {"id": "a", "action": "skill", "skill": "nope", "inputs": {"goal": "g"}},
            {"id": "a", "action": "skill", "skill": "code-writer", "inputs": {"goal": "g"}, "writes": ["../escape.py"]},
            {"id": "c", "action": "skill", "skill": "code-writer", "inputs": {"goal": "g"}, "depends_on": ["zzz"]}]}
        _, errors = validate_plan(bad, self.ctx)
        joined = " | ".join(errors)
        self.assertIn("unknown skill", joined)
        self.assertIn("duplicate step id", joined)
        self.assertIn("hors de l'espace", joined)
        self.assertIn("unknown depends_on", joined)
        cyc = {"deliverable": "text", "steps": [
            {"id": "a", "action": "skill", "skill": "doc-writer", "inputs": {"goal": "g"}, "depends_on": ["b"]},
            {"id": "b", "action": "skill", "skill": "doc-writer", "inputs": {"goal": "g"}, "depends_on": ["a"]}]}
        _, errors = validate_plan(cyc, self.ctx)
        self.assertTrue(any("cycle" in e for e in errors))
        self.assertEqual(validate_plan("not a plan", self.ctx)[1], ["the plan must be a single JSON object"])

    def test_action_naming_a_skill_is_normalized(self):
        raw = {"deliverable": "files", "steps": [{"id": "a", "action": "code-writer", "inputs": {"goal": "g"}, "writes": ["m.py"]}]}
        plan, errors = validate_plan(raw, self.ctx)
        self.assertEqual(errors, [])
        self.assertEqual((plan["steps"][0]["action"], plan["steps"][0]["skill"]), ("skill", "code-writer"))

    def test_forged_skill_structural_verification(self):
        from local_llm_adk.skillforge_moa.forging import verify_forged_skill

        head = "---\nname: summarize-notes\ndescription: d\nkind: {kind}\nmodel_role: {role}\nbudget: {{min: 100, default: 200, max: {mx}}}\ntemperature: 0.2\noutput: markdown\n---\n"
        good = parse_skill_text(head.format(kind="generation", role="main", mx=900) + "Summarise {{goal}} in {{budget}} tokens.\n", Path("x"))
        self.assertEqual(verify_forged_skill(good, self.cfg), (True, "ok"))
        bad_kind = parse_skill_text(head.format(kind="routing", role="main", mx=900) + "Do {{goal}}.\n", Path("x"))
        self.assertFalse(verify_forged_skill(bad_kind, self.cfg)[0])
        bad_var = parse_skill_text(head.format(kind="generation", role="main", mx=900) + "Use {{secret_answer}}.\n", Path("x"))
        self.assertFalse(verify_forged_skill(bad_var, self.cfg)[0])
        bad_role = parse_skill_text(head.format(kind="generation", role="ghost", mx=900) + "Do {{goal}}.\n", Path("x"))
        self.assertFalse(verify_forged_skill(bad_role, self.cfg)[0])


class ToolForgeTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ARCH_CFG)
        self.ws = Workspace.create(Path(tempfile.mkdtemp(prefix="sf_ws_")), "task")
        self.tms = make_tms("doyle")
        self.events = []
        self.forge = ToolForge(self.cfg, self.ws, self.tms, ToolRepository(self.cfg, allow_quarantine=False),
                               on_event=self.events.append)

    def test_write_versions_syntax_and_run_cache(self):
        r1 = self.forge.write_file("main.py", "def f(:\n    pass\n")
        self.assertFalse(r1["syntax_ok"])
        v1 = r1["version"]
        self.assertTrue(self.tms.is_in(f"syntax_error:main.py@{v1}"))
        r2 = self.forge.write_file("main.py", "print('ok')\n")
        self.assertTrue(r2["syntax_ok"])
        self.assertFalse(self.tms.is_in(f"file:main.py@{v1}"))
        self.assertFalse(self.tms.is_in(f"syntax_error:main.py@{v1}"))
        run = self.forge.run_project()
        self.assertTrue(run["ok"], run)
        self.assertTrue(self.tms.is_in(f"project_ok@{run['tree']}"))
        again = self.forge.run_project()
        self.assertTrue(again.get("from_jtms"))
        self.forge.write_file("main.py", "raise SystemExit(3)\n")
        self.assertFalse(self.tms.is_in(f"project_ok@{run['tree']}"))
        fail = self.forge.run_project()
        self.assertFalse(fail["ok"])
        self.assertTrue(self.tms.is_in(f"project_fail@{fail['tree']}"))
        self.assertTrue(any(e["kind"] == "tool:run_project" for e in self.events))

    def test_refuses_escape_and_docs_only_project(self):
        self.assertFalse(self.forge.write_file("../x.py", "x=1")["ok"])
        self.forge.write_file("notes.md", "# hello")
        self.assertIsNone(self.forge.run_project()["ok"])

    def test_forged_tool_verification(self):
        repo_dir = _tmp_repo()
        cfg = load_config({"repo_dir": str(repo_dir), "config_file": str(repo_dir / "config.json")})
        tools = ToolRepository(cfg)
        good = ("TOOL_META = {'name': 'add_numbers', 'description': 'adds numbers', 'params': {'xs': 'list'}}\n"
                "def run(args):\n    return {'sum': sum(args.get('xs', []))}\n"
                "def self_test():\n    assert run({'xs': [1, 2]})['sum'] == 3\n    return True\n")
        res = tools.propose(good, {"test": True})
        self.assertTrue(res["ok"], res)
        self.assertEqual(tools.call("add_numbers", {"xs": [2, 5]})["result"], {"sum": 7})
        bad = good.replace("TOOL_META", "import os\nTOOL_META", 1).replace("add_numbers", "bad_tool")
        self.assertFalse(tools.propose(bad, {})["ok"])
        sneaky = good.replace("add_numbers", "sneaky").replace("return {'sum'", "open('x');return {'sum'")
        self.assertFalse(tools.propose(sneaky, {})["ok"])
        tools2 = ToolRepository(cfg)
        self.assertIn("add_numbers", tools2.forged)
        self.assertNotIn("bad_tool", tools2.forged)


class _ScriptedRuntime(AdkRuntime):
    """Réponses fixes par skill : remplace uniquement les appels LLM."""

    replies = {}

    def _reply(self, spec):
        skill = spec.meta.get("skill")
        fn = self.replies.get(skill)
        text = fn(spec) if callable(fn) else (fn or "")
        self.calls.append({"skill": skill, "name": spec.name})
        return AgentResult(name=spec.name, text=text, model="scripted", budget=spec.budget, tokens=len(text) // 4,
                           finish_reason="stop", meta=dict(spec.meta))

    async def run_one(self, spec):
        return self._reply(spec)

    async def run_parallel(self, specs):
        return [self._reply(s) for s in specs]


class EngineIntegrationTests(unittest.TestCase):
    def setUp(self):
        from local_llm_adk.skillforge_moa import prereqs

        self._orig_ensure = prereqs.ensure_prerequisites
        prereqs.ensure_prerequisites = lambda *a, **kw: {"ok": True, "mocked": True}

    def tearDown(self):
        from local_llm_adk.skillforge_moa import prereqs

        prereqs.ensure_prerequisites = self._orig_ensure

    def test_low_cofailure_model_pools_and_prereqs(self):
        from local_llm_adk.skillforge_moa.prereqs import analyze_prerequisites

        cfg = load_config()
        all_m = cfg.all_configured_models()
        self.assertGreaterEqual(len(all_m), 6)
        self.assertIn("gemma4:26b-a4b", all_m)
        self.assertIn("exaone3.5:7.8b", all_m)
        self.assertIn("granite3.3:8b", all_m)
        self.assertIn("aya-expanse:8b", all_m)
        m1 = cfg.model_for_role("small_diversity")
        m2 = cfg.model_for_role("small_diversity")
        self.assertNotEqual(m1, m2)
        rep = analyze_prerequisites(cfg)
        self.assertEqual(rep["workflow_problems"], [])
        self.assertTrue(all(rep["grammars"].values()))

    def test_complex_files_flow_end_to_end(self):
        from local_llm_adk.skillforge_moa import engine as eng

        plan = {"deliverable": "files", "summary": "Tiny calculator.", "contract": "calc.add(a, b) -> a + b",
                "files": [{"path": "calc.py"}, {"path": "test_calc.py"}],
                "steps": [{"id": "s1", "action": "skill", "skill": "code-writer", "inputs": {"goal": "add()"}, "writes": ["calc.py"], "budget": 900},
                          {"id": "s2", "action": "skill", "skill": "test-writer", "inputs": {"goal": "tests"}, "writes": ["test_calc.py"], "budget": 600}],
                "deliver": {"order": ["calc.py", "test_calc.py"], "export_dir": "calc"}}
        _ScriptedRuntime.replies = {
            "triage": '{"complex": true, "deliverable": "files", "reason": "code with tests"}',
            "requirements": '{"requirements": [{"id": "R1", "text": "add works", "verify": "tests"}]}',
            "plan": json.dumps(plan),
            "code-writer": "```python\ndef add(a, b):\n    return a + b\n```",
            "test-writer": ("```python\nimport unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
                            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n```"),
            "execution-analyst": '{"beliefs": [{"id": "calc", "statement": "calc.py defines add", "supported_by": ["s1"]}], '
                                 '"reliability": [{"subject": "skill:code-writer", "observation": "short files fit the default budget", "polarity": "positive"}]}',
            "completeness-evaluator": '{"requirements": [{"id": "R1", "status": "satisfied", "evidence": "tests pass"}], "complete": true, "gaps": []}',
        }
        repo_dir = _tmp_repo()
        arch_cfg = {"architecture_tag": "topo_adk_skillforge_moa", "repo_dir": str(repo_dir),
                    "config_file": str(repo_dir / "config.json"),
                    "overrides": {"workspace_root": str(repo_dir.parent / "ws"), "deliver": {"export_root": str(repo_dir.parent / "apps")},
                                  "jtms": {"persistent": True, "persistent_kind": "doyle"}}}
        orig = eng.AdkRuntime
        eng.AdkRuntime = _ScriptedRuntime
        try:
            arch = eng.SkillForgeMoA(arch_cfg)
            out = arch.execute(prompt="Write a tiny calculator module with an add function and unit tests.")
        finally:
            eng.AdkRuntime = orig
        meta = out.metadata
        self.assertEqual(meta.get("errors"), [], meta)
        self.assertTrue(meta["complex"])
        self.assertEqual(meta["deliverable"], "files")
        self.assertTrue(meta["complete"])
        self.assertTrue(meta["run_ok"])
        self.assertEqual(meta["iterations"], 1)
        self.assertIn("### `calc.py`", out.final_text)
        self.assertIn("### `test_calc.py`", out.final_text)
        self.assertTrue(meta["export_dir"])
        self.assertGreaterEqual(meta["analysis_calls"], 1)
        self.assertGreaterEqual(meta["persistent_jtms"]["nodes"], 1)
        ws = Path(meta["workspace"]) if Path(meta["workspace"]).is_absolute() else REPO_ROOT / meta["workspace"]
        for rel in ("plan.json", "requirements.json", "jtms.json", "final.md", "completeness/round_1.json"):
            self.assertTrue((ws / rel).is_file(), rel)

    def test_simple_fast_path(self):
        from local_llm_adk.skillforge_moa import engine as eng

        _ScriptedRuntime.replies = {
            "triage": '{"complex": false, "deliverable": "text", "reason": "short question"}',
            "direct-answer": "Paris is the capital of France.",
            "execution-analyst": '{"beliefs": []}',
            "completeness-evaluator": '{"requirements": [{"id": "R1", "status": "satisfied", "evidence": "answered"}], "complete": true}',
        }
        repo_dir = _tmp_repo()
        arch_cfg = {"repo_dir": str(repo_dir), "config_file": str(repo_dir / "config.json"),
                    "overrides": {"workspace_root": str(repo_dir.parent / "ws")}}
        orig = eng.AdkRuntime
        eng.AdkRuntime = _ScriptedRuntime
        try:
            out = eng.SkillForgeMoA(arch_cfg).execute(prompt="What is the capital of France?")
        except Exception:
            raise
        finally:
            eng.AdkRuntime = orig
        self.assertEqual(out.final_text, "Paris is the capital of France.")
        self.assertFalse(out.metadata["complex"])
        self.assertTrue(out.metadata["complete"])

    def test_cot_and_got_steps(self):
        from local_llm_adk.skillforge_moa import engine as eng

        plan = {"deliverable": "files", "summary": "s", "contract": "c",
                "steps": [{"id": "c1", "action": "cot", "inputs": {"goal": "design f"}, "writes": ["a.py"], "budget": 600},
                          {"id": "g1", "action": "got", "inputs": {"goal": "write g"}, "writes": ["b.py"], "budget": 600}]}

        def got_reply(spec):
            if "operation: score" in spec.instruction:
                ids = [ln.strip("[]") for ln in spec.instruction.splitlines() if ln.startswith("[g1.")]
                return json.dumps({"scores": [{"id": i, "score": 5 + k, "critique": "ok"} for k, i in enumerate(ids)]})
            return "```python\ndef g():\n    return 2\n```"

        _ScriptedRuntime.replies = {
            "triage": '{"complex": true, "deliverable": "files"}',
            "requirements": '{"requirements": [{"id": "R1", "text": "f and g exist"}]}',
            "plan": json.dumps(plan),
            "cot": "1. think\n```python\ndef f():\n    return 1\n```\nCONCLUSION: f returns 1",
            "got": got_reply,
            "execution-analyst": '{"beliefs": []}',
            "completeness-evaluator": '{"requirements": [{"id": "R1", "status": "satisfied", "evidence": "files"}], "complete": true}',
        }
        repo_dir = _tmp_repo()
        arch_cfg = {"repo_dir": str(repo_dir), "config_file": str(repo_dir / "config.json"),
                    "overrides": {"workspace_root": str(repo_dir.parent / "ws"), "deliver": {"export_root": str(repo_dir.parent / "apps")}}}
        orig = eng.AdkRuntime
        eng.AdkRuntime = _ScriptedRuntime
        try:
            out = eng.SkillForgeMoA(arch_cfg).execute(prompt="Write f and g.")
        finally:
            eng.AdkRuntime = orig
        meta = out.metadata
        self.assertEqual(meta.get("errors"), [], meta)
        self.assertIn("### `a.py`", out.final_text)
        self.assertIn("### `b.py`", out.final_text)
        ws = Path(meta["workspace"]) if Path(meta["workspace"]).is_absolute() else REPO_ROOT / meta["workspace"]
        self.assertTrue((ws / "got" / "g1" / "final.md").is_file())
        tms = json.loads((ws / "jtms.json").read_text(encoding="utf-8"))
        keys = {n["key"] for n in tms["nodes"]}
        self.assertIn("conclusion:c1", keys)
        self.assertIn("conclusion:g1", keys)

    def test_cycle2_root_cause_fixes(self):
        from local_llm_adk.skillforge_moa.context import TaskContext
        from local_llm_adk.skillforge_moa.engine import TaskRun
        from local_llm_adk.skillforge_moa.project_runner import parse_files_from_response, run_python_project

        # Fix 1: extract_file_body preserves Markdown prose around embedded code blocks
        md_doc = (
            "## Chapter 1: Architecture\n\n"
            "Detailed theoretical explanation of the system architecture.\n\n"
            "```python\nclass Engine:\n    pass\n```\n\n"
            "Further mathematical analysis and conclusions."
        )
        extracted = textutil.extract_file_body(md_doc, "sections/01_arch.md", "markdown")
        self.assertIn("## Chapter 1: Architecture", extracted)
        self.assertIn("Detailed theoretical explanation", extracted)
        self.assertIn("class Engine:", extracted)
        self.assertIn("Further mathematical analysis", extracted)
        wrapped_md = f"```markdown\n{md_doc}\n```"
        extracted_w = textutil.extract_file_body(wrapped_md, "sections/01_arch.md", "markdown")
        self.assertEqual(extracted_w, md_doc)

        # Fix 2: files_digest never omits alphabetically-later files
        cfg = load_config(ARCH_CFG)
        ws = Workspace.create(Path(tempfile.mkdtemp(prefix="sf_ws_c2_")), "task")
        tms = make_tms("disjunctive")
        tools = ToolRepository(cfg, allow_quarantine=False)
        forge = ToolForge(cfg, ws, tms, tools)
        ctx = TaskContext(
            prompt="task", cfg=cfg, skills=SkillRepository(cfg.repo_dir, allow_quarantine=False),
            wf=load_workflow(cfg.repo_path(cfg.require("workflow"))), ws=ws, tms=tms, persist=None,
            rt=None, tools=tools, forge=forge, t0=time.perf_counter(), deadline=time.perf_counter() + 600,
        )
        for name in ("audio.js", "index.html", "logic.js", "main.js", "renderer.js", "style.css"):
            body = "var x = 1;\n" * 250 if name.endswith(".js") else ("body {}\n" if name.endswith(".css") else "<!DOCTYPE html><html><body><script src='main.js'></script></body></html>\n")
            forge.write_file(name, body)
        digest = ctx.files_digest(max_total=10000)
        self.assertNotIn("(omitted: context limit)", digest)
        for name in ("audio.js", "index.html", "logic.js", "main.js", "renderer.js", "style.css"):
            self.assertIn(f"### `{name}`", digest)

        # Fix 3: validate_plan preserves 2-level DAG for code-writer and maps repair step IDs
        raw_2lvl = {
            "deliverable": "files",
            "summary": "app",
            "contract": "shared contract",
            "steps": [
                {"id": "s1", "action": "skill", "skill": "code-writer", "inputs": {"goal": "logic"}, "writes": ["logic.js"]},
                {"id": "s2", "action": "skill", "skill": "code-writer", "inputs": {"goal": "renderer"}, "writes": ["renderer.js"]},
                {"id": "s3", "action": "skill", "skill": "code-writer", "inputs": {"goal": "main"}, "writes": ["main.js"], "depends_on": ["s1", "s2"]},
                {"id": "s4", "action": "skill", "skill": "code-writer", "inputs": {"goal": "html"}, "writes": ["index.html"], "depends_on": ["s1", "s2"]},
            ],
        }
        plan2, errs2 = validate_plan(raw_2lvl, ctx, mode="create")
        self.assertEqual(errs2, [])
        levels2 = [[s["id"] for s in lv] for lv in dependency_levels(plan2["steps"])]
        self.assertEqual(levels2, [["s1", "s2"], ["s3", "s4"]])

        raw_rep = {
            "deliverable": "files",
            "steps": [
                {"id": "s1", "action": "skill", "skill": "code-writer", "inputs": {"goal": "fix logic"}, "writes": ["logic.js"]},
                {"id": "s3", "action": "skill", "skill": "code-writer", "inputs": {"goal": "fix main"}, "writes": ["main.js"], "depends_on": ["s1"]},
            ],
        }
        ctx.iteration = 1
        plan_r, errs_r = validate_plan(raw_rep, ctx, mode="repair", existing_ids={"s1", "s2", "s3", "s4"})
        self.assertEqual(errs_r, [])
        self.assertEqual(plan_r["steps"][1]["depends_on"], ["r1_s1"])

        # Fix 4b: write_file refuses to overwrite a syntax_ok file with syntax-invalid code
        bad_write = forge.write_file("main.js", "function broken( {\n")
        self.assertFalse(bad_write["ok"])
        self.assertTrue(bad_write.get("rejected_overwrite"))
        self.assertIn("var x = 1;", (ws.project / "main.js").read_text(encoding="utf-8"))

        # Fix 5: run_python_project runs tests in tests/test_*.py without tests/__init__.py
        py_root = Path(tempfile.mkdtemp(prefix="sf_py_subdir_"))
        (py_root / "mod.py").write_text("def inc(x):\n    return x + 1\n", encoding="utf-8")
        (py_root / "tests").mkdir()
        (py_root / "tests" / "test_mod.py").write_text(
            "import unittest\nfrom mod import inc\nclass T(unittest.TestCase):\n    def test_inc(self):\n        self.assertEqual(inc(2), 3)\n",
            encoding="utf-8",
        )
        py_res = run_python_project(py_root)
        self.assertTrue(py_res["ok"], py_res)
        self.assertEqual(py_res["stage"], "tests")

        # Fix 6: assemble_files appends Self-Contained HTML Bundle while parse_files_from_response keeps modular files
        ctx.plan = plan2
        tr = TaskRun(ctx)
        assembled = tr.assemble_files({"template": {"tree_title": "### Project tree"}})
        self.assertIn("### Self-Contained HTML Bundle (all project files inlined)", assembled)
        parsed_files = parse_files_from_response(assembled)
        self.assertIn("index.html", parsed_files)
        self.assertIn("main.js", parsed_files)
        self.assertEqual(len(parsed_files), 6)


if __name__ == "__main__":
    unittest.main()
