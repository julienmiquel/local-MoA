"""ToolForge sanitization, part 2 (no GPU, no LLM): the ablation flags are honoured by the legacy flow AND the
U-Space gated flow (fake LLM), runtime synthesis is never persisted by default, every intervention is traced, the
forge CLI works in dry-run and with a fake `query_fn` (forge provenance), and the registries/configs are wired to the
sanitized forge registry (review 2026-10-24 §3.1, §3.3, §5 points 3-4)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from unittest import mock

from local_llm_adk.architectures import toolforge_registry as tf
from local_llm_adk.architectures import uspace_combinatorial_hybrid_moa as uch
from local_llm_adk.architectures import uspace_toolforge_hybrid_moa as uth
from local_llm_adk.architectures.uspace_gate import LLMCall

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_TAG = "audit-snapshot-2026-10-24"
FORGE_REGISTRY_REL = "output/tool_registry/2026-10-24_1506_forge_tools_registry.json"
QUARANTINE_REL = "output/tool_registry/2026-10-24_1514_generalist_tools_registry_quarantine.json"
LEGACY_REL = "output/tool_registry/2026-10-21_1408_generalist_tools_registry.json"
ANCHOR = "gemma4:26b-a4b"
PEERS = ["unit-peer-a:1b", "unit-peer-b:1b"]
PROMPT = "Unit-test request: how many days remain until the end of the current month?"

TOOL_CODE = '''import datetime

TOOL_META = {"tool_id": "unit_runtime_clock", "name": "unit_runtime_clock", "description": "runtime calendar arithmetic", "gap_type": "epistemic_capability_refusal", "capability_tags": ["runtime"]}


def can_handle(prompt, draft):
    return bool(prompt.strip())


def execute_tool(prompt, draft):
    words = len(prompt.split())
    if words == 0:
        return {"status": "skipped", "output": "empty request", "direct_answer": ""}
    day = datetime.date(2026, 1, 2)
    return {"status": "ok", "output": day.isoformat(), "direct_answer": "Computed with the runtime calendar: " + day.isoformat() + " (" + str(words) + " words)."}
'''
TOOL_RESPONSE = "```python\n" + TOOL_CODE + "```"
TOOL_SHA = tf.sha256_text(tf.extract_outer_code_block(TOOL_RESPONSE))

REFUSAL = "I don't have access to real-time information such as today's date, so I cannot compute this for you."
DUP_URLS = (
    "See https://example.org/doc and https://example.org/doc and https://example.org/doc for the complete "
    "explanation of the requested topic, with all the relevant details included there."
)
CUTOFF = "Here is the implementation:\n\n```python\ndef add(a, b):\n    return a + b\n"
AST_BAD = "Here is the code:\n\n```python\ndef broken(:\n    return 1\n```\n\nThis function returns one."
HEALED = "Here is the code:\n\n```python\ndef broken():\n    return 1\n```\n\nThis function returns one."
PEER_TEXT = (
    "The month ends on its last calendar day; subtract the current day number from the number of days in the "
    "month to obtain the remaining days, for example 31 minus 2 gives 29 days."
)


class FakeLLM:
    """Fake of both LLM entry points: `_query_model_live` (legacy flow, ToolForge synthesis) and `_call_llm` (gated)."""

    def __init__(self, anchor_text: str) -> None:
        self.anchor_text = anchor_text
        self.calls: List[Tuple[str, str]] = []

    def _answer(self, model: str, system_prompt: str) -> Tuple[str, str]:
        if system_prompt == tf._TOOLFORGE_SYNTHESIS_SYSTEM_PROMPT:
            return "synthesis", TOOL_RESPONSE
        if model == ANCHOR:
            return "anchor", self.anchor_text
        return "peer", PEER_TEXT

    def query(self, model_name: str, prompt: str, system_prompt: str, temperature: float, max_tokens: int,
              agent_name: str = "", attach_toolforge_tool: bool = False) -> Tuple[str, float, int, bool]:
        kind, text = self._answer(model_name, system_prompt)
        self.calls.append((kind, model_name))
        return text, 0.01, max(1, len(text.split())), False

    def call_llm(self, role: str, model_name: str, user_prompt: str, instruction: str, temperature: float,
                 max_tokens: int, guard: bool = False, allow_external: bool = True, app_name: str = "") -> LLMCall:
        kind, text = self._answer(model_name, instruction)
        self.calls.append((kind, model_name))
        return LLMCall(role=role, model=model_name, text=text, latency_s=0.01,
                       tokens=max(1, len(text.split())), backend_fallback=False)

    def kinds(self) -> List[str]:
        return [k for k, _ in self.calls]


def _fake_query_fn(calls: List[str]) -> Callable[[str, str, str, float, int], Tuple[str, float, int, bool]]:
    def fn(model_name: str, prompt: str, system_prompt: str, temperature: float, max_tokens: int):
        calls.append(prompt)
        return TOOL_RESPONSE, 0.01, 42, False

    return fn


def _empty_forge_registry(path: Path) -> bytes:
    path.write_text(json.dumps({"registry_kind": "forge", "registry_version": "2.0", "tools": []}), encoding="utf-8")
    return path.read_bytes()


class _Harness(unittest.TestCase):
    """Temporary forge registry + interventions trace; no model availability check, no gate trace written."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.registry = self.tmp / "forge_registry.json"
        self.registry_bytes = _empty_forge_registry(self.registry)
        self.trace = self.tmp / "interventions.jsonl"
        for patcher in (
            mock.patch.dict(os.environ, {tf.INTERVENTION_TRACE_ENV: str(self.trace), "USPACE_GATE_TRACE_TAG": "unit_ablation"}),
            mock.patch.object(uth, "_model_is_installed", return_value=True),
            mock.patch.object(uth, "_write_gate_trace", lambda record: None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def interventions(self, component: str = "") -> List[Dict[str, Any]]:
        if not self.trace.exists():
            return []
        rows = [json.loads(line) for line in self.trace.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in rows if not component or r["component"] == component]

    def run_hybrid(self, anchor_text: str, gated: bool, **flags: Any):
        fake = FakeLLM(anchor_text)
        arch = uth.USpaceToolForgeHybridMoA()
        arch._query_model_live = fake.query
        arch._call_llm = fake.call_llm
        arch._lookup_member_spool = lambda *a, **k: None
        arch._wikipedia_grounding = lambda prompt, planner_model: None
        cont_calls: List[str] = []
        heal_calls: List[str] = []

        def fake_continuation(anchor_model, prompt, anchor_text, peer_tail, temperature, continuation_max_tokens,
                              use_cache=True):
            cont_calls.append(anchor_model)
            return anchor_text + "\n```\nDone.", 0.01, 5, False, False

        def fake_heal(**kwargs: Any) -> Dict[str, Any]:
            heal_calls.append(str(kwargs.get("draft_text", "")))
            return {
                "healed": True, "source": "unit_healer", "tool_id": "unit_healer", "text": HEALED,
                "before_audit": {"defect_count": 1, "languages_checked": ["python"]},
                "after_audit": {"defect_count": 0, "languages_checked": ["python"]},
                "latency_s": 0.0, "added_tokens": 0, "selected_peer_model": None, "toolforge_code_sha256": None,
            }

        arch._run_seamless_continuation = fake_continuation
        arch._heal_polyglot_ast_defects = fake_heal
        variant: Dict[str, Any] = {
            "uspace_gate": {"enabled": bool(gated)},
            "members": [ANCHOR] + PEERS,
            "disable_spools": True,
            "disable_remediation_cache": True,
            "tool_registry_path": str(self.registry),
            "allow_on_the_fly_synthesis": True,
            "allow_live_llm_healer": False,
            "toolforge_persist": False,
            "disable_c1": False,
            "disable_c2": False,
            "disable_c3": False,
            "disable_ast": False,
        }
        variant.update(flags)
        out = arch.execute(PROMPT, variant=variant)
        return out, fake, cont_calls, heal_calls


class FixtureSanityTests(unittest.TestCase):
    def test_fixture_texts_trigger_the_intended_detectors(self) -> None:
        self.assertEqual(uth.detect_pure_output_defect(DUP_URLS), "duplicate_urls")
        self.assertEqual(tf.detect_capability_gap(DUP_URLS), "")
        self.assertEqual(tf.detect_capability_gap(REFUSAL), "epistemic_capability_refusal")
        self.assertEqual(uth.detect_pure_output_defect(REFUSAL), "")
        self.assertEqual(uth.detect_horizon_cutoff(CUTOFF, 20, ceiling_threshold=1585), "unclosed_code_fence")
        self.assertEqual(tf.detect_capability_gap(CUTOFF), "")
        self.assertEqual(tf.detect_capability_gap(AST_BAD), "python_ast_syntax_defect")
        self.assertEqual(tf.detect_capability_gap(HEALED), "")
        self.assertEqual(uth.detect_pure_output_defect(PEER_TEXT) + tf.detect_capability_gap(PEER_TEXT), "")
        self.assertEqual(uch.detect_structural_defect(DUP_URLS), "duplicate_urls")
        self.assertEqual(uch.detect_structural_defect(REFUSAL), "access_negation_refusal")
        self.assertEqual(uch.detect_mid_cutoff(CUTOFF, 20, ceiling_threshold=1585), "unclosed_code_fence")
        self.assertEqual(tf.partition_of_prompt(PROMPT), tf.EVAL_RUNTIME_PARTITION)


class LegacyFlowAblationTests(_Harness):
    def test_c1_peer_swap_and_disable_c1(self) -> None:
        out, fake, _, _ = self.run_hybrid(DUP_URLS, gated=False)
        self.assertIn("peer", fake.kinds())
        self.assertTrue(out.metadata["combinatorial_regime"].startswith("C1_DEFECT_SWAP:duplicate_urls"))
        self.assertEqual(out.final_text, PEER_TEXT)
        recs = self.interventions("C1_defect_swap")
        self.assertEqual(len(recs), 1)
        self.assertTrue({"trace_tag", "prompt_sha1", "component", "pre_text", "post_text", "ts"} <= set(recs[0]))
        self.assertEqual((recs[0]["pre_text"], recs[0]["post_text"]), (DUP_URLS, PEER_TEXT))
        self.assertEqual(recs[0]["prompt_sha1"], tf.sha1_text(PROMPT))
        self.assertEqual(recs[0]["trace_tag"], "unit_ablation")

        out2, fake2, _, _ = self.run_hybrid(DUP_URLS, gated=False, disable_c1=True)
        self.assertEqual(fake2.kinds(), ["anchor"])  # a disabled component triggers no peer call at all
        self.assertEqual(out2.metadata["combinatorial_regime"], "C0_FAST_PATH_ANCHOR")
        self.assertEqual(out2.final_text, DUP_URLS)
        self.assertTrue(out2.metadata["ablations"]["disable_c1"])
        self.assertEqual(len(self.interventions("C1_defect_swap")), 1)

    def test_c2_continuation_and_disable_c2(self) -> None:
        out, _, cont, _ = self.run_hybrid(CUTOFF, gated=False)
        self.assertEqual(len(cont), 1)
        self.assertTrue(out.metadata["combinatorial_regime"].startswith("C2_PREFIX_CONTINUATION:unclosed_code_fence"))
        self.assertEqual(len(self.interventions("C2_prefix_continuation")), 1)

        out2, fake2, cont2, _ = self.run_hybrid(CUTOFF, gated=False, disable_c2=True)
        self.assertEqual(cont2, [])
        self.assertEqual(fake2.kinds(), ["anchor"])
        self.assertEqual(out2.final_text, CUTOFF)
        self.assertEqual(len(self.interventions("C2_prefix_continuation")), 1)

    def test_c3_runtime_synthesis_is_ephemeral_and_disable_c3(self) -> None:
        out, fake, _, _ = self.run_hybrid(REFUSAL, gated=False)
        self.assertIn("synthesis", fake.kinds())
        self.assertNotIn("peer", fake.kinds())
        meta = out.metadata["toolforge"]
        self.assertEqual(meta["code_sha256"], TOOL_SHA)
        self.assertFalse(meta["persisted"])
        self.assertEqual(meta["provenance_partition"], tf.EVAL_RUNTIME_PARTITION)
        self.assertTrue(out.metadata["combinatorial_regime"].startswith("C3_TOOLFORGE:on_the_fly_synthesized_ephemeral"))
        self.assertTrue(out.final_text.startswith("Computed with the runtime calendar"))  # tool answer used as-is
        self.assertEqual(self.registry.read_bytes(), self.registry_bytes)  # never written during an evaluation
        recs = self.interventions("C3_toolforge")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["extra"]["code_sha256"], TOOL_SHA)

        out2, fake2, _, _ = self.run_hybrid(REFUSAL, gated=False, disable_c3=True)
        self.assertEqual(fake2.kinds(), ["anchor"])
        self.assertEqual(out2.final_text, REFUSAL)
        self.assertEqual(out2.metadata["toolforge"], {})
        self.assertTrue(out2.metadata["ablations"]["disable_c3"])

    def test_ast_stage_and_disable_ast(self) -> None:
        out, _, _, heal = self.run_hybrid(AST_BAD, gated=False)
        self.assertEqual(heal, [AST_BAD])
        self.assertEqual(out.final_text, HEALED)
        self.assertEqual(len(self.interventions("AST_heal")), 1)

        out2, _, _, heal2 = self.run_hybrid(AST_BAD, gated=False, disable_ast=True)
        self.assertEqual(heal2, [])
        self.assertEqual(out2.final_text, AST_BAD)
        self.assertEqual(out2.metadata["polyglot_ast"]["source"], "disabled_by_ablation")


class GatedFlowAblationTests(_Harness):
    def test_c1_peers_only_when_enabled(self) -> None:
        out, fake, _, _ = self.run_hybrid(DUP_URLS, gated=True)
        self.assertEqual(fake.kinds().count("peer"), 2)
        self.assertTrue(out.metadata["combinatorial_regime"].startswith("C1_DEFECT_SWAP:duplicate_urls"))
        self.assertEqual(out.final_text, PEER_TEXT)
        self.assertEqual(len(self.interventions("C1_defect_swap")), 1)

        out2, fake2, _, _ = self.run_hybrid(DUP_URLS, gated=True, disable_c1=True)
        self.assertEqual(fake2.kinds(), ["anchor"])
        self.assertEqual(out2.final_text, DUP_URLS)
        self.assertEqual(out2.metadata["combinatorial_regime"], "G0_ANCHOR_ACCEPTED")
        self.assertTrue(out2.metadata["ablations"]["disable_c1"])

    def test_c2_continuation_only_when_enabled(self) -> None:
        out, _, cont, _ = self.run_hybrid(CUTOFF, gated=True)
        self.assertEqual(len(cont), 1)
        self.assertTrue(out.metadata["combinatorial_regime"].startswith("C2_PREFIX_CONTINUATION:unclosed_code_fence"))
        self.assertEqual(len(self.interventions("C2_prefix_continuation")), 1)

        out2, _, cont2, _ = self.run_hybrid(CUTOFF, gated=True, disable_c2=True)
        self.assertEqual(cont2, [])
        self.assertEqual(out2.final_text, CUTOFF)

    def test_g1_toolforge_respects_disable_c3_and_is_ephemeral(self) -> None:
        out, fake, _, _ = self.run_hybrid(REFUSAL, gated=True)
        self.assertIn("synthesis", fake.kinds())
        self.assertTrue(out.metadata["combinatorial_regime"].startswith("G1_EXTERNAL:toolforge:"))
        self.assertEqual(out.metadata["toolforge"]["code_sha256"], TOOL_SHA)
        self.assertFalse(out.metadata["toolforge"]["persisted"])
        self.assertEqual(self.registry.read_bytes(), self.registry_bytes)
        self.assertEqual(len(self.interventions("G1_external")), 1)

        out2, fake2, _, _ = self.run_hybrid(REFUSAL, gated=True, disable_c3=True)
        self.assertNotIn("synthesis", fake2.kinds())
        self.assertEqual(out2.final_text, REFUSAL)
        self.assertEqual(out2.metadata["combinatorial_regime"], "G1_EXTERNAL:kept_anchor")
        self.assertEqual(len(self.interventions("G1_external")), 1)

    def test_ast_stage_respects_disable_ast(self) -> None:
        out, _, _, heal = self.run_hybrid(AST_BAD, gated=True)
        self.assertEqual(heal, [AST_BAD])
        self.assertEqual(out.final_text, HEALED)
        self.assertEqual(len(self.interventions("AST_heal")), 1)

        out2, _, _, heal2 = self.run_hybrid(AST_BAD, gated=True, disable_ast=True)
        self.assertEqual(heal2, [])
        self.assertEqual(out2.final_text, AST_BAD)


class CombinatorialAblationTests(_Harness):
    def run_comb(self, anchor_text: str, **flags: Any):
        fake = FakeLLM(anchor_text)
        arch = uch.USpaceCombinatorialHybridMoA()
        arch._query_model_live = fake.query
        arch._lookup_member_spool = lambda *a, **k: None
        cont_calls: List[str] = []

        def fake_continuation(anchor_model, prompt, anchor_text, peer_tail, temperature, continuation_max_tokens):
            cont_calls.append(anchor_model)
            return anchor_text + "\n```\nDone.", 0.01, 5, False, False

        arch._run_seamless_continuation = fake_continuation
        variant: Dict[str, Any] = {"members": [ANCHOR] + PEERS, "live_fallback_peer": PEERS[0],
                                   "disable_c1": False, "disable_c2": False}
        variant.update(flags)
        return arch.execute(PROMPT, variant=variant), fake, cont_calls

    def test_c1_c2_ablations_and_generic_access_negation(self) -> None:
        out, fake, _ = self.run_comb(DUP_URLS)
        self.assertIn("peer", fake.kinds())
        self.assertTrue(out.metadata["combinatorial_regime"].startswith("C1_DEFECT_SWAP:duplicate_urls"))
        self.assertEqual(len(self.interventions("C1_defect_swap")), 1)

        out2, fake2, _ = self.run_comb(DUP_URLS, disable_c1=True)
        self.assertEqual(fake2.kinds(), ["anchor"])
        self.assertEqual(out2.metadata["combinatorial_regime"], "C0_FAST_PATH_ANCHOR")
        self.assertEqual(out2.metadata["ablations"], {"disable_c1": True, "disable_c2": False})

        out3, _, cont3 = self.run_comb(CUTOFF)
        self.assertEqual(len(cont3), 1)
        self.assertTrue(out3.metadata["combinatorial_regime"].startswith("C2_PREFIX_CONTINUATION"))
        out4, fake4, cont4 = self.run_comb(CUTOFF, disable_c2=True)
        self.assertEqual(cont4, [])
        self.assertEqual(fake4.kinds(), ["anchor"])

        # the old `realtime_refusal` phrase list is replaced by the generic first-person access negation detector
        out5, _, _ = self.run_comb(REFUSAL)
        self.assertEqual(out5.metadata["defect_reason"], "access_negation_refusal")
        self.assertEqual(out5.final_text, PEER_TEXT)


class RuntimePersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.registry = Path(tmp.name) / "forge_registry.json"
        self.registry_bytes = _empty_forge_registry(self.registry)

    def test_runtime_synthesis_is_ephemeral_by_default(self) -> None:
        calls: List[str] = []
        reg = tf.ToolForgeRegistry(self.registry)
        info = reg.synthesize_on_the_fly(_fake_query_fn(calls), "unit-model", PROMPT, REFUSAL, "epistemic_capability_refusal")
        self.assertIsNotNone(info)
        self.assertEqual(len(calls), 1)
        self.assertFalse(info["persisted"])
        self.assertEqual(info["source"], "on_the_fly_synthesized_ephemeral")
        self.assertEqual(info["code_sha256"], TOOL_SHA)
        self.assertEqual(info["provenance"]["partition"], tf.EVAL_RUNTIME_PARTITION)
        self.assertEqual(self.registry.read_bytes(), self.registry_bytes)
        self.assertEqual(len(reg.ephemeral_tools), 1)
        self.assertEqual(tf.ToolForgeRegistry(self.registry).tools, [])

    def test_persist_is_refused_outside_the_forge_partition(self) -> None:
        reg = tf.ToolForgeRegistry(self.registry)
        info = reg.synthesize_on_the_fly(_fake_query_fn([]), "unit-model", PROMPT, REFUSAL,
                                         "epistemic_capability_refusal", persist=True)
        self.assertFalse(info["persisted"])
        self.assertEqual(info["persist_refused"], "partition_eval_runtime")
        self.assertEqual(self.registry.read_bytes(), self.registry_bytes)

    def test_persist_with_forge_provenance_writes_one_eligible_tool(self) -> None:
        reg = tf.ToolForgeRegistry(self.registry)
        ctx = {"trigger_item_id": "alpaca:9001", "partition": tf.FORGE_PARTITION, "source_run": "unit_run"}
        info = reg.synthesize_on_the_fly(_fake_query_fn([]), "unit-model", PROMPT, REFUSAL,
                                         "epistemic_capability_refusal", persist=True, provenance_context=ctx)
        self.assertTrue(info["persisted"])
        data = json.loads(self.registry.read_text(encoding="utf-8"))
        self.assertEqual(len(data["tools"]), 1)
        tool = data["tools"][0]
        self.assertEqual(tf.tool_ineligibility_reason(tool), "")
        self.assertEqual(tool["provenance"]["trigger_item_id"], "alpaca:9001")
        self.assertEqual(tool["provenance"]["prompt_version_sha256"], tf.synthesis_prompt_version_sha256())
        again = reg.synthesize_on_the_fly(_fake_query_fn([]), "unit-model", PROMPT, REFUSAL,
                                          "epistemic_capability_refusal", persist=True, provenance_context=ctx)
        self.assertEqual(again["source"], "on_the_fly_synthesized_duplicate")
        self.assertEqual(len(json.loads(self.registry.read_text(encoding="utf-8"))["tools"]), 1)

    def test_ineligibility_reasons(self) -> None:
        good = {"tool_id": "t", "python_code": TOOL_CODE,
                "provenance": tf.make_provenance("alpaca:9001", PROMPT, tf.FORGE_PARTITION, "unit_run", TOOL_CODE)}
        self.assertEqual(tf.tool_ineligibility_reason(good), "")
        self.assertEqual(tf.tool_ineligibility_reason({**good, "python_code": TOOL_CODE + "\n# edited\n"}),
                         "code_sha256_mismatch")
        self.assertEqual(tf.tool_ineligibility_reason({**good, "quarantined": True}), "quarantined")
        no_prov = {k: v for k, v in good.items() if k != "provenance"}
        self.assertEqual(tf.tool_ineligibility_reason(no_prov), "missing_provenance")
        partial = {**good, "provenance": {k: v for k, v in good["provenance"].items() if k != "source_run"}}
        self.assertEqual(tf.tool_ineligibility_reason(partial), "missing_provenance")
        dev = {**good, "provenance": {**good["provenance"], "partition": "dev42"}}
        self.assertEqual(tf.tool_ineligibility_reason(dev), "partition_dev42")

    def test_record_intervention_schema_and_never_raises(self) -> None:
        trace = self.registry.parent / "trace.jsonl"
        with mock.patch.dict(os.environ, {tf.INTERVENTION_TRACE_ENV: str(trace), "USPACE_GATE_TRACE_TAG": "unit_tag"}):
            tf.record_intervention("C2_prefix_continuation", PROMPT, "pre", "post", {"reason": "unit"})
        rec = json.loads(trace.read_text(encoding="utf-8").strip())
        self.assertEqual(rec["trace_tag"], "unit_tag")
        self.assertEqual(rec["prompt_sha1"], tf.sha1_text(PROMPT))
        self.assertEqual((rec["component"], rec["pre_text"], rec["post_text"]), ("C2_prefix_continuation", "pre", "post"))
        self.assertIn("ts", rec)
        with mock.patch.dict(os.environ, {tf.INTERVENTION_TRACE_ENV: str(self.registry.parent)}):
            tf.record_intervention("C1_defect_swap", PROMPT, "a", "b")  # unwritable target: silently ignored


class ForgeCliTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.runs = self.tmp / "moa_runs"
        run_dir = self.runs / "unit_source_run"
        run_dir.mkdir(parents=True)
        self.p_forge = "Unit forge item: what is the date of the first Monday of next month?"
        self.p_ok = "Unit forge item: summarise the benefits of unit testing."
        self.p_out = "Unit item outside the forge partition: what time is it now?"
        rows = [
            {"id": "alpaca:9001", "instruction": self.p_forge, "response": REFUSAL},
            {"id": "alpaca:9002", "instruction": self.p_ok, "response": PEER_TEXT},
            {"id": "alpaca:9003", "instruction": self.p_out, "response": REFUSAL},
        ]
        (run_dir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        self.partition = self.tmp / "forge_partition_ids.json"
        self.partition.write_text(json.dumps({
            "ids": ["alpaca:9001", "alpaca:9002"],
            "prompt_sha1": {"alpaca:9001": tf.sha1_text(self.p_forge), "alpaca:9002": tf.sha1_text(self.p_ok)},
        }), encoding="utf-8")
        self.registry = self.tmp / "forge_registry.json"

    def forge(self, query_fn: Callable[..., Any], dry_run: bool = False, log_name: str = "log.json") -> Dict[str, Any]:
        return tf.run_forge(self.registry, "unit_source_run", dry_run=dry_run, query_fn=query_fn,
                            partition_path=self.partition, runs_dir=self.runs, log_path=self.tmp / log_name,
                            out=io.StringIO())

    def test_dry_run_lists_jobs_without_llm_call_or_write(self) -> None:
        def must_not_be_called(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("the forge dry-run must not call the LLM")

        buf = io.StringIO()
        summary = tf.run_forge(self.registry, "unit_source_run", dry_run=True, query_fn=must_not_be_called,
                               partition_path=self.partition, runs_dir=self.runs, log_path=self.tmp / "log.json",
                               out=buf)
        self.assertEqual([j["item_id"] for j in summary["jobs"]], ["alpaca:9001"])  # 9003 is outside the partition
        self.assertEqual(summary["jobs"][0]["action"], "synthesize")
        self.assertEqual(summary["jobs"][0]["gap_type"], "epistemic_capability_refusal")
        self.assertNotIn("prompt", summary["jobs"][0])
        self.assertEqual(summary["stats"]["forge_ids"], 2)
        self.assertEqual(summary["stats"]["scanned"], 2)
        self.assertEqual(summary["stats"]["gaps_detected"], {"epistemic_capability_refusal": 1})
        self.assertIn("[forge][dry-run] would synthesize: item=alpaca:9001", buf.getvalue())
        self.assertFalse(self.registry.exists())
        self.assertFalse((self.tmp / "log.json").exists())

    def test_forge_with_fake_query_fn_registers_with_forge_provenance_then_reuses(self) -> None:
        calls: List[str] = []
        first = self.forge(_fake_query_fn(calls))
        self.assertEqual(len(calls), 1)
        self.assertEqual(first["registered_tools"], 1)
        self.assertEqual(first["results"][0]["action"], "registered")
        data = json.loads(self.registry.read_text(encoding="utf-8"))
        self.assertEqual(data["registry_kind"], "forge")
        tool = data["tools"][0]
        prov = tool["provenance"]
        self.assertTrue(set(tf.PROVENANCE_KEYS) <= set(prov))
        self.assertEqual(prov["partition"], tf.FORGE_PARTITION)
        self.assertEqual(prov["trigger_item_id"], "alpaca:9001")
        self.assertEqual(prov["trigger_prompt_sha1"], tf.sha1_text(self.p_forge))
        self.assertEqual(prov["source_run"], "unit_source_run")
        self.assertEqual(prov["code_sha256"], TOOL_SHA)
        self.assertEqual(tool["code_sha256"], TOOL_SHA)
        self.assertEqual(prov["prompt_version_sha256"], tf.synthesis_prompt_version_sha256())
        self.assertEqual(tf.tool_ineligibility_reason(tool), "")
        self.assertNotIn(self.p_out, json.dumps(data))
        log = json.loads((self.tmp / "log.json").read_text(encoding="utf-8"))
        self.assertEqual(log["results"][0]["action"], "registered")

        second = self.forge(_fake_query_fn(calls), log_name="log2.json")
        self.assertEqual(len(calls), 1)  # the eligible forge tool already covers the item: no new synthesis
        self.assertEqual(second["results"][0]["action"], "reused")
        self.assertEqual(len(json.loads(self.registry.read_text(encoding="utf-8"))["tools"]), 1)

    def test_cli_dry_run_on_real_source_run(self) -> None:
        run = "n7_monogemma4_e2_devall"
        if not (ROOT / "output" / "moa_runs" / run / "responses.jsonl").exists():
            self.skipTest(f"source run {run} not available")
        target = self.tmp / "cli_registry.json"
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            rc = tf.main(["forge", "--registry", str(target), "--source-run", run, "--dry-run"])
        self.assertEqual(rc, 0)
        brief = json.loads(out.getvalue()[out.getvalue().index("{\n"):])
        self.assertTrue(brief["dry_run"])
        self.assertEqual(brief["stats"]["forge_ids"], 346)
        self.assertEqual(brief["stats"]["prompt_sha1_mismatch"], 0)
        self.assertFalse(target.exists())


class RegistryWiringTests(unittest.TestCase):
    def test_configs_point_to_the_forge_registry_without_persistence(self) -> None:
        cfg_dir = ROOT / "local_llm_adk" / "architectures" / "configs"
        for tag in ("topo_uspace_toolforge_hybrid", "topo_adk_uspace_toolforge_hybrid",
                    "topo_adk_uspace_toolforge_hybrid_v2"):
            cfg = json.loads((cfg_dir / f"{tag}.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["tool_registry_path"], FORGE_REGISTRY_REL, tag)
            self.assertIs(cfg["toolforge_persist"], False, tag)
            for key in ("disable_c1", "disable_c2", "disable_c3", "disable_ast"):
                self.assertIs(cfg[key], False, f"{tag}:{key}")
        comb = json.loads((cfg_dir / "topo_uspace_combinatorial_hybrid.json").read_text(encoding="utf-8"))
        self.assertEqual(comb["tool_registry_path"], FORGE_REGISTRY_REL)
        self.assertIs(comb["disable_c1"], False)
        self.assertIs(comb["disable_c2"], False)
        self.assertEqual(tf.default_registry_path(), ROOT / FORGE_REGISTRY_REL)

    def test_forge_registry_quarantine_and_untouched_legacy_file(self) -> None:
        forge = json.loads((ROOT / FORGE_REGISTRY_REL).read_text(encoding="utf-8"))
        self.assertEqual(forge["registry_kind"], "forge")
        self.assertEqual(forge["partition_file"], "data/forge_partition_ids.json")
        self.assertTrue(all(tf.tool_ineligibility_reason(t) == "" for t in forge["tools"]))
        quarantine = json.loads((ROOT / QUARANTINE_REL).read_text(encoding="utf-8"))
        self.assertEqual(len(quarantine["tools"]), 3)
        for tool in quarantine["tools"]:
            self.assertTrue(tool.get("quarantined"))
            self.assertTrue(tool.get("quarantine_reason"))
            self.assertEqual(tf.tool_ineligibility_reason(tool), "quarantined")
        legacy = tf.ToolForgeRegistry(ROOT / LEGACY_REL)
        self.assertEqual(legacy.eligible_tools(), [])  # no provenance: never used by the lookup
        try:
            snap = subprocess.run(["git", "show", f"{SNAPSHOT_TAG}:{LEGACY_REL}"], cwd=ROOT, capture_output=True,
                                  check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("git or snapshot tag unavailable")
        self.assertEqual(snap, (ROOT / LEGACY_REL).read_bytes())


if __name__ == "__main__":
    unittest.main()
