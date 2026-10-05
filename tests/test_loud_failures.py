"""Échecs bruyants (rapport 2026-09-27_analyse_architectures_moa_configs §4.2 reco 1) + scan JSON de leak_scan (reco 5).

Aucun appel réseau / modèle : Ollama est simulé via le cache `_OLLAMA_TAGS_CACHE`, les backends via mock.
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / ".agents/skills/moa-scientific-rigor/scripts"))

from local_llm_adk.inference import llama_server_manager as lsm  # noqa: E402
from local_llm_adk.architectures import base_architecture as ba  # noqa: E402
from local_llm_adk.architectures.engines import declarative_moa_engine as dme  # noqa: E402


def _fake_ollama(names):
    lsm._OLLAMA_TAGS_CACHE.update(t=time.time() + 3600, names=set(names) if names is not None else None)


class ModelResolutionTests(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        os.environ.pop("MOA_STRICT_MODELS", None)
        os.environ.pop("MOA_BACKEND", None)

    def tearDown(self):
        self._env.stop()
        lsm._OLLAMA_TAGS_CACHE.update(t=0.0, names=None)

    def test_native_model(self):
        r = lsm.resolve_model("qwen2.5:3b")
        self.assertEqual(r["status"], "native")
        self.assertEqual(r["gguf_id"], "qwen2.5_3b")

    def test_unknown_model_is_default_or_fuzzy(self):
        self.assertEqual(lsm.resolve_model("phi4:14b")["status"], "default")
        self.assertEqual(lsm.resolve_model("deepseek-r1:14b")["status"], "fuzzy")

    def test_strict_raises_when_absent_everywhere(self):
        _fake_ollama({"qwen2.5:3b"})
        os.environ["MOA_STRICT_MODELS"] = "1"
        with self.assertRaises(lsm.ModelUnavailableError):
            lsm.enforce_model_available("phi4:14b")

    def test_strict_accepts_ollama_native_only_in_legacy_auto(self):
        _fake_ollama({"phi4:14b", "qwen2.5:3b"})
        os.environ["MOA_STRICT_MODELS"] = "1"
        with self.assertRaises(lsm.ModelUnavailableError):   # défaut llama-server : Ollama n'exécute rien
            lsm.enforce_model_available("phi4:14b")
        os.environ["MOA_BACKEND"] = "auto"
        r = lsm.enforce_model_available("phi4:14b")
        self.assertTrue(r["ollama_native"])
        self.assertFalse(r["llama_server_native"])

    def test_default_backend_is_llama_server(self):
        self.assertEqual(lsm.backend_mode(), "llama-server")
        fake = {"response": "ok", "wall_time_s": 0.1}
        with mock.patch("local_llm_adk.architectures.google_adk_supreme_moa.query_local_fast_ollama") as qo, \
                mock.patch.object(lsm, "query_llama_server", return_value=fake):
            r = ba.query_local_ollama("qwen2.5:3b", "hi", max_tokens=4)
        qo.assert_not_called()
        self.assertEqual(r["backend"], "llama-server")

    def test_non_strict_never_raises(self):
        _fake_ollama(None)
        r = lsm.enforce_model_available("marco-o1:7b")
        self.assertFalse(r["available_native"])
        self.assertIn("marco-o1:7b", lsm.MODEL_RESOLUTIONS)

    def test_query_tags_backend_and_resolution(self):
        _fake_ollama({"qwen2.5:3b"})
        os.environ["MOA_BACKEND"] = "auto"   # routage historique Ollama → llama-server
        fake = {"response": "ok", "wall_time_s": 0.1, "eval_count": 1}
        with mock.patch("local_llm_adk.architectures.google_adk_supreme_moa.query_local_fast_ollama", return_value=fake):
            r = ba.query_local_ollama("qwen2.5:3b", "hi", max_tokens=4)
        self.assertEqual(r["backend"], "ollama")
        self.assertEqual(r["model_resolution"]["served"], "qwen2.5:3b")
        self.assertFalse(r["model_resolution"]["substituted"])

    def test_query_llama_server_substitution_flagged(self):
        _fake_ollama(set())
        os.environ["MOA_BACKEND"] = "llama-server"
        fake = {"response": "ok", "wall_time_s": 0.1}
        with mock.patch.object(lsm, "query_llama_server", return_value=fake):
            r = ba.query_local_ollama("qwen2.5-coder:7b", "hi", max_tokens=4)
        self.assertEqual(r["backend"], "llama-server")
        self.assertTrue(r["model_resolution"]["substituted"])
        self.assertEqual(r["model_resolution"]["status"], "fuzzy")

    def test_query_strict_raises_before_any_call(self):
        _fake_ollama(set())
        os.environ["MOA_STRICT_MODELS"] = "1"
        with mock.patch.object(lsm, "query_llama_server") as q:
            with self.assertRaises(lsm.ModelUnavailableError):
                ba.query_local_ollama("mistral-small:24b", "hi")
            q.assert_not_called()

    def test_diffusion_fallback_is_flagged(self):
        with mock.patch("os.path.exists", return_value=False):
            r = ba.query_local_ollama("diffusion_gemma", "hi")
        self.assertTrue(r["backend_fallback"])
        self.assertEqual(r["backend"], "none")
        self.assertFalse(r["cache_hit"])


class LayerAuditTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("MOA_STRICT_LAYERS", None)

    def test_degenerate_config(self):
        a = dme.audit_layers({"layers": {"hypergraph_builder": {}, "pruner": {}}})
        self.assertTrue(a["degenerate"])
        self.assertEqual(a["unrecognized_layers"], ["hypergraph_builder", "pruner"])

    def test_clean_config(self):
        a = dme.audit_layers({"layers": {"proposers": [], "synthesizer": {}}})
        self.assertFalse(a["degenerate"])
        self.assertEqual(a["unrecognized_layers"], [])
        self.assertEqual(a["effective_stages"], ["proposers", "synthesizer"])

    def test_strict_layers_raise(self):
        eng = dme.DeclarativeMoAEngine({"topology_id": "t_bad", "layers": {"unknown_layer": {}}})
        os.environ["MOA_STRICT_LAYERS"] = "1"
        with self.assertRaises(ValueError):
            eng.layer_audit()
        os.environ["MOA_STRICT_LAYERS"] = "0"
        self.assertTrue(eng.layer_audit()["degenerate"])


class LeakScanJsonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import leak_scan
        cls.L = leak_scan
        cls.idx = leak_scan.CorpusIndex(leak_scan.load_corpus(), leak_scan.load_fingerprints())
        can = json.loads((REPO / ".agents/skills/moa-bench-harness/resources/canonical_suites.json").read_text())
        cls.canon_prompt = next(it for it in can["canonical_8"] if it.get("id") == "system_arch_zero_downtime")["prompt"]

    def _scan(self, cfg):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.json"
            p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            return self.L.scan_json_file(p, self.idx)

    def test_clean_config_has_no_finding(self):
        fs = self._scan({"topology_id": "x", "layers": {"synthesizer": {
            "system_prompt": "You are a careful assistant. Answer in the language of the request."}}})
        self.assertEqual([f for f in fs if f.severity in ("CRITICAL", "HIGH")], [])

    def test_answer_value_is_critical(self):
        fs = self._scan({"layers": {"synthesizer": {"system_prompt": "Remember: the new altitude gives 30589 km."}}})
        self.assertTrue(any(f.rule == "R1_ANSWER_VALUE" and f.severity == "CRITICAL" for f in fs))
        self.assertTrue(any("layers.synthesizer.system_prompt" in f.message for f in fs))

    def test_prompt_copy_is_high(self):
        fs = self._scan({"few_shot": [{"user": self.canon_prompt, "assistant": "..."}]})
        self.assertTrue(any(f.rule == "R3_PROMPT_COPY" for f in fs))

    def test_gold_key_and_self_score(self):
        fs = self._scan({"expected_output": "x", "quality_score": 98})
        rules = {f.rule for f in fs}
        self.assertIn("R6_GOLD_FIELD_IN_CONFIG", rules)
        self.assertIn("R5_SELF_SCORE", rules)

    def test_suppression(self):
        fs = self._scan({"expected_output": "x",
                         "_leak_scan_ok": {"expected_output": "champ documentaire relu, jamais transmis au modèle"}})
        self.assertTrue(all(f.suppressed for f in fs if f.rule == "R6_GOLD_FIELD_IN_CONFIG"))

    def test_configs_dir_is_scanned_by_default(self):
        files = list(self.L.iter_json(["local_llm_adk"]))
        self.assertTrue(files)
        self.assertTrue(all("architectures/configs" in str(f) for f in files))


if __name__ == "__main__":
    unittest.main()
