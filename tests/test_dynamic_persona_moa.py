"""Tests hors-ligne (LLM simulé) de topo_dynamic_persona_moa — H-20260927-01."""
import unittest
from unittest import mock

from local_llm_adk.architectures import dynamic_persona_moa as dp
from local_llm_adk.architectures.registry import get_architecture


def _fake_llm(calls):
    def fake(model, prompt, system_prompt="", temp=0.2, max_tokens=400):
        calls.append({"model": model, "prompt": prompt, "system": system_prompt, "temp": temp, "max_tokens": max_tokens})
        if "expert panels" in system_prompt:
            return {"response": "1. Nutritionist | balanced meal composition\n2. **Chef** | quick cooking techniques\n3. Extra | x"}
        if "final editor" in system_prompt:
            return {"response": "FINAL ANSWER"}
        return {"response": f"proposal {len(calls)}"}
    return fake


class ParsePersonasTest(unittest.TestCase):
    def test_formats(self):
        txt = "Here are experts:\n1. Historian | context of the event\n- ROLE: Economist | FOCUS: costs\n* Historian | dup\nno pipe line"
        p = dp.parse_personas(txt, 3)
        self.assertEqual([x["role"] for x in p], ["Historian", "Economist"])
        self.assertEqual(p[1]["focus"], "costs")

    def test_limit(self):
        self.assertEqual(len(dp.parse_personas("A | a\nB | b\nC | c", 2)), 2)


class ExecuteTest(unittest.TestCase):
    def _run(self, variant=None):
        calls = []
        with mock.patch.object(dp, "query_local_ollama", side_effect=_fake_llm(calls)):
            arch = get_architecture("topo_dynamic_persona_moa")
            out = arch.execute("How do I cook a healthy dinner fast?", variant=variant or {})
        return out, calls

    def test_dynamic(self):
        out, calls = self._run()
        self.assertEqual(out.final_text, "FINAL ANSWER")
        self.assertEqual(len(calls), 5)  # générateur + 2 personas + 1 neutre + agrégateur
        systems = [c["system"] for c in calls[1:4]]
        self.assertIn("You are Nutritionist", systems[0])
        self.assertIn("You are Chef", systems[1])
        self.assertTrue(systems[2].startswith("You are a helpful, accurate assistant"))
        self.assertEqual(out.metadata["persona_fallbacks"], 0)

    def test_controls_same_proposer_compute(self):
        for mode in ("none", "static"):
            out, calls = self._run({"persona_mode": mode})
            props = [c for c in calls if "final editor" not in c["system"] and "expert panels" not in c["system"]]
            self.assertEqual(len(props), 3, mode)
            self.assertEqual({(c["model"], c["temp"], c["max_tokens"]) for c in props}, {("qwen2.5:3b", 0.5, 600)})
            self.assertFalse(any("expert panels" in c["system"] for c in calls), mode)

    def test_generator_sees_only_instruction(self):
        _, calls = self._run()
        self.assertIn("How do I cook a healthy dinner fast?", calls[0]["prompt"])

    def test_parse_failure_uses_marked_fallback(self):
        calls = []

        def fake(model, prompt, system_prompt="", temp=0.2, max_tokens=400):
            calls.append(system_prompt)
            return {"response": "garbage without pipes"} if "expert panels" in system_prompt else {"response": "ok"}
        with mock.patch.object(dp, "query_local_ollama", side_effect=fake):
            out = get_architecture("topo_dynamic_persona_moa").execute("Q?")
        self.assertEqual(out.metadata["persona_fallbacks"], 2)

    def test_backend_fallback_flagged(self):
        with mock.patch.object(dp, "query_local_ollama", return_value={"response": "", "backend_fallback": True}):
            out = get_architecture("topo_dynamic_persona_moa").execute("Q?", variant={"persona_mode": "none"})
        self.assertEqual(out.final_text, "")
        self.assertEqual(out.metadata["backend_fallbacks"], 3)


if __name__ == "__main__":
    unittest.main()
