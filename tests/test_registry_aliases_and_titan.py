"""Régression : alias du registre et gabarits Titan à accolades littérales (sans appel LLM)."""
import os
import unittest
from unittest import mock

from local_llm_adk.architectures import registry as R
from local_llm_adk.architectures import titan_extreme_moa_engine as T


class TestRegistryAliases(unittest.TestCase):
    def test_every_map_key_has_config_or_alias(self):
        orphans = [
            k for k in R.ARCHITECTURE_CLASS_MAP
            if k not in R.ARCHITECTURE_ALIASES and not os.path.exists(os.path.join(R.CONFIGS_DIR, f"{k}.json"))
        ]
        self.assertEqual(orphans, [])

    def test_aliases_resolve_to_canonical_config_and_class(self):
        for alias, canon in R.ARCHITECTURE_ALIASES.items():
            with self.subTest(alias=alias):
                self.assertTrue(os.path.exists(os.path.join(R.CONFIGS_DIR, f"{canon}.json")))
                arch = R.get_architecture(alias)
                self.assertIs(type(arch), R.ARCHITECTURE_CLASS_MAP[canon])
                self.assertEqual(os.path.basename(arch.config_path), f"{canon}.json")

    def test_load_all_architectures_does_not_raise(self):
        self.assertGreater(len(R.load_all_architectures()), 0)


class TestTitanTemplates(unittest.TestCase):
    def test_fill_template_keeps_literal_braces(self):
        tpl = 'Utilise <tool_call>{"tool": "python_eval"}</tool_call> : {prompt}'
        out = T._fill_template(tpl, prompt="a {b} c")
        self.assertEqual(out, 'Utilise <tool_call>{"tool": "python_eval"}</tool_call> : a {b} c')

    def test_titan_executes_with_mocked_llm(self):
        fake = mock.Mock(return_value={"response": "ok", "tokens": 1, "latency": 0.0})
        with mock.patch.object(T, "query_local_ollama", fake):
            for tag in ("topo_titan_01_mythos_sol_crusher_extreme_moa", "topo_titan_02_tool_augmented_ultra_long_moa"):
                with self.subTest(tag=tag):
                    R.get_architecture(tag).execute(task_id="t", prompt="question")
        self.assertTrue(fake.called)


if __name__ == "__main__":
    unittest.main()
