"""
Comprehensive Unit Tests for Ollama Mixture-of-Agents (MoA) Instantiation & Execution.
---------------------------------------------------------------------------------------
Tests:
1. Discovery of all MoA architectures in repository (IDs and metadata).
2. Instantiation by MoA ID (explicit, model URI, factory method, fuzzy identifier).
3. Instantiation by JSON configuration file path (repo path, absolute path, custom JSON).
4. Instantiation by in-memory dictionary configuration.
5. Direct execution of MoA via `execute_moa(prompt)`.
6. Async Google ADK generation via `generate_content_async(llm_request)`.
7. Google ADK LLMRegistry resolution for `moa:*` and `local:moa/*`.
8. Backward compatibility alias `OllamaLocalLlm` and standard single-model usage.
"""

import asyncio
import json
import os
import sys
import tempfile
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from google.adk.models import LLMRegistry, LlmRequest
from google.genai import types
from local_llm_adk.architectures import (
    ArchitectureOutput,
    BaseCollectiveArchitecture,
    get_architecture,
    list_available_moa_architectures,
    list_available_moa_ids,
)
from local_llm_adk.models.ollama import OllamaLocalLlm, OllamaMixtureOfAgents
from local_llm_adk.models.registry import register_local_models


class TestOllamaMoAInstantiation(unittest.TestCase):
    def setUp(self):
        register_local_models()

    def test_class_alias(self):
        """Verify that OllamaLocalLlm is an alias to OllamaMixtureOfAgents."""
        self.assertIs(OllamaLocalLlm, OllamaMixtureOfAgents)

    def test_list_moa_architectures(self):
        """Verify that Ollama can list all available MoA architectures in the repo."""
        ids = OllamaMixtureOfAgents.list_moa_architectures()
        self.assertIsInstance(ids, list)
        self.assertGreater(len(ids), 30)
        self.assertIn("topo_1_elastic_moa_base", ids)
        self.assertIn("topo_adv_01_mcts_speculative_reasoning", ids)
        self.assertIn("topo_titan_01_mythos_sol_crusher_extreme_moa", ids)

        details = OllamaMixtureOfAgents.list_moa_details()
        self.assertEqual(len(details), len(ids))
        self.assertTrue(all("architecture_tag" in d and "config_path" in d for d in details))

    def test_instantiation_by_moa_id(self):
        """Test creating OllamaMixtureOfAgents using an MoA ID through multiple formats."""
        # 1. Via moa_id parameter
        llm1 = OllamaMixtureOfAgents(moa_id="topo_1_elastic_moa_base")
        self.assertTrue(llm1.is_moa)
        self.assertEqual(llm1.moa_id, "topo_1_elastic_moa_base")
        self.assertIsInstance(llm1.architecture, BaseCollectiveArchitecture)

        # 2. Via moa parameter
        llm2 = OllamaMixtureOfAgents(moa="topo_1_elastic_moa_base")
        self.assertTrue(llm2.is_moa)
        self.assertEqual(llm2.moa_id, "topo_1_elastic_moa_base")

        # 3. Via model='moa:...' URI
        llm3 = OllamaMixtureOfAgents(model="moa:topo_adv_01_mcts_speculative_reasoning")
        self.assertTrue(llm3.is_moa)
        self.assertEqual(llm3.moa_id, "topo_adv_01_mcts_speculative_reasoning")

        # 4. Via model='local:moa/...' URI
        llm4 = OllamaMixtureOfAgents(model="local:moa/topo_titan_01_mythos_sol_crusher_extreme_moa")
        self.assertTrue(llm4.is_moa)
        self.assertEqual(llm4.moa_id, "topo_titan_01_mythos_sol_crusher_extreme_moa")

        # 5. Via factory classmethod from_moa()
        llm5 = OllamaMixtureOfAgents.from_moa("topo_new_01_microsoft_phi_deliberation")
        self.assertTrue(llm5.is_moa)
        self.assertEqual(llm5.moa_id, "topo_new_01_microsoft_phi_deliberation")

        # 6. Via fuzzy / shorthand ID
        llm6 = OllamaMixtureOfAgents.from_moa("adv_01")
        self.assertTrue(llm6.is_moa)
        self.assertEqual(llm6.moa_id, "topo_adv_01_mcts_speculative_reasoning")

    def test_instantiation_by_json_config_path(self):
        """Test creating OllamaMixtureOfAgents from a JSON config file path."""
        cfg_path = os.path.join(
            BASE_DIR,
            "local_llm_adk",
            "architectures",
            "configs",
            "topo_1_elastic_moa_base.json",
        )
        self.assertTrue(os.path.exists(cfg_path))

        # 1. Via config_path parameter
        llm1 = OllamaMixtureOfAgents(config_path=cfg_path)
        self.assertTrue(llm1.is_moa)
        self.assertEqual(llm1.moa_id, "topo_1_elastic_moa_base")

        # 2. Via from_moa(path)
        llm2 = OllamaMixtureOfAgents.from_moa(cfg_path)
        self.assertTrue(llm2.is_moa)
        self.assertEqual(llm2.moa_id, "topo_1_elastic_moa_base")

        # 3. Via custom temporary JSON file
        custom_cfg = {
            "architecture_tag": "topo_custom_test_swarm",
            "architecture_name": "Test Custom Swarm",
            "category_type": "Test",
            "layers": {
                "proposers": [
                    {"id": "p1", "model": "qwen2.5:0.5b", "prompt_template": "Draft: {prompt}"}
                ],
                "synthesizer": {
                    "model": "gemma3n:latest",
                    "prompt_template": "Synthesize: {drafts}\nPrompt: {prompt}",
                },
            },
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(custom_cfg, tmp)
            tmp_path = tmp.name

        try:
            llm_custom = OllamaMixtureOfAgents.from_moa(tmp_path)
            self.assertTrue(llm_custom.is_moa)
            self.assertEqual(llm_custom.moa_id, "topo_custom_test_swarm")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_instantiation_by_dict_config(self):
        """Test creating OllamaMixtureOfAgents directly from an in-memory dictionary."""
        dict_cfg = {
            "architecture_tag": "topo_in_memory_dict_test",
            "architecture_name": "In Memory Dict MoA",
            "layers": {
                "proposers": [
                    {"id": "p1", "model": "llama3.2:1b", "prompt_template": "Draft 1: {prompt}"}
                ],
                "final_synthesizer": {
                    "model": "gemma3n:latest",
                    "prompt_template": "Final: {drafts}",
                },
            },
        }

        # 1. Via moa_config parameter
        llm1 = OllamaMixtureOfAgents(moa_config=dict_cfg)
        self.assertTrue(llm1.is_moa)
        self.assertEqual(llm1.moa_id, "topo_in_memory_dict_test")

        # 2. Via from_moa(dict)
        llm2 = OllamaMixtureOfAgents.from_moa(dict_cfg)
        self.assertTrue(llm2.is_moa)
        self.assertEqual(llm2.moa_id, "topo_in_memory_dict_test")

    def test_direct_execute_moa(self):
        """Test executing an instantiated MoA via execute_moa()."""
        llm = OllamaMixtureOfAgents.from_moa("topo_1_elastic_moa_base")
        out = llm.execute_moa(
            prompt="Comment concevoir une architecture distribuée résiliente ?",
            complexity="Medium",
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.architecture_tag, "topo_1_elastic_moa_base")
        self.assertTrue(len(out.synthesized_text) > 0)
        self.assertGreater(out.proposers_count, 0)
        self.assertGreater(out.latency_seconds, 0.0)

    def test_async_adk_generate_content(self):
        """Test executing MoA through the standard Google ADK LlmRequest interface."""
        async def _run():
            llm = OllamaMixtureOfAgents.from_moa("topo_adv_01_mcts_speculative_reasoning")
            req = LlmRequest(
                model="moa:topo_adv_01_mcts_speculative_reasoning",
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part(text="Démontre le théorème de consensus Raft")],
                    )
                ],
            )
            responses = []
            async for resp in llm.generate_content_async(req):
                responses.append(resp)
            return responses

        responses = asyncio.run(_run())
        self.assertEqual(len(responses), 1)
        resp = responses[0]
        self.assertIsNotNone(resp.content)
        self.assertGreater(len(resp.content.parts[0].text), 10)
        self.assertIsNotNone(resp.usage_metadata)
        self.assertGreater(resp.usage_metadata.candidates_token_count, 0)

    def test_adk_llm_registry_resolution(self):
        """Test that Google ADK LLMRegistry resolves moa:* URIs to OllamaMixtureOfAgents."""
        cls_moa1 = LLMRegistry.resolve("moa:topo_1_elastic_moa_base")
        self.assertTrue(issubclass(cls_moa1, OllamaMixtureOfAgents))

        cls_moa2 = LLMRegistry.resolve("local:moa/topo_titan_01_mythos_sol_crusher_extreme_moa")
        self.assertTrue(issubclass(cls_moa2, OllamaMixtureOfAgents))

    def test_standard_ollama_backward_compatibility(self):
        """Verify that single-model Ollama usage remains 100% compatible."""
        llm = OllamaMixtureOfAgents(model="gemma3n:latest")
        self.assertFalse(llm.is_moa)
        self.assertIsNone(llm.architecture)
        self.assertEqual(llm.model, "gemma3n:latest")


if __name__ == "__main__":
    unittest.main()
