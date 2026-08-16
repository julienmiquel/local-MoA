"""
Unit tests for Local LLM Adapters and Model Registry in Google ADK.
"""

import asyncio
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import unittest
from google.adk.models import LLMRegistry, LlmRequest
from google.genai import types
from local_llm_adk.models.emulated import EmulatedLocalLlm
from local_llm_adk.models.registry import UnifiedLocalLlmDispatcher, register_local_models


class TestLocalModels(unittest.TestCase):
    def setUp(self):
        register_local_models()

    def test_registry_resolution(self):
        cls_emulated = LLMRegistry.resolve("local:emulated/gemma4")
        self.assertTrue(issubclass(cls_emulated, UnifiedLocalLlmDispatcher) or issubclass(cls_emulated, EmulatedLocalLlm))

    def test_emulated_generation(self):
        async def run_gen():
            model = EmulatedLocalLlm(model="local:emulated/gemma-architect", simulated_delay_s=0.0)
            req = LlmRequest(
                model="local:emulated/gemma-architect",
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part(text="Explique l'architecture microservices")],
                    )
                ],
            )
            responses = []
            async for resp in model.generate_content_async(req):
                responses.append(resp)
            return responses

        responses = asyncio.run(run_gen())
        self.assertEqual(len(responses), 1)
        resp = responses[0]
        self.assertIsNotNone(resp.content)
        self.assertGreater(len(resp.content.parts[0].text), 10)
        self.assertIsNotNone(resp.usage_metadata)
        self.assertGreater(resp.usage_metadata.candidates_token_count, 0)


if __name__ == "__main__":
    unittest.main()
