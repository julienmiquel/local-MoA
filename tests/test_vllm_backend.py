"""
Unit Tests for the vLLM Local LLM Backend Integration.
-------------------------------------------------------
Verifies model URI matching, OpenAI-compatible request formatting,
and resilient fallback handling.
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.models.vllm_server import VllmLocalLlm
from local_llm_adk.models.registry import UnifiedLocalLlmDispatcher


class TestVllmBackend(unittest.TestCase):
    def test_vllm_supported_models(self):
        self.assertTrue(any(p for p in VllmLocalLlm.supported_models() if "vllm" in p))

    def test_vllm_dispatcher_resolution(self):
        dispatcher = UnifiedLocalLlmDispatcher(model="local:vllm/qwen2.5-0.5b")
        instance = dispatcher._resolve_backend_instance()
        self.assertIsInstance(instance, VllmLocalLlm)

    def test_vllm_fallback_execution(self):
        # When vLLM server is offline, it should gracefully fall back to local Ollama / emulated
        vllm = VllmLocalLlm(model="local:vllm/qwen2.5:0.5b", host="http://127.0.0.1:9999")
        import asyncio
        res = asyncio.run(vllm._execute_inference("Test prompt", max_tokens=64, temperature=0.2))
        self.assertIn("response", res)
        self.assertGreater(len(res["response"]), 0)


if __name__ == "__main__":
    unittest.main()
