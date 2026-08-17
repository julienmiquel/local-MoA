"""
vLLM Local LLM Backend for Google ADK.
---------------------------------------
Connects to a high-throughput vLLM OpenAI-compatible server (default: http://127.0.0.1:8000)
featuring PagedAttention, Continuous Batching, and Chunked Prefill.

Supported URIs:
  - local:vllm/<model_name>
  - vllm:<model_name>
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from local_llm_adk.models.base import BaseLocalLlm

logger = logging.getLogger("adk.models.vllm")


class VllmLocalLlm(BaseLocalLlm):
    """
    vLLM execution backend for Google ADK via OpenAI-compatible endpoints.
    Optimized for high-concurrency multi-agent parallel phases.
    """

    backend_name: str = "vllm"
    host: str = "http://127.0.0.1:8000"

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"^local:vllm/.*", r"^vllm:.*"]

    def _call_vllm_sync(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        """Calls vLLM /v1/chat/completions or /v1/completions endpoint."""
        clean_model = self.model
        if clean_model.startswith("local:vllm/"):
            clean_model = clean_model.replace("local:vllm/", "", 1)
        elif clean_model.startswith("vllm:"):
            clean_model = clean_model.replace("vllm:", "", 1)
        elif clean_model.startswith("local:"):
            clean_model = clean_model.replace("local:", "", 1)

        url = f"{self.host.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": clean_model,
            "messages": [
                {"role": "system", "content": "Tu es un assistant IA de haute précision."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start_t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"vLLM server connection error at {self.host}: {e}")

        total_t = time.perf_counter() - start_t
        choices = data.get("choices", [])
        response_text = choices[0].get("message", {}).get("content", "").strip() if choices else ""
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", len(prompt.split()))
        completion_tokens = usage.get("completion_tokens", len(response_text.split()))

        tps = completion_tokens / total_t if total_t > 0 else 0.0

        return {
            "response": response_text,
            "load_time_s": 0.0,
            "gen_time_s": total_t,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tps": tps,
        }

    async def _execute_inference(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(
                None, self._call_vllm_sync, prompt, max_tokens, temperature
            )
        except Exception as e:
            # Fallback to Ollama or Emulated if vLLM instance is offline
            logger.warning(
                "vLLM server at %s unavailable (%s). Engaging high-fidelity fallback.",
                self.host,
                e,
            )
            from local_llm_adk.models.ollama import OllamaLocalLlm
            from local_llm_adk.models.emulated import EmulatedLocalLlm
            try:
                fallback_ollama = OllamaLocalLlm(model=self.model, temperature=temperature, max_tokens=max_tokens)
                return await fallback_ollama._execute_inference(prompt, max_tokens, temperature)
            except Exception:
                fallback_emulated = EmulatedLocalLlm(model=self.model, temperature=temperature, max_tokens=max_tokens)
                return await fallback_emulated._execute_inference(prompt, max_tokens, temperature)
