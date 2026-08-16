"""
Ollama Local LLM Backend for Google ADK.
----------------------------------------
Connects to local Ollama server (e.g., http://127.0.0.1:11434) to run models
such as gemma3n:latest, llama3.2, mistral, or custom Ollama modelfiles.
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict

from local_llm_adk.models.base import BaseLocalLlm


class OllamaLocalLlm(BaseLocalLlm):
    """
    Ollama API execution backend for Google ADK.
    """

    backend_name: str = "ollama"
    host: str = "http://127.0.0.1:11434"

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"^local:ollama/.*", r"^ollama:.*"]

    def _call_ollama_sync(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        url = f"{self.host.rstrip('/')}/api/generate"
        
        # Clean model name if prefixed with local:ollama/
        clean_model = self.model
        if clean_model.startswith("local:ollama/"):
            clean_model = clean_model.replace("local:ollama/", "", 1)
        elif clean_model.startswith("ollama:"):
            clean_model = clean_model.replace("ollama:", "", 1)
        elif clean_model.startswith("local:"):
            clean_model = clean_model.replace("local:", "", 1)

        payload = {
            "model": clean_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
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
        except urllib.error.URLError as e:
            raise RuntimeError(f"Ollama server connection error at {self.host}: {e}")

        total_t = time.perf_counter() - start_t
        eval_count = data.get("eval_count", 0)
        prompt_eval_count = data.get("prompt_eval_count", 0)
        eval_duration_s = data.get("eval_duration", 0) / 1e9
        load_duration_s = data.get("load_duration", 0) / 1e9
        response_text = data.get("response", "").strip()

        tps = eval_count / eval_duration_s if eval_duration_s > 0 else (eval_count / total_t if total_t > 0 else 0.0)

        return {
            "response": response_text,
            "load_time_s": load_duration_s,
            "gen_time_s": eval_duration_s if eval_duration_s > 0 else total_t,
            "prompt_tokens": prompt_eval_count or max(1, len(prompt.split())),
            "completion_tokens": eval_count or max(1, len(response_text.split())),
            "tps": tps,
        }

    async def _execute_inference(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._call_ollama_sync, prompt, max_tokens, temperature
        )
