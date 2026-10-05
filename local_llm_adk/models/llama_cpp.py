"""
Llama.cpp / GGUF Local LLM Backend for Google ADK.
--------------------------------------------------
Executes GGUF quantized models (e.g. Gemma 4 MoE 26B-A4B, Diffusion Gemma)
directly via llama-cpp-python with Apple Silicon Metal MPS GPU offloading.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Any, Dict, Optional

from local_llm_adk.models.base import BaseLocalLlm

_LLAMA_LOCK = threading.Lock()
_LOADED_MODELS: Dict[str, Any] = {}


class LlamaCppLocalLlm(BaseLocalLlm):
    """
    In-process GGUF model execution using llama-cpp-python and Apple Metal GPU.
    """

    backend_name: str = "llama_cpp"
    model_path: Optional[str] = None
    n_gpu_layers: int = -1
    n_ctx: int = 2048

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"^local:gguf/.*", r"^gguf:.*"]

    def _get_or_load_model(self):
        from llama_cpp import Llama

        path = self.model_path
        if not path:
            default_gemma4 = os.path.expanduser(
                "~/.cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/944fda8f889e780d53644a982a5e5f3ebaaa5375/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
            )
            if os.path.exists(default_gemma4):
                path = default_gemma4
            else:
                path = self.model.replace("local:gguf/", "").replace("gguf:", "")

        path = os.path.realpath(path)
        with _LLAMA_LOCK:
            if path not in _LOADED_MODELS:
                llm = Llama(
                    model_path=path,
                    n_gpu_layers=self.n_gpu_layers,
                    n_ctx=self.n_ctx,
                    verbose=False,
                )
                _LOADED_MODELS[path] = llm
            return _LOADED_MODELS[path]

    def _call_llama_sync(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        llm = self._get_or_load_model()
        messages = [{"role": "user", "content": prompt}]

        with _LLAMA_LOCK:
            t0 = time.perf_counter()
            res = llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            gen_time_s = time.perf_counter() - t0

        choice = res["choices"][0]["message"]["content"].strip() if res.get("choices") else ""
        usage = res.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", len(prompt.split()))
        completion_tokens = usage.get("completion_tokens", len(choice.split()))
        tps = completion_tokens / gen_time_s if gen_time_s > 0 else 0.0

        return {
            "response": choice,
            "load_time_s": 0.0,
            "gen_time_s": gen_time_s,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tps": tps,
        }

    async def _execute_inference(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._call_llama_sync, prompt, max_tokens, temperature
        )
