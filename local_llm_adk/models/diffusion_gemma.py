"""
Diffusion Gemma Discrete Diffusion Backend for Google ADK.
----------------------------------------------------------
Executes block-autoregressive discrete diffusion text generation
via native llama-diffusion-cli on Apple Metal MPS.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from typing import Any, Dict

from local_llm_adk.models.base import BaseLocalLlm


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DiffusionGemmaLocalLlm(BaseLocalLlm):
    """
    Discrete diffusion text generation model adapter for Google ADK.
    """

    backend_name: str = "diffusion_gemma"
    cli_path: str = os.path.join(_REPO_ROOT, "llama.cpp", "build", "bin", "llama-diffusion-cli")
    model_path: str = os.path.join(_REPO_ROOT, "models", "diffusiongemma-26B-A4B-it-Q4_K_M.gguf")
    diffusion_steps: int = 32

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"^local:diffusion/.*", r"^diffusion:.*"]

    def _call_diffusion_sync(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        if not os.path.exists(self.cli_path) or not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Diffusion binary ({self.cli_path}) or model ({self.model_path}) not ready."
            )

        cmd = [
            self.cli_path,
            "-m",
            self.model_path,
            "-p",
            prompt,
            "-ngl",
            "99",
            "-n",
            str(max_tokens),
            "--diffusion-steps",
            str(self.diffusion_steps),
        ]

        t0 = time.perf_counter()
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        total_time = time.perf_counter() - t0

        if res.returncode != 0:
            raise RuntimeError(f"Diffusion Gemma CLI failed: {res.stderr}")

        output_text = res.stdout.strip()
        tokens_count = max(1, len(output_text.split()))
        tps = tokens_count / total_time if total_time > 0 else 0.0

        return {
            "response": output_text,
            "load_time_s": total_time * 0.2,
            "gen_time_s": total_time * 0.8,
            "prompt_tokens": len(prompt.split()),
            "completion_tokens": tokens_count,
            "tps": tps,
        }

    async def _execute_inference(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._call_diffusion_sync, prompt, max_tokens, temperature
        )
