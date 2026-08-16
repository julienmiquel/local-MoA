"""
Hugging Face PyTorch MPS Local LLM Backend for Google ADK.
----------------------------------------------------------
Executes instruction transformer models (e.g. Gemma 2 2B, Gemma 3 4B)
directly on Apple Silicon Metal Performance Shaders (MPS).
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Any, Dict

from local_llm_adk.models.base import BaseLocalLlm

_HF_LOCK = threading.Lock()
_LOADED_HF_MODELS: Dict[str, Any] = {}


class TransformersLocalLlm(BaseLocalLlm):
    """
    Direct PyTorch Hugging Face execution on Apple Silicon MPS.
    """

    backend_name: str = "transformers_mps"

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"^local:hf/.*", r"^hf:.*"]

    def _get_or_load_hf(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = self.model
        if model_id.startswith("local:hf/"):
            model_id = model_id.replace("local:hf/", "", 1)
        elif model_id.startswith("hf:"):
            model_id = model_id.replace("hf:", "", 1)
        elif model_id.startswith("local:"):
            model_id = model_id.replace("local:", "", 1)

        with _HF_LOCK:
            if model_id not in _LOADED_HF_MODELS:
                tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                device = "mps" if torch.backends.mps.is_available() else "cpu"
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    dtype=torch.bfloat16 if torch.cuda.is_available() or torch.backends.mps.is_available() else torch.float32,
                    local_files_only=True,
                ).to(device)
                _LOADED_HF_MODELS[model_id] = (tokenizer, model, device)
            return _LOADED_HF_MODELS[model_id]

    def _call_hf_sync(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        import torch

        tokenizer, model, device = self._get_or_load_hf()

        messages = [{"role": "user", "content": prompt}]
        try:
            formatted_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            formatted_prompt = f"User: {prompt}\nAssistant: "

        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
        prompt_len = inputs.input_ids.shape[1]

        with _HF_LOCK:
            t0 = time.perf_counter()
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0.0,
                    temperature=max(0.01, temperature) if temperature > 0.0 else None,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_time_s = time.perf_counter() - t0

        new_tokens = output_ids[0][prompt_len:]
        completion_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        num_new = len(new_tokens)
        tps = num_new / gen_time_s if gen_time_s > 0 else 0.0

        return {
            "response": completion_text,
            "load_time_s": 0.0,
            "gen_time_s": gen_time_s,
            "prompt_tokens": prompt_len,
            "completion_tokens": num_new,
            "tps": tps,
        }

    async def _execute_inference(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._call_hf_sync, prompt, max_tokens, temperature
        )
