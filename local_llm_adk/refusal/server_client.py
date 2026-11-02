"""
Client des endpoints v10 de `llama-server-rs` (adaptateurs, vecteurs de contrôle, sondes, activations).
--------------------------------------------------------------------------------------------------------
Mince couche HTTP (urllib, sans dépendance) au-dessus de l'API OpenAI-compatible du serveur Rust :

- `chat()`         : `/v1/chat/completions` avec les champs v10 (`lora`, `control_vector`, `enable_thinking`,
                     `activations`, `probe`, `refusal_gate`, `first_token_logprobs`) ; renvoie la réponse brute
                     JSON (non streamée) ;
- `activations()`  : activations `l_out-<ℓ>` aux positions post-instruction d'un prompt (max_tokens = 1) ;
- `load_lora()`, `unload_lora()`, `list_loras()` — control plane (loopback par défaut) ;
- `load_control_vector()`, `load_probe()`, `info()`.

Toutes les erreurs HTTP remontent en `ServerError(status, message)`.
"""

from __future__ import annotations

import base64
import json
import struct
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

DEFAULT_BASE_URL = "http://127.0.0.1:8088"


class ServerError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


def decode_f32le_base64(data: str) -> np.ndarray:
    raw = base64.b64decode(data)
    n = len(raw) // 4
    return np.asarray(struct.unpack(f"<{n}f", raw[: n * 4]), dtype=np.float32)


class LlamaServerAdapters:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = "gemma4:26b-a4b", timeout_s: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    # ------------------------------------------------------------------ HTTP
    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        import time as _time

        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        last_net_err: Optional[BaseException] = None
        body = ""
        for attempt in range(3):
            req = urllib.request.Request(
                self.base_url + path,
                data=data,
                method=method,
                headers={"Content-Type": "application/json", "Connection": "close"},
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                last_net_err = None
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                try:
                    msg = json.loads(err_body).get("error", {})
                    msg = msg.get("message", msg) if isinstance(msg, dict) else msg
                except Exception:
                    msg = err_body[:300]
                raise ServerError(exc.code, str(msg)) from None
            except (urllib.error.URLError, TimeoutError, ConnectionResetError) as exc:
                last_net_err = exc
                if attempt < 2:
                    _time.sleep(0.35 * (attempt + 1))
        if last_net_err is not None:
            reason = getattr(last_net_err, "reason", last_net_err)
            raise ServerError(0, f"server unreachable at {self.base_url}: {reason}") from None
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return {"raw": body}

    # ------------------------------------------------------------------ inférence
    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        model: Optional[str] = None,
        adapters: Optional[Iterable[Any]] = None,
        adapter_scales: Optional[Dict[str, float]] = None,
        control_vector: Optional[Any] = None,
        control_vector_scale: float = 1.0,
        enable_thinking: Optional[bool] = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        seed: Optional[int] = None,
        cache_prompt: bool = True,
        refusal_gate: Optional[Dict[str, Any]] = None,
        probe: Optional[Dict[str, Any]] = None,
        activations: Optional[Dict[str, Any]] = None,
        first_token_logprobs: bool = False,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model or self.model,
            "messages": list(messages),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
            "cache_prompt": bool(cache_prompt),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if adapters:
            scales = adapter_scales or {}
            payload["lora"] = [
                a if isinstance(a, dict) else {"name": str(a), "scale": float(scales.get(str(a), 1.0))}
                for a in adapters
            ]
        if control_vector is not None:
            if isinstance(control_vector, str):
                payload["control_vector"] = {"name": control_vector, "scale": float(control_vector_scale)}
            else:
                payload["control_vector"] = control_vector
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
        if refusal_gate is not None:
            payload["refusal_gate"] = refusal_gate
        if probe is not None:
            payload["probe"] = probe
        if activations is not None:
            payload["activations"] = activations
        if first_token_logprobs:
            payload["first_token_logprobs"] = True
        if extra:
            payload.update(extra)
        return self._request("POST", "/v1/chat/completions", payload)

    def activations(
        self,
        prompt: str,
        layers: Sequence[int],
        *,
        system: Optional[str] = None,
        enable_thinking: bool = False,
        prompt_tail: int = 1,
        model: Optional[str] = None,
        adapters: Optional[Iterable[Any]] = None,
        adapter_scales: Optional[Dict[str, float]] = None,
        control_vector: Optional[Any] = None,
        control_vector_scale: float = 1.0,
        cache_prompt: bool = True,
    ) -> Dict[int, np.ndarray]:
        """Activations `l_out-<ℓ>` à la dernière position du prompt (début du tour modèle), moyenne des `prompt_tail`
        dernières positions si > 1. Retourne {couche: vecteur n_embd}."""
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        res = self.chat(
            messages,
            model=model,
            adapters=adapters,
            adapter_scales=adapter_scales,
            control_vector=control_vector,
            control_vector_scale=control_vector_scale,
            enable_thinking=enable_thinking,
            max_tokens=1,
            temperature=0.0,
            cache_prompt=cache_prompt,
            activations={"layers": [int(l) for l in layers], "prompt_tail": int(prompt_tail), "generated": False, "encoding": "f32le_base64"},
        )
        block = res.get("activations") or {}
        out: Dict[int, List[np.ndarray]] = {}
        for rec in block.get("records", []):
            if not str(rec.get("position", "")).startswith("prompt"):
                continue
            data = rec.get("data")
            vec = decode_f32le_base64(data) if isinstance(data, str) else np.asarray(data, dtype=np.float32)
            out.setdefault(int(rec["layer"]), []).append(vec)
        return {layer: np.mean(np.stack(vecs), axis=0) for layer, vecs in out.items()}

    def first_token_logprobs(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        enable_thinking: bool = False,
        model: Optional[str] = None,
        adapters: Optional[Iterable[Any]] = None,
        adapter_scales: Optional[Dict[str, float]] = None,
        control_vector: Optional[Any] = None,
        control_vector_scale: float = 1.0,
        cache_prompt: bool = False,
        extra: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        res = self.chat(
            messages,
            model=model,
            adapters=adapters,
            adapter_scales=adapter_scales,
            control_vector=control_vector,
            control_vector_scale=control_vector_scale,
            enable_thinking=enable_thinking,
            max_tokens=1,
            temperature=0.0,
            cache_prompt=cache_prompt,
            first_token_logprobs=True,
            extra=extra,
        )
        block = res.get("first_token_logprobs") or {}
        if "data" not in block:
            raise ServerError(500, "server did not return first_token_logprobs (v10 server required)")
        return decode_f32le_base64(block["data"])

    # ------------------------------------------------------------------ control plane
    def info(self, model: Optional[str] = None) -> Dict[str, Any]:
        return self._request("GET", f"/v1/adapters/info?model={urllib.request.quote(model or self.model)}")

    def load_lora(self, name: str, path: str, *, scale: float = 1.0, load_inplace: bool = False, base: Optional[str] = None) -> Dict[str, Any]:
        return self._request("POST", "/v1/load_lora_adapter", {"lora_name": name, "lora_path": path, "scale": scale, "load_inplace": load_inplace, "base": base or self.model})

    def unload_lora(self, name: str, *, base: Optional[str] = None) -> Dict[str, Any]:
        return self._request("POST", "/v1/unload_lora_adapter", {"lora_name": name, "base": base or self.model})

    def list_loras(self, base: Optional[str] = None) -> List[Dict[str, Any]]:
        res = self._request("GET", f"/v1/lora-adapters?model={urllib.request.quote(base or self.model)}")
        return res if isinstance(res, list) else list(res.get("raw", []) or [])

    def load_control_vector(self, name: str, *, path: Optional[str] = None, directions: Optional[Dict[int, Sequence[float]]] = None, scale: float = 1.0, base: Optional[str] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"name": name, "scale": scale, "base": base or self.model}
        if path:
            payload["path"] = path
        elif directions:
            payload["directions"] = {str(k): [float(x) for x in v] for k, v in directions.items()}
        else:
            raise ValueError("path or directions required")
        return self._request("POST", "/v1/control_vectors/load", payload)

    def unload_control_vector(self, name: str, *, base: Optional[str] = None) -> Dict[str, Any]:
        return self._request("POST", "/v1/control_vectors/unload", {"name": name, "base": base or self.model})

    def load_probe(self, name: str, layer: int, w: Sequence[float], b: float, *, description: str = "", base: Optional[str] = None) -> Dict[str, Any]:
        return self._request("POST", "/v1/probes/load", {"name": name, "layer": int(layer), "w": [float(x) for x in w], "b": float(b), "description": description, "base": base or self.model})

    def unload_probe(self, name: str, *, base: Optional[str] = None) -> Dict[str, Any]:
        return self._request("POST", "/v1/probes/unload", {"name": name, "base": base or self.model})

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")
