"""
Google ADK BaseLlm Adapter for Native llama-server (F1 / T9).
-------------------------------------------------------------
Implements `LlamaServerLlm(BaseLocalLlm)` on top of `llama-server` OpenAI-compatible
`/v1/chat/completions` with:
  - Native `FunctionDeclaration` <-> OpenAI `tools` conversion (supporting ADK 2.7
    `parameters_json_schema` and `parameters`).
  - Automatic fallback for models whose GGUF Jinja template does not render `tools`
    natively (e.g. Gemma3n), injecting compact tool declarations and parsing inline
    `<tool_call>` / JSON tool invocations transparently.
  - Multi-turn `function_call` and `function_response` history serialization.
  - OpenTelemetry tracing and token usage metadata.
  - `ensure_mcp_v2_compat()` shim enabling `google.adk.tools.mcp_tool.MCPToolset`
    with `mcp >= 2.0`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import types as py_types
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, Tuple

from google.adk.models import LlmRequest, LlmResponse
from google.genai import types
from opentelemetry.trace import Status, StatusCode

from local_llm_adk.inference.llama_server_manager import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    LlamaServerManager,
    query_llama_server,
    sanitize_thinking_output,
)
from local_llm_adk.models.base import BaseLocalLlm
from local_llm_adk.telemetry import get_tracer

logger = logging.getLogger("adk.models.llama_server")


def ensure_mcp_v2_compat() -> bool:
    """
    Ensures `google.adk.tools.mcp_tool.MCPToolset` imports cleanly when `mcp >= 2.0`
    is installed in `.venv` (bridges symbol renames between mcp 1.x and 2.0).
    """
    try:
        import mcp
        import mcp.client.streamable_http
        import mcp.server.mcpserver
        import mcp.shared._httpx_utils
        import mcp.shared.dispatcher
        import mcp.shared.exceptions

        if "mcp.shared.session" not in sys.modules:
            mod_sess = py_types.ModuleType("mcp.shared.session")
            mod_sess.ProgressFnT = getattr(mcp.shared.dispatcher, "ProgressFnT", Any)
            sys.modules["mcp.shared.session"] = mod_sess

        if not hasattr(mcp.client.streamable_http, "McpHttpClientFactory"):
            mcp.client.streamable_http.McpHttpClientFactory = (
                mcp.shared._httpx_utils.McpHttpClientFactory
            )

        if not hasattr(mcp.shared.exceptions, "McpError") and hasattr(
            mcp.shared.exceptions, "MCPError"
        ):
            mcp.shared.exceptions.McpError = mcp.shared.exceptions.MCPError

        if "mcp.server.fastmcp" not in sys.modules:
            mod_fm = py_types.ModuleType("mcp.server.fastmcp")
            mod_fm.Context = mcp.server.mcpserver.Context
            mod_fm.FastMCP = mcp.server.mcpserver.MCPServer
            sys.modules["mcp.server.fastmcp"] = mod_fm

        return True
    except Exception as exc:
        logger.debug(f"MCP v2 compatibility shim skipped: {exc}")
        return False


# Apply shim at import time so `from google.adk.tools.mcp_tool import MCPToolset` works
ensure_mcp_v2_compat()


def strip_llama_server_prefix(model_uri: str) -> str:
    """Strips ADK registry prefixes (`local:llama-server/`, `llama-server/`, etc.)."""
    m = (model_uri or "").strip()
    prefixes = (
        "local:llama-server/",
        "local:llama_server/",
        "llama-server/",
        "llama_server/",
        "llama-server:",
        "llama_server:",
        "local:",
    )
    m_low = m.lower()
    for pfx in prefixes:
        if m_low.startswith(pfx):
            return m[len(pfx) :].strip()
    return m


def _clean_json_schema(schema: Any) -> Dict[str, Any]:
    """Normalizes a Gemini/Pydantic JSON schema into an OpenAI-compatible function parameters object."""
    if not schema:
        return {"type": "object", "properties": {}}
    if hasattr(schema, "model_dump"):
        raw = schema.model_dump(exclude_none=True)
    elif isinstance(schema, dict):
        raw = dict(schema)
    else:
        return {"type": "object", "properties": {}}

    props = {}
    for k, v in (raw.get("properties") or {}).items():
        if isinstance(v, dict):
            prop_entry: Dict[str, Any] = {}
            t = v.get("type", "string")
            prop_entry["type"] = t.lower() if isinstance(t, str) else "string"
            if "description" in v:
                prop_entry["description"] = v["description"]
            if "enum" in v:
                prop_entry["enum"] = v["enum"]
            if "items" in v and isinstance(v["items"], dict):
                it_t = v["items"].get("type", "string")
                prop_entry["items"] = {"type": it_t.lower() if isinstance(it_t, str) else "string"}
            props[k] = prop_entry

    out: Dict[str, Any] = {
        "type": "object",
        "properties": props,
    }
    if raw.get("required"):
        out["required"] = list(raw["required"])
    return out


def extract_openai_tools(llm_request: LlmRequest) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """Extracts OpenAI-formatted tool definitions and tool names from an ADK `LlmRequest`."""
    tools_out: List[Dict[str, Any]] = []
    tool_names: Set[str] = set()
    if not llm_request.config or not getattr(llm_request.config, "tools", None):
        return tools_out, tool_names

    for tool_obj in llm_request.config.tools or []:
        f_decls = getattr(tool_obj, "function_declarations", None) or []
        for fd in f_decls:
            name = getattr(fd, "name", None)
            if not name or name in tool_names:
                continue
            tool_names.add(name)
            desc = getattr(fd, "description", "") or ""
            raw_schema = getattr(fd, "parameters_json_schema", None)
            if raw_schema is None:
                raw_schema = getattr(fd, "parameters", None)
            params = _clean_json_schema(raw_schema)
            tools_out.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": params,
                    },
                }
            )
    return tools_out, tool_names


def extract_openai_tool_choice(
    llm_request: LlmRequest, declared_names: Set[str]
) -> Optional[Any]:
    """
    Maps ADK `LlmRequest.config.tool_config.function_calling_config` into OpenAI `tool_choice`:
      - `NONE` -> `"none"`
      - `AUTO` -> `"auto"`
      - `ANY`  -> `"required"` (or `{"type": "function", "function": {"name": fn}}` if 1 allowed function)
    """
    if not llm_request.config:
        return None
    tc = getattr(llm_request.config, "tool_config", None)
    if not tc:
        return None
    fcc = getattr(tc, "function_calling_config", None)
    if not fcc:
        return None
    mode = getattr(fcc, "mode", None)
    mode_str = str(getattr(mode, "value", mode) or "").upper()
    allowed = [
        fn for fn in (getattr(fcc, "allowed_function_names", None) or []) if fn in declared_names
    ]
    if "NONE" in mode_str:
        return "none"
    if "ANY" in mode_str or "REQUIRED" in mode_str:
        if len(allowed) == 1:
            return {"type": "function", "function": {"name": allowed[0]}}
        return "required"
    if "AUTO" in mode_str:
        return "auto"
    return None


def _find_balanced_json_objects(text: str) -> List[str]:
    """Extracts top-level `{...}` JSON substrings using character scanning (no regex)."""
    objs: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "{":
            depth = 0
            in_str = False
            esc = False
            start = i
            for j in range(i, n):
                ch = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            objs.append(text[start : j + 1])
                            i = j
                            break
            else:
                break
        i += 1
    return objs


def parse_inline_tool_calls(
    text: str, declared_tool_names: Set[str]
) -> List[Dict[str, Any]]:
    """
    Parses tool calls emitted in message content (`<tool_call>{...}</tool_call>`,
    ```` ```tool_call\n{...}\n``` ````, or JSON objects `{"name": "<tool>", "arguments": {...}}`)
    when a model does not populate OpenAI `message.tool_calls` directly.
    """
    if not text or not declared_tool_names:
        return []

    parsed_calls: List[Dict[str, Any]] = []
    candidates = _find_balanced_json_objects(text)
    for idx, raw_json in enumerate(candidates):
        try:
            obj = json.loads(raw_json, strict=False)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        # Unwrap {"tool_call": {"name": ..., "arguments": ...}} or {"function": {...}}
        if "tool_call" in obj and isinstance(obj["tool_call"], dict):
            obj = obj["tool_call"]
        elif "function" in obj and isinstance(obj["function"], dict) and "name" not in obj:
            obj = obj["function"]

        name = obj.get("name") or obj.get("tool") or obj.get("function")
        if not isinstance(name, str) or name not in declared_tool_names:
            continue
        args = obj.get("arguments")
        if args is None:
            args = obj.get("args")
        if args is None:
            args = obj.get("parameters", {})
        if isinstance(args, str):
            try:
                args = json.loads(args, strict=False)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        call_id = obj.get("id") or f"call_{name}_{idx + 1}"
        parsed_calls.append({"id": str(call_id), "name": name, "args": args})
    return parsed_calls


def _format_prompt_tools_block(openai_tools: List[Dict[str, Any]]) -> str:
    """Formats tool declarations as a compact system instruction block for models without native Jinja tools."""
    lines = [
        "\n[AVAILABLE TOOLS]",
        "You have access to the following tools. Call a tool ONLY when external computation or action is strictly needed.",
        'To call a tool, respond ONLY with a JSON object in this exact format: {"name": "<tool_name>", "arguments": {<args>}}',
        "After receiving a [TOOL RESULT], provide the final answer directly to the user without calling the same tool again.",
        "Tools:",
    ]
    for t in openai_tools:
        fn = t.get("function", {})
        lines.append(
            f"- {fn.get('name')}: {fn.get('description', '')} | parameters={json.dumps(fn.get('parameters', {}))}"
        )
    return "\n".join(lines)


class LlamaServerLlm(BaseLocalLlm):
    """
    Official Google ADK `BaseLocalLlm` adapter for native `llama-server` HTTP (`/v1/chat/completions`).
    Supports pure text generation (zero overhead vs direct harness), native OpenAI `tools` with
    `--jinja` + `--models-preset` (`gemma3n_tool_use.jinja` for Gemma3n & embedded Jinja for Qwen),
    `tool_choice`, real-time SSE streaming (`stream=True`), 5xx backoff, and inline JSON fallback.
    """

    model: str = "llama-server/gemma3n:e4b"
    backend_name: str = "llama_server"
    temperature: float = 0.2
    max_tokens: int = 780
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    presence_penalty: float = 0.3
    frequency_penalty: float = 0.3
    strip_adk_identity: bool = True
    logprobs: bool = False
    top_logprobs: Optional[int] = None
    grammar: Optional[str] = None
    last_uspace: Optional[Dict[str, Any]] = None
    last_cache_n: int = 0
    # Optional U-Space guard `(text_so_far, logprob_entries) -> Optional[str]`. When set, the request is
    # streamed with logprobs and stopped as soon as the guard returns a reason (uncertainty, external need).
    uspace_stream_guard: Optional[Any] = None
    last_early_stop: Optional[str] = None
    # Outils encore proposés après une réponse d'outil (agents à plusieurs appels successifs, ex. orchestrateurs
    # SkillForge). Défaut False = comportement historique : un seul appel d'outil puis réponse finale.
    multi_step_tools: bool = False

    @classmethod
    def supported_models(cls) -> list[str]:
        return [
            r"^local:llama[-_]server/.*",
            r"^llama[-_]server[/|:].*",
        ]

    @property
    def clean_model_name(self) -> str:
        return strip_llama_server_prefix(self.model)

    def _model_supports_native_openai_tools(self) -> bool:
        """
        Returns True if the model's active Jinja chat template in `llama-server` supports
        OpenAI `tools` natively (`JSON_NATIVE` with lazy GBNF grammar):
          - `qwen2.5` / `qwen3` via embedded GGUF template;
          - `gemma3n` / `gemma3` via `local_llm_adk/configs/templates/gemma3n_tool_use.jinja`
            registered in `local_llm_adk/configs/llama_models_preset.ini`.
        """
        gid = LlamaServerManager.resolve_model_id(self.clean_model_name, _record=False).lower()
        return ("qwen" in gid) or ("gemma" in gid)

    @staticmethod
    def _clean_adk_identity_text(text: str) -> str:
        """
        Strips Google ADK's `_IdentityLlmRequestProcessor` boilerplate
        (`You are an agent. Your internal name is "...".`) which otherwise acts as an
        unwanted persona on compact SLMs (Lesson J-a: models prefix answers with `As <agent_name>,`).
        """
        kept_lines: List[str] = []
        for line in text.splitlines():
            s = line.strip()
            if s.startswith('You are an agent. Your internal name is "'):
                continue
            kept_lines.append(line)
        return "\n".join(kept_lines).strip()

    def build_chat_messages(
        self,
        llm_request: LlmRequest,
        openai_tools: List[Dict[str, Any]],
        use_native_tools: bool,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Converts an ADK `LlmRequest` into OpenAI `/v1/chat/completions` messages.
        Returns `(messages, has_tool_response_in_last_turn)`.
        """
        sys_parts: List[str] = []
        if (
            llm_request.config
            and hasattr(llm_request.config, "system_instruction")
            and llm_request.config.system_instruction
        ):
            sys_inst = llm_request.config.system_instruction
            if hasattr(sys_inst, "parts") and sys_inst.parts:
                for p in sys_inst.parts:
                    if hasattr(p, "text") and p.text:
                        cleaned = (
                            self._clean_adk_identity_text(p.text)
                            if self.strip_adk_identity
                            else p.text.strip()
                        )
                        if cleaned:
                            sys_parts.append(cleaned)
            elif isinstance(sys_inst, str) and sys_inst.strip():
                cleaned = (
                    self._clean_adk_identity_text(sys_inst)
                    if self.strip_adk_identity
                    else sys_inst.strip()
                )
                if cleaned:
                    sys_parts.append(cleaned)

        if openai_tools and not use_native_tools:
            sys_parts.append(_format_prompt_tools_block(openai_tools))

        sys_instruction = "\n\n".join(p for p in sys_parts if p).strip()
        messages: List[Dict[str, Any]] = []
        if sys_instruction:
            messages.append({"role": "system", "content": sys_instruction})

        has_tool_response_last = False
        if llm_request.contents:
            for content in llm_request.contents:
                role = "user" if content.role == "user" else "assistant"
                text_parts: List[str] = []
                tool_calls_out: List[Dict[str, Any]] = []
                tool_responses_out: List[Dict[str, Any]] = []

                for part in content.parts or []:
                    if hasattr(part, "text") and part.text:
                        text_parts.append(part.text)
                    elif hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        fc_id = getattr(fc, "id", None) or f"call_{fc.name}"
                        args_obj = fc.args if isinstance(fc.args, dict) else {}
                        tool_calls_out.append(
                            {
                                "id": fc_id,
                                "type": "function",
                                "function": {
                                    "name": fc.name,
                                    "arguments": json.dumps(args_obj, ensure_ascii=False),
                                },
                            }
                        )
                    elif hasattr(part, "function_response") and part.function_response:
                        fr = part.function_response
                        fr_id = getattr(fr, "id", None) or f"call_{fr.name}"
                        resp_val = fr.response
                        resp_str = (
                            json.dumps(resp_val, ensure_ascii=False)
                            if isinstance(resp_val, (dict, list))
                            else str(resp_val)
                        )
                        tool_responses_out.append(
                            {
                                "id": fr_id,
                                "name": fr.name,
                                "content": resp_str,
                            }
                        )

                if tool_calls_out:
                    has_tool_response_last = False
                    if use_native_tools:
                        messages.append(
                            {
                                "role": "assistant",
                                "content": " ".join(text_parts) if text_parts else "",
                                "tool_calls": tool_calls_out,
                            }
                        )
                    else:
                        call_repr = json.dumps(
                            {
                                "name": tool_calls_out[0]["function"]["name"],
                                "arguments": json.loads(tool_calls_out[0]["function"]["arguments"]),
                            },
                            ensure_ascii=False,
                        )
                        messages.append({"role": "assistant", "content": call_repr})
                elif tool_responses_out:
                    has_tool_response_last = True
                    for tr in tool_responses_out:
                        if use_native_tools:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tr["id"],
                                    "name": tr["name"],
                                    "content": tr["content"],
                                }
                            )
                        else:
                            messages.append(
                                {
                                    "role": "user",
                                    "content": f"[TOOL RESULT for {tr['name']}]\n{tr['content']}\nNow provide the complete final answer to the user's request.",
                                }
                            )
                elif text_parts:
                    has_tool_response_last = False
                    messages.append({"role": role, "content": "\n".join(text_parts)})

        return messages, has_tool_response_last

    async def _execute_inference(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        """Satisfies BaseLocalLlm abstract contract for simple prompt calls."""
        res = await asyncio.to_thread(
            query_llama_server,
            model=self.clean_model_name,
            prompt=prompt,
            temp=temperature,
            max_tokens=max_tokens,
            host=self.host,
            port=self.port,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            grammar=self.grammar,
        )
        return {
            "response": res.get("response", ""),
            "prompt_tokens": res.get("prompt_eval_count", max(1, len(prompt.split()))),
            "completion_tokens": res.get("eval_count", 1),
            "tps": res.get("tps", 0.0),
            "fallback_used": bool(res.get("backend_fallback")),
        }

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        """Executes ADK `LlmRequest` (text and/or tools, batch or SSE stream) against `llama-server`."""
        tracer = get_tracer("adk.models.llama_server")
        max_tokens = self.max_tokens
        if (
            llm_request.config
            and hasattr(llm_request.config, "max_output_tokens")
            and llm_request.config.max_output_tokens
        ):
            max_tokens = llm_request.config.max_output_tokens

        temperature = self.temperature
        if (
            llm_request.config
            and hasattr(llm_request.config, "temperature")
            and llm_request.config.temperature is not None
        ):
            temperature = llm_request.config.temperature

        openai_tools, declared_names = extract_openai_tools(llm_request)
        tool_choice = extract_openai_tool_choice(llm_request, declared_names)
        if tool_choice == "none":
            openai_tools = []
            declared_names = set()
        use_native_tools = bool(openai_tools) and self._model_supports_native_openai_tools()
        messages, has_tool_response_last = self.build_chat_messages(
            llm_request, openai_tools, use_native_tools=use_native_tools
        )

        span_name = "local_llm.llama_server.generate"
        with tracer.start_as_current_span(span_name) as span:
            span.set_attribute("model.name", self.clean_model_name)
            span.set_attribute("model.backend", self.backend_name)
            span.set_attribute("generation.temperature", temperature)
            span.set_attribute("generation.max_tokens", max_tokens)
            span.set_attribute("generation.stream", bool(stream))
            span.set_attribute("tools.count", len(openai_tools))
            span.set_attribute("tools.native", use_native_tools)
            if tool_choice is not None:
                span.set_attribute("tools.choice", str(tool_choice))

            t0 = time.perf_counter()
            active_tools = openai_tools if (use_native_tools and (self.multi_step_tools or not has_tool_response_last)) else None
            active_tool_choice = (
                tool_choice if (active_tools is not None and tool_choice is not None) else None
            )

            if self.uspace_stream_guard is not None and not stream and active_tools is None:
                # U-Space guarded generation: streamed internally with logprobs so that the guard can stop
                # the decoding early; the ADK caller still receives a single final response.
                res = await asyncio.to_thread(
                    query_llama_server,
                    model=self.clean_model_name,
                    messages=messages,
                    temp=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    host=self.host,
                    port=self.port,
                    tools=None,
                    logprobs=True,
                    top_logprobs=int(self.top_logprobs or 20),
                    presence_penalty=self.presence_penalty,
                    frequency_penalty=self.frequency_penalty,
                    grammar=self.grammar,
                    stop_check=self.uspace_stream_guard,
                )
            elif stream:
                loop = asyncio.get_running_loop()
                chunk_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

                def _on_chunk(delta_txt: str) -> None:
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, delta_txt)

                async def _run_stream_worker() -> Dict[str, Any]:
                    try:
                        return await asyncio.to_thread(
                            query_llama_server,
                            model=self.clean_model_name,
                            messages=messages,
                            temp=temperature,
                            max_tokens=max_tokens,
                            stream=True,
                            on_chunk=_on_chunk,
                            host=self.host,
                            port=self.port,
                            tools=active_tools,
                            tool_choice=active_tool_choice,
                            logprobs=self.logprobs,
                            top_logprobs=self.top_logprobs,
                            presence_penalty=self.presence_penalty,
                            frequency_penalty=self.frequency_penalty,
                            grammar=self.grammar if active_tools is None else None,
                        )
                    finally:
                        loop.call_soon_threadsafe(chunk_queue.put_nowait, None)

                worker_task = asyncio.create_task(_run_stream_worker())
                while True:
                    chunk = await chunk_queue.get()
                    if chunk is None:
                        break
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[types.Part(text=chunk)],
                        ),
                        partial=True,
                    )
                res = await worker_task
            else:
                res = await asyncio.to_thread(
                    query_llama_server,
                    model=self.clean_model_name,
                    messages=messages,
                    temp=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                    host=self.host,
                    port=self.port,
                    tools=active_tools,
                    tool_choice=active_tool_choice,
                    logprobs=self.logprobs,
                    top_logprobs=self.top_logprobs,
                    presence_penalty=self.presence_penalty,
                    frequency_penalty=self.frequency_penalty,
                    grammar=self.grammar if active_tools is None else None,
                )

            # Automatic fallback if native tools caused a backend fallback (e.g. template error)
            if use_native_tools and res.get("backend_fallback") and openai_tools:
                messages_fb, _ = self.build_chat_messages(
                    llm_request, openai_tools, use_native_tools=False
                )
                res = await asyncio.to_thread(
                    query_llama_server,
                    model=self.clean_model_name,
                    messages=messages_fb,
                    temp=temperature,
                    max_tokens=max_tokens,
                    host=self.host,
                    port=self.port,
                    tools=None,
                    logprobs=self.logprobs,
                    top_logprobs=self.top_logprobs,
                    presence_penalty=self.presence_penalty,
                    frequency_penalty=self.frequency_penalty,
                    grammar=self.grammar,
                )

            elapsed_s = time.perf_counter() - t0
            raw_resp = res.get("raw_response") or res.get("response") or ""
            clean_text = sanitize_thinking_output(raw_resp).get("clean_text", raw_resp).strip()
            self.last_uspace = res.get("uspace")
            self.last_early_stop = res.get("early_stop_reason")
            self.last_cache_n = int(res.get("cache_n", 0) or 0)

            # Parse tool calls (either structured OpenAI `tool_calls` or inline JSON tool calls)
            parts_out: List[types.Part] = []
            structured_tcs = res.get("tool_calls") or []
            calls_allowed = self.multi_step_tools or not has_tool_response_last
            if structured_tcs and calls_allowed:
                for idx, tc in enumerate(structured_tcs):
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    fn_name = fn.get("name", "")
                    if not fn_name:
                        continue
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            args_dict = json.loads(raw_args, strict=False)
                        except Exception:
                            args_dict = {}
                    elif isinstance(raw_args, dict):
                        args_dict = raw_args
                    else:
                        args_dict = {}
                    tc_id = tc.get("id") or f"call_{fn_name}_{idx + 1}"
                    parts_out.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                id=str(tc_id),
                                name=fn_name,
                                args=args_dict,
                            )
                        )
                    )
            elif declared_names and calls_allowed:
                inline_tcs = parse_inline_tool_calls(clean_text, declared_names)
                for tc in inline_tcs:
                    parts_out.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                id=tc["id"],
                                name=tc["name"],
                                args=tc["args"],
                            )
                        )
                    )

            if not parts_out:
                parts_out.append(types.Part(text=clean_text))

            p_tokens = int(res.get("prompt_eval_count") or max(1, len(str(messages).split())))
            c_tokens = int(res.get("eval_count") or max(1, len(clean_text.split())))
            tps = float(res.get("tps") or (c_tokens / max(0.001, elapsed_s)))

            span.set_attribute("tokens.prompt", p_tokens)
            span.set_attribute("tokens.generated", c_tokens)
            span.set_attribute("tokens_per_second", round(tps, 2))
            span.set_attribute("latency.total_ms", round(elapsed_s * 1000, 2))
            span.set_status(Status(StatusCode.OK))

            usage_meta = types.GenerateContentResponseUsageMetadata(
                prompt_token_count=p_tokens,
                candidates_token_count=c_tokens,
                total_token_count=p_tokens + c_tokens,
            )

            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=parts_out,
                ),
                usage_metadata=usage_meta,
                partial=False,
                custom_metadata={
                    "wall_time_s": elapsed_s,
                    "tps": tps,
                    "model": res.get("model", self.clean_model_name),
                    "backend_fallback": bool(res.get("backend_fallback")),
                    "finish_reason": res.get("finish_reason"),
                    "uspace": res.get("uspace"),
                    "early_stop_reason": res.get("early_stop_reason"),
                    "eval_count": c_tokens,
                },
            )
