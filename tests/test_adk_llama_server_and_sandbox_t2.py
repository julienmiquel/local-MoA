"""
Unit & Integration Tests for F1/T9 (LlamaServerLlm ADK Adapter + MCP v2 Compat)
and F2/T2 (SafeProbeHarness Sandbox FunctionTool + When2Call Gate).
"""

from __future__ import annotations

import unittest
from google.adk.models import LLMRegistry, LlmRequest
from google.adk.tools import FunctionTool
from google.genai import types

from local_llm_adk.architectures.adk_reference_moa import (
    AdkReferenceMoA,
    adk_python_sandbox_tool,
    run_python_sandbox,
    should_call_sandbox_t2,
)
from local_llm_adk.architectures.registry import get_architecture
from local_llm_adk.models.llama_server import (
    LlamaServerLlm,
    ensure_mcp_v2_compat,
    extract_openai_tools,
    parse_inline_tool_calls,
)


class TestAdkLlamaServerAndSandboxT2(unittest.TestCase):
    def test_mcp_v2_compat_and_mcptoolset_import(self) -> None:
        self.assertTrue(ensure_mcp_v2_compat())
        from google.adk.tools.mcp_tool import MCPToolset

        self.assertIsNotNone(MCPToolset)

    def test_llm_registry_resolves_llama_server(self) -> None:
        cls1 = LLMRegistry.resolve("llama-server/gemma3n:e4b")
        cls2 = LLMRegistry.resolve("local:llama-server/qwen2.5:7b")
        self.assertIs(cls1, LlamaServerLlm)
        self.assertIs(cls2, LlamaServerLlm)
        inst = LlamaServerLlm(model="llama-server/gemma3n:e4b")
        self.assertEqual(inst.clean_model_name, "gemma3n:e4b")

    def test_extract_openai_tools_and_message_roundtrip(self) -> None:
        req = LlmRequest()
        req.append_tools([adk_python_sandbox_tool])
        openai_tools, names = extract_openai_tools(req)
        self.assertIn("run_python_sandbox", names)
        self.assertEqual(len(openai_tools), 1)
        fn = openai_tools[0]["function"]
        self.assertEqual(fn["name"], "run_python_sandbox")
        self.assertIn("code", fn["parameters"]["properties"])

        # Multi-turn history with function_call and function_response
        req.contents = [
            types.Content(role="user", parts=[types.Part(text="Calculate 17! / 15!")]),
            types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            id="call_1",
                            name="run_python_sandbox",
                            args={"code": "print(math.factorial(17)//math.factorial(15))"},
                        )
                    )
                ],
            ),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="call_1",
                            name="run_python_sandbox",
                            response={"success": True, "stdout": "272"},
                        )
                    )
                ],
            ),
        ]
        llm_qwen = LlamaServerLlm(model="llama-server/qwen2.5:7b")
        msgs_native, has_tr = llm_qwen.build_chat_messages(req, openai_tools, use_native_tools=True)
        self.assertTrue(has_tr)
        self.assertEqual(msgs_native[-1]["role"], "tool")
        self.assertIn("272", msgs_native[-1]["content"])

        llm_gemma = LlamaServerLlm(model="llama-server/gemma3n:e4b")
        msgs_prompt, has_tr2 = llm_gemma.build_chat_messages(req, openai_tools, use_native_tools=False)
        self.assertTrue(has_tr2)
        self.assertIn("[TOOL RESULT for run_python_sandbox]", msgs_prompt[-1]["content"])

    def test_parse_inline_tool_calls(self) -> None:
        raw = '<tool_call>\n{"name": "run_python_sandbox", "arguments": {"code": "print(6*7)"}}\n</tool_call>'
        calls = parse_inline_tool_calls(raw, {"run_python_sandbox"})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "run_python_sandbox")
        self.assertEqual(calls[0]["args"]["code"], "print(6*7)")

    def test_run_python_sandbox_safety_and_math(self) -> None:
        ok = run_python_sandbox("print(comb(12, 4) * factorial(3))")
        self.assertTrue(ok["success"])
        self.assertEqual(ok["stdout"].strip(), "2970")

        blocked = run_python_sandbox("import os\nprint(os.listdir('.'))")
        self.assertFalse(blocked["success"])
        self.assertIn("Forbidden import: os", blocked["error"])

        blocked_open = run_python_sandbox("print(open('/etc/passwd').read())")
        self.assertFalse(blocked_open["success"])
        self.assertIn("Forbidden builtin call: open", blocked_open["error"])

    def test_when2call_sandbox_gate(self) -> None:
        call1, r1 = should_call_sandbox_t2(
            "Calculate the compound interest on $12,500 at 4.5% annual rate over 7 years."
        )
        self.assertTrue(call1, r1)
        call2, r2 = should_call_sandbox_t2(
            "Write a short story about a lighthouse keeper in Brittany."
        )
        self.assertFalse(call2, r2)

    def test_when2call_research_gate_and_adaptive_budget(self) -> None:
        from local_llm_adk.architectures.adk_reference_moa import (
            _needs_extended_token_budget,
            adk_encyclopedia_tool,
            should_call_research_t1,
        )

        self.assertIsNotNone(adk_encyclopedia_tool)
        c1, r1 = should_call_research_t1("Who was the first Emperor of the Qin dynasty and when did he rule?")
        self.assertTrue(c1, r1)
        c2, r2 = should_call_research_t1("Write a poem about autumn leaves falling in a quiet park.")
        self.assertFalse(c2, r2)
        self.assertTrue(_needs_extended_token_budget("Generate 35 titles for chapters of a self-help book."))
        self.assertFalse(_needs_extended_token_budget("Give me 5 tips for better sleep."))

    def test_registry_loads_adk_architectures(self) -> None:
        a1 = get_architecture("topo_adk_gemma3n_e2")
        a2 = get_architecture("topo_adk_sandbox_t2")
        a3 = get_architecture("topo_adk_research_t1")
        self.assertIsInstance(a1, AdkReferenceMoA)
        self.assertIsInstance(a2, AdkReferenceMoA)
        self.assertIsInstance(a3, AdkReferenceMoA)

    def test_extract_openai_tool_choice_and_native_gemma_support(self) -> None:
        from local_llm_adk.models.llama_server import extract_openai_tool_choice

        llm_gemma = LlamaServerLlm(model="llama-server/gemma3n:e4b")
        llm_qwen = LlamaServerLlm(model="llama-server/qwen2.5:7b")
        self.assertTrue(llm_gemma._model_supports_native_openai_tools())
        self.assertTrue(llm_qwen._model_supports_native_openai_tools())

        req = LlmRequest()
        req.config = types.GenerateContentConfig(
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY,
                    allowed_function_names=["run_python_sandbox"],
                )
            )
        )
        tc_single = extract_openai_tool_choice(req, {"run_python_sandbox", "other_tool"})
        self.assertEqual(
            tc_single,
            {"type": "function", "function": {"name": "run_python_sandbox"}},
        )

        req.config.tool_config.function_calling_config.allowed_function_names = None
        self.assertEqual(extract_openai_tool_choice(req, {"run_python_sandbox"}), "required")

        req.config.tool_config.function_calling_config.mode = types.FunctionCallingConfigMode.NONE
        self.assertEqual(extract_openai_tool_choice(req, {"run_python_sandbox"}), "none")

        req.config.tool_config.function_calling_config.mode = types.FunctionCallingConfigMode.AUTO
        self.assertEqual(extract_openai_tool_choice(req, {"run_python_sandbox"}), "auto")

    def test_gemma3n_jinja_template_capabilities(self) -> None:
        import os
        import subprocess

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tpl_path = os.path.join(root, "local_llm_adk", "configs", "templates", "gemma3n_tool_use.jinja")
        preset_path = os.path.join(root, "local_llm_adk", "configs", "llama_models_preset.ini")
        self.assertTrue(os.path.exists(tpl_path))
        self.assertTrue(os.path.exists(preset_path))

        analyzer = os.path.join(root, "llama.cpp", "build", "bin", "llama-template-analysis")
        if os.path.exists(analyzer):
            proc = subprocess.run(
                [analyzer, "--template-file", tpl_path],
                capture_output=True,
                text=True,
                check=True,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            self.assertIn("supports_tools", out)
            self.assertIn("supports_tool_calls", out)
            self.assertIn("supports_parallel_tool_calls", out)

    def test_sse_streaming_and_zero_text_loss_factorization(self) -> None:
        import asyncio
        from unittest.mock import patch
        from local_llm_adk.architectures.top3_architectures import AdkLlamaServerModel
        from local_llm_adk.architectures.google_adk_supreme_moa import LocalLlamaServerLlm

        self.assertTrue(issubclass(AdkLlamaServerModel, LlamaServerLlm))
        self.assertTrue(issubclass(LocalLlamaServerLlm, LlamaServerLlm))

        def _fake_query_llama_server(**kwargs):
            on_chunk = kwargs.get("on_chunk")
            chunks = ["Bonjour ", "voici ", "le résultat exact : 42."]
            if kwargs.get("stream") and on_chunk:
                for c in chunks:
                    on_chunk(c)
            full_txt = "".join(chunks)
            return {
                "response": full_txt,
                "raw_response": full_txt,
                "tool_calls": [],
                "finish_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 7,
                "tps": 48.0,
                "model": "gemma3n_e4b",
                "backend_fallback": False,
            }

        async def _run():
            req = LlmRequest(
                contents=[types.Content(role="user", parts=[types.Part(text="Test stream")])]
            )
            llm = LlamaServerLlm(model="llama-server/gemma3n:e4b")
            adk_legacy = AdkLlamaServerModel(model="gemma3n:e4b")
            with patch("local_llm_adk.models.llama_server.query_llama_server", side_effect=_fake_query_llama_server):
                partials = []
                final_text = ""
                async for resp in llm.generate_content_async(req, stream=True):
                    if resp.partial:
                        partials.append(resp.content.parts[0].text)
                    else:
                        final_text = resp.content.parts[0].text

                legacy_text = ""
                async for resp in adk_legacy.generate_content_async(req, stream=False):
                    legacy_text = resp.content.parts[0].text

            self.assertEqual("".join(partials), "Bonjour voici le résultat exact : 42.")
            self.assertEqual(final_text, "Bonjour voici le résultat exact : 42.")
            self.assertEqual(legacy_text, final_text)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
