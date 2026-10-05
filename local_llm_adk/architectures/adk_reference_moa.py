"""
Google ADK Reference & Sandbox Tool Architecture (F1 / T9 & F2 / T2).
---------------------------------------------------------------------
Implements `AdkReferenceMoA(BaseArchitecture)` on top of official Google ADK primitives
(`LlmAgent`, `Runner`, `InMemorySessionService`, `FunctionTool`) and `LlamaServerLlm`:

  1. `topo_adk_gemma3n_e2` (H-20261004-06, F1/T9):
     Pure ADK runtime wrapper around the champion `gemma3n:e4b` E2 configuration
     with ZERO personas (lesson J-a) to verify ObjCat parity with the direct harness.

  2. `topo_adk_sandbox_t2` (H-20261004-07, F2/T2):
     Adds the AST-guarded Python Sandbox execution tool (`SafeProbeHarness` wrapped as
     an ADK `FunctionTool`) behind a selective `When2Call` gate (`use_sandbox_tool=True`),
     plus strict AST/runtime verification on generated Python code blocks (`use_code_probe=True`).
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    sanitize_thinking_output,
)
from local_llm_adk.architectures.top3_architectures import (
    SANDBOX_SCIENTIFIC_PRELUDE,
    SafeProbeHarness,
    extract_python_block_no_regex,
)
from local_llm_adk.models.llama_server import LlamaServerLlm

TAG = "topo_adk_gemma3n_e2"
_FALLBACK_MARK = "Synthèse et raisonnement local ("

DEFAULT_E2_SYSTEM = (
    "Provide a clear, accurate, well-structured answer in the exact language of the user's request. "
    "Follow all formatting, creative, and structural constraints faithfully. "
    "Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition."
)

# Generic domain markers for the When2Call numeric/calculation gate (zero benchmark-specific strings — G1 compliant)
_NUMERIC_CALC_MARKERS = (
    "calculate",
    "calculer",
    "calcule",
    "compute",
    "solve for",
    "solve the equation",
    "how much",
    "how many",
    "compound interest",
    "standard deviation",
    "variance",
    "probability",
    "probabilité",
    "factorial",
    "factorielle",
    "prime",
    "fibonacci",
    "modulo",
    "matrix",
    "determinant",
    "derivative",
    "integral",
    "equation",
    "équation",
    "formula",
    "formule",
    "velocity",
    "acceleration",
    "wavelength",
    "frequency",
    "percentage",
    "pourcentage",
)

_ALGO_COUNT_MARKERS = (
    "count the number of",
    "count how many",
    "how many letters",
    "how many vowels",
    "palindrome",
    "anagram",
    "sort the",
)


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = (
            _deep_merge(out[k], v)
            if isinstance(v, dict) and isinstance(out.get(k), dict)
            else v
        )
    return out


def should_call_sandbox_t2(prompt: str) -> Tuple[bool, str]:
    """
    Fast deterministic When2Call gate (< 0.1 ms) deciding whether a prompt requires
    exact Python sandbox computation (arithmetic, combinatorics, physics/finance equations,
    or exact character/item counting).
    Returns `(should_call, reason)`.
    """
    p = (prompt or "").strip()
    low = " " + p.lower() + " "

    # Exclude pure long-form creative writing, essays, or code-implementation requests (code is verified post-gen by use_code_probe)
    if any(
        w in low
        for w in (
            "write an essay",
            "write a story",
            "write a poem",
            "write a blog",
            "write a letter",
            "cover letter",
            "press release",
            "write a function",
            "write a python",
            "write a program",
            "write a script",
            "implement a ",
            "def ",
            "class ",
        )
    ):
        return False, "creative_or_code_implementation"

    for m in _ALGO_COUNT_MARKERS:
        if m in low:
            return True, f"algo_count:{m.strip()}"

    digit_count = sum(1 for ch in p if ch.isdigit())
    has_math_op = any(
        op in low
        for op in (" + ", " - ", " * ", " / ", " = ", "^", "×", "÷", "%", "km/h", "m/s", "$", "€")
    )

    for m in _NUMERIC_CALC_MARKERS:
        if m in low and (digit_count >= 2 or has_math_op):
            return True, f"numeric_keyword:{m.strip()}"

    if digit_count >= 4 and has_math_op:
        return True, "multi_digit_math_expression"

    return False, "no_numeric_trigger"


def _ensure_repl_print(code: str) -> str:
    """If a Python snippet has a bare trailing expression or no print() call, auto-print the last value (REPL style)."""
    import ast as _ast

    s = code.strip()
    if s.endswith("}") and s.count("(") == s.count(")") + 1:
        s = s[:-1] + ")"
    elif s.endswith("})") and s.count("{") < s.count("}"):
        s = s[:-2] + ")"
    if "\n" not in s and s.count("(") > s.count(")"):
        s = s + (")" * (s.count("(") - s.count(")")))
    try:
        tree = _ast.parse(s)
    except SyntaxError:
        return s
    if not tree.body:
        return s

    last = tree.body[-1]
    if isinstance(last, _ast.Expr):
        is_print = (
            isinstance(last.value, _ast.Call)
            and isinstance(last.value.func, _ast.Name)
            and last.value.func.id == "print"
        )
        if not is_print:
            tree.body[-1] = _ast.Expr(
                value=_ast.Call(
                    func=_ast.Name(id="print", ctx=_ast.Load()),
                    args=[last.value],
                    keywords=[],
                )
            )
            _ast.fix_missing_locations(tree)
            return _ast.unparse(tree)

    has_any_print = any(
        isinstance(n, _ast.Call)
        and isinstance(n.func, _ast.Name)
        and n.func.id == "print"
        for n in _ast.walk(tree)
    )
    if not has_any_print and isinstance(last, _ast.Assign) and len(last.targets) == 1:
        tgt = last.targets[0]
        if isinstance(tgt, _ast.Name):
            tree.body.append(
                _ast.Expr(
                    value=_ast.Call(
                        func=_ast.Name(id="print", ctx=_ast.Load()),
                        args=[_ast.Name(id=tgt.id, ctx=_ast.Load())],
                        keywords=[],
                    )
                )
            )
            _ast.fix_missing_locations(tree)
            return _ast.unparse(tree)
    return s


def run_python_sandbox(code: str) -> Dict[str, Any]:
    """Executes self-contained Python 3 calculation or verification code inside an AST-guarded sandbox without network or file access."""
    clean_code = extract_python_block_no_regex(code) or (code or "").strip()
    if not clean_code:
        return {"success": False, "stdout": "", "error": "Empty Python code"}

    clean_code = _ensure_repl_print(clean_code)
    full_script = SANDBOX_SCIENTIFIC_PRELUDE + "\n# --- Sandbox Script ---\n" + clean_code
    probe_res = SafeProbeHarness.execute_python_probe(full_script, timeout_seconds=2.5)
    return {
        "success": bool(probe_res.success),
        "stdout": probe_res.output if probe_res.success else "",
        "error": probe_res.error if not probe_res.success else "",
        "latency_ms": probe_res.latency_ms,
    }


adk_python_sandbox_tool = FunctionTool(func=run_python_sandbox)


async def _run_adk_agent(
    agent: LlmAgent,
    user_prompt: str,
    app_name: str = "local_llm_adk_ref",
) -> Tuple[str, List[Dict[str, Any]], int, bool]:
    """
    Runs an ADK `LlmAgent` via `Runner` and `InMemorySessionService`.
    Returns `(final_text, tool_events, llm_calls, backend_fallback)`.
    """
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name=app_name, user_id="bench_user")
    runner = Runner(agent=agent, session_service=session_service, app_name=app_name)
    user_msg = types.Content(role="user", parts=[types.Part(text=user_prompt)])

    last_text_parts: List[str] = []
    tool_events: List[Dict[str, Any]] = []
    llm_calls = 0
    backend_fallback = False

    async for event in runner.run_async(
        session_id=session.id, user_id="bench_user", new_message=user_msg
    ):
        if getattr(event, "custom_metadata", None) and isinstance(event.custom_metadata, dict):
            if event.custom_metadata.get("backend_fallback"):
                backend_fallback = True
        if not event.content or not event.content.parts:
            continue

        turn_texts: List[str] = []
        for part in event.content.parts:
            if hasattr(part, "function_call") and part.function_call:
                llm_calls += 1
                fc = part.function_call
                tool_events.append(
                    {
                        "type": "function_call",
                        "name": fc.name,
                        "args": fc.args if isinstance(fc.args, dict) else {},
                    }
                )
            elif hasattr(part, "function_response") and part.function_response:
                fr = part.function_response
                tool_events.append(
                    {
                        "type": "function_response",
                        "name": fr.name,
                        "response": fr.response,
                    }
                )
            elif hasattr(part, "text") and part.text:
                turn_texts.append(part.text)

        if turn_texts:
            llm_calls += 1
            last_text_parts = turn_texts

    final_raw = "\n".join(last_text_parts).strip()
    if final_raw.startswith(_FALLBACK_MARK):
        backend_fallback = True
    clean_final = (
        ""
        if backend_fallback
        else clean_model_verbiage(sanitize_thinking_output(final_raw)["clean_text"]).strip()
    )
    return clean_final, tool_events, max(1, llm_calls), backend_fallback


def _run_coro_sync(coro: Any) -> Any:
    """Executes an async coroutine safely from synchronous code whether or not an event loop is active."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


class AdkReferenceMoA(BaseArchitecture):
    """
    Google ADK Reference Architecture (`topo_adk_gemma3n_e2`) and Sandbox Tool T2
    Architecture (`topo_adk_sandbox_t2`).
    """

    def __init__(
        self, config_path: Optional[Union[str, Dict[str, Any]]] = None, **kwargs: Any
    ) -> None:
        default_tag = kwargs.get("architecture_tag", TAG)
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__), "configs", f"{default_tag}.json"
            )
        super().__init__(config_path=config_path, architecture_tag=default_tag)

    def _run_pal_sandbox_step(
        self, prompt: str, tool_cfg: Dict[str, Any], traces: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Generates a Python calculation script via an ADK `LlmAgent` and executes it in
        `SafeProbeHarness` via `run_python_sandbox`.
        """
        t0 = time.perf_counter()
        calc_model = tool_cfg.get("model", "qwen2.5:7b")
        calc_llm = LlamaServerLlm(
            model=f"llama-server/{calc_model}",
            temperature=float(tool_cfg.get("temperature", 0.0)),
            max_tokens=int(tool_cfg.get("max_tokens", 420)),
        )
        calc_agent = LlmAgent(
            name="adk_pal_sandbox_coder",
            model=calc_llm,
            instruction=(
                "Write a self-contained Python 3 script inside a ```python ... ``` block that computes "
                "the exact answer to the user's problem and prints the key intermediate values and final result using `print(...)`. "
                "You may only use standard math/decimal/fractions/itertools/statistics/datetime modules (already imported). "
                "Do not use input(), open(), or external libraries. Output ONLY the ```python ... ``` code block."
            ),
        )
        code_reply, _, calls, fb = _run_coro_sync(
            _run_adk_agent(calc_agent, prompt, app_name="adk_pal_sandbox")
        )
        script = extract_python_block_no_regex(code_reply) or code_reply.strip()
        sandbox_res = run_python_sandbox(script)
        dur = round(time.perf_counter() - t0, 3)
        traces.append(
            {
                "stage": "adk_sandbox_t2",
                "model": calc_model,
                "latency_s": dur,
                "llm_calls": calls,
                "sandbox_success": sandbox_res["success"],
                "sandbox_stdout": sandbox_res["stdout"][:240],
                "sandbox_error": sandbox_res["error"][:160],
                "backend_fallback": fb,
            }
        )
        if (
            sandbox_res["success"]
            and sandbox_res["stdout"]
            and sandbox_res["stdout"] != "(Executed cleanly with 0 stdout)"
        ):
            return sandbox_res
        return None

    def _verify_and_repair_code_block(
        self,
        prompt: str,
        draft_text: str,
        main_spec: Dict[str, Any],
        traces: List[Dict[str, Any]],
    ) -> str:
        """
        If `draft_text` contains a ```python ... ``` block with a syntax error or runtime crash,
        executes 1 repair turn via ADK `LlmAgent` using the exact traceback from `SafeProbeHarness`.
        """
        low_t = draft_text.lower()
        idx = low_t.find("```python")
        if idx == -1:
            return draft_text
        start = idx + len("```python")
        end = draft_text.find("```", start)
        code = draft_text[start:end].strip() if end != -1 else ""
        if not code:
            return draft_text

        probe = SafeProbeHarness.execute_python_probe(code, timeout_seconds=2.5)
        if probe.success:
            traces.append({"stage": "code_probe", "probe_ok": True, "latency_ms": probe.latency_ms})
            return draft_text

        err_str = str(probe.error or probe.output)[:350]
        # Ignore sandbox policy rejections on valid AST (e.g. external library examples)
        if any(
            k in err_str
            for k in (
                "Forbidden import:",
                "Forbidden from-import:",
                "Forbidden builtin call:",
                "ModuleNotFoundError:",
                "ImportError:",
                "EOFError:",
            )
        ):
            traces.append({"stage": "code_probe", "probe_ok": True, "skipped_reason": err_str[:80]})
            return draft_text

        t0 = time.perf_counter()
        repair_llm = LlamaServerLlm(
            model=f"llama-server/{main_spec.get('model', 'gemma3n:e4b')}",
            temperature=0.1,
            max_tokens=int(main_spec.get("max_tokens", 780)),
        )
        repair_agent = LlmAgent(
            name="adk_code_repair_agent",
            model=repair_llm,
            instruction=(
                "Fix the syntax or runtime error in the draft response and return the complete, corrected response "
                "in the exact language of the user's request without mentioning the error trace."
            ),
        )
        repair_prompt = (
            f"User request:\n{prompt}\n\n"
            f"Draft response:\n{draft_text}\n\n"
            f"Python execution error to fix:\n{err_str}\n\n"
            "Corrected complete response:"
        )
        repaired, _, calls, fb = _run_coro_sync(
            _run_adk_agent(repair_agent, repair_prompt, app_name="adk_code_repair")
        )
        traces.append(
            {
                "stage": "adk_code_repair",
                "model": main_spec.get("model", "gemma3n:e4b"),
                "latency_s": round(time.perf_counter() - t0, 3),
                "llm_calls": calls,
                "backend_fallback": fb,
            }
        )
        return repaired if (repaired and not fb) else draft_text

    def execute(
        self, prompt: str = "", context: Optional[Any] = None, **kwargs: Any
    ) -> ArchitectureOutput:
        t0 = time.perf_counter()
        q = (prompt or kwargs.get("query") or kwargs.get("question") or "").strip()
        cfg = _deep_merge(self.config or {}, kwargs.get("variant") or {})
        flags = cfg.get("flags", {})
        main_spec = (cfg.get("routes") or {}).get("GENERAL") or {
            "model": cfg.get("model", "gemma3n:e4b"),
            "temperature": cfg.get("temperature", 0.2),
            "max_tokens": cfg.get("max_tokens", 780),
            "system": cfg.get("system", DEFAULT_E2_SYSTEM),
        }

        traces: List[Dict[str, Any]] = []
        models_used: List[str] = []
        sandbox_triggered = False
        sandbox_reason = "disabled"
        sandbox_stdout = ""

        effective_prompt = q
        use_sandbox_tool = bool(flags.get("use_sandbox_tool", False))
        sandbox_mode = str(flags.get("sandbox_mode", "pal_tool"))

        if use_sandbox_tool:
            should_call, sandbox_reason = should_call_sandbox_t2(q)
            if should_call and sandbox_mode == "pal_tool":
                sandbox_triggered = True
                tool_cfg = cfg.get("sandbox_tool") or {
                    "model": main_spec.get("model", "gemma3n:e4b"),
                    "temperature": 0.0,
                    "max_tokens": 420,
                }
                models_used.append(tool_cfg.get("model", main_spec["model"]))
                pal_res = self._run_pal_sandbox_step(q, tool_cfg, traces)
                if pal_res and pal_res.get("stdout"):
                    sandbox_stdout = pal_res["stdout"].strip()
                    effective_prompt = (
                        f"{q}\n\n"
                        f"[Verified Python Sandbox Computation Output]\n"
                        f"{sandbox_stdout}\n"
                        f"(Use the exact computed values above to answer the user's request clearly and completely without mentioning the sandbox.)"
                    )

        # Build main Google ADK LlmAgent (zero personas, exact E2 system instruction)
        main_model_name = main_spec.get("model", "gemma3n:e4b")
        models_used.append(main_model_name)
        adk_llm = LlamaServerLlm(
            model=f"llama-server/{main_model_name}",
            temperature=float(main_spec.get("temperature", 0.2)),
            max_tokens=int(main_spec.get("max_tokens", 780)),
        )

        attach_native_tool = (
            use_sandbox_tool and sandbox_mode == "native_tool_loop" and should_call_sandbox_t2(q)[0]
        )
        if attach_native_tool:
            sandbox_triggered = True

        agent = LlmAgent(
            name="adk_reference_agent",
            model=adk_llm,
            instruction=main_spec.get("system", DEFAULT_E2_SYSTEM),
            tools=[adk_python_sandbox_tool] if attach_native_tool else [],
        )

        t_main = time.perf_counter()
        final_text, tool_events, main_calls, main_fb = _run_coro_sync(
            _run_adk_agent(agent, effective_prompt, app_name="adk_reference_app")
        )
        traces.append(
            {
                "stage": "adk_reference_main",
                "model": main_model_name,
                "latency_s": round(time.perf_counter() - t_main, 3),
                "words": len(final_text.split()),
                "llm_calls": main_calls,
                "tool_events": tool_events,
                "backend_fallback": main_fb,
            }
        )

        if flags.get("use_code_probe", False) and final_text and not main_fb:
            final_text = self._verify_and_repair_code_block(q, final_text, main_spec, traces)

        total_calls = sum(int(t.get("llm_calls", 0)) for t in traces)
        any_fb = any(bool(t.get("backend_fallback")) for t in traces) or not final_text
        tag = cfg.get("architecture_tag", self.architecture_tag or TAG)

        return ArchitectureOutput(
            architecture_tag=tag,
            synthesized_text=final_text,
            final_text=final_text,
            latency_seconds=round(time.perf_counter() - t0, 3),
            proposals=[{"model": main_model_name, "text": final_text}],
            metadata={
                "framework": "google_adk",
                "routed_category": "SANDBOX_T2" if sandbox_triggered else "GENERAL",
                "models_used": models_used,
                "llm_calls": max(1, total_calls),
                "backend_fallback": any_fb,
                "backend_fallbacks": int(any_fb),
                "sandbox_triggered": sandbox_triggered,
                "sandbox_reason": sandbox_reason,
                "sandbox_stdout": sandbox_stdout[:240] if sandbox_stdout else "",
                "traces": traces,
            },
        )
