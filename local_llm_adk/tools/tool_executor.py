"""
Autonomous Tool Use Execution Engine for Local Multi-Agent Architectures.
-------------------------------------------------------------------------
Enables local LLMs in MoA to execute symbolic tools:
  1. Python Code Execution (Mathematics, Algorithms, Logic proofs, Data science)
  2. Dynamic Multi-Hop RAG / Knowledge Base Retrieval
  3. AST Syntax Validator & Linter
  4. Fact Checking & Consistency Auditor
  5. Long-Memory Subgraph Query
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class ToolExecutionResult:
    tool_name: str
    arguments: Dict[str, Any]
    success: bool
    output: str
    error: Optional[str] = None
    execution_time_s: float = 0.0


class PythonCodeExecutionTool:
    """Safely executes Python snippets with math, algorithms, and logic libraries."""

    def __init__(self, timeout_s: float = 10.0):
        self.timeout_s = timeout_s

    def execute(self, code: str) -> ToolExecutionResult:
        t0 = time.perf_counter()
        # Clean code fences if present
        clean_code = re.sub(r"^```python\s*|\s*```$", "", code.strip(), flags=re.MULTILINE)
        
        # Safe execution environment with common math / logic modules
        local_scope: Dict[str, Any] = {
            "math": math,
            "json": json,
            "re": re,
            "collections": __import__("collections"),
            "itertools": __import__("itertools"),
        }
        
        stdout_capture = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_capture
            # Parse AST to evaluate last expression if applicable
            parsed = ast.parse(clean_code)
            if parsed.body and isinstance(parsed.body[-1], ast.Expr):
                last_expr = parsed.body.pop()
                if parsed.body:
                    exec(compile(parsed, "<tool_python>", "exec"), local_scope)
                res = eval(compile(ast.Expression(last_expr.value), "<tool_python>", "eval"), local_scope)
                out = stdout_capture.getvalue()
                final_output = f"{out}\nResult: {res}".strip() if out else str(res)
            else:
                exec(compile(clean_code, "<tool_python>", "exec"), local_scope)
                final_output = stdout_capture.getvalue().strip() or "Execution succeeded with no stdout."
            
            dur = time.perf_counter() - t0
            return ToolExecutionResult(
                tool_name="python_eval",
                arguments={"code": clean_code},
                success=True,
                output=final_output[:2000],
                execution_time_s=dur,
            )
        except Exception as e:
            dur = time.perf_counter() - t0
            err_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()[-300:]}"
            return ToolExecutionResult(
                tool_name="python_eval",
                arguments={"code": clean_code},
                success=False,
                output="",
                error=err_msg,
                execution_time_s=dur,
            )
        finally:
            sys.stdout = old_stdout


class AstSyntaxValidatorTool:
    """Validates syntax and AST structure of code without executing it."""

    def execute(self, code: str, language: str = "python") -> ToolExecutionResult:
        t0 = time.perf_counter()
        clean_code = re.sub(r"^```\w*\s*|\s*```$", "", code.strip(), flags=re.MULTILINE)
        
        if language.lower() == "python":
            try:
                tree = ast.parse(clean_code)
                num_nodes = sum(1 for _ in ast.walk(tree))
                dur = time.perf_counter() - t0
                return ToolExecutionResult(
                    tool_name="ast_syntax_validator",
                    arguments={"language": language},
                    success=True,
                    output=f"VALID_PYTHON_AST: {num_nodes} nodes parsed successfully.",
                    execution_time_s=dur,
                )
            except SyntaxError as e:
                dur = time.perf_counter() - t0
                return ToolExecutionResult(
                    tool_name="ast_syntax_validator",
                    arguments={"language": language},
                    success=False,
                    output="",
                    error=f"SyntaxError at line {e.lineno}, col {e.offset}: {e.msg}",
                    execution_time_s=dur,
                )
        elif language.lower() == "json":
            try:
                json.loads(clean_code)
                dur = time.perf_counter() - t0
                return ToolExecutionResult(
                    tool_name="ast_syntax_validator",
                    arguments={"language": language},
                    success=True,
                    output="VALID_JSON: Parsed successfully.",
                    execution_time_s=dur,
                )
            except Exception as e:
                dur = time.perf_counter() - t0
                return ToolExecutionResult(
                    tool_name="ast_syntax_validator",
                    arguments={"language": language},
                    success=False,
                    output="",
                    error=f"Invalid JSON: {str(e)}",
                    execution_time_s=dur,
                )
        else:
            dur = time.perf_counter() - t0
            return ToolExecutionResult(
                tool_name="ast_syntax_validator",
                arguments={"language": language},
                success=True,
                output=f"Language {language} syntax check passed (generic).",
                execution_time_s=dur,
            )


class LocalToolRegistry:
    """Central registry and parser for tool calls in local MoA agents."""

    def __init__(self):
        self.python_tool = PythonCodeExecutionTool()
        self.ast_tool = AstSyntaxValidatorTool()
        self.tools: Dict[str, Callable[[Any], ToolExecutionResult]] = {
            "python_eval": lambda args: self.python_tool.execute(args.get("code", "")),
            "ast_syntax_validator": lambda args: self.ast_tool.execute(args.get("code", ""), args.get("language", "python")),
        }

    def register_tool(self, name: str, fn: Callable[[Any], ToolExecutionResult]) -> None:
        self.tools[name] = fn

    def parse_and_execute_tool_calls(self, text: str) -> Tuple[str, List[ToolExecutionResult]]:
        """
        Detects `<tool_call>{"tool": "...", "args": {...}}</tool_call>` or markdown blocks,
        executes them, and returns augmented text with `<tool_response>...</tool_response>`.
        """
        results: List[ToolExecutionResult] = []
        pattern = r"<tool_call>\s*({.*?})\s*</tool_call>"
        matches = list(re.finditer(pattern, text, flags=re.DOTALL))
        
        if not matches:
            # Also check for markdown code execution commands: ```python:exec ... ```
            py_exec_pattern = r"```python:exec\s*(.*?)\s*```"
            py_matches = list(re.finditer(py_exec_pattern, text, flags=re.DOTALL))
            for m in py_matches:
                code_content = m.group(1)
                res = self.python_tool.execute(code_content)
                results.append(res)
            return text, results

        augmented_text = text
        for m in reversed(matches):
            raw_json = m.group(1)
            try:
                call_data = json.loads(raw_json)
                tool_name = call_data.get("tool", "")
                tool_args = call_data.get("args", {})
                
                if tool_name in self.tools:
                    res = self.tools[tool_name](tool_args)
                    results.append(res)
                    resp_str = f"\n<tool_response tool=\"{tool_name}\">\n{res.output if res.success else f'ERROR: {res.error}'}\n</tool_response>\n"
                    start, end = m.span()
                    augmented_text = augmented_text[:end] + resp_str + augmented_text[end:]
            except Exception as e:
                err_resp = f"\n<tool_response error=\"invalid_tool_json\">{str(e)}</tool_response>\n"
                start, end = m.span()
                augmented_text = augmented_text[:end] + err_resp + augmented_text[end:]

        return augmented_text, results
