"""
Safe Empirical Discovery & Read-Only AST Probe Harness.
-------------------------------------------------------
Executes exploratory unit probes to verify environment state, API versions,
and mathematical properties while strictly preventing destructive mutations.
"""

from __future__ import annotations

import ast
import io
import logging
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("adk.grounding.probe_harness")


class SecurityError(Exception):
    """Raised when an empirical probe contains forbidden mutating operations."""
    pass


class ReadOnlyASTGuard(ast.NodeVisitor):
    """
    Static AST Analyzer blocking destructive commands, file mutations, and OS injections.
    """

    FORBIDDEN_CALL_NAMES = {
        "rmdir", "remove", "unlink", "rmtree", "system", "popen",
        "drop", "truncate", "kill", "terminate", "format", "shutil",
    }

    FORBIDDEN_MODULES = {
        "subprocess", "shutil", "socket", "http.client", "urllib.request", "requests",
    }

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            mod_root = alias.name.split(".")[0]
            if mod_root in self.FORBIDDEN_MODULES:
                raise SecurityError(f"Prohibited import of system/network module: '{alias.name}'")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            mod_root = node.module.split(".")[0]
            if mod_root in self.FORBIDDEN_MODULES:
                raise SecurityError(f"Prohibited import from module: '{node.module}'")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Check function call names
        if isinstance(node.func, ast.Name):
            if node.func.id.lower() in self.FORBIDDEN_CALL_NAMES:
                raise SecurityError(f"Prohibited destructive function call: '{node.func.id}()'")
            if node.func.id == "open":
                # Ensure open() mode is read-only ('r' or omitted)
                if len(node.args) >= 2:
                    mode_arg = node.args[1]
                    if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
                        mode_str = mode_arg.value.lower()
                        if any(c in mode_str for c in ["w", "a", "+", "x"]):
                            raise SecurityError(f"Prohibited mutating file open mode: '{mode_str}'")

        elif isinstance(node.func, ast.Attribute):
            attr_name = node.func.attr.lower()
            if attr_name in self.FORBIDDEN_CALL_NAMES:
                raise SecurityError(f"Prohibited destructive method call: '.{attr_name}()'")

        self.generic_visit(node)


@dataclass
class ProbeExecutionResult:
    """Outcome of an empirical probe execution."""

    success: bool
    output: str
    error: str = ""
    execution_time_s: float = 0.0
    is_safe: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class SafeProbeHarness:
    """
    Isolated Read-Only execution harness for empirical discovery probes.
    """

    @classmethod
    def validate_code_safety(cls, code: str) -> Tuple[bool, str]:
        """Performs AST static security audit."""
        # 1. Regex check for dangerous SQL queries in strings
        if re.search(r"\b(DROP\s+TABLE|TRUNCATE\s+TABLE|DELETE\s+FROM\s+\w+\s*(?:;|$))\b", code, re.I):
            return False, "Dangerous SQL mutation query detected in probe string."

        # 2. Parse AST and run visitor
        try:
            tree = ast.parse(code)
            guard = ReadOnlyASTGuard()
            guard.visit(tree)
            return True, "AST security verification passed (Read-Only Certified)."
        except SecurityError as se:
            return False, f"AST Security Violation: {str(se)}"
        except SyntaxError as syn:
            return False, f"Syntax Error in probe: {str(syn)}"
        except Exception as e:
            return False, f"AST Inspection Error: {str(e)}"

    @classmethod
    def execute_python_probe(
        cls,
        code: str,
        timeout_seconds: float = 2.0,
    ) -> ProbeExecutionResult:
        """
        Safely executes a Python probe in an in-memory isolated namespace.
        Captures stdout and return values without affecting disk or system state.
        """
        t0 = time.perf_counter()
        is_safe, sec_msg = cls.validate_code_safety(code)
        if not is_safe:
            return ProbeExecutionResult(
                success=False,
                output="",
                error=sec_msg,
                execution_time_s=round(time.perf_counter() - t0, 4),
                is_safe=False,
            )

        # Isolated execution namespace
        captured_stdout = io.StringIO()
        old_stdout = sys.stdout

        allowed_modules = {
            "math": __import__("math"),
            "re": __import__("re"),
            "json": __import__("json"),
            "collections": __import__("collections"),
            "itertools": __import__("itertools"),
            "functools": __import__("functools"),
            "random": __import__("random"),
            "string": __import__("string"),
            "asyncio": __import__("asyncio"),
            "time": __import__("time"),
            "typing": __import__("typing"),
            "dataclasses": __import__("dataclasses"),
        }

        def safe_import(name, *args, **kwargs):
            if name in allowed_modules:
                return allowed_modules[name]
            raise SecurityError(f"Prohibited dynamic import: '{name}'")

        safe_globals = {
            "__builtins__": {
                "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
                "dict": dict, "enumerate": enumerate, "float": float, "int": int,
                "len": len, "list": list, "map": map, "max": max, "min": min,
                "print": print, "range": range, "round": round, "set": set,
                "str": str, "sum": sum, "tuple": tuple, "zip": zip,
                "__import__": safe_import,
            },
            **allowed_modules,
        }

        try:
            sys.stdout = captured_stdout
            exec(code, safe_globals)
            sys.stdout = old_stdout
            out_str = captured_stdout.getvalue()
            return ProbeExecutionResult(
                success=True,
                output=out_str.strip() or "[Probe executed successfully with no output]",
                execution_time_s=round(time.perf_counter() - t0, 4),
                is_safe=True,
            )
        except Exception as e:
            sys.stdout = old_stdout
            err_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc(limit=2)}"
            return ProbeExecutionResult(
                success=False,
                output=captured_stdout.getvalue().strip(),
                error=err_msg,
                execution_time_s=round(time.perf_counter() - t0, 4),
                is_safe=True,
            )
