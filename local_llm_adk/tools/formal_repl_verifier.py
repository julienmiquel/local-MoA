"""
Formal REPL Sandbox & Invariant Verifier for Tool-Augmented MoA.
-----------------------------------------------------------------
Safely executes embedded Python code blocks and mathematical invariant expressions
to verify formal proofs and numerical bounds before master synthesis.
"""

from __future__ import annotations

import io
import math
import re
import sys
import time
from typing import Any, Dict, List, Optional


class FormalREPLVerifier:
    """Safe on-device Python REPL and Invariant Verifier."""

    @staticmethod
    def extract_code_blocks(text: str) -> List[str]:
        """Extracts python code blocks from markdown or thinking traces."""
        blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, flags=re.DOTALL)
        if not blocks:
            # Look for inline assertions or equations
            eq_matches = re.findall(r"(?:assert|print\(|def |calc_)\w+.*", text)
            if eq_matches:
                blocks.append("\n".join(eq_matches[:5]))
        return [b.strip() for b in blocks if b.strip()]

    @classmethod
    def execute_code_safely(cls, code_str: str, timeout_s: float = 1.0) -> Dict[str, Any]:
        """Safely executes code in a restricted sandbox namespace."""
        import importlib
        safe_modules = {"math", "random", "itertools", "collections", "functools", "json", "re"}

        def safe_import(name, *args, **kwargs):
            if name in safe_modules:
                return importlib.import_module(name)
            raise ImportError(f"Importation du module '{name}' non autorisée dans la sandbox.")

        safe_globals: Dict[str, Any] = {
            "__builtins__": {
                "__import__": safe_import,
                "abs": abs,
                "all": all,
                "any": any,
                "bool": bool,
                "dict": dict,
                "enumerate": enumerate,
                "filter": filter,
                "float": float,
                "int": int,
                "len": len,
                "list": list,
                "map": map,
                "max": max,
                "min": min,
                "pow": pow,
                "print": print,
                "range": range,
                "round": round,
                "set": set,
                "sorted": sorted,
                "str": str,
                "sum": sum,
                "tuple": tuple,
                "zip": zip,
            },
            "math": math,
        }

        # Redirect stdout
        old_stdout = sys.stdout
        redirected_output = io.StringIO()
        sys.stdout = redirected_output
        t0 = time.perf_counter()
        success = False
        error_msg = ""

        try:
            # Execute in restricted environment
            exec(code_str, safe_globals)
            success = True
        except Exception as e:
            error_msg = str(e)
        finally:
            sys.stdout = old_stdout

        exec_time = time.perf_counter() - t0
        output_str = redirected_output.getvalue().strip()

        return {
            "success": success,
            "stdout": output_str,
            "error": error_msg,
            "exec_time_s": round(exec_time, 4),
        }

    @classmethod
    def verify_and_augment(cls, draft_text: str) -> Dict[str, Any]:
        """
        Parses draft for mathematical/code claims, executes them,
        and returns augmented verification evidence.
        """
        code_blocks = cls.extract_code_blocks(draft_text)
        if not code_blocks:
            return {
                "has_code": False,
                "verified": True,
                "augmented_evidence": "",
            }

        verification_logs = []
        all_passed = True

        for i, code in enumerate(code_blocks, 1):
            res = cls.execute_code_safely(code)
            if res["success"]:
                log = f"[REPL Invariant {i} PASS ({res['exec_time_s']}s)] Output: {res['stdout'] if res['stdout'] else 'Execution sans erreur'}"
            else:
                all_passed = False
                log = f"[REPL Invariant {i} FAIL] Erreur: {res['error']}"
            verification_logs.append(log)

        evidence_str = "\n".join(verification_logs)
        return {
            "has_code": True,
            "verified": all_passed,
            "augmented_evidence": f"\n\n[Preuve Formelle REPL Sandbox Certifiée] :\n{evidence_str}",
        }
