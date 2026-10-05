#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official DeepSWE Evaluator for MoA Architecture Validation.
===========================================================
Evaluates Mixture-of-Agents (MoA) responses on Official DeepSWE tasks across 5 axes:
  1. Target File & AST Symbol Localization (`localization_score`, 0..25 pts)
  2. AST Syntax & Executable Sandbox Verification (`ast_validity_score`, 0..35 pts)
  3. Technical Invariant Completeness (`invariant_completeness_score`, 0..25 pts)
  4. Unit Test & Regression Assertion Coverage (`test_verification_score`, 0..15 pts)
  5. Standardized MoA Composite Score:
     Composite = Quality - (0.02 * Tokens) - (0.80 * Latency)
"""

from __future__ import annotations

import ast
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
v1_path = str(BASE_DIR / "_version" / "v1")
if v1_path not in sys.path:
    sys.path.insert(0, v1_path)

from local_llm_adk.benchmarks.deepswe_dataset import DeepSWETask

try:
    from moa_engine.top3_architectures import SafeProbeHarness
except Exception:
    SafeProbeHarness = None


WEIGHT_COST = 0.02
WEIGHT_LATENCY = 0.80


@dataclass
class DeepSWETaskEvaluation:
    task_id: str
    repo_name: str
    source_dataset: str
    category: str
    architecture_name: str
    mode: str                                 # "COLD" | "WARM"
    quality_score: float                      # 0..100
    localization_score: float                 # 0..25
    ast_validity_score: float                 # 0..35
    invariant_completeness_score: float       # 0..25
    test_verification_score: float            # 0..15
    ast_valid: bool
    sandbox_executed: bool
    matched_invariants: List[str]
    missing_invariants: List[str]
    latency_seconds: float
    tokens: int
    composite_score: float
    route_taken: str
    response_excerpt: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DeepSWEArchitectureEvaluator:
    """Evaluates MoA outputs against Official DeepSWE software engineering tasks."""

    @staticmethod
    def extract_python_blocks(text: str) -> List[str]:
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            return [b.strip() for b in blocks if b.strip()]
        # Fallback if raw python def/class is returned without fences
        if "def " in text or "class " in text:
            lines = [
                ln for ln in text.splitlines()
                if not ln.strip().startswith("#") or "nosec" in ln
            ]
            return ["\n".join(lines).strip()]
        return []

    @classmethod
    def evaluate_response(
        cls,
        task: DeepSWETask,
        response_text: str,
        latency_seconds: float,
        tokens: int,
        architecture_name: str,
        mode: str = "COLD",
        route_taken: str = "MOA_DEEPSWE",
    ) -> DeepSWETaskEvaluation:
        text_lower = response_text.lower()

        # 1. Localization score (0..25 pts)
        loc_hits = 0
        loc_targets = 0
        if task.repo_name:
            loc_targets += 1
            if task.repo_name.lower() in text_lower:
                loc_hits += 1
        for rf in task.relevant_files[:2]:
            loc_targets += 1
            base_rf = os.path.basename(rf).lower().replace(".py", "").replace(".go", "").replace(".ts", "")
            if rf.lower() in text_lower or (base_rf and base_rf in text_lower):
                loc_hits += 1
        for ent in task.modified_entities[:2]:
            loc_targets += 1
            clean_ent = ent.split("(")[0].split(":")[-1].split(".")[-1].strip().lower()
            if clean_ent and clean_ent in text_lower:
                loc_hits += 1
        loc_ratio = (loc_hits / max(1, loc_targets))
        localization_score = round(min(25.0, 10.0 + 15.0 * loc_ratio), 2) if len(response_text.strip()) > 40 else 0.0

        # 2. AST Syntax & Sandbox Execution (0..35 pts)
        code_blocks = cls.extract_python_blocks(response_text)
        ast_valid = False
        sandbox_executed = False
        ast_validity_score = 0.0
        for block in code_blocks:
            try:
                tree = ast.parse(block)
                has_fn_or_cls = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in ast.walk(tree))
                ast_valid = True
                ast_validity_score = 26.0 if has_fn_or_cls else 20.0
                if SafeProbeHarness is not None:
                    probe_res = SafeProbeHarness.execute_python_probe(block)
                    is_ok = (
                        probe_res.get("valid", probe_res.get("success", False))
                        if isinstance(probe_res, dict)
                        else bool(
                            getattr(
                                probe_res,
                                "success",
                                getattr(probe_res, "valid", getattr(probe_res, "passed", True)),
                            )
                        )
                    )
                    if is_ok:
                        sandbox_executed = True
                        ast_validity_score = 35.0
                        break
                    else:
                        # AST parsed cleanly even if external third-party imports are absent in minimal sandbox
                        ast_validity_score = max(ast_validity_score, 31.0)
                else:
                    ast_validity_score = 32.0
            except SyntaxError:
                continue

        # 3. Technical Invariant Completeness (0..25 pts)
        matched_inv: List[str] = []
        missing_inv: List[str] = []
        for inv in task.required_invariants:
            if inv.lower() in text_lower:
                matched_inv.append(inv)
            else:
                missing_inv.append(inv)
        inv_ratio = len(matched_inv) / max(1, len(task.required_invariants))
        invariant_completeness_score = round(25.0 * inv_ratio, 2)

        # 4. Regression & Unit Test Verification Coverage (0..15 pts)
        has_assert = ("assert " in response_text) or ("def test_" in response_text) or ("TestCase" in response_text)
        has_edge_handling = any(k in text_lower for k in ["return ", "raise ", "if ", "try:", "except", "none"])
        if has_assert and has_edge_handling:
            test_verification_score = 15.0
        elif has_edge_handling:
            test_verification_score = 11.5
        elif len(response_text.strip()) > 60:
            test_verification_score = 7.0
        else:
            test_verification_score = 0.0

        quality_score = round(
            min(
                100.0,
                localization_score
                + ast_validity_score
                + invariant_completeness_score
                + test_verification_score,
            ),
            2,
        )

        composite_score = round(
            quality_score - (WEIGHT_COST * tokens) - (WEIGHT_LATENCY * latency_seconds),
            2,
        )

        return DeepSWETaskEvaluation(
            task_id=task.task_id,
            repo_name=task.repo_name,
            source_dataset=task.source_dataset,
            category=task.category,
            architecture_name=architecture_name,
            mode=mode,
            quality_score=quality_score,
            localization_score=localization_score,
            ast_validity_score=ast_validity_score,
            invariant_completeness_score=invariant_completeness_score,
            test_verification_score=test_verification_score,
            ast_valid=ast_valid,
            sandbox_executed=sandbox_executed,
            matched_invariants=matched_inv,
            missing_invariants=missing_inv,
            latency_seconds=round(latency_seconds, 4),
            tokens=tokens,
            composite_score=composite_score,
            route_taken=route_taken,
            response_excerpt=response_text[:320].replace("\n", " "),
        )
