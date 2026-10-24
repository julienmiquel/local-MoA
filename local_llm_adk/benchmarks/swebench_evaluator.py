#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Official SWE-bench Verified Deterministic Multi-Axis Evaluator (`SWEBenchEvaluator`).
=====================================================================================
Evaluates Mixture-of-Agents (MoA) and Mono-Model responses on `princeton-nlp/SWE-bench_Verified`
tasks across 4 deterministic software engineering axes (total = 100 pts):

  1. File & AST Symbol Localization (`localization_score`, 0..25 pts):
     - Target file path / module identification (0..15 pts)
     - Target AST function / method / class identification (0..10 pts)

  2. AST Syntax Validity & Isolated Sandbox Execution (`ast_sandbox_score`, 0..30 pts):
     - Python code extraction (` ```python ` or reconstructed from ` ```diff `)
     - `ast.parse` + `compile(..., "exec")` verification (0..15 pts)
     - Isolated subprocess execution (`timeout=4s`) of self-contained patch & tests (0..15 pts)

  3. Gold Patch Structural & Token F1 Alignment (`patch_alignment_score`, 0..30 pts):
     - Identifier & control-flow token recall/F1 against the added lines (`+`) of the
       official SWE-bench Verified gold commit diff (`added_code_lines`) (0..22 pts)
     - AST definition alignment with modified functions/classes (0..8 pts)

  4. Regression Test & Edge-Case Assertion Coverage (`test_verification_score`, 0..15 pts):
     - Presence of `def test_...` and `assert` statements (0..10 pts)
     - Alignment with `FAIL_TO_PASS` test targets & defensive boundary checks (0..5 pts)
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Set, Tuple

_PYTHON_STOPWORDS: Set[str] = {
    "def", "class", "return", "self", "cls", "None", "True", "False",
    "import", "from", "as", "pass", "in", "is", "not", "and", "or",
    "for", "while", "if", "elif", "else", "try", "except", "finally",
    "with", "yield", "lambda", "raise", "assert", "break", "continue",
}

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{1,}\b")


@dataclass
class SWEBenchEvaluationResult:
    instance_id: str
    repo: str
    difficulty: str
    quality_score: float                  # 0..100 total
    localization_score: float             # 0..25
    ast_sandbox_score: float              # 0..30
    patch_alignment_score: float          # 0..30
    test_verification_score: float        # 0..15
    ast_valid: bool
    sandbox_ok: bool
    file_localized: bool
    matched_entities: List[str] = field(default_factory=list)
    gold_token_recall_pct: float = 0.0
    critique: str = ""

    @property
    def task_success(self) -> bool:
        return bool(self.ast_valid and self.file_localized and self.quality_score >= 65.0)

    @property
    def rationale(self) -> str:
        return self.critique

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["task_success"] = self.task_success
        return d


class SWEBenchEvaluator:
    """Deterministic multi-axis evaluator for SWE-bench Verified responses."""

    @staticmethod
    def extract_code_blocks(response_text: str) -> List[str]:
        """Extracts Python code blocks (or reconstructs Python lines from unified diff blocks)."""
        if not response_text:
            return []

        py_blocks = re.findall(
            r"```(?:python|py)\s*\n(.*?)```",
            response_text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        cleaned_py = [b.strip() for b in py_blocks if b.strip()]
        if cleaned_py:
            return cleaned_py

        # Generic fenced blocks that look like Python
        generic_blocks = re.findall(r"```\s*\n(.*?)```", response_text, flags=re.DOTALL)
        for gb in generic_blocks:
            s = gb.strip()
            if s and ("def " in s or "class " in s or "import " in s or "return " in s):
                cleaned_py.append(s)
        if cleaned_py:
            return cleaned_py

        # Diff blocks: extract context and '+' lines
        diff_blocks = re.findall(
            r"```(?:diff|patch)\s*\n(.*?)```",
            response_text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        for db in diff_blocks:
            lines = []
            for ln in db.splitlines():
                if ln.startswith(("+++", "---", "@@", "diff ", "index ")):
                    continue
                if ln.startswith("+"):
                    lines.append(ln[1:])
                elif not ln.startswith("-"):
                    lines.append(ln[1:] if ln.startswith(" ") else ln)
            joined = "\n".join(lines).strip()
            if joined:
                cleaned_py.append(joined)
        return cleaned_py

    @staticmethod
    def _check_ast_and_sandbox(blocks: List[str]) -> Tuple[bool, bool, Set[str], str]:
        """
        Returns (ast_valid, sandbox_ok, defined_ast_names, diag_msg).
        """
        if not blocks:
            return False, False, set(), "No Python/diff code block found"

        valid_blocks: List[str] = []
        defined_names: Set[str] = set()
        syntax_errors: List[str] = []

        for blk in blocks:
            try:
                tree = ast.parse(blk)
                compile(tree, "<swebench_candidate>", "exec")
                valid_blocks.append(blk)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        defined_names.add(node.name)
            except SyntaxError as e:
                syntax_errors.append(f"SyntaxError line {e.lineno}: {e.msg}")
            except Exception as e:
                syntax_errors.append(str(e))

        if not valid_blocks:
            return False, False, defined_names, "; ".join(syntax_errors[:2]) or "AST invalid"

        # Try running the most complete valid block (or combined valid blocks) in an isolated subprocess
        combined_code = "\n\n".join(valid_blocks)
        runner_suffix = (
            "\n\n# Auto-run any self-contained zero-arg test_* functions\n"
            "for _name, _obj in list(globals().items()):\n"
            "    if _name.startswith('test_') and callable(_obj):\n"
            "        import inspect as _insp\n"
            "        try:\n"
            "            _sig = _insp.signature(_obj)\n"
            "            _req = [p for p in _sig.parameters.values() if p.default is _insp.Parameter.empty]\n"
            "            if not _req:\n"
            "                _obj()\n"
            "        except Exception:\n"
            "            raise\n"
        )
        script_text = combined_code + runner_suffix

        sandbox_ok = False
        diag_msg = "AST valid"
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(script_text)
                tf_path = tf.name
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", tf_path],
                    capture_output=True,
                    text=True,
                    timeout=4.0,
                )
                if proc.returncode == 0:
                    sandbox_ok = True
                    diag_msg = "AST valid + Sandbox exec PASS"
                else:
                    err_tail = (proc.stderr or "").strip().splitlines()
                    last_err = err_tail[-1] if err_tail else f"rc={proc.returncode}"
                    # If it failed only on external third-party import (e.g. django/astropy internal module),
                    # record partial credit in AST score while noting the import context.
                    if "ModuleNotFoundError" in (proc.stderr or "") or "ImportError" in (proc.stderr or ""):
                        diag_msg = f"AST valid (repo import in standalone sandbox: {last_err[:90]})"
                    else:
                        diag_msg = f"AST valid, runtime error: {last_err[:100]}"
            finally:
                try:
                    os.unlink(tf_path)
                except OSError:
                    pass
        except subprocess.TimeoutExpired:
            diag_msg = "AST valid, sandbox timeout (>4s)"
        except Exception as e:
            diag_msg = f"AST valid, sandbox error: {e}"

        return True, sandbox_ok, defined_names, diag_msg

    @classmethod
    def evaluate(cls, item: Dict[str, Any], response_text: str) -> SWEBenchEvaluationResult:
        meta = item.get("swebench_meta") or {}
        inst_id = str(meta.get("instance_id") or item.get("id", ""))
        repo = str(meta.get("repo") or "")
        difficulty = str(meta.get("difficulty") or "unknown")
        mod_files: List[str] = list(meta.get("modified_files") or [])
        mod_entities: List[str] = list(meta.get("modified_entities") or [])
        added_lines: List[str] = list(meta.get("added_code_lines") or [])
        f2p_tests: List[str] = list(meta.get("fail_to_pass") or [])

        text = (response_text or "").strip()
        if len(text) < 25:
            return SWEBenchEvaluationResult(
                instance_id=inst_id,
                repo=repo,
                difficulty=difficulty,
                quality_score=0.0,
                localization_score=0.0,
                ast_sandbox_score=0.0,
                patch_alignment_score=0.0,
                test_verification_score=0.0,
                ast_valid=False,
                sandbox_ok=False,
                file_localized=False,
                critique="Empty or near-empty response",
            )

        text_lower = text.lower()
        blocks = cls.extract_code_blocks(text)
        code_joined = "\n".join(blocks)
        code_lower = code_joined.lower()

        # ------------------------------------------------------------------
        # 1. Localization Score (0..25 pts)
        # ------------------------------------------------------------------
        file_score = 0.0
        file_localized = False
        if mod_files:
            exact_hits = 0
            module_hits = 0
            for mf in mod_files:
                mf_low = mf.lower()
                base_py = os.path.basename(mf_low)
                stem = base_py[:-3] if base_py.endswith(".py") else base_py
                dotted = mf_low[:-3].replace("/", ".") if mf_low.endswith(".py") else mf_low.replace("/", ".")
                if mf_low in text_lower or dotted in text_lower:
                    exact_hits += 1
                    file_localized = True
                elif base_py in text_lower or (len(stem) >= 4 and re.search(rf"\b{re.escape(stem)}\b", text_lower)):
                    module_hits += 1
                    file_localized = True
            if exact_hits > 0:
                file_score = 15.0
            elif module_hits > 0:
                file_score = 11.0
            elif repo and repo.split("/")[-1].lower() in text_lower:
                file_score = 4.0
        else:
            file_score = 12.0

        entity_score = 0.0
        matched_entities: List[str] = []
        if mod_entities:
            for ent in mod_entities:
                ent_clean = ent.strip()
                if ent_clean and re.search(rf"\b{re.escape(ent_clean.lower())}\b", text_lower):
                    matched_entities.append(ent_clean)
            ratio_ent = len(matched_entities) / len(mod_entities)
            entity_score = round(10.0 * min(1.0, ratio_ent * 1.25), 2)
        else:
            entity_score = 8.0 if blocks else 3.0

        localization_score = round(min(25.0, file_score + entity_score), 2)

        # ------------------------------------------------------------------
        # 2. AST Validity & Sandbox Execution (0..30 pts)
        # ------------------------------------------------------------------
        ast_valid, sandbox_ok, defined_ast_names, sandbox_diag = cls._check_ast_and_sandbox(blocks)
        if not blocks:
            ast_sandbox_score = 0.0
        elif not ast_valid:
            ast_sandbox_score = 5.0
        elif sandbox_ok:
            ast_sandbox_score = 30.0
        elif "repo import in standalone sandbox" in sandbox_diag:
            ast_sandbox_score = 25.0
        else:
            ast_sandbox_score = 18.0

        # ------------------------------------------------------------------
        # 3. Gold Patch Structural & Token Alignment (0..30 pts)
        # ------------------------------------------------------------------
        gold_tokens: Set[str] = set()
        in_docstring = False
        for ln in added_lines:
            s_ln = ln.strip()
            if '"""' in s_ln or "'''" in s_ln:
                q_cnt = s_ln.count('"""') + s_ln.count("'''")
                if q_cnt % 2 == 1:
                    in_docstring = not in_docstring
                continue
            if in_docstring:
                continue
            # Strip inline string literals before extracting code identifiers
            code_only = re.sub(r"(['\"])(?:\\.|(?!\1).)*\1", " ", s_ln)
            for tok in _IDENT_RE.findall(code_only):
                if tok not in _PYTHON_STOPWORDS and len(tok) >= 2:
                    gold_tokens.add(tok.lower())

        cand_tokens: Set[str] = {
            tok.lower()
            for tok in _IDENT_RE.findall(code_joined if code_joined else text)
            if tok not in _PYTHON_STOPWORDS and len(tok) >= 2
        }

        if gold_tokens:
            overlap = gold_tokens & cand_tokens
            eff_denom = max(1, min(len(gold_tokens), 18))
            recall = min(1.0, len(overlap) / eff_denom)
            precision = len(overlap) / max(1, min(len(cand_tokens), 36))
            f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0
            token_align_pts = min(22.0, 22.0 * (0.70 * min(1.0, recall * 1.25) + 0.30 * min(1.0, f1 * 1.8)))
            gold_token_recall_pct = round(100.0 * recall, 1)
        else:
            token_align_pts = 16.0 if ast_valid else 6.0
            gold_token_recall_pct = 100.0 if ast_valid else 0.0

        # AST symbol definition alignment in candidate code (0..8 pts)
        defined_low = {n.lower() for n in defined_ast_names}
        if mod_entities:
            def_hits = sum(1 for e in mod_entities if e.lower() in defined_low)
            if def_hits > 0:
                struct_pts = 8.0
            elif matched_entities:
                struct_pts = 5.0
            else:
                struct_pts = 2.0 if ast_valid else 0.0
        else:
            struct_pts = 7.0 if ast_valid else 2.0

        patch_alignment_score = round(min(30.0, token_align_pts + struct_pts), 2)

        # ------------------------------------------------------------------
        # 4. Regression Test & Edge-Case Coverage (0..15 pts)
        # ------------------------------------------------------------------
        test_pts = 0.0
        if re.search(r"\bdef\s+test_[A-Za-z0-9_]*\s*\(", code_joined):
            test_pts += 6.0
        elif "test_" in text_lower or "pytest" in text_lower:
            test_pts += 3.0

        if re.search(r"\bassert\b", code_joined) or "assertRaises" in code_joined or "pytest.raises" in code_joined:
            test_pts += 4.0

        # Defensive checks & FAIL_TO_PASS alignment (0..5 pts)
        if re.search(r"\b(?:isinstance|hasattr|getattr|try|except|raise|is\s+None|is\s+not\s+None)\b", code_joined):
            test_pts += 3.0
        for tname in f2p_tests[:4]:
            short_t = tname.split("::")[-1].split("(")[0].strip().lower()
            if short_t and len(short_t) >= 5 and short_t in text_lower:
                test_pts += 2.0
                break

        test_verification_score = round(min(15.0, test_pts), 2)

        total_q = round(
            min(
                100.0,
                localization_score + ast_sandbox_score + patch_alignment_score + test_verification_score,
            ),
            2,
        )

        critique = (
            f"SWE-bench [{inst_id} | {difficulty}]: Q={total_q}/100 "
            f"(Loc={localization_score}/25, AST/Sandbox={ast_sandbox_score}/30 [{sandbox_diag}], "
            f"PatchAlign={patch_alignment_score}/30 [recall={gold_token_recall_pct}%], "
            f"Tests={test_verification_score}/15)"
        )

        return SWEBenchEvaluationResult(
            instance_id=inst_id,
            repo=repo,
            difficulty=difficulty,
            quality_score=total_q,
            localization_score=localization_score,
            ast_sandbox_score=ast_sandbox_score,
            patch_alignment_score=patch_alignment_score,
            test_verification_score=test_verification_score,
            ast_valid=ast_valid,
            sandbox_ok=sandbox_ok,
            file_localized=file_localized,
            matched_entities=matched_entities,
            gold_token_recall_pct=gold_token_recall_pct,
            critique=critique,
        )
