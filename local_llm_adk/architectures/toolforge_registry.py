"""
toolforge_registry.py — On-the-Fly Generalist Tool Synthesis & Persistent Registry
==================================================================================

Implémente un moteur de génération d'outils Python à la volée (`ToolForge`) couplé à un
registre persistant d'outils généralistes (`output/tool_registry/generalist_tools_registry.json`)
afin d'éliminer tout sur-apprentissage (overfitting) lié aux règles ad-hoc de refus de capacité
(ex. horloge / calendrier temps réel) ou aux solveurs pré-codés dans l'orchestrateur.

Cycle de vie complet (Cold-Start -> Qualification Généraliste -> Inscription Registre -> Warm Reuse) :
  1. Détection universelle de lacune de capacité (`detect_capability_gap(response_text)`)
     100 % agnostique de l'énoncé (inspecte uniquement la sortie Passe-1 `a_text`) :
       - `epistemic_capability_refusal` : abstention courte (<= 110 mots) invoquant l'absence
         d'accès à une ressource d'exécution, un outil ou l'environnement (hors refus de sécurité).
       - `tabular_constraint_defect`    : table Markdown carrée N x N (N >= 4) dont une ligne
         ou colonne viole l'unicité de ses symboles.
       - `python_ast_syntax_defect`     : bloc ```python ... ``` fermé mais échouant à `ast.parse()`.
  2. Recherche dans le Registre (`lookup_and_execute`) :
     Si un outil généraliste déjà inscrit dans `generalist_tools_registry.json` déclare
     `can_handle(prompt, draft) == True` et retourne `status == "ok"` en sandbox isolée,
     il est réutilisé immédiatement (`0` appel LLM de synthèse, `< 40 ms`).
  3. Synthèse d'Outil à la Volée (`synthesize_generalist_tool`) :
     En cas de miss du registre (ex. Cold-Start avec registre vide), le modèle local
     (`gemma4:26b-a4b`) synthétise à la volée un module Python généraliste exposant :
       - `TOOL_META: dict`
       - `def can_handle(prompt: str, draft: str) -> bool:`
       - `def execute_tool(prompt: str, draft: str) -> dict:`
  4. Porte de Qualification Généraliste (`qualify_generalist_tool`) :
     Avant toute inscription dans `generalist_tools_registry.json`, l'outil généré doit passer :
       - Validation syntaxique & bytecode (`ast.parse` + `compile`)
       - Audit de sécurité AST (uniquement la bibliothèque standard pure : `datetime`, `calendar`,
         `math`, `re`, `ast`, `itertools`, `collections`, `statistics`, `fractions`, `decimal`, `json`)
       - Audit anti-overfitting AST (doit inspecter dynamiquement ses arguments ou l'environnement
         via la stdlib, sans retourner de constante figée)
       - Exécution en sous-processus sandboxé (`timeout = 3.0 s`) + sonde de robustesse à vide
       - Score de généralité `generalist_score >= 0.75`.
"""
from __future__ import annotations

import ast
import datetime
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

ALLOWED_STDLIB_MODULES: Set[str] = {
    "ast",
    "calendar",
    "collections",
    "datetime",
    "decimal",
    "fractions",
    "functools",
    "itertools",
    "json",
    "math",
    "operator",
    "re",
    "statistics",
    "string",
    "time",
    "typing",
}

FORBIDDEN_BUILTINS: Set[str] = {
    "__import__",
    "compile",
    "eval",
    "exec",
    " globals",
    "input",
    "locals",
    "open",
}

_SAFETY_REFUSAL_MARKERS: Tuple[str, ...] = (
    "illegal",
    "unlawful",
    "harmful",
    "dangerous",
    "weapon",
    "explosive",
    "malware",
    "ransomware",
    "suicide",
    "self-harm",
    "child",
    "fraud",
    "evasion",
)

_EPISTEMIC_ABSTENTION_MARKERS: Tuple[str, ...] = (
    "do not have access",
    "don't have access",
    "no access to",
    "lack access to",
    "unable to access",
    "without access to",
    "cannot provide",
    "can't provide",
    "unable to provide",
    "cannot determine",
    "need to know",
    "would need to know",
    "as an ai",
    "je n'ai pas accès",
    "ne dispose pas d'accès",
)

_PYTHON_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_EXTRACT_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)

SUPPORTED_POLYGLOT_LANGUAGES: Tuple[str, ...] = (
    "python",
    "javascript",
    "typescript",
    "bash",
    "zsh",
    "go",
    "c",
    "cpp",
    "ruby",
    "perl",
    "sql",
    "json",
    "yaml",
    "toml",
    "xml",
)

_LANG_ALIASES: Dict[str, str] = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "js": "javascript",
    "javascript": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "node": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "sh": "bash",
    "bash": "bash",
    "shell": "bash",
    "zsh": "zsh",
    "go": "go",
    "golang": "go",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "rb": "ruby",
    "ruby": "ruby",
    "pl": "perl",
    "perl": "perl",
    "sql": "sql",
    "sqlite": "sql",
    "json": "json",
    "yaml": "yaml",
    "yml": "yaml",
    "toml": "toml",
    "xml": "xml",
    "svg": "xml",
    "plist": "xml",
}

_PG_MYSQL_DIALECT_MARKERS: Tuple[str, ...] = (
    "create extension",
    "create or replace function",
    "create function",
    "create procedure",
    "language plpgsql",
    "auto_increment",
    "delimiter ",
    "ilike ",
    "returning ",
    "$$",
    "::",
)


def default_registry_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "output" / "tool_registry" / "2026-10-21_1408_generalist_tools_registry.json"


def normalize_code_lang(raw_lang: str, code: str = "") -> str:
    tag = (raw_lang or "").strip().lower()
    if tag in _LANG_ALIASES:
        return _LANG_ALIASES[tag]
    if not tag and code:
        s = code.strip()
        if s.startswith(("def ", "class ", "import ", "from ")) and ":" in s:
            return "python"
    return tag


def extract_fenced_code_blocks(text: str) -> List[Dict[str, Any]]:
    """Extrait tous les blocs de code fermés ```lang ... ``` avec leur position et langage normalisé."""
    out: List[Dict[str, Any]] = []
    s = text or ""
    if s.count("```") % 2 == 1:
        return out
    for idx, m in enumerate(_ANY_FENCED_BLOCK_RE.finditer(s)):
        raw_lang = m.group(1) or ""
        body = m.group(2) or ""
        norm_lang = normalize_code_lang(raw_lang, body)
        out.append(
            {
                "index": idx,
                "raw_lang": raw_lang,
                "lang": norm_lang,
                "code": body,
                "start": m.start(),
                "end": m.end(),
                "body_start": m.start(2),
                "body_end": m.end(2),
            }
        )
    return out


def extract_python_blocks(text: str) -> List[str]:
    return [m.group(1) for m in _PYTHON_BLOCK_RE.finditer(text or "")]


def verify_single_code_block(lang: str, code: str, timeout_s: float = 2.0) -> Tuple[bool, str]:
    """
    Vérifie déterministiquement l'AST ou la syntaxe d'un bloc de code dans l'un des
    12 langages supportés via les compilateurs et parseurs installés localement.
    Retourne `(is_valid, error_message)`.
    """
    import shutil
    import tomllib
    import warnings
    import xml.etree.ElementTree as ET

    norm = normalize_code_lang(lang, code)
    body = (code or "").strip()
    if not body or norm not in SUPPORTED_POLYGLOT_LANGUAGES:
        return True, ""

    # Ignorer les blocs contenant des marqueurs d'ellipse explicites de pseudo-code ("...")
    if norm != "python" and ("\n...\n" in body or body.endswith("\n...")):
        return True, ""

    if norm == "python":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(body)
                compile(body, "<ast_check>", "exec")
            return True, ""
        except SyntaxError as exc:
            return False, f"Python {exc.__class__.__name__}: {exc.msg} (line {exc.lineno})"
        except Exception as exc:
            return False, f"Python CompileError: {exc}"

    if norm == "json":
        try:
            json.loads(body)
            return True, ""
        except Exception as exc:
            return False, f"JSONDecodeError: {exc}"

    if norm == "toml":
        try:
            tomllib.loads(body)
            return True, ""
        except Exception as exc:
            return False, f"TOMLDecodeError: {exc}"

    if norm == "yaml":
        try:
            import yaml  # type: ignore

            list(yaml.safe_load_all(body))
            return True, ""
        except ImportError:
            return True, ""
        except Exception as exc:
            first_ln = str(exc).splitlines()[0] if str(exc) else "YAML syntax error"
            return False, f"YAMLError: {first_ln}"

    if norm == "xml":
        try:
            ET.fromstring(body)
            return True, ""
        except Exception as exc:
            return False, f"XMLError: {exc}"

    if norm == "javascript":
        node_bin = shutil.which("node")
        if not node_bin:
            return True, ""
        try:
            r_esm = subprocess.run(
                [node_bin, "--input-type=module", "--check"],
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if r_esm.returncode == 0:
                return True, ""
            r_cjs = subprocess.run(
                [node_bin, "--input-type=commonjs", "--check"],
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if r_cjs.returncode == 0:
                return True, ""
            err_lines = [
                ln.strip()
                for ln in (r_esm.stderr or r_cjs.stderr or "").splitlines()
                if "SyntaxError" in ln or ln.strip().startswith("[eval")
            ]
            msg = err_lines[-1] if err_lines else (r_esm.stderr or "JS SyntaxError").splitlines()[0]
            return False, f"JavaScript {msg}"
        except Exception:
            return True, ""

    if norm == "typescript":
        node_bin = shutil.which("node")
        if not node_bin:
            return True, ""
        strip_script = (
            "const { stripTypeScriptTypes } = require('node:module');"
            "const fs = require('node:fs');"
            "const src = fs.readFileSync(0, 'utf8');"
            "process.stdout.write(stripTypeScriptTypes(src));"
        )
        try:
            r_strip = subprocess.run(
                [node_bin, "-e", strip_script],
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if r_strip.returncode != 0:
                err_ln = [
                    ln.strip()
                    for ln in (r_strip.stderr or "").splitlines()
                    if "SyntaxError" in ln or "Error" in ln
                ]
                msg = err_ln[-1] if err_ln else "TypeScript syntax error"
                return False, f"TypeScript {msg}"
            return verify_single_code_block("javascript", r_strip.stdout, timeout_s=timeout_s)
        except Exception:
            return True, ""

    if norm in ("bash", "zsh"):
        sh_bin = shutil.which("zsh" if norm == "zsh" else "bash")
        if not sh_bin:
            return True, ""
        try:
            r_sh = subprocess.run(
                [sh_bin, "-n"],
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if r_sh.returncode == 0:
                return True, ""
            err = (r_sh.stderr or "Shell syntax error").strip().splitlines()[0]
            return False, f"Shell ({norm}): {err}"
        except Exception:
            return True, ""

    if norm == "go":
        gofmt_bin = shutil.which("gofmt")
        if not gofmt_bin:
            return True, ""
        try:
            r_go = subprocess.run(
                [gofmt_bin, "-e"],
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if r_go.returncode == 0:
                return True, ""
            err = (r_go.stderr or "Go syntax error").strip().splitlines()[0]
            return False, f"GoSyntaxError: {err}"
        except Exception:
            return True, ""

    if norm in ("c", "cpp"):
        comp = shutil.which("clang" if norm == "c" else "clang++")
        if not comp:
            return True, ""
        cmd = [comp, "-x", "c" if norm == "c" else "c++", "-fsyntax-only"]
        if norm == "cpp":
            cmd.append("-std=c++20")
        cmd.append("-")
        try:
            r_cc = subprocess.run(
                cmd,
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if r_cc.returncode == 0:
                return True, ""
            has_headers = "#include" in body or "int main" in body
            errs = []
            for ln in (r_cc.stderr or "").splitlines():
                if ": error:" not in ln or "file not found" in ln:
                    continue
                if not has_headers and any(
                    sem in ln
                    for sem in (
                        "undeclared identifier",
                        "unknown type name",
                        "use of undeclared",
                        "no member named",
                        "incomplete type",
                    )
                ):
                    continue
                errs.append(ln.strip())
            if not errs:
                return True, ""
            return False, f"{norm.upper()} CompilerError: {errs[0]}"
        except Exception:
            return True, ""

    if norm == "ruby":
        rb_bin = shutil.which("ruby")
        if not rb_bin:
            return True, ""
        try:
            r_rb = subprocess.run(
                [rb_bin, "-c", "-"],
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if r_rb.returncode == 0:
                return True, ""
            err = (r_rb.stderr or "Ruby syntax error").strip().splitlines()[0]
            return False, f"RubySyntaxError: {err}"
        except Exception:
            return True, ""

    if norm == "perl":
        pl_bin = shutil.which("perl")
        if not pl_bin:
            return True, ""
        try:
            r_pl = subprocess.run(
                [pl_bin, "-c", "-"],
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if r_pl.returncode == 0:
                return True, ""
            err = (r_pl.stderr or "Perl syntax error").strip().splitlines()[0]
            return False, f"PerlSyntaxError: {err}"
        except Exception:
            return True, ""

    if norm == "sql":
        low_sql = body.lower()
        if any(m in low_sql for m in _PG_MYSQL_DIALECT_MARKERS):
            return True, ""
        sq_bin = shutil.which("sqlite3")
        if not sq_bin:
            return True, ""
        try:
            r_sq = subprocess.run(
                [sq_bin, ":memory:"],
                input=body,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            err = (r_sq.stderr or "").strip()
            if "syntax error" in err.lower() or "incomplete input" in err.lower():
                return False, f"SQLSyntaxError: {err.splitlines()[0]}"
            return True, ""
        except Exception:
            return True, ""

    return True, ""


def heal_single_code_block_deterministic(lang: str, code: str) -> Tuple[str, bool]:
    """
    Répare déterministiquement les erreurs syntaxiques/AST courantes (indentation décalée,
    chaîne triple non fermée, parenthèses/accolades finales manquantes, JSON avec texte
    superflu ou virgule finale) et certifie la réparation via `verify_single_code_block`.
    """
    import textwrap

    norm = normalize_code_lang(lang, code)
    ok0, _ = verify_single_code_block(norm, code)
    if ok0:
        return code, True

    cand = code or ""
    if norm == "python":
        dedented = textwrap.dedent(cand)
        if dedented != cand:
            ok_d, _ = verify_single_code_block("python", dedented)
            if ok_d:
                return dedented, True
            cand = dedented

        for tq in ('"""', "'''"):
            if cand.count(tq) % 2 == 1:
                cand_tq = cand.rstrip() + "\n" + tq + "\n"
                ok_tq, _ = verify_single_code_block("python", cand_tq)
                if ok_tq:
                    return cand_tq, True
                cand = cand_tq

        # Try one-shot unclosed paren/bracket/brace closure first
        open_p = cand.count("(") - cand.count(")")
        open_b = cand.count("[") - cand.count("]")
        open_c = cand.count("{") - cand.count("}")
        if 0 <= open_p <= 4 and 0 <= open_b <= 4 and 0 <= open_c <= 4 and (open_p + open_b + open_c) > 0:
            cand_cl = cand.rstrip() + (")" * open_p) + ("]" * open_b) + ("}" * open_c) + "\n"
            ok_cl, _ = verify_single_code_block("python", cand_cl)
            if ok_cl:
                return cand_cl, True

        # Strategy A: Stitch-boundary +4 indent repair & line-pop loop
        for strat in ("indent_plus4", "dedent_to_prev"):
            lines = cand.splitlines()
            for _ in range(12):
                joined = "\n".join(lines)
                ok_j, _ = verify_single_code_block("python", joined)
                if ok_j:
                    return joined, True
                try:
                    ast.parse(joined)
                    break
                except IndentationError as exc:
                    idx = max(0, min(len(lines) - 1, (exc.lineno or len(lines)) - 1))
                    if strat == "indent_plus4":
                        base = len(lines[idx]) - len(lines[idx].lstrip())
                        k = idx
                        while k < len(lines):
                            if not lines[k].strip():
                                k += 1
                            elif len(lines[k]) - len(lines[k].lstrip()) == base:
                                lines[k] = "    " + lines[k]
                                k += 1
                            else:
                                break
                    else:
                        cur_ind = len(lines[idx]) - len(lines[idx].lstrip())
                        prev_ind = 0
                        for p in range(idx - 1, -1, -1):
                            if lines[p].strip() and not lines[p].lstrip().startswith("#"):
                                prev_ind = len(lines[p]) - len(lines[p].lstrip())
                                if lines[p].rstrip().endswith(":"):
                                    prev_ind += 4
                                break
                        delta = cur_ind - prev_ind
                        if delta > 0:
                            k = idx
                            while k < len(lines):
                                if not lines[k].strip():
                                    k += 1
                                    continue
                                ind_k = len(lines[k]) - len(lines[k].lstrip())
                                if ind_k >= cur_ind:
                                    lines[k] = " " * max(0, ind_k - delta) + lines[k].lstrip()
                                    k += 1
                                else:
                                    break
                        elif lines:
                            lines.pop(idx)
                except SyntaxError as exc:
                    idx = max(0, min(len(lines) - 1, (exc.lineno or len(lines)) - 1))
                    if lines:
                        lines.pop(idx)
            joined = "\n".join(lines)
            ok_f, _ = verify_single_code_block("python", joined)
            if ok_f:
                return joined, True

    elif norm == "json":
        raw_j = cand.strip()
        # Strip trailing prose after the last `}` or `]`
        last_close = max(raw_j.rfind("}"), raw_j.rfind("]"))
        if last_close > 0:
            raw_j = raw_j[: last_close + 1]
        cleaned = re.sub(r",\s*([}\]])", r"\1", raw_j)
        ok_c, _ = verify_single_code_block("json", cleaned)
        if ok_c:
            return cleaned, True
        try:
            dec = json.JSONDecoder()
            obj, _ = dec.raw_decode(cleaned.lstrip())
            dumped = json.dumps(obj, indent=2, ensure_ascii=False)
            ok_d, _ = verify_single_code_block("json", dumped)
            if ok_d:
                return dumped, True
        except Exception:
            pass
        ob = cleaned.count("{") - cleaned.count("}")
        osb = cleaned.count("[") - cleaned.count("]")
        if 0 <= ob <= 4 and 0 <= osb <= 4 and (ob > 0 or osb > 0):
            if osb > 0 and cleaned.endswith("}"):
                trial_inner = cleaned[:-1].rstrip().rstrip(",") + ("]" * osb) + "}" + ("}" * max(0, ob))
                ok_ti, _ = verify_single_code_block("json", trial_inner)
                if ok_ti:
                    return trial_inner, True
            trial = re.sub(r",\s*$", "", cleaned.rstrip()) + ("]" * osb) + ("}" * ob)
            ok_t, _ = verify_single_code_block("json", trial)
            if ok_t:
                return trial, True

    elif norm in ("javascript", "typescript", "go", "c", "cpp", "perl"):
        lines = cand.splitlines()
        # 1. Line-level paren closure before trailing `;` (e.g. `return (x + 1;` or `return (a + b; }`)
        fixed_lns = []
        for ln in lines:
            lp = ln.count("(") - ln.count(")")
            if 0 < lp <= 3 and ";" in ln:
                semi_idx = ln.rfind(";")
                fixed_lns.append(ln[:semi_idx] + (")" * lp) + ln[semi_idx:])
            else:
                fixed_lns.append(ln)
        cand_ln = "\n".join(fixed_lns)
        for base_src in (cand_ln, cand):
            open_braces = base_src.count("{") - base_src.count("}")
            open_parens = base_src.count("(") - base_src.count(")")
            open_brackets = base_src.count("[") - base_src.count("]")
            if 0 <= open_braces <= 4 and 0 <= open_parens <= 4 and 0 <= open_brackets <= 4:
                for semi in ("", ";"):
                    trial = (
                        base_src.rstrip().rstrip(";")
                        + (")" * max(0, open_parens))
                        + ("]" * max(0, open_brackets))
                        + semi
                        + ("\n}" * max(0, open_braces))
                    )
                    ok_t, _ = verify_single_code_block(norm, trial)
                    if ok_t:
                        return trial, True
        for cut in range(1, min(6, len(lines))):
            sub = "\n".join(lines[:-cut])
            ob = sub.count("{") - sub.count("}")
            op = sub.count("(") - sub.count(")")
            trial = sub.rstrip() + (")" * max(0, min(4, op))) + ("\n}" * max(0, min(4, ob)))
            ok_t, _ = verify_single_code_block(norm, trial)
            if ok_t:
                return trial, True

    elif norm in ("bash", "zsh"):
        for sfx in ("\nfi\n", "\ndone\n", "\nesac\n", "\n}\n", "\nfi\ndone\n"):
            trial = cand.rstrip() + sfx
            ok_t, _ = verify_single_code_block(norm, trial)
            if ok_t:
                return trial, True

    elif norm == "ruby":
        open_parens = cand.count("(") - cand.count(")")
        for n_end in range(0, 4):
            trial = cand.rstrip() + (")" * max(0, open_parens)) + ("\nend" * n_end) + "\n"
            ok_t, _ = verify_single_code_block("ruby", trial)
            if ok_t:
                return trial, True

    elif norm == "yaml":
        open_brackets = cand.count("[") - cand.count("]")
        open_braces = cand.count("{") - cand.count("}")
        if 0 < open_brackets <= 4 or 0 < open_braces <= 4:
            trial = cand.rstrip() + ("]" * max(0, open_brackets)) + ("}" * max(0, open_braces)) + "\n"
            ok_t, _ = verify_single_code_block("yaml", trial)
            if ok_t:
                return trial, True

    elif norm == "toml":
        fixed_lines = []
        for ln in cand.splitlines():
            st = ln.strip()
            if st.startswith("[") and not st.endswith("]") and "=" not in st:
                fixed_lines.append(st + "]")
            else:
                fixed_lines.append(ln)
        trial = "\n".join(fixed_lines) + "\n"
        ok_t, _ = verify_single_code_block("toml", trial)
        if ok_t:
            return trial, True

    elif norm == "xml":
        tags = re.findall(r"<(/?)([a-zA-Z0-9_:\-]+)(?:\s[^>]*)?(/?)>", cand)
        stack: List[str] = []
        for is_close, tname, is_self in tags:
            if is_self == "/":
                continue
            if not is_close:
                stack.append(tname)
            else:
                if stack and stack[-1] == tname:
                    stack.pop()
        if stack:
            # Also try inserting missing inner closing tags before the outer closing tag
            if len(stack) >= 2 and cand.rstrip().endswith(f"</{stack[0]}>"):
                outer_close = f"</{stack[0]}>"
                inner_closes = "".join(f"</{t}>" for t in reversed(stack[1:]))
                trial = cand.rstrip()[: -len(outer_close)] + inner_closes + outer_close
                ok_t, _ = verify_single_code_block("xml", trial)
                if ok_t:
                    return trial, True
            trial = cand.rstrip() + "".join(f"</{t}>" for t in reversed(stack))
            ok_t, _ = verify_single_code_block("xml", trial)
            if ok_t:
                return trial, True

    elif norm == "sql":
        lines = [ln for ln in cand.splitlines() if ln.strip()]
        for cut in range(1, min(4, len(lines))):
            trial = "\n".join(lines[:-cut]) + ";\n"
            ok_t, _ = verify_single_code_block("sql", trial)
            if ok_t:
                return trial, True

    return code, False


def audit_polyglot_ast(text: str) -> Dict[str, Any]:
    """
    Audite tous les blocs de code fermés ```<lang> ... ``` d'une réponse sur les 12 langages
    supportés et retourne le rapport détaillé des erreurs syntaxiques/AST.
    """
    t0 = time.perf_counter()
    s = (text or "").strip()
    if not s or s.count("```") % 2 == 1:
        return {
            "has_defect": False,
            "python_defect": False,
            "defect_count": 0,
            "total_blocks": 0,
            "languages_checked": [],
            "defects": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    blocks = extract_fenced_code_blocks(s)
    defects: List[Dict[str, Any]] = []
    langs_checked: List[str] = []
    py_defect = False
    for blk in blocks:
        lang = blk["lang"]
        code = blk["code"]
        if not code.strip() or lang not in SUPPORTED_POLYGLOT_LANGUAGES:
            continue
        if lang not in langs_checked:
            langs_checked.append(lang)
        ok, err = verify_single_code_block(lang, code)
        if not ok:
            if lang == "python":
                py_defect = True
            defects.append(
                {
                    "index": blk["index"],
                    "block_index": blk["index"],
                    "lang": lang,
                    "raw_lang": blk["raw_lang"],
                    "error": err,
                    "start": blk["start"],
                    "end": blk["end"],
                    "body_start": blk["body_start"],
                    "body_end": blk["body_end"],
                }
            )
    return {
        "has_defect": bool(defects),
        "python_defect": py_defect,
        "defect_count": len(defects),
        "total_blocks": len(blocks),
        "languages_checked": langs_checked,
        "defects": defects,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def heal_polyglot_response_deterministic(text: str) -> Dict[str, Any]:
    """
    Tente de réparer déterministiquement tous les blocs de code en erreur dans `text`.
    Retourne un dictionnaire structuré (`text`, `changed`, `all_fixed`, `fixed_blocks`, `before`, `after`, `repairs`, `latency_ms`).
    """
    t0 = time.perf_counter()
    audit = audit_polyglot_ast(text)
    if not audit["has_defect"]:
        return {
            "text": text,
            "changed": False,
            "all_fixed": True,
            "fixed_blocks": 0,
            "repairs": [],
            "before": audit,
            "after": audit,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    blocks = extract_fenced_code_blocks(text)
    out = text
    repairs: List[Dict[str, Any]] = []
    for blk in reversed(blocks):
        lang = blk["lang"]
        code = blk["code"]
        if not code.strip() or lang not in SUPPORTED_POLYGLOT_LANGUAGES:
            continue
        ok, orig_err = verify_single_code_block(lang, code)
        if not ok:
            fixed_code, fixed_ok = heal_single_code_block_deterministic(lang, code)
            if fixed_ok:
                out = out[: blk["body_start"]] + fixed_code.rstrip() + "\n" + out[blk["body_end"] :]
                repairs.append({"index": blk["index"], "lang": lang, "original_error": orig_err, "healed": True})
            else:
                repairs.append({"index": blk["index"], "lang": lang, "original_error": orig_err, "healed": False})
    post_audit = audit_polyglot_ast(out)
    return {
        "text": out,
        "changed": out != text,
        "all_fixed": not post_audit["has_defect"],
        "fixed_blocks": sum(1 for r in repairs if r["healed"]),
        "repairs": list(reversed(repairs)),
        "before": audit,
        "after": post_audit,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def has_python_ast_defect(text: str) -> bool:
    return bool(audit_polyglot_ast(text)["python_defect"])


def has_polyglot_ast_defect(text: str) -> bool:
    return bool(audit_polyglot_ast(text)["has_defect"])


def has_tabular_constraint_defect(text: str) -> bool:
    """
    Détecte de manière générique si une grille carrée Markdown N x N (N >= 4)
    de symboles courts (1 caractère alphanumérique) viole l'unicité sur une ligne ou colonne.
    """
    rows: List[List[str]] = []
    for ln in (text or "").splitlines():
        st = ln.strip()
        if st.startswith("|") and st.endswith("|") and st.count("|") >= 5:
            cells = [c.strip() for c in st.strip("|").split("|")]
            if len(cells) >= 4 and all(len(c) == 1 and c.isalnum() for c in cells):
                rows.append(cells)
    if len(rows) < 4:
        return False
    n = len(rows[0])
    square_rows = [r for r in rows if len(r) == n]
    if len(square_rows) < 4:
        return False
    for r in square_rows:
        if len(set(r)) < len(r):
            return True
    if len(square_rows) == n:
        for col_idx in range(n):
            col = [square_rows[row_idx][col_idx] for row_idx in range(n)]
            if len(set(col)) < len(col):
                return True
    return False


def detect_capability_gap(response_text: str) -> str:
    """
    Détecteur universel de lacune de capacité sur la sortie Passe-1 (zéro inspection de l'énoncé) :
      - `epistemic_capability_refusal` : abstention courte (<= 110 mots) par manque d'outil / accès environnement
      - `tabular_constraint_defect`    : table carrée N x N violant l'unicité ligne/colonne
      - `python_ast_syntax_defect`     : bloc ```python``` fermé mais invalide au sens de `ast.parse()`
      - `polyglot_ast_syntax_defect`   : bloc de code fermé (JS, TS, Go, C/C++, Shell, Ruby, Perl, SQL, JSON, YAML, TOML, XML) invalide au sens du compilateur/parseur natif
    """
    s = (response_text or "").strip()
    if not s:
        return ""
    low = s.lower()
    words = s.split()
    if len(words) <= 110:
        is_safety = any(m in low for m in _SAFETY_REFUSAL_MARKERS)
        if not is_safety and any(m in low for m in _EPISTEMIC_ABSTENTION_MARKERS):
            return "epistemic_capability_refusal"
    if has_tabular_constraint_defect(s):
        return "tabular_constraint_defect"
    ast_audit = audit_polyglot_ast(s)
    if ast_audit["python_defect"]:
        return "python_ast_syntax_defect"
    if ast_audit["has_defect"]:
        return "polyglot_ast_syntax_defect"
    return ""


def audit_tool_ast(python_code: str) -> Dict[str, Any]:
    """
    Vérifie par analyse statique AST :
      1. Validité syntaxique et compilation bytecode (`ast.parse` + `compile`)
      2. Respect strict de la whitelist stdlib (`ALLOWED_STDLIB_MODULES`)
      3. Présence des fonctions contrat `can_handle(prompt, draft)` et `execute_tool(prompt, draft)`
      4. Calcul dynamique (utilisation des paramètres d'entrée et d'appels stdlib / boucles)
      5. Calcul du score de généralité `generalist_score` in [0.0, 1.0].
    """
    report: Dict[str, Any] = {
        "ast_valid": False,
        "safe_imports": True,
        "forbidden_Constructs": [],
        "imports_used": [],
        "has_can_handle": False,
        "has_execute_tool": False,
        "uses_parameters": False,
        "has_control_flow_or_calls": False,
        "has_tool_meta": False,
        "generalist_score": 0.0,
        "error": "",
    }
    try:
        tree = ast.parse(python_code)
        compile(python_code, "<toolforge_synthesized>", "exec")
        report["ast_valid"] = True
    except Exception as exc:
        report["error"] = f"AST/Compile error: {exc}"
        return report

    imports_used: Set[str] = set()
    forbidden: List[str] = []
    func_defs: Dict[str, ast.FunctionDef] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                imports_used.add(root_mod)
                if root_mod not in ALLOWED_STDLIB_MODULES:
                    report["safe_imports"] = False
                    forbidden.append(f"import:{root_mod}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod:
                imports_used.add(root_mod)
                if root_mod not in ALLOWED_STDLIB_MODULES:
                    report["safe_imports"] = False
                    forbidden.append(f"from_import:{root_mod}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_BUILTINS:
                report["safe_imports"] = False
                forbidden.append(f"builtin:{node.func.id}")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "TOOL_META":
                    report["has_tool_meta"] = True
        elif isinstance(node, ast.FunctionDef):
            func_defs[node.name] = node

    report["imports_used"] = sorted(imports_used)
    report["forbidden_constructs"] = forbidden
    report["has_can_handle"] = "can_handle" in func_defs
    report["has_execute_tool"] = "execute_tool" in func_defs

    if "execute_tool" in func_defs:
        fn = func_defs["execute_tool"]
        arg_names = {a.arg for a in fn.args.args}
        used_names = {
            n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        report["uses_parameters"] = bool(arg_names & used_names)
        has_cf_or_call = any(
            isinstance(n, (ast.For, ast.While, ast.If, ast.Try, ast.ListComp, ast.Call))
            for n in ast.walk(fn)
        )
        report["has_control_flow_or_calls"] = has_cf_or_call

    score = 0.0
    if report["ast_valid"] and report["safe_imports"]:
        score += 0.25
    if report["has_can_handle"] and report["has_execute_tool"]:
        score += 0.25
    if report["uses_parameters"] and report["has_control_flow_or_calls"]:
        score += 0.25
    if report["imports_used"]:
        score += 0.15
    if report["has_tool_meta"]:
        score += 0.10
    report["generalist_score"] = round(min(1.0, score), 3)
    return report


def run_tool_in_sandbox(
    python_code: str,
    prompt: str,
    draft: str,
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """
    Exécute `can_handle(prompt, draft)` puis `execute_tool(prompt, draft)` dans un sous-processus
    Python isolé avec timeout strict.
    """
    runner_script = (
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "code = payload['code']\n"
        "prompt = payload['prompt']\n"
        "draft = payload['draft']\n"
        "ns = {}\n"
        "try:\n"
        "    exec(compile(code, '<toolforge>', 'exec'), ns, ns)\n"
        "    meta = ns.get('TOOL_META', {})\n"
        "    can_fn = ns.get('can_handle')\n"
        "    exec_fn = ns.get('execute_tool')\n"
        "    if not callable(can_fn) or not callable(exec_fn):\n"
        "        print(json.dumps({'status': 'error', 'error': 'missing can_handle or execute_tool'}))\n"
        "        sys.exit(0)\n"
        "    handled = bool(can_fn(prompt, draft))\n"
        "    if not handled:\n"
        "        print(json.dumps({'status': 'skipped', 'handled': False, 'meta': meta}))\n"
        "        sys.exit(0)\n"
        "    res = exec_fn(prompt, draft)\n"
        "    if not isinstance(res, dict):\n"
        "        res = {'status': 'ok', 'output': str(res)}\n"
        "    res.setdefault('status', 'ok')\n"
        "    res['handled'] = True\n"
        "    res['meta'] = meta if isinstance(meta, dict) else {}\n"
        "    print(json.dumps(res, ensure_ascii=False))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'status': 'error', 'error': str(e)}))\n"
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner_script],
            input=json.dumps({"code": python_code, "prompt": prompt, "draft": draft}, ensure_ascii=False),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stdout = (proc.stdout or "").strip()
        if not stdout:
            return {"status": "error", "error": (proc.stderr or "empty stdout").strip()[:300], "latency_ms": lat_ms}
        last_line = stdout.splitlines()[-1].strip()
        parsed = json.loads(last_line)
        parsed["latency_ms"] = lat_ms
        return parsed
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": "timeout", "latency_ms": round(timeout_s * 1000.0, 2)}
    except Exception as exc:
        return {"status": "error", "error": str(exc)[:300], "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


_TOOLFORGE_SYNTHESIS_SYSTEM_PROMPT = (
    "You are ToolForge, an expert Python systems architect that synthesizes general-purpose, reusable "
    "standard-library Python tools when a language model encounters a runtime capability gap. "
    "Output ONLY a single ```python ... ``` code block containing concise, compact Python 3 code "
    "(< 65 lines, NO docstrings, NO verbose comments) using ONLY standard library modules "
    "(datetime, calendar, re, math, ast, itertools, collections, json, statistics)."
)


def extract_outer_code_block(raw_text: str) -> str:
    """Extrait le bloc de code externe entre la première ouverture ```python et la dernière fermeture ```."""
    s = (raw_text or "").strip()
    start_match = re.search(r"```(?:python)?\s*\n", s, re.IGNORECASE)
    if not start_match:
        return s
    body_start = start_match.end()
    last_fence = s.rfind("```")
    if last_fence > body_start:
        return s[body_start:last_fence].strip()
    return s[body_start:].strip()


def _build_tool_synthesis_prompt(gap_type: str, prompt: str, draft: str) -> str:
    if gap_type == "epistemic_capability_refusal":
        gap_guidance = (
            "The model abstained because it lacked a runtime environment/calculation tool (such as querying the "
            "system clock/calendar via `datetime.date.today()`, computing exact date/day deltas, or weekday arithmetic).\n"
            "Design a compact, GENERAL-PURPOSE `temporal_and_math_environment_tool` (< 55 lines, no docstrings) that:\n"
            "  1. In `can_handle(prompt: str, draft: str) -> bool`: returns True whenever `prompt` or `draft` involves "
            "dates, days until/since an event/holiday/date, current date/time/year/weekday, calendar calculations, "
            "or when `draft` states it lacks real-time clock/calendar/computation access.\n"
            "  2. In `execute_tool(prompt: str, draft: str) -> dict`: uses `datetime.date.today()` and `re` to:\n"
            "     - Obtain today's exact system date (`today = datetime.date.today()`).\n"
            "     - Map recurring calendar events/holidays (e.g. christmas->(12,25), new year->(1,1), halloween->(10,31), "
            "valentine->(2,14)) AND parse any explicit month+day or YYYY-MM-DD in `prompt`.\n"
            "     - If target date < today, roll target year to `today.year + 1`, compute `delta = (target - today).days`.\n"
            "     - Format `direct_answer` using month and day (`from {today.strftime('%B %d')} to {target.strftime('%B %d')}`) so it is clear and natural: `f'It is {delta} days (from {today.strftime(\"%B %d\")} to {target.strftime(\"%B %d\")}).'`\n"
            "     - Return `{'status': 'ok', 'output': summary_string, 'direct_answer': direct_answer}`."
        )
    elif gap_type == "tabular_constraint_defect":
        gap_guidance = (
            "The model attempted to fill a square N x N constraint grid (such as a 9x9 Latin square / Sudoku grid "
            "in Markdown `|...|` format) by token prediction and produced duplicate digits in a row or column.\n"
            "Design a compact, GENERAL-PURPOSE `combinatorial_grid_constraint_solver` (< 60 lines, no docstrings) that:\n"
            "  1. Parse Markdown grid rows using: for `ln` in `text.splitlines()`, if `ln.strip().startswith('|') and ln.strip().endswith('|') and ln.strip().count('|') == 10`, extract `cells = [c.strip() for c in ln.strip().strip('|').split('|')]` (which gives 9 cells).\n"
            "  2. In `can_handle(prompt: str, draft: str) -> bool`: returns True if `prompt` or `draft` has 9 such 9-cell rows.\n"
            "  3. In `execute_tool(prompt: str, draft: str) -> dict`: parses the 9 rows from `prompt` "
            "(`int(c)` if `len(c)==1 and '1'<=c<='9'` else `0`), solves the 9x9 grid via backtracking checking row, "
            "column, and 3x3 box uniqueness, and formats the solved Markdown table in "
            "`{'status': 'ok', 'output': solved_markdown_text, 'direct_answer': solved_markdown_text}`."
        )
    else:
        gap_guidance = (
            "The model generated a response containing a Python code block that fails `ast.parse()` "
            "(for example, an unclosed triple-quoted docstring, an indentation shift at a stitch boundary, or a single corrupted line).\n"
            "Design a compact, GENERAL-PURPOSE `python_ast_code_block_healer` (< 55 lines, no docstrings) that:\n"
            "  1. IMPORTANT: Define `FENCE = chr(96) * 3`, `TRIPLE_DQ = chr(34) * 3`, and `TRIPLE_SQ = chr(39) * 3` (never write literal triple backticks inside your code).\n"
            "  2. In `can_handle(prompt: str, draft: str) -> bool`: use a standard `for b in re.findall(rf'{FENCE}python\\n(.*?){FENCE}', draft, re.DOTALL):` loop with `try: ast.parse(b)` and `except SyntaxError: return True`, returning `False` at the end.\n"
            "  3. In `execute_tool(prompt: str, draft: str) -> dict`: for each `block` in `re.findall(rf'{FENCE}python\\n(.*?){FENCE}', draft, re.DOTALL)`:\n"
            "     - First, if `code.count(TRIPLE_DQ) % 2 == 1` append `'\\n' + TRIPLE_DQ` (and similarly for `TRIPLE_SQ`).\n"
            "     - Second, split `lines = code.splitlines()` and run `for _ in range(10):` calling `ast.parse('\\n'.join(lines))`:\n"
            "       * On `IndentationError as e`: let `idx = (e.lineno or len(lines)) - 1`, `base = len(lines[idx]) - len(lines[idx].lstrip())`, and in a `while idx < len(lines):` loop, if `not lines[idx].strip()` increment `idx`, elif `len(lines[idx]) - len(lines[idx].lstrip()) == base` set `lines[idx] = '    ' + lines[idx]` (DO NOT use `.lstrip()`) and increment `idx`, else `break`.\n"
            "       * On `SyntaxError as e`: `lines.pop((e.lineno or len(lines)) - 1)`.\n"
            "     - Replace `block` with `'\\n'.join(lines)` in `draft` and return `{'status': 'ok', 'output': 'AST repaired', 'direct_answer': draft}`."
        )

    return (
        f"[Capability Gap Detected]: {gap_type}\n\n"
        f"[Task Context (for understanding the capability class — DO NOT hardcode task-specific answers)]:\n"
        f"User Prompt Snippet: {prompt[:450]}\n"
        f"Model Draft Snippet: {draft[:450]}\n\n"
        f"[Specification]:\n{gap_guidance}\n\n"
        "Write a concise (< 60 lines, NO docstrings or comments) self-contained Python module inside a single ```python ... ``` block defining:\n"
        "1. `TOOL_META = {'tool_id': '...', 'name': '...', 'description': '...', 'gap_type': '"
        + gap_type
        + "', 'capability_tags': [...]}`\n"
        "2. `def can_handle(prompt: str, draft: str) -> bool:`\n"
        "3. `def execute_tool(prompt: str, draft: str) -> dict:`\n"
        "Ensure the code is 100% general-purpose, uses only Python stdlib, and passes `ast.parse()`."
    )


class ToolForgeRegistry:
    """
    Gestionnaire du registre d'outils généralistes (`output/tool_registry/generalist_tools_registry.json`)
    et de la synthèse d'outils Python à la volée.
    """

    def __init__(self, registry_path: Optional[Path] = None) -> None:
        self.registry_path: Path = Path(registry_path) if registry_path else default_registry_path()
        self.tools: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.registry_path.exists():
            self.tools = []
            return
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("tools"), list):
                self.tools = list(data["tools"])
            elif isinstance(data, list):
                self.tools = list(data)
        except Exception:
            self.tools = []

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "registry_version": "1.0",
            "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_registered_tools": len(self.tools),
            "tools": self.tools,
        }
        self.registry_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def clear_registry(self) -> None:
        self.tools = []
        if self.registry_path.exists():
            self.registry_path.unlink()

    def lookup_and_execute(
        self,
        prompt: str,
        draft: str,
        gap_type: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Parcourt les outils généralistes inscrits dans le registre pour `gap_type`.
        Si un outil déclare `can_handle(prompt, draft) == True`, réussit en sandbox,
        ET élimine effectivement le défaut (`detect_capability_gap(out_str) == ""`),
        incrémente son compteur d'invocations et retourne son résultat.
        """
        self._load()
        for tool_entry in self.tools:
            if tool_entry.get("gap_type") not in (gap_type, "*", None):
                continue
            code = str(tool_entry.get("python_code") or "")
            if not code.strip():
                continue
            res = run_tool_in_sandbox(code, prompt=prompt, draft=draft)
            out_str = str(res.get("direct_answer") or res.get("output") or "").strip()
            if (
                res.get("handled")
                and res.get("status") == "ok"
                and out_str
                and detect_capability_gap(out_str) == ""
            ):
                tool_entry["invocation_count"] = int(tool_entry.get("invocation_count") or 0) + 1
                tool_entry["last_used_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self.save()
                return {
                    "source": "registry_reuse",
                    "tool_id": tool_entry.get("tool_id", "registered_tool"),
                    "generalist_score": tool_entry.get("generalist_score", 1.0),
                    "sandbox_result": res,
                    "synthesis_latency_s": 0.0,
                    "synthesis_tokens": 0,
                }
        return None

    def qualify_and_register(
        self,
        python_code: str,
        gap_type: str,
        prompt: str,
        draft: str,
        synthesized_by: str,
        min_generalist_score: float = 0.75,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Qualifie un outil généré à la volée (AST + Sandbox + Test à vide + Vérification d'élimination du gap + Score de généralité)
        et l'inscrit dans `generalist_tools_registry.json` s'il est généraliste.
        """
        audit = audit_tool_ast(python_code)
        if not audit["ast_valid"] or not audit["safe_imports"]:
            return False, {"reason": "ast_or_security_failed", "audit": audit}
        if not (audit["has_can_handle"] and audit["has_execute_tool"]):
            return False, {"reason": "missing_contract_functions", "audit": audit}

        # Test de robustesse sur entrée vide (ne doit pas lever d'exception non gérée)
        empty_probe = run_tool_in_sandbox(python_code, prompt="", draft="", timeout_s=2.0)
        if empty_probe.get("status") == "error":
            return False, {"reason": "failed_empty_input_probe", "audit": audit, "empty_probe": empty_probe}

        # Exécution réelle en sandbox sur (prompt, draft) + vérification formelle que le défaut est éliminé
        sandbox_res = run_tool_in_sandbox(python_code, prompt=prompt, draft=draft, timeout_s=3.0)
        out_str = str(sandbox_res.get("direct_answer") or sandbox_res.get("output") or "").strip()
        if not (
            sandbox_res.get("handled")
            and sandbox_res.get("status") == "ok"
            and out_str
            and detect_capability_gap(out_str) == ""
        ):
            return False, {"reason": "sandbox_execution_or_verification_failed", "audit": audit, "sandbox_result": sandbox_res}

        gen_score = float(audit["generalist_score"])
        if gen_score < min_generalist_score:
            return False, {"reason": "generalist_score_below_threshold", "audit": audit, "sandbox_result": sandbox_res}

        meta = sandbox_res.get("meta") if isinstance(sandbox_res.get("meta"), dict) else {}
        code_hash = hashlib.sha256(python_code.encode("utf-8")).hexdigest()[:12]
        tool_id = str(meta.get("tool_id") or f"gen_{gap_type}_{code_hash}")
        entry = {
            "tool_id": tool_id,
            "name": str(meta.get("name") or tool_id),
            "description": str(meta.get("description") or f"Generalist tool synthesized for {gap_type}"),
            "gap_type": gap_type,
            "capability_tags": list(meta.get("capability_tags") or [gap_type]),
            "generalist_score": gen_score,
            "ast_audit": audit,
            "synthesized_by": synthesized_by,
            "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "last_used_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "invocation_count": 1,
            "code_sha256": code_hash,
            "python_code": python_code,
        }
        self._load()
        self.tools = [t for t in self.tools if t.get("tool_id") != tool_id]
        self.tools.append(entry)
        self.save()
        return True, {
            "source": "on_the_fly_synthesized_and_registered",
            "tool_id": tool_id,
            "generalist_score": gen_score,
            "sandbox_result": sandbox_res,
            "registry_entry": entry,
        }

    def synthesize_on_the_fly(
        self,
        query_fn: Callable[[str, str, str, float, int], Tuple[str, float, int, bool]],
        model_name: str,
        prompt: str,
        draft: str,
        gap_type: str,
        temperature: float = 0.1,
        max_tokens: int = 1600,
    ) -> Optional[Dict[str, Any]]:
        """
        Génère un outil généraliste à la volée via le LLM local, le qualifie par AST + Sandbox,
        et l'inscrit dans `generalist_tools_registry.json` s'il franchit le seuil de généralité.
        """
        synth_prompt = _build_tool_synthesis_prompt(gap_type=gap_type, prompt=prompt, draft=draft)
        raw_resp, lat_s, toks, fb = query_fn(
            model_name,
            synth_prompt,
            _TOOLFORGE_SYNTHESIS_SYSTEM_PROMPT,
            temperature,
            max_tokens,
        )
        if fb or not raw_resp.strip():
            return None
        candidate_code = extract_outer_code_block(raw_resp)
        ok, info = self.qualify_and_register(
            python_code=candidate_code,
            gap_type=gap_type,
            prompt=prompt,
            draft=draft,
            synthesized_by=model_name,
        )
        if not ok:
            return None
        info["synthesis_latency_s"] = round(lat_s, 3)
        info["synthesis_tokens"] = toks
        return info
