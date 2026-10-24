#!/usr/bin/env python3
"""
python-ast-guard — Validation AST & Bytecode Python (Zéro SyntaxError à l'écriture et à l'exécution).
=====================================================================================================
S'inspire directement de `SafeProbeHarness` (`local_llm_adk/grounding/safe_probe_harness.py`) et de
`_verify_code_blocks_ast` (`local_llm_adk/architectures/adk_reference_moa.py`).

Trois niveaux de vérification :
1. `ast.parse(code, filename=...)` : valide la grammaire Python, l'indentation et les f-strings.
2. `compile(tree, filename=..., mode="exec")` : valide les contraintes sémantiques AST que `ast.parse`
   seul laisse passer (`return`/`yield` hors fonction, `break`/`continue` hors boucle, arguments
   dupliqués dans `def`, `nonlocal` invalide).
3. Audit optionnel `SafeProbeHarness.validate_code_safety` (`--check-safety`) et extraction des
   snippets `python -c` dans les commandes shell (`--cmd`) ou dans les appels d'outils Jetski
   (`--jetski-hook` sur `PreToolUse`).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[4]
FENCED_PYTHON_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
HEREDOC_PYTHON_RE = re.compile(
    r"(?:python3?|(?:\.venv/bin/)?python3?)\s+(?:-\s*)?<<-?\s*['\"]?(\w+)['\"]?\s*\n(.*?)\n\1\b",
    re.DOTALL,
)


@dataclass
class ASTDiagnostic:
    target: str
    valid: bool
    error_type: str = ""
    message: str = ""
    lineno: Optional[int] = None
    col_offset: Optional[int] = None
    source_line: str = ""
    hint: str = ""
    functions_count: int = 0
    classes_count: int = 0
    safety_ok: Optional[bool] = None
    safety_message: str = ""


def _build_hint(err_msg: str, source_line: str) -> str:
    low = (err_msg or "").lower()
    if "line continuation character" in low or "\\\"" in source_line:
        return (
            "Astuce : dans un `python -c '...'` shell entre guillemets simples, `\\\"` n'échappe pas "
            "le guillemet et laisse un `\\` littéral invalide en Python. Utiliser un heredoc "
            "`python - << 'PY' ... PY` ou extraire l'expression hors de la f-string."
        )
    if "unterminated string" in low or "eol while scanning string" in low:
        return "Astuce : vérifier l'appariement des guillemets simples/doubles ou triples (''' / \"\"\")."
    if "indentation" in low or "unexpected indent" in low or "expected an indented block" in low:
        return "Astuce : vérifier l'alignement (4 espaces par niveau, pas de mélange tabulations/espaces)."
    if "never closed" in low or "unmatched" in low:
        return "Astuce : vérifier la fermeture des parenthèses `()`, crochets `[]` ou accolades `{}`."
    return ""


def validate_python_source(
    source: str,
    target_name: str = "<memory>",
    *,
    check_safety: bool = False,
    strip_ipython_magics: bool = False,
) -> ASTDiagnostic:
    """Valide un code source Python via `ast.parse` + `compile(..., 'exec')`."""
    if strip_ipython_magics:
        cleaned_lines = []
        for line in source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("!", "%")):
                cleaned_lines.append("pass  # ipython magic stripped")
            else:
                cleaned_lines.append(line)
        source = "\n".join(cleaned_lines)

    try:
        tree = ast.parse(source, filename=target_name, mode="exec")
        compile(tree, filename=target_name, mode="exec")
    except (SyntaxError, IndentationError, TabError) as exc:
        lines = source.splitlines()
        src_line = ""
        if exc.lineno and 1 <= exc.lineno <= len(lines):
            src_line = lines[exc.lineno - 1]
        elif exc.text:
            src_line = exc.text.rstrip("\n")
        return ASTDiagnostic(
            target=target_name,
            valid=False,
            error_type=type(exc).__name__,
            message=str(exc.msg or exc),
            lineno=exc.lineno,
            col_offset=exc.offset,
            source_line=src_line,
            hint=_build_hint(str(exc.msg or exc), src_line),
        )
    except Exception as exc:
        return ASTDiagnostic(
            target=target_name,
            valid=False,
            error_type=type(exc).__name__,
            message=str(exc),
        )

    fn_count = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))
    cls_count = sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))

    safety_ok: Optional[bool] = None
    safety_msg = ""
    if check_safety:
        try:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from local_llm_adk.grounding.safe_probe_harness import SafeProbeHarness
            safety_ok, safety_msg = SafeProbeHarness.validate_code_safety(source)
        except Exception as exc:
            safety_ok, safety_msg = False, f"SafeProbeHarness error: {exc}"

    return ASTDiagnostic(
        target=target_name,
        valid=True if safety_ok is not False else False,
        error_type="" if safety_ok is not False else "SecurityError",
        message="" if safety_ok is not False else safety_msg,
        functions_count=fn_count,
        classes_count=cls_count,
        safety_ok=safety_ok,
        safety_message=safety_msg,
    )


_MUTATING_ATTRS = {
    "write",
    "writelines",
    "write_text",
    "write_bytes",
    "unlink",
    "remove",
    "rmdir",
    "rmtree",
    "mkdir",
    "makedirs",
    "rename",
    "replace",
    "popen",
    "system",
    "run",
    "Popen",
    "check_call",
    "check_output",
    "urlopen",
    "post",
    "put",
    "delete",
    "dump",
}

_MUTATING_MODULES = {
    "subprocess",
    "socket",
    "http",
    "urllib",
    "requests",
    "httpx",
    "shutil",
    "tempfile",
    "local_llm_adk",
}


def _is_readonly_inline_python(source: str) -> bool:
    """
    Vérifie par analyse AST qu'un snippet Python inline (`python -c` ou heredoc `<< 'PY'`)
    est purement en lecture/analyse (aucune écriture fichier, réseau, ou lancement de processus),
    permettant de le pré-exécuter à blanc dans le hook `PreToolUse`.
    """
    try:
        tree = ast.parse(source, mode="exec")
    except Exception:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _MUTATING_MODULES:
                    return False
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _MUTATING_MODULES:
                return False
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                mode_str = "r"
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    mode_str = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_str = kw.value.value
                if any(ch in mode_str for ch in ("w", "a", "x", "+")):
                    return False
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATING_ATTRS:
                return False
    return True


def _dry_run_inline_python(
    source: str,
    target_name: str,
    cwd: Optional[str] = None,
    timeout_s: float = 3.0,
) -> Optional[ASTDiagnostic]:
    """
    Exécute à blanc un snippet Python inline en lecture seule dans `PreToolUse` afin d'intercepter
    toute erreur d'exécution (`KeyError`, `NameError`, `TypeError`, `AttributeError`, `IndexError`,
    `ValueError`, `FileNotFoundError`, `ZeroDivisionError`) AVANT que `run_command` ne s'exécute.
    """
    if not _is_readonly_inline_python(source):
        return None

    work_dir = Path(cwd) if cwd and Path(cwd).is_dir() else REPO_ROOT
    venv_py = work_dir / ".venv" / "bin" / "python"
    if not venv_py.is_file():
        venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    py_bin = str(venv_py) if venv_py.is_file() else sys.executable

    try:
        proc = subprocess.run(
            [py_bin, "-c", source],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None
    except Exception:
        return None

    if proc.returncode == 0:
        return None

    stderr = (proc.stderr or "").strip()
    err_lines = [ln for ln in stderr.splitlines() if ln.strip()]
    last_line = err_lines[-1] if err_lines else f"Exit code {proc.returncode}"
    exc_type = "RuntimeError"
    msg = last_line
    if ":" in last_line:
        cand_type, cand_msg = last_line.split(":", 1)
        if cand_type.strip().isidentifier():
            exc_type = cand_type.strip()
            msg = cand_msg.strip()

    lineno: Optional[int] = None
    for ln in reversed(err_lines):
        m = re.search(r'File "<string>", line (\d+)', ln)
        if m:
            lineno = int(m.group(1))
            break

    src_lines = source.splitlines()
    src_line = src_lines[lineno - 1] if (lineno and 1 <= lineno <= len(src_lines)) else ""
    return ASTDiagnostic(
        target=target_name,
        valid=False,
        error_type=exc_type,
        message=msg,
        lineno=lineno,
        source_line=src_line,
        hint="Astuce : cette erreur d'exécution (Runtime/KeyError/TypeError) a été interceptée à blanc par `python-ast-guard` avant l'exécution de la commande.",
    )


FENCED_MERMAID_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
MD_LINK_RE = re.compile(r"!?\[(?:[^\]\[]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")


def _resolve_and_autofix_local_link(md_file_path: Path, raw_target: str, md_stem: str = "") -> Optional[Path]:
    """
    Résout une cible de lien/image Markdown locale vers un Path absolu.
    Retourne None si la cible est externe (http/mailto/sidecar), ancre pure (#...), ou placeholder (<...>, YYYY).
    Si le fichier cible `<md_stem>_<nom>` n'existe pas mais que `<nom>` existe dans le même dossier,
    copie automatiquement `<nom>` vers `<md_stem>_<nom>` pour résoudre le lien sans casser d'autres références.
    """
    t = unquote(raw_target.split("#", 1)[0].split("?", 1)[0]).strip()
    if not t:
        return None
    if t.startswith("file://"):
        t = t[len("file://") :]
    elif re.match(r"^[a-z][a-z0-9+.-]*:", t, re.IGNORECASE):
        return None
    if any(p in t for p in ("<", ">", "YYYY", "{", "}", "*")):
        return None

    base_dir = md_file_path.parent if md_file_path.is_absolute() else (REPO_ROOT / md_file_path.parent)
    if t.startswith("/"):
        cand = Path(t)
    else:
        cand = (base_dir / t).resolve()
        if not cand.exists() and (REPO_ROOT / t).exists():
            cand = (REPO_ROOT / t).resolve()

    if not cand.exists() and md_stem and cand.name.startswith(f"{md_stem}_"):
        unprefixed = cand.parent / cand.name[len(md_stem) + 1 :]
        if unprefixed.is_file():
            try:
                shutil.copy2(unprefixed, cand)
            except Exception:
                pass

    return cand


def validate_markdown_code_blocks(md_text: str, target_name: str = "<markdown>") -> List[ASTDiagnostic]:
    """
    Extrait et valide :
    1. Tous les blocs ```python ... ``` d'un document Markdown.
    2. Les 2 images obligatoires sous chaque bloc ```mermaid ... ``` et leur préfixe `<md_stem>_`.
    3. L'intégrité de TOUS les liens locaux `[txt](cible)` et images `![](cible)` (aucun lien cassé toléré,
       avec résolution automatique lorsque la source non préfixée est présente).
    """
    blocks = FENCED_PYTHON_RE.findall(md_text or "")
    results: List[ASTDiagnostic] = []
    for idx, block in enumerate(blocks, start=1):
        results.append(validate_python_source(block, target_name=f"{target_name}#block{idx}"))

    clean_target_str = target_name.split(" (")[0].strip()
    clean_target_path = Path(clean_target_str)
    if not clean_target_str.startswith("<") and not clean_target_path.is_absolute():
        clean_target_path = (REPO_ROOT / clean_target_path).resolve()
    base_name = clean_target_path.name.lower()
    md_stem = clean_target_path.stem if not clean_target_str.startswith("<") else ""

    # 2. Vérifie que chaque bloc ```mermaid est suivi des 2 images obligatoires (_mermaid.png + infographie Gemini Image)
    # et que leurs noms de fichiers commencent par le préfixe exact du fichier Markdown (<nom_du_fichier_md>_...)
    if base_name not in ("skill.md", "agents.md", "gemini.md", "mermaid_image_generation.md"):
        for idx, match in enumerate(FENCED_MERMAID_RE.finditer(md_text or ""), start=1):
            lineno = (md_text or "")[: match.start()].count("\n") + 1
            tail_after = (md_text or "")[match.end() : match.end() + 1200]
            next_sec = re.search(r"\n(?:##+|```mermaid)", tail_after)
            window = tail_after[: next_sec.start()] if next_sec else tail_after
            imgs = MD_IMAGE_RE.findall(window)
            has_mermaid_png = any("mermaid" in img.lower() and img.lower().endswith(".png") for img in imgs)
            if len(imgs) < 2 or not has_mermaid_png:
                prefix_example = f"{md_stem}_<sujet>" if md_stem else "<nom_du_fichier_md>_<sujet>"
                results.append(
                    ASTDiagnostic(
                        target=f"{target_name}#mermaid{idx}",
                        valid=False,
                        error_type="MermaidImageMissingError",
                        message=(
                            f"Le bloc ```mermaid (ligne {lineno}) doit être suivi immédiatement des 2 images obligatoires : "
                            f"(1) `{prefix_example}_mermaid.png` (`render_mermaid.py`) et (2) `{prefix_example}_infographic.jpg` (`generate_image`). "
                            f"Trouvé : {len(imgs)} image(s) sous le bloc."
                        ),
                        lineno=lineno,
                        hint=(
                            f"Astuce : génère d'abord `{prefix_example}_mermaid.png` via `render_mermaid.py` puis `{prefix_example}_infographic.jpg` "
                            f"via `generate_image` avant d'écrire ou modifier le bloc ```mermaid dans `{clean_target_path.name}`."
                        ),
                    )
                )
                continue

            if md_stem:
                is_in_output = clean_target_path.parent.name == "output"
                expected_prefix = f"../output/{md_stem}_" if is_in_output else f"{md_stem}_"
                for img_ref in imgs[:2]:
                    raw_img = img_ref.strip().replace("file://", "")
                    img_path = Path(raw_img)
                    img_name = img_path.name
                    if not img_name.startswith(f"{md_stem}_") or (is_in_output and not img_ref.strip().startswith(f"../output/{md_stem}_")):
                        results.append(
                            ASTDiagnostic(
                                target=f"{target_name}#mermaid{idx}",
                                valid=False,
                                error_type="MermaidImageNamingError",
                                message=(
                                    f"L'image `{img_ref.strip()}` sous le bloc ```mermaid (ligne {lineno}) doit obligatoirement "
                                    f"utiliser une URL relative commençant par `{expected_prefix}...` "
                                    f"(ex. `{expected_prefix}<sujet>_mermaid.png` et `{expected_prefix}<sujet>_infographic.jpg`)."
                                ),
                                lineno=lineno,
                                source_line=img_ref,
                                hint=(
                                    f"Astuce : utilise le chemin relatif `{expected_prefix}{img_name if img_name.startswith(md_stem + '_') else md_stem + '_' + img_name}`."
                                ),
                            )
                        )
                    else:
                        resolved_img = _resolve_and_autofix_local_link(clean_target_path, img_ref, md_stem=md_stem)
                        if resolved_img is not None and not resolved_img.is_file():
                            results.append(
                                ASTDiagnostic(
                                    target=f"{target_name}#mermaid{idx}",
                                    valid=False,
                                    error_type="MermaidImageFileNotFoundError",
                                    message=(
                                        f"Le fichier image référencé `{resolved_img}` sous le bloc ```mermaid (ligne {lineno}) "
                                        f"n'existe pas sur le disque."
                                    ),
                                    lineno=lineno,
                                    source_line=img_ref,
                                    hint="Astuce : génère ou renomme d'abord le fichier image sur le disque avant de le référencer dans le Markdown.",
                                )
                            )

    # 3. Vérifie qu'aucun lien local [txt](<cible>) ou image ![](<cible>) hors blocs de code n'est cassé
    # et que les références de fichiers dans les .md du dépôt utilisent des chemins relatifs explicites (ex. ../output/...)
    is_repo_md = not clean_target_str.startswith("<") and str(clean_target_path).startswith(str(REPO_ROOT))
    if not clean_target_str.startswith("<"):
        in_code = False
        for ln, line in enumerate((md_text or "").splitlines(), start=1):
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            line_no_inline_code = re.sub(r"`[^`]*`", "", line)
            for m in MD_LINK_RE.finditer(line_no_inline_code):
                raw_link = m.group(1).strip()
                resolved = _resolve_and_autofix_local_link(clean_target_path, raw_link, md_stem=md_stem)
                if resolved is None:
                    continue
                if not resolved.exists():
                    results.append(
                        ASTDiagnostic(
                            target=f"{target_name}#link_L{ln}",
                            valid=False,
                            error_type="BrokenMarkdownLinkError",
                            message=(
                                f"Lien ou image cassé(e) à la ligne {ln} : `{raw_link}` "
                                f"(cible introuvable sur disque : `{resolved}`)."
                            ),
                            lineno=ln,
                            source_line=line.strip(),
                            hint=(
                                "Astuce : résous ce lien cassé (vérifie le chemin du fichier, renomme/copie la cible ou corrige l'URL) "
                                "avant d'enregistrer le document Markdown."
                            ),
                        )
                    )
                elif is_repo_md:
                    anchor = f"#{raw_link.split('#', 1)[1]}" if "#" in raw_link else ""
                    if clean_target_path.parent != REPO_ROOT and str(resolved).startswith(str(REPO_ROOT)):
                        back_to_root = os.path.relpath(REPO_ROOT, clean_target_path.parent)
                        rel_from_root = resolved.relative_to(REPO_ROOT).as_posix()
                        canonical_rel = f"{back_to_root}/{rel_from_root}{anchor}"
                    else:
                        canonical_rel = os.path.relpath(resolved, clean_target_path.parent) + anchor

                    if raw_link.startswith("/") or raw_link.startswith("file://") or (
                        clean_target_path.parent.name == "output" and not raw_link.startswith("../")
                    ):
                        results.append(
                            ASTDiagnostic(
                                target=f"{target_name}#link_L{ln}",
                                valid=False,
                                error_type="AbsolutePathInMarkdownError",
                                message=(
                                    f"URL non conforme à la ligne {ln} : `{raw_link}`. "
                                    f"Utilise obligatoirement l'URL relative explicite : `{canonical_rel}`."
                                ),
                                lineno=ln,
                                source_line=line.strip(),
                                hint=(
                                    f"Astuce : remplace `{raw_link}` par `{canonical_rel}`."
                                ),
                            )
                        )
    return results


def extract_python_from_shell_command(command_line: str, cwd: Optional[str] = None) -> List[Tuple[str, str]]:
    """
    Extrait les fragments de code Python exécutés dans une commande shell :
    - `python -c '...'` / `.venv/bin/python -c "..."` / `python3 -c ...`
    - Heredocs `python - << 'EOF' ... EOF`
    - Fichiers `.py` existants appelés directement par `python <script.py>`
    """
    extracted: List[Tuple[str, str]] = []
    if not command_line or "python" not in command_line:
        return extracted

    # 1. Heredocs python << 'EOF'
    for match in HEREDOC_PYTHON_RE.finditer(command_line):
        extracted.append(("heredoc_python", match.group(2)))

    # 2. Analyse des tokens shell via shlex
    try:
        tokens = shlex.split(command_line, posix=True)
    except ValueError as exc:
        # Guillemets shell non équilibrés dans une commande contenant python
        if re.search(r"\bpython3?\b\s+-c\b", command_line):
            extracted.append(("shell_quote_error", f"def __unbalanced_shell_quotes__(\n# {exc}"))
        return extracted

    base_dir = Path(cwd) if cwd else Path.cwd()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        base_tok = Path(tok).name
        if base_tok in ("python", "python3") or re.match(r"^python3\.\d+$", base_tok):
            # Parcours des arguments de python
            j = i + 1
            while j < len(tokens):
                arg = tokens[j]
                if arg == "-c" and j + 1 < len(tokens):
                    extracted.append(("python -c", tokens[j + 1]))
                    j += 2
                    break
                if arg == "-m" and j + 1 < len(tokens):
                    j += 2
                    break
                if arg.startswith("-"):
                    j += 1
                    continue
                if arg.endswith(".py"):
                    cand = Path(arg) if Path(arg).is_absolute() else (base_dir / arg)
                    if cand.is_file():
                        try:
                            extracted.append((str(cand), cand.read_text(encoding="utf-8")))
                        except Exception:
                            pass
                break
            i = j
        else:
            i += 1
    return extracted


def _simulate_replace_file_content(args: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Simule replace_file_content / multi_replace_file_content en mémoire et retourne (new_source, error_msg)."""
    target_file = args.get("TargetFile", "")
    if not target_file or not target_file.endswith((".py", ".md", ".markdown")):
        return None, None
    path = Path(target_file)
    if not path.is_file():
        return None, None
    try:
        content = path.read_text(encoding="utf-8")
    except Exception:
        return None, None

    if "ReplacementChunks" in args:
        chunks = args.get("ReplacementChunks") or []
    else:
        chunks = [
            {
                "TargetContent": args.get("TargetContent", ""),
                "ReplacementContent": args.get("ReplacementContent", ""),
                "AllowMultiple": args.get("AllowMultiple", False),
            }
        ]

    sim_content = content
    for ch in chunks:
        target = ch.get("TargetContent", "")
        repl = ch.get("ReplacementContent", "")
        if not target or target not in sim_content:
            return None, None
        if ch.get("AllowMultiple", False):
            sim_content = sim_content.replace(target, repl)
        else:
            sim_content = sim_content.replace(target, repl, 1)
    return sim_content, None


def run_jetski_pre_tool_hook() -> int:
    """
    Hook `PreToolUse` Jetski : lit le JSON `toolCall` sur stdin, vérifie l'AST de tout code Python
    écrit, modifié ou exécuté, vérifie la présence des 2 images sous tout bloc ```mermaid dans `.md`,
    et effectue un pré-test d'exécution à blanc (dry-run) sur les snippets inline en lecture seule.
    """
    raw = sys.stdin.read().strip()
    if not raw:
        print(json.dumps({"decision": "allow"}))
        return 0

    try:
        payload = json.loads(raw)
    except Exception:
        print(json.dumps({"decision": "allow"}))
        return 0

    tool_call = payload.get("toolCall") or {}
    tool_name = (tool_call.get("name") or "").lower()
    args = tool_call.get("args") or {}

    diagnostics: List[ASTDiagnostic] = []

    if tool_name == "write_to_file":
        target_file = str(args.get("TargetFile") or "")
        code_content = str(args.get("CodeContent") or "")
        if target_file.endswith(".py"):
            diagnostics.append(validate_python_source(code_content, target_name=target_file))
        elif target_file.endswith((".md", ".markdown")):
            diagnostics.extend(validate_markdown_code_blocks(code_content, target_name=target_file))

    elif tool_name in ("replace_file_content", "multi_replace_file_content"):
        target_file = str(args.get("TargetFile") or "")
        if target_file.endswith(".py"):
            sim_source, _ = _simulate_replace_file_content(args)
            if sim_source is not None:
                diagnostics.append(validate_python_source(sim_source, target_name=f"{target_file} (post-edit)"))
        elif target_file.endswith((".md", ".markdown")):
            sim_source, _ = _simulate_replace_file_content(args)
            if sim_source is not None:
                diagnostics.extend(validate_markdown_code_blocks(sim_source, target_name=f"{target_file} (post-edit)"))

    elif tool_name == "notebook_edit":
        action = str(args.get("Action") or "").lower()
        cell_type = str(args.get("CellType") or "code").lower()
        content = str(args.get("Content") or "")
        if action in ("add", "update") and cell_type == "code" and content.strip():
            nb_path = str(args.get("NotebookPath") or "<notebook_cell>")
            diagnostics.append(
                validate_python_source(content, target_name=nb_path, strip_ipython_magics=True)
            )

    elif tool_name == "run_command":
        cmd = str(args.get("CommandLine") or "")
        cwd = str(args.get("Cwd") or "")
        for label, snippet in extract_python_from_shell_command(cmd, cwd=cwd or None):
            diag = validate_python_source(snippet, target_name=label)
            diagnostics.append(diag)
            if diag.valid and label in ("heredoc_python", "python -c"):
                runtime_diag = _dry_run_inline_python(snippet, target_name=label, cwd=cwd or None)
                if runtime_diag is not None:
                    diagnostics.append(runtime_diag)

    failed = [d for d in diagnostics if not d.valid]
    if failed:
        d = failed[0]
        loc = f" (ligne {d.lineno}, col {d.col_offset})" if d.lineno else ""
        src = f"\n  Ligne fautive : `{d.source_line.strip()}`" if d.source_line else ""
        hint = f"\n  {d.hint}" if d.hint else ""
        reason = (
            f"❌ [python-ast-guard] {d.error_type} détectée dans `{d.target}`{loc} : {d.message}.{src}{hint}\n"
            f"Corrige le code Python avant d'écrire ou d'exécuter cette commande."
        )
        print(json.dumps({"decision": "deny", "reason": reason}, ensure_ascii=False))
        return 0

    print(json.dumps({"decision": "allow"}))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="Fichiers .py ou dossiers à valider")
    parser.add_argument("--code", help="Code Python en ligne à valider")
    parser.add_argument("--stdin", action="store_true", help="Lire le code Python depuis stdin")
    parser.add_argument("--cmd", help="Valider les fragments Python (`python -c`, heredoc, script.py) d'une commande shell")
    parser.add_argument("--markdown", action="store_true", help="Extraire et valider les blocs ```python d'un fichier Markdown")
    parser.add_argument("--check-safety", action="store_true", help="Exécuter aussi ReadOnlyASTGuard (SafeProbeHarness)")
    parser.add_argument("--jetski-hook", action="store_true", help="Mode hook PreToolUse Jetski (JSON stdin -> JSON stdout)")
    parser.add_argument("--json", action="store_true", help="Afficher le rapport en JSON")
    args = parser.parse_args(argv)

    if args.jetski_hook:
        return run_jetski_pre_tool_hook()

    diagnostics: List[ASTDiagnostic] = []

    if args.code is not None:
        diagnostics.append(validate_python_source(args.code, target_name="<inline_code>", check_safety=args.check_safety))

    if args.stdin:
        src = sys.stdin.read()
        if args.markdown:
            diagnostics.extend(validate_markdown_code_blocks(src, target_name="<stdin_markdown>"))
        else:
            diagnostics.append(validate_python_source(src, target_name="<stdin>", check_safety=args.check_safety))

    if args.cmd is not None:
        snippets = extract_python_from_shell_command(args.cmd)
        if not snippets:
            diagnostics.append(ASTDiagnostic(target="<shell_cmd>", valid=True, message="No inline python snippet found"))
        for label, snippet in snippets:
            diagnostics.append(validate_python_source(snippet, target_name=label, check_safety=args.check_safety))

    for raw_path in args.paths:
        p = Path(raw_path)
        if p.is_dir():
            for py_file in sorted(p.rglob("*.py")):
                if ".venv" in py_file.parts or "__pycache__" in py_file.parts:
                    continue
                src = py_file.read_text(encoding="utf-8", errors="replace")
                diagnostics.append(validate_python_source(src, target_name=str(py_file), check_safety=args.check_safety))
        elif p.is_file():
            src = p.read_text(encoding="utf-8", errors="replace")
            if args.markdown or p.suffix.lower() in (".md", ".markdown"):
                diagnostics.extend(validate_markdown_code_blocks(src, target_name=str(p)))
            else:
                diagnostics.append(validate_python_source(src, target_name=str(p), check_safety=args.check_safety))
        else:
            diagnostics.append(ASTDiagnostic(target=str(p), valid=False, error_type="FileNotFoundError", message="File not found"))

    if args.json:
        print(json.dumps([asdict(d) for d in diagnostics], ensure_ascii=False, indent=2))
    else:
        for d in diagnostics:
            if d.valid:
                extra = f" (funcs={d.functions_count}, classes={d.classes_count})"
                if d.safety_ok:
                    extra += f" [SafeProbeHarness: OK]"
                print(f"✅ AST OK — {d.target}{extra}")
            else:
                loc = f":{d.lineno}:{d.col_offset}" if d.lineno else ""
                print(f"❌ AST FAIL — {d.target}{loc} [{d.error_type}] {d.message}")
                if d.source_line:
                    print(f"   Line: {d.source_line.strip()}")
                if d.hint:
                    print(f"   {d.hint}")

    return 0 if all(d.valid for d in diagnostics) else 1


if __name__ == "__main__":
    raise SystemExit(main())
