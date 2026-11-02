"""
Exécution de projets multi-fichiers pour SkillForge (ToolForge) et pour la métrique d'exécution réelle du harnais.

Générique : aucune connaissance d'une tâche. Un projet est un dossier ; les types de projet sont détectés par les
extensions et les fichiers d'entrée présents :
  - Python  : compilation de chaque `.py`, puis tests `unittest` découverts (`test*.py` / `*_test.py`) s'il y en a,
              sinon exécution du point d'entrée (`main.py`, `__main__.py` ou unique module avec `__main__`) ;
  - Node.js : `node --check` de chaque fichier JS hors scripts de navigateur, puis `node --test` si des fichiers de test
              existent, sinon exécution du point d'entrée (`package.json` "main", `index.js`, `main.js`) ;
  - Rust    : `rustc --edition 2021` sur `main.rs` (ou `src/main.rs`) puis exécution, et `rustc --test` si des `#[test]`
              existent ; bibliothèque seule (`lib.rs`) : tests uniquement ;
  - Web     : `index.html` (ou premier `.html`) ; scripts locaux classiques intégrés dans l'ordre, références locales
              vérifiées, puis navigateur headless existant (`_verify_html5_app_runtime_in_sandbox`, 15 frames + entrées).
              Les scripts `type="module"` sont refusés : ils ne se chargent pas depuis `file://`.

`verify_response_execution(text)` reconstruit un projet à partir d'une réponse « chemin + bloc de code » ; sinon elle
délègue à la vérification par blocs existante (`_verify_polyglot_code_in_sandbox`), pour comparer tous les systèmes
avec la même procédure.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_TIMEOUT_S = float(os.environ.get("SKILLFORGE_RUN_TIMEOUT_S", "12"))

_PATH_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*\*|(?:file|fichier|path|chemin)\s*:\s*)?`?(?P<path>[A-Za-z0-9_.\-/]+\.[A-Za-z0-9]{1,8})`?\**\s*:?\s*$",
    re.IGNORECASE,
)
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*([A-Za-z0-9_+\-#.]*)\s*$")
_SCRIPT_TAG_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
_SRC_ATTR_RE = re.compile(r"""\bsrc\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
_TYPE_MODULE_RE = re.compile(r"""\btype\s*=\s*["']module["']""", re.IGNORECASE)
_LOCAL_REF_RE = re.compile(r"""<(?:link|img|audio|source)\b[^>]*\b(?:href|src)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)


# --------------------------------------------------------------------------------------------------------------
# Système de fichiers
# --------------------------------------------------------------------------------------------------------------
def _normalize_rel(rel: str) -> str:
    rel = (rel or "").strip().replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    return rel


def safe_join(root: Path, rel: str) -> Path:
    """Chemin `rel` résolu sous `root` ; refuse les chemins absolus et les sorties du dossier (`..`)."""
    rel = _normalize_rel(rel)
    if not rel or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
        raise ValueError(f"chemin refusé (vide ou absolu) : {rel!r}")
    target = (root / rel).resolve()
    root_r = root.resolve()
    if target != root_r and root_r not in target.parents:
        raise ValueError(f"chemin refusé (hors de l'espace de travail) : {rel!r}")
    return target


def list_project_files(root: Path) -> List[str]:
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
            out.append(p.relative_to(root).as_posix())
    return out


def parse_files_from_response(text: str) -> Dict[str, str]:
    """Extrait les fichiers d'une réponse où chaque bloc de code est précédé d'une ligne d'en-tête portant son chemin."""
    lines = (text or "").splitlines()
    files: Dict[str, str] = {}
    i = 0
    pending_path: Optional[str] = None
    while i < len(lines):
        ln = lines[i]
        m_fence = _FENCE_OPEN_RE.match(ln)
        if m_fence:
            fence = m_fence.group(1)
            body: List[str] = []
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith(fence[:3]):
                body.append(lines[j])
                j += 1
            if pending_path and j < len(lines):
                files[pending_path] = "\n".join(body) + "\n"
            pending_path = None
            i = j + 1
            continue
        m_path = _PATH_HEADER_RE.match(ln)
        if m_path:
            pending_path = _normalize_rel(m_path.group("path"))
        elif ln.strip():
            pending_path = None
        i += 1
    return files


def write_files(root: Path, files: Dict[str, str]) -> List[str]:
    written = []
    for rel, content in files.items():
        dst = safe_join(root, rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        written.append(dst.relative_to(root.resolve()).as_posix())
    return written


# --------------------------------------------------------------------------------------------------------------
# Détection
# --------------------------------------------------------------------------------------------------------------
def _browser_script_paths(root: Path) -> List[str]:
    out: List[str] = []
    for html in sorted(root.rglob("*.html")):
        src = html.read_text(encoding="utf-8", errors="replace")
        for attrs, _ in _SCRIPT_TAG_RE.findall(src):
            m = _SRC_ATTR_RE.search(attrs)
            if m and not re.match(r"^(?:https?:)?//", m.group(1)):
                try:
                    out.append(safe_join(html.parent, m.group(1)).relative_to(root.resolve()).as_posix())
                except ValueError:
                    continue
    return out


def detect_project_kinds(root: Path) -> List[str]:
    files = list_project_files(root)
    exts = {Path(f).suffix.lower() for f in files}
    kinds: List[str] = []
    if ".html" in exts:
        kinds.append("web")
    if ".py" in exts:
        kinds.append("python")
    browser_js = set(_browser_script_paths(root))
    node_js = [f for f in files if Path(f).suffix.lower() in (".js", ".mjs", ".cjs") and f not in browser_js]
    if node_js:
        kinds.append("node")
    if ".rs" in exts:
        kinds.append("rust")
    return kinds


# --------------------------------------------------------------------------------------------------------------
# Exécuteurs
# --------------------------------------------------------------------------------------------------------------
def _run(cmd: List[str], cwd: Path, timeout_s: float) -> Tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s, check=False)
        return p.returncode, ((p.stdout or "") + ("\n" if p.stdout and p.stderr else "") + (p.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return 124, f"timeout après {timeout_s:.0f} s : {' '.join(cmd[:3])}"
    except FileNotFoundError as e:
        return 127, f"exécutable introuvable : {e}"


def run_python_project(root: Path, timeout_s: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    py_files = [f for f in list_project_files(root) if f.endswith(".py")]
    for f in py_files:
        rc, out = _run([sys.executable, "-m", "py_compile", f], root, timeout_s)
        if rc != 0:
            return {"ok": False, "stage": "compile", "file": f, "log": out[-1500:]}
    tests = [f for f in py_files if re.match(r"(?:.*/)?(?:test_[^/]*|[^/]*_test)\.py$", f)]
    if tests:
        rc, out = _run([sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test*.py", "-t", "."], root, timeout_s)
        if re.search(r"\bRan 0 tests?\b", out):
            rc, out = _run([sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "*_test.py", "-t", "."], root, timeout_s)
        if re.search(r"\bRan 0 tests?\b", out):
            rc, out = _run([sys.executable, "-m", "unittest", *tests], root, timeout_s)
        return {"ok": rc == 0 and not re.search(r"\bRan 0 tests?\b", out), "stage": "tests", "log": out[-2500:]}
    entry = next((f for f in ("main.py", "__main__.py", "app.py") if f in py_files), None)
    if entry is None:
        mains = [f for f in py_files if "__main__" in (root / f).read_text(encoding="utf-8", errors="replace")]
        entry = mains[0] if len(mains) == 1 else None
    if entry is None:
        return {"ok": True, "stage": "compile_only", "log": f"{len(py_files)} fichier(s) compilé(s), aucun point d'entrée ni test"}
    rc, out = _run([sys.executable, entry], root, timeout_s)
    return {"ok": rc == 0, "stage": "run", "file": entry, "log": out[-2500:]}


def _node_bin() -> Optional[str]:
    return shutil.which("node")


def run_node_project(root: Path, timeout_s: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    node = _node_bin()
    if not node:
        return {"ok": False, "stage": "setup", "log": "node introuvable"}
    browser_js = set(_browser_script_paths(root))
    js_files = [f for f in list_project_files(root)
                if Path(f).suffix.lower() in (".js", ".mjs", ".cjs") and f not in browser_js]
    for f in js_files:
        rc, out = _run([node, "--check", f], root, timeout_s)
        if rc != 0:
            return {"ok": False, "stage": "syntax", "file": f, "log": out[-1500:]}
    tests = [f for f in js_files if re.search(r"(?:^|/)(?:test/|tests/)|\.test\.[cm]?js$|\.spec\.[cm]?js$", f)]
    if tests:
        rc, out = _run([node, "--test", *tests], root, timeout_s)
        return {"ok": rc == 0, "stage": "tests", "log": out[-2500:]}
    entry = None
    pkg = root / "package.json"
    if pkg.is_file():
        try:
            entry = json.loads(pkg.read_text(encoding="utf-8")).get("main")
        except Exception:
            entry = None
    entry = entry if entry in js_files else next((f for f in ("index.js", "main.js", "app.js", "index.mjs", "main.mjs") if f in js_files), None)
    if entry is None and len(js_files) == 1:
        entry = js_files[0]
    if entry is None:
        return {"ok": True, "stage": "syntax_only", "log": f"{len(js_files)} fichier(s) vérifié(s), aucun point d'entrée ni test"}
    rc, out = _run([node, entry], root, timeout_s)
    return {"ok": rc == 0, "stage": "run", "file": entry, "log": out[-2500:]}


def _rustc_bin() -> Optional[str]:
    try:
        from local_llm_adk.architectures.adk_parallel_forge_moa import _find_rustc_binary
        return _find_rustc_binary()
    except Exception:
        return shutil.which("rustc")


def run_rust_project(root: Path, timeout_s: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    rustc = _rustc_bin()
    if not rustc:
        return {"ok": False, "stage": "setup", "log": "rustc introuvable"}
    files = list_project_files(root)
    main = next((f for f in ("src/main.rs", "main.rs") if f in files), None)
    lib = next((f for f in ("src/lib.rs", "lib.rs") if f in files), None)
    crate = main or lib or (next((f for f in files if f.endswith(".rs")), None))
    if not crate:
        return {"ok": False, "stage": "setup", "log": "aucun fichier .rs"}
    build = Path(tempfile.mkdtemp(prefix="skillforge_rust_"))
    try:
        has_tests = any("#[test]" in (root / f).read_text(encoding="utf-8", errors="replace") for f in files if f.endswith(".rs"))
        if crate == main or (crate not in (lib,) and "fn main" in (root / crate).read_text(encoding="utf-8", errors="replace")):
            rc, out = _run([rustc, "--edition", "2021", "-A", "warnings", crate, "-o", str(build / "app")], root, max(timeout_s, 30))
            if rc != 0:
                return {"ok": False, "stage": "compile", "file": crate, "log": out[-2500:]}
            rc, out = _run([str(build / "app")], root, timeout_s)
            if rc != 0:
                return {"ok": False, "stage": "run", "file": crate, "log": out[-2500:]}
        if has_tests or crate == lib:
            rc, out = _run([rustc, "--edition", "2021", "--test", "-A", "warnings", crate, "-o", str(build / "tests")], root, max(timeout_s, 30))
            if rc != 0:
                return {"ok": False, "stage": "compile_tests", "file": crate, "log": out[-2500:]}
            rc, out = _run([str(build / "tests"), "--test-threads=1"], root, timeout_s)
            return {"ok": rc == 0, "stage": "tests", "file": crate, "log": out[-2500:]}
        return {"ok": True, "stage": "run", "file": crate, "log": "binaire exécuté (code 0)"}
    finally:
        shutil.rmtree(build, ignore_errors=True)


def bundle_web_page(root: Path) -> Tuple[Optional[str], List[str]]:
    """Page d'entrée avec scripts locaux intégrés dans l'ordre ; retourne (html, problèmes)."""
    htmls = [f for f in list_project_files(root) if f.lower().endswith(".html")]
    entry = "index.html" if "index.html" in htmls else (htmls[0] if htmls else None)
    if entry is None:
        return None, ["aucune page .html"]
    page_path = root / entry
    html = page_path.read_text(encoding="utf-8", errors="replace")
    problems: List[str] = []
    for ref in _LOCAL_REF_RE.findall(html):
        if re.match(r"^(?:https?:|data:|//|#|mailto:)", ref):
            continue
        try:
            if not safe_join(page_path.parent, ref.split("?")[0].split("#")[0]).is_file():
                problems.append(f"référence locale manquante : {ref}")
        except ValueError as e:
            problems.append(str(e))

    def _inline_css(m: "re.Match[str]") -> str:
        href = m.group(1)
        if re.match(r"^(?:https?:)?//", href) or not href.split("?")[0].lower().endswith(".css"):
            return m.group(0)
        try:
            css_path = safe_join(page_path.parent, href.split("?")[0].split("#")[0])
        except ValueError:
            return m.group(0)
        if not css_path.is_file():
            return m.group(0)
        css = css_path.read_text(encoding="utf-8", errors="replace").replace("</style", "<\\/style")
        return f"<style>/* {href} */\n{css}\n</style>"

    def _inline(m: "re.Match[str]") -> str:
        attrs, body = m.group(1), m.group(2)
        if _TYPE_MODULE_RE.search(attrs):
            problems.append("script type=\"module\" : ne se charge pas depuis file:// (utiliser des scripts classiques ordonnés)")
            return m.group(0)
        m_src = _SRC_ATTR_RE.search(attrs)
        if not m_src:
            return m.group(0)
        src = m_src.group(1)
        if re.match(r"^(?:https?:)?//", src):
            return m.group(0)
        try:
            js_path = safe_join(page_path.parent, src)
        except ValueError as e:
            problems.append(str(e))
            return m.group(0)
        if not js_path.is_file():
            problems.append(f"script local manquant : {src}")
            return m.group(0)
        code = js_path.read_text(encoding="utf-8", errors="replace").replace("</script", "<\\/script")
        return f"<script>/* {src} */\n{code}\n</script>"

    bundled = re.sub(r"""<link\b[^>]*\bhref\s*=\s*["']([^"']+)["'][^>]*/?>""", _inline_css, html, flags=re.IGNORECASE)
    bundled = _SCRIPT_TAG_RE.sub(_inline, bundled)
    return bundled, problems


def run_web_project(root: Path, timeout_s: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    bundled, problems = bundle_web_page(root)
    if bundled is None:
        return {"ok": False, "stage": "setup", "log": "; ".join(problems)}
    if problems:
        return {"ok": False, "stage": "references", "log": "; ".join(problems)[:1500]}
    from local_llm_adk.architectures.adk_parallel_forge_moa import _verify_html5_app_runtime_in_sandbox

    ok, err, metrics = _verify_html5_app_runtime_in_sandbox(bundled, timeout_s=timeout_s)
    return {"ok": bool(ok), "stage": "headless_browser", "log": (err or "")[-2000:], "metrics": metrics}


RUNNERS = {
    "web": run_web_project,
    "python": run_python_project,
    "node": run_node_project,
    "rust": run_rust_project,
}


def run_project_dir(root: Path, kinds: Optional[List[str]] = None, timeout_s: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    """Exécute tous les types de projet détectés ; ok seulement si au moins un type a été exécuté et que tout passe."""
    kinds = kinds or detect_project_kinds(root)
    results: Dict[str, Any] = {}
    for kind in kinds:
        runner = RUNNERS.get(kind)
        if runner is None:
            continue
        try:
            results[kind] = runner(root, timeout_s=timeout_s)
        except Exception as e:  # un exécuteur ne doit jamais faire tomber l'appelant
            results[kind] = {"ok": False, "stage": "runner_exception", "log": f"{type(e).__name__}: {e}"[:800]}
    ok = bool(results) and all(r.get("ok") for r in results.values())
    first_err = next((f"[{k}/{r.get('stage')}] {r.get('log', '')}" for k, r in results.items() if not r.get("ok")), "")
    return {"ok": ok, "kinds": list(results.keys()), "results": results, "error": first_err[:2500],
            "files": list_project_files(root)}


def verify_response_execution(text: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> Tuple[bool, str, Dict[str, Any]]:
    """Métrique d'exécution réelle commune à tous les systèmes évalués (mode projet ou mode blocs)."""
    files = parse_files_from_response(text)
    if files:
        tmp = Path(tempfile.mkdtemp(prefix="skillforge_eval_"))
        try:
            write_files(tmp, files)
            res = run_project_dir(tmp, timeout_s=timeout_s)
            details = {"mode": "project", "languages_tested": res["kinds"], "files": res["files"], "results": res["results"]}
            return bool(res["ok"]), res["error"], details
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    from local_llm_adk.architectures.adk_parallel_forge_moa import _verify_polyglot_code_in_sandbox

    ok, err, det = _verify_polyglot_code_in_sandbox(text, timeout_s=max(4.0, timeout_s / 3))
    det = dict(det or {})
    det["mode"] = "blocks"
    return bool(ok and det.get("languages_tested")), err, det
