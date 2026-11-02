"""Pont ToolForge de SkillForge (points 6, 9, 13) : outils d'écriture, d'exécution et de contrôle de syntaxe.

- Les fichiers d'un projet ne sont écrits que par `write_file`, qui contrôle la syntaxe à l'écriture
  (`toolforge_registry.verify_single_code_block`, langage déduit de l'extension via la config).
- `run_project` exécute le projet entier (Python, Node.js, Rust, navigateur headless multi-fichiers).
- Chaque résultat d'outil est inscrit de façon déterministe dans le JTMS : version de fichier = prémisse (la version
  précédente est retirée), « syntaxe OK », « projet s'exécute » = croyances justifiées par les versions concernées.
  Avant de relancer un projet, le JTMS est consulté : un résultat déjà établi pour la même arborescence est réutilisé.
- Dépôt de tools persistant (`tools/registry.json`) : outils intégrés déclarés dans le fichier (descriptions et
  paramètres lus dans le fichier) + outils forgés (module Python `TOOL_META`/`run(args)`/`self_test()`), mis en
  quarantaine avec provenance, vérifiés structurellement (AST, imports autorisés, appels interdits, auto-test en
  sous-processus) avant tout usage.
"""
from __future__ import annotations

import ast
import datetime
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from local_llm_adk.skillforge_moa.config import SkillForgeConfig
from local_llm_adk.skillforge_moa.project_runner import run_project_dir, safe_join
from local_llm_adk.skillforge_moa.textutil import sha8, truncate_head, truncate_middle
from local_llm_adk.skillforge_moa.workspace import Workspace

_TOOL_NAME_RE = r"[a-z][a-z0-9_]{2,40}"


# --------------------------------------------------------------------------------------------------------------
# Dépôt de tools persistant
# --------------------------------------------------------------------------------------------------------------
class ToolRepository:
    def __init__(self, cfg: SkillForgeConfig, allow_quarantine: bool = True, quarantine_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.registry_path = cfg.repo_path(str(cfg.require("tools.registry")))
        self.quarantine_dir = quarantine_dir or cfg.repo_path(str(cfg.get("tools.quarantine_dir", "quarantine/tools")))
        self.allow_quarantine = allow_quarantine
        self.reload()

    def reload(self) -> None:
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self.builtins: Dict[str, Dict[str, Any]] = dict(raw.get("builtin") or {})
        self.meta: Dict[str, Dict[str, Any]] = dict(raw.get("meta") or {})
        self.forged: Dict[str, Dict[str, Any]] = {}
        for name, spec in (raw.get("forged") or {}).items():
            spec = dict(spec)
            spec["path"] = str(self.registry_path.parent / spec["file"])
            spec["status"] = "repo"
            self.forged[name] = spec
        if self.allow_quarantine and self.quarantine_dir.is_dir():
            for prov_f in sorted(self.quarantine_dir.glob("*/provenance.json")):
                try:
                    prov = json.loads(prov_f.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                name = prov.get("name")
                if not prov.get("verified") or not name or name in self.forged or name in self.builtins:
                    continue
                self.forged[name] = {"description": prov.get("description", ""), "params": prov.get("params", {}),
                                     "path": str(prov_f.parent / "tool.py"), "status": "quarantine",
                                     "sha256": prov.get("sha256")}

    def has(self, name: str) -> bool:
        return name in self.builtins or name in self.forged

    def catalog(self, include_builtin: bool = True) -> List[Dict[str, Any]]:
        out = []
        if include_builtin:
            for n, s in sorted(self.builtins.items()):
                out.append({"name": n, "description": s.get("description", ""), "params": s.get("params", {}), "kind": "builtin"})
        for n, s in sorted(self.forged.items()):
            out.append({"name": n, "description": s.get("description", ""), "params": s.get("params", {}),
                        "kind": "forged", "status": s.get("status")})
        return out

    def description(self, name: str) -> str:
        spec = self.builtins.get(name) or self.forged.get(name) or {}
        return str(spec.get("description", ""))

    def fingerprint(self) -> str:
        h = hashlib.sha256(self.registry_path.read_bytes())
        for n, s in sorted(self.forged.items()):
            if s.get("status") == "repo" and Path(s["path"]).is_file():
                h.update(n.encode("utf-8"))
                h.update(Path(s["path"]).read_bytes())
        return h.hexdigest()

    # ---- vérification structurelle d'un outil forgé ---------------------------------------------------------
    def verify_source(self, source: str) -> Tuple[bool, str, Dict[str, Any]]:
        allowed = set(self.cfg.get("tools.allowed_imports") or [])
        forbidden = set(self.cfg.get("tools.forbidden_calls") or [])
        max_chars = int(self.cfg.get("tools.max_source_chars", 20000))
        if len(source) > max_chars:
            return False, f"source trop longue ({len(source)} > {max_chars})", {}
        try:
            tree = ast.parse(source)
            compile(source, "<forged_tool>", "exec")
        except SyntaxError as e:
            return False, f"SyntaxError: {e.msg} (ligne {e.lineno})", {}
        names = set()
        meta: Dict[str, Any] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] not in allowed:
                        return False, f"import non autorisé : {a.name}", {}
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] not in allowed:
                    return False, f"import non autorisé : {node.module}", {}
            elif isinstance(node, ast.Call):
                fn = node.func
                dotted = fn.id if isinstance(fn, ast.Name) else (
                    f"{fn.value.id}.{fn.attr}" if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) else "")
                if dotted and (dotted in forbidden or dotted.split(".")[-1] in forbidden):
                    return False, f"appel interdit : {dotted}", {}
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node in tree.body:
                names.add(node.name)
            elif isinstance(node, ast.Assign) and node in tree.body:
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "TOOL_META":
                        try:
                            meta = ast.literal_eval(node.value)
                        except ValueError:
                            return False, "TOOL_META doit être un littéral", {}
        for required in ("run", "self_test"):
            if required not in names:
                return False, f"fonction {required}() absente", {}
        if not isinstance(meta, dict) or not meta.get("name") or not meta.get("description"):
            return False, "TOOL_META (dict avec name et description) absent", {}
        import re as _re
        if not _re.fullmatch(_TOOL_NAME_RE, str(meta["name"])):
            return False, "TOOL_META.name invalide (minuscules, chiffres, _)", {}
        ok, out = _run_tool_subprocess(source, "self_test", {}, float(self.cfg.get("tools.run_timeout_s", 12)))
        if not ok:
            return False, f"self_test en échec : {truncate_head(str(out), 400)}", meta
        return True, "ok", meta

    def propose(self, source: str, provenance: Dict[str, Any]) -> Dict[str, Any]:
        ok, reason, meta = self.verify_source(source)
        name = str(meta.get("name") or f"tool_{sha8(source)}")
        if name in self.builtins or (name in self.forged and self.forged[name].get("status") == "repo"):
            return {"ok": False, "reason": f"un outil du dépôt porte déjà le nom {name}", "name": name}
        dst = self.quarantine_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "tool.py").write_text(source, encoding="utf-8")
        prov = {**provenance, "name": name, "description": meta.get("description", ""), "params": meta.get("params", {}),
                "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(), "verified": bool(ok), "reason": reason,
                "created_at": datetime.datetime.now().isoformat(timespec="seconds")}
        (dst / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")
        if ok:
            self.forged[name] = {"description": prov["description"], "params": prov["params"], "path": str(dst / "tool.py"),
                                 "status": "quarantine", "sha256": prov["sha256"]}
        return {"ok": bool(ok), "reason": reason, "name": name}

    def call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        spec = self.forged.get(name)
        if not spec:
            return {"ok": False, "error": f"outil forgé inconnu : {name}"}
        source = Path(spec["path"]).read_text(encoding="utf-8")
        ok, out = _run_tool_subprocess(source, "run", args or {}, float(self.cfg.get("tools.run_timeout_s", 12)))
        return {"ok": ok, "result": out} if ok else {"ok": False, "error": truncate_head(str(out), 800)}


_RUNNER = r"""
import json, sys, types
src = sys.stdin.read()
payload = json.loads(src.split("\n#__ARGS__\n", 1)[1])
mod = types.ModuleType("forged_tool")
exec(compile(src.split("\n#__ARGS__\n", 1)[0], "forged_tool.py", "exec"), mod.__dict__)
fn = getattr(mod, payload["fn"])
res = fn(payload["args"]) if payload["fn"] == "run" else fn()
if payload["fn"] == "self_test" and res is False:
    raise SystemExit("self_test returned False")
print("#__RESULT__" + json.dumps(res, default=str))
"""


def _run_tool_subprocess(source: str, fn: str, args: Dict[str, Any], timeout_s: float) -> Tuple[bool, Any]:
    stdin = source + "\n#__ARGS__\n" + json.dumps({"fn": fn, "args": args})
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=stdin, capture_output=True, text=True,
                           timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return False, f"timeout après {timeout_s:.0f} s"
    if p.returncode != 0:
        return False, (p.stderr or p.stdout or f"code {p.returncode}")[-1200:]
    marker = p.stdout.rfind("#__RESULT__")
    if marker < 0:
        return False, "aucun résultat"
    try:
        return True, json.loads(p.stdout[marker + len("#__RESULT__"):].strip() or "null")
    except json.JSONDecodeError:
        return False, "résultat non JSON"


# --------------------------------------------------------------------------------------------------------------
# Outils de l'espace de travail (enregistrement JTMS déterministe)
# --------------------------------------------------------------------------------------------------------------
class ToolForge:
    def __init__(self, cfg: SkillForgeConfig, ws: Workspace, tms: Any, repo: ToolRepository,
                 on_event: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self.cfg = cfg
        self.ws = ws
        self.tms = tms
        self.repo = repo
        self.on_event = on_event
        self.versions: Dict[str, str] = {}
        self._run_cache: Dict[str, Dict[str, Any]] = {}
        self.counters: Dict[str, int] = {}
        self.timeout_s = float(cfg.get("tools.run_timeout_s", 12))
        self.lang_by_ext: Dict[str, str] = dict(cfg.get("deliver.fence_languages") or {})

    # ---- utilitaires ----------------------------------------------------------------------------------------
    def _count(self, name: str) -> None:
        self.counters[name] = self.counters.get(name, 0) + 1

    def _emit(self, tool: str, args: Dict[str, Any], result: Dict[str, Any], author: str) -> Dict[str, Any]:
        self._count(tool)
        ev = self.ws.event(f"tool:{tool}", author=author, args=args, ok=result.get("ok"),
                           summary=truncate_head(json.dumps(result, ensure_ascii=False, default=str), 600))
        if self.on_event:
            self.on_event({"kind": f"tool:{tool}", "id": f"t{ev['seq']}", "author": author, "args": args, "result": result})
        return result

    def lang_for(self, path: str) -> str:
        return self.lang_by_ext.get(Path(path).suffix.lower(), "")

    def file_node(self, path: str) -> Optional[str]:
        v = self.versions.get(path)
        return f"file:{path}@{v}" if v else None

    def current_file_nodes(self) -> List[str]:
        return [f"file:{p}@{v}" for p, v in sorted(self.versions.items())]

    # ---- outils ---------------------------------------------------------------------------------------------
    def write_file(self, path: str, content: str, author: str = "engine") -> Dict[str, Any]:
        from local_llm_adk.architectures.toolforge_registry import verify_single_code_block

        try:
            dst = safe_join(self.ws.project, path)
        except ValueError as e:
            return self._emit("write_file", {"path": path}, {"ok": False, "error": str(e)}, author)
        rel = dst.relative_to(self.ws.project.resolve()).as_posix()
        content = content if content.endswith("\n") else content + "\n"
        ver = sha8(content)
        old = self.versions.get(rel)
        if old == ver and dst.is_file():
            return self._emit("write_file", {"path": rel}, {"ok": True, "path": rel, "unchanged": True,
                                                              "syntax_ok": self.tms.is_in(f"syntax_ok:{rel}@{ver}")}, author)
        n_lines = content.count("\n")
        lang = self.lang_for(rel)
        syntax_ok, err = (True, "")
        if lang and lang in set(self.cfg.get("tools.write_check_languages") or []):
            syntax_ok, err = verify_single_code_block(lang, content, timeout_s=max(2.0, self.timeout_s / 3))
        if (
            not syntax_ok
            and old
            and dst.is_file()
            and self.tms.is_in(f"syntax_ok:{rel}@{old}")
            and bool(self.cfg.get("tools.protect_valid_syntax_on_overwrite", True))
        ):
            rej_node = f"rejected_write:{rel}@{ver}"
            self.tms.premise(
                rej_node,
                f"rejected syntax-invalid overwrite of {rel}@{ver} by {author} (keeping valid {rel}@{old})",
                "file_version",
                {"path": rel, "version": ver, "kept_version": old, "lines": n_lines},
                informant=f"write_file:{author}",
            )
            self.tms.justify(
                f"syntax_error:{rel}@{ver}",
                f"syntax error in rejected overwrite {rel}@{ver}: {truncate_head(err, 200)}",
                [rej_node],
                [],
                "tool:write_file",
                "tool_result",
            )
            res = {
                "ok": False,
                "rejected_overwrite": True,
                "path": rel,
                "kept_version": old,
                "version": old,
                "attempted_version": ver,
                "lines": n_lines,
                "language": lang or None,
                "syntax_ok": False,
                "syntax_error": err or None,
            }
            return self._emit("write_file", {"path": rel, "chars": len(content)}, res, author)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        if old:
            self.tms.retract(f"file:{rel}@{old}", informant=f"write_file:{author}")
        self.versions[rel] = ver
        node = f"file:{rel}@{ver}"
        self.tms.premise(node, f"file {rel} version {ver} ({n_lines} lines) written by {author}", "file_version",
                         {"path": rel, "version": ver, "lines": n_lines}, informant=f"write_file:{author}")
        if syntax_ok:
            self.tms.justify(f"syntax_ok:{rel}@{ver}", f"syntax of {rel}@{ver} is valid ({lang or 'unchecked'})",
                             [node], [], "tool:write_file", "tool_result")
        else:
            self.tms.justify(f"syntax_error:{rel}@{ver}", f"syntax error in {rel}@{ver}: {truncate_head(err, 200)}",
                             [node], [], "tool:write_file", "tool_result")
        res = {"ok": True, "path": rel, "lines": n_lines, "version": ver, "language": lang or None,
               "syntax_ok": bool(syntax_ok), "syntax_error": (err or None) if not syntax_ok else None}
        return self._emit("write_file", {"path": rel, "chars": len(content)}, res, author)

    def read_file(self, path: str, max_chars: Optional[int] = None, author: str = "engine") -> Dict[str, Any]:
        limit = int(max_chars or self.cfg.get("limits.read_file_chars", 12000))
        try:
            p = safe_join(self.ws.project, path)
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        if not p.is_file():
            return {"ok": False, "error": f"fichier absent : {path}"}
        self._count("read_file")
        return {"ok": True, "path": path, "content": truncate_middle(p.read_text(encoding="utf-8", errors="replace"), limit)}

    def list_files(self, author: str = "engine") -> Dict[str, Any]:
        self._count("list_files")
        files = self.ws.project_files()
        return {"ok": True, "files": [{"path": f, "lines": (self.ws.project / f).read_text(encoding="utf-8", errors="replace").count("\n")}
                                      for f in files]}

    def check_syntax(self, path: str, author: str = "engine") -> Dict[str, Any]:
        from local_llm_adk.architectures.toolforge_registry import verify_single_code_block

        try:
            p = safe_join(self.ws.project, path)
        except ValueError as e:
            return self._emit("check_syntax", {"path": path}, {"ok": False, "error": str(e)}, author)
        if not p.is_file():
            return self._emit("check_syntax", {"path": path}, {"ok": False, "error": f"fichier absent : {path}"}, author)
        rel = p.relative_to(self.ws.project.resolve()).as_posix()
        ver = self.versions.get(rel)
        if ver and (self.tms.is_in(f"syntax_ok:{rel}@{ver}") or self.tms.is_in(f"syntax_error:{rel}@{ver}")):
            ok = self.tms.is_in(f"syntax_ok:{rel}@{ver}")
            return self._emit("check_syntax", {"path": rel}, {"ok": ok, "path": rel, "from_jtms": True,
                                                                 "explain": self.tms.explain(f"syntax_{'ok' if ok else 'error'}:{rel}@{ver}", 1)}, author)
        lang = self.lang_for(rel)
        checkable = bool(lang) and lang in set(self.cfg.get("tools.write_check_languages") or [])
        ok, err = verify_single_code_block(lang, p.read_text(encoding="utf-8", errors="replace"),
                                           timeout_s=max(2.0, self.timeout_s / 3)) if checkable else (True, "")
        return self._emit("check_syntax", {"path": rel}, {"ok": bool(ok), "path": rel, "language": lang or None,
                                                             "checked": checkable, "error": err or None}, author)

    def run_project(self, author: str = "engine", purpose: str = "run") -> Dict[str, Any]:
        tool = "run_tests" if purpose == "tests" else "run_project"
        files = self.ws.project_files()
        if not files:
            return self._emit(tool, {}, {"ok": False, "error": "projet vide"}, author)
        tree = self.ws.project_tree_hash()
        ok_key, fail_key = f"project_ok@{tree}", f"project_fail@{tree}"
        if tree in self._run_cache and (self.tms.is_in(ok_key) or self.tms.is_in(fail_key)):
            res = dict(self._run_cache[tree])
            res["from_jtms"] = True
            return self._emit(tool, {"tree": tree}, res, author)
        raw = run_project_dir(self.ws.project, timeout_s=self.timeout_s)
        if not raw.get("kinds"):
            return self._emit(tool, {"tree": tree}, {"ok": None, "tree": tree, "skipped": "no runnable project kind detected"}, author)
        per_kind = {k: {"ok": r.get("ok"), "stage": r.get("stage"), "file": r.get("file"),
                        "log": truncate_middle(str(r.get("log") or ""), int(self.cfg.get("limits.run_log_chars", 1500)))}
                    for k, r in (raw.get("results") or {}).items()}
        res = {"ok": bool(raw.get("ok")), "tree": tree, "kinds": raw.get("kinds"), "results": per_kind,
               "error": truncate_middle(str(raw.get("error") or ""), int(self.cfg.get("limits.run_log_chars", 1500))) or None}
        support = self.current_file_nodes()
        if res["ok"]:
            stages = ", ".join(f"{k}:{v.get('stage')}" for k, v in per_kind.items())
            self.tms.justify(ok_key, f"project (tree {tree}) executes successfully [{stages}]", support, [],
                             f"tool:{tool}", "tool_result", {"tree": tree})
        else:
            self.tms.justify(fail_key, f"project (tree {tree}) fails: {truncate_head(res['error'] or '', 240)}", support, [],
                             f"tool:{tool}", "tool_result", {"tree": tree})
        self._run_cache[tree] = res
        return self._emit(tool, {"tree": tree}, res, author)

    def run_tests(self, author: str = "engine") -> Dict[str, Any]:
        return self.run_project(author=author, purpose="tests")

    def jtms_query(self, text: str = "", limit: int = 15, author: str = "engine") -> Dict[str, Any]:
        self._count("jtms_query")
        terms = [t for t in (text or "").split() if t]
        return {"ok": True, "beliefs": self.tms.context(terms, limit=int(limit))}

    def call_tool(self, name: str, args: Optional[Dict[str, Any]] = None, author: str = "engine") -> Dict[str, Any]:
        builtin = {"write_file": lambda a: self.write_file(a.get("path", ""), a.get("content", ""), author),
                   "read_file": lambda a: self.read_file(a.get("path", ""), a.get("max_chars"), author),
                   "list_files": lambda a: self.list_files(author),
                   "check_syntax": lambda a: self.check_syntax(a.get("path", ""), author),
                   "run_project": lambda a: self.run_project(author),
                   "run_tests": lambda a: self.run_tests(author),
                   "jtms_query": lambda a: self.jtms_query(a.get("text", ""), a.get("limit", 15), author)}
        args = dict(args or {})
        if name in builtin and name in self.repo.builtins:
            return builtin[name](args)
        if name in self.repo.forged:
            t0 = time.perf_counter()
            res = self.repo.call(name, args)
            res["latency_s"] = round(time.perf_counter() - t0, 2)
            key = f"forged:{name}:{sha8(json.dumps(args, sort_keys=True, default=str))}"
            self.tms.premise(key, f"forged tool {name} {'succeeded' if res.get('ok') else 'failed'} on {truncate_head(json.dumps(args, default=str), 120)}",
                             "tool_result", {"tool": name, "ok": res.get("ok")}, informant="tool:forged")
            return self._emit("forged", {"name": name, "args": args}, res, author)
        return {"ok": False, "error": f"outil inconnu : {name}"}
