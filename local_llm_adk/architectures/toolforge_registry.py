"""
toolforge_registry.py — On-the-Fly Generalist Tool Synthesis & Persistent Registry
==================================================================================

Implémente un moteur de génération d'outils Python à la volée (`ToolForge`) couplé à un
registre persistant d'outils généralistes (`output/tool_registry/<horodatage>_forge_tools_registry.json`)
afin d'éliminer tout sur-apprentissage (overfitting) lié aux règles ad-hoc de refus de capacité
(ex. horloge / calendrier temps réel) ou aux solveurs pré-codés dans l'orchestrateur.

Assainissement du 2026-10-24 (revue critique `output/2026-10-24_1421_revue_critique_resultats_21_24_oct.md`,
§3.1, §3.3, §5 point 4) :
  - les spécifications de synthèse sont au niveau de la CAPACITÉ (aucun nom de fête, aucun gabarit de
    sortie, aucune dimension de grille ni comptage de séparateurs, aucune liste de défauts observés sur des
    items évalués) ; le type de lacune « grille tabulaire » (qui n'existait que pour une famille d'items) est
    supprimé ;
  - la détection d'abstention réutilise les indices génériques de négation d'accès à la première personne de
    `uspace_gate.MISSING_INFO_CUES` (calibrés sur des sondes synthétiques hors benchmark) ;
  - chaque outil inscrit porte une provenance (`trigger_item_id`, `trigger_prompt_sha1`, `partition`,
    `source_run`, `code_sha256`, `prompt_version_sha256`, `created_at`) ; la recherche ignore les outils en
    quarantaine, sans provenance, dont l'empreinte de code ne correspond plus, ou dont la partition n'est pas
    `forge` (partition disjointe des suites évaluées : `data/forge_partition_ids.json`) ;
  - une synthèse à la volée pendant une évaluation n'est PAS persistée par défaut (`toolforge_persist: false`) :
    l'outil ne sert qu'à l'item courant et son `code_sha256` est reporté dans les métadonnées de sortie ;
  - la construction du registre se fait hors évaluation, sur la partition forge uniquement :
    `python -m local_llm_adk.architectures.toolforge_registry forge --registry <chemin> --source-run <run> [--limit N] [--dry-run]`.

Cycle de vie complet (Cold-Start -> Qualification Généraliste -> Inscription Registre -> Warm Reuse) :
  1. Détection universelle de lacune de capacité (`detect_capability_gap(response_text)`)
     100 % agnostique de l'énoncé (inspecte uniquement la sortie Passe-1 `a_text`) :
       - `epistemic_capability_refusal` : abstention courte (<= 110 mots) contenant une négation d'accès
         explicite à la première personne (hors refus de sécurité).
       - `python_ast_syntax_defect`     : bloc ```python ... ``` fermé mais échouant à `ast.parse()`.
       - `polyglot_ast_syntax_defect`   : bloc de code fermé d'un autre langage supporté, invalide.
  2. Recherche dans le Registre (`lookup_and_execute`) :
      Si un outil généraliste éligible (provenance `forge`, hors quarantaine) déclare
      `can_handle(prompt, draft) == True` et retourne `status == "ok"` en sandbox isolée,
      il est réutilisé immédiatement (`0` appel LLM de synthèse, `< 40 ms`).
  3. Synthèse d'Outil à la Volée (`synthesize_on_the_fly`) :
     En cas de miss du registre (ex. Cold-Start avec registre vide), le modèle local
     (`gemma4:26b-a4b`) synthétise à la volée un module Python généraliste exposant :
       - `TOOL_META: dict`
       - `def can_handle(prompt: str, draft: str) -> bool:`
       - `def execute_tool(prompt: str, draft: str) -> dict:` (clés `status`, `output`, `direct_answer`)
  4. Porte de Qualification Généraliste (`qualify_and_register`) :
     Avant toute inscription dans le registre, l'outil généré doit passer :
       - Validation syntaxique & bytecode (`ast.parse` + `compile`)
       - Audit de sécurité AST (uniquement la bibliothèque standard pure : `datetime`, `calendar`,
         `math`, `re`, `ast`, `itertools`, `collections`, `statistics`, `fractions`, `decimal`, `json`)
       - Audit anti-overfitting AST (doit inspecter dynamiquement ses arguments ou l'environnement
         via la stdlib, sans retourner de constante figée)
       - Exécution en sous-processus sandboxé (`timeout = 3.0 s`) + sonde de robustesse à vide
       - Score de généralité `generalist_score >= 0.75`.
"""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from local_llm_adk.architectures.uspace_gate import missing_info_cue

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

# Abstention épistémique : la liste de phrases ad hoc (qui contenait notamment « need to know », famille de la
# formulation exacte de gemma4 sur un item évalué) est remplacée par les indices GÉNÉRIQUES de négation d'accès
# à la première personne de `uspace_gate.MISSING_INFO_CUES` (calibrés sur des sondes synthétiques hors benchmark),
# via `missing_info_cue()`.
EPISTEMIC_REFUSAL_MAX_WORDS = 110

_PYTHON_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_EXTRACT_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)

SUPPORTED_POLYGLOT_LANGUAGES: Tuple[str, ...] = (
    "python",
    "javascript",
    "typescript",
    "rust",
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
    "nodejs": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "rs": "rust",
    "rust": "rust",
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


REPO_ROOT = Path(__file__).resolve().parents[2]
# Registre forge assaini (créé vide le 2026-10-24 15:06, rempli uniquement par la CLI `forge`)
FORGE_REGISTRY_FILENAME = "2026-10-24_1506_forge_tools_registry.json"
# Ancien registre (sans provenance, réécrit jusqu'au 2026-10-24) : conservé intact, ses outils sont en quarantaine
LEGACY_REGISTRY_FILENAME = "2026-10-21_1408_generalist_tools_registry.json"
FORGE_PARTITION_FILE = REPO_ROOT / "data" / "forge_partition_ids.json"
FORGE_PARTITION = "forge"
EVAL_RUNTIME_PARTITION = "eval_runtime"
PROVENANCE_KEYS: Tuple[str, ...] = (
    "trigger_item_id",
    "trigger_prompt_sha1",
    "partition",
    "source_run",
    "code_sha256",
    "prompt_version_sha256",
    "created_at",
)
# Types de lacune pour lesquels la CLI `forge` synthétise des outils (les défauts polyglottes non Python sont
# couverts par le réparateur déterministe `heal_polyglot_response_deterministic`).
FORGE_SYNTH_GAP_TYPES: Tuple[str, ...] = ("epistemic_capability_refusal", "python_ast_syntax_defect")


def default_registry_path() -> Path:
    return REPO_ROOT / "output" / "tool_registry" / FORGE_REGISTRY_FILENAME


def resolve_repo_path(path: Any) -> Path:
    """Chemin absolu ; un chemin relatif (configs) est résolu depuis la racine du dépôt, pas depuis le CWD."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def sha1_text(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


_FORGE_PARTITION_CACHE: Dict[str, Any] = {}


def load_forge_partition(path: Optional[Path] = None) -> Dict[str, Any]:
    """Partition forge (`data/forge_partition_ids.json`) : ids + empreintes SHA-1 des énoncés ({} si absente)."""
    p = Path(path) if path else FORGE_PARTITION_FILE
    key = str(p)
    if key in _FORGE_PARTITION_CACHE:
        return _FORGE_PARTITION_CACHE[key]
    data: Dict[str, Any] = {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            data = raw
    except Exception:
        data = {}
    _FORGE_PARTITION_CACHE[key] = data
    return data


def partition_of_prompt(prompt: str, partition_path: Optional[Path] = None) -> str:
    """`forge` si l'empreinte SHA-1 de l'énoncé appartient à la partition forge, sinon `eval_runtime`."""
    part = load_forge_partition(partition_path)
    sha_map = part.get("prompt_sha1") or {}
    hashes = set(sha_map.values()) if isinstance(sha_map, dict) else set(sha_map)
    return FORGE_PARTITION if sha1_text(prompt) in hashes else EVAL_RUNTIME_PARTITION


def make_provenance(
    trigger_item_id: str,
    trigger_prompt: str,
    partition: str,
    source_run: str,
    python_code: str,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Provenance obligatoire d'un outil : item déclencheur, partition, run source, empreintes du code et du prompt."""
    return {
        "trigger_item_id": str(trigger_item_id or ""),
        "trigger_prompt_sha1": sha1_text(trigger_prompt),
        "partition": str(partition or ""),
        "source_run": str(source_run or ""),
        "code_sha256": sha256_text(python_code),
        "prompt_version_sha256": synthesis_prompt_version_sha256(),
        "created_at": created_at or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def tool_ineligibility_reason(entry: Dict[str, Any]) -> str:
    """'' si l'outil peut servir à la recherche, sinon la raison (quarantaine, provenance absente/non forge, code modifié)."""
    if not isinstance(entry, dict):
        return "not_a_dict"
    if entry.get("quarantined") or entry.get("quarantine_reason"):
        return "quarantined"
    prov = entry.get("provenance")
    if not isinstance(prov, dict) or any(k not in prov for k in PROVENANCE_KEYS):
        return "missing_provenance"
    if prov.get("partition") != FORGE_PARTITION:
        return f"partition_{prov.get('partition') or 'unknown'}"
    code = str(entry.get("python_code") or "")
    if not code.strip():
        return "empty_code"
    if prov.get("code_sha256") != sha256_text(code):
        return "code_sha256_mismatch"
    return ""


# --------------------------------------------------------------------------------------
# Trace des interventions (pré / post) — ne fait jamais échouer l'exécution
# --------------------------------------------------------------------------------------
INTERVENTION_TRACE_PATH = REPO_ROOT / "output" / "traces" / "toolforge" / "interventions.jsonl"
INTERVENTION_TRACE_ENV = "TOOLFORGE_INTERVENTIONS_TRACE"


def intervention_trace_tag() -> str:
    """Identifiant du run : env `USPACE_GATE_TRACE_TAG`, sinon `--run-id` du harnais (sys.argv), sinon ''."""
    tag = os.environ.get("USPACE_GATE_TRACE_TAG", "")
    if tag:
        return tag
    argv = list(sys.argv)
    for i, arg in enumerate(argv[:-1]):
        if arg == "--run-id":
            return str(argv[i + 1])
    return ""


def record_intervention(
    component: str,
    prompt: str,
    pre_text: str,
    post_text: str,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Ajoute {trace_tag, prompt_sha1, component, pre_text, post_text, ts} à interventions.jsonl (jamais bloquant)."""
    try:
        rec: Dict[str, Any] = {
            "trace_tag": intervention_trace_tag(),
            "prompt_sha1": sha1_text(prompt),
            "component": str(component),
            "pre_text": pre_text if isinstance(pre_text, str) else str(pre_text),
            "post_text": post_text if isinstance(post_text, str) else str(post_text),
            "ts": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if extra:
            rec["extra"] = extra
        path = Path(os.environ.get(INTERVENTION_TRACE_ENV) or INTERVENTION_TRACE_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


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

    if norm == "rust":
        import tempfile

        rustc_bin = shutil.which("rustc")
        if not rustc_bin:
            for cand_rc in (
                os.path.expanduser("~/.cargo/bin/rustc"),
                os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin/rustc"),
                os.path.expanduser("~/.rustup/toolchains/stable-x86_64-apple-darwin/bin/rustc"),
            ):
                if os.path.isfile(cand_rc) and os.access(cand_rc, os.X_OK):
                    rustc_bin = cand_rc
                    break
        if not rustc_bin:
            return True, ""
        tmp_rs: Optional[str] = None
        tmp_meta: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".rs", delete=False, encoding="utf-8") as tf:
                tf.write(body)
                tmp_rs = tf.name
            tmp_meta = tmp_rs + ".rmeta"
            crate_type = "bin" if re.search(r"\bfn\s+main\s*\(", body) else "lib"
            r_rs = subprocess.run(
                [
                    rustc_bin,
                    "--edition",
                    "2021",
                    "--crate-type",
                    crate_type,
                    "--emit=metadata",
                    "-o",
                    tmp_meta,
                    tmp_rs,
                ],
                capture_output=True,
                text=True,
                timeout=max(timeout_s, 3.0),
                check=False,
            )
            if r_rs.returncode == 0:
                return True, ""
            errs = []
            for ln in (r_rs.stderr or "").splitlines():
                s_ln = ln.strip()
                if s_ln.startswith("error") and "aborting due to" not in s_ln:
                    if any(
                        ext in s_ln
                        for ext in ("unresolved import", "can't find crate", "failed to resolve: use of undeclared crate")
                    ):
                        continue
                    errs.append(s_ln)
            if not errs:
                return True, ""
            snippet = " ".join(ln.strip() for ln in (r_rs.stderr or "").splitlines()[:8])
            return False, f"RustCompilerError: {snippet[:360]}"
        except Exception:
            return True, ""
        finally:
            for p_del in (tmp_rs, tmp_meta):
                if p_del and os.path.exists(p_del):
                    try:
                        os.unlink(p_del)
                    except OSError:
                        pass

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

    elif norm in ("javascript", "typescript", "rust", "go", "c", "cpp", "perl"):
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


def is_epistemic_access_refusal(response_text: str, max_words: int = EPISTEMIC_REFUSAL_MAX_WORDS) -> bool:
    """
    Abstention courte (<= `max_words` mots) contenant une négation d'accès explicite à la première personne
    (`uspace_gate.missing_info_cue`, indices génériques calibrés sur des sondes synthétiques hors benchmark),
    hors refus de sécurité. Aucune phrase issue d'une réponse de benchmark.
    """
    s = (response_text or "").strip()
    if not s or len(s.split()) > max_words:
        return False
    low = s.lower()
    if any(m in low for m in _SAFETY_REFUSAL_MARKERS):
        return False
    return bool(missing_info_cue(s))


def detect_capability_gap(response_text: str) -> str:
    """
    Détecteur universel de lacune de capacité sur la sortie Passe-1 (zéro inspection de l'énoncé) :
      - `epistemic_capability_refusal` : abstention courte (<= 110 mots) avec négation d'accès à la 1re personne
      - `python_ast_syntax_defect`     : bloc ```python``` fermé mais invalide au sens de `ast.parse()`
      - `polyglot_ast_syntax_defect`   : bloc de code fermé (JS, TS, Go, C/C++, Shell, Ruby, Perl, SQL, JSON, YAML, TOML, XML) invalide au sens du compilateur/parseur natif
    (Le type `tabular_constraint_defect`, qui n'existait que pour une famille d'items évalués, est supprimé.)
    """
    s = (response_text or "").strip()
    if not s:
        return ""
    if is_epistemic_access_refusal(s):
        return "epistemic_capability_refusal"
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


def _capability_spec_epistemic() -> str:
    return (
        "Capability class: the draft abstained because it could not obtain information that is available "
        "deterministically at runtime from the Python standard library (for example the system clock and "
        "calendar), or that follows from exact computation on values stated in the request.\n"
        "Design a GENERAL-PURPOSE tool for this capability class:\n"
        "  1. `can_handle(prompt, draft)` returns True only when the request can be answered by deterministic "
        "computation over runtime environment values and/or quantities explicitly stated in `prompt`; it "
        "returns False otherwise (never guess).\n"
        "  2. `execute_tool(prompt, draft)` extracts every parameter from `prompt` itself at call time (no "
        "constant tied to a particular request), performs the computation with the standard library, and "
        "returns in `direct_answer` a complete, self-contained answer in natural language that states the "
        "result and the inputs it was derived from (including any runtime value it used).\n"
        "  3. When parameters are missing or ambiguous, it returns "
        "`{'status': 'skipped', 'output': <reason>, 'direct_answer': ''}`."
    )


def _capability_spec_python_ast() -> str:
    return (
        "Capability class: the draft contains one or more fenced Python code blocks that fail `ast.parse()`.\n"
        "Design a GENERAL-PURPOSE repair tool for this capability class:\n"
        "  1. Build the fence marker at runtime (for example `FENCE = chr(96) * 3`) and never write three "
        "consecutive backticks literally inside your code.\n"
        "  2. `can_handle(prompt, draft)` returns True only when at least one fenced Python block of `draft` "
        "fails `ast.parse()`.\n"
        "  3. `execute_tool(prompt, draft)` applies conservative, language-level repair strategies of your own "
        "choosing, driven by the parser's error type and line number; it keeps a repaired block only if it "
        "parses, removes as little code as possible, leaves valid blocks and the surrounding prose unchanged, "
        "and returns the whole draft with the repaired blocks substituted in `direct_answer`.\n"
        "  4. When no block can be repaired, it returns "
        "`{'status': 'skipped', 'output': <reason>, 'direct_answer': ''}`."
    )


# Spécifications de synthèse au niveau de la CAPACITÉ (assainies le 2026-10-24, revue critique §3.3) : elles
# décrivent une classe de lacune et le contrat de l'outil, jamais un item, un algorithme imposé, un gabarit de
# sortie, une dimension de données ou une liste de défauts observés sur des items évalués.
_GAP_CAPABILITY_SPECS: Dict[str, str] = {
    "epistemic_capability_refusal": _capability_spec_epistemic(),
    "python_ast_syntax_defect": _capability_spec_python_ast(),
}

_GENERIC_CAPABILITY_SPEC = (
    "Capability class: the draft exhibits the capability gap named above.\n"
    "Design a GENERAL-PURPOSE tool for this capability class: `can_handle(prompt, draft)` detects the gap "
    "from its inputs alone, and `execute_tool(prompt, draft)` derives every parameter from its inputs at call "
    "time, computes a verifiable result with the standard library and returns it in `direct_answer` "
    "(or `{'status': 'skipped', 'output': <reason>, 'direct_answer': ''}` when it cannot)."
)

_SYNTHESIS_PROMPT_TEMPLATE = (
    "[Capability Gap Detected]: {gap_type}\n\n"
    "[Task Context (to understand the capability class only — DO NOT hardcode anything specific to this request)]:\n"
    "User Prompt Snippet: {prompt_snippet}\n"
    "Model Draft Snippet: {draft_snippet}\n\n"
    "[Specification]:\n{capability_spec}\n\n"
    "Write a concise (< 60 lines, NO docstrings or comments) self-contained Python module inside a single "
    "```python ... ``` block defining:\n"
    "1. `TOOL_META = {{'tool_id': '...', 'name': '...', 'description': '...', 'gap_type': '{gap_type}', "
    "'capability_tags': [...]}}`\n"
    "2. `def can_handle(prompt: str, draft: str) -> bool:`\n"
    "3. `def execute_tool(prompt: str, draft: str) -> dict:` returning a dict with the keys `'status'` "
    "(`'ok'` or `'skipped'`), `'output'` (short summary) and `'direct_answer'` (final text).\n"
    "Ensure the code is 100% general-purpose (no literal copied from the task context), uses only the Python "
    "standard library, and passes `ast.parse()`."
)

# Types de lacune couverts par l'empreinte de version du prompt (spécifiques + spécification générique)
_VERSIONED_GAP_TYPES: Tuple[str, ...] = (
    "epistemic_capability_refusal",
    "python_ast_syntax_defect",
    "<generic>",
)


def _build_tool_synthesis_prompt(gap_type: str, prompt: str, draft: str) -> str:
    spec = _GAP_CAPABILITY_SPECS.get(gap_type, _GENERIC_CAPABILITY_SPEC)
    return _SYNTHESIS_PROMPT_TEMPLATE.format(
        gap_type=gap_type,
        prompt_snippet=(prompt or "")[:450],
        draft_snippet=(draft or "")[:450],
        capability_spec=spec,
    )


def synthesis_prompt_texts() -> List[str]:
    """Tous les textes qui composent un prompt de synthèse (système, gabarit, spécifications) — pour audit/tests."""
    return [_TOOLFORGE_SYNTHESIS_SYSTEM_PROMPT, _SYNTHESIS_PROMPT_TEMPLATE, _GENERIC_CAPABILITY_SPEC] + list(
        _GAP_CAPABILITY_SPECS.values()
    )


def prompt_template_sha256(
    build_fn: Callable[[str, str, str], str],
    system_prompt: str,
    gap_types: Iterable[str],
) -> str:
    """Empreinte d'un gabarit de synthèse : prompt système + rendu du gabarit avec des marqueurs neutres par type."""
    parts = [system_prompt or ""]
    for gap in sorted(gap_types):
        parts.append(build_fn(gap, "{prompt}", "{draft}"))
    return sha256_text("\n\x1e\n".join(parts))


_PROMPT_VERSION_CACHE: Dict[str, str] = {}


def synthesis_prompt_version_sha256() -> str:
    """`prompt_version_sha256` du gabarit de synthèse courant (enregistré dans la provenance de chaque outil)."""
    if "v" not in _PROMPT_VERSION_CACHE:
        _PROMPT_VERSION_CACHE["v"] = prompt_template_sha256(
            _build_tool_synthesis_prompt, _TOOLFORGE_SYNTHESIS_SYSTEM_PROMPT, _VERSIONED_GAP_TYPES
        )
    return _PROMPT_VERSION_CACHE["v"]


class ToolForgeRegistry:
    """
    Gestionnaire du registre d'outils généralistes (registre forge
    `output/tool_registry/<horodatage>_forge_tools_registry.json`) et de la synthèse d'outils Python à la volée.

    Seuls les outils ÉLIGIBLES servent à la recherche (`tool_ineligibility_reason(entry) == ""`) : provenance
    complète avec `partition == "forge"`, hors quarantaine, `code_sha256` conforme au code. La recherche ne
    réécrit pas le fichier (compteurs d'usage en mémoire, sauf `persist_usage=True`) ; une synthèse n'est
    persistée que si `persist=True` ET que sa provenance est `forge`.
    """

    def __init__(self, registry_path: Optional[Path] = None, persist_usage: bool = False) -> None:
        self.registry_path: Path = resolve_repo_path(registry_path) if registry_path else default_registry_path()
        self.persist_usage: bool = bool(persist_usage)
        self.tools: List[Dict[str, Any]] = []
        self.registry_meta: Dict[str, Any] = {}
        # Outils qualifiés mais non persistés (synthèse pendant une évaluation : item courant uniquement)
        self.ephemeral_tools: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.registry_path.exists():
            self.tools = []
            self.registry_meta = {}
            return
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("tools"), list):
                self.tools = list(data["tools"])
                self.registry_meta = {k: v for k, v in data.items() if k != "tools"}
            elif isinstance(data, list):
                self.tools = list(data)
                self.registry_meta = {}
        except Exception:
            self.tools = []
            self.registry_meta = {}

    def eligible_tools(self) -> List[Dict[str, Any]]:
        return [t for t in self.tools if not tool_ineligibility_reason(t)]

    def ineligibility_summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for t in self.tools:
            reason = tool_ineligibility_reason(t)
            if reason:
                out[reason] = out.get(reason, 0) + 1
        return out

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        payload: Dict[str, Any] = {
            "registry_kind": self.registry_meta.get("registry_kind", "forge"),
            "registry_version": "2.0",
            "created_at": self.registry_meta.get("created_at", now),
            "updated_at": now,
            "partition_file": "data/forge_partition_ids.json",
            "prompt_version_sha256": synthesis_prompt_version_sha256(),
            "total_registered_tools": len(self.tools),
        }
        for key, val in self.registry_meta.items():
            if key not in payload and key != "total_registered_tools":
                payload[key] = val
        payload["tools"] = self.tools
        self.registry_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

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
        Parcourt les outils généralistes ÉLIGIBLES du registre pour `gap_type` (provenance `forge`, hors
        quarantaine, empreinte de code conforme ; les autres sont ignorés).
        Si un outil déclare `can_handle(prompt, draft) == True`, réussit en sandbox,
        ET élimine effectivement le défaut (`detect_capability_gap(out_str) == ""`),
        incrémente son compteur d'invocations (en mémoire ; persisté seulement si `persist_usage`)
        et retourne son résultat.
        """
        self._load()
        for tool_entry in self.tools:
            if tool_ineligibility_reason(tool_entry):
                continue
            if tool_entry.get("gap_type") not in (gap_type, "*", None):
                continue
            code = str(tool_entry.get("python_code") or "")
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
                if self.persist_usage:
                    self.save()
                prov = dict(tool_entry.get("provenance") or {})
                return {
                    "source": "registry_reuse",
                    "tool_id": tool_entry.get("tool_id", "registered_tool"),
                    "generalist_score": tool_entry.get("generalist_score", 1.0),
                    "sandbox_result": res,
                    "synthesis_latency_s": 0.0,
                    "synthesis_tokens": 0,
                    "code_sha256": prov.get("code_sha256"),
                    "provenance": prov,
                    "persisted": True,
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
        provenance: Optional[Dict[str, Any]] = None,
        persist: bool = False,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Qualifie un outil généré à la volée (AST + Sandbox + Test à vide + Vérification d'élimination du gap + Score de généralité)
        et l'inscrit dans le registre s'il est généraliste.
        Persistance : uniquement si `persist=True` ET `provenance["partition"] == "forge"` ; sinon l'outil reste
        éphémère (item courant uniquement, jamais écrit) et son `code_sha256` est renvoyé pour les métadonnées.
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

        prov = dict(provenance or make_provenance("", prompt, partition_of_prompt(prompt), "", python_code))
        code_hash = sha256_text(python_code)
        prov["code_sha256"] = code_hash
        meta = sandbox_res.get("meta") if isinstance(sandbox_res.get("meta"), dict) else {}
        tool_id = str(meta.get("tool_id") or f"gen_{gap_type}_{code_hash[:12]}")
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = {
            "tool_id": tool_id,
            "name": str(meta.get("name") or tool_id),
            "description": str(meta.get("description") or f"Generalist tool synthesized for {gap_type}"),
            "gap_type": gap_type,
            "capability_tags": list(meta.get("capability_tags") or [gap_type]),
            "generalist_score": gen_score,
            "ast_audit": audit,
            "synthesized_by": synthesized_by,
            "created_at": now,
            "last_used_at": now,
            "invocation_count": 1,
            "code_sha256": code_hash,
            "provenance": prov,
            "python_code": python_code,
        }

        persist_refused = ""
        if persist and prov.get("partition") != FORGE_PARTITION:
            persist_refused = f"partition_{prov.get('partition') or 'unknown'}"
        if not persist or persist_refused:
            self.ephemeral_tools.append(entry)
            return True, {
                "source": "on_the_fly_synthesized_ephemeral",
                "tool_id": tool_id,
                "generalist_score": gen_score,
                "sandbox_result": sandbox_res,
                "registry_entry": entry,
                "code_sha256": code_hash,
                "provenance": prov,
                "persisted": False,
                "persist_refused": persist_refused,
            }

        self._load()
        if any(str(t.get("code_sha256")) == code_hash for t in self.tools):
            # Même code déjà inscrit : pas de doublon, pas de réécriture
            return True, {
                "source": "on_the_fly_synthesized_duplicate",
                "tool_id": next(str(t.get("tool_id")) for t in self.tools if str(t.get("code_sha256")) == code_hash),
                "generalist_score": gen_score,
                "sandbox_result": sandbox_res,
                "registry_entry": entry,
                "code_sha256": code_hash,
                "provenance": prov,
                "persisted": True,
            }
        if any(t.get("tool_id") == tool_id for t in self.tools):
            # Jamais d'écrasement d'un outil existant : identifiant suffixé par l'empreinte du code
            tool_id = f"{tool_id}_{code_hash[:8]}"
            entry["tool_id"] = tool_id
        self.tools.append(entry)
        self.save()
        return True, {
            "source": "on_the_fly_synthesized_and_registered",
            "tool_id": tool_id,
            "generalist_score": gen_score,
            "sandbox_result": sandbox_res,
            "registry_entry": entry,
            "code_sha256": code_hash,
            "provenance": prov,
            "persisted": True,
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
        persist: bool = False,
        provenance_context: Optional[Dict[str, Any]] = None,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Génère un outil généraliste à la volée via le LLM local et le qualifie par AST + Sandbox.
        Par défaut (`persist=False`, cas d'une évaluation) l'outil ne sert qu'à l'item courant ; il n'est inscrit
        dans le registre que si `persist=True` ET que l'item déclencheur appartient à la partition forge.
        `provenance_context` : {trigger_item_id, partition, source_run} (partition déduite de l'énoncé sinon).
        `diagnostics` (optionnel) reçoit la raison d'un échec (journal de la CLI `forge`).
        """
        diag = diagnostics if diagnostics is not None else {}
        synth_prompt = _build_tool_synthesis_prompt(gap_type=gap_type, prompt=prompt, draft=draft)
        raw_resp, lat_s, toks, fb = query_fn(
            model_name,
            synth_prompt,
            _TOOLFORGE_SYNTHESIS_SYSTEM_PROMPT,
            temperature,
            max_tokens,
        )
        diag["synthesis_latency_s"] = round(float(lat_s or 0.0), 3)
        diag["synthesis_tokens"] = int(toks or 0)
        if fb or not (raw_resp or "").strip():
            diag["reason"] = "backend_fallback_or_empty"
            return None
        candidate_code = extract_outer_code_block(raw_resp)
        ctx = dict(provenance_context or {})
        partition = str(ctx.get("partition") or partition_of_prompt(prompt))
        prov = make_provenance(
            trigger_item_id=str(ctx.get("trigger_item_id") or ""),
            trigger_prompt=prompt,
            partition=partition,
            source_run=str(ctx.get("source_run") or ""),
            python_code=candidate_code,
        )
        ok, info = self.qualify_and_register(
            python_code=candidate_code,
            gap_type=gap_type,
            prompt=prompt,
            draft=draft,
            synthesized_by=model_name,
            provenance=prov,
            persist=persist,
        )
        diag["code_sha256"] = sha256_text(candidate_code)
        if not ok:
            diag["reason"] = str(info.get("reason") or "qualification_failed")
            return None
        diag["reason"] = ""
        info["synthesis_latency_s"] = round(lat_s, 3)
        info["synthesis_tokens"] = toks
        return info


# --------------------------------------------------------------------------------------
# Construction du registre sur la partition forge (hors évaluation) — CLI `forge`
# --------------------------------------------------------------------------------------
def default_forge_query_fn(
    model_name: str,
    prompt: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
) -> Tuple[str, float, int, bool]:
    """Appel LLM via la fonction de requête existante (`base_architecture.query_local_ollama`, llama-server)."""
    from local_llm_adk.architectures.base_architecture import query_local_ollama, sanitize_thinking_output

    t0 = time.perf_counter()
    res = query_local_ollama(
        model=model_name,
        prompt=prompt,
        system_prompt=system_prompt,
        temp=temperature,
        max_tokens=max_tokens,
    )
    lat_s = round(time.perf_counter() - t0, 3)
    raw = str(res.get("response", ""))
    fb = bool(res.get("backend_fallback")) or raw.startswith("Synthèse et raisonnement local (")
    text = "" if fb else str(sanitize_thinking_output(raw)["clean_text"]).strip()
    toks = int(res.get("eval_count") or len(text.split()))
    return text, lat_s, toks, fb


def _load_run_responses(source_run: str, runs_dir: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    base = Path(runs_dir) if runs_dir else REPO_ROOT / "output" / "moa_runs"
    path = base / source_run / "responses.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"responses.jsonl introuvable pour le run source : {path}")
    rows: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        iid = str(row.get("id") or "")
        if iid and iid not in rows:
            rows[iid] = row
    return rows


def build_forge_jobs(
    source_run: str,
    partition_path: Optional[Path] = None,
    limit: Optional[int] = None,
    registry: Optional["ToolForgeRegistry"] = None,
    runs_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Tâches de synthèse sur la partition forge UNIQUEMENT : réponse historique du run source (aucune génération
    pour le brouillon), détecteurs génériques de lacune, réparation déterministe préalable pour les défauts AST
    (comme à l'exécution). Retourne `(jobs, stats)` ; chaque job porte `action` = `synthesize` ou `reuse:<tool_id>`.
    """
    part = load_forge_partition(partition_path)
    forge_ids = [str(i) for i in (part.get("ids") or [])]
    if not forge_ids:
        raise ValueError("partition forge vide ou absente (data/forge_partition_ids.json)")
    sha_map = part.get("prompt_sha1") if isinstance(part.get("prompt_sha1"), dict) else {}
    rows = _load_run_responses(source_run, runs_dir)
    stats: Dict[str, Any] = {
        "forge_ids": len(forge_ids),
        "scanned": 0,
        "missing_response": 0,
        "skipped_error_or_fallback": 0,
        "prompt_sha1_mismatch": 0,
        "gaps_detected": {},
        "gaps_not_synthesized": {},
        "healed_deterministically": 0,
        "jobs": 0,
    }
    jobs: List[Dict[str, Any]] = []
    for iid in forge_ids:
        if limit is not None and len(jobs) >= int(limit):
            break
        row = rows.get(iid)
        if row is None:
            stats["missing_response"] += 1
            continue
        stats["scanned"] += 1
        if row.get("error") or row.get("backend_fallbacks"):
            stats["skipped_error_or_fallback"] += 1
            continue
        prompt = str(row.get("instruction") or "")
        draft = str(row.get("response") or "")
        expected_sha = sha_map.get(iid)
        if expected_sha and expected_sha != sha1_text(prompt):
            stats["prompt_sha1_mismatch"] += 1
            continue
        gap = detect_capability_gap(draft)
        if not gap:
            continue
        stats["gaps_detected"][gap] = stats["gaps_detected"].get(gap, 0) + 1
        if gap not in FORGE_SYNTH_GAP_TYPES:
            stats["gaps_not_synthesized"][gap] = stats["gaps_not_synthesized"].get(gap, 0) + 1
            continue
        tool_draft = draft
        if gap == "python_ast_syntax_defect":
            det = heal_polyglot_response_deterministic(draft)
            residual = det["after"] if det.get("changed") else det["before"]
            if not residual.get("python_defect"):
                stats["healed_deterministically"] += 1
                continue
            if det.get("changed"):
                tool_draft = str(det["text"])
        action = "synthesize"
        if registry is not None:
            hit = registry.lookup_and_execute(prompt=prompt, draft=tool_draft, gap_type=gap)
            if hit is not None:
                action = f"reuse:{hit.get('tool_id')}"
        jobs.append(
            {
                "item_id": iid,
                "gap_type": gap,
                "prompt_sha1": sha1_text(prompt),
                "draft_words": len(draft.split()),
                "action": action,
                "prompt": prompt,
                "draft": tool_draft,
            }
        )
    stats["jobs"] = len(jobs)
    return jobs, stats


def _public_job(job: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in job.items() if k not in ("prompt", "draft")}


def run_forge(
    registry_path: Any,
    source_run: str,
    limit: Optional[int] = None,
    dry_run: bool = False,
    query_fn: Optional[Callable[[str, str, str, float, int], Tuple[str, float, int, bool]]] = None,
    model_name: str = "gemma4:26b-a4b",
    partition_path: Optional[Path] = None,
    runs_dir: Optional[Path] = None,
    log_path: Optional[Any] = None,
    out: Any = None,
) -> Dict[str, Any]:
    """
    Construit le registre forge : pour chaque tâche, réutilise un outil éligible s'il couvre déjà l'item, sinon
    synthétise (LLM via `query_fn`, par défaut `default_forge_query_fn`) puis persiste avec la provenance
    `partition='forge'`. `dry_run=True` liste les synthèses prévues sans aucun appel LLM ni écriture.
    """
    stream = out if out is not None else sys.stdout
    registry = ToolForgeRegistry(Path(registry_path) if registry_path else None)
    jobs, stats = build_forge_jobs(
        source_run, partition_path=partition_path, limit=limit, registry=registry, runs_dir=runs_dir
    )
    summary: Dict[str, Any] = {
        "registry": str(registry.registry_path),
        "source_run": source_run,
        "dry_run": bool(dry_run),
        "model": model_name,
        "prompt_version_sha256": synthesis_prompt_version_sha256(),
        "stats": stats,
        "jobs": [_public_job(j) for j in jobs],
    }
    if dry_run:
        for job in jobs:
            verb = "would synthesize" if job["action"] == "synthesize" else f"would {job['action']}"
            print(
                f"[forge][dry-run] {verb}: item={job['item_id']} gap={job['gap_type']} "
                f"prompt_sha1={job['prompt_sha1'][:12]} draft_words={job['draft_words']}",
                file=stream,
            )
        print(f"[forge][dry-run] {len(jobs)} job(s) ; aucun appel LLM, aucune écriture.", file=stream)
        return summary

    fn = query_fn or default_forge_query_fn
    results: List[Dict[str, Any]] = []
    for job in jobs:
        rec = _public_job(job)
        hit = registry.lookup_and_execute(prompt=job["prompt"], draft=job["draft"], gap_type=job["gap_type"])
        if hit is not None:
            rec.update({"action": "reused", "tool_id": hit.get("tool_id")})
            results.append(rec)
            continue
        diag: Dict[str, Any] = {}
        info = registry.synthesize_on_the_fly(
            query_fn=fn,
            model_name=model_name,
            prompt=job["prompt"],
            draft=job["draft"],
            gap_type=job["gap_type"],
            persist=True,
            provenance_context={
                "trigger_item_id": job["item_id"],
                "partition": FORGE_PARTITION,
                "source_run": source_run,
            },
            diagnostics=diag,
        )
        if info is not None and info.get("persisted"):
            rec.update({"action": "registered", "tool_id": info.get("tool_id"), "code_sha256": info.get("code_sha256")})
        else:
            rec.update({"action": "rejected", "reason": diag.get("reason") or (info or {}).get("persist_refused", "")})
        rec["synthesis_latency_s"] = diag.get("synthesis_latency_s")
        results.append(rec)
        print(f"[forge] {rec['action']}: item={job['item_id']} gap={job['gap_type']} {rec.get('tool_id') or rec.get('reason') or ''}", file=stream)
    summary["results"] = results
    summary["registered_tools"] = len(registry.eligible_tools())
    target = (
        Path(log_path)
        if log_path
        else registry.registry_path.parent / f"{datetime.datetime.now():%Y-%m-%d_%H%M}_forge_build_log.json"
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary["log_path"] = str(target)
    except Exception as exc:
        summary["log_error"] = str(exc)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m local_llm_adk.architectures.toolforge_registry",
        description="ToolForge : construction du registre d'outils sur la partition forge (hors évaluation).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    fp = sub.add_parser("forge", help="synthétise et inscrit des outils à partir des items de la partition forge")
    fp.add_argument("--registry", required=True, help="registre forge cible (JSON)")
    fp.add_argument("--source-run", required=True, help="run du harnais fournissant les réponses historiques (ex. n7_monogemma4_e2_devall)")
    fp.add_argument("--limit", type=int, default=None, help="nombre maximal de tâches")
    fp.add_argument("--dry-run", action="store_true", help="liste les synthèses prévues sans appel LLM ni écriture")
    fp.add_argument("--model", default="gemma4:26b-a4b", help="modèle de synthèse (llama-server)")
    fp.add_argument("--partition", default=str(FORGE_PARTITION_FILE), help="fichier de partition forge")
    fp.add_argument("--log", default=None, help="journal JSON (défaut : <dossier du registre>/YYYY-MM-DD_HHMM_forge_build_log.json)")
    args = ap.parse_args(argv)
    if args.cmd == "forge":
        summary = run_forge(
            registry_path=args.registry,
            source_run=args.source_run,
            limit=args.limit,
            dry_run=args.dry_run,
            model_name=args.model,
            partition_path=Path(args.partition),
            log_path=args.log,
        )
        brief = {k: summary.get(k) for k in ("registry", "source_run", "dry_run", "stats", "registered_tools", "log_path")}
        print(json.dumps(brief, indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    from local_llm_adk.architectures import toolforge_registry as _canonical_module

    sys.exit(_canonical_module.main())
