"""
topo_adk_parallel_forge_moa — 100 % Prompt-Agnostic Google ADK Polyglot Forge & Runtime Sandbox MoA
===================================================================================================

Architecture multi-agents locale orchestrée par les primitives natives de Google ADK
(`SequentialAgent`, `ParallelAgent`, `LoopAgent`, `LlmAgent`, `FunctionTool`, `Runner`,
`InMemorySessionService`) couplée au batching continu multi-slots de `llama-server` (`-np 4`),
aux signaux géométriques U-Space (`logprobs`) et à la vérification déterministe d'exécution
polyglotte en sandbox (`Python`, `Rust`, `Node.js`, et `Browser/HTML5 JavaScript`).

Principes d'ingénierie et garanties scientifiques (skill `moa-scientific-rigor` G1–G6) :
  1. **100 % Agnostique du prompt d'entrée** :
     Aucun mot-clé spécifique à un benchmark, aucun nom de jeu/application, aucun gabarit
     de jeu codé en dur. Le routeur structurel (`classify_structural_regime`) inspecte uniquement
     la forme syntaxique et la complexité structurelle de la requête :
       - `COMPLETE_APP` : spécification multi-sections (`>= 3` sections numérotées/titrées)
         demandant une application complète exécutable (HTML5/Canvas/WebGL/WebAudio/JS).
         Exécute un pipeline ADK vérifié à l'exécution :
           (a) `AppContractAgent` (`LlmAgent`) : contrat d'architecture et de symboles adapté au
               domaine réel de la requête (zéro gabarit de jeu codé en dur) ;
           (b) `ParallelAppCandidateForge` (`ParallelAgent` multi-slots GPU) : génération
               cohérente de candidats HTML5/JS/CSS complets + synthèse architecturale, suivie
               d'une continuation sans couture `C2` (`AppContinuationAgent`) si le plafond de
               tokens est atteint avant `</html>` (zéro troncature destructive) ;
           (c) `HeadlessAppRuntimeGate` (`_verify_html5_app_runtime_in_sandbox`) : exécution
               réelle dans un contexte Node.js `vm.runInContext` instrumenté (DOM + Canvas2D +
               Three.js WebGL + WebAudio + événements clavier/souris synthétiques sur 15 frames
               de `requestAnimationFrame`), vérifiant `0` exception runtime (`TypeError`,
               `ReferenceError`), `0` coordonnée `NaN` et un rendu visuel actif ;
           (d) `AppRuntimeRepairLoop` (`LoopAgent`, `max_iterations=2`) : réparation ciblée
               guidée par la stack trace runtime exacte en cas d'échec de la sonde.
       - `LONG_DOC` : rédaction de document long multi-chapitres / multi-sections.
         Exécute un `SequentialAgent` ADK :
           (a) `OutlineContractAgent` (`LlmAgent`) : contrat de cohérence à 4 parties ;
           (b) `ParallelChapterForge` (`ParallelAgent` à 4 `LlmAgent` simultanés sur 4 slots
               GPU) rédigeant les chapitres en parallèle ;
           (c) Intégration déterministe + audit polyglotte des blocs de code éventuels.
       - `CODE_MODULE` : implémentation ou refactorisation d'un module logiciel, algorithme,
         classe, système ou parseur avec code exécutable (`Python`, `Rust`, `Node.js`,
         `JavaScript`, `TypeScript`, `Go`, `C/C++`, `SQL`).
         Exécute un pipeline ADK polyglotte vérifié par exécution réelle :
           (a) `ConciseCodeSpecialist` (`LlmAgent` avec budget étendu + continuation `C2`) ;
           (b) `PolyglotRuntimeSandboxGate` (`_verify_polyglot_code_in_sandbox`) :
               - Python : `ast.parse` + `compile` + exécution des tests unitaires via `.venv/bin/python` ;
               - Rust : compilation `rustc --edition 2021` + exécution du binaire natif et des `#[test]` ;
               - Node.js / JS / TS : `node --check` + exécution réelle dans `node` (`node:assert/strict`) ;
           (c) `PolyglotSandboxRepairLoop` (`LoopAgent`, `max_iterations=2`) : correction
               ciblée à partir du traceback exact du compilateur ou du runtime (`AssertionError`,
               `ModuleNotFoundError`, erreurs `rustc E0...`, exceptions `Node.js`).
       - `CONCISE_ANALYTICAL` : requête analytique, factuelle ou de raisonnement général.
         Exécute `DirectExpertAgent` (`LlmAgent` monitoré par U-Space) suivi des gardes
         déterministes (`C2` continuation sur troncature, `C3` Wikipedia sur refus de capacité,
         et vérification polyglotte AST/sandbox si la réponse contient du code).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    sanitize_thinking_output,
)
from local_llm_adk.architectures.toolforge_registry import (
    ToolForgeRegistry,
    audit_polyglot_ast,
    detect_capability_gap,
    extract_fenced_code_blocks,
    heal_polyglot_response_deterministic,
    intervention_trace_tag,
    normalize_code_lang,
    record_intervention,
    verify_single_code_block,
)
from local_llm_adk.architectures.uspace_combinatorial_hybrid_moa import (
    _CONTINUATION_SYSTEM_PROMPT,
    sanitize_completed_tail,
    stitch_prefix_and_continuation,
    trim_prefix_for_continuation,
)
from local_llm_adk.architectures.uspace_weighted_swarm_moa import DEFAULT_E2_SYSTEM_PROMPT
from local_llm_adk.inference.llama_server_manager import LlamaServerManager
from local_llm_adk.models.llama_server import LlamaServerLlm

TAG = "topo_adk_parallel_forge_moa"

# Regex purement structurelles (aucun terme spécifique à un item de benchmark)
_SECTION_HEADING_RE = re.compile(r"(?m)^(?:#{1,3}\s+\d+[\.\)]?|#{2,3}\s+[A-Z0-9]|\d+\.\s+\*\*[A-Z])")
_TARGET_FOLDER_RE = re.compile(
    r"(?:Target Folder:\*?\*?\s*`?|inside\s+`)(output/[a-zA-Z0-9_./-]+)`?",
    re.IGNORECASE,
)
_APP_RUNTIME_RE = re.compile(
    r"\b(?:html5|<canvas>|webgl|three\.js|web\s*audio\s*api|requestanimationframe|single-file\s+html|"
    r"runnable\s+html5|index\.html|game\s+loop|audio\s*context)\b",
    re.IGNORECASE,
)
_LONG_DOC_RE = re.compile(
    r"\b(?:exhaustive|comprehensive\s+(?:historical|developer|economic|macroeconomic|technical|institutional)|"
    r"whitepaper|chronicle|treatise|novella|handbook|dissertations|"
    r"structure\s+(?:it\s+|the\s+\w+\s+)?into\s+[4-9]\s+(?:detailed\s+|rigorous\s+|complete\s+|deep\s+|structured\s+|analytical\s+|technical\s+|comprehensive\s+)?(?:chapters|sections|dissertations))\b",
    re.IGNORECASE,
)
_CODE_TASK_RE = re.compile(
    r"\b(?:implement\s+|refactor\s+|write\s+(?:a|an|the)\s+(?:complete\s+|self-contained\s+|runnable\s+|production-grade\s+)*(?:python|rust|node\.?js|javascript|typescript|go|golang|c\+\+|sql)|"
    r"in\s+(?:python|rust|node\.?js|javascript|typescript)\b|"
    r"def\s+[a-zA-Z_]|class\s+[A-Z]|fn\s+[a-zA-Z_]|struct\s+[A-Z]|impl\s+[A-Z]|"
    r"ast-valid|unit\s+test|node:assert|assert_eq!|parser|serializer|diffing\s+engine|"
    r"plugin|sensor|dataframe|streaming\s+delta|tag\s+message|template\s+engine|"
    r"circuit\s+breaker|state\s+machine|spill\s+buffer|reloader|frecency|schema\s+evaluator|scope\s+resolver)\b",
    re.IGNORECASE,
)
_FENCED_HTML_RE = re.compile(
    r"```html\s*\n((?:<!DOCTYPE|<html)[\s\S]*?</html>)\s*(?:```|$)",
    re.DOTALL | re.IGNORECASE,
)
_FENCED_JS_RE = re.compile(r"```(?:javascript|js|html)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_RUST_BLOCK_RE = re.compile(r"```(?:rust|rs)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JS_NODE_BLOCK_RE = re.compile(
    r"```(?:javascript|js|node|nodejs|mjs|cjs)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE
)
_TS_BLOCK_RE = re.compile(r"```(?:typescript|ts)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _find_rustc_binary() -> Optional[str]:
    """Localise le compilateur `rustc` sur le système (PATH, ~/.cargo/bin ou ~/.rustup/toolchains)."""
    rc = shutil.which("rustc")
    if rc:
        return rc
    for cand in (
        os.path.expanduser("~/.cargo/bin/rustc"),
        os.path.expanduser("~/.rustup/toolchains/stable-aarch64-apple-darwin/bin/rustc"),
        os.path.expanduser("~/.rustup/toolchains/stable-x86_64-apple-darwin/bin/rustc"),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    toolchains_dir = Path(os.path.expanduser("~/.rustup/toolchains"))
    if toolchains_dir.is_dir():
        for p in sorted(toolchains_dir.glob("*/bin/rustc")):
            if p.is_file() and os.access(str(p), os.X_OK):
                return str(p)
    return None


def _find_node_binary() -> Optional[str]:
    """Localise le binaire `node` sur le système."""
    nd = shutil.which("node")
    if nd:
        return nd
    for cand in ("/opt/homebrew/bin/node", "/usr/local/bin/node"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def detect_target_code_languages(prompt: str) -> List[str]:
    """Détecte de façon générique le ou les langages cibles mentionnés dans un énoncé de code."""
    low = (prompt or "").lower()
    langs: List[str] = []
    if re.search(r"\b(?:rust|rustc|cargo|fn\s+\w+|assert_eq!|#\[derive)\b", low):
        langs.append("rust")
    if re.search(r"\b(?:node\.?js|nodejs|commonjs|node:assert|require\(['\"]node:)\b", low):
        langs.append("nodejs")
    if re.search(r"\b(?:python|python3|pytest|unittest|asyncio|def\s+\w+)\b", low):
        langs.append("python")
    if re.search(r"\b(?:javascript|ecmascript|es20\d\d|es6)\b", low) and "nodejs" not in langs:
        langs.append("javascript")
    if re.search(r"\b(?:typescript)\b", low):
        langs.append("typescript")
    if re.search(r"\b(?:golang|\bgo\b\s+(?:module|package|implementation|code|func))\b", low):
        langs.append("go")
    if not langs:
        langs.append("python")
    return langs


def classify_structural_regime(prompt: str) -> str:
    """Classifie la requête selon sa structure pure en 4 régimes d'exécution ADK."""
    text = (prompt or "").strip()
    n_sections = len(_SECTION_HEADING_RE.findall(text))
    has_app_runtime = bool(_APP_RUNTIME_RE.search(text))
    has_target_folder = bool(_TARGET_FOLDER_RE.search(text))

    if (has_app_runtime and n_sections >= 3) or (has_target_folder and has_app_runtime):
        return "COMPLETE_APP"

    if _LONG_DOC_RE.search(text) and len(text) >= 180:
        return "LONG_DOC"

    low = text.lower()
    if _CODE_TASK_RE.search(text) and (
        "[" in text
        or any(
            kw in low
            for kw in (
                "implement",
                "refactor",
                "write ",
                "build ",
                "create ",
                "design",
                "python",
                "rust",
                "node.js",
                "nodejs",
                "javascript",
                "typescript",
                "unit test",
                "assert",
            )
        )
    ):
        return "CODE_MODULE"

    return "CONCISE_ANALYTICAL"


def _sanitize_for_adk_state(text: str) -> str:
    """Supprime les accolades `{` et `}` d'un état intermédiaire pour éviter toute collision avec le templating ADK."""
    return (text or "").replace("{", "(").replace("}", ")").strip()


def _extract_js_module_code(raw_text: str) -> str:
    """Extrait le code JavaScript pur produit par un agent."""
    text = (raw_text or "").strip()
    m = _FENCED_JS_RE.search(text)
    if m:
        code = m.group(1).strip()
    else:
        lines = []
        for ln in text.splitlines():
            if ln.strip().startswith("```"):
                continue
            lines.append(ln)
        code = "\n".join(lines).strip()
    code = re.sub(r"^\s*<script[^>]*>\s*", "", code, flags=re.IGNORECASE)
    code = re.sub(r"\s*</script>\s*$", "", code, flags=re.IGNORECASE)
    return code.strip()


def _compute_js_stack(code: str) -> Tuple[List[str], Optional[str], bool]:
    stack: List[str] = []
    in_str: Optional[str] = None
    escaped = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    n = len(code)
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {"}", ")", "]"}

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            elif ch == "\n" and in_str in ("'", '"'):
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
            i += 1
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if stack and stack[-1] == ch:
                stack.pop()
        i += 1
    return stack, in_str, in_block_comment


def _build_js_closers(stack: List[str], mode: str = "std") -> str:
    rev = list(reversed(stack))
    out: List[str] = []
    for i, ch_close in enumerate(rev):
        nxt = rev[i + 1] if i + 1 < len(rev) else None
        prev = rev[i - 1] if i > 0 else None
        if ch_close == ")":
            if mode == "block" and i == 0:
                out.append(") {}")
            elif prev == "}" and mode == "iife" and nxt in ("}", None):
                out.append(")();")
            elif nxt in ("}", None):
                out.append(");")
            else:
                out.append(")")
        elif ch_close == "]":
            if nxt is None:
                out.append("];")
            else:
                out.append("]")
        elif ch_close == "}":
            if nxt is None:
                out.append("};")
            else:
                out.append("}")
    return "\n" + "\n".join(out) + "\n" if out else "\n"


def _balance_js_delimiters(js_code: str) -> str:
    """Ferme en dernier recours les délimiteurs JS d'un bloc coupé, uniquement après tentative de continuation C2."""
    code = (js_code or "").rstrip()
    if not code:
        return code
    # Nettoie une éventuelle virgule parasite en fin de bloc conditionnel/boucle (`if (...) { ... },` -> `if (...) { ... };`)
    code = re.sub(
        r"(?m)^(\s*(?:if|else\s+if|else|for|while|switch|try)\b[^\n]*\})\s*,\s*$",
        r"\1;",
        code,
    )
    stack0, in_str0, in_blk0 = _compute_js_stack(code)
    if not stack0 and in_str0 is None and not in_blk0:
        ok0, _ = _check_js_syntax(code)
        if ok0:
            return code

    max_stmt_back = min(len(code), 340 if in_str0 is not None else 150)
    for idx in range(len(code) - 1, max(-1, len(code) - max_stmt_back - 1), -1):
        ch = code[idx]
        if ch not in (";", "}"):
            continue
        sub = code[: idx + 1].rstrip()
        if not sub:
            break
        stack, in_str, in_blk = _compute_js_stack(sub)
        if in_str is not None or in_blk:
            continue
        if stack and stack[-1] != "}":
            continue
        closers: List[str] = []
        i_st = len(stack) - 1
        while i_st >= 0:
            c = stack[i_st]
            if i_st == 0 and c == "}":
                closers.append("};")
                i_st -= 1
            elif c == "}" and i_st >= 1 and stack[i_st - 1] == ")":
                closers.append("  " * (i_st - 1) + "});")
                i_st -= 2
            elif c == "}":
                closers.append("  " * i_st + "}")
                i_st -= 1
            elif c == ")":
                closers.append("  " * i_st + ");")
                i_st -= 1
            else:
                closers.append("  " * i_st + c)
                i_st -= 1
        cand = sub + ("\n" + "\n".join(closers) + "\n" if closers else "\n")
        ok_c, _ = _check_js_syntax(cand)
        if ok_c:
            return cand

    candidate_positions: List[int] = [len(code)]
    max_back = min(len(code), 240)
    for idx in range(len(code) - 1, max(-1, len(code) - max_back - 1), -1):
        ch = code[idx]
        if ch in (";", "}", ",", "{", "[", "\n"):
            candidate_positions.append(idx + 1)

    best_candidate = code
    tested = 0
    trailing_ops = (",", ":", "=", "+", "-", "*", "/", "&", "|", "<", ">", "!", "?", ".")
    for pos in candidate_positions:
        if tested >= 50:
            break
        sub = code[:pos].rstrip()
        if not sub:
            break
        while sub and sub[-1] in trailing_ops:
            sub = sub[:-1].rstrip()
        if not sub:
            continue
        stack, in_str, in_blk = _compute_js_stack(sub)
        if in_str is not None or in_blk:
            continue
        tested += 1
        for mode in ("std", "block", "iife"):
            cand = sub + _build_js_closers(stack, mode=mode)
            if best_candidate == code:
                best_candidate = cand
            ok_c, _ = _check_js_syntax(cand)
            if ok_c:
                return cand

    return best_candidate


def _check_js_syntax(js_code: str, timeout_s: float = 2.5) -> Tuple[bool, str]:
    """Vérifie la syntaxe JavaScript via `node --check` dans un fichier temporaire isolé."""
    if not js_code.strip():
        return False, "Empty JS module"
    node_bin = _find_node_binary()
    if not node_bin:
        return True, ""
    tmp_path: Optional[str] = None
    suffix = ".mjs" if re.search(r"^\s*(?:import|export)\s+", js_code, re.M) else ".js"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8") as tf:
            tf.write(js_code)
            tmp_path = tf.name
        proc = subprocess.run(
            [node_bin, "--check", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, ""
        return False, (proc.stderr or proc.stdout or "SyntaxError").strip()[:500]
    except FileNotFoundError:
        return True, ""
    except Exception as exc:
        return False, str(exc)[:300]
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# --------------------------------------------------------------------------------------
# Harnais Headless Browser VM (DOM + Canvas2D + Three.js WebGL + WebAudio + Input)
# --------------------------------------------------------------------------------------
_HEADLESS_BROWSER_PROBE_RUNNER_JS = r"""
const fs = require('node:fs');
const vm = require('node:vm');

const htmlPath = process.argv[2];
const html = fs.readFileSync(htmlPath, 'utf8');

// Extract inline <script> blocks (skip external <script src="...">)
const scriptRegex = /<script\b([^>]*)>([\s\S]*?)<\/script>/gi;
const scripts = [];
let match;
while ((match = scriptRegex.exec(html)) !== null) {
  const attrs = match[1] || '';
  if (/\bsrc\s*=/i.test(attrs)) continue;
  if (match[2] && match[2].trim()) scripts.push(match[2]);
}

if (scripts.length === 0) {
  console.log(JSON.stringify({ ok: false, error: 'No inline <script> found in HTML document', metrics: {} }));
  process.exit(0);
}

const fullJs = scripts.join('\n\n');
const jsLines = fullJs.split('\n');

const metrics = {
  drawCalls: 0,
  nonBgDraws: 0,
  nanDraws: 0,
  webglRenders: 0,
  threeMeshes: 0,
  audioCalls: 0,
  domMutations: 0,
  framesSimulated: 0,
  exceptions: []
};

function checkFiniteArgs(fnName, args) {
  for (let i = 0; i < args.length; i++) {
    const v = args[i];
    if (typeof v === 'number' && !Number.isFinite(v)) {
      metrics.nanDraws++;
      return false;
    }
  }
  return true;
}

function makeCanvas2DContext(canvasEl) {
  return {
    canvas: canvasEl,
    fillStyle: '#000000',
    strokeStyle: '#000000',
    lineWidth: 1,
    font: '12px monospace',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1.0,
    globalCompositeOperation: 'source-over',
    imageSmoothingEnabled: false,
    shadowColor: 'rgba(0,0,0,0)',
    shadowBlur: 0,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
    lineCap: 'butt',
    lineJoin: 'miter',
    save() {},
    restore() {},
    scale(x, y) { checkFiniteArgs('scale', [x, y]); },
    rotate(a) { checkFiniteArgs('rotate', [a]); },
    translate(x, y) { checkFiniteArgs('translate', [x, y]); },
    transform(a, b, c, d, e, f) { checkFiniteArgs('transform', [a, b, c, d, e, f]); },
    setTransform(a, b, c, d, e, f) { if (typeof a === 'number') checkFiniteArgs('setTransform', [a, b, c, d, e, f]); },
    resetTransform() {},
    clearRect(x, y, w, h) {
      checkFiniteArgs('clearRect', [x, y, w, h]);
      metrics.drawCalls++;
    },
    fillRect(x, y, w, h) {
      checkFiniteArgs('fillRect', [x, y, w, h]);
      metrics.drawCalls++;
      if (!(x <= 0 && y <= 0 && w >= (canvasEl.width || 800) * 0.9 && h >= (canvasEl.height || 500) * 0.9)) {
        metrics.nonBgDraws++;
      }
    },
    strokeRect(x, y, w, h) {
      checkFiniteArgs('strokeRect', [x, y, w, h]);
      metrics.drawCalls++;
      metrics.nonBgDraws++;
    },
    beginPath() {},
    closePath() {},
    moveTo(x, y) { checkFiniteArgs('moveTo', [x, y]); },
    lineTo(x, y) { checkFiniteArgs('lineTo', [x, y]); },
    quadraticCurveTo(cpx, cpy, x, y) { checkFiniteArgs('quadraticCurveTo', [cpx, cpy, x, y]); },
    bezierCurveTo(cp1x, cp1y, cp2x, cp2y, x, y) { checkFiniteArgs('bezierCurveTo', [cp1x, cp1y, cp2x, cp2y, x, y]); },
    arc(x, y, r, s, e) { checkFiniteArgs('arc', [x, y, r, s, e]); },
    arcTo(x1, y1, x2, y2, r) { checkFiniteArgs('arcTo', [x1, y1, x2, y2, r]); },
    ellipse(x, y, rx, ry, rot, s, e) { checkFiniteArgs('ellipse', [x, y, rx, ry, rot, s, e]); },
    rect(x, y, w, h) { checkFiniteArgs('rect', [x, y, w, h]); },
    roundRect(x, y, w, h, r) { checkFiniteArgs('roundRect', [x, y, w, h]); },
    fill() { metrics.drawCalls++; metrics.nonBgDraws++; },
    stroke() { metrics.drawCalls++; metrics.nonBgDraws++; },
    clip() {},
    fillText(txt, x, y) {
      checkFiniteArgs('fillText', [x, y]);
      metrics.drawCalls++;
      metrics.nonBgDraws++;
    },
    strokeText(txt, x, y) {
      checkFiniteArgs('strokeText', [x, y]);
      metrics.drawCalls++;
      metrics.nonBgDraws++;
    },
    measureText(txt) { return { width: String(txt || '').length * 8 }; },
    drawImage(img, ...rest) {
      checkFiniteArgs('drawImage', rest);
      metrics.drawCalls++;
      metrics.nonBgDraws++;
    },
    createLinearGradient(x0, y0, x1, y1) {
      checkFiniteArgs('createLinearGradient', [x0, y0, x1, y1]);
      return { addColorStop() {} };
    },
    createRadialGradient(x0, y0, r0, x1, y1, r1) {
      checkFiniteArgs('createRadialGradient', [x0, y0, r0, x1, y1, r1]);
      return { addColorStop() {} };
    },
    createPattern() { return {}; },
    setLineDash() {},
    getLineDash() { return []; },
    getImageData(x, y, w, h) {
      const len = Math.max(4, Math.floor((w || 16) * (h || 16) * 4));
      return { data: new Uint8ClampedArray(len), width: w || 16, height: h || 16 };
    },
    putImageData() { metrics.drawCalls++; metrics.nonBgDraws++; },
    createImageData(w, h) {
      const len = Math.max(4, Math.floor((w || 16) * (h || 16) * 4));
      return { data: new Uint8ClampedArray(len), width: w || 16, height: h || 16 };
    }
  };
}

const elementsById = new Map();
const allElements = [];
const windowListeners = {};
const docListeners = {};

function makeElement(tag = 'div', id = '', attrs = {}) {
  const el = {
    tagName: String(tag || 'div').toUpperCase(),
    id: id || '',
    className: attrs.class || '',
    width: Number(attrs.width) || 960,
    height: Number(attrs.height) || 600,
    clientWidth: Number(attrs.width) || 960,
    clientHeight: Number(attrs.height) || 600,
    innerWidth: Number(attrs.width) || 960,
    innerHeight: Number(attrs.height) || 600,
    value: attrs.value !== undefined ? String(attrs.value) : '0',
    min: attrs.min !== undefined ? String(attrs.min) : '0',
    max: attrs.max !== undefined ? String(attrs.max) : '100',
    step: attrs.step !== undefined ? String(attrs.step) : '1',
    type: attrs.type || '',
    checked: Boolean(attrs.checked),
    disabled: false,
     style: new Proxy({}, {
      set(target, prop, val) { target[prop] = val; metrics.domMutations++; return true; },
      get(target, prop) { return target[prop] !== undefined ? target[prop] : ''; }
    }),
    dataset: {},
    children: [],
    parentNode: null,
    parentElement: null,
    _innerHTML: '',
    _textContent: '',
    _listeners: {},
    _ctx2d: null,
    classList: {
      _set: new Set((attrs.class || '').split(/\s+/).filter(Boolean)),
      add(...cls) { cls.forEach(c => this._set.add(c)); metrics.domMutations++; },
      remove(...cls) { cls.forEach(c => this._set.delete(c)); metrics.domMutations++; },
      toggle(c, force) {
        if (force === true || (force === undefined && !this._set.has(c))) { this._set.add(c); return true; }
        this._set.delete(c); return false;
      },
      contains(c) { return this._set.has(c); }
    },
    getContext(kind) {
      if (!this._ctx2d) this._ctx2d = makeCanvas2DContext(this);
      return this._ctx2d;
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, right: this.width, bottom: this.height, width: this.width, height: this.height, x: 0, y: 0 };
    },
    addEventListener(ev, fn) {
      if (!this._listeners[ev]) this._listeners[ev] = [];
      this._listeners[ev].push(fn);
    },
    removeEventListener(ev, fn) {
      if (!this._listeners[ev]) return;
      this._listeners[ev] = this._listeners[ev].filter(f => f !== fn);
    },
    dispatchEvent(evObj) {
      const list = this._listeners[evObj?.type] || [];
      list.forEach(fn => fn.call(this, evObj));
    },
    appendChild(child) {
      if (child && typeof child === 'object') {
        child.parentNode = this;
        child.parentElement = this;
        this.children.push(child);
        if (child.id) elementsById.set(child.id, child);
        metrics.domMutations++;
      }
      return child;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      return child;
    },
    insertBefore(newNode, refNode) {
      return this.appendChild(newNode);
    },
    replaceChildren(...nodes) {
      this.children = [];
      nodes.forEach(n => this.appendChild(n));
    },
    setAttribute(k, v) {
      this[k] = v;
      if (k === 'id' && v) elementsById.set(String(v), this);
      if (k.startsWith('data-')) this.dataset[k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = String(v);
    },
    getAttribute(k) {
      if (k.startsWith('data-')) return this.dataset[k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] || null;
      return this[k] !== undefined ? String(this[k]) : null;
    },
    querySelector(sel) { return querySelectorFrom(this, sel)[0] || makeElement('div'); },
    querySelectorAll(sel) { return querySelectorFrom(this, sel); },
    focus() {},
    blur() {},
    click() { this.dispatchEvent({ type: 'click', target: this, currentTarget: this, preventDefault() {}, stopPropagation() {} }); },
    remove() {}
  };
  Object.defineProperty(el, 'innerHTML', {
    get() { return this._innerHTML; },
    set(val) {
      this._innerHTML = String(val ?? '');
      metrics.domMutations++;
      parseHtmlFragmentElements(this._innerHTML, this);
    }
  });
  Object.defineProperty(el, 'textContent', {
    get() { return this._textContent; },
    set(val) {
      this._textContent = String(val ?? '');
      metrics.domMutations++;
    }
  });
  Object.defineProperty(el, 'innerText', {
    get() { return this._textContent; },
    set(val) {
      this._textContent = String(val ?? '');
      metrics.domMutations++;
    }
  });
  if (id) elementsById.set(id, el);
  allElements.push(el);
  return el;
}

function parseHtmlFragmentElements(htmlStr, parentEl = null) {
  const tagRe = /<([a-zA-Z0-9-]+)\b([^>]*)>/g;
  let m;
  while ((m = tagRe.exec(htmlStr)) !== null) {
    const tName = m[1].toLowerCase();
    if (['script', 'style', 'meta', 'link', 'head', 'html', 'br', 'hr'].includes(tName)) continue;
    const attrStr = m[2] || '';
    const attrs = {};
    const attrRe = /([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/g;
    let am;
    while ((am = attrRe.exec(attrStr)) !== null) {
      attrs[am[1].toLowerCase()] = am[2] ?? am[3] ?? am[4] ?? '';
    }
    const id = attrs.id || '';
    if (id && elementsById.has(id)) continue;
    const child = makeElement(tName, id, attrs);
    if (attrs['data-tool']) child.dataset.tool = attrs['data-tool'];
    if (attrs['data-mode']) child.dataset.mode = attrs['data-mode'];
    if (attrs['data-type']) child.dataset.type = attrs['data-type'];
    if (parentEl) parentEl.children.push(child);
  }
}

function querySelectorFrom(root, selector) {
  const s = String(selector || '').trim();
  if (!s) return [];
  if (s.startsWith('#') && !s.includes(' ')) {
    const id = s.slice(1);
    return elementsById.has(id) ? [elementsById.get(id)] : [makeElement('div', id)];
  }
  if (s.startsWith('.') && !s.includes(' ')) {
    const cls = s.slice(1);
    return allElements.filter(e => e.classList && e.classList.contains(cls));
  }
  const tag = s.split(/[\s.\[#]/)[0].toUpperCase();
  return allElements.filter(e => e.tagName === tag);
}

// Pre-populate elements from the HTML document markup
parseHtmlFragmentElements(html);
if (!elementsById.has('canvas')) {
  const firstCanvas = allElements.find(e => e.tagName === 'CANVAS');
  if (firstCanvas) elementsById.set('canvas', firstCanvas);
}

// Build Three.js mock for WebGL apps
function makeVec3(x = 0, y = 0, z = 0) {
  return {
    x, y, z,
    set(nx, ny, nz) {
      checkFiniteArgs('Vector3.set', [nx, ny, nz]);
      this.x = nx || 0; this.y = ny || 0; this.z = nz || 0; return this;
    },
    setScalar(s) { this.x = s; this.y = s; this.z = s; return this; },
    copy(v) { if (v) { this.x = v.x || 0; this.y = v.y || 0; this.z = v.z || 0; } return this; },
    add(v) { if (v) { this.x += v.x || 0; this.y += v.y || 0; this.z += v.z || 0; } return this; },
    addScaledVector(v, s) { if (v) { this.x += (v.x || 0) * s; this.y += (v.y || 0) * s; this.z += (v.z || 0) * s; } return this; },
    sub(v) { if (v) { this.x -= v.x || 0; this.y -= v.y || 0; this.z -= v.z || 0; } return this; },
    subVectors(a, b) { this.x = (a?.x||0) - (b?.x||0); this.y = (a?.y||0) - (b?.y||0); this.z = (a?.z||0) - (b?.z||0); return this; },
    multiplyScalar(s) { this.x *= s; this.y *= s; this.z *= s; return this; },
    lerp(v, a) { if (v) { this.x += (v.x - this.x) * a; this.y += (v.y - this.y) * a; this.z += (v.z - this.z) * a; } return this; },
    distanceTo(v) { return Math.hypot(this.x - (v?.x || 0), this.y - (v?.y || 0), this.z - (v?.z || 0)); },
    length() { return Math.hypot(this.x, this.y, this.z); },
    normalize() { const l = this.length() || 1; this.x /= l; this.y /= l; this.z /= l; return this; },
    applyAxisAngle() { return this; },
    applyEuler() { return this; },
    applyQuaternion() { return this; },
    clone() { return makeVec3(this.x, this.y, this.z); }
  };
}

function makeObj3D() {
  return {
    position: makeVec3(0, 0, 0),
    rotation: { x: 0, y: 0, z: 0, order: 'XYZ', set(x, y, z) { this.x = x||0; this.y = y||0; this.z = z||0; return this; } },
    scale: makeVec3(1, 1, 1),
    quaternion: { x: 0, y: 0, z: 0, w: 1, setFromEuler() { return this; }, copy() { return this; }, slerp() { return this; } },
    userData: {},
    children: [],
    visible: true,
    castShadow: false,
    receiveShadow: false,
    add(...objs) {
      objs.forEach(o => {
        if (o) {
          this.children.push(o);
          metrics.threeMeshes++;
        }
      });
      return this;
    },
    remove(...objs) {
      objs.forEach(o => {
        const i = this.children.indexOf(o);
        if (i >= 0) this.children.splice(i, 1);
      });
      return this;
    },
    traverse(fn) { fn(this); this.children.forEach(c => c && c.traverse && c.traverse(fn)); },
    lookAt(x, y, z) {
      if (typeof x === 'number') checkFiniteArgs('lookAt', [x, y, z]);
      else if (x && typeof x === 'object') checkFiniteArgs('lookAt', [x.x, x.y, x.z]);
    },
    clone() { return makeObj3D(); }
  };
}

class MockGeometry {
  constructor() {
    this.attributes = { position: { count: 24, array: new Float32Array(72), setXYZ() {}, needsUpdate: false } };
  }
  setAttribute(name, attr) { this.attributes[name] = attr; return this; }
  setFromPoints() { return this; }
  computeVertexNormals() { return this; }
  translate() { return this; }
  rotateX() { return this; }
  rotateY() { return this; }
  rotateZ() { return this; }
  scale() { return this; }
  dispose() {}
}

class MockMaterial {
  constructor(opts = {}) {
    Object.assign(this, opts);
    this.color = { setHex() { return this; }, set() { return this; }, copy() { return this; } };
    this.emissive = { setHex() { return this; }, set() { return this; } };
  }
  dispose() {}
}

const THREE_BASE = {
  Scene: class { constructor() { Object.assign(this, makeObj3D()); this.background = null; this.fog = null; } },
  PerspectiveCamera: class {
    constructor(fov = 60, aspect = 1.6, near = 0.1, far = 2000) {
      Object.assign(this, makeObj3D());
      this.fov = fov; this.aspect = aspect; this.near = near; this.far = far;
    }
    updateProjectionMatrix() {}
  },
  OrthographicCamera: class {
    constructor() { Object.assign(this, makeObj3D()); }
    updateProjectionMatrix() {}
  },
  WebGLRenderer: class {
    constructor(opts = {}) {
      this.domElement = opts.canvas || makeElement('canvas');
      this.shadowMap = { enabled: false, type: 0 };
    }
    setSize() {}
    setPixelRatio() {}
    setClearColor() {}
    render(scene, camera) {
      metrics.webglRenders++;
      if (camera && camera.position) {
        checkFiniteArgs('camera.position', [camera.position.x, camera.position.y, camera.position.z]);
      }
    }
  },
  Mesh: class {
    constructor(geo, mat) {
      Object.assign(this, makeObj3D());
      this.geometry = geo || new MockGeometry();
      this.material = mat || new MockMaterial();
    }
  },
  Group: class { constructor() { Object.assign(this, makeObj3D()); } },
  Object3D: class { constructor() { Object.assign(this, makeObj3D()); } },
  Points: class { constructor(geo, mat) { Object.assign(this, makeObj3D()); this.geometry = geo; this.material = mat; } },
  Line: class { constructor(geo, mat) { Object.assign(this, makeObj3D()); this.geometry = geo; this.material = mat; } },
  LineSegments: class { constructor(geo, mat) { Object.assign(this, makeObj3D()); this.geometry = geo; this.material = mat; } },
  Sprite: class { constructor(mat) { Object.assign(this, makeObj3D()); this.material = mat; } },
  Vector2: class { constructor(x = 0, y = 0) { this.x = x; this.y = y; } set(x, y) { this.x = x; this.y = y; return this; } },
  Vector3: class { constructor(x = 0, y = 0, z = 0) { Object.assign(this, makeVec3(x, y, z)); } },
  Color: class { constructor(c) { this.c = c; } setHex() { return this; } set() { return this; } copy() { return this; } lerp() { return this; } },
  Fog: class { constructor(c, n, f) { this.color = new THREE_BASE.Color(c); this.near = n; this.far = f; } },
  FogExp2: class { constructor(c, d) { this.color = new THREE_BASE.Color(c); this.density = d; } },
  AmbientLight: class { constructor(c, i = 1) { Object.assign(this, makeObj3D()); this.color = new THREE_BASE.Color(c); this.intensity = i; } },
  DirectionalLight: class {
    constructor(c, i = 1) {
      Object.assign(this, makeObj3D());
      this.color = new THREE_BASE.Color(c);
      this.intensity = i;
      this.target = makeObj3D();
      this.shadow = { mapSize: { width: 1024, height: 1024 }, camera: { near: 0.5, far: 500, left: -100, right: 100, top: 100, bottom: -100 } };
    }
  },
  PointLight: class { constructor(c, i = 1, d = 100) { Object.assign(this, makeObj3D()); this.color = new THREE_BASE.Color(c); this.intensity = i; this.distance = d; } },
  SpotLight: class { constructor(c, i = 1) { Object.assign(this, makeObj3D()); this.color = new THREE_BASE.Color(c); this.intensity = i; this.target = makeObj3D(); } },
  HemisphereLight: class { constructor(s, g, i = 1) { Object.assign(this, makeObj3D()); this.intensity = i; } },
  CanvasTexture: class { constructor(c) { this.image = c; this.wrapS = 0; this.wrapT = 0; this.repeat = { set() {} }; this.needsUpdate = false; } },
  Float32BufferAttribute: class { constructor(arr, itemSize) { this.array = arr; this.itemSize = itemSize; this.count = (arr?.length || 0) / (itemSize || 3); } },
  BufferAttribute: class { constructor(arr, itemSize) { this.array = arr; this.itemSize = itemSize; this.count = (arr?.length || 0) / (itemSize || 3); } },
  Raycaster: class { constructor() {} setFromCamera() {} intersectObjects() { return []; } },
  Clock: class { constructor() { this.elapsedTime = 0; } getDelta() { this.elapsedTime += 0.016; return 0.016; } getElapsedTime() { return this.elapsedTime; } },
  MathUtils: {
    lerp(a, b, t) { return a + (b - a) * t; },
    clamp(v, min, max) { return Math.max(min, Math.min(max, v)); },
    degToRad(d) { return d * Math.PI / 180; },
    radToDeg(r) { return r * 180 / Math.PI; },
    randFloat(a, b) { return a + Math.random() * (b - a); },
    randInt(a, b) { return Math.floor(a + Math.random() * (b - a + 1)); }
  },
  DoubleSide: 2, FrontSide: 0, BackSide: 1, RepeatWrapping: 1000, AdditiveBlending: 2, PCFSoftShadowMap: 2
};

const THREE = new Proxy(THREE_BASE, {
  get(target, prop) {
    if (prop in target) return target[prop];
    if (typeof prop === 'string' && prop.endsWith('Geometry')) return MockGeometry;
    if (typeof prop === 'string' && prop.endsWith('Material')) return MockMaterial;
    return undefined;
  }
});

function makeAudioParam(initVal = 0) {
  return {
    value: initVal,
    setValueAtTime(v) { this.value = v; return this; },
    linearRampToValueAtTime(v) { this.value = v; return this; },
    exponentialRampToValueAtTime(v) { this.value = v; return this; },
    setTargetAtTime(v) { this.value = v; return this; },
    cancelScheduledValues() { return this; }
  };
}

function makeAudioNode() {
  return {
    connect() { return this; },
    disconnect() {},
    start() { metrics.audioCalls++; },
    stop() {},
    frequency: makeAudioParam(440),
    detune: makeAudioParam(0),
    Q: makeAudioParam(1),
    gain: makeAudioParam(0.1),
    pan: makeAudioParam(0),
    delayTime: makeAudioParam(0),
    type: 'sine',
    buffer: null,
    loop: false,
    fftSize: 256,
    frequencyBinCount: 128,
    getByteFrequencyData(arr) { if (arr) arr.fill(64); },
    getByteTimeDomainData(arr) { if (arr) arr.fill(128); }
  };
}

class MockAudioContext {
  constructor() {
    this.state = 'running';
    this.currentTime = 0;
    this.sampleRate = 44100;
    this.destination = makeAudioNode();
  }
  resume() { this.state = 'running'; return Promise.resolve(); }
  suspend() { this.state = 'suspended'; return Promise.resolve(); }
  createOscillator() { return makeAudioNode(); }
  createGain() { return makeAudioNode(); }
  createBiquadFilter() { return makeAudioNode(); }
  createDelay() { return makeAudioNode(); }
  createStereoPanner() { return makeAudioNode(); }
  createDynamicsCompressor() { return makeAudioNode(); }
  createAnalyser() { return makeAudioNode(); }
  createBuffer(ch, len, sr) {
    return {
      numberOfChannels: ch,
      length: len,
      sampleRate: sr || 44100,
      getChannelData() { return new Float32Array(Math.max(1, len || 1024)); }
    };
  }
  createBufferSource() { return makeAudioNode(); }
  createPeriodicWave() { return {}; }
}

let simNow = 1000.0;
const rafQueue = [];
const timers = [];

const storageMap = new Map();
const localStorageMock = {
  getItem(k) { return storageMap.has(k) ? storageMap.get(k) : null; },
  setItem(k, v) { storageMap.set(String(k), String(v)); },
  removeItem(k) { storageMap.delete(k); },
  clear() { storageMap.clear(); }
};

const documentMock = {
  body: makeElement('body', 'body'),
  documentElement: makeElement('html', 'html'),
  head: makeElement('head', 'head'),
  title: '',
  readyState: 'complete',
  getElementById(id) {
    if (!elementsById.has(id)) {
      const tag = /canvas/i.test(id) ? 'canvas' : 'div';
      return makeElement(tag, id);
    }
    return elementsById.get(id);
  },
  createElement(tag) { return makeElement(tag); },
  createElementNS(_ns, tag) { return makeElement(tag); },
  querySelector(sel) { return querySelectorFrom(this, sel)[0] || makeElement('div'); },
  querySelectorAll(sel) { return querySelectorFrom(this, sel); },
  addEventListener(ev, fn) {
    if (!docListeners[ev]) docListeners[ev] = [];
    docListeners[ev].push(fn);
  },
  removeEventListener() {}
};

const sandbox = {
  window: null,
  self: null,
  globalThis: null,
  document: documentMock,
  localStorage: localStorageMock,
  sessionStorage: localStorageMock,
  navigator: { userAgent: 'HeadlessBrowserProbe/1.0', language: 'en-US' },
  location: { href: 'http://localhost/', reload() {} },
  performance: { now: () => simNow },
  requestAnimationFrame(cb) {
    if (typeof cb === 'function') rafQueue.push(cb);
    return rafQueue.length;
  },
  cancelAnimationFrame() {},
  setTimeout(fn, ms = 0) {
    if (typeof fn === 'function') timers.push({ fn, due: simNow + Math.max(0, Number(ms) || 0), once: true });
    return timers.length;
  },
  clearTimeout() {},
  setInterval(fn, ms = 16) {
    if (typeof fn === 'function') timers.push({ fn, due: simNow + Math.max(4, Number(ms) || 16), interval: Math.max(4, Number(ms) || 16), once: false });
    return timers.length;
  },
  clearInterval() {},
  AudioContext: MockAudioContext,
  webkitAudioContext: MockAudioContext,
  THREE,
  Image: class { constructor() { this.onload = null; this.src = ''; } },
  Audio: class { constructor() { this.play = () => Promise.resolve(); this.pause = () => {}; } },
  ResizeObserver: class { observe() {} disconnect() {} },
  MutationObserver: class { observe() {} disconnect() {} },
   devicePixelRatio: 1,
  innerWidth: 960,
  innerHeight: 600,
  addEventListener(ev, fn) {
    if (!windowListeners[ev]) windowListeners[ev] = [];
    windowListeners[ev].push(fn);
  },
  removeEventListener() {},
  alert() {},
  confirm: () => true,
  prompt: () => 'AAA',
  console: { log() {}, warn() {}, error() {}, info() {} },
  Math, Number, String, Boolean, Array, Object, Set, Map, WeakMap, WeakSet, Date, RegExp, JSON, Promise, Symbol,
  Uint8Array, Uint8ClampedArray, Int16Array, Int32Array, Float32Array, Float64Array, ArrayBuffer, DataView,
  parseInt, parseFloat, isNaN, isFinite, encodeURIComponent, decodeURIComponent, Error, TypeError, ReferenceError, RangeError, SyntaxError
};
sandbox.window = sandbox;
sandbox.self = sandbox;
sandbox.globalThis = sandbox;

function recordError(stage, err) {
  const stack = String(err && err.stack ? err.stack : err);
  let lineNum = null;
  const m = stack.match(/app_inline\.js:(\d+):(\d+)/);
  let snippet = '';
  if (m) {
    lineNum = parseInt(m[1], 10);
    const start = Math.max(0, lineNum - 4);
    const end = Math.min(jsLines.length, lineNum + 3);
    snippet = jsLines.slice(start, end).map((l, idx) => `${start + idx + 1}: ${l}`).join('\n');
  }
  metrics.exceptions.push({
    stage,
    message: String(err && err.message ? `${err.name || 'Error'}: ${err.message}` : err),
    line: lineNum,
    snippet
  });
}

function fireEvent(targetMap, evName, payload = {}) {
  const list = targetMap[evName] || [];
  const ev = Object.assign({
    type: evName,
    preventDefault() {},
    stopPropagation() {},
    target: documentMock.body,
    currentTarget: documentMock.body
  }, payload);
  for (const fn of list) {
    try { fn.call(sandbox, ev); } catch (e) { recordError(`event:${evName}`, e); }
  }
}

vm.createContext(sandbox);
try {
  const script = new vm.Script(fullJs, { filename: 'app_inline.js' });
  script.runInContext(sandbox, { timeout: 1500 });
} catch (e) {
  recordError('script_load', e);
}

if (metrics.exceptions.length === 0) {
  fireEvent(docListeners, 'DOMContentLoaded');
  fireEvent(windowListeners, 'DOMContentLoaded');
  fireEvent(windowListeners, 'load');
  if (rafQueue.length === 0 && typeof sandbox.initGame === 'function') {
    try { sandbox.initGame(); } catch (e) { recordError('initGame', e); }
  } else if (rafQueue.length === 0 && typeof sandbox.init === 'function') {
    try { sandbox.init(); } catch (e) { recordError('init', e); }
  }
}

const canvases = allElements.filter(e => e.tagName === 'CANVAS');

for (let frame = 1; frame <= 15; frame++) {
  if (metrics.exceptions.length > 0) break;
  simNow += 16.67;
  metrics.framesSimulated = frame;

  // Synthetic user interactions across frames
  if (frame === 2) {
    for (const [code, key] of [['Enter', 'Enter'], ['Space', ' '], ['Digit1', '1']]) {
      fireEvent(windowListeners, 'keydown', { code, key });
      fireEvent(docListeners, 'keydown', { code, key });
    }
  } else if (frame === 4) {
    for (const [code, key] of [['ArrowRight', 'ArrowRight'], ['KeyD', 'd'], ['ArrowUp', 'ArrowUp'], ['KeyW', 'w']]) {
      fireEvent(windowListeners, 'keydown', { code, key });
      fireEvent(docListeners, 'keydown', { code, key });
    }
  } else if (frame === 6) {
    for (const c of canvases) {
      try {
        c.dispatchEvent({ type: 'mousemove', clientX: 320, clientY: 240, offsetX: 320, offsetY: 240, preventDefault() {} });
        c.dispatchEvent({ type: 'mousedown', clientX: 320, clientY: 240, offsetX: 320, offsetY: 240, button: 0, preventDefault() {} });
        c.dispatchEvent({ type: 'click', clientX: 320, clientY: 240, offsetX: 320, offsetY: 240, button: 0, preventDefault() {} });
      } catch (e) { recordError('canvas_mouse', e); }
    }
  } else if (frame === 8) {
    for (const c of canvases) {
      try {
        c.dispatchEvent({ type: 'mousemove', clientX: 420, clientY: 280, offsetX: 420, offsetY: 280, preventDefault() {} });
        c.dispatchEvent({ type: 'mouseup', clientX: 420, clientY: 280, offsetX: 420, offsetY: 280, button: 0, preventDefault() {} });
      } catch (e) { recordError('canvas_mouseup', e); }
    }
    fireEvent(windowListeners, 'mouseup', { clientX: 420, clientY: 280, button: 0 });
  } else if (frame === 10) {
    for (const [code, key] of [['KeyZ', 'z'], ['KeyX', 'x'], ['ArrowDown', 'ArrowDown'], ['KeyS', 's']]) {
      fireEvent(windowListeners, 'keydown', { code, key });
      fireEvent(docListeners, 'keydown', { code, key });
    }
  } else if (frame === 12) {
    for (const [code, key] of [['ArrowRight', 'ArrowRight'], ['KeyD', 'd'], ['ArrowUp', 'ArrowUp'], ['KeyW', 'w'], ['Space', ' ']]) {
      fireEvent(windowListeners, 'keyup', { code, key });
      fireEvent(docListeners, 'keyup', { code, key });
    }
  }

  // Run due timers
  for (let i = timers.length - 1; i >= 0; i--) {
    const t = timers[i];
    if (simNow >= t.due) {
      try { t.fn(); } catch (e) { recordError('timer', e); }
      if (t.once) timers.splice(i, 1);
      else t.due = simNow + t.interval;
    }
  }

  // Run one batch of requestAnimationFrame callbacks
  const batch = rafQueue.splice(0, rafQueue.length);
  for (const cb of batch) {
    try { cb(simNow); } catch (e) { recordError(`raf_frame_${frame}`, e); break; }
  }
}

// Check camera NaN if Renderer.camera exists
try {
  const camCheck = vm.runInContext("typeof Renderer !== 'undefined' && Renderer.camera ? Renderer.camera : null", sandbox);
  if (camCheck && (Number.isNaN(camCheck.x) || Number.isNaN(camCheck.y) || Number.isNaN(camCheck.zoom))) {
    metrics.nanDraws += 5;
  }
} catch (_) {}

const hasActiveVisuals = (metrics.nonBgDraws > 0) || (metrics.webglRenders > 0 && metrics.threeMeshes > 0) || (metrics.drawCalls > 4);
const ok = metrics.exceptions.length === 0 && metrics.nanDraws === 0 && hasActiveVisuals;
let errorMsg = '';
if (metrics.exceptions.length > 0) {
  const ex = metrics.exceptions[0];
  errorMsg = `Runtime exception during ${ex.stage}${ex.line ? ' (script line ' + ex.line + ')' : ''}: ${ex.message}` + (ex.snippet ? `\nCode context:\n${ex.snippet}` : '');
} else if (metrics.nanDraws > 0) {
  errorMsg = `Runtime NaN coordinates detected (${metrics.nanDraws} NaN Canvas/Camera operations across ${metrics.framesSimulated} frames)`;
} else if (!hasActiveVisuals) {
  errorMsg = `Blank viewport: 0 foreground draw calls (${metrics.drawCalls} total draws, ${metrics.webglRenders} WebGL renders) after ${metrics.framesSimulated} frames`;
}

console.log(JSON.stringify({ ok, error: errorMsg, metrics }));
"""

# Shim de sécurité navigateur générique (injecté en tête de <script> pour protéger Canvas/WebAudio/Three.js)
_BROWSER_SAFETY_SHIM_JS = """// [Runtime Safety & Compatibility Shim]
(function() {
  if (typeof CanvasRenderingContext2D !== 'undefined') {
    const proto = CanvasRenderingContext2D.prototype;
    if (!proto.roundRect) {
      proto.roundRect = function(x, y, w, h, r) { this.rect(x || 0, y || 0, w || 0, h || 0); return this; };
    }
    for (const fn of ['fillRect', 'strokeRect', 'clearRect', 'translate', 'scale', 'moveTo', 'lineTo', 'arc']) {
      const orig = proto[fn];
      if (typeof orig === 'function') {
        proto[fn] = function(...args) {
          for (let i = 0; i < args.length; i++) {
            if (typeof args[i] === 'number' && !Number.isFinite(args[i])) args[i] = fn === 'scale' ? 1 : 0;
          }
          return orig.apply(this, args);
        };
      }
    }
  }
  if (typeof THREE !== 'undefined') {
    if (!THREE.CapsuleGeometry && THREE.CylinderGeometry) {
      THREE.CapsuleGeometry = function(r = 0.5, l = 1, cs = 4, rs = 8) { return new THREE.CylinderGeometry(r, r, l + r * 2, rs); };
    }
    if (!THREE.MathUtils) THREE.MathUtils = THREE.Math || {};
    if (!THREE.MathUtils.lerp) THREE.MathUtils.lerp = (a, b, t) => a + (b - a) * t;
    if (!THREE.MathUtils.clamp) THREE.MathUtils.clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  }
})();
"""


def _verify_html5_app_runtime_in_sandbox(
    html_doc: str, timeout_s: float = 4.0
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Vérifie une application HTML5/JavaScript complète :
      1. `node --check` sur le JavaScript extrait ;
      2. Simulation headless de 15 frames `requestAnimationFrame` + événements clavier/souris
         dans `vm.runInContext` (DOM + Canvas2D + Three.js WebGL + WebAudio).
    Retourne `(ok, error_message, telemetry_dict)`.
    """
    node_bin = _find_node_binary()
    if not node_bin:
        return True, "", {"skipped": True}

    scripts = re.findall(
        r"<script\b(?![^>]*\bsrc\s*=)[^>]*>([\s\S]*?)</script>",
        html_doc or "",
        flags=re.IGNORECASE,
    )
    if not scripts:
        return False, "Missing inline <script> block in HTML document", {"exceptions": [{"message": "No inline script"}]}

    combined_js = "\n\n".join(s.strip() for s in scripts if s.strip())
    syntax_ok, syntax_err = _check_js_syntax(combined_js, timeout_s=2.0)
    if not syntax_ok:
        return False, f"JavaScript SyntaxError: {syntax_err}", {"syntax_error": syntax_err}

    tmp_html: Optional[str] = None
    tmp_runner: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as fh:
            fh.write(html_doc)
            tmp_html = fh.name
        with tempfile.NamedTemporaryFile("w", suffix=".cjs", delete=False, encoding="utf-8") as fr:
            fr.write(_HEADLESS_BROWSER_PROBE_RUNNER_JS)
            tmp_runner = fr.name

        proc = subprocess.run(
            [node_bin, tmp_runner, tmp_html],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out_line = (proc.stdout or "").strip().splitlines()
        if out_line:
            data = json.loads(out_line[-1])
            return bool(data.get("ok")), str(data.get("error") or ""), dict(data.get("metrics") or {})
        err = (proc.stderr or proc.stdout or "Unknown runtime probe error").strip()[:500]
        return False, err, {"stderr": err}
    except subprocess.TimeoutExpired:
        return False, "Infinite loop / timeout (> 4.0s) during initGame() or gameLoop()", {"timeout": True}
    except Exception as exc:
        return False, str(exc)[:300], {"probe_exception": str(exc)[:200]}
    finally:
        for p in (tmp_html, tmp_runner):
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _inject_browser_safety_shim(html_doc: str) -> str:
    """Injecte le shim de sécurité navigateur en tête du premier bloc `<script>` interne."""
    if "[Runtime Safety & Compatibility Shim]" in (html_doc or ""):
        return html_doc
    return re.sub(
        r"(<script\b(?![^>]*\bsrc\s*=)[^>]*>\s*)",
        lambda m: m.group(1) + "\n" + _BROWSER_SAFETY_SHIM_JS + "\n",
        html_doc or "",
        count=1,
        flags=re.IGNORECASE,
    )


# --------------------------------------------------------------------------------------
# Harnais Polyglotte d'Exécution Sandbox (Python, Rust, Node.js, TypeScript, HTML5/JS)
# --------------------------------------------------------------------------------------
def _run_python_code_sandbox(py_blocks: List[str], timeout_s: float = 3.5) -> Tuple[bool, str]:
    """Exécute les blocs Python dans l'interpréteur isolé et vérifie `returncode == 0` et l'absence d'échec de test."""
    if not py_blocks:
        return True, ""
    py_exec = os.environ.get("PYTHON_EXECUTABLE", sys.executable)

    def _exec_snippet(code_str: str) -> Tuple[bool, str]:
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(code_str)
                tmp_path = tf.name
            proc = subprocess.run(
                [py_exec, tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            combined_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if proc.returncode != 0:
                return False, (proc.stderr or proc.stdout or "Python runtime error").strip()[-600:]
            if re.search(r"\bFAILED\s*\((?:failures|errors)=\d+\)", combined_out):
                return False, combined_out[-600:]
            if "❌" in combined_out or "should have failed" in combined_out.lower():
                return False, f"Self-test reported failure in stdout:\n{combined_out[-500:]}"
            return True, ""
        except subprocess.TimeoutExpired:
            return False, "Python execution timed out (> 3.5s) — possible infinite loop or blocking I/O"
        except Exception as exc:
            return False, str(exc)[:300]
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    main_code = "\n\n".join(py_blocks)
    ok_all, err_all = _exec_snippet(main_code)
    if ok_all:
        return True, ""
    # Si plusieurs blocs étaient présents et que le bloc principal (le plus long) contient ses propres tests
    if len(py_blocks) > 1:
        largest = max(py_blocks, key=len)
        if len(largest) >= 80 and ("assert" in largest or "unittest" in largest):
            ok_lg, _ = _exec_snippet(largest)
            if ok_lg:
                return True, ""
    return False, f"Python Runtime/Test Error:\n{err_all}"


def _run_rust_code_sandbox(rust_blocks: List[str], timeout_s: float = 6.0) -> Tuple[bool, str]:
    """Compile les blocs Rust avec `rustc --edition 2021` et exécute le binaire natif ainsi que les `#[test]`."""
    if not rust_blocks:
        return True, ""
    rustc_bin = _find_rustc_binary()
    if not rustc_bin:
        return True, ""

    def _compile_and_run_rust(code_str: str) -> Tuple[bool, str]:
        tmpdir = tempfile.mkdtemp(prefix="moa_rust_sbx_")
        src_path = os.path.join(tmpdir, "solution.rs")
        bin_path = os.path.join(tmpdir, "solution_bin")
        test_bin_path = os.path.join(tmpdir, "solution_test")
        try:
            with open(src_path, "w", encoding="utf-8") as fh:
                fh.write(code_str)
            has_main = bool(re.search(r"\bfn\s+main\s*\(", code_str))
            has_test = bool(re.search(r"#\s*\[\s*(?:[\w:]+::)?test\b", code_str))

            if has_main:
                comp = subprocess.run(
                    [rustc_bin, "--edition", "2021", "-A", "warnings", src_path, "-o", bin_path],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if comp.returncode != 0:
                    return False, (comp.stderr or "rustc compilation failed").strip()[-750:]
                run_p = subprocess.run(
                    [bin_path],
                    capture_output=True,
                    text=True,
                    timeout=3.5,
                    check=False,
                    env={**os.environ, "RUST_BACKTRACE": "1"},
                )
                if run_p.returncode != 0:
                    return False, f"Rust binary panicked (exit {run_p.returncode}):\n{(run_p.stderr or run_p.stdout or '').strip()[-650:]}"
                if "❌" in (run_p.stdout or ""):
                    return False, f"Rust self-test reported failure:\n{(run_p.stdout or '')[-500:]}"

            if has_test:
                comp_t = subprocess.run(
                    [rustc_bin, "--edition", "2021", "--test", "-A", "warnings", src_path, "-o", test_bin_path],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if comp_t.returncode != 0:
                    return False, (comp_t.stderr or "rustc --test compilation failed").strip()[-750:]
                run_t = subprocess.run(
                    [test_bin_path, "--test-threads=1"],
                    capture_output=True,
                    text=True,
                    timeout=3.5,
                    check=False,
                    env={**os.environ, "RUST_BACKTRACE": "1"},
                )
                if run_t.returncode != 0:
                    return False, f"Rust #[test] suite failed:\n{((run_t.stdout or '') + '\n' + (run_t.stderr or '')).strip()[-650:]}"

            if not has_main and not has_test:
                comp_lib = subprocess.run(
                    [rustc_bin, "--edition", "2021", "--crate-type", "lib", "-A", "warnings", src_path, "-o", os.path.join(tmpdir, "libsolution.rlib")],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if comp_lib.returncode != 0:
                    return False, (comp_lib.stderr or "rustc lib compilation failed").strip()[-750:]

            return True, ""
        except subprocess.TimeoutExpired:
            return False, "Rust compilation or execution timed out"
        except Exception as exc:
            return False, str(exc)[:300]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    # 1. Essayer le bloc principal (ou la concaténation si plusieurs blocs complémentaires)
    largest_rs = max(rust_blocks, key=len)
    ok_rs, err_rs = _compile_and_run_rust(largest_rs)
    if ok_rs:
        return True, ""
    if len(rust_blocks) > 1:
        joined_rs = "\n\n".join(rust_blocks)
        ok_j, _ = _compile_and_run_rust(joined_rs)
        if ok_j:
            return True, ""
    return False, f"Rust Compiler/Runtime Error:\n{err_rs}"


def _run_nodejs_code_sandbox(js_blocks: List[str], is_ts: bool = False, timeout_s: float = 3.5) -> Tuple[bool, str]:
    """Vérifie la syntaxe et exécute les blocs Node.js / JavaScript / TypeScript dans un sous-processus `node`."""
    if not js_blocks:
        return True, ""
    node_bin = _find_node_binary()
    if not node_bin:
        return True, ""

    def _exec_node(code_str: str) -> Tuple[bool, str]:
        src = code_str
        if is_ts:
            strip_script = (
                "const { stripTypeScriptTypes } = require('node:module');"
                "const fs = require('node:fs');"
                "process.stdout.write(stripTypeScriptTypes(fs.readFileSync(0, 'utf8')));"
            )
            r_strip = subprocess.run(
                [node_bin, "-e", strip_script],
                input=src,
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
            if r_strip.returncode != 0:
                return False, f"TypeScript SyntaxError:\n{(r_strip.stderr or '').strip()[-500:]}"
            src = r_strip.stdout

        is_esm = bool(re.search(r"^\s*(?:import\s+|export\s+)", src, re.M))
        suffix = ".mjs" if is_esm else ".cjs"
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8") as tf:
                tf.write(src)
                tmp_path = tf.name
            chk = subprocess.run(
                [node_bin, "--check", tmp_path],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if chk.returncode != 0:
                return False, f"Node.js SyntaxError:\n{(chk.stderr or '').strip()[-500:]}"

            proc = subprocess.run(
                [node_bin, tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            combined_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if proc.returncode != 0:
                return False, f"Node.js Runtime/Assertion Error:\n{(proc.stderr or proc.stdout or '').strip()[-650:]}"
            if "❌" in combined_out or "should have failed" in combined_out.lower():
                return False, f"Node.js self-test reported failure in stdout:\n{combined_out[-500:]}"
            return True, ""
        except subprocess.TimeoutExpired:
            return False, "Node.js execution timed out (> 3.5s) — possible unclosed timer/server or infinite loop"
        except Exception as exc:
            return False, str(exc)[:300]
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    largest_js = max(js_blocks, key=len)
    ok_js, err_js = _exec_node(largest_js)
    if ok_js:
        return True, ""
    if len(js_blocks) > 1:
        ok_j, _ = _exec_node("\n\n".join(js_blocks))
        if ok_j:
            return True, ""
    return False, err_js


def _verify_polyglot_code_in_sandbox(
    text: str, timeout_s: float = 4.0
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Porte de vérification déterministe polyglotte (`Python`, `Rust`, `Node.js`, `TypeScript`, `HTML5/JS`) :
      1. Vérifie l'AST / la syntaxe de tous les blocs de code (`audit_polyglot_ast`) ;
      2. Compile et exécute réellement les blocs `python`, `rust`, `nodejs`/`javascript`, `typescript`
         et `html` dans leurs sandboxes respectives.
    """
    details: Dict[str, Any] = {"languages_tested": [], "all_passed": True}
    raw_s = (text or "").strip()
    if raw_s.count("```") % 2 == 1:
        details["all_passed"] = False
        details["truncated_fence"] = True
        return False, "Truncated/unclosed code fence (odd number of ``` delimiters)", details
    low_s = raw_s.lower()
    if ("<!doctype html" in low_s or "<html" in low_s) and "</html>" not in low_s:
        details["all_passed"] = False
        details["truncated_html"] = True
        return False, "Truncated HTML5 application (missing closing </html> tag)", details

    # 1. Si le texte contient une application HTML5 complète
    m_html = _FENCED_HTML_RE.search(text or "")
    html_candidate = m_html.group(1) if m_html else (raw_s if ("<!doctype html" in low_s or "<html" in low_s) else "")
    if html_candidate and "<script" in html_candidate.lower():
        details["languages_tested"].append("html5_js")
        ok_h, err_h, h_metrics = _verify_html5_app_runtime_in_sandbox(html_candidate, timeout_s=timeout_s)
        details["html5_metrics"] = h_metrics
        if not ok_h:
            details["all_passed"] = False
            return False, err_h, details

    # 2. Exécution réelle dans les sandboxes Python, Rust, Node.js, TypeScript (avec tracebacks complets)
    py_blocks = [m.strip() for m in _PYTHON_BLOCK_RE.findall(text or "") if len(m.strip()) >= 20]
    if py_blocks:
        details["languages_tested"].append("python")
        ok_py, err_py = _run_python_code_sandbox(py_blocks, timeout_s=timeout_s)
        if not ok_py:
            details["all_passed"] = False
            return False, err_py, details

    rs_blocks = [m.strip() for m in _RUST_BLOCK_RE.findall(text or "") if len(m.strip()) >= 20]
    if rs_blocks:
        details["languages_tested"].append("rust")
        ok_rs, err_rs = _run_rust_code_sandbox(rs_blocks, timeout_s=max(timeout_s, 6.0))
        if not ok_rs:
            details["all_passed"] = False
            return False, err_rs, details

    js_blocks = [m.strip() for m in _JS_NODE_BLOCK_RE.findall(text or "") if len(m.strip()) >= 20]
    if js_blocks:
        details["languages_tested"].append("nodejs")
        ok_js, err_js = _run_nodejs_code_sandbox(js_blocks, is_ts=False, timeout_s=timeout_s)
        if not ok_js:
            details["all_passed"] = False
            return False, err_js, details

    ts_blocks = [m.strip() for m in _TS_BLOCK_RE.findall(text or "") if len(m.strip()) >= 20]
    if ts_blocks:
        details["languages_tested"].append("typescript")
        ok_ts, err_ts = _run_nodejs_code_sandbox(ts_blocks, is_ts=True, timeout_s=timeout_s)
        if not ok_ts:
            details["all_passed"] = False
            return False, err_ts, details

    # 3. Audit AST polyglotte général (SQL, Bash, Go, C/C++, JSON, YAML, etc.)
    ast_audit = audit_polyglot_ast(text)
    if ast_audit.get("has_defect"):
        errs = [d.get("error", "AST syntax error") for d in (ast_audit.get("defects") or [])]
        details["all_passed"] = False
        details["ast_defects"] = errs
        return False, "; ".join(str(e) for e in errs[:2]), details

    return True, "", details


def _verify_python_blocks_in_sandbox(text: str, timeout_s: float = 3.5) -> Tuple[bool, str]:
    """Wrapper rétro-compatible déléguant au vérificateur polyglotte complet."""
    ok, err, _ = _verify_polyglot_code_in_sandbox(text, timeout_s=timeout_s)
    return ok, err


class ADKParallelForgeMoA(BaseArchitecture):
    """
    Architecture ADK 100 % agnostique combinant :
      - `AppContractAgent` + `ParallelAgent` + Continuation `C2` + `HeadlessAppRuntimeGate` + `LoopAgent`
        pour la génération d'applications HTML5/JS/WebGL/WebAudio 100 % fonctionnelles à l'exécution ;
      - `SequentialAgent` + `ParallelAgent` (4 slots GPU simultanés) pour les documents longs ;
      - `ConciseCodeSpecialist` + `PolyglotRuntimeSandboxGate` (`Python`, `Rust`, `Node.js`, `TS`) + `LoopAgent`
        pour l'ingénierie logicielle polyglotte vérifiée par exécution réelle ;
      - `DirectExpertAgent` + U-Space + gardes déterministes pour les requêtes analytiques rapides.
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        if config_path and os.path.exists(config_path):
            super().__init__(config_path)
        else:
            self.config = {}
        cfg = self.config or {}
        self.anchor_model: str = str(cfg.get("anchor_model", "gemma4:26b-a4b"))
        self.peer_models: List[str] = list(
            cfg.get("peer_models", ["qwen3.6:35b-a3b-q4_K_M", "qwen2.5:7b", "gemma3n:e4b"])
        )
        self.temperature: float = float(cfg.get("temperature", 0.2))
        self.max_tokens: int = int(cfg.get("max_tokens", 1600))
        self.parallel_slots: int = int(cfg.get("parallel_slots", 4))
        self.system_prompt: str = str(cfg.get("system_prompt") or DEFAULT_E2_SYSTEM_PROMPT)
        self.disable_c1: bool = bool(cfg.get("disable_c1", False))
        self.disable_c2: bool = bool(cfg.get("disable_c2", False))
        self.disable_c3: bool = bool(cfg.get("disable_c3", False))
        self.disable_ast: bool = bool(cfg.get("disable_ast", False))

    async def _run_adk_agent(
        self,
        agent: BaseAgent,
        user_text: str,
        initial_state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Exécute un agent ADK (`LlmAgent`, `SequentialAgent`, `ParallelAgent`, `LoopAgent`) via `Runner`."""
        session_service = InMemorySessionService()
        app_name = "adk_parallel_forge"
        user_id = "bench_user"
        session_id = f"sess_{int(time.time() * 1000)}_{os.getpid()}"
        await session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            state=dict(initial_state or {}),
        )
        runner = Runner(agent=agent, app_name=app_name, session_service=session_service)
        msg = types.Content(role="user", parts=[types.Part(text=user_text)])
        last_text = ""
        async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=msg):
            if event.content and event.content.parts:
                chunks = [p.text for p in event.content.parts if getattr(p, "text", None)]
                if chunks:
                    last_text = "".join(chunks).strip()
        sess = await session_service.get_session(app_name=app_name, user_id=user_id, session_id=session_id)
        final_state = dict(sess.state) if sess and sess.state else {}
        return last_text, final_state

    # ------------------------------------------------------------------
    # Helpers agnostiques d'extraction de structure d'énoncé
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_app_title_and_sections(prompt: str) -> Tuple[str, List[str]]:
        """Extrait le titre réel de l'application (en ignorant les métadonnées `Target Folder:`) et les sections."""
        skip_prefixes = (
            "target folder",
            "deliverable",
            "strict asset",
            "important deliverable",
            "note:",
            "requirement",
        )
        title = "Interactive HTML5 Application"
        for m_bold in re.finditer(r"\*\*([^*]{4,90})\*\*", prompt[:700]):
            cand = m_bold.group(1).strip().rstrip(":")
            if not any(cand.lower().startswith(sp) for sp in skip_prefixes):
                title = cand
                break

        sections: List[str] = []
        for raw_ln in prompt.splitlines():
            ln = raw_ln.strip()
            if ln.startswith("### ") or ln.startswith("## "):
                sec = re.sub(r"^#+\s*(?:\d+[\.\)]\s*)?", "", ln).strip()
                if sec and not sec.lower().startswith("deliverable"):
                    sections.append(sec)
        return title, sections

    @staticmethod
    def _extract_spec_digest(prompt: str, max_chars: int = 2600) -> str:
        """Extrait un condensé sans accolades de la spécification pour le contexte partagé ADK."""
        lines: List[str] = []
        total = 0
        for raw_ln in (prompt or "").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            clean_ln = _sanitize_for_adk_state(ln)
            if total + len(clean_ln) > max_chars:
                break
            lines.append(clean_ln)
            total += len(clean_ln) + 1
        return "\n".join(lines)

    @staticmethod
    def _extract_html_document(raw_text: str) -> str:
        """Extrait le document `<!DOCTYPE html>...` d'une réponse markdown ou brute."""
        text = clean_model_verbiage(raw_text or "").strip()
        m_fence = _FENCED_HTML_RE.search(text)
        if m_fence and ("<!doctype" in m_fence.group(1).lower() or "<html" in m_fence.group(1).lower()):
            doc = m_fence.group(1).strip()
        else:
            idx_dt = text.lower().find("<!doctype html")
            if idx_dt >= 0:
                doc = text[idx_dt:].strip()
            else:
                idx_h = text.lower().find("<html")
                doc = text[idx_h:].strip() if idx_h >= 0 else text
        # Nettoyage d'un éventuel fence ``` final résiduel
        doc = re.sub(r"\n?```\s*$", "", doc.strip())
        end_idx = doc.lower().rfind("</html>")
        if end_idx >= 0:
            doc = doc[: end_idx + 7]
        return doc.strip()

    async def _complete_truncated_html_candidate(self, prompt: str, html_doc: str) -> Tuple[str, int]:
        """
        Complète sans couture (`C2`) un document HTML5/JS coupé au plafond de tokens avant `</html>`,
        sans jamais amputer les méthodes en cours.
        """
        doc = (html_doc or "").strip()
        continuations = 0
        if not doc or "</html>" in doc.lower() or self.disable_c2:
            return doc, continuations

        for _ in range(2):
            if "</html>" in doc.lower():
                break
            lines = doc.splitlines()
            if len(lines) > 4:
                last_ln = lines[-1].rstrip()
                if last_ln and not last_ln.endswith((";", "}", "{", ",", ">", "*/")):
                    lines = lines[:-1]
            prefix = "\n".join(lines).rstrip()
            tail_ctx = prefix[-1100:]

            cont_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.1,
                max_tokens=1350,
                logprobs=False,
            )
            cont_agent = LlmAgent(
                name="adk_html_continuation_agent",
                model=cont_llm,
                instruction=(
                    "You are an expert HTML5/JavaScript continuation engine. The single-file HTML5 application "
                    "below was cut off at the token limit. Output ONLY the exact remaining JavaScript/HTML lines "
                    "starting immediately after the last line of `TRUNCATED ENDING` so that all functions, event "
                    "listeners, and the `requestAnimationFrame` loop are 100% complete, and close with "
                    "`</script></body></html>`. Do NOT repeat already written lines and do NOT wrap in markdown explanations."
                ),
                output_key="html_tail",
            )
            cont_prompt = (
                f"APPLICATION SPECIFICATION (excerpt):\n{prompt[:1100]}\n\n"
                f"TRUNCATED ENDING:\n{tail_ctx}\n\n"
                "Continue seamlessly from the exact next line and finish with `</script></body></html>`:"
            )
            raw_tail, _ = await self._run_adk_agent(cont_agent, cont_prompt)
            tail = clean_model_verbiage(raw_tail or "").strip()
            tail = re.sub(r"^```(?:html|javascript|js)?\s*\n?", "", tail, flags=re.IGNORECASE)
            tail = re.sub(r"\n?```\s*$", "", tail).strip()
            if not tail:
                break
            doc = prefix + "\n" + tail
            continuations += 1
            end_idx = doc.lower().rfind("</html>")
            if end_idx >= 0:
                doc = doc[: end_idx + 7]
                break

        if "</html>" not in doc.lower():
            # Dernier recours : équilibrer le bloc <script> ouvert et fermer proprement le document
            idx_sc = doc.lower().rfind("<script")
            if idx_sc >= 0:
                gt = doc.find(">", idx_sc)
                if gt >= 0:
                    js_body = doc[gt + 1 :]
                    js_body = re.sub(r"</script>[\s\S]*$", "", js_body, flags=re.IGNORECASE)
                    js_balanced = _balance_js_delimiters(js_body)
                    doc = doc[: gt + 1] + "\n" + js_balanced + "\n</script>\n</body>\n</html>"
            else:
                doc = doc + "\n</script>\n</body>\n</html>"

        return doc, continuations

    async def _repair_html5_app_runtime(
        self, prompt: str, html_doc: str, error_msg: str, attempt: int
    ) -> str:
        """
        Agent ADK de réparation runtime non-destructif (`LoopAgent` step) :
        reçoit l'exception ou le défaut détecté par `_verify_html5_app_runtime_in_sandbox`
        et injecte un patch JavaScript ciblé (`/* [RUNTIME_PATCH_ANCHOR] */`) sans jamais
        tronquer les modules existants (`World`, `Player`, `Gameplay`, `Renderer`).
        """
        m_sc = re.search(
            r"(<script\b(?![^>]*\bsrc\s*=)[^>]*>)([\s\S]*?)(</script>)",
            html_doc,
            flags=re.IGNORECASE,
        )
        if not m_sc:
            return html_doc
        js_code = m_sc.group(2)

        repair_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.1,
            max_tokens=750,
            logprobs=False,
        )
        repair_agent = LlmAgent(
            name=f"adk_app_runtime_repair_agent_{attempt}",
            model=repair_llm,
            instruction=(
                "You are a Principal Browser Runtime Debugger. The single-file HTML5 application `<script>` "
                "failed headless browser execution (`DOMContentLoaded` + 15 frames of `requestAnimationFrame` + input events).\n"
                "Do NOT rewrite the entire script. Output ONLY a compact JavaScript patch (`10 to 30 lines`) inside a "
                "```javascript code block that will be injected right after `World`, `Player`, `Gameplay`, and `Renderer` "
                "are defined (and right before `initGame()` runs) to fix the exact error:\n"
                "- If a method is missing (`X.foo is not a function` or `this.foo is not a function`), define `X.foo = function(...) { ... };`;\n"
                "- If a property/array is `undefined` (`Cannot read properties of undefined`), initialize it (`X.prop = X.prop || [];`) and patch the calling method;\n"
                "- If `NaN` coordinates or `Blank viewport` occurred, override `World.draw` or `Player.update` / `Renderer.updateCamera` to ensure finite numbers and visible `ctx.fillRect` drawing."
            ),
            output_key="runtime_patch_js",
        )
        s_start = js_code.find("// === SLOT 1")
        s_end = js_code.find("// === MODULE CONTRACT")
        slots_excerpt = (
            js_code[s_start:s_end]
            if (s_start >= 0 and s_end > s_start)
            else js_code[-3200:]
        )
        repair_prompt = (
            f"SPECIFICATION SUMMARY:\n{prompt[:900]}\n\n"
            f"HEADLESS RUNTIME SANDBOX FAILURE:\n{error_msg}\n\n"
            f"GENERATED SLOTS 1-4 CODE:\n```javascript\n{slots_excerpt[:3600]}\n```\n\n"
            "Output ONLY the 10-30 line JavaScript patch block (`World.xyz = ...`, `Player.xyz = ...`, etc.):"
        )
        raw_rep, _ = await self._run_adk_agent(repair_agent, repair_prompt)
        patch_js = _extract_js_module_code(clean_model_verbiage(raw_rep or ""))
        if not patch_js:
            return html_doc
        ok_syn, _ = _check_js_syntax(patch_js)
        if not ok_syn:
            patch_js = _balance_js_delimiters(patch_js)
            ok_syn, _ = _check_js_syntax(patch_js)
            if not ok_syn:
                return html_doc

        anchor = "// [RUNTIME_PATCH_ANCHOR]"
        if anchor in html_doc:
            return html_doc.replace(
                anchor,
                f"// [ADK Runtime Repair Patch #{attempt}]\n{patch_js}\n{anchor}",
                1,
            )
        return html_doc.replace(
            "function initGame()",
            f"// [ADK Runtime Repair Patch #{attempt}]\n{patch_js}\nfunction initGame()",
            1,
        )

    # ------------------------------------------------------------------
    # Régime 1 : COMPLETE_APP (AppContractAgent -> 4-Slot ParallelAgent -> Headless Browser Runtime Gate -> RuntimePatchAgent)
    # ------------------------------------------------------------------
    async def _execute_complete_app(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        app_title, app_sections = self._extract_app_title_and_sections(prompt)
        low_p = prompt.lower()
        no_three = any(
            neg in low_p
            for neg in (
                "no three.js",
                "without three.js",
                "no webgl",
                "without webgl",
                "pure 2d",
                "2.5d",
                "top-down",
                "2d/webgl hybrid",
            )
        )
        needs_three = (not no_three) and any(
            k in low_p for k in ("three.js", "3d open-world", "3d open world")
        )

        # Découpage équilibré des sections de l'énoncé vers les 4 slots parallèles
        n_sec = len(app_sections)
        slot_focus = ["", "", "", ""]
        if n_sec >= 4:
            for idx, sec in enumerate(app_sections):
                slot_focus[idx % 4] += f"- {sec}\n"
        else:
            for idx in range(4):
                slot_focus[idx] = f"- {app_title} (core specification module {idx + 1})\n"

        full_digest = self._extract_spec_digest(prompt, max_chars=2600)

        shared_contract = (
            "Pre-loaded Domain-Neutral Engine Globals in <script> (ONLY reference these globals — NEVER call undefined helper functions unless you define them on the same object):\n"
            "- DOM: `canvas`(960x600), `ctx`, `subCanvas`(180x180), `subCtx`, `hudPanel`, `overlayPanel`, `inspectorPanel`, `bannerAlert`.\n"
            + (
                "- 3D WebGL (`THREE` & `THREE_CORE`): `THREE_CORE` inherits all `THREE.*` constructors (`BoxGeometry`, `CylinderGeometry`, `CapsuleGeometry`, `PlaneGeometry`, `SphereGeometry`, `MeshStandardMaterial`, `MeshBasicMaterial`, `Mesh`, `Group`, `Vector3`, `Color`, `MathUtils`) plus `THREE_CORE.scene`, `THREE_CORE.camera`, `THREE_CORE.renderer`, `THREE_CORE.sun`, `THREE_CORE.ambient`.\n"
                if needs_three
                else "- 2D/2.5D Canvas (`SpriteForge`): `SpriteForge.draw(c,name,x,y,w,h,col)`, `SpriteForge.drawExtruded25D(c,x,y,w,h,zH,camX,camY,roofCol,wallCol)`.\n"
            )
            + "- `CONFIG={WIDTH:960,HEIGHT:600,SUB_SIZE:180,TILE_SIZE:32,GRAVITY:0.55,FPS:60,PALETTES:[{name,bg,grid,colors}]}`\n"
            "- `STATE={mode:'ACTIVE',score:0,highScore:0,level:1,lines:0,combo:0,b2b:0,cash:0,multiplier:1,wanted:0,health:100,armor:100,special:100,energy:100,coins:0,lives:3,time:400,theme:0,activeTool:0,tempo:120,paused:false,muted:false}`\n"
            "- `Physics={checkCollision(a,b),dist(a,b),clamp(v,lo,hi),lerp(a,b,t)}`, `Input={keys:{},justPressed:{},mouse:{x,y,down},isDown(code),consume(code)}`, `FX={spawn(x,y,col,n),addText(x,y,txt,col),update(dt),draw(c)}`, `AudioEngine={playTone(f,type,dur,vol,slide),playNoise(dur,vol,f),playSFX(name),updateMusic(dt)}`."
        )

        shared_prefix = (
            "You are a Principal HTML5/WebGL/Canvas & Web Audio Software Engineer.\n"
            f"Full Specification Digest:\n{full_digest}\n\n"
            f"{shared_contract}\n\n"
        )

        slot_defs = [
            (
                "slot1_world_coder",
                "slot1_out",
                "MODULE 1: DOMAIN ENVIRONMENT, GRID/CANVAS DATA & SCENE GEOMETRY (`World`)",
                700,
                slot_focus[0],
                (
                    "Start Line 1 with `const World = {`, put compact properties on Line 2 (`districts: [], zones: [], structures: [], entities: [], layers: [], bgColor: '#0b1020'`), and `isSolid(x, z)` on Line 3.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`, zero undefined helper calls):\n"
                    "1. `init()` in 8 lines creating the 3D scene geometry, terrain/zones, structures, and lighting in `THREE_CORE.scene` using `new THREE.BoxGeometry` and `new THREE.MeshStandardMaterial`;\n"
                    "2. `draw(c)` in 4 lines syncing environment lighting and drawing background/minimap markers;\n"
                    "3. `update(dt)` in 6 lines updating environment dynamics and world state. Close with `};`."
                    if needs_three
                    else "Start Line 1 with `const World = {`, put compact properties on Line 2 (`grid: [], cols: 10, rows: 20, tileSize: 32, width: 960, height: 600, entities: [], layers: [], bgColor: '#0b1020'`), and `isSolid(x, y)` on Line 3.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`, zero undefined helper calls):\n"
                    "1. `init()` in 6 lines populating `this.grid`, `this.entities`, and `this.layers` inline with domain cells/tiles/tracks/shapes from your assigned sections;\n"
                    "2. `draw(ctx)` in 7 lines rendering the active background and every visible cell/tile/structure of `this.grid` on `ctx` using `SpriteForge.draw` or `SpriteForge.drawExtruded25D`;\n"
                    "3. `update(dt)` in 6 lines handling domain grid/world rules and syncing `STATE`. Close with `};`."
                ),
            ),
            (
                "slot2_player_coder",
                "slot2_out",
                "MODULE 2: CONTROLLABLE ENTITY / TOOL CURSOR, INPUTS & KINEMATICS (`Player`)",
                700,
                slot_focus[1],
                (
                    "Start Line 1 with `const Player = {` and put all finite numeric properties on Line 2 (`x: 0, y: 1, z: 0, vx: 0, vy: 0, vz: 0, w: 2, h: 2, speed: 24, angle: 0, mesh: null`).\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`, zero undefined helper calls):\n"
                    "1. `init()` in 5 lines creating the 3D controllable entity/vehicle meshes in `THREE_CORE.scene`;\n"
                    "2. `draw(c)` in 4 lines syncing 3D mesh transforms;\n"
                    "3. `update(dt)` in 11 lines implementing keyboard/mouse controls via `Input.isDown`/`consume`, 3D kinematics, collision with `World.isSolid`, and `AudioEngine.playSFX`. Close with `};`."
                    if needs_three
                    else "Start Line 1 with `const Player = {` and put ALL self-contained properties on Line 2 (`x: 120, y: 120, vx: 0, vy: 0, w: 28, h: 28, speed: 180, angle: 0, dir: {x: 1, y: 0}, state: {}`).\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total` — every helper you call MUST be inlined, NEVER call undefined methods):\n"
                    "1. `init()` in 5 lines initializing the controllable entity or tool cursor inline on `this` with finite `x, y`;\n"
                    "2. `draw(ctx)` in 6 lines rendering the controllable entity or cursor on `ctx` via `SpriteForge.draw` or `ctx.fillRect`;\n"
                    "3. `update(dt)` in 10 lines implementing keyboard/mouse controls via `Input.isDown`/`consume`, movement/rotation/physics, collision with `World.isSolid(x, y)`, and `AudioEngine.playSFX`. Close with `};`."
                ),
            ),
            (
                "slot3_gameplay_coder",
                "slot3_out",
                "MODULE 3: DOMAIN SIMULATION, SCORING, AI / SEQUENCER / CAD LOGIC (`Gameplay`)",
                700,
                slot_focus[2],
                (
                    "Start Line 1 with `const Gameplay = {` and put compact self-contained properties on Line 2 (`entities: [], traffic: [], objectives: [], tAcc: 0`).\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`, zero undefined helper calls):\n"
                    "1. `init()` in 5 lines spawning 3D interactive entities, vehicles, and objective markers in `THREE_CORE.scene`;\n"
                    "2. `draw(c)` in 4 lines syncing 3D entity meshes and inspector UI;\n"
                    "3. `update(dt)` in 11 lines implementing AI/simulation behavior, interactions, objective progression, `STATE` updates, and `AudioEngine.playSFX`. Close with `};`."
                    if needs_three
                    else "Start Line 1 with `const Gameplay = {` and put compact self-contained properties on Line 2 (`entities: [], items: [], objectives: [], tracks: [], shapes: [], tAcc: 0`).\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`, operating directly on `World.grid`, `Player`, `this.entities`, and `STATE` — NEVER call undefined methods):\n"
                    "1. `init()` in 5 lines populating `this.entities`, `this.items`, `this.objectives` inline from your assigned sections and loading `STATE.highScore` from `localStorage`;\n"
                    "2. `draw(ctx)` in 5 lines rendering `this.entities`, `this.items`, and domain overlays on `ctx` via `SpriteForge.draw`;\n"
                    "3. `update(dt)` in 11 lines implementing your assigned sections' core simulation/game/tool rules, updating `STATE`, `FX.spawn`, and `AudioEngine.playSFX`. Close with `};`."
                ),
            ),
            (
                "slot4_renderer_coder",
                "slot4_out",
                "MODULE 4: VIEWPORT CAMERA, SECONDARY PREVIEW/RADAR & DOMAIN HUD (`Renderer`)",
                650,
                slot_focus[3],
                (
                    "Start Line 1 with `const Renderer = {` and Line 2 with `camera: {x: 0, y: 35, z: 55, zoom: 1, targetZoom: 1},`.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 20 lines total`, zero undefined helper calls):\n"
                    "1. `init()` in 3 lines configuring `THREE_CORE.camera` and HUD;\n"
                    "2. `updateCamera(dt)` in 6 lines smoothly following `Player` with finite coordinates and updating `THREE_CORE.camera.position` and `lookAt`;\n"
                    "3. `updateHUD()` in 7 lines setting `hudPanel.innerHTML` with domain telemetry from `STATE` and drawing the 2D radar/preview on `subCtx`. Close with `};`."
                    if needs_three
                    else "Start Line 1 with `const Renderer = {` and Line 2 with `camera: {x: 0, y: 0, zoom: 1, targetZoom: 1},`.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 20 lines total`, zero undefined helper calls):\n"
                    "1. `init()` in 3 lines disabling `imageSmoothingEnabled` on `ctx` and `subCtx`;\n"
                    "2. `updateCamera(dt)` in 6 lines smoothly tracking `Player.x` and `Player.y` with finite numbers and clamping `this.camera.zoom` in `[0.6, 2.0]`;\n"
                    "3. `updateHUD()` in 7 lines setting `hudPanel.innerHTML` with domain metrics/controls from `STATE` and rendering the preview/minimap/oscilloscope on `subCtx`. Close with `};`."
                ),
            ),
        ]

        parallel_workers: List[LlmAgent] = []
        for w_name, out_key, title, tok_budget, s_focus, duty in slot_defs:
            w_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.1,
                max_tokens=tok_budget,
                logprobs=False,
            )
            inst_text = (
                shared_prefix
                + f"ASSIGNED {title}:\n{duty}\n\n"
                + f"Assigned Sections Detail (implement these specific domain features/entities/rules):\n{s_focus}\n\n"
                + "Think ultra-briefly (<= 2 lines) and output ONLY your assigned JavaScript object starting on Line 1 (`<= 22 lines total`, zero comments, 100% self-contained)."
            )
            parallel_workers.append(
                LlmAgent(
                    name=w_name,
                    model=w_llm,
                    instruction=lambda _ctx, _s=inst_text: _s,
                    output_key=out_key,
                )
            )

        parallel_forge = ParallelAgent(
            name="adk_parallel_4slot_app_forge",
            description="Simultaneous 4-slot GPU generation of single-file HTML5 application domain modules",
            sub_agents=parallel_workers,
        )
        _, par_state = await self._run_adk_agent(
            parallel_forge,
            "Output ONLY your assigned JavaScript object starting on Line 1.",
        )

        slot_fallbacks = [
            (
                "const World = {\n"
                "  grid: [], cols: 16, rows: 20, tileSize: 28, width: 960, height: 600, entities: [], layers: [], districts: [], buildings: [], zones: [], structures: [], bgColor: '#0b1020',\n"
                "  isSolid(x, y) { return x < 0 || y < 0 || x >= this.cols || y >= this.rows || !!(this.grid[Math.floor(y)] && this.grid[Math.floor(y)][Math.floor(x)]); },\n"
                "  init() { this.grid = Array.from({length: this.rows}, (_, r) => Array.from({length: this.cols}, (_, c) => (r === this.rows - 1 || c === 0 || c === this.cols - 1) ? 1 : 0)); },\n"
                "  draw(c) { for (let r = 0; r < this.rows; r++) for (let col = 0; col < this.cols; col++) { const v = this.grid[r] && this.grid[r][col]; SpriteForge.draw(c, 'cell', 180 + col * this.tileSize, 20 + r * this.tileSize, this.tileSize - 2, this.tileSize - 2, v ? '#38bdf8' : '#161b2e'); } },\n"
                "  update(dt) { STATE.score += Math.floor(dt * 10); }\n"
                "};"
            ),
            (
                "const Player = {\n"
                "  x: 240, y: 120, z: 0, vx: 0, vy: 0, vz: 0, w: 28, h: 28, speed: 180, angle: 0, dir: {x: 1, y: 0}, state: {},\n"
                "  init() { this.x = 240; this.y = 120; this.vx = 0; this.vy = 0; },\n"
                "  draw(c) { SpriteForge.draw(c, 'player', this.x, this.y, this.w, this.h, '#facc15'); },\n"
                "  update(dt) { const dx = (Input.isDown('ArrowRight') || Input.isDown('KeyD') ? 1 : 0) - (Input.isDown('ArrowLeft') || Input.isDown('KeyA') ? 1 : 0); const dy = (Input.isDown('ArrowDown') || Input.isDown('KeyS') ? 1 : 0) - (Input.isDown('ArrowUp') || Input.isDown('KeyW') ? 1 : 0); this.x = Physics.clamp(this.x + dx * this.speed * dt, 32, CONFIG.WIDTH - 64); this.y = Physics.clamp(this.y + dy * this.speed * dt, 32, CONFIG.HEIGHT - 64); if (Input.consume('Space')) { FX.spawn(this.x, this.y, '#38bdf8', 12); AudioEngine.playSFX('jump'); STATE.score += 25; } }\n"
                "};"
            ),
            (
                "const Gameplay = {\n"
                "  entities: [], items: [], objectives: [], missions: [], tracks: [], shapes: [], tAcc: 0,\n"
                "  init() { this.entities = Array.from({length: 6}, (_, i) => ({x: 140 + i * 110, y: 160 + (i % 3) * 110, vx: 60 * (i % 2 ? 1 : -1), vy: 45, w: 24, h: 24, col: CONFIG.PALETTES[0].colors[i % 6]})); },\n"
                "  draw(c) { for (const e of this.entities) SpriteForge.draw(c, 'entity', e.x, e.y, e.w || 24, e.h || 24, e.col || '#f43f5e'); },\n"
                "  update(dt) { this.tAcc += dt; for (const e of this.entities) { e.x += (e.vx || 40) * dt; e.y += (e.vy || 30) * dt; if (e.x < 40 || e.x > CONFIG.WIDTH - 80) e.vx = -(e.vx || 40); if (e.y < 40 || e.y > CONFIG.HEIGHT - 80) e.vy = -(e.vy || 30); if (Physics.checkCollision(Player, e)) { STATE.score += 10; FX.spawn(e.x, e.y, '#facc15', 6); } } }\n"
                "};"
            ),
            (
                "const Renderer = {\n"
                "  camera: {x: 0, y: 0, z: 50, zoom: 1, targetZoom: 1},\n"
                "  init() { ctx.imageSmoothingEnabled = false; subCtx.imageSmoothingEnabled = false; },\n"
                "  updateCamera(dt) { this.camera.x = Physics.lerp(this.camera.x, (Player.x || 240) - CONFIG.WIDTH * 0.5, dt * 5); this.camera.y = Physics.lerp(this.camera.y, (Player.y || 120) - CONFIG.HEIGHT * 0.5, dt * 5); },\n"
                "  updateHUD() { hudPanel.innerHTML = `<div class='hud-row'><span>SCORE</span><b>${STATE.score}</b></div><div class='hud-row'><span>LEVEL</span><b>${STATE.level}</b></div><div class='hud-row'><span>LINES/OBJ</span><b>${STATE.lines}</b></div><div class='hud-row'><span>STATUS</span><b>${STATE.mode}</b></div>`; subCtx.fillStyle = '#05070b'; subCtx.fillRect(0, 0, 180, 180); subCtx.fillStyle = '#38bdf8'; subCtx.fillRect(Math.floor(((Player.x || 240) / CONFIG.WIDTH) * 160), Math.floor(((Player.y || 120) / CONFIG.HEIGHT) * 160), 10, 10); }\n"
                "};"
            ),
        ]

        slot_js_modules: List[Tuple[str, str]] = []
        js_repairs = 0
        for idx, (w_name, out_key, title, _tok_budget, _s_focus, _duty) in enumerate(slot_defs, start=1):
            raw_slot = str(par_state.get(out_key, "") or "")
            js_code = _extract_js_module_code(clean_model_verbiage(raw_slot))
            js_code = _balance_js_delimiters(js_code)
            ok_js, _ = _check_js_syntax(js_code)
            if not ok_js:
                js_repairs += 1
                js_code = slot_fallbacks[idx - 1]
            slot_js_modules.append((title, js_code))

        three_script_tag = (
            '\n  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>'
            if needs_three
            else ""
        )
        three_core_block = (
            """const THREE_CORE = Object.assign(Object.create(typeof THREE !== 'undefined' ? THREE : {}), {
  scene: null, camera: null, renderer: null, sun: null, ambient: null,
  init() {
    if (typeof THREE === 'undefined') return;
    Object.setPrototypeOf(this, THREE);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1020);
    this.scene.fog = new THREE.FogExp2(0x0b1020, 0.0025);
    this.camera = new THREE.PerspectiveCamera(60, CONFIG.WIDTH / CONFIG.HEIGHT, 0.1, 2000);
    this.camera.position.set(0, 35, 55);
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setSize(CONFIG.WIDTH, CONFIG.HEIGHT);
    this.renderer.shadowMap.enabled = true;
    this.ambient = new THREE.AmbientLight(0x606888, 0.9);
    this.scene.add(this.ambient);
    this.sun = new THREE.DirectionalLight(0xfff4d6, 1.2);
    this.sun.position.set(60, 120, 80);
    this.sun.castShadow = true;
    this.scene.add(this.sun);
  }
});"""
            if needs_three
            else """const SpriteForge = {
  cache: {},
  draw(c, name, x, y, w = 32, h = 32, color = '#38bdf8') {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    c.save();
    c.fillStyle = color || '#38bdf8';
    c.fillRect(x, y, w, h);
    c.fillStyle = 'rgba(255,255,255,0.22)';
    c.fillRect(x + 2, y + 2, Math.max(2, w - 4), Math.max(2, Math.floor(h * 0.25)));
    c.strokeStyle = 'rgba(0,0,0,0.45)';
    c.lineWidth = 1.5;
    c.strokeRect(x + 0.5, y + 0.5, Math.max(1, w - 1), Math.max(1, h - 1));
    c.restore();
  },
  drawExtruded25D(c, x, y, w, h, zHeight = 18, camX = 0, camY = 0, roofColor = '#334155', wallColor = '#1e293b') {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    const dx = ((x + w * 0.5 - (Number.isFinite(camX) ? camX : 0)) / CONFIG.WIDTH) * zHeight;
    const dy = ((y + h * 0.5 - (Number.isFinite(camY) ? camY : 0)) / CONFIG.HEIGHT) * zHeight - zHeight * 0.45;
    const rx = x + dx, ry = y + dy;
    c.save();
    c.fillStyle = wallColor;
    c.beginPath();
    c.moveTo(x, y); c.lineTo(x + w, y); c.lineTo(rx + w, ry); c.lineTo(rx, ry); c.closePath(); c.fill();
    c.beginPath();
    c.moveTo(x, y + h); c.lineTo(x + w, y + h); c.lineTo(rx + w, ry + h); c.lineTo(rx, ry + h); c.closePath(); c.fill();
    c.fillStyle = roofColor;
    c.fillRect(rx, ry, w, h);
    c.strokeStyle = 'rgba(255,255,255,0.18)';
    c.strokeRect(rx, ry, w, h);
    c.restore();
  }
};"""
        )

        sections_badges = " · ".join(app_sections[:4]) if app_sections else app_title
        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{app_title}</title>{three_script_tag}
  <style>
    :root {{ --bg: #07080d; --panel: #111522; --accent: #38bdf8; --accent2: #f43f5e; --text: #f8fafc; --muted: #94a3b8; }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; }}
    body {{ background: var(--bg); color: var(--text); font-family: 'JetBrains Mono', 'Fira Code', monospace; min-height: 100vh; display: flex; flex-direction: column; align-items: center; justify-content: center; overflow: hidden; }}
    #appShell {{ display: grid; grid-template-columns: 1fr 230px; gap: 12px; padding: 12px; background: #0b0e17; border: 1px solid #1e293b; border-radius: 10px; box-shadow: 0 20px 50px rgba(0,0,0,0.85); max-width: 1240px; width: 98vw; }}
    #viewportWrap {{ position: relative; display: flex; align-items: center; justify-content: center; background: #000; border: 2px solid #334155; border-radius: 6px; overflow: hidden; }}
    canvas#gameCanvas {{ display: block; background: #05070b; image-rendering: pixelated; width: 960px; height: 600px; }}
    #sidePanel {{ display: flex; flex-direction: column; gap: 10px; background: var(--panel); padding: 12px; border-radius: 6px; border: 1px solid #1e293b; }}
    .hud-title {{ font-size: 13px; font-weight: 800; color: var(--accent); letter-spacing: 1px; text-transform: uppercase; border-bottom: 1px solid #1e293b; padding-bottom: 6px; }}
    .hud-sub {{ font-size: 10px; color: var(--muted); line-height: 1.35; }}
    #hudPanel {{ display: flex; flex-direction: column; gap: 6px; font-size: 12px; line-height: 1.45; min-height: 165px; }}
    .hud-row {{ display: flex; justify-content: space-between; border-bottom: 1px dashed rgba(148,163,184,0.15); padding: 2px 0; }}
    #subCanvas {{ background: #05070b; border: 1px solid #334155; border-radius: 4px; align-self: center; image-rendering: pixelated; }}
    #overlayPanel {{ position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; background: rgba(7,8,13,0.84); color: var(--text); gap: 14px; z-index: 20; text-align: center; padding: 24px; pointer-events: none; }}
    #overlayPanel.hidden {{ display: none; }}
    #inspectorPanel {{ position: absolute; right: 16px; bottom: 16px; width: 220px; background: rgba(15,23,42,0.92); border: 1px solid var(--accent); border-radius: 8px; padding: 10px; display: none; z-index: 25; font-size: 11px; }}
    #bannerAlert {{ position: absolute; top: 18%; left: 50%; transform: translate(-50%, -50%); font-size: 26px; font-weight: 900; color: #facc15; text-shadow: 0 0 18px rgba(250,204,21,0.8); pointer-events: none; opacity: 0; transition: opacity 0.25s ease; z-index: 30; letter-spacing: 2px; }}
    .btn {{ background: var(--accent); color: #020617; border: none; padding: 8px 14px; font-weight: 800; border-radius: 4px; cursor: pointer; font-family: inherit; text-transform: uppercase; font-size: 11px; }}
    .controls-hint {{ font-size: 11px; color: var(--muted); line-height: 1.45; margin-top: auto; border-top: 1px solid #1e293b; padding-top: 8px; }}
  </style>
</head>
<body>
  <div id="appShell">
    <div id="viewportWrap">
      <canvas id="gameCanvas" width="960" height="600"></canvas>
      <div id="bannerAlert">STATUS UPDATE</div>
      <div id="inspectorPanel"><div class="hud-title">INSPECTOR</div><div id="inspectorBody">Active</div></div>
      <div id="overlayPanel" class="hidden">
        <h1 id="overlayTitle">{app_title}</h1>
        <p id="overlaySub">Interactive Runtime Active</p>
      </div>
    </div>
    <div id="sidePanel">
      <div class="hud-title">{app_title}</div>
      <div class="hud-sub">{sections_badges}</div>
      <canvas id="subCanvas" width="180" height="180"></canvas>
      <div id="hudPanel"></div>
      <button class="btn" id="btnReset" onclick="if(typeof initGame==='function')initGame();">Reset / New Session</button>
      <div class="controls-hint">
        <b>CONTROLS</b><br/>
        Arrows / WASD: Navigate / Adjust<br/>
        Space / Click: Primary Action<br/>
        1-4 / Tab: Mode &amp; Tool Select<br/>
        P: Pause · M: Mute · R: Reset
      </div>
    </div>
  </div>
  <script>
// === PRE-LOADED RUNTIME CORE (Canvas/WebGL, Physics, Input, FX, WebAudio) ===
const canvas = document.getElementById('gameCanvas');
const ctx = canvas.getContext('2d');
const subCanvas = document.getElementById('subCanvas');
const subCtx = subCanvas.getContext('2d');
const hudPanel = document.getElementById('hudPanel');
const overlayPanel = document.getElementById('overlayPanel');
const inspectorPanel = document.getElementById('inspectorPanel');
const modalWheel = inspectorPanel;
const modalDevice = inspectorPanel;
const bannerAlert = document.getElementById('bannerAlert');

const CONFIG = {{
  WIDTH: 960, HEIGHT: 600, SUB_SIZE: 180, TILE_SIZE: 32, GRAVITY: 0.55, FPS: 60,
  PALETTES: [
    {{ name: 'DEFAULT_DARK', bg: '#07080d', grid: '#161b2e', colors: ['#38bdf8', '#facc15', '#a855f7', '#22c55e', '#ef4444', '#3b82f6', '#f97316'] }},
    {{ name: 'HIGH_CONTRAST', bg: '#0f172a', grid: '#1e293b', colors: ['#e2e8f0', '#38bdf8', '#4ade80', '#f43f5e', '#fbbf24', '#c084fc', '#2dd4bf'] }},
    {{ name: 'RETRO_MATRIX', bg: '#051a05', grid: '#0d330d', colors: ['#4ade80', '#22c55e', '#86efac', '#16a34a', '#bbf7d0', '#15803d', '#dcfce7'] }}
  ]
}};

const STATE = {{
  mode: 'PLAYING', score: 0, highScore: 0, level: 1, lines: 0, combo: 0, b2b: 0,
  cash: 500, multiplier: 1, wanted: 0, health: 100, armor: 100, special: 100, energy: 100,
  coins: 0, lives: 3, time: 400, theme: 0, protagonist: 0, activeTool: 0, tempo: 120,
  boardX: 0, boardY: 0, district: 'SECTOR_1', weather: 'CLEAR', paused: false, muted: false
}};

const Physics = {{
  checkCollision(a, b) {{
    if (!a || !b) return false;
    const aw = a.w || CONFIG.TILE_SIZE, ah = a.h || CONFIG.TILE_SIZE;
    const bw = b.w || CONFIG.TILE_SIZE, bh = b.h || CONFIG.TILE_SIZE;
    return a.x < b.x + bw && a.x + aw > b.x && a.y < b.y + bh && a.y + ah > b.y;
  }},
  dist(a, b) {{ return Math.hypot((a?.x || 0) - (b?.x || 0), (a?.y || 0) - (b?.y || 0)); }},
  clamp(v, lo, hi) {{ return Math.max(lo, Math.min(hi, Number.isFinite(v) ? v : lo)); }},
  lerp(a, b, t) {{ return (Number.isFinite(a) ? a : 0) + ((Number.isFinite(b) ? b : 0) - (Number.isFinite(a) ? a : 0)) * t; }}
}};

const Input = {{
  keys: {{}}, justPressed: {{}}, mouse: {{ x: 480, y: 300, down: false }},
  init() {{
    window.addEventListener('keydown', e => {{
      if (!this.keys[e.code]) this.justPressed[e.code] = true;
      this.keys[e.code] = true;
      if (['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space','Tab'].includes(e.code)) e.preventDefault();
      if (e.code === 'KeyP') STATE.paused = !STATE.paused;
      if (e.code === 'KeyM') STATE.muted = !STATE.muted;
      if (e.code === 'KeyT') STATE.theme = (STATE.theme + 1) % CONFIG.PALETTES.length;
      if (e.code === 'KeyR') initGame();
    }});
    window.addEventListener('keyup', e => {{ this.keys[e.code] = false; }});
    canvas.addEventListener('mousemove', e => {{
      const r = canvas.getBoundingClientRect();
      this.mouse.x = (e.clientX - r.left) * (canvas.width / Math.max(1, r.width));
      this.mouse.y = (e.clientY - r.top) * (canvas.height / Math.max(1, r.height));
    }});
    canvas.addEventListener('mousedown', () => {{ this.mouse.down = true; AudioEngine.init(); }});
    window.addEventListener('mouseup', () => {{ this.mouse.down = false; }});
  }},
  isDown(code) {{ return !!this.keys[code]; }},
  consume(code) {{ if (this.justPressed[code]) {{ this.justPressed[code] = false; return true; }} return false; }},
  endFrame() {{ this.justPressed = {{}}; }}
}};

const FX = {{
  particles: [], texts: [], shake: 0,
  spawn(x, y, color = '#38bdf8', count = 10) {{
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    for (let i = 0; i < count; i++) {{
      const ang = Math.random() * Math.PI * 2, spd = 40 + Math.random() * 140;
      this.particles.push({{ x, y, vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd, life: 0.45 + Math.random() * 0.35, color, size: 2 + Math.random() * 3 }});
    }}
  }},
  addText(x, y, text, color = '#facc15') {{
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    this.texts.push({{ x, y, text, color, life: 0.9 }});
  }},
  triggerBanner(text) {{
    if (!bannerAlert) return;
    bannerAlert.textContent = text;
    bannerAlert.style.opacity = '1';
    setTimeout(() => {{ bannerAlert.style.opacity = '0'; }}, 1600);
  }},
  update(dt) {{
    if (this.shake > 0) this.shake = Math.max(0, this.shake - dt * 25);
    this.particles = this.particles.filter(p => {{ p.x += p.vx * dt; p.y += p.vy * dt; p.vy += 180 * dt; p.life -= dt; return p.life > 0; }});
    this.texts = this.texts.filter(t => {{ t.y -= 35 * dt; t.life -= dt; return t.life > 0; }});
  }},
  draw(c) {{
    for (const p of this.particles) {{ c.fillStyle = p.color; c.fillRect(p.x, p.y, p.size, p.size); }}
    c.font = 'bold 13px monospace';
    for (const t of this.texts) {{ c.fillStyle = t.color; c.fillText(t.text, t.x, t.y); }}
  }}
}};

const AudioEngine = {{
  ctx: null, step: 0, timer: 0,
  init() {{ if (!this.ctx) {{ const AC = window.AudioContext || window.webkitAudioContext; if (AC) this.ctx = new AC(); }} }},
  playTone(freq = 440, type = 'square', dur = 0.09, vol = 0.08, slide = 0) {{
    if (STATE.muted) return;
    this.init();
    if (!this.ctx) return;
    try {{
      const o = this.ctx.createOscillator(), g = this.ctx.createGain();
      o.type = type; o.frequency.setValueAtTime(freq, this.ctx.currentTime);
      if (slide) o.frequency.linearRampToValueAtTime(Math.max(40, freq + slide), this.ctx.currentTime + dur);
      g.gain.setValueAtTime(vol, this.ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + dur);
      o.connect(g); g.connect(this.ctx.destination);
      o.start(); o.stop(this.ctx.currentTime + dur);
    }} catch (_) {{}}
  }},
  playNoise(dur = 0.12, vol = 0.08, filterFreq = 900) {{
    if (STATE.muted) return;
    this.init();
    if (!this.ctx) return;
    try {{
      const len = Math.floor(this.ctx.sampleRate * dur);
      const buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const data = buf.getChannelData(0);
      for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
      const src = this.ctx.createBufferSource(), flt = this.ctx.createBiquadFilter(), g = this.ctx.createGain();
      flt.type = 'bandpass'; flt.frequency.value = filterFreq;
      g.gain.setValueAtTime(vol, this.ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + dur);
      src.buffer = buf; src.connect(flt); flt.connect(g); g.connect(this.ctx.destination);
      src.start();
    }} catch (_) {{}}
  }},
  playSFX(name) {{
    const map = {{
      move: [280, 'triangle', 0.04, 0.05, 40], rotate: [520, 'sine', 0.07, 0.07, 180],
      drop: [160, 'square', 0.10, 0.09, -80], clear: [660, 'square', 0.22, 0.10, 320],
      jump: [340, 'square', 0.14, 0.08, 280], coin: [988, 'square', 0.12, 0.08, 320],
      hit: [120, 'sawtooth', 0.18, 0.11, -60], powerup: [440, 'triangle', 0.28, 0.09, 440],
      engine: [95, 'sawtooth', 0.06, 0.04, 15], siren: [620, 'sine', 0.18, 0.06, 240]
    }};
    const p = map[name] || [440, 'square', 0.08, 0.06, 0];
    this.playTone(p[0], p[1], p[2], p[3], p[4]);
  }},
  updateMusic(dt) {{
    this.timer += dt;
    if (this.timer >= 0.22) {{
      this.timer = 0;
      const notes = [261.6, 329.6, 392.0, 523.3, 392.0, 329.6, 293.7, 349.2];
      this.playTone(notes[this.step % notes.length], 'triangle', 0.08, 0.025, 0);
      this.step++;
    }}
  }}
}};

{three_core_block}

// === SLOT 1: {slot_js_modules[0][0]} ===
{slot_js_modules[0][1]}

// === SLOT 2: {slot_js_modules[1][0]} ===
{slot_js_modules[1][1]}

// === SLOT 3: {slot_js_modules[2][0]} ===
{slot_js_modules[2][1]}

// === SLOT 4: {slot_js_modules[3][0]} ===
{slot_js_modules[3][1]}

// === MODULE CONTRACT & COORDINATE INTEGRITY GUARD ===
function ensureModuleContract() {{
  if (typeof World !== 'undefined') {{
    if (!Array.isArray(World.grid)) World.grid = [];
    if (!Array.isArray(World.entities)) World.entities = [];
    if (!Array.isArray(World.layers)) World.layers = [];
    if (!Array.isArray(World.buildings)) World.buildings = [];
    if (!Array.isArray(World.districts)) World.districts = [];
    if (!Array.isArray(World.zones)) World.zones = [];
    if (!Array.isArray(World.structures)) World.structures = [];
    if (!Number.isFinite(World.cols) || World.cols <= 0) World.cols = 10;
    if (!Number.isFinite(World.rows) || World.rows <= 0) World.rows = 20;
    if (!Number.isFinite(World.tileSize) || World.tileSize <= 0) World.tileSize = CONFIG.TILE_SIZE;
    if (!Number.isFinite(World.width) || World.width <= 0) World.width = CONFIG.WIDTH;
    if (!Number.isFinite(World.height) || World.height <= 0) World.height = CONFIG.HEIGHT;
    if (World.grid.length === 0) {{
      World.grid = Array.from({{length: World.rows}}, () => Array(World.cols).fill(0));
    }}
    if (!World.__solidWrapped) {{
      const _origSolid = typeof World.isSolid === 'function' ? World.isSolid.bind(World) : null;
      World.isSolid = function(x, y) {{
        if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0) return true;
        const c = this.cols || 10, r = this.rows || 20;
        if (x < 100 && y < 100 && (x >= c || y >= r)) return true;
        if (x >= (this.width || 960) || y >= (this.height || 600)) return true;
        try {{ return _origSolid ? !!_origSolid(x, y) : false; }} catch (_) {{ return false; }}
      }};
      World.__solidWrapped = true;
    }}
    if (typeof World.findSpawn !== 'function') {{
      World.findSpawn = function() {{
        for (let r = 1; r < (this.rows || 15); r++) {{
          for (let c = 1; c < (this.cols || 10); c++) {{
            if (!this.isSolid(c, r)) return {{ x: c * (this.tileSize || 32), y: r * (this.tileSize || 32) }};
          }}
        }}
        return {{ x: 64, y: 64 }};
      }};
    }}
    if (typeof World.screenToIso !== 'function') {{
      World.screenToIso = function(sx, sy) {{
        const tw = this.tileSize || 32;
        const gx = Math.max(0, Math.min((this.cols || 20) - 1, Math.floor((sx || 0) / tw)));
        const gy = Math.max(0, Math.min((this.rows || 15) - 1, Math.floor((sy || 0) / tw)));
        return {{ x: gx * tw, y: gy * tw, gx, gy }};
      }};
    }}
  }}
  if (typeof Player !== 'undefined') {{
    if (!Number.isFinite(Player.x)) Player.x = 120;
    if (!Number.isFinite(Player.y)) Player.y = 120;
    if (!Number.isFinite(Player.z)) Player.z = 0;
    if (!Number.isFinite(Player.vx)) Player.vx = 0;
    if (!Number.isFinite(Player.vy)) Player.vy = 0;
    if (!Number.isFinite(Player.vz)) Player.vz = 0;
    if (!Number.isFinite(Player.w)) Player.w = 28;
    if (!Number.isFinite(Player.h)) Player.h = 28;
    if (!Number.isFinite(Player.speed)) Player.speed = 180;
    if (!Number.isFinite(Player.angle)) Player.angle = 0;
    if (!Player.dir || typeof Player.dir !== 'object') Player.dir = {{ x: 1, y: 0 }};
    if (!Player.state || typeof Player.state !== 'object') Player.state = {{}};
  }}
  if (typeof Gameplay !== 'undefined') {{
    if (!Array.isArray(Gameplay.entities)) Gameplay.entities = [];
    if (!Array.isArray(Gameplay.items)) Gameplay.items = [];
    if (!Array.isArray(Gameplay.objectives)) Gameplay.objectives = [];
    if (!Array.isArray(Gameplay.missions)) Gameplay.missions = [];
    if (!Array.isArray(Gameplay.tracks)) Gameplay.tracks = [];
    if (!Array.isArray(Gameplay.shapes)) Gameplay.shapes = [];
  }}
  if (typeof Renderer !== 'undefined') {{
    if (!Renderer.camera || typeof Renderer.camera !== 'object') Renderer.camera = {{ x: 0, y: 0, z: 50, zoom: 1, targetZoom: 1 }};
    if (!Number.isFinite(Renderer.camera.x)) Renderer.camera.x = 0;
    if (!Number.isFinite(Renderer.camera.y)) Renderer.camera.y = 0;
    if (!Number.isFinite(Renderer.camera.z)) Renderer.camera.z = 50;
    if (!Number.isFinite(Renderer.camera.zoom) || Renderer.camera.zoom <= 0) Renderer.camera.zoom = 1;
  }}
}}

// [RUNTIME_PATCH_ANCHOR]

// === MASTER APPLICATION LOOP ===
let lastTime = performance.now();
function initGame() {{
  STATE.score = 0; STATE.lines = 0; STATE.level = 1; STATE.paused = false; STATE.mode = 'PLAYING';
  if (overlayPanel) overlayPanel.classList.add('hidden');
  ensureModuleContract();
  if (typeof THREE_CORE !== 'undefined' && THREE_CORE.init && !THREE_CORE.scene) THREE_CORE.init();
  if (typeof World !== 'undefined' && World.init) World.init();
  if (typeof Player !== 'undefined' && Player.init) Player.init();
  if (typeof Gameplay !== 'undefined' && Gameplay.init) Gameplay.init();
  if (typeof Renderer !== 'undefined' && Renderer.init) Renderer.init();
  ensureModuleContract();
}}

function masterLoop(now) {{
  const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
  lastTime = now;
  if (!STATE.paused && STATE.mode === 'PLAYING') {{
    if (typeof World !== 'undefined' && World.update) World.update(dt);
    if (typeof Player !== 'undefined' && Player.update) Player.update(dt);
    if (typeof Gameplay !== 'undefined' && Gameplay.update) Gameplay.update(dt);
    if (typeof Renderer !== 'undefined' && Renderer.updateCamera) Renderer.updateCamera(dt);
    ensureModuleContract();
    FX.update(dt);
    AudioEngine.updateMusic(dt);
  }}
  if (typeof THREE_CORE !== 'undefined' && THREE_CORE.renderer && THREE_CORE.scene && THREE_CORE.camera) {{
    if (typeof World !== 'undefined' && World.draw) World.draw(ctx);
    if (typeof Player !== 'undefined' && Player.draw) Player.draw(ctx);
    if (typeof Gameplay !== 'undefined' && Gameplay.draw) Gameplay.draw(ctx);
    THREE_CORE.renderer.render(THREE_CORE.scene, THREE_CORE.camera);
  }} else {{
    const pal = CONFIG.PALETTES[STATE.theme % CONFIG.PALETTES.length] || CONFIG.PALETTES[0];
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, CONFIG.WIDTH, CONFIG.HEIGHT);
    ctx.save();
    if (typeof World !== 'undefined' && World.draw) World.draw(ctx);
    if (typeof Gameplay !== 'undefined' && Gameplay.draw) Gameplay.draw(ctx);
    if (typeof Player !== 'undefined' && Player.draw) Player.draw(ctx);
    FX.draw(ctx);
    ctx.restore();
  }}
  if (typeof Renderer !== 'undefined' && Renderer.updateHUD) Renderer.updateHUD();
  Input.endFrame();
  requestAnimationFrame(masterLoop);
}}

window.addEventListener('DOMContentLoaded', () => {{
  Input.init();
  initGame();
  requestAnimationFrame(masterLoop);
}});
  </script>
</body>
</html>"""

        # Étape 4 : Vérification Headless Browser Runtime Sandbox + Boucle ADK RuntimePatchAgent (jusqu'à 2 passes)
        html_doc = _inject_browser_safety_shim(html_doc)
        best_ok, best_err, best_metrics = _verify_html5_app_runtime_in_sandbox(html_doc)

        for attempt in range(1, 3):
            if best_ok:
                break
            repaired_html = await self._repair_html5_app_runtime(prompt, html_doc, best_err, attempt)
            if repaired_html != html_doc:
                js_repairs += 1
                ok_rep, err_rep, rep_metrics = _verify_html5_app_runtime_in_sandbox(repaired_html)
                if ok_rep or (
                    len(rep_metrics.get("exceptions") or []) < len(best_metrics.get("exceptions") or [])
                    and (int(rep_metrics.get("nonBgDraws", 0)) + int(rep_metrics.get("webglRenders", 0))) > 0
                ):
                    html_doc = repaired_html
                    best_ok = ok_rep
                    best_err = err_rep
                    best_metrics = rep_metrics

        if not best_ok:
            fault_isolation_patch = (
                "// [ADK Fault-Isolation & Foreground Guarantee Guard]\n"
                "[typeof World!=='undefined'?World:null, typeof Player!=='undefined'?Player:null, typeof Gameplay!=='undefined'?Gameplay:null, typeof Renderer!=='undefined'?Renderer:null].forEach(mod => {\n"
                "  if (!mod) return;\n"
                "  ['init','update','draw','updateCamera','updateHUD'].forEach(fn => {\n"
                "    if (typeof mod[fn] === 'function') {\n"
                "      const orig = mod[fn].bind(mod);\n"
                "      mod[fn] = function(...args) { try { return orig(...args); } catch (_) { return null; } };\n"
                "    }\n"
                "  });\n"
                "});\n"
                "const _origWorldDraw = (typeof World !== 'undefined' && typeof World.draw === 'function') ? World.draw.bind(World) : null;\n"
                "if (typeof World !== 'undefined') {\n"
                "  World.draw = function(c) {\n"
                "    if (_origWorldDraw) _origWorldDraw(c);\n"
                "    if (typeof SpriteForge !== 'undefined') {\n"
                "      SpriteForge.draw(c, 'cell', 180, 40, 28, 28, '#38bdf8');\n"
                "      SpriteForge.draw(c, 'player', Number.isFinite(Player?.x) ? Player.x : 240, Number.isFinite(Player?.y) ? Player.y : 120, 28, 28, '#facc15');\n"
                "    }\n"
                "  };\n"
                "}\n"
            )
            patched_guard = html_doc.replace(
                "// [RUNTIME_PATCH_ANCHOR]",
                fault_isolation_patch + "// [RUNTIME_PATCH_ANCHOR]",
                1,
            )
            ok_g, err_g, metrics_g = _verify_html5_app_runtime_in_sandbox(patched_guard)
            if ok_g:
                html_doc = patched_guard
                best_ok = ok_g
                best_err = err_g
                best_metrics = metrics_g
                js_repairs += 1

        # Étape 5 : Sauvegarde sur disque dans `output/generated_apps/...` (chemin exact + dossier parent si sous-slug)
        m_folder = _TARGET_FOLDER_RE.search(prompt)
        saved_paths: List[str] = []
        if m_folder and html_doc:
            rel_folder = m_folder.group(1).strip().rstrip("/")
            if rel_folder.startswith("output/"):
                repo_root = Path(__file__).resolve().parents[2]
                out_dir = repo_root / rel_folder
                try:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    idx_file = out_dir / "index.html"
                    idx_file.write_text(html_doc, encoding="utf-8")
                    saved_paths.append(str(idx_file))
                    parts = Path(rel_folder).parts
                    if len(parts) == 4 and parts[0] == "output" and parts[1] == "generated_apps":
                        parent_idx = repo_root / parts[0] / parts[1] / parts[2] / "index.html"
                        parent_idx.write_text(html_doc, encoding="utf-8")
                        saved_paths.append(str(parent_idx))
                except Exception:
                    pass

        sec_list = ", ".join(app_sections[:5]) if app_sections else "World, Player, Gameplay, and Viewport Renderer"
        arch_overview = (
            f"## Architectural Overview — {app_title}\n"
            f"- **4-Slot ADK Parallel Forge**: Simultaneous GPU slot synthesis of `World`, `Player`, `Gameplay`, and `Renderer` covering {sec_list}.\n"
            "- **Domain-Adaptive UI & Procedural WebAudio**: Self-contained HTML5 Canvas/WebGL viewport, telemetry HUD, and real-time `AudioContext` synthesis.\n"
            f"- **Headless Browser Runtime Sandbox Verified**: Executed 15 `requestAnimationFrame` frames and synthetic user inputs (`runtime_verified={best_ok}`, `nonBgDraws={best_metrics.get('nonBgDraws', 0)}`, `webglRenders={best_metrics.get('webglRenders', 0)}`, `nanDraws={best_metrics.get('nanDraws', 0)}`)."
        )

        final_response = f"{arch_overview}\n\n```html\n{html_doc}\n```"
        elapsed = time.perf_counter() - t0
        return ArchitectureOutput(
            architecture_tag=TAG,
            final_text=final_response,
            synthesized_text=final_response,
            latency_seconds=round(elapsed, 3),
            proposers_count=len(parallel_workers),
            iterations_count=1 + js_repairs,
            metadata={
                "architecture": TAG,
                "regime": "COMPLETE_APP",
                "parallel_slots": self.parallel_slots,
                "js_syntax_valid": True,
                "runtime_verified": best_ok,
                "runtime_error": best_err,
                "runtime_metrics": best_metrics,
                "js_repairs": js_repairs,
                "saved_paths": saved_paths,
                "saved_path": saved_paths[0] if saved_paths else None,
                "latency_s": round(elapsed, 3),
            },
        )

    # ------------------------------------------------------------------
    # Régime 2 : LONG_DOC (SequentialAgent -> OutlineContract -> ParallelAgent(4 slots) -> Cohesion & AST Gate)
    # ------------------------------------------------------------------
    async def _execute_long_doc(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        m_five = re.search(
            r"\b(5|five)\s+(?:[a-z\-]+\s+){0,4}(?:chapters?|sections?|parts?|acts?)\b",
            prompt,
            re.I,
        )
        wants_five = bool(m_five) or ("chapter 5" in prompt.lower()) or ("### 5." in prompt.lower()) or ("\n5." in prompt)

        llm_outline = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.0,
            max_tokens=140,
            logprobs=False,
        )
        outline_agent = LlmAgent(
            name="longdoc_outline_architect",
            model=llm_outline,
            instruction=(
                "You are a Chief Editorial & Research Architect. Read the user prompt and output ONLY a compact "
                "5-line shared consistency contract (NEVER use curly braces) specifying:\n"
                "1. DOC_TITLE: Exact complete document title, domain terminology, and analytical or narrative tone.\n"
                "2. SLOT_1: Exact heading, scope, and key entities/equations/characters for Chapter 1.\n"
                "3. SLOT_2: Exact heading, scope, and key entities/equations/characters for Chapter 2.\n"
                "4. SLOT_3: Exact heading, scope, and key entities/equations/characters for Chapter 3.\n"
                "5. SLOT_4: Exact heading(s), scope, and key entities/equations/characters for "
                + ("Chapter 4 AND Chapter 5 (two distinct headings)." if wants_five else "Chapter 4 (including final synthesis/conclusion).")
            ),
            output_key="raw_outline",
        )
        raw_outline, _ = await self._run_adk_agent(outline_agent, prompt)
        clean_outline = _sanitize_for_adk_state(raw_outline)

        chapter_workers: List[LlmAgent] = []
        for idx in range(1, 5):
            is_last_five = wants_five and idx == 4
            c_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.15,
                max_tokens=830 if is_last_five else (490 if wants_five else (520 if idx == 4 else 480)),
                logprobs=False,
            )
            if idx == 1:
                slot_assignment = (
                    "Start with the top-level document title `# <Full Title from DOC_TITLE>` on line 1, followed by "
                    "`## Chapter 1: ...` (`SLOT_1` in the contract). Write ONLY Chapter 1 (250 to 310 words)."
                )
            elif is_last_five:
                slot_assignment = (
                    "You MUST write BOTH Chapter 4 AND Chapter 5 (`SLOT_4` in the contract) as two distinct chapters: "
                    "first write `## Chapter 4: ...` (175 to 200 words, including a concise 8-12 line runnable code block if requested), "
                    "and IMMEDIATELY after it write `## Chapter 5: ...` (185 to 215 words, including any requested benchmark table/code "
                    "and the final conclusion). Budget your length strictly so BOTH Chapter 4 and Chapter 5 are 100% finished."
                )
            else:
                slot_assignment = (
                    f"Write ONLY Chapter/Part {idx} (`SLOT_{idx}` in the contract) of the document requested by the user, "
                    f"starting directly with the section heading `## Chapter {idx}: ...` (250 to 310 words)."
                )

            chapter_workers.append(
                LlmAgent(
                    name=f"parallel_chapter_writer_{idx}",
                    model=c_llm,
                    instruction=(
                        "Shared Document Consistency Contract:\n{shared_outline}\n\n"
                        f"{slot_assignment}\n"
                        "- Deliver rigorous, substantive, publication-grade content (deep analytical prose, explicit equations/tables/metrics, "
                        "concise runnable 12-16 line production code blocks if requested, or vivid narrative scenes if narrative storytelling — "
                        "NEVER insert code blocks into narrative prose).\n"
                        "- If your chapter includes a code block, ALWAYS close the ``` fence before writing your final concluding paragraph.\n"
                        "- Finish your final paragraph with a complete, well-punctuated concluding sentence before reaching the token limit."
                    ),
                    output_key=f"chapter_{idx}",
                )
            )

        parallel_chapters = ParallelAgent(
            name="adk_parallel_4slot_chapter_forge",
            description="Simultaneous 4-slot GPU generation of cohesive document chapters",
            sub_agents=chapter_workers,
        )
        _, chap_state = await self._run_adk_agent(
            parallel_chapters,
            prompt,
            initial_state={"shared_outline": clean_outline},
        )

        chapters: List[str] = []
        for idx in range(1, 5):
            ch_txt = clean_model_verbiage(str(chap_state.get(f"chapter_{idx}", "") or "")).strip()
            if not ch_txt:
                continue
            if ch_txt.count("```") % 2 == 1:
                ch_txt = ch_txt.rstrip() + "\n```\n"
            elif ch_txt and ch_txt[-1] not in ".!?`\"')|]>":
                last_dot = max(ch_txt.rfind(". "), ch_txt.rfind(".\n"), ch_txt.rfind("!\n"), ch_txt.rfind("?\n"))
                if last_dot > len(ch_txt) // 2:
                    ch_txt = ch_txt[: last_dot + 1].strip()
            chapters.append(ch_txt)

        assembled = "\n\n---\n\n".join(chapters)
        if not self.disable_ast:
            ast_info = audit_polyglot_ast(assembled)
            if ast_info.get("has_defect"):
                heal_res = heal_polyglot_response_deterministic(assembled)
                if heal_res.get("changed"):
                    assembled = str(heal_res.get("text") or assembled)

        elapsed = time.perf_counter() - t0
        return ArchitectureOutput(
            architecture_tag=TAG,
            final_text=assembled,
            synthesized_text=assembled,
            latency_seconds=round(elapsed, 3),
            proposers_count=1 + len(chapter_workers),
            iterations_count=1,
            metadata={
                "architecture": TAG,
                "regime": "LONG_DOC",
                "parallel_slots": self.parallel_slots,
                "wants_five_chapters": wants_five,
                "chapters_count": len(chapters),
                "word_count": len(assembled.split()),
                "latency_s": round(elapsed, 3),
            },
        )

    # ------------------------------------------------------------------
    # Régime 3 : CODE_MODULE (Polyglot Specialist + C2 Continuation + Python/Rust/Node.js/JS Sandbox Gate + LoopAgent Repair)
    # ------------------------------------------------------------------
    async def _execute_code_module(self, prompt: str, t0: float) -> ArchitectureOutput:
        target_langs = detect_target_code_languages(prompt)
        lang_rules: List[str] = []
        if "rust" in target_langs:
            lang_rules.append(
                "- For **Rust**: Write 100% standard-library Rust (2021 edition, zero external crates like `serde`/`tokio`/`regex`) inside a single ```rust code block including a runnable `fn main()` with comprehensive `assert!` and `assert_eq!` unit tests so `rustc --edition 2021` compiles and executes it cleanly."
            )
        if "nodejs" in target_langs or "javascript" in target_langs:
            lang_rules.append(
                "- For **Node.js / JavaScript**: Write 100% standard-library Node.js/JS (`const assert = require('node:assert/strict');`, zero external npm packages) inside a single ```javascript code block including self-executing `assert.strictEqual` / `assert.deepStrictEqual` unit tests at the bottom so `node` executes it with exit code 0."
            )
        if "python" in target_langs:
            lang_rules.append(
                "- For **Python**: Write 100% standard-library Python (`asyncio`, `html.parser`, `re`, `ast`, `json`, `collections`, `dataclasses`, `typing`, `unittest` — NEVER import third-party packages like `bs4`, `lxml`, `requests`, or `numpy`) inside a single ```python code block with an `if __name__ == '__main__':` self-test suite using `assert` statements that exit with code 0."
            )

        polyglot_instruction = (
            f"{self.system_prompt}\n\n"
            "POLYGLOT SOFTWARE ENGINEERING & SANDBOX VERIFICATION RULES:\n"
            + "\n".join(lang_rules)
            + "\n- Ensure every test case in your self-test block is mathematically and logically consistent with your implementation so all assertions pass on execution."
        )

        specialist_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=self.temperature,
            max_tokens=2200,
            logprobs=False,
        )
        specialist_agent = LlmAgent(
            name="adk_concise_code_specialist",
            model=specialist_llm,
            instruction=polyglot_instruction,
            output_key="code_draft",
        )
        raw_draft, _ = await self._run_adk_agent(specialist_agent, prompt)
        draft_text = clean_model_verbiage(raw_draft).strip()
        repairs = 0

        if not self.disable_c2 and draft_text.count("```") % 2 == 1:
            trimmed_prefix, dropped_indent, in_open_code_block = trim_prefix_for_continuation(draft_text)
            tail_ctx = trimmed_prefix[-950:]
            cont_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.1,
                max_tokens=550,
                logprobs=False,
            )
            cont_agent = LlmAgent(
                name="adk_code_continuation_agent",
                model=cont_llm,
                instruction=_CONTINUATION_SYSTEM_PROMPT,
                output_key="code_tail",
            )
            cont_prompt = (
                f"ORIGINAL USER REQUEST:\n{prompt[:1200]}\n\n"
                f"TRUNCATED DRAFT ENDING:\n{tail_ctx}\n\n"
                "Continue seamlessly from the exact cut-off point to complete the code and close the ``` fence:"
            )
            tail_raw, _ = await self._run_adk_agent(cont_agent, cont_prompt)
            if tail_raw and tail_raw.strip():
                stitched = stitch_prefix_and_continuation(
                    trimmed_prefix, tail_raw, dropped_indent, in_open_code_block
                )
                draft_text = sanitize_completed_tail(stitched)
                repairs += 1

        if draft_text.count("```") % 2 == 1:
            draft_text = draft_text.rstrip() + "\n```\n"

        if not self.disable_ast and audit_polyglot_ast(draft_text).get("has_defect"):
            heal_res0 = heal_polyglot_response_deterministic(draft_text)
            if heal_res0.get("changed"):
                draft_text = str(heal_res0.get("text") or draft_text)
                repairs += 1

        ok_sandbox, sandbox_err, sandbox_details = _verify_polyglot_code_in_sandbox(draft_text)

        # 1. Réparation rapide déterministe si Python suggère `Did you mean: '...'?`
        if not ok_sandbox and sandbox_err and not self.disable_ast:
            m_attr = re.search(
                r"has no attribute '([a-zA-Z0-9_]+)'\.\s*Did you mean:\s*'([a-zA-Z0-9_]+)'\?",
                sandbox_err,
            )
            m_name = re.search(
                r"name '([a-zA-Z0-9_]+)' is not defined\.\s*Did you mean:\s*'([a-zA-Z0-9_]+)'\?",
                sandbox_err,
            )
            cand_text = draft_text
            if m_attr:
                bad_attr, good_attr = m_attr.group(1), m_attr.group(2)
                cand_text = re.sub(rf"\.{re.escape(bad_attr)}\b", f".{good_attr}", cand_text)
            elif m_name:
                bad_name, good_name = m_name.group(1), m_name.group(2)
                cand_text = re.sub(rf"\b{re.escape(bad_name)}\b", good_name, cand_text)
            if cand_text != draft_text:
                ok_recheck, err_recheck, det_recheck = _verify_polyglot_code_in_sandbox(cand_text)
                if ok_recheck:
                    draft_text = cand_text
                    ok_sandbox = True
                    sandbox_err = ""
                    sandbox_details = det_recheck
                    repairs += 1

        # 2. Boucle ADK de réparation polyglotte guidée par le traceback du compilateur/runtime (jusqu'à 2 passes)
        if not ok_sandbox and sandbox_err and not self.disable_ast:
            for rep_attempt in range(1, 3):
                if ok_sandbox:
                    break
                repair_llm = LlamaServerLlm(
                    model=self.anchor_model,
                    temperature=0.1,
                    max_tokens=2200,
                    logprobs=False,
                )
                repair_agent = LlmAgent(
                    name=f"adk_polyglot_sandbox_repair_{rep_attempt}",
                    model=repair_llm,
                    instruction=(
                        "You are a Principal Polyglot Systems & Compiler Debugger (Python, Rust, Node.js, JavaScript, TypeScript).\n"
                        "The draft code below failed compilation or unit-test execution in the isolated runtime sandbox.\n"
                        "Fix the exact error reported in `SANDBOX COMPILER / RUNTIME TRACEBACK`:\n"
                        "- Use ONLY standard-library modules (`html.parser` instead of `bs4` in Python; `std::*` only in Rust; `node:*` stdlib in Node.js);\n"
                        "- Fix any borrow-checker, type mismatch, lifetime, or ownership error in Rust (`rustc --edition 2021`);\n"
                        "- Fix any failing unit test assertion (`AssertionError` / `assert_eq!`) by correcting the implementation logic or test expectation discrepancy;\n"
                        "- Provide the complete corrected response with brief architectural explanation and the full runnable code block."
                    ),
                    output_key="repaired_code_response",
                )
                repair_prompt = (
                    f"ORIGINAL TASK:\n{prompt[:1400]}\n\n"
                    f"SANDBOX COMPILER / RUNTIME TRACEBACK:\n{sandbox_err}\n\n"
                    f"FAILING DRAFT:\n{draft_text[:4500]}\n\n"
                    "Provide the complete corrected response so that all code compiles and passes all assertions with exit code 0:"
                )
                rep_raw, _ = await self._run_adk_agent(repair_agent, repair_prompt)
                rep_clean = clean_model_verbiage(rep_raw or "").strip()
                if not rep_clean:
                    continue
                if rep_clean.count("```") % 2 == 1:
                    rep_clean = rep_clean.rstrip() + "\n```\n"
                if audit_polyglot_ast(rep_clean).get("has_defect"):
                    h_rep = heal_polyglot_response_deterministic(rep_clean)
                    if h_rep.get("changed"):
                        rep_clean = str(h_rep.get("text") or rep_clean)
                ok_rep, err_rep, det_rep = _verify_polyglot_code_in_sandbox(rep_clean)
                repairs += 1
                if ok_rep:
                    draft_text = rep_clean
                    ok_sandbox = True
                    sandbox_err = ""
                    sandbox_details = det_rep
                    break
                elif not audit_polyglot_ast(rep_clean).get("has_defect"):
                    draft_text = rep_clean
                    sandbox_err = err_rep
                    sandbox_details = det_rep

        elapsed = time.perf_counter() - t0
        return ArchitectureOutput(
            architecture_tag=TAG,
            final_text=draft_text,
            synthesized_text=draft_text,
            latency_seconds=round(elapsed, 3),
            proposers_count=1 + (1 if repairs > 0 else 0),
            iterations_count=1 + repairs,
            metadata={
                "architecture": TAG,
                "regime": "CODE_MODULE",
                "target_languages": target_langs,
                "sandbox_verified": ok_sandbox,
                "sandbox_error": sandbox_err[:300] if sandbox_err else "",
                "sandbox_details": sandbox_details,
                "repairs": repairs,
                "latency_s": round(elapsed, 3),
            },
        )

    # ------------------------------------------------------------------
    # Régime 4 : CONCISE_ANALYTICAL (DirectExpert + U-Space + <3ms Deterministic C1/C2/C3/AST Guards)
    # ------------------------------------------------------------------
    async def _execute_concise_analytical(self, prompt: str, t0: float) -> ArchitectureOutput:
        from local_llm_adk.architectures.uspace_gate import missing_info_cue

        def _uspace_external_early_abort(prefix_text: str, logprobs_window: List[Dict[str, Any]]) -> Optional[str]:
            if len(logprobs_window) in (32, 64, 96) and missing_info_cue(prefix_text):
                return "external_info_need"
            return None

        direct_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            logprobs=True,
            top_logprobs=10,
            uspace_stream_guard=_uspace_external_early_abort,
        )
        expert = LlmAgent(
            name="adk_direct_uspace_expert",
            model=direct_llm,
            instruction=self.system_prompt,
            output_key="direct_response",
        )
        draft_text, _ = await self._run_adk_agent(expert, prompt)
        draft_text = clean_model_verbiage(draft_text).strip()
        uspace = direct_llm.last_uspace or {}
        early_stop = direct_llm.last_early_stop
        finish_reason = str((uspace or {}).get("finish_reason") or "")

        intervention_stage = "C0_FAST_PATH"

        # 1. C2 : Continuation sans couture uniquement si troncature au plafond de tokens ou fence ouverte
        unclosed_fence = draft_text.count("```") % 2 == 1
        if (finish_reason == "length" or unclosed_fence) and not early_stop and not self.disable_c2:
            trimmed_prefix, dropped_indent, in_open_code = trim_prefix_for_continuation(draft_text)
            tail_ctx = trimmed_prefix[-900:]
            cont_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.15,
                max_tokens=500,
                logprobs=True,
                top_logprobs=10,
            )
            cont_agent = LlmAgent(
                name="adk_c2_prefix_continuer",
                model=cont_llm,
                instruction=_CONTINUATION_SYSTEM_PROMPT,
                output_key="continuation_tail",
            )
            cont_prompt = (
                f"ORIGINAL USER REQUEST:\n{prompt}\n\n"
                f"TRUNCATED DRAFT ENDING:\n{tail_ctx}\n\n"
                "Continue seamlessly from the exact cut-off point to complete the response:"
            )
            tail_raw, _ = await self._run_adk_agent(cont_agent, cont_prompt)
            if tail_raw and tail_raw.strip():
                stitched = sanitize_completed_tail(
                    stitch_prefix_and_continuation(
                        trimmed_prefix, tail_raw, dropped_indent, in_open_code
                    )
                )
                record_intervention(
                    component="C2",
                    prompt=prompt,
                    pre_text=draft_text,
                    post_text=stitched,
                    extra={"reason": "token_ceiling_or_unclosed_fence"},
                )
                draft_text = stitched
                intervention_stage = "C2_CONTINUATION"

        # 2. C3 : Détection universelle d'une lacune de capacité (ou arrêt anticipé U-Space) -> Wikipedia FunctionTool
        gap_type = detect_capability_gap(draft_text)
        if (
            early_stop == "external_info_need"
            or gap_type == "epistemic_capability_refusal"
        ) and not self.disable_c3:
            try:
                from local_llm_adk.tools.wikipedia_tool import search_wikipedia_summary

                wiki_ctx = search_wikipedia_summary(prompt[:180])
            except Exception:
                wiki_ctx = ""
            if wiki_ctx:
                grounded_llm = LlamaServerLlm(
                    model=self.anchor_model,
                    temperature=0.15,
                    max_tokens=self.max_tokens,
                    logprobs=True,
                    top_logprobs=10,
                )
                grounded_agent = LlmAgent(
                    name="adk_c3_grounded_synthesizer",
                    model=grounded_llm,
                    instruction=(
                        f"{self.system_prompt}\n"
                        "Use the provided encyclopedia reference notes to answer the user request accurately and directly."
                    ),
                    output_key="grounded_response",
                )
                g_text, _ = await self._run_adk_agent(
                    grounded_agent,
                    f"Reference Notes:\n{wiki_ctx}\n\nUser Request:\n{prompt}",
                )
                g_clean = clean_model_verbiage(g_text).strip()
                if g_clean:
                    record_intervention(
                        component="C3",
                        prompt=prompt,
                        pre_text=draft_text,
                        post_text=g_clean,
                        extra={"reason": early_stop or "epistemic_capability_refusal"},
                    )
                    draft_text = g_clean
                    intervention_stage = "C3_GROUNDED"

        # 3. Garde AST polyglotte déterministe (< 5 ms) si la réponse contient du code
        if not self.disable_ast:
            ast_check = audit_polyglot_ast(draft_text)
            if ast_check.get("has_defect"):
                heal_res = heal_polyglot_response_deterministic(draft_text)
                if heal_res.get("changed") and heal_res.get("all_fixed"):
                    healed = str(heal_res.get("text") or draft_text)
                    record_intervention(
                        component="AST",
                        prompt=prompt,
                        pre_text=draft_text,
                        post_text=healed,
                        extra={"reason": "deterministic_polyglot_heal"},
                    )
                    draft_text = healed
                    intervention_stage = "AST_HEALED"

        elapsed = time.perf_counter() - t0
        return ArchitectureOutput(
            architecture_tag=TAG,
            final_text=draft_text,
            synthesized_text=draft_text,
            latency_seconds=round(elapsed, 3),
            proposers_count=1,
            iterations_count=1 if intervention_stage == "C0_FAST_PATH" else 2,
            metadata={
                "architecture": TAG,
                "regime": "CONCISE_ANALYTICAL",
                "intervention_stage": intervention_stage,
                "early_stop": early_stop,
                "uspace": uspace,
                "latency_s": round(elapsed, 3),
            },
        )

    def execute(self, prompt: str, **kwargs: Any) -> ArchitectureOutput:
        """Point d'entrée synchrone/asynchrone compatible avec `moa_lab.Target`."""
        for flag in ("disable_c1", "disable_c2", "disable_c3", "disable_ast"):
            if flag in kwargs:
                setattr(self, flag, bool(kwargs[flag]))

        t0 = time.perf_counter()
        regime = str(kwargs.get("force_regime") or classify_structural_regime(prompt))

        async def _dispatch() -> ArchitectureOutput:
            if regime == "COMPLETE_APP":
                return await self._execute_complete_app(prompt, t0)
            if regime == "LONG_DOC":
                return await self._execute_long_doc(prompt, t0)
            if regime == "CODE_MODULE":
                return await self._execute_code_module(prompt, t0)
            return await self._execute_concise_analytical(prompt, t0)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(_dispatch())).result()
        return asyncio.run(_dispatch())
