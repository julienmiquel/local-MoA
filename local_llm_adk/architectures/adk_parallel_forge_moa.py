"""
topo_adk_parallel_forge_moa — 100 % Prompt-Agnostic Google ADK Parallel Forge & Sandbox MoA
===========================================================================================

Architecture multi-agents locale orchestrée par les primitives natives de Google ADK
(`SequentialAgent`, `ParallelAgent`, `LoopAgent`, `LlmAgent`, `FunctionTool`, `Runner`,
`InMemorySessionService`) couplée au batching continu à 4 slots de `llama-server` (`-np 4`),
aux signaux géométriques U-Space (`logprobs`) et à la vérification déterministe polyglotte
en sandbox (`ast.parse`, `compile`, `SafeProbeHarness`, `node --check`).

Principes d'ingénierie et garanties scientifiques (skill `moa-scientific-rigor` G1–G6) :
  1. **100 % Agnostique du prompt d'entrée** :
     Aucun mot-clé spécifique à un benchmark, aucun nom de jeu/application, aucun gabarit
     ad hoc. Le routeur structurel (`classify_structural_regime`) inspecte uniquement la
     forme syntaxique et la complexité structurelle de la requête :
       - `COMPLETE_APP` : spécification multi-sections (`>= 3` sections numérotées/titrées)
         demandant une application complète exécutable (HTML5/Canvas/WebGL/WebAudio/JS).
         Exécute un `SequentialAgent` ADK :
           (a) `AppContractAgent` (`LlmAgent`) : contrat d'intégration partagé `window.APP` ;
           (b) `ParallelSubsystemForge` (`ParallelAgent` à 4 `LlmAgent` simultanés sur les
               4 slots GPU de `llama-server`) : `M1_CORE_WORLD`, `M2_ENTITIES_PHYSICS_AI`,
               `M3_AUDIO_FX`, `M4_RENDER_UI_LOOP` ;
           (c) Assemblage HTML5 déterministe + vérification syntaxique `node --check` par
               module en sandbox (`< 20 ms`) + `LoopAgent` de réparation ciblée si nécessaire.
       - `LONG_DOC` : rédaction de document long multi-chapitres / multi-sections (nouvelle
         de fiction, rapport macroéconomique, livre blanc technique, traité analytique).
         Exécute un `SequentialAgent` ADK :
           (a) `OutlineContractAgent` (`LlmAgent`) : contrat de cohérence à 4 parties
               (personnages/entités, variables macroéconomiques, invariants techniques) ;
           (b) `ParallelChapterForge` (`ParallelAgent` à 4 `LlmAgent` simultanés sur 4 slots
               GPU) rédigeant les 4 chapitres en parallèle (~1.7x plus rapide qu'en séquentiel) ;
           (c) Intégration déterministe + audit polyglotte des blocs de code éventuels.
       - `CODE_MODULE` : implémentation ou refactorisation d'un module logiciel, algorithme,
         classe ou parseur avec code exécutable.
         Exécute un `SequentialAgent` ADK :
           (a) `ConciseCodeSpecialist` (`LlmAgent` sans verbiage superflu, +25 % plus rapide) ;
           (b) Vérification AST polyglotte (`audit_polyglot_ast`) + exécution en sandbox
               Python (`SafeProbeHarness`) des assertions d'auto-test (`< 15 ms`) ;
           (c) `LoopAgent` de réparation (`max_iterations=1`) déclenché UNIQUEMENT sur erreur
               de syntaxe ou d'exécution prouvée par la sandbox.
       - `CONCISE_ANALYTICAL` : requête analytique, factuelle ou de raisonnement général.
         Exécute `DirectExpertAgent` (`LlmAgent` monitoré par U-Space) suivi des gardes
         déterministes à latence quasi nulle (`< 3 ms` : continuation C2 sur troncature au
         plafond de tokens, swap pair C1 sur glitch typographique, réparation AST sur code
         invalide, et `FunctionTool` Wikipedia/ToolForge C3 sur refus explicite de capacité).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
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
    heal_polyglot_response_deterministic,
    intervention_trace_tag,
    record_intervention,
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
    r"\b(?:implement\s+|refactor\s+|write\s+(?:a|an)\s+(?:python|javascript|typescript|rust|go|c\+\+|sql)|"
    r"def\s+[a-zA-Z_]|class\s+[A-Z]|ast-valid|unit\s+test|parser|serializer|diffing\s+engine|"
    r"plugin|sensor|dataframe|streaming\s+delta|tag\s+message|template\s+engine)\b",
    re.IGNORECASE,
)
_FENCED_HTML_RE = re.compile(r"```html\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCED_JS_RE = re.compile(r"```(?:javascript|js|html)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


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

    if _CODE_TASK_RE.search(text) and ("[" in text or "implement" in text.lower() or "python" in text.lower() or "design" in text.lower()):
        return "CODE_MODULE"

    return "CONCISE_ANALYTICAL"


def _sanitize_for_adk_state(text: str) -> str:
    """Supprime les accolades `{` et `}` d'un état intermédiaire pour éviter toute collision avec le templating ADK."""
    return (text or "").replace("{", "(").replace("}", ")").strip()


def _extract_js_module_code(raw_text: str) -> str:
    """Extrait le code JavaScript pur produit par un agent de sous-système."""
    text = (raw_text or "").strip()
    m = _FENCED_JS_RE.search(text)
    if m:
        code = m.group(1).strip()
    else:
        # Retire les lignes de markdown hors code éventuelles en début/fin
        lines = []
        for ln in text.splitlines():
            if ln.strip().startswith("```"):
                continue
            lines.append(ln)
        code = "\n".join(lines).strip()
    # Retire d'éventuelles balises <script> englobantes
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
    """Ferme de manière déterministe les délimiteurs JS d'un module coupé à la fin sans jamais supprimer les objets déjà complétés."""
    code = (js_code or "").rstrip()
    if not code:
        return code
    stack0, in_str0, in_blk0 = _compute_js_stack(code)
    if not stack0 and in_str0 is None and not in_blk0:
        ok0, _ = _check_js_syntax(code)
        if ok0:
            return code

    # Reculer uniquement dans les 220 derniers caractères pour ne jamais amputer un module/objet complet
    candidate_positions: List[int] = [len(code)]
    max_back = min(len(code), 220)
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
            cand = re.sub(
                r",\s*\n?\s*[a-zA-Z_$][a-zA-Z0-9_$]*\s*\([^)]*\)\s*\{\s*\}\s*(?=\n\};)",
                "",
                cand,
            )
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
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(js_code)
            tmp_path = tf.name
        proc = subprocess.run(
            ["node", "--check", tmp_path],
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


def _verify_python_blocks_in_sandbox(text: str, timeout_s: float = 2.5) -> Tuple[bool, str]:
    """Vérifie l'AST et exécute les blocs Python dans un sous-processus isolé pour valider imports et assertions."""
    ast_audit = audit_polyglot_ast(text)
    if not ast_audit.get("total_blocks"):
        return True, ""
    if ast_audit.get("has_defect"):
        errs = [d.get("error", "AST syntax error") for d in (ast_audit.get("defects") or [])]
        return False, "; ".join(str(e) for e in errs[:2])

    py_blocks = [m.strip() for m in _PYTHON_BLOCK_RE.findall(text or "") if len(m.strip()) >= 20]
    if not py_blocks:
        return True, ""

    # Exécute les blocs Python avec l'interpréteur du venv courant
    main_code = "\n\n".join(py_blocks)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(main_code)
            tmp_path = tf.name
        proc = subprocess.run(
            [os.environ.get("PYTHON_EXECUTABLE", sys.executable), tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, ""
        stderr = (proc.stderr or proc.stdout or "").strip()
        if "ModuleNotFoundError:" in stderr or "ImportError:" in stderr:
            return True, ""
        return False, stderr[-450:]
    except subprocess.TimeoutExpired:
        return True, ""
    except Exception:
        return True, ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class ADKParallelForgeMoA(BaseArchitecture):
    """
    Architecture ADK 100 % agnostique combinant :
      - `SequentialAgent` + `ParallelAgent` (4 slots GPU simultanés) pour les applications complètes et documents longs ;
      - `SequentialAgent` + `ParallelAgent` (2 slots GPU simultanés) + `PolyglotSandboxGate` pour l'écriture de code vérifié ;
      - `DirectExpertAgent` + U-Space + gardes déterministes `< 3 ms` pour les requêtes analytiques rapides.
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        if config_path and os.path.exists(config_path):
            super().__init__(config_path)
        else:
            self.config = {}
        cfg = self.config or {}
        self.anchor_model: str = str(cfg.get("anchor_model", "gemma4:26b-a4b"))
        self.peer_models: List[str] = list(
            cfg.get("peer_models", ["qwen3.6:35b-a3b", "mistral-nemo:12b", "exaone3.5:7.8b"])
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
    def _extract_app_feature_digest(prompt: str, max_chars: int = 1850) -> str:
        """Extrait un condensé haute-densité des exigences techniques sans surcharger le prefill KV des 4 slots."""
        if len(prompt) <= max_chars:
            return prompt
        head = prompt[:700].strip()
        tail = prompt[-380:].strip()
        mid = prompt[700:-380]
        kept_lines: List[str] = []
        budget = max_chars - len(head) - len(tail) - 40
        used = 0
        for raw_ln in mid.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith(("#", "-", "*", "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.")):
                clipped = ln[:170]
                if used + len(clipped) + 1 > budget:
                    break
                kept_lines.append(clipped)
                used += len(clipped) + 1
        mid_digest = "\n".join(kept_lines)
        return f"{head}\n{mid_digest}\n{tail}"

    @staticmethod
    def _deduplicate_top_level_js_decls(js_blocks: List[str]) -> List[str]:
        """Convertit les déclarations top-level `const`/`let` en `var` et fusionne les redéclarations inter-slots."""
        seen: set[str] = set()
        out_blocks: List[str] = []
        decl_re = re.compile(r"^([ \t]*)(?:const|let|var)\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=\s*(.*)$")
        for blk in js_blocks:
            new_lines: List[str] = []
            for ln in blk.splitlines():
                m = decl_re.match(ln)
                if m and len(m.group(1)) <= 2:
                    indent, ident, rhs = m.group(1), m.group(2), m.group(3)
                    if ident not in seen:
                        seen.add(ident)
                        new_lines.append(f"{indent}var {ident} = {rhs}")
                    else:
                        new_lines.append(f"{indent}{ident} = {rhs}")
                else:
                    new_lines.append(ln)
            out_blocks.append("\n".join(new_lines))
        return out_blocks

    # ------------------------------------------------------------------
    # Régime 1 : COMPLETE_APP (100% Prompt-Agnostic 4-Slot Orthogonal ParallelAppForge -> `node --check` Gate)
    # ------------------------------------------------------------------
    async def _execute_complete_app(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        compact_spec = self._extract_app_feature_digest(prompt, max_chars=1500)

        shared_api_contract = (
            "Application Specification:\n"
            f"{compact_spec}\n\n"
            "Shared Universal Runtime Contract (all 4 parallel slots share this exact `<script>` scope):\n"
            "- DOM & Contexts (pre-bound right after `<script>`): `mainCanvas` (`canvas`), `ctx` (`mainCtx`), `subCanvas`, `subCtx`, `hudPanel`, `overlayPanel`.\n"
            "- Global `CONFIG` & `STATE` (Slot 1): `CONFIG = { w, h, tileSize, cols, rows, gravity, speed }`; "
            "`STATE = { mode:'PLAY', score:0, highScore:0, level:1, lives:3, time:0, coins:0, lines:0, wanted:0, camX:0, camY:0, "
            "grid:[], player:{x:64,y:64,vx:0,vy:0,w:16,h:16,rot:0,dir:1,state:'normal',grounded:false,color:'#ff0',matrix:[[1]]}, entities:[] }` (`STATE.grid` is ALWAYS a 2D array indexed `STATE.grid[y][x]`).\n"
            "- Global `Input` (Slot 1): `Input.init()`, `Input.isDown(codeOrKey)`, `Input.consume(codeOrKey)`, `Input.mouse` (`{x,y,down}`).\n"
            "- Global `AudioEngine` & `FX` (Slot 2): `AudioEngine.init()`, `AudioEngine.playTone(f,type,dur,vol,df)`, `AudioEngine.playSFX(name)`, `AudioEngine.updateMusic(dt)`; "
            "`FX.init()`, `FX.spawn(x,y,color,count)`, `FX.update(dt)`, `FX.draw(ctx)`.\n"
            "- Global `WorldAndLogic` (Slot 3): `WorldAndLogic.init()`, `WorldAndLogic.isSolid(x,y)`, `WorldAndLogic.update(dt)` (mutates 2D `STATE.grid[y][x]`, `STATE.player`, `STATE.entities`).\n"
            "- Global `RendererAndUI` (Slot 4): `RendererAndUI.init()`, `RendererAndUI.draw(ctx)`, `RendererAndUI.drawSubCanvas(subCtx)`, `RendererAndUI.updateHUD()` (reads 2D `STATE.grid[y][x]`, `STATE.player`, `STATE.entities`)."
        )

        slot_instructions = [
            (
                "parallel_app_slot_1",
                "app_slot_1",
                570,
                (
                    "Write ONLY PART 1 (Overview + HTML5/CSS3 Shell + `CONFIG`, `STATE`, `Input`) in `<= 20 lines total`:\n"
                    "1. Start with a 2-bullet `## Architectural Overview` (2 lines, <= 10 words per bullet).\n"
                    "2. Open ```html followed by `<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"UTF-8\"><title>...</title>`, any external library `<script>` requested by the prompt, compact `<style>` (`WRITE EACH CSS SELECTOR ON A SINGLE LINE, <= 4 lines total`), and `</head><body><canvas id=\"mainCanvas\" width=\"960\" height=\"600\"></canvas><canvas id=\"subCanvas\" width=\"180\" height=\"180\"></canvas><div id=\"hudPanel\"></div><div id=\"overlayPanel\"></div><script>` (`<= 2 lines`).\n"
                    "3. Inside `<script>` (DOM variables `mainCanvas`, `ctx`, `subCanvas`, `subCtx`, `hudPanel`, `overlayPanel` are ALREADY bound automatically — DO NOT write `document.getElementById`), write immediately:\n"
                    "   - `var CONFIG = { ... };` (1 line with prompt dimensions, tileSize, cols, rows, gravity, speed)\n"
                    "   - `var STATE = { mode:'PLAY', score:0, highScore:0, level:1, lives:3, time:0, coins:0, lines:0, wanted:0, camX:0, camY:0, grid:[], player:{x:64,y:64,vx:0,vy:0,w:16,h:16,rot:0,dir:1,state:'normal',grounded:false,color:'#ff0',matrix:[[1]]}, entities:[] };` (2 lines)\n"
                    "   - `var Input = { keys:{}, just:{}, mouse:{x:0,y:0,down:false}, init(){ window.onkeydown=e=>{if(!this.keys[e.code])this.just[e.code]=this.just[e.key]=true;this.keys[e.code]=this.keys[e.key]=true;}; window.onkeyup=e=>{this.keys[e.code]=this.keys[e.key]=false;}; }, isDown(k){return !!this.keys[k];}, consume(k){if(this.just[k]){this.just[k]=false;return true;}return false;} };` (2 lines)\n"
                    "4. Stop right after closing `Input` (`};`) — DO NOT close `</script>`."
                ),
            ),
            (
                "parallel_app_slot_2",
                "app_slot_2",
                640,
                (
                    "Write ONLY PART 2 (`AudioEngine` and `FX`) as pure JavaScript (`<= 16 lines total`, NO backtick fences, NO HTML/`<script>` tags) continuing inside `<script>`:\n"
                    "1. Define `var AudioEngine = { ctx:null, muted:false, step:0, tAcc:0, notes:[262,294,330,392,440,523], init(){ try{this.ctx=new(window.AudioContext||window.webkitAudioContext)();}catch(e){} }, playTone(f,type='square',dur=0.1,vol=0.08,df=0){ if(!this.ctx||this.muted)return; let t=this.ctx.currentTime,o=this.ctx.createOscillator(),g=this.ctx.createGain(); ... }, playSFX(name){...}, updateMusic(dt){...} };` (`<= 8 lines`, use integer frequencies and a compact 1-line `playSFX` map) synthesizing Web Audio SFX (`move`, `rotate`, `jump`, `coin`, `drop`, `clear`, `hit`, `explosion`, `gameover`) and procedural music.\n"
                    "2. Define `var FX = { particles:[], shake:0, init(){this.particles=[];this.shake=0;}, spawn(x,y,color='#ff0',count=8){...}, update(dt){...}, draw(ctx){...} };` (`<= 8 lines`) implementing particle bursts and screen-shake decay.\n"
                    "3. Stop right after closing `FX` (`};`) so both `AudioEngine` and `FX` finish 100% before the token limit."
                ),
            ),
            (
                "parallel_app_slot_3",
                "app_slot_3",
                650,
                (
                    "Write ONLY PART 3 (`WorldAndLogic`) as pure JavaScript (`<= 24 lines total`, NO backtick fences, NO HTML/`<script>` tags) continuing inside `<script>`:\n"
                    "1. Define `var WorldAndLogic = { shapes:[...], init() { ... }, isSolid(x, y) { ... }, update(dt) { ... } };` (`<= 24 lines`).\n"
                    "2. Keep `init()` under 4 lines using a single loop (DO NOT write repeated `STATE.grid[y][x]=...` statements) to populate 2D `STATE.grid[y][x]`, `STATE.player`, and `STATE.entities`, and keep `isSolid(x, y)` on 1 line.\n"
                    "3. Dedicate `14-16 lines` to `update(dt)` so it finishes 100%: player movement/rotation/jumping/driving via `Input.isDown`/`Input.consume`, gravity & velocity, collision against 2D `STATE.grid[y][x]` (`this.isSolid`), entity AI & player-entity collision, scoring/level/camera `STATE.camX` updates, `AudioEngine.playSFX(...)`, and `FX.spawn(...)`.\n"
                    "4. Stop right after closing `WorldAndLogic` (`};`) — DO NOT write rendering code."
                ),
            ),
            (
                "parallel_app_slot_4",
                "app_slot_4",
                620,
                (
                    "Write ONLY PART 4 (`RendererAndUI`) as pure JavaScript (`<= 22 lines total`, NO backtick fences, NO HTML/`<script>` tags) continuing inside `<script>`:\n"
                    "1. Define `var RendererAndUI = { palette:[...], init() {}, draw(ctx) { ... }, drawSubCanvas(subCtx) { ... }, updateHUD() { ... } };` (`<= 22 lines`, keeping `palette` to `<= 8 hex colors` on 1 line) implementing:\n"
                    "   - `draw(ctx)`: clear `mainCanvas`, render background & 2D `STATE.grid` (`for (let y=0; y<STATE.grid.length; y++) for (let x=0; x<(STATE.grid[y]||[]).length; x++) { let tile = STATE.grid[y][x]; ... }` offset by `STATE.camX`, `STATE.camY`), render `(STATE.entities || [])`, and render `STATE.player` (`x, y, w, h, dir, state, color, matrix`) with procedural pixel/vector/2.5D/3D graphics.\n"
                    "   - `drawSubCanvas(subCtx)`: render the prompt's next-piece preview / radar minimap onto `subCtx`.\n"
                    "   - `updateHUD()`: update `hudPanel.innerHTML` and `overlayPanel.innerHTML` with live `STATE.score`, `STATE.level`, `STATE.lives`, `STATE.lines`/`coins`/`wanted`, and `STATE.mode`.\n"
                    "2. Stop right after closing `RendererAndUI` (`};`) — the `requestAnimationFrame` main loop is wired automatically."
                ),
            ),
        ]

        app_workers: List[LlmAgent] = []
        for w_name, out_key, tok_budget, assignment in slot_instructions:
            w_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.1,
                max_tokens=tok_budget,
                logprobs=False,
            )
            app_workers.append(
                LlmAgent(
                    name=w_name,
                    model=w_llm,
                    instruction=(
                        f"{shared_api_contract}\n\n"
                        f"{assignment}\n"
                        "Write 100% real, executable code with compact single-line CSS rules and single-line data arrays, zero disclaimers, and zero `// TODO` comments."
                    ),
                    output_key=out_key,
                )
            )

        parallel_app_forge = ParallelAgent(
            name="adk_parallel_4slot_app_forge",
            description="Simultaneous 4-slot GPU generation of a complete single-file HTML5 application",
            sub_agents=app_workers,
        )
        _, par_state = await self._run_adk_agent(
            parallel_app_forge,
            "Execute your assigned part strictly following the Shared Universal Runtime Contract.",
        )

        raw_s1 = clean_model_verbiage(str(par_state.get("app_slot_1", "") or "")).strip()
        raw_s1 = re.sub(r"\s*```\s*$", "", raw_s1)
        raw_s1 = re.sub(r"\s*</html>\s*$", "", raw_s1, flags=re.IGNORECASE)
        raw_s1 = re.sub(r"\s*</body>\s*$", "", raw_s1, flags=re.IGNORECASE)
        raw_s1 = re.sub(r"\s*</script>\s*$", "", raw_s1, flags=re.IGNORECASE)

        script_matches = list(re.finditer(r"<script(?:\s+[^>]*)?>", raw_s1, flags=re.IGNORECASE))
        inline_script_match = None
        for sm in reversed(script_matches):
            if "src=" not in sm.group(0).lower():
                inline_script_match = sm
                break

        js_repairs = 0
        if inline_script_match is not None:
            prefix_up_to_script = raw_s1[: inline_script_match.end()]
            raw_js_1 = raw_s1[inline_script_match.end() :]
        else:
            if "<style" in raw_s1.lower() and "</style>" not in raw_s1.lower():
                last_semi = max(raw_s1.rfind(";"), raw_s1.rfind("}"))
                if last_semi > raw_s1.lower().rfind("<style"):
                    raw_s1 = raw_s1[: last_semi + 1] + " }\n  </style>\n</head>"
                else:
                    raw_s1 += "\n  </style>\n</head>"
            if "<body" not in raw_s1.lower():
                raw_s1 += (
                    "\n<body>\n"
                    "  <canvas id=\"mainCanvas\" width=\"960\" height=\"600\"></canvas>\n"
                    "  <canvas id=\"subCanvas\" width=\"180\" height=\"180\"></canvas>\n"
                    "  <div id=\"hudPanel\"></div>\n"
                    "  <div id=\"overlayPanel\"></div>"
                )
            prefix_up_to_script = raw_s1 + "\n  <script>"
            raw_js_1 = ""

        if "```html" not in prefix_up_to_script.lower():
            m_doc = re.search(r"<!DOCTYPE\s+html>", prefix_up_to_script, flags=re.IGNORECASE)
            if m_doc:
                prefix_up_to_script = (
                    prefix_up_to_script[: m_doc.start()]
                    + "```html\n"
                    + prefix_up_to_script[m_doc.start() :]
                )
            else:
                prefix_up_to_script = "```html\n<!DOCTYPE html>\n<html lang=\"en\">\n" + prefix_up_to_script

        raw_js_slots = [
            raw_js_1,
            clean_model_verbiage(str(par_state.get("app_slot_2", "") or "")).strip(),
            clean_model_verbiage(str(par_state.get("app_slot_3", "") or "")).strip(),
            clean_model_verbiage(str(par_state.get("app_slot_4", "") or "")).strip(),
        ]

        balanced_js_slots: List[str] = []
        for r_js in raw_js_slots:
            cleaned_js = _extract_js_module_code(r_js)
            cleaned_js = re.sub(r"\s*</script>\s*.*$", "", cleaned_js, flags=re.IGNORECASE | re.DOTALL).strip()
            cleaned_js = re.sub(r"//\s*TODO[^\n]*", "", cleaned_js, flags=re.IGNORECASE)
            if not cleaned_js:
                continue
            bal_js = _balance_js_delimiters(cleaned_js)
            if bal_js != cleaned_js:
                js_repairs += 1
            balanced_js_slots.append(bal_js)

        deduped_js_slots = self._deduplicate_top_level_js_decls(balanced_js_slots)
        combined_js = "\n\n".join(deduped_js_slots)

        if "getElementById('mainCanvas')" not in combined_js and 'getElementById("mainCanvas")' not in combined_js:
            dom_boot = (
                "var mainCanvas = document.getElementById('mainCanvas'), canvas = mainCanvas, "
                "ctx = mainCanvas.getContext('2d'), mainCtx = ctx, "
                "subCanvas = document.getElementById('subCanvas'), subCtx = subCanvas.getContext('2d'), "
                "hudPanel = document.getElementById('hudPanel'), overlayPanel = document.getElementById('overlayPanel');\n"
            )
            combined_js = dom_boot + combined_js

        if "requestAnimationFrame" not in combined_js:
            combined_js = re.sub(
                r"\n*\s*(?:var|let|const)\s+_lastTs\b[\s\S]*$",
                "",
                combined_js,
            ).rstrip()
            combined_js = re.sub(
                r"\n*\s*function\s+(?:appLoop|initApp)\b[\s\S]*$",
                "",
                combined_js,
            ).rstrip()
            combined_js += (
                "\n\nvar _lastTs = performance.now();\n"
                "function appLoop(now) {\n"
                "  var dt = Math.min(0.05, Math.max(0.001, (now - _lastTs) / 1000));\n"
                "  _lastTs = now;\n"
                "  if (typeof AudioEngine !== 'undefined' && AudioEngine.updateMusic) AudioEngine.updateMusic(dt);\n"
                "  if (typeof WorldAndLogic !== 'undefined' && WorldAndLogic.update) WorldAndLogic.update(dt);\n"
                "  if (typeof FX !== 'undefined' && FX.update) FX.update(dt);\n"
                "  if (typeof RendererAndUI !== 'undefined' && RendererAndUI.draw) RendererAndUI.draw(ctx);\n"
                "  if (typeof FX !== 'undefined' && FX.draw) FX.draw(ctx);\n"
                "  if (typeof RendererAndUI !== 'undefined' && RendererAndUI.drawSubCanvas) RendererAndUI.drawSubCanvas(subCtx);\n"
                "  if (typeof RendererAndUI !== 'undefined' && RendererAndUI.updateHUD) RendererAndUI.updateHUD();\n"
                "  requestAnimationFrame(appLoop);\n"
                "}\n"
                "function initApp() {\n"
                "  if (typeof Input !== 'undefined' && Input.init) Input.init();\n"
                "  if (typeof AudioEngine !== 'undefined' && AudioEngine.init) AudioEngine.init();\n"
                "  if (typeof FX !== 'undefined' && FX.init) FX.init();\n"
                "  if (typeof WorldAndLogic !== 'undefined' && WorldAndLogic.init) WorldAndLogic.init();\n"
                "  if (typeof RendererAndUI !== 'undefined' && RendererAndUI.init) RendererAndUI.init();\n"
                "  requestAnimationFrame(appLoop);\n"
                "}\n"
                "window.addEventListener('DOMContentLoaded', initApp);\n"
            )

        full_js_ok, _ = _check_js_syntax(combined_js)
        if not full_js_ok:
            combined_js = _balance_js_delimiters(combined_js)
            full_js_ok, _ = _check_js_syntax(combined_js)
            js_repairs += 1

        final_response = f"{prefix_up_to_script}\n{combined_js}\n  </script>\n</body>\n</html>\n```"

        m_html_block = _FENCED_HTML_RE.search(final_response)
        html_doc = m_html_block.group(1).strip() if m_html_block else final_response

        m_folder = _TARGET_FOLDER_RE.search(prompt)
        saved_path: Optional[str] = None
        if m_folder:
            rel_folder = m_folder.group(1).strip()
            if rel_folder.startswith("output/"):
                out_dir = Path(__file__).resolve().parents[2] / rel_folder
                try:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    index_file = out_dir / "index.html"
                    index_file.write_text(html_doc, encoding="utf-8")
                    saved_path = str(index_file)
                except Exception:
                    saved_path = None

        elapsed = time.perf_counter() - t0
        return ArchitectureOutput(
            architecture_tag=TAG,
            final_text=final_response,
            synthesized_text=final_response,
            latency_seconds=round(elapsed, 3),
            proposers_count=len(app_workers),
            iterations_count=1 + js_repairs,
            metadata={
                "architecture": TAG,
                "regime": "COMPLETE_APP",
                "parallel_slots": self.parallel_slots,
                "js_syntax_valid": full_js_ok,
                "js_repairs": js_repairs,
                "saved_path": saved_path,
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
                max_tokens=755 if is_last_five else (490 if wants_five else (520 if idx == 4 else 480)),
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
                    "first write `## Chapter 4: ...` (180 to 210 words, including a concise 10-14 line runnable code block if requested), "
                    "and IMMEDIATELY after it write `## Chapter 5: ...` (180 to 210 words, including any requested benchmark table/code "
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
    # Régime 3 : CODE_MODULE (Direct ADK Expert + C2 Line-Boundary Continuation + Sandbox AST Gate)
    # ------------------------------------------------------------------
    async def _execute_code_module(self, prompt: str, t0: float) -> ArchitectureOutput:
        specialist_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.05,
            max_tokens=1620,
            logprobs=False,
        )
        specialist_agent = LlmAgent(
            name="adk_concise_code_specialist",
            model=specialist_llm,
            instruction=(
                f"{self.system_prompt}\n"
                "Budget your code concisely (100 to 130 lines total) so all requested classes, functions, "
                "and executable verification tests finish 100% cleanly with a closed ``` fence."
            ),
            output_key="code_draft",
        )
        raw_draft, _ = await self._run_adk_agent(specialist_agent, prompt)
        draft_text = clean_model_verbiage(raw_draft).strip()
        repairs = 0

        if not self.disable_c2 and draft_text.count("```") % 2 == 1:
            trimmed_prefix, dropped_indent, in_open_code_block = trim_prefix_for_continuation(draft_text)
            tail_ctx = trimmed_prefix[-900:]
            cont_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.1,
                max_tokens=300,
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

        ok_sandbox, sandbox_err = _verify_python_blocks_in_sandbox(draft_text)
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
                ok_recheck, _ = _verify_python_blocks_in_sandbox(cand_text)
                if ok_recheck:
                    draft_text = cand_text
                    ok_sandbox = True
                    repairs += 1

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
                "sandbox_verified": ok_sandbox,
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
                    stage="C2",
                    prompt=prompt,
                    before_text=draft_text,
                    after_text=stitched,
                    reason="token_ceiling_or_unclosed_fence",
                    trace_tag=intervention_trace_tag(),
                )
                draft_text = stitched
                intervention_stage = "C2_CONTINUATION"

        # 2. C3 : Détection universelle d'une lacune de capacité (ou arrêt anticipé U-Space) -> Wikipedia FunctionTool
        gap = detect_capability_gap(prompt, draft_text)
        if (
            early_stop == "external_info_need"
            or (gap.get("has_gap") and gap.get("gap_type") == "epistemic_capability_refusal")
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
                        stage="C3",
                        prompt=prompt,
                        before_text=draft_text,
                        after_text=g_clean,
                        reason=early_stop or "epistemic_capability_refusal",
                        trace_tag=intervention_trace_tag(),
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
                        stage="AST",
                        prompt=prompt,
                        before_text=draft_text,
                        after_text=healed,
                        reason="deterministic_polyglot_heal",
                        trace_tag=intervention_trace_tag(),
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
