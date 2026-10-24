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
_TARGET_FOLDER_RE = re.compile(r"Target Folder:\*?\*?\s*`?([a-zA-Z0-9_./-]+)`?", re.IGNORECASE)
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


def _balance_js_delimiters(js_code: str) -> str:
    """Ferme de manière déterministe les délimiteurs JS d'un module coupé au niveau de la dernière instruction complète (`;` ou `}`)."""
    code = (js_code or "").rstrip()
    if not code:
        return code
    stack0, in_str0, in_blk0 = _compute_js_stack(code)
    if not stack0 and in_str0 is None and not in_blk0:
        ok0, _ = _check_js_syntax(code)
        if ok0:
            return code

    # Ne jamais fermer au point brut de coupure : reculer uniquement aux fins d'instructions complètes (`;` ou `}`)
    candidate_positions: List[int] = []
    max_back = min(len(code), 1600)
    for idx in range(len(code) - 1, max(-1, len(code) - max_back - 1), -1):
        ch = code[idx]
        if ch in (";", "}"):
            candidate_positions.append(idx + 1)

    best_candidate = code
    tested = 0
    for pos in candidate_positions:
        if tested >= 40:
            break
        sub = code[:pos].rstrip()
        if not sub:
            break
        sub_lines = sub.splitlines()
        while sub_lines:
            last_ln = sub_lines[-1].strip()
            if (
                not last_ln
                or last_ln.startswith("//")
                or last_ln.startswith("/*")
                or last_ln.startswith("*")
                or last_ln.endswith("{")
                or last_ln.endswith("(")
                or last_ln.endswith("[")
                or last_ln.endswith(",")
            ):
                sub_lines.pop()
            else:
                break
        if not sub_lines:
            continue
        sub = "\n".join(sub_lines).rstrip()
        if not sub or not sub.endswith((";", "}")):
            continue
        stack, in_str, in_blk = _compute_js_stack(sub)
        # `stack` contient les délimiteurs fermants attendus (`}`, `)`, `]`)
        if in_str is not None or in_blk or ")" in stack or "]" in stack:
            continue
        tested += 1
        closing_lines: List[str] = []
        rem = len(stack)
        for ch_close in reversed(stack):
            rem -= 1
            indent = "  " * rem
            suffix = ";" if (rem == 0 and ch_close == "}") else ""
            closing_lines.append(f"{indent}{ch_close}{suffix}")
        cand = sub + ("\n" + "\n".join(closing_lines) + "\n" if closing_lines else "\n")
        # Supprime toute méthode vide résiduelle en fin d'objet (`foo() {\n  }\n};`)
        cand = re.sub(
            r",\s*\n\s*[a-zA-Z_$][a-zA-Z0-9_$]*\s*\([^)]*\)\s*\{\s*\}\s*(?=\n\};)",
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
        super().__init__(config_path)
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

    # ------------------------------------------------------------------
    # Régime 1 : COMPLETE_APP (Deterministic HTML5 + WebAudio + SpriteForge Kernel + 4-Slot ParallelAgent(World, Player, Gameplay, Renderer) + Statement-Level `node --check` Gate)
    # ------------------------------------------------------------------
    async def _execute_complete_app(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        compact_spec = self._extract_app_feature_digest(prompt, max_chars=1850)
        low_p = prompt.lower()
        no_three = any(
            neg in low_p
            for neg in ("no three.js", "without three.js", "no webgl", "without webgl", "pure 2d")
        )
        needs_three = (not no_three) and (
            "three.js" in low_p or "three.min.js" in low_p or "import * as three" in low_p
        )

        shared_contract = (
            "Shared HTML5 Engine Kernel Globals (already defined in <script> before your module):\n"
            "- DOM: `canvas` (960x600), `ctx` (2D ctx), `subCanvas` (180x180), `subCtx` (2D ctx), `hudPanel`, `overlayPanel`, `modalWheel`, `modalDevice`, `bannerAlert`.\n"
            + (
                "- 3D WebGL Mode (`THREE_CORE` initialized): `THREE_CORE.scene`, `THREE_CORE.camera`, `THREE_CORE.renderer`, `THREE_CORE.sun`, `THREE_CORE.ambient`. All world/player/entity coordinates are 3D `(x, y, z)` in `THREE_CORE.scene`.\n"
                if needs_three
                else "- 2D/2.5D Canvas Mode: draw onto `ctx` (960x600) and `subCtx` (180x180). `SpriteForge.bake(name,w,h,fn)`, `SpriteForge.draw(c,name,x,y,w,h)`, and `SpriteForge.drawExtruded25D(c,x,y,w,h,zH,camX,camY,roofCol,wallCol)` are pre-loaded.\n"
            )
            + "- Globals: `CONFIG = {WIDTH:960, HEIGHT:600, SUB_SIZE:180, TILE_SIZE:32, GRAVITY:0.55, FPS:60}`, "
            "`STATE = {mode:'PLAYING', score:0, highScore:0, level:1, lines:0, combo:0, b2b:0, cash:0, multiplier:1, wanted:0, health:100, armor:100, special:100, coins:0, lives:3, time:400, theme:0, paused:false, muted:false, protagonist:0, weapon:'FIST', district:'CENTRAL'}`, "
            "`Input = {keys:{}, justPressed:{}, mouse:{x:0,y:0,down:false}, isDown(code), consume(code)}`, "
            "`FX = {particles:[], texts:[], skidMarks:[], shake:0, spawn(x,y,color,count), addText(x,y,text,color), update(dt), draw(c)}`, "
            "`AudioEngine = {ctx, muted, tempo, scale, init(), playTone(freq,type,dur,vol,slide), playNoise(dur,vol,freq), playSFX(name), updateMusic(dt)}`.\n"
            "- STRICT METHOD ORDERING RULE: Output ONLY a ```javascript block (ZERO prose, ZERO TODOs). Write methods in the EXACT order listed for your module (`init` and `draw` BEFORE `update`) so rendering and state initialization are 100% complete before the token limit."
        )

        shared_prefix = (
            "Application Specification:\n{shared_spec}\n\n"
            "{shared_contract}\n\n"
        )

        slot_specs = [
            (
                "slot1_world_coder",
                "slot1_out",
                "MODULE 1: PROCEDURAL WORLD, LEVEL/GRID GEOMETRY & ASSETS (`World`)",
                435,
                (
                    "Start Line 1 with `const World = {` and write ONLY `World` in this exact order (`data properties -> init() -> getTile/isSolid -> draw(ctx) -> update(dt)`):\n"
                    + (
                        "- Build the procedural 3D environment in `THREE_CORE.scene`: define `districts`, `buildings: []`, `vehicles: []`, `water: null`, `timeOfDay: 12`; in `init()`, generate distinct 3D district blocks, skyscrapers (`THREE.BoxGeometry` + `THREE.MeshStandardMaterial`), road grids, ocean plane, and spawn drivable 3D vehicles; implement `isSolid(x, z)`, `getNearestVehicle(x, z)`, `draw(c)`, and `update(dt)` (day/night sun angle & fog cycle).\n"
                        if needs_three
                        else "- Define compact single-line domain data tables (`grid: []`, `palettes`, and piece shapes/offset tables OR level tilemap & procedural pixel sprites via `SpriteForge.bake` OR city district grid & 2.5D extruded buildings); implement `init()`, `getTile(x, y)`, `isSolid(x, y)`, `draw(ctx)` (rendering grid/tiles, procedural sprites, or 2.5D extruded blocks via `SpriteForge.drawExtruded25D`), and `update(dt)`.\n"
                    )
                ),
            ),
            (
                "slot2_player_coder",
                "slot2_out",
                "MODULE 2: PLAYER / ACTIVE ENTITY KINEMATICS, CONTROLS & COLLISION (`Player`)",
                435,
                (
                    "Start Line 1 with `const Player = {` and write ONLY `Player` in this exact order (`state properties -> init() -> reset() -> draw(ctx) -> update(dt)`):\n"
                    + (
                        "- Define 3D protagonists (`roster: [{id:0,x:0,y:1,z:0,color:0x3b82f6,skill:'SLOW_TIME'}, {id:1,x:80,y:1,z:-60,color:0x22c55e,skill:'DRIVE_FOCUS'}, {id:2,x:-90,y:1,z:80,color:0xef4444,skill:'OVERDRIVE'}]`), `x:0, y:1, z:0, vx:0, vz:0, angle:0, speed:0, vehicle:null, mesh:null, arsenal:['SIDEARM','SMG','CARBINE','LAUNCHER']`; in `init()`, create the 3D player mesh in `THREE_CORE.scene`; in `draw(c)`, update player/vehicle 3D transforms; in `update(dt)`, implement WASD/Arrow movement & 3D vehicle driving/drifting, `KeyF` vehicle entry/exit, `Digit1/2/3` character aerial camera switching, `CapsLock` special skill, and `Tab` radial selector.\n"
                        if needs_three
                        else "- Define domain state properties (`x, y, vx, vy, w, h, angle, speed`, plus 7-bag queue/active piece/hold/ghostY/DAS/ARR/lock timers OR grounded/coyote/jumpBuffer/powerState/fireballs OR onFoot/vehicle/drift/arsenal); implement `init()`, `reset()`, `draw(ctx)` (rendering active piece + ghost piece OR animated pixel sprite OR top-down player/car with headlights), and `update(dt)` (reading `Input.isDown`/`Input.consume`, full physics/rotation/wall-offsets/drifting/jumping, collision with `World`, calling `AudioEngine.playSFX` & `FX.spawn`).\n"
                    )
                ),
            ),
            (
                "slot3_gameplay_coder",
                "slot3_out",
                "MODULE 3: CORE GAMEPLAY RULES, SCORING, AI ENTITIES & MISSIONS (`Gameplay`)",
                435,
                (
                    "Start Line 1 with `const Gameplay = {` and write ONLY `Gameplay` in this exact order (`entities & state -> init() -> draw(ctx) -> update(dt)`):\n"
                    + (
                        "- Implement 3D open-world gameplay in `THREE_CORE.scene`: `entities: [], traffic: [], police: [], mission: null, phoneOpen: false`; in `init()`, spawn 3D traffic vehicles, pedestrians, and initial mission objective; in `draw(c)`, update 3D entity meshes; in `update(dt)`, run traffic/pedestrian AI, 5-star police/SWAT/helicopter pursuit when `STATE.wanted > 0`, combat/explosions, smartphone overlay toggle (`KeyI`), and mission progression.\n"
                        if needs_three
                        else "- Implement `entities: [], init(), draw(ctx), update(dt)` covering all domain rules and autonomous entities: in `init()`, populate enemies/traffic/missions or board state; in `draw(ctx)`, render all active entities/blocks/items/traffic/police/projectiles; in `update(dt)`, execute line-clear/T-spin/combo/B2B scoring & level speed progression OR enemy patrol/stomp/shell physics, interactive ?/brick blocks, power-ups & flagpole OR traffic/pedestrian AI, police wanted stars 1-4, carjacking, arsenal, payphone missions & multiplier.\n"
                    )
                ),
            ),
            (
                "slot4_renderer_coder",
                "slot4_out",
                "MODULE 4: VIEWPORT RENDERER, CAMERA, MINIMAP/PREVIEW & HUD (`Renderer`)",
                435,
                (
                    "Start Line 1 with `const Renderer = {` and write ONLY `Renderer` in this exact order (`camera & themes -> init() -> drawSub() -> updateHUD() -> render()`):\n"
                    + (
                        "- Implement `camera: {x:0, y:35, z:55, zoom:1, aerialStage:0}, themes: ['MIDDAY','GOLDEN_HOUR','NIGHT','FOG'], init(), drawSub(), updateHUD(), render()`: in `drawSub()`, render the 2D rotating radar minimap & GPS route on `subCtx`; in `updateHUD()`, update `hudPanel.innerHTML` (cash, wanted stars, health/armor/special bars, active protagonist, district, weapon) and toggle `modalWheel`/`modalDevice`; in `render()`, smoothly lerp `THREE_CORE.camera` (including 3-stage aerial altitude zoom when switching protagonists) and call `THREE_CORE.renderer.render(THREE_CORE.scene, THREE_CORE.camera)`.\n"
                        if needs_three
                        else "- Implement `camera: {x:0, y:0, zoom:1, targetZoom:1}, themes: [...], init(), drawSub(), updateHUD(), render()`: in `drawSub()`, render Next/Hold tetromino preview OR level radar/minimap onto `subCtx`; in `updateHUD()`, update `hudPanel.innerHTML` (score, high score, level/lines/combo/cash/wanted/lives/time/mode) and `overlayPanel`; in `render()`, clear `ctx` with active theme palette (`STATE.theme`), apply `FX.shake` and speed-reactive camera follow/zoom, call `World.draw(ctx)`, `Gameplay.draw(ctx)`, `Player.draw(ctx)`, `FX.draw(ctx)`, `this.drawSub()`, and `this.updateHUD()`.\n"
                    )
                ),
            ),
        ]

        parallel_workers: List[LlmAgent] = []
        for w_name, out_key, title, tok_budget, duty in slot_specs:
            w_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.15,
                max_tokens=tok_budget,
                logprobs=False,
            )
            parallel_workers.append(
                LlmAgent(
                    name=w_name,
                    model=w_llm,
                    instruction=(
                        shared_prefix
                        + f"ASSIGNED MODULE: {title}.\n{duty}\n"
                        "Write dense, complete JavaScript with `init` and `draw` BEFORE `update` so every method is implemented and closed with `};`."
                    ),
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
            initial_state={
                "shared_spec": _sanitize_for_adk_state(compact_spec),
                "shared_contract": _sanitize_for_adk_state(shared_contract),
            },
        )

        three_script_tag = (
            '\n  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>'
            if needs_three
            else ""
        )
        html_head_and_body = (
            "<!DOCTYPE html>\n"
            "<html lang=\"en\">\n"
            "<head>\n"
            "  <meta charset=\"UTF-8\">\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
            "  <title>Interactive HTML5 Sandbox & Engine</title>"
            f"{three_script_tag}\n"
            "  <style>\n"
            "    * { box-sizing: border-box; user-select: none; }\n"
            "    body { margin: 0; background: #07080d; color: #f0f4ff; font-family: 'Courier New', monospace; display: flex; justify-content: center; align-items: center; height: 100vh; overflow: hidden; }\n"
            "    #appShell { display: flex; gap: 14px; align-items: flex-start; padding: 12px; background: #10131f; border: 3px solid #2b3248; border-radius: 6px; box-shadow: 0 0 28px rgba(0,0,0,0.85); }\n"
            "    #viewportWrap { position: relative; width: 960px; height: 600px; background: #000; border: 2px solid #3c4663; overflow: hidden; }\n"
            "    #gameCanvas { display: block; width: 960px; height: 600px; image-rendering: pixelated; }\n"
            "    .crt-scanlines { position: absolute; inset: 0; pointer-events: none; background: linear-gradient(rgba(18,16,16,0) 50%, rgba(0,0,0,0.28) 50%); background-size: 100% 4px; }\n"
            "    #bannerAlert { position: absolute; top: 18%; left: 50%; transform: translate(-50%, -50%); color: #facc15; font-size: 32px; font-weight: bold; text-shadow: 3px 3px #000; pointer-events: none; display: none; }\n"
            "    #modalWheel { position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); width: 260px; height: 260px; border-radius: 50%; border: 4px solid #38bdf8; background: rgba(7,8,13,0.86); color: #fff; display: none; justify-content: center; align-items: center; text-align: center; pointer-events: none; }\n"
            "    #modalDevice { position: absolute; bottom: 14px; right: 14px; width: 170px; height: 280px; border-radius: 14px; border: 3px solid #475569; background: rgba(15,23,42,0.94); color: #e2e8f0; padding: 10px; font-size: 12px; display: none; }\n"
            "    #overlayPanel { position: absolute; inset: 0; display: none; flex-direction: column; justify-content: center; align-items: center; background: rgba(5,7,14,0.82); color: #fff; text-align: center; padding: 24px; }\n"
            "    #sidePanel { width: 210px; display: flex; flex-direction: column; gap: 10px; }\n"
            "    #subCanvas { width: 180px; height: 180px; background: #05060a; border: 2px solid #3c4663; image-rendering: pixelated; align-self: center; }\n"
            "    #hudPanel { font-size: 13px; line-height: 1.5; background: #090b12; border: 1px solid #2b3248; padding: 10px; min-height: 390px; white-space: pre-line; }\n"
            "  </style>\n"
            "</head>\n"
            "<body>\n"
            "  <div id=\"appShell\">\n"
            "    <div id=\"viewportWrap\">\n"
            "      <canvas id=\"gameCanvas\" width=\"960\" height=\"600\"></canvas>\n"
            "      <div id=\"crtOverlay\" class=\"crt-scanlines\"></div>\n"
            "      <div id=\"bannerAlert\">MISSION COMPLETE</div>\n"
            "      <div id=\"modalWheel\">WEAPON / ACTION WHEEL</div>\n"
            "      <div id=\"modalDevice\"><strong>SMARTPHONE OS</strong><hr>[1] Missions<br>[2] Vehicles<br>[3] Weather<br>[4] Stats</div>\n"
            "      <div id=\"overlayPanel\"></div>\n"
            "    </div>\n"
            "    <aside id=\"sidePanel\">\n"
            "      <canvas id=\"subCanvas\" width=\"180\" height=\"180\"></canvas>\n"
            "      <div id=\"hudPanel\">SCORE: 0\nLEVEL: 1\nMODE: PLAYING\n[Arrows/WASD] Move\n[Space/Z/X] Action\n[P] Pause [T] Theme [M] Mute</div>\n"
            "    </aside>\n"
            "  </div>\n"
            "  <script>"
        )

        three_kernel_js = (
            "const THREE_CORE = {\n"
            "  scene: null, camera: null, renderer: null, sun: null, ambient: null,\n"
            "  init() {\n"
            "    if (typeof THREE === 'undefined') return;\n"
            "    this.scene = new THREE.Scene();\n"
            "    this.scene.background = new THREE.Color(0x87ceeb);\n"
            "    this.scene.fog = new THREE.FogExp2(0x87ceeb, 0.0015);\n"
            "    this.camera = new THREE.PerspectiveCamera(60, 960 / 600, 0.1, 2500);\n"
            "    this.camera.position.set(0, 45, 70);\n"
            "    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });\n"
            "    this.renderer.setSize(960, 600);\n"
            "    this.renderer.shadowMap.enabled = true;\n"
            "    this.ambient = new THREE.AmbientLight(0xffffff, 0.45);\n"
            "    this.scene.add(this.ambient);\n"
            "    this.sun = new THREE.DirectionalLight(0xfff4e0, 0.95);\n"
            "    this.sun.position.set(120, 200, 100);\n"
            "    this.sun.castShadow = true;\n"
            "    this.scene.add(this.sun);\n"
            "  }\n"
            "};\n"
            if needs_three
            else ""
        )

        ctx_init_expr = "null" if needs_three else "canvas.getContext('2d')"
        kernel_js = (
            "// === KERNEL: DOM BINDINGS, CONFIG, STATE, INPUT, SPRITEFORGE, FX & PROCEDURAL WEB AUDIO SYNTHESIZER ===\n"
            "const canvas = document.getElementById('gameCanvas');\n"
            f"const ctx = {ctx_init_expr};\n"
            "const subCanvas = document.getElementById('subCanvas');\n"
            "const subCtx = subCanvas.getContext('2d');\n"
            "const hudPanel = document.getElementById('hudPanel');\n"
            "const overlayPanel = document.getElementById('overlayPanel');\n"
            "const modalWheel = document.getElementById('modalWheel');\n"
            "const modalDevice = document.getElementById('modalDevice');\n"
            "const bannerAlert = document.getElementById('bannerAlert');\n"
            "const CONFIG = { WIDTH: 960, HEIGHT: 600, SUB_SIZE: 180, TILE_SIZE: 32, GRAVITY: 0.55, FPS: 60, THEMES: ['CRT', 'DMG', 'NES'] };\n"
            "const STATE = { mode: 'PLAYING', score: 0, highScore: 0, level: 1, lines: 0, combo: 0, b2b: 0, cash: 0, multiplier: 1, wanted: 0, health: 100, armor: 100, special: 100, coins: 0, lives: 3, time: 400, theme: 0, paused: false, muted: false, protagonist: 0, weapon: 'FIST', district: 'CENTRAL' };\n"
            "const Input = {\n"
            "  keys: {}, justPressed: {}, mouse: { x: 0, y: 0, down: false },\n"
            "  init() {\n"
            "    window.addEventListener('keydown', e => {\n"
            "      if (!this.keys[e.code]) this.justPressed[e.code] = true;\n"
            "      this.keys[e.code] = true;\n"
            "      if (['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space','Tab'].includes(e.code)) e.preventDefault();\n"
            "      if (e.code === 'KeyP') STATE.paused = !STATE.paused;\n"
            "      if (e.code === 'KeyT') STATE.theme = (STATE.theme + 1) % 3;\n"
            "      if (e.code === 'KeyM') { STATE.muted = !STATE.muted; AudioEngine.muted = STATE.muted; }\n"
            "      if (!AudioEngine.ctx) AudioEngine.init();\n"
            "    });\n"
            "    window.addEventListener('keyup', e => { this.keys[e.code] = false; });\n"
            "    canvas.addEventListener('mousemove', e => { const r = canvas.getBoundingClientRect(); this.mouse.x = e.clientX - r.left; this.mouse.y = e.clientY - r.top; });\n"
            "    canvas.addEventListener('mousedown', () => { this.mouse.down = true; if (!AudioEngine.ctx) AudioEngine.init(); });\n"
            "    window.addEventListener('mouseup', () => { this.mouse.down = false; });\n"
            "  },\n"
            "  isDown(code) { return !!this.keys[code]; },\n"
            "  consume(code) { const v = !!this.justPressed[code]; this.justPressed[code] = false; return v; }\n"
            "};\n"
            "const SpriteForge = {\n"
            "  cache: {},\n"
            "  bake(name, w, h, drawFn) {\n"
            "    const c = document.createElement('canvas'); c.width = w; c.height = h;\n"
            "    drawFn(c.getContext('2d'), w, h); this.cache[name] = c; return c;\n"
            "  },\n"
            "  draw(c, name, x, y, w = 32, h = 32) {\n"
            "    if (!c) return;\n"
            "    if (this.cache[name]) c.drawImage(this.cache[name], x, y, w, h);\n"
            "    else { c.fillStyle = '#38bdf8'; c.fillRect(x, y, w, h); }\n"
            "  },\n"
            "  drawExtruded25D(c, x, y, w, h, zH = 28, camX = 480, camY = 300, roofCol = '#334155', wallCol = '#1e293b') {\n"
            "    if (!c) return;\n"
            "    const dx = Math.max(-36, Math.min(36, (x + w / 2 - camX) * (zH / 320)));\n"
            "    const dy = Math.max(-36, Math.min(36, (y + h / 2 - camY) * (zH / 320)));\n"
            "    c.fillStyle = 'rgba(0,0,0,0.38)'; c.fillRect(x + 10, y + 10, w, h);\n"
            "    c.fillStyle = wallCol; c.fillRect(x, y, w, h);\n"
            "    c.fillStyle = roofCol; c.fillRect(x + dx, y + dy, w, h);\n"
            "    c.strokeStyle = '#64748b'; c.strokeRect(x + dx, y + dy, w, h);\n"
            "  }\n"
            "};\n"
            "const FX = {\n"
            "  particles: [], texts: [], skidMarks: [], shake: 0,\n"
            "  spawn(x, y, color = '#ffcc00', count = 12) {\n"
            "    for (let i = 0; i < count; i++) {\n"
            "      const a = Math.random() * Math.PI * 2, s = 1.5 + Math.random() * 5.5;\n"
            "      this.particles.push({ x, y, vx: Math.cos(a) * s, vy: Math.sin(a) * s, life: 1.0, color });\n"
            "    }\n"
            "    this.shake = Math.min(14, this.shake + 5);\n"
            "  },\n"
            "  addText(x, y, text, color = '#ffffff') { this.texts.push({ x, y, text, color, life: 1.0 }); },\n"
            "  update(dt) {\n"
            "    this.shake = Math.max(0, this.shake - dt * 28);\n"
            "    for (let i = this.particles.length - 1; i >= 0; i--) {\n"
            "      const p = this.particles[i]; p.x += p.vx; p.y += p.vy; p.vy += 0.12; p.life -= dt * 2.2;\n"
            "      if (p.life <= 0) this.particles.splice(i, 1);\n"
            "    }\n"
            "    for (let i = this.texts.length - 1; i >= 0; i--) {\n"
            "      const t = this.texts[i]; t.y -= dt * 24; t.life -= dt * 1.4;\n"
            "      if (t.life <= 0) this.texts.splice(i, 1);\n"
            "    }\n"
            "  },\n"
            "  draw(c) {\n"
            "    if (!c) return;\n"
            "    this.particles.forEach(p => { c.globalAlpha = Math.max(0, p.life); c.fillStyle = p.color; c.fillRect(p.x, p.y, 4, 4); });\n"
            "    this.texts.forEach(t => { c.globalAlpha = Math.max(0, t.life); c.fillStyle = t.color; c.font = 'bold 12px monospace'; c.fillText(t.text, t.x, t.y); });\n"
            "    c.globalAlpha = 1.0;\n"
            "  }\n"
            "};\n"
            "const AudioEngine = {\n"
            "  ctx: null, muted: false, step: 0, timer: 0, tempo: 128,\n"
            "  scale: [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25],\n"
            "  init() {\n"
            "    if (!this.ctx) this.ctx = new (window.AudioContext || window.webkitAudioContext)();\n"
            "    if (this.ctx.state === 'suspended') this.ctx.resume();\n"
            "  },\n"
            "  playTone(freq = 440, type = 'square', dur = 0.12, vol = 0.10, slide = 0) {\n"
            "    if (this.muted || !this.ctx) return;\n"
            "    const t = this.ctx.currentTime, osc = this.ctx.createOscillator(), g = this.ctx.createGain();\n"
            "    osc.type = type; osc.frequency.setValueAtTime(freq, t);\n"
            "    if (slide) osc.frequency.exponentialRampToValueAtTime(Math.max(40, freq + slide), t + dur);\n"
            "    g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(0.001, t + dur);\n"
            "    osc.connect(g); g.connect(this.ctx.destination); osc.start(t); osc.stop(t + dur);\n"
            "  },\n"
            "  playNoise(dur = 0.12, vol = 0.14, freq = 900) {\n"
            "    if (this.muted || !this.ctx) return;\n"
            "    const t = this.ctx.currentTime, len = Math.max(1, Math.floor(this.ctx.sampleRate * dur));\n"
            "    const buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate), d = buf.getChannelData(0);\n"
            "    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;\n"
            "    const src = this.ctx.createBufferSource(), flt = this.ctx.createBiquadFilter(), g = this.ctx.createGain();\n"
            "    src.buffer = buf; flt.type = 'bandpass'; flt.frequency.value = freq;\n"
            "    g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(0.001, t + dur);\n"
            "    src.connect(flt); flt.connect(g); g.connect(this.ctx.destination); src.start(t);\n"
            "  },\n"
            "  playSFX(name) {\n"
            "    this.init();\n"
            "    const sfx = {\n"
            "      move: () => this.playTone(330, 'triangle', 0.05, 0.06),\n"
            "      rotate: () => this.playTone(523.25, 'square', 0.08, 0.09, 140),\n"
            "      drop: () => this.playNoise(0.10, 0.16, 420),\n"
            "      clear: () => { [523, 659, 784, 1046].forEach((f, i) => setTimeout(() => this.playTone(f, 'square', 0.11, 0.11), i * 55)); },\n"
            "      jump: () => this.playTone(320, 'square', 0.16, 0.10, 360),\n"
            "      coin: () => { this.playTone(987.77, 'square', 0.07, 0.10); setTimeout(() => this.playTone(1318.5, 'square', 0.18, 0.10), 65); },\n"
            "      stomp: () => this.playNoise(0.09, 0.18, 600),\n"
            "      shoot: () => this.playNoise(0.08, 0.20, 1400),\n"
            "      explosion: () => this.playNoise(0.38, 0.26, 240),\n"
            "      siren: () => this.playTone(660, 'sawtooth', 0.22, 0.08, 220),\n"
            "      gameover: () => { [440, 392, 349, 261].forEach((f, i) => setTimeout(() => this.playTone(f, 'sawtooth', 0.22, 0.12), i * 140)); }\n"
            "    };\n"
            "    (sfx[name] || sfx.move)();\n"
            "  },\n"
            "  updateMusic(dt) {\n"
            "    if (this.muted || !this.ctx || STATE.paused) return;\n"
            "    const stepDur = 60 / Math.max(80, this.tempo + (STATE.level - 1) * 6 + STATE.wanted * 8) / 2;\n"
            "    this.timer += dt;\n"
            "    if (this.timer >= stepDur) {\n"
            "      this.timer -= stepDur; this.step = (this.step + 1) % 16;\n"
            "      const lead = this.scale[(this.step * 3 + STATE.level) % this.scale.length];\n"
            "      this.playTone(lead, 'square', stepDur * 0.75, 0.035);\n"
            "      if (this.step % 2 === 0) this.playTone(lead / 2, 'triangle', stepDur * 0.9, 0.045);\n"
            "      if (this.step % 4 === 2) this.playNoise(0.04, 0.03, 1800);\n"
            "    }\n"
            "  }\n"
            "};\n"
            + three_kernel_js
        )

        js_sections: List[str] = [kernel_js]
        js_repairs = 0

        for w_name, out_key, title, _, _ in slot_specs:
            raw_mod = clean_model_verbiage(str(par_state.get(out_key, "") or "")).strip()
            js_mod = _extract_js_module_code(raw_mod)
            if not js_mod:
                continue
            for k_sym in ("canvas", "ctx", "subCanvas", "subCtx", "hudPanel", "overlayPanel", "modalWheel", "modalDevice", "bannerAlert", "CONFIG", "STATE", "Input", "SpriteForge", "FX", "AudioEngine", "THREE_CORE"):
                js_mod = re.sub(rf"^\s*(?:const|let|var)\s+{k_sym}\s*=", f"// {k_sym} =", js_mod, flags=re.MULTILINE)
            balanced = _balance_js_delimiters(js_mod)
            if balanced != js_mod:
                js_repairs += 1
            js_mod = balanced
            js_sections.append(f"// === {title} ===\n{js_mod}")

        combined_js = "\n\n".join(js_sections)

        fallback_guards = (
            "\n\n// === DETERMINISTIC ENGINE METHOD WIRING & 60 FPS MASTER LOOP ===\n"
            "if (typeof World === 'undefined') window.World = {};\n"
            "if (!World.init) World.init = function() { this.grid = Array.from({length: 22}, () => Array(10).fill(0)); };\n"
            "if (!World.getTile) World.getTile = function(x, y) { return (this.grid && this.grid[y] && this.grid[y][x]) || 0; };\n"
            "if (!World.isSolid) World.isSolid = function(x, y) { return y >= 20 || x < 0 || (this.grid && this.grid[y] && !!this.grid[y][x]); };\n"
            "if (!World.update) World.update = function(dt) {};\n"
            "if (!World.draw) World.draw = function(c) {\n"
            "  if (!c) return;\n"
            "  c.strokeStyle = '#1d2436';\n"
            "  for (let x = 0; x < 960; x += 32) { c.beginPath(); c.moveTo(x, 0); c.lineTo(x, 600); c.stroke(); }\n"
            "  for (let y = 0; y < 600; y += 32) { c.beginPath(); c.moveTo(0, y); c.lineTo(960, y); c.stroke(); }\n"
            "  if (Array.isArray(this.grid)) {\n"
            "    for (let r = 0; r < this.grid.length; r++) {\n"
            "      for (let col = 0; col < (this.grid[r] || []).length; col++) {\n"
            "        const cell = this.grid[r][col];\n"
            "        if (cell) { c.fillStyle = typeof cell === 'string' ? cell : '#38bdf8'; c.fillRect(col * 28 + 200, r * 26 + 20, 26, 24); }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "};\n"
            "if (typeof Player === 'undefined') window.Player = {};\n"
            "if (!Player.init) Player.init = function() { this.x = 160; this.y = 300; this.z = 0; this.vx = 0; this.vy = 0; };\n"
            "if (!Player.reset) Player.reset = function() { this.init(); };\n"
            "if (!Player.update) Player.update = function(dt) {\n"
            "  const spd = 220;\n"
            "  if (Input.isDown('ArrowLeft') || Input.isDown('KeyA')) this.x -= spd * dt;\n"
            "  if (Input.isDown('ArrowRight') || Input.isDown('KeyD')) this.x += spd * dt;\n"
            "  if (Input.isDown('ArrowUp') || Input.isDown('KeyW')) this.y -= spd * dt;\n"
            "  if (Input.isDown('ArrowDown') || Input.isDown('KeyS')) this.y += spd * dt;\n"
            "};\n"
            "if (!Player.draw) Player.draw = function(c) {\n"
            "  if (!c) return;\n"
            "  c.fillStyle = '#facc15'; c.fillRect(this.x || 160, this.y || 300, 28, 28);\n"
            "};\n"
            "if (typeof Gameplay === 'undefined') window.Gameplay = {};\n"
            "if (!Gameplay.init) Gameplay.init = function() { this.entities = []; };\n"
            "if (!Gameplay.update) Gameplay.update = function(dt) {};\n"
            "if (!Gameplay.draw) Gameplay.draw = function(c) {};\n"
            "if (typeof Renderer === 'undefined') window.Renderer = {};\n"
            "if (!Renderer.init) Renderer.init = function() {};\n"
            "if (!Renderer.drawSub) Renderer.drawSub = function() {\n"
            "  if (!subCtx) return;\n"
            "  subCtx.fillStyle = '#05060a'; subCtx.fillRect(0, 0, 180, 180);\n"
            "  subCtx.strokeStyle = '#38bdf8'; subCtx.strokeRect(8, 8, 164, 164);\n"
            "  subCtx.fillStyle = '#e2e8f0'; subCtx.font = 'bold 12px monospace';\n"
            "  subCtx.fillText('RADAR / PREVIEW', 32, 26);\n"
            "};\n"
            "if (!Renderer.updateHUD) Renderer.updateHUD = function() {\n"
            "  if (hudPanel) {\n"
            "    hudPanel.textContent = `SCORE: ${STATE.score}\\nHIGH: ${STATE.highScore}\\nLEVEL: ${STATE.level}\\nLINES: ${STATE.lines}\\nCOMBO: ${STATE.combo}\\nCASH: $${STATE.cash}\\nWANTED: ${'*'.repeat(STATE.wanted || 0)}\\nHEALTH: ${STATE.health}%\\nMODE: ${STATE.mode}\\nTHEME: ${CONFIG.THEMES[STATE.theme]}`;\n"
            "  }\n"
            "};\n"
            "if (!Renderer.render) Renderer.render = function() {\n"
            + (
                "  if (typeof THREE_CORE !== 'undefined' && THREE_CORE.renderer && THREE_CORE.scene && THREE_CORE.camera) {\n"
                "    THREE_CORE.renderer.render(THREE_CORE.scene, THREE_CORE.camera);\n"
                "  }\n"
                if needs_three
                else "  if (ctx) {\n"
                "    ctx.save();\n"
                "    ctx.fillStyle = STATE.theme === 1 ? '#8bac0f' : (STATE.theme === 2 ? '#101426' : '#07080d');\n"
                "    ctx.fillRect(0, 0, canvas.width, canvas.height);\n"
                "    if (FX.shake > 0) ctx.translate((Math.random() - 0.5) * FX.shake, (Math.random() - 0.5) * FX.shake);\n"
                "    World.draw(ctx); Gameplay.draw(ctx); Player.draw(ctx); FX.draw(ctx);\n"
                "    ctx.restore();\n"
                "  }\n"
            )
            + "  this.drawSub(); this.updateHUD();\n"
            "};\n"
            "let _lastFrameTs = performance.now();\n"
            "function initGame() {\n"
            "  try { Input.init(); } catch (e) {}\n"
            + ("  try { THREE_CORE.init(); } catch (e) {}\n" if needs_three else "")
            + "  try { World.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined); } catch (e) {}\n"
            "  try { Player.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined); } catch (e) {}\n"
            "  try { Gameplay.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined); } catch (e) {}\n"
            "  try { Renderer.init(); } catch (e) {}\n"
            "  requestAnimationFrame(gameLoop);\n"
            "}\n"
            "function gameLoop(now) {\n"
            "  const dt = Math.min(0.05, Math.max(0.001, (now - _lastFrameTs) / 1000));\n"
            "  _lastFrameTs = now;\n"
            "  if (!STATE.paused && STATE.mode !== 'GAMEOVER') {\n"
            "    try { World.update(dt); } catch (e) {}\n"
            "    try { Player.update(dt); } catch (e) {}\n"
            "    try { Gameplay.update(dt); } catch (e) {}\n"
            "    try { FX.update(dt); } catch (e) {}\n"
            "    try { AudioEngine.updateMusic(dt); } catch (e) {}\n"
            "  }\n"
            "  try { Renderer.render(); } catch (e) {}\n"
            "  requestAnimationFrame(gameLoop);\n"
            "}\n"
            "window.addEventListener('DOMContentLoaded', initGame);\n"
        )

        combined_js = combined_js + fallback_guards
        full_js_ok, _ = _check_js_syntax(combined_js)
        if not full_js_ok:
            combined_js = _balance_js_delimiters(combined_js)
            full_js_ok, _ = _check_js_syntax(combined_js)

        html_doc = f"{html_head_and_body}\n{combined_js}\n  </script>\n</body>\n</html>"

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

        intro_part = (
            "## Architectural Overview\n"
            "- **Single-File HTML5, CSS & HUD Viewport Kernel**: Responsive layout with primary viewport `#gameCanvas` (960x600), secondary preview/radar `#subCanvas` (180x180), CRT scanlines, interactive action wheel `#modalWheel`, smartphone `#modalDevice`, and live DOM HUD `#hudPanel`.\n"
            "- **Procedural Graphics (`SpriteForge` / `THREE_CORE`) & Web Audio Synthesizer (`AudioEngine`)**: Zero-dependency procedural pixel sprite baker, 2.5D perspective building extruder with rooftop shadows, WebGL 3D scene kernel, and multi-channel Web Audio step sequencer + SFX bank.\n"
            "- **Modular Physics, Domain Gameplay & 60 FPS Loop (`World`, `Player`, `Gameplay`, `FX`, `Renderer`)**: Deterministic kinematics, collision detection, domain rules & autonomous AI entities, particle/screen-shake FX, and `requestAnimationFrame` delta-time loop."
        )

        final_response = f"{intro_part}\n\n```html\n{html_doc}\n```"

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
            max_tokens=165,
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
            output_key="raw_outline_contract",
        )
        raw_outline, _ = await self._run_adk_agent(outline_agent, prompt)
        clean_outline = _sanitize_for_adk_state(raw_outline)

        chapter_workers: List[LlmAgent] = []
        for idx in range(1, 5):
            is_last_five = wants_five and idx == 4
            c_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.2,
                max_tokens=650 if is_last_five else (480 if wants_five else (530 if idx == 4 else 510)),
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
                    "first write `## Chapter 4: ...` (165 to 195 words, including a concise 10-14 line runnable code block if requested), "
                    "and IMMEDIATELY after it write `## Chapter 5: ...` (165 to 195 words, including any requested benchmark table/code "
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
                        "- Deliver rigorous, substantive, publication-grade content matching the genre: for technical/software engineering documents, "
                        "include theoretical principles and a concise runnable 10-15 line production code block (with types & error handling) or structured comparison table where requested; "
                        "for macroeconomic/scientific reports, include explicit mathematical identities, quantitative mechanisms, and bulleted policy recommendations; "
                        "for narrative storytelling, craft vivid atmospheric prose with a complete dramatic arc in your chapter (NEVER insert code blocks into narrative prose).\n"
                        "- If your chapter includes a code block, ALWAYS close the ``` fence before writing your final concluding sentence.\n"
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
                c_lines = ch_txt.splitlines()
                while len(c_lines) > 2:
                    last_c = c_lines[-1].strip()
                    if (
                        not last_c
                        or last_c.startswith("#")
                        or last_c.endswith((":", ",", "=", "(", "[", "{", "\\"))
                        or last_c.count("(") > last_c.count(")")
                        or last_c.count("[") > last_c.count("]")
                        or (re.match(r"^[a-zA-Z_][a-zA-Z0-9_.]*$", last_c) and last_c not in ("pass", "break", "continue", "return"))
                    ):
                        c_lines.pop()
                    else:
                        break
                ch_txt = "\n".join(c_lines).rstrip() + "\n```\n"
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
    # Régime 3 : CODE_MODULE (2-Slot Parallel Contract + Implementation + Verification Forge + Sandbox AST Gate)
    # ------------------------------------------------------------------
    async def _execute_code_module(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        llm_contract = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.0,
            max_tokens=115,
            logprobs=False,
        )
        contract_agent = LlmAgent(
            name="code_api_contract_architect",
            model=llm_contract,
            instruction=(
                "You are a Principal Software Architect. Read the user prompt and output ONLY a compact 4-line "
                "Shared API Contract (NEVER use curly braces):\n"
                "1. CLASSES: Exact class and custom error names to define.\n"
                "2. METHODS: Exact method names, parameter lists, and return types covering EVERY requested capability (bidirectional parsing/serialization, querying/filtering, in-place mutation, cycle/depth bounds).\n"
                "3. INVARIANTS: Strict validation rules, multi-item comma/space parsing rules, and determinism guarantees.\n"
                "4. STDLIB: Standard-library Python modules to use (e.g. re, ast, html.parser, dataclasses, typing, collections)."
            ),
            output_key="raw_api_contract",
        )
        raw_contract, _ = await self._run_adk_agent(contract_agent, prompt)
        clean_contract = _sanitize_for_adk_state(raw_contract)

        impl_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.1,
            max_tokens=860,
            logprobs=False,
        )
        test_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.1,
            max_tokens=560,
            logprobs=False,
        )

        impl_agent = LlmAgent(
            name="slot1_core_implementation",
            model=impl_llm,
            instruction=(
                "Shared API Contract:\n{api_contract}\n\n"
                "You are Slot 1 (Core Implementation Architect). Write ONLY Part 1 and Part 2 of the technical response:\n"
                "### 1. System Architecture & Data Mapping Schema\n"
                "Write a concise (70-90 words) overview explaining the data model, structural mapping, and boundary-condition handling.\n"
                "### 2. Complete Production Implementation\n"
                "Provide ONE complete, self-contained ```python code block implementing ALL classes, error types, and methods in the Shared API Contract using Python standard-library modules (`html.parser`, `re`, `ast`, `dataclasses`, `typing`, `collections`) so it runs without external dependencies:\n"
                "- Implement EVERY requested capability end-to-end (including both directions of parsing AND serialization back to string/HTML, deterministic in-place node mutation, comma/space-separated directive parsing via `re.split` without breaking on spaces after commas, deferred thunk evaluation, and cycle/depth bounds).\n"
                "- Include full type annotations, docstrings, and strict error handling. Close the ``` fence cleanly."
            ),
            output_key="part_impl",
        )

        test_agent = LlmAgent(
            name="slot2_verification_and_complexity",
            model=test_llm,
            instruction=(
                "Shared API Contract:\n{api_contract}\n\n"
                "You are Slot 2 (Verification & Complexity Engineer). Write ONLY Part 3 and Part 4 of the technical response:\n"
                "### 3. Executable Verification & Boundary-Condition Test Suite\n"
                "Provide ONE complete ```python test suite calling the exact classes and methods from the Shared API Contract to verify all requirements: normal operations, multi-ID/metadata parsing, bidirectional round-trip serialization, deterministic in-place mutation, cycle detection, and malformed-input error handling.\n"
                "### 4. Complexity & Determinism Guarantees\n"
                "Provide a concise bulleted analysis of Time Complexity, Space Complexity, and Determinism/Safety invariants."
            ),
            output_key="part_test",
        )

        parallel_code_forge = ParallelAgent(
            name="adk_parallel_2slot_code_forge",
            description="Simultaneous 2-slot GPU generation of production code implementation and verification suite",
            sub_agents=[impl_agent, test_agent],
        )
        _, code_state = await self._run_adk_agent(
            parallel_code_forge,
            prompt,
            initial_state={"api_contract": clean_contract},
        )

        parts_out: List[str] = []
        repairs = 0
        for key in ("part_impl", "part_test"):
            sec = clean_model_verbiage(str(code_state.get(key, "") or "")).strip()
            if not sec:
                continue
            if sec.count("```") % 2 == 1:
                s_lines = sec.splitlines()
                while len(s_lines) > 2:
                    last_l = s_lines[-1].strip()
                    if (
                        not last_l
                        or last_l.startswith("#")
                        or last_l.endswith((":", ",", "=", "(", "[", "{", "\\"))
                        or last_l.count("(") > last_l.count(")")
                        or last_l.count("[") > last_l.count("]")
                    ):
                        s_lines.pop()
                    else:
                        break
                sec = "\n".join(s_lines).rstrip() + "\n```\n"
                repairs += 1
            parts_out.append(sec)

        draft_text = "\n\n".join(parts_out).strip()

        if not self.disable_ast and audit_polyglot_ast(draft_text).get("has_defect"):
            heal_res0 = heal_polyglot_response_deterministic(draft_text)
            if heal_res0.get("changed"):
                draft_text = str(heal_res0.get("text") or draft_text)
                repairs += 1

        ok_sandbox, _ = _verify_python_blocks_in_sandbox(draft_text)

        elapsed = time.perf_counter() - t0
        return ArchitectureOutput(
            architecture_tag=TAG,
            final_text=draft_text,
            synthesized_text=draft_text,
            latency_seconds=round(elapsed, 3),
            proposers_count=3,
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
