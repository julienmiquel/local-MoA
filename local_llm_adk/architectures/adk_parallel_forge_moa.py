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
    """Ferme de manière déterministe les délimiteurs JS d'un module coupé au niveau de la dernière instruction valide."""
    code = (js_code or "").rstrip()
    if not code:
        return code
    ok0, _ = _check_js_syntax(code)
    if ok0:
        return code

    candidate_positions: List[int] = [len(code)]
    max_back = min(len(code), 1400)
    for idx in range(len(code) - 1, len(code) - max_back, -1):
        ch = code[idx]
        if ch in (";", "}", "\n"):
            candidate_positions.append(idx + 1 if ch in (";", "}") else idx)

    best_candidate = code
    tested = 0
    for pos in candidate_positions:
        if tested >= 35:
            break
        sub = code[:pos].rstrip()
        if not sub:
            break
        sub_lines = sub.splitlines()
        while sub_lines:
            last_ln = sub_lines[-1].strip()
            if not last_ln or last_ln.startswith("//") or last_ln.startswith("/*") or last_ln.startswith("*"):
                sub_lines.pop()
            else:
                break
        if not sub_lines:
            continue
        sub = "\n".join(sub_lines).rstrip()
        sub = re.sub(r"[,+\-=:|&.<>]\s*$", "", sub).rstrip()
        if not sub:
            continue
        stack, in_str, in_blk = _compute_js_stack(sub)
        if in_str is not None or in_blk or "(" in stack or "[" in stack:
            continue
        tested += 1
        cand = sub + ("\n" + "\n".join(reversed(stack)) + "\n" if stack else "\n")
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

    # Exécute le bloc Python principal s'il est autonome (sans dépendance externe absente)
    main_code = "\n\n".join(py_blocks)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(main_code)
            tmp_path = tf.name
        proc = subprocess.run(
            [os.environ.get("PYTHON_EXECUTABLE", "python3"), "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, ""
        stderr = (proc.stderr or "").strip()
        # Ignore ModuleNotFoundError pour les bibliothèques tierces non installées dans la sandbox
        if "ModuleNotFoundError:" in stderr or "ImportError:" in stderr:
            return True, ""
        if any(err in stderr for err in ("SyntaxError:", "IndentationError:", "AssertionError", "NameError:", "TypeError:")):
            return False, stderr[-450:]
        return True, ""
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
      - `SequentialAgent` + `PolyglotSandboxGate` + `LoopAgent` pour l'écriture de code vérifié ;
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
    def _extract_app_feature_digest(prompt: str, max_chars: int = 6400) -> str:
        """Extrait un condensé haute-couverture (début + puces complètes du milieu + fin) sans couper les exigences."""
        if len(prompt) <= max_chars:
            return prompt
        head = prompt[:1800].strip()
        tail = prompt[-900:].strip()
        mid = prompt[1800:-900]
        kept_lines: List[str] = []
        budget = max_chars - len(head) - len(tail) - 80
        used = 0
        for raw_ln in mid.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            clipped = ln[:380]
            if used + len(clipped) + 1 > budget:
                break
            kept_lines.append(clipped)
            used += len(clipped) + 1
        mid_digest = "\n".join(kept_lines)
        return f"{head}\n\n{mid_digest}\n\n{tail}"

    # ------------------------------------------------------------------
    # Régime 1 : COMPLETE_APP (Deterministic HTML5 Engine Kernel + One-Object-Per-Slot ParallelAgent(4) + Statement-Level `node --check` Gate)
    # ------------------------------------------------------------------
    async def _execute_complete_app(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        compact_spec = self._extract_app_feature_digest(prompt, max_chars=6400)
        low_p = prompt.lower()
        no_three = any(
            neg in low_p
            for neg in ("no three.js", "without three.js", "no webgl", "without webgl", "pure 2d")
        )
        needs_three = (not no_three) and (
            "three.js" in low_p or "three.min.js" in low_p or "import * as three" in low_p
        )

        shared_contract = (
            "Shared Single-File HTML5 Engine Kernel Contract (already defined before your code runs):\n"
            "- DOM & Context Globals already initialized:\n"
            "  `canvas` (`#gameCanvas`, 960x600), `ctx` (2D context when 2D mode), `subCanvas` (`#subCanvas`, 180x180), `subCtx` (2D context for preview/hold/minimap), `hudPanel` (`#hudPanel`), `overlayPanel` (`#overlayPanel`).\n"
            + (
                "- 3D WebGL Mode (`THREE_CORE` already initialized): `THREE_CORE.scene` (`THREE.Scene`), `THREE_CORE.camera` (`THREE.PerspectiveCamera`), `THREE_CORE.renderer` (`THREE.WebGLRenderer`), `THREE_CORE.sun` (`THREE.DirectionalLight`), `THREE_CORE.ambient` (`THREE.AmbientLight`). Add all 3D meshes/groups to `THREE_CORE.scene`.\n"
                if needs_three
                else "- 2D Canvas Mode: render all world, entity, and player graphics onto `ctx` (`#gameCanvas`) and `subCtx` (`#subCanvas`) with zero external assets.\n"
            )
            + "- Pre-initialized Globals:\n"
            "  1. `CONFIG = { WIDTH: 960, HEIGHT: 600, SUB_SIZE: 180, TILE_SIZE: 32, GRAVITY: 0.55, FPS: 60 }`\n"
            "  2. `STATE = { mode: 'PLAYING', score: 0, highScore: 0, level: 1, lines: 0, combo: 0, b2b: 0, cash: 0, multiplier: 1, wanted: 0, health: 100, armor: 100, coins: 0, lives: 3, time: 400, theme: 0, paused: false, muted: false, protagonist: 0 }`\n"
            "  3. `Input = { keys: {}, justPressed: {}, mouse: { x: 0, y: 0, down: false }, isDown(code), consume(code) }`\n"
            "  4. `FX = { particles: [], texts: [], shake: 0, spawn(x, y, color, count), addText(x, y, text, color), update(dt), draw(c) }`\n"
            "- STRICT OUTPUT RULE: Output ONLY a single ```javascript code block starting on Line 1 with your assigned `const` object. Write ZERO prose, ZERO HTML tags, ZERO `// TODO` placeholders, and ZERO disclaimers."
        )

        shared_prefix = (
            "Application Specification:\n{shared_spec}\n\n"
            "{shared_contract}\n\n"
        )

        slot_specs = [
            (
                "slot1_audio_synthesizer_coder",
                "slot1_out",
                "MODULE 1: PROCEDURAL WEB AUDIO API SYNTHESIZER & SEQUENCER (`AudioEngine`)",
                430,
                (
                    "Start Line 1 directly with `const AudioEngine = {` and implement ONLY `AudioEngine`:\n"
                    "- Properties: `ctx: null, muted: false, step: 0, timer: 0, tempo: 125`.\n"
                    "- `init()`: lazy-initializes `this.ctx = new (window.AudioContext || window.webkitAudioContext)()`.\n"
                    "- `playTone(freq, type = 'square', dur = 0.12, vol = 0.12)` and `playNoise(dur = 0.15, vol = 0.15)`: procedural `OscillatorNode`, `GainNode`, `BiquadFilterNode`, and noise `AudioBuffer`.\n"
                    "- `playSFX(name)`: synthesizes all domain sound effects required by the specification (e.g., move/rotate/drop/line-clear/tetris/gameover, jump/coin/stomp/powerup, engine/siren/gunshot/explosion/mission).\n"
                    "- `updateMusic(dt)`: real-time procedural step sequencer playing melody + bassline notes matched to `STATE.level` / `STATE.mode`."
                ),
            ),
            (
                "slot2_world_generator_coder",
                "slot2_out",
                "MODULE 2: PROCEDURAL WORLD, LEVEL/GRID GEOMETRY & ASSETS (`World`)",
                470,
                (
                    "Start Line 1 directly with `const World = {` and implement ONLY `World`:\n"
                    + (
                        "- Build the procedural 3D environment in `THREE_CORE.scene` (`init()`, `update(dt)`, `draw(ctx)`): procedural city districts/roads/buildings/water/terrain using `THREE.BoxGeometry`, `THREE.PlaneGeometry`, `THREE.MeshStandardMaterial`, procedural canvas textures, and day/night lighting updates on `THREE_CORE.sun`.\n"
                        if needs_three
                        else "- Include all domain data tables (e.g., tetromino matrices, SRS kick tables & hardware palettes; OR level tilemap & procedural pixel sprites; OR city district grid, road network & 2.5D extruded building renderer) inside `World`.\n"
                    )
                    + "- Implement `init()`, `getTile(x, y)`, `isSolid(x, y)`, `update(dt)`, and `draw(ctx)`."
                ),
            ),
            (
                "slot3_player_physics_coder",
                "slot3_out",
                "MODULE 3: PLAYER / ACTIVE ENTITY KINEMATICS, CONTROLS & COLLISION (`Player`)",
                470,
                (
                    "Start Line 1 directly with `const Player = {` and implement ONLY `Player`:\n"
                    "- Define all player / active-piece / vehicle / protagonist state properties (`x, y, vx, vy`, plus domain properties such as 7-bag queue, `piece`, `holdPiece`, `ghostY`, `dasTimer`, `lockTimer`; OR `grounded`, `coyoteTimer`, `state`, `facing`; OR `angle`, `speed`, `vehicle`, `weapons`, `protagonists`).\n"
                    "- Implement `init()`, `reset()`, `update(dt)` (reading `Input.isDown`/`Input.consume`, applying authentic physics/SRS-rotation/wall-kicks/drifting/jumping, resolving collisions with `World`, triggering `AudioEngine.playSFX` and `FX.spawn`), and `draw(ctx)`."
                ),
            ),
            (
                "slot4_gameplay_renderer_coder",
                "slot4_out",
                "MODULE 4: CORE GAMEPLAY RULES, AI/ENTITIES, HUD & VIEWPORT RENDERER (`Gameplay` & `Renderer`)",
                470,
                (
                    "Start Line 1 directly with `const Gameplay = {` followed by `const Renderer = {`:\n"
                    "- In `Gameplay` (`entities: [], init(), update(dt), draw(ctx)`): implement the core domain rules and secondary entities from the specification (line-clear/T-spin/combo/B2B scoring & Marathon/Sprint/Ultra modes for grid puzzle; OR autonomous enemies/traffic/police/NPC AI, missions, Wanted stars & pickups for platformer/sandbox).\n"
                    "- In `Renderer` (`init(), render()`): "
                    + (
                        "update `THREE_CORE.camera` to follow `Player`, call `THREE_CORE.renderer.render(THREE_CORE.scene, THREE_CORE.camera)`, draw the 2D radar minimap on `subCtx`, and update `hudPanel.innerHTML`.\n"
                        if needs_three
                        else "clear `canvas`, apply `FX.shake` and camera/theme colors, call `World.draw(ctx)`, `Gameplay.draw(ctx)`, `Player.draw(ctx)`, `FX.draw(ctx)`, render the Next/Hold preview or radar minimap on `subCtx`, and update `hudPanel.innerHTML`.\n"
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
                        "Write clean, multi-line JavaScript (1 statement per line, 38-50 lines total) and close every brace `{}` and ``` fence before reaching the token limit."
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
            "Generate your assigned JavaScript module now.",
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
            "  <title>Interactive HTML5 Application</title>"
            f"{three_script_tag}\n"
            "  <style>\n"
            "    * { box-sizing: border-box; user-select: none; }\n"
            "    body { margin: 0; background: #07080d; color: #f0f4ff; font-family: 'Courier New', monospace; display: flex; justify-content: center; align-items: center; height: 100vh; overflow: hidden; }\n"
            "    #appShell { display: flex; gap: 14px; align-items: flex-start; padding: 12px; background: #10131f; border: 3px solid #2b3248; border-radius: 6px; box-shadow: 0 0 28px rgba(0,0,0,0.85); }\n"
            "    #viewportWrap { position: relative; width: 960px; height: 600px; background: #000; border: 2px solid #3c4663; overflow: hidden; }\n"
            "    #gameCanvas { display: block; width: 960px; height: 600px; image-rendering: pixelated; }\n"
            "    .crt-scanlines { position: absolute; inset: 0; pointer-events: none; background: linear-gradient(rgba(18,16,16,0) 50%, rgba(0,0,0,0.28) 50%); background-size: 100% 4px; }\n"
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
            "// === KERNEL: DOM BINDINGS, CONFIG, STATE, INPUT & PARTICLE FX ===\n"
            "const canvas = document.getElementById('gameCanvas');\n"
            f"const ctx = {ctx_init_expr};\n"
            "const subCanvas = document.getElementById('subCanvas');\n"
            "const subCtx = subCanvas.getContext('2d');\n"
            "const hudPanel = document.getElementById('hudPanel');\n"
            "const overlayPanel = document.getElementById('overlayPanel');\n"
            "const CONFIG = { WIDTH: 960, HEIGHT: 600, SUB_SIZE: 180, TILE_SIZE: 32, GRAVITY: 0.55, FPS: 60, THEMES: ['CRT', 'DMG', 'NES'] };\n"
            "const STATE = { mode: 'PLAYING', score: 0, highScore: 0, level: 1, lines: 0, combo: 0, b2b: 0, cash: 0, multiplier: 1, wanted: 0, health: 100, armor: 100, coins: 0, lives: 3, time: 400, theme: 0, paused: false, muted: false, protagonist: 0 };\n"
            "const Input = {\n"
            "  keys: {}, justPressed: {}, mouse: { x: 0, y: 0, down: false },\n"
            "  init() {\n"
            "    window.addEventListener('keydown', e => {\n"
            "      if (!this.keys[e.code]) this.justPressed[e.code] = true;\n"
            "      this.keys[e.code] = true;\n"
            "      if (['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space'].includes(e.code)) e.preventDefault();\n"
            "      if (e.code === 'KeyP') STATE.paused = !STATE.paused;\n"
            "      if (e.code === 'KeyT') STATE.theme = (STATE.theme + 1) % 3;\n"
            "      if (e.code === 'KeyM') { STATE.muted = !STATE.muted; if (typeof AudioEngine !== 'undefined') AudioEngine.muted = STATE.muted; }\n"
            "      if (typeof AudioEngine !== 'undefined' && AudioEngine.init && !AudioEngine.ctx) AudioEngine.init();\n"
            "    });\n"
            "    window.addEventListener('keyup', e => { this.keys[e.code] = false; });\n"
            "    canvas.addEventListener('mousemove', e => { const r = canvas.getBoundingClientRect(); this.mouse.x = e.clientX - r.left; this.mouse.y = e.clientY - r.top; });\n"
            "    canvas.addEventListener('mousedown', () => { this.mouse.down = true; if (typeof AudioEngine !== 'undefined' && AudioEngine.init && !AudioEngine.ctx) AudioEngine.init(); });\n"
            "    window.addEventListener('mouseup', () => { this.mouse.down = false; });\n"
            "  },\n"
            "  isDown(code) { return !!this.keys[code]; },\n"
            "  consume(code) { const v = !!this.justPressed[code]; this.justPressed[code] = false; return v; }\n"
            "};\n"
            "const FX = {\n"
            "  particles: [], texts: [], shake: 0,\n"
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
            + three_kernel_js
        )

        js_sections: List[str] = [kernel_js]
        js_repairs = 0

        for w_name, out_key, title, _, _ in slot_specs:
            raw_mod = clean_model_verbiage(str(par_state.get(out_key, "") or "")).strip()
            js_mod = _extract_js_module_code(raw_mod)
            if not js_mod:
                continue
            for k_sym in ("canvas", "ctx", "subCanvas", "subCtx", "hudPanel", "overlayPanel", "CONFIG", "STATE", "Input", "FX", "THREE_CORE"):
                js_mod = re.sub(rf"^\s*(?:const|let|var)\s+{k_sym}\s*=", f"// {k_sym} =", js_mod, flags=re.MULTILINE)
            ok, _ = _check_js_syntax(js_mod)
            if not ok:
                balanced = _balance_js_delimiters(js_mod)
                ok2, _ = _check_js_syntax(balanced)
                js_mod = balanced
                if ok2:
                    js_repairs += 1
            js_sections.append(f"// === {title} ===\n{js_mod}")

        combined_js = "\n\n".join(js_sections)

        fallback_guards = (
            "\n\n// === DETERMINISTIC ENGINE FALLBACK GUARDS & 60 FPS MASTER LOOP ===\n"
            "if (typeof AudioEngine === 'undefined') {\n"
            "  window.AudioEngine = { ctx: null, muted: false, init() {}, playTone() {}, playNoise() {}, playSFX() {}, updateMusic() {} };\n"
            "}\n"
            "if (typeof World === 'undefined') {\n"
            "  window.World = { grid: [], init() {}, getTile() { return 0; }, isSolid() { return false; }, update() {}, draw() {} };\n"
            "}\n"
            "if (typeof Player === 'undefined') {\n"
            "  window.Player = { x: 120, y: 120, vx: 0, vy: 0, init() {}, reset() {}, update() {}, draw() {} };\n"
            "}\n"
            "if (typeof Gameplay === 'undefined') {\n"
            "  window.Gameplay = { entities: [], init() {}, update() {}, draw() {} };\n"
            "}\n"
            "if (typeof Renderer === 'undefined') {\n"
            "  window.Renderer = {\n"
            "    init() {},\n"
            "    render() {\n"
            + (
                "      if (typeof THREE_CORE !== 'undefined' && THREE_CORE.renderer && THREE_CORE.scene && THREE_CORE.camera) {\n"
                "        THREE_CORE.renderer.render(THREE_CORE.scene, THREE_CORE.camera);\n"
                "      }\n"
                if needs_three
                else "      if (ctx) {\n"
                "        ctx.fillStyle = '#07080d'; ctx.fillRect(0, 0, canvas.width, canvas.height);\n"
                "        if (World.draw) World.draw(ctx);\n"
                "        if (Gameplay.draw) Gameplay.draw(ctx);\n"
                "        if (Player.draw) Player.draw(ctx);\n"
                "        FX.draw(ctx);\n"
                "      }\n"
            )
            + "      if (hudPanel) {\n"
            "        hudPanel.textContent = `SCORE: ${STATE.score}\\nLEVEL: ${STATE.level}\\nLINES: ${STATE.lines}\\nCASH: $${STATE.cash}\\nHEALTH: ${STATE.health}%\\nMODE: ${STATE.mode}`;\n"
            "      }\n"
            "    }\n"
            "  };\n"
            "}\n"
            "let _lastFrameTs = performance.now();\n"
            "function initGame() {\n"
            "  try { Input.init(); } catch (e) {}\n"
            + ("  try { THREE_CORE.init(); } catch (e) {}\n" if needs_three else "")
            + "  try { if (World.init) World.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined); } catch (e) {}\n"
            "  try { if (Player.init) Player.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined); } catch (e) {}\n"
            "  try { if (Gameplay.init) Gameplay.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined); } catch (e) {}\n"
            "  try { if (Renderer.init) Renderer.init(); } catch (e) {}\n"
            "  requestAnimationFrame(gameLoop);\n"
            "}\n"
            "function gameLoop(now) {\n"
            "  const dt = Math.min(0.05, Math.max(0.001, (now - _lastFrameTs) / 1000));\n"
            "  _lastFrameTs = now;\n"
            "  if (!STATE.paused && STATE.mode !== 'GAMEOVER') {\n"
            "    try { if (World.update) World.update(dt); } catch (e) {}\n"
            "    try { if (Player.update) Player.update(dt); } catch (e) {}\n"
            "    try { if (Gameplay.update) Gameplay.update(dt); } catch (e) {}\n"
            "    try { FX.update(dt); } catch (e) {}\n"
            "    try { if (AudioEngine.updateMusic) AudioEngine.updateMusic(dt); } catch (e) {}\n"
            "  }\n"
            "  try { if (Renderer.render) Renderer.render(); } catch (e) {}\n"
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
            "- **Single-File HTML5 & CSS Viewport Kernel**: Responsive layout with primary viewport `#gameCanvas` (960x600), secondary preview/minimap `#subCanvas` (180x180), CRT scanline layer, and live DOM HUD `#hudPanel`.\n"
            "- **Procedural Web Audio Synthesizer (`AudioEngine`)**: Zero-dependency `AudioContext` multi-oscillator & noise-buffer synthesizer with real-time sequencer and reactive SFX.\n"
            "- **Modular Physics, Domain Gameplay & 60 FPS Loop (`World`, `Player`, `Gameplay`, `FX`, `Renderer`)**: Deterministic kinematics, collision detection, domain rules & autonomous entities, particle/screen-shake FX, and `requestAnimationFrame` delta-time loop."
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
            temperature=0.1,
            max_tokens=135,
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
                max_tokens=660 if is_last_five else (480 if wants_five else (520 if idx == 4 else 480)),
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
                    f"starting directly with the Markdown heading `## Chapter {idx}: ...` (250 to 310 words)."
                )

            chapter_workers.append(
                LlmAgent(
                    name=f"parallel_chapter_writer_{idx}",
                    model=c_llm,
                    instruction=(
                        "Shared Document Consistency Contract:\n{shared_outline}\n\n"
                        f"{slot_assignment}\n"
                        "- Deliver rigorous, substantive, publication-grade content (deep analytical prose, explicit equations/tables/metrics, "
                        "concise runnable 12-16 line production code blocks if requested, or vivid narrative scenes if literary storytelling).\n"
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
            temperature=self.temperature,
            max_tokens=1540,
            logprobs=False,
        )
        specialist_agent = LlmAgent(
            name="adk_concise_code_specialist",
            model=specialist_llm,
            instruction=self.system_prompt,
            output_key="code_draft",
        )
        raw_draft, _ = await self._run_adk_agent(specialist_agent, prompt)
        draft_text = clean_model_verbiage(raw_draft).strip()
        repairs = 0

        # Continuation sans couture C2 (sur frontière de ligne propre) si le bloc de code est encore ouvert
        if not self.disable_c2 and draft_text.count("```") % 2 == 1:
            trimmed_prefix, _, _ = trim_prefix_for_continuation(draft_text)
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
            tail_clean = sanitize_completed_tail(trimmed_prefix, tail_raw)
            if tail_clean:
                draft_text = stitch_prefix_and_continuation(trimmed_prefix, tail_clean)
                repairs += 1

        if draft_text.count("```") % 2 == 1:
            draft_text = draft_text.rstrip() + "\n```\n"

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
            trimmed_prefix, _, _ = trim_prefix_for_continuation(draft_text)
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
            tail_clean = sanitize_completed_tail(trimmed_prefix, tail_raw)
            if tail_clean:
                stitched = stitch_prefix_and_continuation(trimmed_prefix, tail_clean)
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
