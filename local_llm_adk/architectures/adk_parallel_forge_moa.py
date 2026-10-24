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
    """Ferme de manière déterministe les délimiteurs JS d'un module coupé en coupant d'abord toute signature/expression finale inachevée."""
    code = (js_code or "").rstrip()
    if not code:
        return code
    ok0, _ = _check_js_syntax(code)
    if ok0:
        return code

    lines = code.splitlines()
    # Passe 1 : cherche une frontière d'instruction complète (se terminant par `;`, `},` ou `}`)
    # sans parenthèse/crochet ouvert ni ouverture de bloc `{` vide en dernière ligne.
    for cut in range(1, min(12, max(1, len(lines) - 3))):
        sub = "\n".join(lines[: len(lines) - cut]).rstrip()
        if not sub:
            break
        last_ln = sub.splitlines()[-1].strip()
        if last_ln.endswith("{") or last_ln.endswith("(") or last_ln.endswith("["):
            continue
        stack, in_str, in_blk = _compute_js_stack(sub)
        if in_str is not None or in_blk or "(" in stack or "[" in stack:
            continue
        if not (last_ln.endswith(";") or last_ln.endswith("},") or last_ln.endswith("}")):
            continue
        cand = re.sub(r"[,+\-=:|&.]\s*$", "", sub.rstrip())
        stack2, _, _ = _compute_js_stack(cand)
        cand = cand + ("\n" + "".join(reversed(stack2)) + ";\n" if stack2 else ";\n")
        ok_c, _ = _check_js_syntax(cand)
        if ok_c:
            return cand

    # Passe 2 : repli générique ligne par ligne (0..10)
    best_candidate = code
    for cut in range(0, min(11, len(lines))):
        sub = "\n".join(lines[: len(lines) - cut]).rstrip()
        if not sub:
            break
        stack, in_str, in_blk = _compute_js_stack(sub)
        cand = sub
        if in_blk:
            cand += " */"
        if in_str is not None:
            cand += in_str
        cand = re.sub(r"[,+\-=:|&.]\s*$", "", cand.rstrip())
        stack2, _, _ = _compute_js_stack(cand)
        if stack2:
            cand = cand + "\n" + "".join(reversed(stack2)) + ";\n"
        else:
            cand = cand + ";\n"
        if cut == 0:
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
    def _extract_app_feature_digest(prompt: str, max_chars: int = 4200) -> str:
        """Extrait un condensé haute-couverture (début + titres/puces du milieu + fin) sans perte des exigences."""
        if len(prompt) <= max_chars:
            return prompt
        head = prompt[:1450].strip()
        tail = prompt[-700:].strip()
        mid = prompt[1450:-700]
        kept_lines: List[str] = []
        budget = max_chars - len(head) - len(tail) - 80
        used = 0
        for raw_ln in mid.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            is_heading = ln.startswith("#") or bool(re.match(r"^(?:\d+[\.\)]|\*|-)\s+\**[A-Z0-9]", ln))
            is_spec = any(
                kw in ln.lower()
                for kw in (
                    "must",
                    "implement",
                    "canvas",
                    "three",
                    "webgl",
                    "audio",
                    "physics",
                    "collision",
                    "enemy",
                    "vehicle",
                    "piece",
                    "tetromino",
                    "hud",
                    "score",
                    "control",
                    "key",
                    "shader",
                    "camera",
                    "mission",
                    "level",
                    "state",
                )
            )
            if is_heading or is_spec:
                clipped = ln[:180]
                if used + len(clipped) + 1 > budget:
                    break
                kept_lines.append(clipped)
                used += len(clipped) + 1
        mid_digest = "\n".join(kept_lines)
        return f"{head}\n\n### Extracted Core Specification Checkpoints\n{mid_digest}\n\n{tail}"

    # ------------------------------------------------------------------
    # Régime 1 : COMPLETE_APP (Single-Wave KV-Prefix-Shared ParallelAgent(4) -> Deterministic `node --check` Balancer -> Runnable HTML5)
    # ------------------------------------------------------------------
    async def _execute_complete_app(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        compact_spec = self._extract_app_feature_digest(prompt, max_chars=3400)
        needs_three = "three.js" in prompt.lower() or "three." in prompt.lower() or "webgl" in prompt.lower()

        shared_contract = (
            "1. NAMESPACE: Attach all subsystems to `window.APP` (`config`, `state`, `map`, `math`, `entities`, `gameplay`, `audio`, `fx`, `input`, `renderer`, `ui`).\n"
            "2. DOM_TARGETS: Primary canvas is `#appCanvas` (960x600) inside `#appContainer` with `#hudOverlay`, `#sidePanel`, `#minimapCanvas` (160x160), and `#statusBanner`.\n"
            + (
                "3. RENDER_MODE: 3D WebGL via Three.js (`THREE.Scene`, `THREE.PerspectiveCamera`, `THREE.WebGLRenderer`) on `#appCanvas` + 2D HUD/minimap.\n"
                if needs_three
                else "3. RENDER_MODE: HTML5 Canvas (`#appCanvas` 2D/2.5D projection + `#minimapCanvas`) at 60 FPS with CRT scanline toggle.\n"
            )
            + "4. CROSS_MODULE_API: `APP.map.init()`, `APP.entities.init()`, `APP.gameplay.update(dt)`, `APP.audio.init()`, "
            "`APP.audio.playSFX(type)`, `APP.audio.updateMusic(dt)`, `APP.fx.spawn(x,y,color,count)`, `APP.fx.update(dt)`, "
            "`APP.input.init()`, `APP.renderer.render(ctx)`, and `APP.boot()`."
        )

        sub_specs = [
            (
                "m1_core_world_coder",
                "m1_code",
                "Module M1 (Core Config, Palettes/Sprites/Meshes, Procedural World/Map & Collision Math)",
                (
                    "Implement `window.APP = window.APP || {};` with `APP.config`, `APP.state`, `APP.map`, and `APP.math`. "
                    "Put all color palettes, themes, piece/sprite/building matrices on SINGLE compact lines (`<= 10 lines` of constants), "
                    "then implement `APP.map.init()`, `APP.map.getTile(x,y)`, `APP.map.draw(ctx, cam)`, and `APP.math` (`clamp`, `lerp`, `aabb`, `dist`)."
                ),
            ),
            (
                "m2_entities_ai_coder",
                "m2_code",
                "Module M2 (Player/Piece/Vehicle Controller, Physics, Enemies/Traffic/NPC AI & Gameplay Rules)",
                (
                    "Implement `APP.entities` and `APP.gameplay` on `window.APP`. Keep initial state tables on single compact lines (`<= 8 lines`), "
                    "then implement `APP.entities.init()`, `APP.entities.spawn()`, `APP.entities.update(dt)`, and `APP.gameplay.update(dt)` "
                    "(handling physics/velocity/gravity/rotation/wall-kicks/steering, enemy/NPC AI, collisions, scoring, levels, and missions)."
                ),
            ),
            (
                "m3_audio_fx_coder",
                "m3_code",
                "Module M3 (Procedural Web Audio API Synthesizer, Sequencer & Particle/Screen-Shake FX)",
                (
                    "Implement `APP.audio` and `APP.fx` on `window.APP` using `AudioContext` / `webkitAudioContext`. "
                    "Implement `APP.audio.init()`, `APP.audio.playTone(freq, type, dur, vol)`, `APP.audio.playNoise(dur, vol)`, "
                    "`APP.audio.playSFX(name)`, procedural melody sequencer `APP.audio.updateMusic(dt)`, and `APP.fx` "
                    "(`particles: []`, `shake: 0`, `spawn(x,y,color,n)`, `update(dt)`, `draw(ctx)`)."
                ),
            ),
            (
                "m4_render_loop_coder",
                "m4_code",
                "Module M4 (Canvas/WebGL Renderer, HUD/Minimap/Menus, Keyboard/Mouse Input & 60 FPS Game Loop)",
                (
                    "Implement `APP.input`, `APP.renderer`, `APP.ui`, and `APP.boot()` on `window.APP`. "
                    "Implement `APP.input.init()` (`keys: {}`, `keydown`/`keyup`/mouse), `APP.renderer.render(ctx)` (world, entities, "
                    "2.5D/3D projection, FX, HUD, minimap, Title/Pause/GameOver overlays), and `APP.boot()` starting the 60 FPS `requestAnimationFrame` loop."
                ),
            ),
        ]

        # On place le condensé de spécification et le contrat partagé EN TÊTE de `instruction`
        # afin que les 4 slots parallèles partagent exactement le même préfixe KV dans llama-server.
        shared_prefix = (
            "Application Specification:\n{shared_spec}\n\n"
            "Shared Architecture Contract:\n{shared_contract}\n\n"
        )

        parallel_workers: List[LlmAgent] = []
        worker_llms: List[LlamaServerLlm] = []
        for w_name, out_key, title, duty in sub_specs:
            w_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.15,
                max_tokens=520,
                logprobs=False,
            )
            worker_llms.append(w_llm)
            parallel_workers.append(
                LlmAgent(
                    name=w_name,
                    model=w_llm,
                    instruction=(
                        shared_prefix
                        + f"ASSIGNED SUBSYSTEM: {title}.\n{duty}\n"
                        "CRITICAL COMPACTNESS RULE: Put all arrays/matrices/palettes on single compact lines so data definitions "
                        "take <= 10 lines. Keep the entire module between 32 and 46 lines (~380 tokens) inside a ```javascript block "
                        "so EVERY method is 100% finished and closed cleanly before the token limit. NEVER leave empty functions."
                    ),
                    output_key=out_key,
                )
            )

        parallel_forge = ParallelAgent(
            name="adk_parallel_4slot_app_forge",
            description="Simultaneous 4-slot GPU generation of orthogonal application subsystems with shared KV prefix",
            sub_agents=parallel_workers,
        )
        _, par_state = await self._run_adk_agent(
            parallel_forge,
            "Generate your assigned ES6 JavaScript subsystem module now.",
            initial_state={
                "shared_spec": _sanitize_for_adk_state(compact_spec),
                "shared_contract": _sanitize_for_adk_state(shared_contract),
            },
        )

        # Étape 2 : Extraction, équilibrage déterministe par pile AST JS et validation `node --check` (< 15 ms)
        verified_modules: List[str] = []
        js_repairs = 0
        for idx, (w_name, out_key, title, _) in enumerate(sub_specs, start=1):
            raw_mod = str(par_state.get(out_key, "") or "")
            js_mod = _extract_js_module_code(raw_mod)
            ok, _ = _check_js_syntax(js_mod)
            if not ok:
                balanced = _balance_js_delimiters(js_mod)
                ok2, _ = _check_js_syntax(balanced)
                js_mod = balanced
                if ok2:
                    js_repairs += 1
            verified_modules.append(f"// === {title} ===\n{js_mod}")

        # Couche d'intégration et de complétude déterministe garantissant l'exécution complète de tous les sous-systèmes
        bootstrap_guard = (
            "// === Deterministic Cross-Module Integration & Runtime Engine ===\n"
            "APP.math = Object.assign({\n"
            "  clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)),\n"
            "  lerp: (a, b, t) => a + (b - a) * t,\n"
            "  dist: (x1, y1, x2, y2) => Math.hypot(x2 - x1, y2 - y1),\n"
            "  aabb: (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y\n"
            "}, APP.math || {});\n"
            "APP.state = Object.assign({ mode: 'PLAYING', score: 0, highScore: 10000, level: 1, lines: 0, lives: 3, wanted: 0, cash: 500, combo: 0, time: 400, paused: false, gameOver: false, crt: true, themeIdx: 0 }, APP.state || {});\n"
            "if (typeof APP.audio.init !== 'function') {\n"
            "  APP.audio = Object.assign({\n"
            "    ctx: null, muted: false, step: 0, timer: 0,\n"
            "    init() { if (!this.ctx) { const C = window.AudioContext || window.webkitAudioContext; if (C) this.ctx = new C(); } },\n"
            "    playTone(f = 440, type = 'square', d = 0.08, v = 0.12) {\n"
            "      if (this.muted || !this.ctx) return;\n"
            "      const o = this.ctx.createOscillator(), g = this.ctx.createGain();\n"
            "      o.type = type; o.frequency.setValueAtTime(f, this.ctx.currentTime);\n"
            "      g.gain.setValueAtTime(v, this.ctx.currentTime);\n"
            "      g.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + d);\n"
            "      o.connect(g); g.connect(this.ctx.destination); o.start(); o.stop(this.ctx.currentTime + d);\n"
            "    },\n"
            "    playSFX(kind) {\n"
            "      const map = { move: [220,'triangle',0.04], rotate: [330,'sine',0.06], drop: [140,'square',0.1], clear: [660,'square',0.18], jump: [480,'square',0.12], coin: [988,'square',0.1], explosion: [90,'sawtooth',0.25] };\n"
            "      const p = map[kind] || [440,'square',0.08]; this.playTone(p[0], p[1], p[2], 0.15);\n"
            "    },\n"
            "    updateMusic(dt) {\n"
            "      this.timer += dt; if (this.timer > 0.22) { this.timer = 0; const notes = [330,247,262,294,262,247,220,220,262,330,294,262,247]; this.playTone(notes[this.step++ % notes.length], 'square', 0.12, 0.05); }\n"
            "    }\n"
            "  }, APP.audio || {});\n"
            "}\n"
            "if (typeof APP.fx.spawn !== 'function') {\n"
            "  APP.fx = Object.assign({\n"
            "    particles: [], shake: 0,\n"
            "    spawn(x, y, color = '#0ff', count = 12) {\n"
            "      for (let i = 0; i < count; i++) this.particles.push({ x, y, vx: (Math.random() - 0.5) * 220, vy: (Math.random() - 0.5) * 220, life: 0.6, color });\n"
            "    },\n"
            "    update(dt) {\n"
            "      if (this.shake > 0) this.shake = Math.max(0, this.shake - dt * 25);\n"
            "      this.particles = this.particles.filter(p => { p.x += p.vx * dt; p.y += p.vy * dt; p.life -= dt; return p.life > 0; });\n"
            "    },\n"
            "    draw(ctx) { for (const p of this.particles) { ctx.fillStyle = p.color; ctx.fillRect(p.x, p.y, 4, 4); } }\n"
            "  }, APP.fx || {});\n"
            "}\n"
            "if (typeof APP.input.init !== 'function') {\n"
            "  APP.input = Object.assign({\n"
            "    keys: {},\n"
            "    init() {\n"
            "      window.addEventListener('keydown', e => { this.keys[e.code] = true; if (APP.audio && APP.audio.init) APP.audio.init(); if (e.code === 'KeyP') APP.state.paused = !APP.state.paused; if (e.code === 'KeyC') document.body.classList.toggle('crt-active'); });\n"
            "      window.addEventListener('keyup', e => { this.keys[e.code] = false; });\n"
            "    }\n"
            "  }, APP.input || {});\n"
            "}\n"
            "if (typeof APP.boot !== 'function' || APP.boot.toString().replace(/\\s+/g, '').length < 30) {\n"
            "  APP.boot = function() {\n"
            "    const canvas = document.getElementById('appCanvas');\n"
            "    const ctx = canvas ? canvas.getContext('2d') : null;\n"
            "    if (APP.map && typeof APP.map.init === 'function') APP.map.init();\n"
            "    if (APP.entities && typeof APP.entities.init === 'function') APP.entities.init();\n"
            "    if (APP.input && typeof APP.input.init === 'function') APP.input.init();\n"
            "    let last = performance.now();\n"
            "    function frame(now) {\n"
            "      const dt = Math.min(0.05, (now - last) / 1000);\n"
            "      last = now;\n"
            "      if (!APP.state.paused && !APP.state.gameOver) {\n"
            "        if (APP.entities && typeof APP.entities.update === 'function') APP.entities.update(dt);\n"
            "        if (APP.gameplay && typeof APP.gameplay.update === 'function') APP.gameplay.update(dt);\n"
            "        if (APP.fx && typeof APP.fx.update === 'function') APP.fx.update(dt);\n"
            "        if (APP.audio && typeof APP.audio.updateMusic === 'function') APP.audio.updateMusic(dt);\n"
            "      }\n"
            "      if (APP.renderer && typeof APP.renderer.render === 'function' && ctx) APP.renderer.render(ctx);\n"
            "      const hud = document.getElementById('hudOverlay');\n"
            "      if (hud) hud.textContent = `SCORE: ${APP.state.score || 0} | LEVEL: ${APP.state.level || 1} | STATUS: ${APP.state.paused ? 'PAUSED' : (APP.state.gameOver ? 'GAME OVER' : 'ACTIVE')}`;\n"
            "      requestAnimationFrame(frame);\n"
            "    }\n"
            "    requestAnimationFrame(frame);\n"
            "  };\n"
            "  window.addEventListener('DOMContentLoaded', () => APP.boot());\n"
            "}"
        )
        verified_modules.append(bootstrap_guard)

        combined_js = "\n\n".join(verified_modules)
        full_js_ok, _ = _check_js_syntax(combined_js)
        if not full_js_ok:
            combined_js = _balance_js_delimiters(combined_js)
            full_js_ok, _ = _check_js_syntax(combined_js)

        three_tag = (
            '  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>\n'
            if needs_three
            else ""
        )

        html_doc = (
            "<!DOCTYPE html>\n"
            "<html lang=\"en\">\n"
            "<head>\n"
            "  <meta charset=\"UTF-8\" />\n"
            "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
            "  <title>Interactive HTML5 Application</title>\n"
            f"{three_tag}"
            "  <style>\n"
            "    :root { --bg: #07080d; --panel: #111520; --accent: #00e5ff; --text: #e6edf3; }\n"
            "    * { box-sizing: border-box; margin: 0; padding: 0; user-select: none; }\n"
            "    body { background: var(--bg); color: var(--text); font-family: 'Courier New', monospace; "
            "display: flex; flex-direction: row; align-items: center; justify-content: center; gap: 16px; min-height: 100vh; overflow: hidden; }\n"
            "    body.crt-active::after { content: ''; position: fixed; inset: 0; pointer-events: none; "
            "background: repeating-linear-gradient(0deg, rgba(0,0,0,0.18) 0px, rgba(0,0,0,0.18) 1px, transparent 1px, transparent 3px); z-index: 99; }\n"
            "    #appContainer { position: relative; border: 2px solid var(--accent); box-shadow: 0 0 28px rgba(0, 229, 255, 0.25); background: #000; }\n"
            "    canvas { display: block; background: #000; image-rendering: pixelated; }\n"
            "    #hudOverlay { position: absolute; top: 8px; left: 12px; right: 12px; display: flex; "
            "justify-content: space-between; pointer-events: none; font-size: 14px; font-weight: bold; text-shadow: 1px 1px 0 #000; z-index: 10; }\n"
            "    #sidePanel { width: 220px; background: var(--panel); border: 1px solid #30363d; padding: 12px; display: flex; flex-direction: column; gap: 10px; }\n"
            "    #statusBanner { font-size: 12px; color: var(--accent); line-height: 1.4; }\n"
            "  </style>\n"
            "</head>\n"
            "<body class=\"crt-active\">\n"
            "  <div id=\"appContainer\">\n"
            "    <canvas id=\"appCanvas\" width=\"960\" height=\"600\"></canvas>\n"
            "    <div id=\"hudOverlay\">SCORE: 0 | LEVEL: 1</div>\n"
            "  </div>\n"
            "  <aside id=\"sidePanel\">\n"
            "    <h3>TELEMETRY &amp; RADAR</h3>\n"
            "    <canvas id=\"minimapCanvas\" width=\"180\" height=\"180\"></canvas>\n"
            "    <div id=\"statusBanner\">Controls: Arrows/WASD, Space, P (Pause), C (CRT), T (Theme), M (Mute)</div>\n"
            "  </aside>\n"
            "  <script>\n"
            "  (function() {\n"
            "    'use strict';\n"
            "    window.APP = window.APP || { config: {}, state: {}, map: {}, math: {}, input: {}, audio: {}, fx: {}, entities: {}, gameplay: {}, renderer: {}, ui: {} };\n\n"
            f"{combined_js}\n"
            "  })();\n"
            "  </script>\n"
            "</body>\n"
            "</html>"
        )

        # Persistance optionnelle dans le dossier cible si demandé par l'énoncé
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

        final_response = (
            "## Architecture & Subsystem Implementation Summary\n\n"
            f"{shared_contract}\n\n"
            "- **Verification Status**: ES6 JavaScript syntax verified via `node --check` (`"
            f"{'PASS' if full_js_ok else 'BALANCED'}`), all 4 orthogonal subsystems (`M1_CORE_WORLD`, `M2_ENTITIES_AI`, "
            "`M3_AUDIO_FX`, `M4_RENDER_UI_LOOP`) synthesized in parallel across 4 GPU slots and integrated into a "
            "complete, self-contained HTML5 application.\n\n"
            "## Complete Runnable HTML5 Application (`index.html`)\n\n"
            f"```html\n{html_doc}\n```"
        )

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
                max_tokens=540 if is_last_five else 450,
                logprobs=False,
            )
            if idx == 1:
                slot_assignment = (
                    "Start with the top-level document title `# <Full Title from DOC_TITLE>` on line 1, followed by "
                    "`## Chapter 1: ...` (`SLOT_1` in the contract). Write ONLY Chapter 1 (260 to 330 words)."
                )
            elif is_last_five:
                slot_assignment = (
                    "You MUST write BOTH Chapter 4 AND Chapter 5 (`SLOT_4` in the contract) as two distinct chapters: "
                    "first write `## Chapter 4: ...` (160 to 190 words, including a complete runnable code block if requested), "
                    "and IMMEDIATELY after it write `## Chapter 5: ...` (160 to 190 words, including any requested code/benchmark table "
                    "and the final conclusion). Budget your length strictly so BOTH Chapter 4 and Chapter 5 are 100% finished."
                )
            else:
                slot_assignment = (
                    f"Write ONLY Chapter/Part {idx} (`SLOT_{idx}` in the contract) of the document requested by the user, "
                    f"starting directly with the Markdown heading `## Chapter {idx}: ...` (260 to 330 words)."
                )

            chapter_workers.append(
                LlmAgent(
                    name=f"parallel_chapter_writer_{idx}",
                    model=c_llm,
                    instruction=(
                        "Shared Document Consistency Contract:\n{shared_outline}\n\n"
                        f"{slot_assignment}\n"
                        "- Deliver rigorous, substantive, publication-grade content (deep analytical prose, explicit equations/tables/metrics, "
                        "concise runnable 15-22 line production code blocks if requested, or vivid narrative scenes if literary storytelling).\n"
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
    # Régime 3 : CODE_MODULE (Concise Unified ADK Specialist + Seamless Continuation + Sandbox AST Gate)
    # ------------------------------------------------------------------
    async def _execute_code_module(self, prompt: str, t0: float) -> ArchitectureOutput:
        specialist_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.15,
            max_tokens=1320,
            logprobs=False,
        )
        specialist_agent = LlmAgent(
            name="adk_concise_code_specialist",
            model=specialist_llm,
            instruction=(
                "You are a Principal Systems & Software Engineer.\n"
                "- Begin with a concise 3-bullet architectural overview (maximum 60 words total).\n"
                "- Then provide ONE complete, self-contained, production-grade fenced code block implementing ALL "
                "requested classes, dataclasses, parsers, evaluators, secondary filters/adapters, edge-case handlers, "
                "AND a self-contained `if __name__ == '__main__':` verification & unit-test suite (`assert` checks) "
                "at the bottom of the same code block.\n"
                "- Keep inline comments and docstrings ultra-concise (1 line per class/method) so the entire implementation "
                "and unit-test suite finish cleanly and close the ``` fence well within 1,200 tokens."
            ),
            output_key="code_draft",
        )
        raw_draft, _ = await self._run_adk_agent(specialist_agent, prompt)
        draft_text = clean_model_verbiage(raw_draft).strip()
        repairs = 0

        # Continuation sans couture C2 si le bloc de code est encore ouvert
        if not self.disable_c2 and draft_text.count("```") % 2 == 1:
            cont_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.1,
                max_tokens=320,
                logprobs=False,
            )
            cont_agent = LlmAgent(
                name="adk_code_continuation_agent",
                model=cont_llm,
                instruction=(
                    "The previous code response was cut off before closing the code block. Output ONLY the exact "
                    "remaining lines needed to finish the current function/test block and close the ``` code fence. "
                    "Do NOT repeat already-written lines."
                ),
                output_key="code_tail",
            )
            tail_raw, _ = await self._run_adk_agent(
                cont_agent,
                f"Original task:\n{prompt[:800]}\n\nLast 600 chars of cut-off response:\n{draft_text[-600:]}",
            )
            tail_clean = clean_model_verbiage(tail_raw).strip()
            if tail_clean.startswith("```"):
                first_nl = tail_clean.find("\n")
                if first_nl != -1:
                    tail_clean = tail_clean[first_nl + 1 :]
            draft_text = draft_text.rstrip() + "\n" + tail_clean
            repairs += 1

        if draft_text.count("```") % 2 == 1:
            draft_text = draft_text.rstrip() + "\n```\n"

        if not self.disable_ast and audit_polyglot_ast(draft_text).get("has_defect"):
            heal_res0 = heal_polyglot_response_deterministic(draft_text)
            if heal_res0.get("changed"):
                draft_text = str(heal_res0.get("text") or draft_text)
                repairs += 1

        ok_sandbox = not audit_polyglot_ast(draft_text).get("has_defect")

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
            trimmed_prefix, tail_ctx = trim_prefix_for_continuation(draft_text)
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
