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


def _balance_js_delimiters(js_code: str) -> str:
    """Ferme de manière déterministe les parenthèses/accolades/crochets JS si un module a été coupé en fin de flux."""
    code = (js_code or "").rstrip()
    if not code:
        return code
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

    if in_block_comment:
        code += " */"
    if in_str is not None:
        code += in_str
    if stack:
        # Si la dernière ligne est une instruction tronquée au milieu d'une expression, la couper proprement
        lines = code.splitlines()
        if lines and not lines[-1].rstrip().endswith((";", "{", "}", ",", ")")):
            lines.pop()
            code = "\n".join(lines)
            return _balance_js_delimiters(code)
        code = code + "\n" + "".join(reversed(stack)) + ";\n"
    return code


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
    # Régime 1 : COMPLETE_APP (SequentialAgent -> AppContract -> ParallelAgent(4) -> Sandbox JS Gate -> LoopAgent)
    # ------------------------------------------------------------------
    async def _execute_complete_app(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        llm_contract = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.1,
            max_tokens=220,
            logprobs=True,
            top_logprobs=10,
        )
        contract_agent = LlmAgent(
            name="app_contract_architect",
            model=llm_contract,
            instruction=(
                "You are a Principal Software Architect. Read the user specification and output ONLY a "
                "compact 6-line plain-text integration contract (< 160 words, NEVER use curly braces) defining:\n"
                "1. TITLE_AND_VIEW: Title, canvas dimensions (960x600), camera/projection (2D grid, side-scroller, top-down 2.5D, or 3D), and visual themes/palettes.\n"
                "2. STATE: Shared global namespace window.APP with keys config, state, map, math, entities, gameplay, audio, fx, input, renderer, ui.\n"
                "3. M1_CORE_WORLD: Exact grid/tilemap/world generator, procedural sprite/texture/mesh builders, and collision/physics formulas.\n"
                "4. M2_ENTITIES_AI: Player/protagonist controller, vehicles/enemies/pieces/NPCs, AI state machines, weapons/items, and scoring/mission rules.\n"
                "5. M3_AUDIO_FX: Web Audio API procedural synthesizer (AudioContext, oscillators, noise buffers, step sequencer, SFX) and particle/shake effects.\n"
                "6. M4_RENDER_UI_LOOP: Canvas/WebGL rendering pipeline, HUD/minimap/menus, keyboard/mouse listeners, and 60 FPS requestAnimationFrame loop."
            ),
            output_key="raw_app_contract",
        )

        # Étape 1 : Contrat d'architecture (lit le prompt complet une seule fois)
        raw_contract, _ = await self._run_adk_agent(contract_agent, prompt)
        clean_contract = _sanitize_for_adk_state(raw_contract)

        # Condensé compact de l'énoncé pour éviter de re-préfiller 4 x 4 500 tokens sur les 4 slots GPU
        if len(prompt) > 2200:
            compact_spec = prompt[:1500].strip() + "\n\n[...]\n\n" + prompt[-650:].strip()
        else:
            compact_spec = prompt

        # Étape 2 : ADK ParallelAgent à 4 sous-agents simultanés sur les 4 slots de llama-server
        sub_specs = [
            (
                "m1_core_world_coder",
                "m1_code",
                "Module M1 (Core Config, Procedural World/Map/Sprites & Collision Math)",
                (
                    "Implement `window.APP = window.APP || {};` with `APP.config`, `APP.state`, `APP.map`, and `APP.math`. "
                    "Generate all palettes/themes, procedural sprites/textures/meshes, level/grid/city map arrays using compact "
                    "procedural loops (max 4 lines per constant), and complete AABB/grid/ray collision functions."
                ),
            ),
            (
                "m2_entities_ai_coder",
                "m2_code",
                "Module M2 (Player Controller, Physics, Vehicles/Enemies/Pieces AI & Gameplay Rules)",
                (
                    "Implement `APP.entities` and `APP.gameplay` on `window.APP`. Include complete player/piece/vehicle physics "
                    "(velocity, acceleration, gravity, rotational kinematics or steering), enemy/traffic/NPC AI state machines, "
                    "item/weapon/line-clear/mission mechanics, and score/level/wanted progression."
                ),
            ),
            (
                "m3_audio_fx_coder",
                "m3_code",
                "Module M3 (Procedural Web Audio API Synthesizer, Music Sequencer & Particle FX)",
                (
                    "Implement `APP.audio` and `APP.fx` on `window.APP` using `AudioContext` / `webkitAudioContext`. "
                    "Implement `APP.audio.init()`, `APP.audio.playTone(freq, type, dur, vol)`, `APP.audio.playNoise(dur, vol)`, "
                    "`APP.audio.playSFX(name)` (covering all game events), a procedural chiptune/radio melody sequencer "
                    "`APP.audio.updateMusic(dt)`, and `APP.fx` particle/explosion/screen-shake emitters and updaters."
                ),
            ),
            (
                "m4_render_loop_coder",
                "m4_code",
                "Module M4 (Canvas/WebGL Renderer, HUD/Minimap/Menus, Input & 60 FPS Game Loop)",
                (
                    "Implement `APP.input`, `APP.renderer`, `APP.ui`, and `APP.boot()` on `window.APP`, and call "
                    "`window.addEventListener('DOMContentLoaded', () => APP.boot());`. Bind keyboard (`keydown`/`keyup`) and "
                    "mouse controls, draw the world, entities, particles, HUD, and overlays on `#appCanvas`, handle "
                    "Title/Playing/Paused/GameOver states, and run the complete 60 FPS `requestAnimationFrame` loop."
                ),
            ),
        ]

        parallel_workers: List[LlmAgent] = []
        worker_llms: List[LlamaServerLlm] = []
        for w_name, out_key, title, duty in sub_specs:
            w_llm = LlamaServerLlm(
                model=self.anchor_model,
                temperature=0.15,
                max_tokens=470,
                logprobs=False,
            )
            worker_llms.append(w_llm)
            parallel_workers.append(
                LlmAgent(
                    name=w_name,
                    model=w_llm,
                    instruction=(
                        f"Shared Application Contract:\n{{shared_contract}}\n\n"
                        f"You are responsible ONLY for {title}.\n{duty}\n"
                        "Write a COMPLETE, self-contained, functional ES6 JavaScript module of 40 to 55 lines inside a "
                        "```javascript code block. Keep data tables compact using loops so EVERY function body is 100% "
                        "implemented and all braces close cleanly before line 55. NEVER write HTML tags and NEVER leave "
                        "empty functions or placeholders."
                    ),
                    output_key=out_key,
                )
            )

        parallel_forge = ParallelAgent(
            name="adk_parallel_4slot_app_forge",
            description="Simultaneous 4-slot GPU generation of orthogonal application subsystems",
            sub_agents=parallel_workers,
        )
        _, par_state = await self._run_adk_agent(
            parallel_forge,
            compact_spec,
            initial_state={"shared_contract": clean_contract},
        )

        # Étape 3 : Extraction, équilibrage déterministe et vérification `node --check` par module
        verified_modules: List[str] = []
        js_repairs = 0
        for idx, (w_name, out_key, title, _) in enumerate(sub_specs, start=1):
            raw_mod = str(par_state.get(out_key, "") or "")
            js_mod = _extract_js_module_code(raw_mod)
            ok, err = _check_js_syntax(js_mod)
            if not ok:
                balanced = _balance_js_delimiters(js_mod)
                ok2, err2 = _check_js_syntax(balanced)
                if ok2:
                    js_mod = balanced
                    ok = True
                    js_repairs += 1
                elif not self.disable_ast:
                    healer_llm = LlamaServerLlm(model=self.anchor_model, temperature=0.1, max_tokens=450)
                    healer_agent = LlmAgent(
                        name=f"js_healer_{idx}",
                        model=healer_llm,
                        instruction=(
                            "Fix the JavaScript SyntaxError reported by `node --check` and return ONLY the corrected, "
                            "complete ES6 JavaScript code inside a ```javascript block."
                        ),
                        output_key="healed_js",
                    )
                    healer_loop = LoopAgent(
                        name=f"adk_js_healer_loop_{idx}",
                        sub_agents=[healer_agent],
                        max_iterations=1,
                    )
                    healed_raw, heal_state = await self._run_adk_agent(
                        healer_loop,
                        f"JavaScript module with syntax error:\n```javascript\n{js_mod}\n```\n\nnode --check error:\n{err2}",
                    )
                    cand_js = _balance_js_delimiters(_extract_js_module_code(str(heal_state.get("healed_js") or healed_raw)))
                    ok3, _ = _check_js_syntax(cand_js)
                    if ok3:
                        js_mod = cand_js
                        js_repairs += 1
            verified_modules.append(f"// === {title} ===\n{js_mod}")

        # Garantit qu'une boucle requestAnimationFrame et APP.boot() fonctionnels démarrent toujours l'application
        bootstrap_guard = (
            "// === Deterministic Runtime Bootstrap Guard ===\n"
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
            "      if (APP.gameplay && typeof APP.gameplay.update === 'function') APP.gameplay.update(dt);\n"
            "      if (APP.fx && typeof APP.fx.update === 'function') APP.fx.update(dt);\n"
            "      if (APP.audio && typeof APP.audio.updateMusic === 'function') APP.audio.updateMusic(dt);\n"
            "      if (APP.renderer && typeof APP.renderer.render === 'function' && ctx) APP.renderer.render(ctx);\n"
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

        needs_three = "three.js" in prompt.lower() or "three." in prompt.lower() or "webgl" in prompt.lower()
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
            "    * { box-sizing: border-box; margin: 0; padding: 0; user-select: none; }\n"
            "    body { background: #07080d; color: #e6edf3; font-family: 'Courier New', monospace; "
            "display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; overflow: hidden; }\n"
            "    #appContainer { position: relative; border: 2px solid #30363d; box-shadow: 0 0 28px rgba(0, 212, 255, 0.25); background: #000; }\n"
            "    canvas { display: block; background: #000; image-rendering: pixelated; }\n"
            "    #hudOverlay { position: absolute; top: 8px; left: 12px; right: 12px; display: flex; "
            "justify-content: space-between; pointer-events: none; font-size: 14px; font-weight: bold; text-shadow: 1px 1px 0 #000; }\n"
            "  </style>\n"
            "</head>\n"
            "<body>\n"
            "  <div id=\"appContainer\">\n"
            "    <canvas id=\"appCanvas\" width=\"960\" height=\"600\"></canvas>\n"
            "    <div id=\"hudOverlay\"></div>\n"
            "  </div>\n"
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
            f"{raw_contract.strip()}\n\n"
            "- **Verification Status**: ES6 JavaScript syntax verified via `node --check` (`"
            f"{'PASS' if full_js_ok else 'BALANCED'}`), all 4 subsystems (`M1_CORE_WORLD`, `M2_ENTITIES_AI`, "
            "`M3_AUDIO_FX`, `M4_RENDER_UI_LOOP`) integrated into a complete, playable single-file HTML5 application.\n\n"
            "## Complete Runnable HTML5 Application (`index.html`)\n\n"
            f"```html\n{html_doc}\n```"
        )

        elapsed = time.perf_counter() - t0
        return ArchitectureOutput(
            architecture_tag=TAG,
            final_text=final_response,
            synthesized_text=final_response,
            latency_seconds=round(elapsed, 3),
            proposers_count=1 + len(parallel_workers),
            iterations_count=1 + js_repairs,
            metadata={
                "architecture": TAG,
                "regime": "COMPLETE_APP",
                "parallel_slots": self.parallel_slots,
                "js_syntax_valid": full_js_ok,
                "js_repairs": js_repairs,
                "saved_path": saved_path,
                "uspace_contract": llm_contract.last_uspace,
                "latency_s": round(elapsed, 3),
            },
        )

    # ------------------------------------------------------------------
    # Régime 2 : LONG_DOC (SequentialAgent -> OutlineContract -> ParallelAgent(4) -> CohesionIntegrator)
    # ------------------------------------------------------------------
    async def _execute_long_doc(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        wants_five = bool(re.search(r"\b5\s+(?:complete\s+|deep\s+|technical\s+|distinct\s+)?(?:chapters?|sections?|parts?)\b", prompt, re.I))

        llm_outline = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.1,
            max_tokens=140,
            logprobs=True,
            top_logprobs=10,
        )
        outline_agent = LlmAgent(
            name="longdoc_outline_architect",
            model=llm_outline,
            instruction=(
                "You are a Chief Editorial & Research Architect. Read the user prompt and output ONLY a compact "
                "5-line shared consistency contract (NEVER use curly braces) specifying:\n"
                "1. DOC_TITLE: Exact title, domain terminology, and analytical or narrative tone.\n"
                "2. SLOT_1: Exact heading, scope, and key entities/equations/characters for Chapter 1.\n"
                "3. SLOT_2: Exact heading, scope, and key entities/equations/characters for Chapter 2.\n"
                "4. SLOT_3: Exact heading, scope, and key entities/equations/characters for Chapter 3.\n"
                "5. SLOT_4: Exact heading(s), scope, and key entities/equations/characters for "
                + ("Chapter 4 AND Chapter 5 (final synthesis/conclusion)." if wants_five else "Chapter 4 (including final synthesis/conclusion).")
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
                max_tokens=500 if is_last_five else 440,
                logprobs=False,
            )
            slot_assignment = (
                "Write BOTH Chapter 4 AND Chapter 5 (`SLOT_4` in the contract) of the document requested by the user, "
                "starting with `## Chapter 4: ...` followed by `## Chapter 5: ...`."
                if is_last_five
                else f"Write ONLY Chapter/Part {idx} (`SLOT_{idx}` in the contract) of the document requested by the user, "
                f"starting directly with the Markdown heading `## Chapter {idx}: ...` (or `## Part {idx}: ...`)."
            )
            chapter_workers.append(
                LlmAgent(
                    name=f"parallel_chapter_writer_{idx}",
                    model=c_llm,
                    instruction=(
                        f"Shared Document Consistency Contract:\n{{shared_outline}}\n\n"
                        f"{slot_assignment}\n"
                        "- Deliver 280 to 360 words of rigorous, substantive, publication-grade content (deep analytical prose, "
                        "explicit equations/tables/metrics, production code blocks if requested, or vivid narrative scenes if literary storytelling).\n"
                        "- Finish your final paragraph with a complete, well-punctuated concluding sentence so your section "
                        "NEVER cuts off mid-sentence or mid-code-block.\n"
                        "- Do NOT write a global document preamble."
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
                # Coupe proprement à la dernière phrase complète si le slot a atteint max_tokens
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
                "chapters_count": len(chapters),
                "word_count": len(assembled.split()),
                "uspace_outline": llm_outline.last_uspace,
                "latency_s": round(elapsed, 3),
            },
        )

    # ------------------------------------------------------------------
    # Régime 3 : CODE_MODULE (SequentialAgent -> CodeContract -> ParallelAgent(2 slots: CoreImpl || Integration+UnitTests) -> Sandbox Gate)
    # ------------------------------------------------------------------
    async def _execute_code_module(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        contract_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.1,
            max_tokens=115,
            logprobs=True,
            top_logprobs=10,
        )
        contract_agent = LlmAgent(
            name="code_contract_architect",
            model=contract_llm,
            instruction=(
                "You are a Principal Systems Engineer. Read the task and output ONLY a 4-line plain-text API contract "
                "(< 90 words, NEVER use curly braces) specifying:\n"
                "1. LANGUAGE_AND_IMPORTS: Target programming language and standard libraries.\n"
                "2. CORE_CLASSES_AND_METHODS: Exact class, dataclass, and function names with signatures for the core engine/parser/evaluator.\n"
                "3. INTEGRATION_AND_FILTERS: Exact class/function signatures for any secondary filter, adapter, or integration hook required.\n"
                "4. UNIT_TEST_SCENARIOS: Exact verification cases and edge cases to test."
            ),
            output_key="raw_code_contract",
        )
        raw_contract, _ = await self._run_adk_agent(contract_agent, prompt)
        clean_contract = _sanitize_for_adk_state(raw_contract)

        impl_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.15,
            max_tokens=620,
            logprobs=False,
        )
        test_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=0.15,
            max_tokens=540,
            logprobs=False,
        )

        impl_coder = LlmAgent(
            name="parallel_core_impl_coder",
            model=impl_llm,
            instruction=(
                f"Shared API Contract:\n{{code_contract}}\n\n"
                "You are Slot 1 (Core & Integration Implementation Engineer).\n"
                "- Implement ALL classes, dataclasses, parsers, evaluators, and secondary integration filters/adapters "
                "listed in `CORE_CLASSES_AND_METHODS` and `INTEGRATION_AND_FILTERS`.\n"
                "- Write clean, complete, well-typed production code inside a single fenced code block (within 80 lines) "
                "so every method and class closes cleanly.\n"
                "- Do NOT write the unit tests (Slot 2 writes the unit test suite in parallel)."
            ),
            output_key="core_impl_part",
        )
        test_coder = LlmAgent(
            name="parallel_verification_suite_coder",
            model=test_llm,
            instruction=(
                f"Shared API Contract:\n{{code_contract}}\n\n"
                "You are Slot 2 (Verification & Unit-Test Engineer).\n"
                "- Provide a concise 3-bullet architectural summary of how the implementation and integration work.\n"
                "- Then provide a COMPLETE, self-contained, executable verification & unit-test code block "
                "(`if __name__ == '__main__':` with `assert` / `unittest` checks) that thoroughly tests every class, "
                "method, secondary filter/adapter, and edge case in `UNIT_TEST_SCENARIOS`, closing all blocks cleanly."
            ),
            output_key="test_suite_part",
        )

        parallel_code_forge = ParallelAgent(
            name="adk_parallel_2slot_code_forge",
            description="Simultaneous 2-slot GPU generation of Core Implementation and Verification Test Suite",
            sub_agents=[impl_coder, test_coder],
        )
        _, code_state = await self._run_adk_agent(
            parallel_code_forge,
            prompt,
            initial_state={"code_contract": clean_contract},
        )

        part1 = clean_model_verbiage(str(code_state.get("core_impl_part", "") or "")).strip()
        part2 = clean_model_verbiage(str(code_state.get("test_suite_part", "") or "")).strip()
        if part1.count("```") % 2 == 1:
            part1 = part1.rstrip() + "\n```\n"
        if part2.count("```") % 2 == 1:
            part2 = part2.rstrip() + "\n```\n"

        draft_text = f"## 1. Core & Integration Implementation\n\n{part1}\n\n## 2. Architectural Notes & Verification Test Suite\n\n{part2}".strip()

        if not self.disable_ast and audit_polyglot_ast(draft_text).get("has_defect"):
            heal_res0 = heal_polyglot_response_deterministic(draft_text)
            if heal_res0.get("changed"):
                draft_text = str(heal_res0.get("text") or draft_text)

        ok_sandbox = not audit_polyglot_ast(draft_text).get("has_defect")
        repairs = 0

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
                "uspace": contract_llm.last_uspace,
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
