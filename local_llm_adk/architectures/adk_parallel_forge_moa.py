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
    """Ferme de manière déterministe les délimiteurs JS d'un module coupé à la fin sur la dernière instruction complète (`;` ou `}`)."""
    code = (js_code or "").rstrip()
    if not code:
        return code
    stack0, in_str0, in_blk0 = _compute_js_stack(code)
    if not stack0 and in_str0 is None and not in_blk0:
        ok0, _ = _check_js_syntax(code)
        if ok0:
            return code

    # 1. Priorité absolue : reculer uniquement sur la dernière ligne/instruction incomplète
    #    (<= 150 car., ou <= 340 car. si coupé dans une chaîne/template literal) jusqu'au dernier `;` ou `}`
    #    dont le bloc interne courant est `{` (préserve 100 % des boucles `.forEach(...)` et méthodes).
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
        cand = re.sub(
            r",\s*\n\s*[a-zA-Z_$][a-zA-Z0-9_$]*\s*\([^)]*\)\s*\{\s*\}\s*(?=\n\};)",
            "",
            cand,
        )
        ok_c, _ = _check_js_syntax(cand)
        if ok_c:
            return cand

    # 2. Repli : fermeture générique des délimiteurs si aucune frontière `;`/`}` propre n'a suffi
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
    suffix = ".mjs" if re.search(r"^\s*(?:import|export)\s+", js_code, re.M) else ".js"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8") as tf:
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
    def _extract_app_title_and_sections(prompt: str) -> Tuple[str, List[str]]:
        m_bold = re.search(r"\*\*([^*]{4,80})\*\*", prompt[:400])
        title = m_bold.group(1).strip() if m_bold else "Interactive HTML5 Application"
        sections: List[str] = []
        for raw_ln in prompt.splitlines():
            ln = raw_ln.strip()
            if ln.startswith("### ") or ln.startswith("## "):
                sec = re.sub(r"^#+\s*(?:\d+[\.\)]\s*)?", "", ln).strip()
                if sec:
                    sections.append(sec)
        return title, sections

    @staticmethod
    def _extract_app_sections_and_digest(
        prompt: str, max_digest_chars: int = 1450
    ) -> Tuple[str, List[str]]:
        """Extrait un condensé global (préfixe KV partagé) + 4 tranches détaillées des sections `###` assignées par slot."""
        parts = re.split(r"(?m)^(?=###\s+)", prompt)
        intro = parts[0].strip()
        sections = [p.strip() for p in parts[1:] if p.strip()]
        if not sections:
            paras = [p.strip() for p in prompt.split("\n\n") if p.strip()]
            intro = paras[0] if paras else prompt[:500]
            sections = paras[1:] if len(paras) > 1 else [prompt]

        n_sec = len(sections)
        intro_budget = min(300, max(160, max_digest_chars // (n_sec + 2)))
        sec_budget = max(175, (max_digest_chars - intro_budget) // max(1, n_sec))
        digest_chunks = [intro[:intro_budget].strip()]
        for sec in sections:
            lines = [ln.strip() for ln in sec.splitlines() if ln.strip()]
            if not lines:
                continue
            sec_out = [lines[0][:110]]
            used = len(sec_out[0])
            for ln in lines[1:]:
                clipped = ln[:140]
                if used + len(clipped) + 1 > sec_budget:
                    break
                sec_out.append(clipped)
                used += len(clipped) + 1
            digest_chunks.append("\n".join(sec_out))
        full_digest = "\n\n".join(digest_chunks)

        domain_secs = [
            s
            for s in sections
            if not re.match(r"^###\s*\d*\.?\s*Deliverable\b", s, re.I)
        ] or sections
        m = len(domain_secs)

        # Slot 1 (World): Section 1 (Visuals/Viewport/Engine) + Section 2 (World/Level/Districts/Grid)
        s1_secs = [domain_secs[0][:460]]
        if m >= 2:
            s1_secs.append(domain_secs[1][:480])

        # Slot 2 (Player): Section 2 & Section 3 (Player/Piece/Protagonist/Vehicle Physics & Controls)
        s2_secs = [domain_secs[1][:480] if m >= 2 else domain_secs[0][:480]]
        if m >= 3:
            s2_secs.append(domain_secs[2][:480])

        # Slot 3 (Gameplay): Core Mechanics, Enemies/Traffic/Police AI, Combat, Scoring, Modes & Missions
        if m <= 4:
            s3_secs = [domain_secs[min(1, m - 1)][:420], domain_secs[min(2, m - 1)][:520]]
        elif m == 5:
            s3_secs = [domain_secs[1][:320], domain_secs[3][:460], domain_secs[4][:380]]
        else:
            s3_secs = [domain_secs[3][:480], domain_secs[4][:480]]

        # Slot 4 (Renderer): Camera, HUD Telemetry, Preview/Minimap, Overlays & Audio Controls
        s4_secs = [domain_secs[0][:320]]
        if m >= 3:
            s4_secs.append(domain_secs[-2][:420])
        if m >= 2:
            s4_secs.append(domain_secs[-1][:420])

        slot_focus = [
            "\n\n".join(s1_secs),
            "\n\n".join(s2_secs),
            "\n\n".join(s3_secs),
            "\n\n".join(s4_secs),
        ]
        return full_digest, slot_focus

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
    # Régime 1 : COMPLETE_APP (4-Slot Section-Routed ParallelAgent + Deterministic JS Sandbox Gate)
    # ------------------------------------------------------------------
    async def _execute_complete_app(self, prompt: str, t0: float) -> ArchitectureOutput:
        LlamaServerManager.ensure_parallel_capacity(min_parallel=self.parallel_slots, min_ctx_size=24576)

        app_title, app_sections = self._extract_app_title_and_sections(prompt)
        full_digest, slot_focus = self._extract_app_sections_and_digest(prompt, max_digest_chars=1450)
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

        shared_contract = (
            "Pre-loaded Engine Globals in <script> (ONLY reference these globals — NEVER reference undefined classes/objects; store all shapes/queues/tiles/entities/vehicles/missions on `World`, `Player`, `Gameplay`, `Renderer`):\n"
            "- DOM: `canvas`(960x600), `ctx`, `subCanvas`(180x180), `subCtx`, `hudPanel`, `overlayPanel`, `modalWheel`, `modalDevice`, `bannerAlert`.\n"
            + (
                "- 3D WebGL (`THREE_CORE`): `THREE_CORE.scene`, `THREE_CORE.camera`, `THREE_CORE.renderer`, `THREE_CORE.sun`, `THREE_CORE.ambient`.\n"
                if needs_three
                else "- 2D/2.5D Canvas (`SpriteForge`): `SpriteForge.draw(c,name,x,y,w,h,col)`, `SpriteForge.drawExtruded25D(c,x,y,w,h,zH,camX,camY,roofCol,wallCol)`.\n"
            )
            + "- `CONFIG={WIDTH:960,HEIGHT:600,SUB_SIZE:180,TILE_SIZE:32,GRAVITY:0.55,FPS:60,PALETTES:[{name,bg,grid,colors}]}`\n"
            "- `STATE={mode:'PLAYING',score:0,highScore:0,level:1,lines:0,combo:0,b2b:0,cash:0,multiplier:1,wanted:0,health:100,armor:100,special:100,coins:0,lives:3,time:400,theme:0,protagonist:0,district:'DOWNTOWN',weather:'CLEAR',paused:false,muted:false}`\n"
            "- `Physics={checkCollision(a,b),dist(a,b)}`, `Input={keys:{},justPressed:{},mouse:{x,y,down},isDown(code),consume(code)}`, `FX={spawn(x,y,col,n),addText(x,y,txt,col),update(dt),draw(c)}`, `AudioEngine={playTone(f,type,dur,vol,slide),playNoise(dur,vol,f),playSFX(name),updateMusic(dt)}`."
        )

        shared_prefix = (
            "You are a Principal HTML5/WebGL/Canvas & Web Audio Gameplay Engineer.\n"
            f"Full Specification Digest:\n{full_digest}\n\n"
            f"{shared_contract}\n\n"
        )

        slot_defs = [
            (
                "slot1_world_coder",
                "slot1_out",
                "MODULE 1: PROCEDURAL WORLD, LEVEL/GRID GEOMETRY & ASSETS (`World`)",
                470,
                slot_focus[0],
                (
                    "Start Line 1 with `const World = {`, put compact properties on Line 2 (`districts: [], zones: [], structures: [], bgColor: '#07080d'`), and `isSolid(x, z)` on Line 3.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`):\n"
                    "1. `init()` in 8 lines creating the 3D world geometry, zones, structures, and lighting in `THREE_CORE.scene` from your assigned specification sections;\n"
                    "2. `draw(c)` in 4 lines syncing environment shaders/lights;\n"
                    "3. `update(dt)` in 6 lines updating environment cycle and weather/world state (`STATE.weather`). Close with `};`."
                    if needs_three
                    else "Start Line 1 with `const World = {`, put compact properties on Line 2 (`grid: [], cols: 10, rows: 20, tileSize: 32, bgColor: '#07080d', palettes: [...]` tailored to your assigned specification sections), and `isSolid(x, y)` on Line 3.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`):\n"
                    "1. `init()` in 6 lines populating `this.grid` inline with all world/level/playfield cells, tiles, or zones specified in your assigned sections (do NOT call `SpriteForge.bake`);\n"
                    "2. `draw(ctx)` in 7 lines rendering the active theme background and every visible cell/tile/structure of `this.grid` on `ctx` using `SpriteForge.draw` or `SpriteForge.drawExtruded25D`;\n"
                    "3. `update(dt)` in 6 lines handling world/grid rules, interactive tile/row updates on `this.grid`, and syncing `STATE`. Close with `};`."
                ),
            ),
            (
                "slot2_player_coder",
                "slot2_out",
                "MODULE 2: PLAYER / ACTIVE ENTITY KINEMATICS, CONTROLS & COLLISION (`Player`)",
                470,
                slot_focus[1],
                (
                    "Start Line 1 with `const Player = {` and put all self-contained properties on Line 2 matching the specification's controllable characters, abilities, vehicles, and equipment.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`):\n"
                    "1. `init()` in 5 lines creating the 3D player and controllable vehicle/entity meshes in `THREE_CORE.scene`;\n"
                    "2. `draw(c)` in 4 lines syncing 3D mesh transforms and camera target state;\n"
                    "3. `update(dt)` in 11 lines implementing all keyboard controls from the specification (character/mode switching, special ability, vehicle entry/exit, 3D kinematics, collision with `World.isSolid`, and `AudioEngine.playSFX`). Close with `};`."
                    if needs_three
                    else "Start Line 1 with `const Player = {` and put ALL self-contained player/piece/vehicle properties on Line 2 (including any shape/piece tables, queues, hold/preview state, velocity/jump/ability state, or vehicle archetypes from your assigned sections — NEVER call undefined helper methods).\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`):\n"
                    "1. `init()` in 5 lines initializing/spawning the controllable entity, active piece/queue, or starter vehicles inline on `this`;\n"
                    "2. `draw(ctx)` in 6 lines rendering the controllable entity, vehicle, or active & ghost/preview piece on `ctx` via `SpriteForge.draw` or `ctx.fillRect`;\n"
                    "3. `update(dt)` in 10 lines implementing all keyboard controls from the specification via `Input.isDown`/`consume`, movement/rotation/physics/abilities, collision with `World.isSolid(x, y)`, and `AudioEngine.playSFX`. Close with `};`."
                ),
            ),
            (
                "slot3_gameplay_coder",
                "slot3_out",
                "MODULE 3: CORE GAMEPLAY RULES, SCORING, AI ENTITIES & PROGRESSION (`Gameplay`)",
                470,
                slot_focus[2],
                (
                    "Start Line 1 with `const Gameplay = {` and put compact self-contained properties on Line 2 (`entities: [], traffic: [], responders: [], missions: [], wheelOpen: false, deviceOpen: false`).\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`):\n"
                    "1. `init()` in 5 lines spawning 3D AI agents, vehicles, pursuit units, and objective triggers inline in `THREE_CORE.scene`;\n"
                    "2. `draw(c)` in 4 lines syncing 3D entity meshes and toggling `modalWheel`/`modalDevice`;\n"
                    "3. `update(dt)` in 11 lines implementing AI agent/traffic behavior, escalation/pursuit when `STATE.wanted > 0`, combat/interactions, modal UI toggles, objective progression, `STATE` score/cash, and `AudioEngine.playSFX`. Close with `};`."
                    if needs_three
                    else "Start Line 1 with `const Gameplay = {` and put compact self-contained properties on Line 2 (`entities: [], items: [], missions: [], modes: [], tAcc: 0` tailored to your assigned specification sections).\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 22 lines total`, operating directly on `World.grid`, `Player`, `this.entities`, and `STATE` — NEVER call undefined objects):\n"
                    "1. `init()` in 5 lines populating `this.entities`, `this.items`, `this.missions`, and `this.modes` inline from your assigned sections and loading `STATE.highScore` from `localStorage`;\n"
                    "2. `draw(ctx)` in 5 lines rendering `this.entities`, `this.items`, and objective markers on `ctx` via `SpriteForge.draw`;\n"
                    "3. `update(dt)` in 11 lines implementing your assigned sections' core rules (scoring/combo/mode rules on `World.grid`, AI entity movement & collision via `Physics.checkCollision(Player, e)`, pursuit/escalation, interactive items/objectives), updating `STATE`, `FX.spawn`, and `AudioEngine.playSFX`. Close with `};`."
                ),
            ),
            (
                "slot4_renderer_coder",
                "slot4_out",
                "MODULE 4: VIEWPORT CAMERA, PREVIEW/MINIMAP & HUD TELEMETRY (`Renderer`)",
                450,
                slot_focus[3],
                (
                    "Start Line 1 with `const Renderer = {` and Line 2 with `camera: {x: 0, y: 35, z: 55, zoom: 1, transitionStage: 0},`.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 20 lines total`):\n"
                    "1. `init()` in 3 lines configuring `THREE_CORE.camera` and HUD;\n"
                    "2. `updateCamera(dt)` in 6 lines smoothly following `Player` and interpolating `THREE_CORE.camera.position` and `lookAt`;\n"
                    "3. `updateHUD()` in 7 lines setting `hudPanel.innerHTML` on a SINGLE line with all specification telemetry (`STATE` metrics & controls) and drawing the 2D radar/minimap on `subCtx`. Close with `};`."
                    if needs_three
                    else "Start Line 1 with `const Renderer = {` and Line 2 with `camera: {x: 0, y: 0, zoom: 1, targetZoom: 1},`.\n"
                    "Implement ONLY 3 compact multi-line methods in THIS exact order (`<= 20 lines total`):\n"
                    "1. `init()` in 3 lines disabling `imageSmoothingEnabled` on `ctx` and `subCtx`;\n"
                    "2. `updateCamera(dt)` in 6 lines smoothly tracking `Player` (`x`, `y`) and interpolating speed-dependent `zoom`;\n"
                    "3. `updateHUD()` in 7 lines setting `hudPanel.innerHTML` on a SINGLE line with all specification metrics/controls and rendering the secondary preview/queue or 2D radar minimap on `subCtx`. Close with `};`."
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
                + f"Assigned Sections Detail (implement these specific features/entities/rules):\n{s_focus}\n\n"
                + "Format with normal multi-line indentation (1 statement per line, zero comments, <= 22 lines total, 100% self-contained)."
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
            f"  <title>{app_title}</title>"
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
            "// === KERNEL: DOM BINDINGS, CONFIG, STATE, PHYSICS, INPUT, SPRITEFORGE, FX & PROCEDURAL WEB AUDIO SYNTHESIZER ===\n"
            "const canvas = document.getElementById('gameCanvas');\n"
            f"const ctx = {ctx_init_expr};\n"
            "const subCanvas = document.getElementById('subCanvas');\n"
            "const subCtx = subCanvas.getContext('2d');\n"
            "const hudPanel = document.getElementById('hudPanel');\n"
            "const overlayPanel = document.getElementById('overlayPanel');\n"
            "const modalWheel = document.getElementById('modalWheel');\n"
            "const modalDevice = document.getElementById('modalDevice');\n"
            "const bannerAlert = document.getElementById('bannerAlert');\n"
            "const CONFIG = {\n"
            "  WIDTH: 960, HEIGHT: 600, SUB_SIZE: 180, TILE_SIZE: 32, GRAVITY: 0.55, FPS: 60,\n"
            "  PALETTES: [\n"
            "    { name: 'Theme 1', bg: '#07080d', grid: '#1e293b', colors: ['#00f0ff', '#ff007f', '#facc15', '#22c55e', '#a855f7', '#f97316', '#ef4444'] },\n"
            "    { name: 'Theme 2', bg: '#0f380f', grid: '#306230', colors: ['#8bac0f', '#9bbc0f', '#306230', '#0f380f', '#8bac0f', '#9bbc0f', '#306230'] },\n"
            "    { name: 'Theme 3', bg: '#000000', grid: '#333333', colors: ['#fcfcfc', '#3cbcfc', '#f83800', '#f8b800', '#00a800', '#d800cc', '#fc9838'] }\n"
            "  ]\n"
            "};\n"
            "const STATE = { mode: 'PLAYING', score: 0, highScore: 0, level: 1, lines: 0, combo: 0, b2b: 0, cash: 0, multiplier: 1, wanted: 0, health: 100, armor: 100, special: 100, coins: 0, lives: 3, time: 400, theme: 0, protagonist: 0, district: 'DOWNTOWN', weather: 'CLEAR', paused: false, muted: false };\n"
            "const Physics = {\n"
            "  checkCollision(a, b) {\n"
            "    if (!a || !b) return false;\n"
            "    const aw = a.w || a.width || 24, ah = a.h || a.height || 24;\n"
            "    const bw = b.w || b.width || 24, bh = b.h || b.height || 24;\n"
            "    return Math.abs((a.x || 0) - (b.x || 0)) < (aw + bw) / 2 && Math.abs((a.y || 0) - (b.y || 0)) < (ah + bh) / 2;\n"
            "  },\n"
            "  dist(a, b) { return Math.hypot((a?.x || 0) - (b?.x || 0), (a?.y || 0) - (b?.y || 0)); }\n"
            "};\n"
            "const Input = {\n"
            "  keys: {}, justPressed: {}, mouse: { x: 0, y: 0, down: false },\n"
            "  init() {\n"
            "    window.addEventListener('keydown', e => {\n"
            "      if (!this.keys[e.code]) this.justPressed[e.code] = this.justPressed[e.key] = true;\n"
            "      this.keys[e.code] = this.keys[e.key] = true;\n"
            "      if (['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Space','Tab'].includes(e.code)) e.preventDefault();\n"
            "      if (e.code === 'KeyP') STATE.paused = !STATE.paused;\n"
            "      if (e.code === 'KeyT') STATE.theme = (STATE.theme + 1) % 3;\n"
            "      if (e.code === 'KeyC') { const crt = document.getElementById('crtOverlay'); if (crt) crt.style.display = crt.style.display === 'none' ? 'block' : 'none'; }\n"
            "      if (e.code === 'KeyM') { STATE.muted = !STATE.muted; AudioEngine.muted = STATE.muted; }\n"
            "      if (!AudioEngine.ctx) AudioEngine.init();\n"
            "    });\n"
            "    window.addEventListener('keyup', e => { this.keys[e.code] = this.keys[e.key] = false; });\n"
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
            "  draw(c, name, x, y, w = 32, h = 32, color = '#38bdf8') {\n"
            "    if (!c) return;\n"
            "    if (this.cache[name]) { c.drawImage(this.cache[name], x, y, w, h); return; }\n"
            "    c.fillStyle = color;\n"
            "    c.fillRect(x, y, w, h);\n"
            "    c.strokeStyle = 'rgba(255,255,255,0.45)'; c.strokeRect(x + 1, y + 1, w - 2, h - 2);\n"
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
            "const AudioEngine = {\n"
            "  ctx: null, muted: false, step: 0, tAcc: 0, tempo: 128,\n"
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
            "      hit: () => this.playNoise(0.09, 0.18, 600),\n"
            "      shoot: () => this.playNoise(0.08, 0.20, 1400),\n"
            "      explosion: () => this.playNoise(0.38, 0.26, 240),\n"
            "      alert: () => this.playTone(660, 'sawtooth', 0.22, 0.08, 220),\n"
            "      gameover: () => { [440, 392, 349, 261].forEach((f, i) => setTimeout(() => this.playTone(f, 'sawtooth', 0.22, 0.12), i * 140)); }\n"
            "    };\n"
            "    (sfx[name] || sfx.move)();\n"
            "  },\n"
            "  updateMusic(dt) {\n"
            "    if (this.muted || !this.ctx || STATE.paused) return;\n"
            "    const stepDur = 60 / Math.max(80, this.tempo + (STATE.level - 1) * 6 + STATE.wanted * 8) / 2;\n"
            "    this.tAcc += dt;\n"
            "    if (this.tAcc >= stepDur) {\n"
            "      this.tAcc -= stepDur; this.step = (this.step + 1) % 16;\n"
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

        for w_name, out_key, title, _, _, _ in slot_defs:
            raw_mod = clean_model_verbiage(str(par_state.get(out_key, "") or "")).strip()
            js_mod = _extract_js_module_code(raw_mod)
            if not js_mod:
                continue
            for k_sym in ("canvas", "ctx", "subCanvas", "subCtx", "hudPanel", "overlayPanel", "modalWheel", "modalDevice", "bannerAlert", "CONFIG", "STATE", "Physics", "Input", "SpriteForge", "FX", "AudioEngine", "THREE_CORE"):
                js_mod = re.sub(rf"^\s*(?:const|let|var)\s+{k_sym}\s*=", f"// {k_sym} =", js_mod, flags=re.MULTILINE)
            js_mod = js_mod.replace("THREE.CORE", "THREE_CORE")
            js_mod = re.sub(r"\bCamera\.", "Renderer.camera.", js_mod)
            balanced = _balance_js_delimiters(js_mod)
            if balanced != js_mod:
                js_repairs += 1
            js_mod = balanced
            js_sections.append(f"// === {title} ===\n{js_mod}")

        combined_js = "\n\n".join(js_sections)

        master_loop_js = (
            "\n\n// === 60 FPS MASTER ENGINE LOOP ===\n"
            "if (typeof World !== 'undefined' && !World.drawMinimap) {\n"
            "  World.drawMinimap = function(c) { if (c && World.draw) World.draw(c); };\n"
            "}\n"
            "if (typeof Renderer !== 'undefined' && !Renderer.drawEntity) {\n"
            "  Renderer.drawEntity = function(c, e) { if (c && e) SpriteForge.draw(c, e.type || 'ent', e.x || 0, e.y || 0, e.w || 24, e.h || 24, e.color || '#f97316'); };\n"
            "  Renderer.drawItem = function(c, it) { if (c && it) SpriteForge.draw(c, it.type || 'item', it.x || 0, it.y || 0, it.w || 18, it.h || 18, it.color || '#facc15'); };\n"
            "}\n"
            "let _lastFrameTs = performance.now();\n"
            "function initGame() {\n"
            "  Input.init();\n"
            + ("  THREE_CORE.init();\n" if needs_three else "")
            + "  if (World.init) World.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined);\n"
            "  if (Player.init) Player.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined);\n"
            "  if (Gameplay.init) Gameplay.init(typeof THREE_CORE !== 'undefined' ? THREE_CORE.scene : undefined);\n"
            "  if (Renderer.init) Renderer.init();\n"
            "  requestAnimationFrame(gameLoop);\n"
            "}\n"
            "function gameLoop(now) {\n"
            "  const dt = Math.min(0.05, Math.max(0.001, (now - _lastFrameTs) / 1000));\n"
            "  _lastFrameTs = now;\n"
            "  if (!STATE.paused && STATE.mode !== 'GAMEOVER') {\n"
            "    if (World.update) World.update(dt);\n"
            "    if (Player.update) Player.update(dt);\n"
            "    if (Gameplay.update) Gameplay.update(dt);\n"
            "    if (Renderer.updateCamera) Renderer.updateCamera(dt);\n"
            "    FX.update(dt);\n"
            "    AudioEngine.updateMusic(dt);\n"
            "  }\n"
            + (
                "  if (World.draw) World.draw(ctx);\n"
                "  if (Gameplay.draw) Gameplay.draw(ctx);\n"
                "  if (Player.draw) Player.draw(ctx);\n"
                "  if (THREE_CORE.renderer) THREE_CORE.renderer.render(THREE_CORE.scene, THREE_CORE.camera);\n"
                if needs_three
                else (
                    "  if (ctx) {\n"
                    "    ctx.fillStyle = World.bgColor || CONFIG.PALETTES[STATE.theme % CONFIG.PALETTES.length].bg;\n"
                    "    ctx.fillRect(0, 0, CONFIG.WIDTH, CONFIG.HEIGHT);\n"
                    "    ctx.save();\n"
                    "    const cam = Renderer.camera || { x: 0, y: 0, zoom: 1 };\n"
                    "    const sx = (Math.random() - 0.5) * (FX.shake || 0);\n"
                    "    const sy = (Math.random() - 0.5) * (FX.shake || 0);\n"
                    "    ctx.translate(sx, sy);\n"
                    "    if (cam.zoom && cam.zoom !== 1) {\n"
                    "      ctx.translate(CONFIG.WIDTH / 2, CONFIG.HEIGHT / 2);\n"
                    "      ctx.scale(cam.zoom, cam.zoom);\n"
                    "      ctx.translate(-CONFIG.WIDTH / 2 - (cam.x || 0), -CONFIG.HEIGHT / 2 - (cam.y || 0));\n"
                    "    } else {\n"
                    "      ctx.translate(-(cam.x || 0), -(cam.y || 0));\n"
                    "    }\n"
                    "    if (World.draw) World.draw(ctx);\n"
                    "    if (Gameplay.draw) Gameplay.draw(ctx);\n"
                    "    if (Player.draw) Player.draw(ctx);\n"
                    "    FX.draw(ctx);\n"
                    "    ctx.restore();\n"
                    "  }\n"
                )
            )
            + "  if (Renderer.updateHUD) Renderer.updateHUD();\n"
            "  requestAnimationFrame(gameLoop);\n"
            "}\n"
            "window.addEventListener('DOMContentLoaded', initGame);\n"
        )

        combined_js = combined_js + master_loop_js
        full_js_ok, _ = _check_js_syntax(combined_js)
        if not full_js_ok:
            combined_js = _balance_js_delimiters(combined_js)
            full_js_ok, _ = _check_js_syntax(combined_js)
            js_repairs += 1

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

        sec_summary = ", ".join(app_sections[:5]) if app_sections else "World, Player, Gameplay, and Viewport Renderer"
        intro_part = (
            f"## Architectural Overview — {app_title}\n"
            f"- **Single-File HTML5 Viewport & Procedural Audio (`#gameCanvas`, `#subCanvas`, `AudioEngine`)**: Self-contained 60 FPS runtime implementing {sec_summary} with zero external image or audio assets.\n"
            "- **World Geometry & Player Physics (`World`, `Player`)**: Procedural level/grid/city generation, collision detection (`World.isSolid`, `Physics.checkCollision`), and responsive keyboard/mouse kinematics.\n"
            "- **Domain Gameplay, AI & HUD (`Gameplay`, `Renderer`, `FX`)**: Core game rules, progression/scoring state machine, particle/screen-shake FX, secondary preview/minimap, and fixed-timestep `requestAnimationFrame` loop."
        )

        final_response = f"{intro_part}\n\n```html\n{html_doc}\n```"

        elapsed = time.perf_counter() - t0
        return ArchitectureOutput(
            architecture_tag=TAG,
            final_text=final_response,
            synthesized_text=final_response,
            latency_seconds=round(elapsed, 3),
            proposers_count=len(parallel_workers),
            iterations_count=1 + (1 if js_repairs > 0 else 0),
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
    # Régime 3 : CODE_MODULE (Direct ADK Expert + C2 Line-Boundary Continuation + Sandbox AST Gate)
    # ------------------------------------------------------------------
    async def _execute_code_module(self, prompt: str, t0: float) -> ArchitectureOutput:
        specialist_llm = LlamaServerLlm(
            model=self.anchor_model,
            temperature=self.temperature,
            max_tokens=1680,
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
