"""Exécution d'agents ADK sur llama-server pour SkillForge (point 7 : agents indépendants à budget de tokens).

Chaque agent est un `LlmAgent` ADK dont le modèle `LlamaServerLlm` est plafonné à `max_tokens = budget`. Le texte du
skill (variables rendues, budget annoncé) est passé comme instruction via un fournisseur callable, pour qu'ADK ne
tente pas d'interpréter les accolades du texte comme des variables d'état. Plusieurs agents sont lancés ensemble
dans un `ParallelAgent` (par lots de `server.parallel_slots`). La troncature est détectée par `finish_reason`
("length") ou par un nombre de tokens générés égal au budget.
"""
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from google.adk.agents import BaseAgent, LlmAgent, ParallelAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from local_llm_adk.architectures.base_architecture import clean_model_verbiage
from local_llm_adk.models.llama_server import LlamaServerLlm
from local_llm_adk.skillforge_moa.config import SkillForgeConfig


@dataclass
class AgentSpec:
    name: str
    instruction: str
    role: str
    budget: int
    temperature: float
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    name: str
    text: str
    model: str
    budget: int
    tokens: int = 0
    finish_reason: Optional[str] = None
    truncated: bool = False
    latency_s: float = 0.0
    error: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "model": self.model, "budget": self.budget, "tokens": self.tokens,
                "finish_reason": self.finish_reason, "truncated": self.truncated,
                "latency_s": round(self.latency_s, 2), "error": self.error, "chars": len(self.text or "")}


def _safe_name(name: str) -> str:
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    if not out or not out[0].isalpha():
        out = "a_" + out
    return out[:60]


class AdkRuntime:
    def __init__(self, cfg: SkillForgeConfig) -> None:
        self.cfg = cfg
        self.app_name = str(cfg.get("adk.app_name", "skillforge"))
        self.preamble = str(cfg.require("adk.system_preamble"))
        self.trigger = str(cfg.require("adk.user_trigger"))
        self.parallel_slots = int(cfg.get("server.parallel_slots", 4))
        self.counters: Dict[str, int] = {"llm_calls": 0, "gen_tokens": 0, "truncations": 0, "errors": 0}
        self.calls: List[Dict[str, Any]] = []
        self._grammars: Dict[str, str] = {}

    # ---- modèles ---------------------------------------------------------------------------------------------
    def make_llm(self, role: str, budget: int, temperature: float, **extra: Any) -> LlamaServerLlm:
        return LlamaServerLlm(model=self.cfg.model_for_role(role), temperature=float(temperature),
                              max_tokens=int(budget), logprobs=False, **extra)

    def grammar_for(self, output: Optional[str]) -> Optional[str]:
        """Grammaire de décodage contraint déclarée dans la config pour un type de sortie de skill (ex. json)."""
        rel = (self.cfg.get("adk.output_grammars") or {}).get(output or "")
        if not rel:
            return None
        if rel not in self._grammars:
            self._grammars[rel] = self.cfg.repo_path(str(rel)).read_text(encoding="utf-8")
        return self._grammars[rel]

    def make_agent(self, spec: AgentSpec, output_key: Optional[str] = None, tools: Optional[list] = None,
                   **agent_kwargs: Any) -> LlmAgent:
        text = f"{self.preamble}\n\n{spec.instruction}"
        extra: Dict[str, Any] = {}
        grammar = None if tools else self.grammar_for(spec.meta.get("output"))
        if grammar:
            extra["grammar"] = grammar
        if tools:
            extra["multi_step_tools"] = True
        return LlmAgent(
            name=_safe_name(spec.name),
            model=self.make_llm(spec.role, spec.budget, spec.temperature, **extra),
            instruction=lambda _ctx, _t=text: _t,
            output_key=output_key or f"out_{_safe_name(spec.name)}",
            tools=tools or [],
            **agent_kwargs,
        )

    # ---- exécution générique ---------------------------------------------------------------------------------
    async def run_agent(self, agent: BaseAgent, user_text: Optional[str] = None,
                        initial_state: Optional[Dict[str, Any]] = None,
                        run_config: Any = None) -> Tuple[str, Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Exécute un agent ADK ; retourne (dernier texte, état final, métadonnées LLM par auteur)."""
        session_service = InMemorySessionService()
        user_id = "skillforge"
        session_id = f"sf_{int(time.time() * 1000)}_{os.getpid()}_{id(agent) % 100000}"
        await session_service.create_session(app_name=self.app_name, user_id=user_id, session_id=session_id,
                                             state=dict(initial_state or {}))
        runner = Runner(agent=agent, app_name=self.app_name, session_service=session_service)
        msg = types.Content(role="user", parts=[types.Part(text=user_text or self.trigger)])
        last_text = ""
        meta: Dict[str, Dict[str, Any]] = {}
        kwargs: Dict[str, Any] = {"run_config": run_config} if run_config is not None else {}
        async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=msg, **kwargs):
            author = getattr(event, "author", "") or ""
            cm = getattr(event, "custom_metadata", None) or {}
            if cm and ("eval_count" in cm or "wall_time_s" in cm):
                m = meta.setdefault(author, {"tokens": 0, "calls": 0, "finish_reason": None, "model": None})
                m["tokens"] += int(cm.get("eval_count") or 0)
                m["calls"] += 1
                m["finish_reason"] = cm.get("finish_reason") or m["finish_reason"]
                m["model"] = cm.get("model") or m["model"]
                if cm.get("backend_fallback"):
                    m["backend_fallback"] = True
            if event.content and event.content.parts:
                chunks = [p.text for p in event.content.parts if getattr(p, "text", None)]
                if chunks:
                    last_text = "".join(chunks).strip()
        sess = await session_service.get_session(app_name=self.app_name, user_id=user_id, session_id=session_id)
        state = dict(sess.state) if sess and sess.state else {}
        return last_text, state, meta

    def account(self, meta: Dict[str, Dict[str, Any]]) -> None:
        """Ajoute aux compteurs l'usage d'un agent à outils (plusieurs appels LLM dans une même exécution)."""
        for m in meta.values():
            self.counters["llm_calls"] += int(m.get("calls") or 0)
            self.counters["gen_tokens"] += int(m.get("tokens") or 0)
            if m.get("finish_reason") == "length":
                self.counters["truncations"] += 1

    def _result(self, spec: AgentSpec, text: str, m: Dict[str, Any], t0: float, error: Optional[str] = None) -> AgentResult:
        tokens = int(m.get("tokens") or 0)
        finish = m.get("finish_reason")
        truncated = (finish == "length") or (tokens >= spec.budget - 2 and tokens > 0)
        res = AgentResult(name=spec.name, text=clean_model_verbiage(text or "").strip(), model=self.cfg.model_for_role(spec.role),
                          budget=spec.budget, tokens=tokens, finish_reason=finish, truncated=bool(truncated),
                          latency_s=time.perf_counter() - t0, error=error or ("backend_fallback" if m.get("backend_fallback") else None),
                          meta=dict(spec.meta))
        self.counters["llm_calls"] += int(m.get("calls") or (0 if error else 1))
        self.counters["gen_tokens"] += tokens
        self.counters["truncations"] += int(res.truncated)
        self.counters["errors"] += int(bool(res.error))
        self.calls.append(res.to_dict())
        return res

    async def run_one(self, spec: AgentSpec) -> AgentResult:
        t0 = time.perf_counter()
        agent = self.make_agent(spec)
        try:
            text, state, meta = await self.run_agent(agent)
            out = state.get(f"out_{_safe_name(spec.name)}") or text
            m = meta.get(agent.name) or next(iter(meta.values()), {})
            return self._result(spec, str(out or ""), m, t0)
        except Exception as e:  # l'échec d'un agent est un résultat (inscrit dans le JTMS), jamais une exception
            return self._result(spec, "", {}, t0, error=f"{type(e).__name__}: {e}"[:400])

    async def run_parallel(self, specs: List[AgentSpec]) -> List[AgentResult]:
        """Agents indépendants lancés ensemble (ParallelAgent ADK), par lots de `parallel_slots`."""
        results: List[AgentResult] = []
        for i in range(0, len(specs), max(1, self.parallel_slots)):
            batch = specs[i:i + self.parallel_slots]
            if len(batch) == 1:
                results.append(await self.run_one(batch[0]))
                continue
            names = []
            agents = []
            for j, sp in enumerate(batch):
                sp_named = AgentSpec(f"{sp.name}_{i + j}", sp.instruction, sp.role, sp.budget, sp.temperature, sp.meta)
                ag = self.make_agent(sp_named)
                agents.append(ag)
                names.append((sp, sp_named, ag))
            par = ParallelAgent(name=_safe_name(f"parallel_{i}_{int(time.time() * 1000) % 100000}"), sub_agents=agents)
            t0 = time.perf_counter()
            try:
                _, state, meta = await self.run_agent(par)
                for sp, sp_named, ag in names:
                    out = state.get(f"out_{_safe_name(sp_named.name)}") or ""
                    results.append(self._result(sp, str(out), meta.get(ag.name, {}), t0))
            except Exception as e:
                for sp, _, _ in names:
                    results.append(self._result(sp, "", {}, t0, error=f"{type(e).__name__}: {e}"[:400]))
        return results


def run_sync(coro):
    """Exécute une coroutine depuis du code synchrone, y compris si une boucle tourne déjà (thread dédié)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()
