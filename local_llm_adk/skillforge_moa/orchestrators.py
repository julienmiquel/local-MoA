"""Exécution des étapes d'un plan et trois modes d'orchestration (point 12), tous sous les mêmes invariants.

- `StepExecutor` : exécute des étapes (skill | tool | cot | got) par niveaux de dépendances ; les étapes « skill » d'un
  même niveau sont des agents indépendants lancés ensemble (ParallelAgent ADK) avec leur budget de tokens ; les
  fichiers ne sont écrits que via ToolForge `write_file` ; troncature → continuation immédiate si la config le permet ;
  l'analyse d'exécution (point 14) est appliquée aux événements de chaque niveau.
- `DeterministicOrchestrator` : interprète le plan tel quel.
- `HybridOrchestrator` : agent principal ADK (`LlmAgent`, skill `orchestration.conductor_skill`) qui pilote le plan via
  des outils (exécuter des étapes, lancer des agents, exécuter le projet, consulter le JTMS…) ; des callbacks ADK
  imposent les invariants (plan validé avant exécution d'une tâche complexe, plafond d'appels et de temps, analyse après
  chaque outil).
- `ReactOrchestrator` : agent ReAct autonome (skill `orchestration.react_skill`) avec les outils de bas niveau ; le
  plan n'est qu'un contexte.
Les descriptions des outils exposés aux agents sont lues dans le dépôt de tools (`tools/registry.json`).
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from google.adk.agents.run_config import RunConfig
from google.adk.tools import ToolContext

from local_llm_adk.skillforge_moa.adk_runtime import AgentResult
from local_llm_adk.skillforge_moa.context import TaskContext
from local_llm_adk.skillforge_moa.forging import handle_forge_output
from local_llm_adk.skillforge_moa.planning import _as_list, dependency_levels
from local_llm_adk.skillforge_moa.project_runner import parse_files_from_response
from local_llm_adk.skillforge_moa.textutil import (
    compact_json,
    extract_file_body,
    largest_block,
    sha8,
    truncate_head,
    truncate_middle,
)

_FENCE_LINE_RE = re.compile(r"^\s*(```|~~~)")


_COMMENT_LINE_RE = re.compile(r"^\s*(?://|/\*|\*|\*/|#(?!!)|<!--)")


def join_continuation(partial: str, cont: str, closed: bool) -> str:
    """Raccorde une continuation à une sortie tronquée (bloc rouvert, redémarrage complet ou chevauchement multi-lignes)."""
    lines = (cont or "").split("\n")
    if lines and _FENCE_LINE_RE.match(lines[0]):
        lines = lines[1:]
    p_lines = (partial or "").rstrip("\n").split("\n")
    p_head_idx = 1 if (p_lines and _FENCE_LINE_RE.match(p_lines[0])) else 0
    # 1. Redémarrage complet : la première ligne de code non-commentaire de `cont` correspond au début de `partial`
    first_code_c = next(
        (i for i, ln in enumerate(lines[:15]) if len(ln.strip()) >= 4 and not _COMMENT_LINE_RE.match(ln)),
        None,
    )
    if first_code_c is not None and (closed or len(cont or "") >= len(partial or "") * 0.6):
        c_code = lines[first_code_c].strip()
        for pi in range(p_head_idx, min(max(p_head_idx, len(p_lines) - 1), p_head_idx + 20)):
            if p_lines[pi].strip() == c_code:
                joined = "\n".join(p_lines[:p_head_idx] + lines)
                if closed and joined.count("```") % 2 == 1:
                    joined = joined.rstrip("\n") + "\n```\n"
                return joined
    # 2. Chevauchement multi-lignes dans la fin de `partial`
    first_c_idx = next((i for i, ln in enumerate(lines[:6]) if len(ln.strip()) >= 4), None)
    if first_c_idx is not None:
        c0 = lines[first_c_idx].strip()
        tail_start = max(p_head_idx, len(p_lines) - 45)
        for pi in range(len(p_lines) - 1, tail_start - 1, -1):
            if p_lines[pi].strip() == c0:
                joined = "\n".join(p_lines[:pi] + lines[first_c_idx:])
                if closed and joined.count("```") % 2 == 1:
                    joined = joined.rstrip("\n") + "\n```\n"
                return joined
    # 3. Dernière ligne tronquée reprise au début de `cont`
    if p_lines and lines:
        last_s = p_lines[-1].strip()
        first_s = lines[0].strip()
        if last_s and (first_s == last_s or (len(last_s) >= 6 and first_s.startswith(last_s))):
            p_lines = p_lines[:-1]
    joined = "\n".join(p_lines) + ("\n" if p_lines else "") + "\n".join(lines)
    if closed and joined.count("```") % 2 == 1:
        joined = joined.rstrip("\n") + "\n```\n"
    return joined


class StepExecutor:
    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx
        self.index: Dict[str, Dict[str, Any]] = {}
        self.writes_by_step: Dict[str, List[str]] = {}
        self.results: Dict[str, Dict[str, Any]] = {}

    def register(self, steps: List[Dict[str, Any]]) -> None:
        for s in steps:
            self.index[s["id"]] = s

    # ---- variables d'une étape ------------------------------------------------------------------------------------
    def step_vars(self, s: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self.ctx
        dep_text: List[str] = []
        dep_files: List[str] = []
        for d in s["depends_on"]:
            if self.writes_by_step.get(d):
                dep_files.extend(self.writes_by_step[d])
            elif d in ctx.step_outputs:
                dep_text.append(f"[{d}]\n{truncate_middle(ctx.step_outputs[d], ctx.lim('dep_output_chars', 4000))}")
        existing = set(ctx.ws.project_files())
        dep_files += [p for p in _as_list(s["inputs"].get("read")) if p in existing]
        dep_files = [p for p in dict.fromkeys(dep_files) if p in existing and p not in s["writes"]]
        current = ""
        if len(s["writes"]) == 1 and s["writes"][0] in existing:
            current = truncate_middle((ctx.ws.project / s["writes"][0]).read_text(encoding="utf-8", errors="replace"),
                                      ctx.lim("current_file_chars", 16000))
        extra = {k: v for k, v in s["inputs"].items() if k not in ("goal", "read", "feedback")}
        return {
            "goal": s["goal"], "inputs": extra or "", "path": ", ".join(s["writes"]), "writes": s["writes"],
            "mode": s.get("mode") or "create", "feedback": s["inputs"].get("feedback", ""),
            "dependency_outputs": "\n\n".join(dep_text) or "(none)",
            "dependency_files": ctx.files_digest(only=dep_files, max_total=ctx.lim("dep_files_chars", 14000)) if dep_files else "(none)",
            "current_content": current or "(new file)",
        }

    # ---- écriture des fichiers produits ---------------------------------------------------------------------------
    def apply_writes(self, s: Dict[str, Any], text: str, author: str) -> Tuple[List[str], List[Dict[str, Any]]]:
        ctx = self.ctx
        n0 = len(ctx.tool_events)
        out_kind = ctx.skills.get(s["skill"]).output if s.get("skill") and ctx.skills.has(s["skill"]) else ""
        if len(s["writes"]) == 1 and (
            s["writes"][0].lower().endswith((".md", ".markdown", ".txt", ".rst", ".adoc"))
            or out_kind in ("markdown", "text")
        ):
            chosen = {s["writes"][0]: extract_file_body(text, s["writes"][0], out_kind)}
        else:
            files = parse_files_from_response(text)
            planned = {str(f.get("path")) for f in (ctx.plan or {}).get("files", []) if isinstance(f, dict) and f.get("path")}
            allowed = set(s["writes"]) | planned
            chosen = {p: c for p, c in files.items() if p in allowed}
            if not chosen and len(s["writes"]) == 1:
                chosen = {s["writes"][0]: extract_file_body(text, s["writes"][0], out_kind)}
        for p in s["writes"]:
            if p not in chosen:
                ctx.tms.justify(f"missing_output:{s['id']}:{p}", f"step {s['id']} did not produce {p}",
                                [f"step:{s['id']}"], [], "engine", "missing_output")
        written = []
        for p, c in chosen.items():
            if (c or "").strip():
                r = ctx.forge.write_file(p, c, author=author)
                if r.get("ok"):
                    written.append(r.get("path", p))
                elif r.get("rejected_overwrite") and p in ctx.ws.project_files():
                    written.append(p)
        self.writes_by_step[s["id"]] = written
        return written, ctx.tool_events[n0:]

    async def continue_truncated(self, s: Dict[str, Any], vars_: Dict[str, Any], r: AgentResult) -> AgentResult:
        ctx = self.ctx
        max_parts = int(ctx.cfg.get("continuation.max_parts", 0))
        if not (r.truncated and s["writes"] and max_parts > 0 and s.get("skill")):
            return r
        skill = ctx.skills.get(s["skill"])
        text, tokens, last = r.text, r.tokens, r
        for part in range(1, max_parts + 1):
            if ctx.time_left() < float(ctx.cfg.get("loop.step_reserve_s", 60)):
                break
            head = truncate_middle(text, ctx.lim("current_file_chars", 16000))
            tail = text[-ctx.lim("continuation_tail_chars", 1500):]
            spec = ctx.spec_for(skill, {**vars_, "mode": "continue", "current_content": head, "partial_tail": tail},
                                s["budget"], name=f"{s['id']}.cont{part}")
            ctx.agents_spawned += 1
            rr = await ctx.rt.run_one(spec)
            ctx.record_result(f"{s['id']}.cont{part}", "skill", rr, {"continuation_of": s["id"]})
            text = join_continuation(text, rr.text, closed=not rr.truncated)
            tokens += rr.tokens
            last = rr
            if not rr.truncated:
                break
        return AgentResult(name=r.name, text=text, model=r.model, budget=r.budget, tokens=tokens,
                           finish_reason=last.finish_reason, truncated=last.truncated, latency_s=r.latency_s,
                           error=r.error or last.error, meta=r.meta)

    # ---- exécution ---------------------------------------------------------------------------------------------------
    async def _skill_batch(self, steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        ctx = self.ctx
        specs, vars_list = [], []
        for s in steps:
            v = self.step_vars(s)
            vars_list.append(v)
            specs.append(ctx.spec_for(ctx.skills.get(s["skill"]), v, s["budget"], name=s["id"], meta={"step": s["id"]}))
        ctx.agents_spawned += len(specs)
        results = await ctx.rt.run_parallel(specs)
        outs = []
        for s, v, r in zip(steps, vars_list, results):
            ctx.record_result(s["id"], "skill", r, {"goal": truncate_head(s["goal"], 200)})
            if r.truncated and ctx.persist is not None:
                ctx.analyst.record_reliability(ctx.persist, f"skill:{s['skill']}",
                                               f"output truncated at a budget of {r.budget} tokens"
                                               + (f" while writing a {s['writes'][0].rsplit('.', 1)[-1]} file" if s["writes"] else ""),
                                               "negative", "engine")
            r = await self.continue_truncated(s, v, r)
            n0 = len(ctx.tool_events)
            handle_forge_output(ctx, ctx.skills.get(s["skill"]), s["id"], r.text)
            written, _ = self.apply_writes(s, r.text, f"step:{s['id']}") if s["writes"] else ([], [])
            ev = ctx.event_for(s["id"], "skill", r, goal=truncate_head(s["goal"], 200), path=", ".join(written))
            outs.append({"step": s["id"], "ok": not r.error, "truncated": r.truncated, "written": written,
                         "events": [ev] + ctx.tool_events[n0:]})
        return outs

    async def _single(self, s: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self.ctx
        if s["action"] in ("cot", "got"):
            v = self.step_vars(s)
            context = f"Dependency outputs:\n{v['dependency_outputs']}\n\nDependency files:\n{v['dependency_files']}"
            fn = ctx.reasoner.cot if s["action"] == "cot" else ctx.reasoner.got
            res = await fn(s["id"], s["goal"], context, s["budget"], v)
            written, wevs = self.apply_writes(s, res.get("text", ""), f"step:{s['id']}") if s["writes"] else ([], [])
            if s["action"] == "got" and not ctx.tms.has(f"step:{s['id']}"):
                ctx.tms.premise(f"step:{s['id']}", f"got step {s['id']} completed (best node {res.get('best')})", "step",
                                {"kind": "got"}, informant="engine:got")
            ctx.step_outputs[s["id"]] = res.get("conclusion") or res.get("text", "")
            evs = list(res.get("events") or [])
            if s["action"] == "got":
                evs.append({"kind": "got", "id": s["id"], "node": f"step:{s['id']}", "goal": truncate_head(s["goal"], 200),
                            "output_preview": truncate_middle(res.get("text", ""), ctx.lim("analysis_preview_chars", 1500))})
            return {"step": s["id"], "ok": bool(res.get("text")), "written": written, "events": evs + wevs}
        n0 = len(ctx.tool_events)
        args = s["inputs"].get("args") if isinstance(s["inputs"].get("args"), dict) else {k: v for k, v in s["inputs"].items() if k != "goal"}
        r = ctx.forge.call_tool(s["tool"], args, author=f"step:{s['id']}")
        ctx.tms.premise(f"step:{s['id']}", f"tool step {s['id']} ({s['tool']}) ok={r.get('ok')}", "step", {"kind": "tool"},
                        informant="engine:tool")
        ctx.step_outputs[s["id"]] = compact_json(r, ctx.lim("dep_output_chars", 4000))
        return {"step": s["id"], "ok": bool(r.get("ok")), "written": [], "events": ctx.tool_events[n0:]}

    async def run_level(self, level: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        skill_steps = [s for s in level if s["action"] == "skill"]
        tasks = [self._skill_batch(skill_steps)] if skill_steps else []
        tasks += [self._single(s) for s in level if s["action"] != "skill"]
        groups = await asyncio.gather(*tasks)
        return [o for g in groups for o in (g if isinstance(g, list) else [g])]

    async def run_steps(self, steps: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
        ctx = self.ctx
        self.register(steps)
        outs: List[Dict[str, Any]] = []
        pending: List[asyncio.Task] = []
        overlap = bool(ctx.cfg.get("analysis.overlap_levels", True))
        levels = dependency_levels(steps)
        for li, level in enumerate(levels):
            if ctx.time_left() < float(ctx.cfg.get("loop.step_reserve_s", 60)):
                for lv in levels[li:]:
                    for s in lv:
                        ctx.tms.premise(f"skipped:{s['id']}", f"step {s['id']} skipped: item time budget exhausted", "skip",
                                        informant="engine")
                break
            lo = await self.run_level(level)
            for o in lo:
                self.results[o["step"]] = o
            ctx.executed_steps.extend(s["id"] for s in level)
            events = [e for o in lo for e in o["events"]]
            if overlap:
                pending.append(asyncio.ensure_future(ctx.analyst.analyze(events, f"{label}_L{li}")))
            else:
                await ctx.analyst.analyze(events, f"{label}_L{li}")
            outs.extend(lo)
        if pending:
            await asyncio.gather(*pending)
        return outs


# ------------------------------------------------------------------------------------------------------------------
# Orchestrateurs
# ------------------------------------------------------------------------------------------------------------------
class DeterministicOrchestrator:
    mode = "deterministic"

    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx

    async def run_round(self, steps: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        outs = await self.ctx.executor.run_steps(steps, label)
        return {"executed": [o["step"] for o in outs], "tool_calls": 0}


class _AgenticOrchestrator:
    """Base des modes hybride et ReAct : agent ADK avec outils, callbacks d'invariants."""

    mode = "agentic"
    skill_key = ""
    tool_names: Tuple[str, ...] = ()

    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx
        self.state: Dict[str, Any] = {}

    # ---- description des outils (lue dans le dépôt de tools) -------------------------------------------------------
    def _doc(self, name: str) -> str:
        spec = self.ctx.tools.builtins.get(name) or self.ctx.tools.meta.get(name) or {}
        lines = [str(spec.get("description") or name)]
        for p, d in (spec.get("params") or {}).items():
            lines.append(f"    {p}: {d}")
        return "\n".join(lines)

    def _compact(self, res: Dict[str, Any]) -> Dict[str, Any]:
        limit = self.ctx.lim("agent_tool_result_chars", 2500)
        raw = json.dumps(res, ensure_ascii=False, default=str)
        if len(raw) <= limit:
            return res
        return {"ok": res.get("ok"), "summary": truncate_head(raw, limit)}

    def _tools(self, label: str) -> List[Callable]:
        ctx, st = self.ctx, self.state
        ex: StepExecutor = ctx.executor

        async def run_steps(step_ids: list[str]) -> dict:
            wanted = [ex.index[i] for i in step_ids if i in ex.index and i in st["pending"]]
            unknown = [i for i in step_ids if i not in ex.index]
            if not wanted:
                return {"ok": False, "error": f"no runnable step among {step_ids}", "pending": sorted(st["pending"])}
            outs = await ex.run_steps(wanted, f"{label}_c{st['calls']}")
            for o in outs:
                st["pending"].discard(o["step"])
            return {"ok": True, "unknown": unknown, "pending": sorted(st["pending"]),
                    "results": [{"step": o["step"], "ok": o["ok"], "truncated": o.get("truncated", False),
                                 "written": o.get("written", [])} for o in outs]}

        async def spawn_agents(skill: str, goals: list[str], budget: int) -> dict:
            if not ctx.skills.has(skill):
                return {"ok": False, "error": f"unknown skill {skill}", "skills": [s["name"] for s in ctx.skills.catalog()]}
            sk = ctx.skills.get(skill)
            cap = int(ctx.cfg.get("budgets.spawn_max_tokens", sk.budget_max))
            b = min(sk.clamp_budget(int(budget or 0) or None), cap)
            specs = [ctx.spec_for(sk, {"goal": g, "mode": "create"}, b, name=f"spawn_{st['calls']}_{i}")
                     for i, g in enumerate(goals[: int(ctx.cfg.get("orchestration.max_spawn", 4))])]
            ctx.agents_spawned += len(specs)
            results = await ctx.rt.run_parallel(specs)
            evs, outs = [], []
            for sp, r in zip(specs, results):
                ctx.record_result(sp.name, "skill", r)
                evs.append(ctx.event_for(sp.name, "skill", r, goal=truncate_head(goals[len(outs)], 200)))
                outs.append({"agent": sp.name, "budget": b, "tokens": r.tokens, "truncated": r.truncated,
                             "output": truncate_middle(r.text, ctx.lim("spawn_output_chars", 1200))})
            await ctx.analyst.analyze(evs, f"{label}_spawn{st['calls']}")
            return {"ok": True, "agents": outs}

        async def write_file(path: str, content: str) -> dict:
            return self._compact(ctx.forge.write_file(path, content, author=self.mode))

        async def delegate_file(path: str, goal: str, budget: int) -> dict:
            skill_name = str(ctx.cfg.require("orchestration.delegate_skill"))
            sid = f"deleg_{st['calls']}_{sha8(path + goal)}"
            step = {"id": sid, "action": "skill", "skill": skill_name, "inputs": {"goal": goal}, "goal": goal,
                    "writes": [path], "depends_on": [], "budget": ctx.skills.get(skill_name).clamp_budget(int(budget or 0) or None),
                    "mode": "create" if path not in ctx.ws.project_files() else "repair"}
            outs = await ex.run_steps([step], f"{label}_d{st['calls']}")
            o = outs[0] if outs else {}
            return {"ok": bool(o.get("ok")), "written": o.get("written", []), "truncated": o.get("truncated", False),
                    "syntax": {p: ctx.tms.is_in(f"syntax_ok:{p}@{ctx.forge.versions.get(p)}") for p in o.get("written", [])}}

        async def read_file(path: str) -> dict:
            return ctx.forge.read_file(path, ctx.lim("agent_read_chars", 6000), author=self.mode)

        async def list_files() -> dict:
            return ctx.forge.list_files(author=self.mode)

        async def check_syntax(path: str) -> dict:
            return self._compact(ctx.forge.check_syntax(path, author=self.mode))

        async def run_project() -> dict:
            return self._compact(ctx.forge.run_project(author=self.mode))

        async def jtms_query(text: str) -> dict:
            return ctx.forge.jtms_query(text, ctx.lim("jtms_context_items", 20), author=self.mode)

        async def cot(problem: str) -> dict:
            sid = f"cot_{st['calls']}_{sha8(problem)}"
            res = await ctx.reasoner.cot(sid, problem, "", None)
            await ctx.analyst.analyze(res["events"], sid)
            return {"ok": True, "conclusion": truncate_middle(res["conclusion"], ctx.lim("spawn_output_chars", 1200)),
                    "trace": f"thoughts/cot_{sid}.md"}

        async def got(problem: str) -> dict:
            sid = f"got_{st['calls']}_{sha8(problem)}"
            res = await ctx.reasoner.got(sid, problem, "", None)
            await ctx.analyst.analyze(res["events"], sid)
            return {"ok": bool(res.get("text")), "best": res.get("best"),
                    "result": truncate_middle(res.get("text", ""), ctx.lim("spawn_output_chars", 1200))}

        async def call_tool(name: str, args_json: str) -> dict:
            try:
                args = json.loads(args_json or "{}")
            except json.JSONDecodeError as e:
                return {"ok": False, "error": f"args_json is not valid JSON: {e}"}
            return self._compact(ctx.forge.call_tool(name, args if isinstance(args, dict) else {}, author=self.mode))

        async def forge_tool(purpose: str) -> dict:
            skill_name = str(ctx.cfg.require("orchestration.tool_forge_skill"))
            sid = f"forge_{st['calls']}_{sha8(purpose)}"
            res = await ctx.run_skill(skill_name, {"purpose": purpose, "allowed_imports": ctx.cfg.get("tools.allowed_imports") or [],
                                                   "existing_tools": [t["name"] for t in ctx.tools.catalog()]}, step_id=sid)
            out = handle_forge_output(ctx, ctx.skills.get(skill_name), sid, res.text)
            return out or {"ok": False, "reason": f"skill {skill_name} does not produce tools"}

        async def finish(summary: str, tool_context: ToolContext) -> dict:
            st["finished"] = True
            st["summary"] = truncate_head(summary, 800)
            tool_context.actions.skip_summarization = True
            return {"ok": True, "pending": sorted(st.get("pending", set()))}

        available = {f.__name__: f for f in (run_steps, spawn_agents, write_file, delegate_file, read_file, list_files,
                                              check_syntax, run_project, jtms_query, cot, got, call_tool, forge_tool, finish)}
        tools = []
        for name in self.tool_names:
            fn = available[name]
            fn.__doc__ = self._doc(name)
            tools.append(fn)
        return tools

    # ---- callbacks d'invariants -------------------------------------------------------------------------------------
    async def _before(self, tool: Any, args: Dict[str, Any], tool_context: Any) -> Optional[Dict[str, Any]]:
        ctx, st = self.ctx, self.state
        st["calls"] += 1
        st["events_mark"] = len(ctx.tool_events)
        ctx.ws.event(f"{self.mode}_tool_call", tool=tool.name, n=st["calls"], args=truncate_head(compact_json(args, 400), 400))
        if tool.name == "finish":
            return None
        if st["calls"] > int(ctx.cfg.get("orchestration.max_tool_calls", 30)):
            return {"ok": False, "error": "tool-call budget for this round is exhausted: call finish now"}
        if ctx.time_left() < float(ctx.cfg.get("loop.step_reserve_s", 60)):
            return {"ok": False, "error": "time budget for this item is exhausted: call finish now"}
        if ctx.complex and not ctx.plan and "plan_before_complex_execution" in ctx.wf.invariants:
            return {"ok": False, "error": "invariant: a validated plan is required before executing a complex task"}
        return None

    async def _after(self, tool: Any, args: Dict[str, Any], tool_context: Any, tool_response: Any) -> Optional[Dict[str, Any]]:
        ctx, st = self.ctx, self.state
        evs = ctx.tool_events[st.get("events_mark", len(ctx.tool_events)):]
        if evs:
            await ctx.analyst.analyze(evs, f"{self.mode}_tool{st['calls']}")
        return None

    def instruction_vars(self, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        ctx = self.ctx
        view = [{"id": s["id"], "action": s["action"], "skill": s.get("skill"), "tool": s.get("tool"),
                 "goal": truncate_head(s["goal"], 240), "writes": s["writes"], "depends_on": s["depends_on"], "budget": s["budget"]}
                for s in steps]
        return {"steps": view, "gaps": ctx.gaps or "(none)", "round": ctx.iteration,
                "max_tool_calls": int(ctx.cfg.get("orchestration.max_tool_calls", 30)),
                "tools": [{"name": n, "description": self._doc(n).split("\n")[0]} for n in self.tool_names],
                "skills": [{"name": s["name"], "description": truncate_head(s["description"], 160)} for s in ctx.skills.catalog()]}

    async def run_round(self, steps: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        ctx = self.ctx
        ctx.executor.register(steps)
        self.state = {"calls": 0, "pending": {s["id"] for s in steps}, "finished": False}
        skill = ctx.skills.get(str(ctx.cfg.require(self.skill_key)))
        spec = ctx.spec_for(skill, self.instruction_vars(steps), name=f"{self.mode}_{label}")
        agent = ctx.rt.make_agent(spec, tools=self._tools(label), before_tool_callback=self._before,
                                  after_tool_callback=self._after)
        ctx.agents_spawned += 1
        run_cfg = RunConfig(max_llm_calls=int(ctx.cfg.get("orchestration.max_llm_calls", 40)))
        error = None
        try:
            text, _, meta = await asyncio.wait_for(ctx.rt.run_agent(agent, run_config=run_cfg),
                                                   timeout=max(30.0, ctx.time_left() - float(ctx.cfg.get("loop.step_reserve_s", 60)) / 2))
            ctx.rt.account(meta)
        except asyncio.TimeoutError:
            text, error = "", "timeout"
        except Exception as e:  # l'échec de l'agent est un résultat, inscrit dans le JTMS
            text, error = "", f"{type(e).__name__}: {e}"[:400]
        ctx.ws.write_text(ctx.ws.snapshot_name("thoughts", "md", f"{self.mode}_{label}"), text or "")
        node = f"step:{self.mode}_{label}"
        ctx.tms.premise(node, f"{self.mode} agent round {label}: {self.state['calls']} tool calls, finished={self.state['finished']}, error={error}",
                        "step", {"kind": self.mode}, informant=f"engine:{self.mode}")
        for sid in sorted(self.state["pending"]):
            ctx.tms.justify(f"not_executed:{sid}", f"plan step {sid} was not executed by the {self.mode} agent", [node], [],
                            f"engine:{self.mode}", "skip")
        if error:
            ctx.errors.append(f"{self.mode} {label}: {error}")
        return {"executed": sorted({s["id"] for s in steps} - self.state["pending"]), "tool_calls": self.state["calls"],
                "finished": self.state["finished"], "error": error}


class HybridOrchestrator(_AgenticOrchestrator):
    mode = "hybrid"
    skill_key = "orchestration.conductor_skill"
    tool_names = ("run_steps", "spawn_agents", "delegate_file", "read_file", "list_files", "check_syntax", "run_project",
                  "jtms_query", "cot", "got", "call_tool", "forge_tool", "finish")


class ReactOrchestrator(_AgenticOrchestrator):
    mode = "react"
    skill_key = "orchestration.react_skill"
    tool_names = ("write_file", "delegate_file", "read_file", "list_files", "check_syntax", "run_project", "spawn_agents",
                  "jtms_query", "cot", "got", "call_tool", "forge_tool", "finish")

    async def run_round(self, steps: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        res = await super().run_round(steps, label)
        res["executed"] = []
        return res


ORCHESTRATORS = {"deterministic": DeterministicOrchestrator, "hybrid": HybridOrchestrator, "react": ReactOrchestrator}


def make_orchestrator(ctx: TaskContext):
    mode = str(ctx.cfg.require("orchestration.mode"))
    if mode not in ORCHESTRATORS:
        raise ValueError(f"orchestration.mode inconnu : {mode} (choix : {sorted(ORCHESTRATORS)})")
    return ORCHESTRATORS[mode](ctx)
