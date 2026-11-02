"""Contexte d'une tâche SkillForge : état partagé par les phases, l'exécuteur de plan, CoT/GoT et l'analyste.

Rend les skills avec un jeu de variables standard (le skill n'utilise que celles qu'il cite) et inscrit chaque appel de
skill dans l'espace de travail (sortie sur disque, point 12) et dans le JTMS (prémisse d'étape, troncature).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from local_llm_adk.skillforge_moa.adk_runtime import AdkRuntime, AgentResult, AgentSpec
from local_llm_adk.skillforge_moa.config import SkillForgeConfig
from local_llm_adk.skillforge_moa.skills import Skill, SkillRepository
from local_llm_adk.skillforge_moa.textutil import compact_json, slug, truncate_head, truncate_middle
from local_llm_adk.skillforge_moa.toolforge_bridge import ToolForge, ToolRepository
from local_llm_adk.skillforge_moa.workflow import Workflow
from local_llm_adk.skillforge_moa.workspace import Workspace


@dataclass
class TaskContext:
    prompt: str
    cfg: SkillForgeConfig
    skills: SkillRepository
    wf: Workflow
    ws: Workspace
    tms: Any
    persist: Optional[Any]
    rt: AdkRuntime
    tools: ToolRepository
    forge: ToolForge
    t0: float
    deadline: float
    complex: Optional[bool] = None
    deliverable: Optional[str] = None
    triage: Dict[str, Any] = field(default_factory=dict)
    requirements: List[Dict[str, Any]] = field(default_factory=list)
    plan: Optional[Dict[str, Any]] = None
    pending_steps: List[Dict[str, Any]] = field(default_factory=list)
    gaps: List[Dict[str, Any]] = field(default_factory=list)
    iteration: int = 0
    completeness: List[Dict[str, Any]] = field(default_factory=list)
    final_text: str = ""
    answer_text: str = ""
    step_outputs: Dict[str, str] = field(default_factory=dict)
    executed_steps: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    tool_events: List[Dict[str, Any]] = field(default_factory=list)
    agents_spawned: int = 0
    loop_phase: Optional[Dict[str, Any]] = None
    analyst: Any = None
    reasoner: Any = None
    executor: Any = None
    orchestrator: Any = None
    export_dir: Optional[str] = None
    phase_log: List[Dict[str, Any]] = field(default_factory=list)

    # ---- temps --------------------------------------------------------------------------------------------------
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def time_left(self) -> float:
        return self.deadline - time.perf_counter()

    # ---- variables standard ---------------------------------------------------------------------------------------
    def lim(self, key: str, default: int) -> int:
        return int(self.cfg.get(f"limits.{key}", default))

    def project_tree(self) -> str:
        files = self.ws.project_files()
        if not files:
            return "(no files yet)"
        lines = []
        for f in files:
            n = (self.ws.project / f).read_text(encoding="utf-8", errors="replace").count("\n")
            lines.append(f"- {f} ({n} lines)")
        return "\n".join(lines)

    def files_digest(self, max_total: Optional[int] = None, per_file: Optional[int] = None,
                     only: Optional[List[str]] = None) -> str:
        total = max_total or self.lim("files_digest_chars", 24000)
        each = per_file or self.lim("file_context_chars", 6000)
        selected = [f for f in self.ws.project_files() if only is None or f in only]
        if not selected:
            return "(no files)"
        raw_map = {f: (self.ws.project / f).read_text(encoding="utf-8", errors="replace") for f in selected}
        overhead = 64 * len(selected)
        avail = max(800 * len(selected), total - overhead)
        share = max(800, avail // len(selected))
        small_used = sum(len(t) for t in raw_map.values() if len(t) <= share)
        large_count = sum(1 for t in raw_map.values() if len(t) > share)
        large_cap = min(each, max(share, (avail - small_used) // max(1, large_count)))
        out: List[str] = []
        for f in selected:
            raw = raw_map[f]
            n_lines = raw.count("\n")
            ver = self.forge.versions.get(f) if self.forge else None
            syn = ""
            if ver and self.tms is not None:
                if self.tms.is_in(f"syntax_ok:{f}@{ver}"):
                    syn = ", syntax_ok"
                elif self.tms.is_in(f"syntax_error:{f}@{ver}"):
                    syn = ", syntax_error"
            cap = min(each, len(raw)) if len(raw) <= share else large_cap
            body = truncate_middle(raw, cap)
            out.append(f"### `{f}` ({n_lines} lines{syn})\n```\n{body}\n```")
        return "\n\n".join(out)

    def jtms_context(self, terms: List[str], limit: Optional[int] = None) -> str:
        return self.tms.context(terms, limit=limit or self.lim("jtms_context_items", 20))

    def experience(self, terms: List[str]) -> str:
        if self.persist is None:
            return "(no persistent experience)"
        return self.persist.context(terms, limit=self.lim("experience_items", 12))

    def base_vars(self) -> Dict[str, Any]:
        plan = self.plan or {}
        return {
            "task": self.prompt,
            "requirements": self.requirements or [],
            "plan_summary": plan.get("summary", ""),
            "contract": plan.get("contract", ""),
            "planned_files": plan.get("files", []),
            "deliverable": self.deliverable or plan.get("deliverable") or "",
            "project_tree": self.project_tree(),
            "iteration": self.iteration,
        }

    # ---- skills ---------------------------------------------------------------------------------------------------
    def spec_for(self, skill: Skill, variables: Dict[str, Any], budget: Optional[int] = None, name: Optional[str] = None,
                 role: Optional[str] = None, temperature: Optional[float] = None, meta: Optional[Dict[str, Any]] = None) -> AgentSpec:
        b = skill.clamp_budget(budget)
        vars_all = {**self.base_vars(), **variables, "budget": b}
        if "jtms" not in variables and "{{jtms}}" in skill.body.replace(" ", ""):
            vars_all["jtms"] = self.jtms_context([skill.name, str(variables.get("goal", "")), str(variables.get("path", ""))])
        if "experience" not in variables and "{{experience}}" in skill.body.replace(" ", ""):
            vars_all["experience"] = self.experience([skill.name, str(variables.get("goal", ""))])
        if "catalog" not in variables and "{{catalog}}" in skill.body.replace(" ", ""):
            vars_all["catalog"] = [s["name"] for s in self.skills.catalog()]
        for v in skill.variables():
            vars_all.setdefault(v, "")
        return AgentSpec(name=name or skill.name.replace("-", "_"), instruction=skill.render(vars_all),
                         role=role or skill.model_role, budget=b,
                         temperature=skill.temperature if temperature is None else float(temperature),
                         meta={"skill": skill.name, "output": skill.output, **(meta or {})})

    def record_result(self, step_id: str, kind: str, res: AgentResult, extra: Optional[Dict[str, Any]] = None) -> str:
        """Écrit la sortie sur disque et inscrit l'étape dans le JTMS ; retourne la clé du nœud d'étape."""
        rel = self.ws.snapshot_name("thoughts", "md", slug(step_id, 40))
        header = (f"<!-- step={step_id} kind={kind} skill={res.meta.get('skill')} model={res.model} budget={res.budget} "
                  f"tokens={res.tokens} truncated={res.truncated} error={res.error} -->\n")
        self.ws.write_text(rel, header + (res.text or ""))
        self.step_outputs[step_id] = res.text or ""
        node = f"step:{step_id}"
        status = "failed" if res.error else ("truncated" if res.truncated else "completed")
        self.tms.premise(node, f"{kind} {res.meta.get('skill', '')} step {step_id} {status} ({res.tokens}/{res.budget} tokens, model {res.model})",
                         "step", {"kind": kind, "skill": res.meta.get("skill"), "path": rel, "status": status, **(extra or {})},
                         informant=f"engine:{kind}")
        if res.truncated:
            self.tms.justify(f"truncated:{step_id}", f"output of step {step_id} was truncated at its budget of {res.budget} tokens",
                             [node], [], "engine", "truncation", {"budget": res.budget})
        if res.error:
            self.errors.append(f"{step_id}: {res.error}")
        self.ws.event(kind, step=step_id, skill=res.meta.get("skill"), out=rel, **res.to_dict())
        return node

    async def run_skill(self, skill_name: str, variables: Dict[str, Any], step_id: Optional[str] = None,
                        budget: Optional[int] = None, kind: str = "skill", role: Optional[str] = None,
                        temperature: Optional[float] = None) -> AgentResult:
        skill = self.skills.get(skill_name)
        sid = step_id or f"{skill_name}_{self.ws.next_seq()}"
        spec = self.spec_for(skill, variables, budget, name=sid, role=role, temperature=temperature)
        self.agents_spawned += 1
        res = await self.rt.run_one(spec)
        self.record_result(sid, kind, res)
        return res

    def event_for(self, step_id: str, kind: str, res: Optional[AgentResult] = None, **fields: Any) -> Dict[str, Any]:
        ev = {"kind": kind, "id": step_id, "node": f"step:{step_id}"}
        if res is not None:
            ev.update({"skill": res.meta.get("skill"), "tokens": res.tokens, "budget": res.budget,
                       "truncated": res.truncated, "error": res.error,
                       "output_preview": truncate_middle(res.text or "", self.lim("analysis_preview_chars", 1500))})
        ev.update(fields)
        return ev

    def summary_json(self, data: Any, key: str = "summary_json_chars", default: int = 4000) -> str:
        return compact_json(data, self.lim(key, default))

    def note(self, phase: str, **fields: Any) -> None:
        rec = {"phase": phase, "t": round(self.elapsed(), 1), **fields}
        self.phase_log.append(rec)
        self.ws.event("phase", **rec)

    def short(self, text: str, key: str, default: int) -> str:
        return truncate_head(text or "", self.lim(key, default))


def dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=1, default=str)
