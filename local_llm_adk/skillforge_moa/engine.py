"""SkillForge MoA — moteur (tag `topo_adk_skillforge_moa`) : interprète générique du workflow lu sur disque.

Par item : espace de travail, JTMS de tâche (+ JTMS persistant entre items/runs si la config le demande), puis les
phases du workflow dans l'ordre du fichier :
  gate     → skill de triage (ou plan systématique selon `gate.mode`) : tâche complexe ou simple ;
  skill    → skill de contrôle (ex. extraction des exigences R1…Rn, écrites sur disque et dans le JTMS) ;
  plan     → skill `plan` : plan JSON validé (une nouvelle tentative avec les erreurs) ; échec → `on_failure` ;
  loop     → boucle de complétude ADK `LoopAgent` [tour d'exécution, porte de complétude] ; le tour exécute le plan
             (orchestrateur) ou un skill ; la porte exécute le projet, évalue chaque exigence, transforme les manques en
             nouvelles étapes (replan) ; arrêt quand tout est prouvé ou aux limites de la config ;
  deliver  → arborescence + fichiers (copie dans `deliver.export_root`) ou document assemblé, ou réponse directe.
Aucune valeur de domaine dans ce fichier : prompts = skills, ordre = workflow, budgets/seuils/modèles = config.
"""
from __future__ import annotations

import asyncio
import datetime
import json
import shutil
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from google.adk.agents import BaseAgent, LoopAgent
from google.adk.events import Event, EventActions

from local_llm_adk.architectures.base_architecture import ArchitectureOutput, BaseArchitecture
from local_llm_adk.skillforge_moa.adk_runtime import AdkRuntime, run_sync
from local_llm_adk.skillforge_moa.analysis import STATUSES, ExecutionAnalyst
from local_llm_adk.skillforge_moa.config import REPO_ROOT, SkillForgeConfig, load_config, resolve_path
from local_llm_adk.skillforge_moa.context import TaskContext
from local_llm_adk.skillforge_moa.jtms import load_tms, make_tms
from local_llm_adk.skillforge_moa.orchestrators import StepExecutor, make_orchestrator
from local_llm_adk.skillforge_moa.planning import validate_plan
from local_llm_adk.skillforge_moa.reasoning import Reasoner
from local_llm_adk.skillforge_moa.skills import SkillRepository
from local_llm_adk.skillforge_moa.textutil import compact_json, extract_json, slug, truncate_head, truncate_middle
from local_llm_adk.skillforge_moa.toolforge_bridge import ToolForge, ToolRepository
from local_llm_adk.skillforge_moa.workflow import WorkflowError, load_workflow, validate_workflow
from local_llm_adk.skillforge_moa.workspace import Workspace


def _cfg_value(cfg: SkillForgeConfig, v: Any, default: Any = None) -> Any:
    """Valeur littérale ou référence `cfg:<clé>` vers la config (le workflow ne duplique pas les seuils)."""
    if isinstance(v, str) and v.startswith("cfg:"):
        return cfg.get(v[4:], default)
    return default if v is None else v


def _as_bool(v: Any) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "yes", "complex", "1"):
        return True
    if isinstance(v, str) and v.strip().lower() in ("false", "no", "simple", "0"):
        return False
    return None


class _RoundAgent(BaseAgent):
    engine: Any = None

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        meta = await self.engine.loop_round()
        yield Event(author=self.name, invocation_id=ctx.invocation_id, custom_metadata={"skillforge_round": meta})


class _GateAgent(BaseAgent):
    engine: Any = None

    async def _run_async_impl(self, ctx) -> AsyncGenerator[Event, None]:
        stop, meta = await self.engine.loop_gate()
        yield Event(author=self.name, invocation_id=ctx.invocation_id, custom_metadata={"skillforge_gate": meta},
                    actions=EventActions(escalate=bool(stop)))


class TaskRun:
    """Interprète du workflow pour un item."""

    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx
        self.last_evidence: Dict[str, Any] = {}

    # ---- interprétation des phases ----------------------------------------------------------------------------------
    async def run(self) -> None:
        ctx = self.ctx
        for ph in ctx.wf.phases:
            when = ph.get("when", "always")
            if when != "always":
                if ctx.complex is None:
                    raise WorkflowError(f"phase {ph.get('id')} conditionnelle placée avant la porte de complexité")
                if (when == "complex") != bool(ctx.complex):
                    continue
            t = time.perf_counter()
            await getattr(self, f"phase_{ph['type']}")(ph)
            ctx.note(str(ph.get("id") or ph["type"]), seconds=round(time.perf_counter() - t, 1))

    async def phase_gate(self, ph: Dict[str, Any]) -> None:
        ctx = self.ctx
        if ctx.cfg.get("gate.mode") == "always_plan":
            ctx.complex = True
            ctx.tms.premise("gate:complex", "gate: every task is planned (gate.mode=always_plan)", "gate", informant="config")
            return
        res = await ctx.run_skill(ph["skill"], {}, step_id="gate", kind="control")
        data = extract_json(res.text)
        decided = _as_bool(data.get("complex")) if isinstance(data, dict) else None
        if decided is None:
            decided = bool((ph.get("on_failure") or {}).get("complex", True))
            ctx.tms.justify("gate:unparsed", "gate output was not usable; workflow on_failure applied", ["step:gate"], [],
                            "engine", "gate")
        ctx.complex = decided
        ctx.triage = data if isinstance(data, dict) else {}
        deliv = str(ctx.triage.get("deliverable") or "").lower()
        ctx.deliverable = deliv if deliv in ("files", "text") else None
        key = "gate:complex" if decided else "gate:simple"
        ctx.tms.justify(key, f"task judged {'complex' if decided else 'simple'}: {truncate_head(str(ctx.triage.get('reason', '')), 200)}",
                        ["step:gate"], [], f"skill:{ph['skill']}", "gate")

    async def phase_skill(self, ph: Dict[str, Any]) -> None:
        ctx = self.ctx
        sid = str(ph.get("id") or ph["skill"])
        res = await ctx.run_skill(ph["skill"], {}, step_id=sid, kind="control")
        if ph.get("produces") == "requirements":
            data = extract_json(res.text)
            rows = data.get("requirements") if isinstance(data, dict) else data
            reqs = []
            for i, r in enumerate(rows if isinstance(rows, list) else []):
                if isinstance(r, dict) and str(r.get("text") or "").strip():
                    rid = str(r.get("id") or f"R{i + 1}").strip()[:12]
                    reqs.append({"id": rid, "text": truncate_head(str(r["text"]).strip(), 400),
                                 "verify": truncate_head(str(r.get("verify") or ""), 240)})
            reqs = reqs[: ctx.lim("max_requirements", 12)]
            ctx.requirements = reqs
            ctx.ws.write_json("requirements.json", reqs)
            for r in reqs:
                ctx.tms.justify(f"requirement:{r['id']}", f"{r['id']}: {r['text']}", [f"step:{sid}"], [],
                                f"skill:{ph['skill']}", "requirement")
            if not reqs:
                ctx.tms.justify("requirements:none", "no requirement could be extracted", [f"step:{sid}"], [], "engine", "requirement")

    async def phase_plan(self, ph: Dict[str, Any]) -> None:
        ctx = self.ctx
        vars_ = self._plan_vars("create")
        plan, errors = None, ["no attempt"]
        for attempt in range(1 + int(_cfg_value(ctx.cfg, ph.get("retries"), 1))):
            res = await ctx.run_skill(ph["skill"], vars_, step_id=f"plan{attempt}", kind="control")
            plan, errors = validate_plan(extract_json(res.text), ctx, mode="create")
            if not errors:
                break
            vars_["validation_errors"] = errors
            vars_["previous_plan"] = truncate_head(res.text, ctx.lim("previous_plan_chars", 6000))
        if errors or plan is None:
            ctx.errors.append(f"plan invalide : {errors[:4]}")
            ctx.tms.premise("plan:failed", f"plan validation failed: {truncate_head('; '.join(errors), 300)}", "plan_failure",
                            informant="engine")
            ctx.ws.write_json("plan_errors.json", errors)
            fallback = ph.get("on_failure") or {}
            if "complex" in fallback:
                ctx.complex = bool(fallback["complex"])
            return
        ctx.plan = plan
        ctx.deliverable = plan["deliverable"]
        ctx.pending_steps = list(plan["steps"])
        ctx.ws.write_json("plan.json", plan)
        ctx.tms.premise("plan:validated", f"validated plan: {len(plan['steps'])} steps, deliverable {plan['deliverable']}", "plan",
                        informant=f"skill:{ph['skill']}")
        for s in plan["steps"]:
            ctx.tms.justify(f"planned:{s['id']}", f"planned {s['action']} step {s['id']} ({s.get('skill') or s.get('tool')}): {truncate_head(s['goal'], 160)}",
                            ["plan:validated"], [], f"skill:{ph['skill']}", "plan_step")

    def _plan_vars(self, mode: str) -> Dict[str, Any]:
        ctx = self.ctx
        kinds = ctx.cfg.get("plan.catalog_kinds") or None
        return {
            "mode": mode, "catalog": ctx.skills.catalog(kinds), "tools": ctx.tools.catalog(),
            "total_budget": int(ctx.cfg.get("budgets.task_total_tokens") if mode == "create" else ctx.cfg.get("budgets.repair_total_tokens")),
            "max_steps": int(ctx.cfg.get("plan.max_steps") if mode == "create" else ctx.cfg.get("plan.max_repair_steps")),
            "deliverable_hint": ctx.deliverable or "", "triage": ctx.triage or "",
            "experience": ctx.experience(["skill:", "tool:", "truncated", "budget"]),
            "validation_errors": "", "previous_plan": "",
        }

    async def phase_loop(self, ph: Dict[str, Any]) -> None:
        ctx = self.ctx
        ctx.loop_phase = ph
        ctx.iteration = 0
        max_it = max(1, int(_cfg_value(ctx.cfg, ph.get("max_iterations"), 1)))
        name = slug(str(ph.get("id") or "loop"), 20).replace("-", "_")
        loop = LoopAgent(name=f"loop_{name}", max_iterations=max_it,
                         sub_agents=[_RoundAgent(name=f"round_{name}", engine=self), _GateAgent(name=f"gate_{name}", engine=self)])
        await ctx.rt.run_agent(loop)

    async def loop_round(self) -> Dict[str, Any]:
        ctx = self.ctx
        ph = ctx.loop_phase or {}
        ctx.iteration += 1
        n = ctx.iteration
        execute = str(ph.get("execute") or "")
        if execute == "orchestrator":
            steps, ctx.pending_steps = ctx.pending_steps, []
            if not steps:
                return {"round": n, "executed": [], "note": "no pending steps"}
            return {"round": n, **(await ctx.orchestrator.run_round(steps, f"round{n}"))}
        if execute.startswith("skill:"):
            skill = execute.split(":", 1)[1]
            vars_ = {"mode": "create" if n == 1 else "repair", "feedback": ctx.gaps or "",
                     "previous_answer": truncate_middle(ctx.answer_text, ctx.lim("previous_answer_chars", 12000)) if n > 1 else ""}
            res = await ctx.run_skill(skill, vars_, step_id=f"answer{n}", kind="skill")
            if (res.text or "").strip():
                ctx.answer_text = res.text
            await ctx.analyst.analyze([ctx.event_for(f"answer{n}", "skill", res, goal="answer the task")], f"answer{n}")
            return {"round": n, "skill": skill, "tokens": res.tokens, "truncated": res.truncated}
        raise WorkflowError(f"loop.execute inconnu : {execute!r}")

    async def loop_gate(self) -> Tuple[bool, Dict[str, Any]]:
        ctx = self.ctx
        ph = ctx.loop_phase or {}
        n = ctx.iteration
        evidence: Dict[str, Any] = {}
        has_files = bool(ctx.ws.project_files())
        if has_files and ctx.deliverable != "text":
            n0 = len(ctx.tool_events)
            for tool in ph.get("evidence_tools") or []:
                evidence[tool] = ctx.forge.call_tool(tool, {}, author="completeness")
            await ctx.analyst.analyze(ctx.tool_events[n0:], f"evidence{n}")
        self.last_evidence = evidence
        text_deliverable = ctx.deliverable == "text" or not has_files
        answer = (self.assemble_text() if has_files else ctx.answer_text) if text_deliverable else ""
        res = await ctx.run_skill(ph["evaluate"], {
            "requirements": ctx.requirements or "(none extracted: derive the implicit requirements from the task)",
            "evidence": compact_json(evidence, ctx.lim("evidence_chars", 3000)) if evidence else "(no execution evidence)",
            "files_digest": ctx.files_digest() if (has_files and not text_deliverable) else "(no files)",
            "answer": truncate_middle(answer, ctx.lim("answer_eval_chars", 14000)) if answer else "(see files)",
            "jtms": ctx.jtms_context(["requirement", "syntax_error", "project_fail", "truncated", "missing_output"]),
        }, step_id=f"eval{n}", kind="control")
        data = extract_json(res.text)
        rows = data.get("requirements") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        statuses = []
        support = [f"step:eval{n}"]
        for key in ("project_ok", "project_fail"):
            tree = (evidence.get("run_project") or {}).get("tree")
            if tree and ctx.tms.has(f"{key}@{tree}"):
                support.append(f"{key}@{tree}")
        for r in rows if isinstance(rows, list) else []:
            if isinstance(r, dict) and r.get("id") and str(r.get("status", "")).lower() in STATUSES:
                st = {"id": str(r["id"]), "status": str(r["status"]).lower(), "evidence": truncate_head(str(r.get("evidence") or ""), 300)}
                statuses.append(st)
                ctx.analyst.observe_requirement(st["id"], st["status"], st["evidence"], support, f"skill:{ph['evaluate']}")
        total = len(statuses)
        sat = sum(1 for s in statuses if s["status"] == "satisfied")
        part = sum(1 for s in statuses if s["status"] == "partial")
        miss = sum(1 for s in statuses if s["status"] == "missing")
        ratio = round((sat + 0.5 * part) / total, 3) if total else None
        run_ok = (evidence.get("run_project") or {}).get("ok") if "run_project" in evidence else None
        complete = bool(total) and sat == total and run_ok is not False
        if not total and isinstance(data, dict) and _as_bool(data.get("complete")) is not None:
            complete = bool(_as_bool(data.get("complete"))) and run_ok is not False
        early_ratio = float(ctx.cfg.get("loop.early_stop_ratio", 0.85))
        if (
            not complete
            and total
            and ratio is not None
            and ratio >= early_ratio
            and miss == 0
            and (run_ok is True or (run_ok is None and text_deliverable))
        ):
            complete = True
        gaps = data.get("gaps") if isinstance(data, dict) and isinstance(data.get("gaps"), list) else []
        if not gaps:
            gaps = [{"id": s["id"], "fix": s["evidence"]} for s in statuses if s["status"] != "satisfied"]
            if run_ok is False:
                gaps.append({"id": "run", "fix": truncate_head(str((evidence.get("run_project") or {}).get("error") or ""), 600)})
        rec = {"round": n, "ratio": ratio, "complete": complete, "run_ok": run_ok, "statuses": statuses, "gaps": gaps,
               "parsed": isinstance(data, (dict, list))}
        ctx.completeness.append(rec)
        ctx.ws.write_json(f"completeness/round_{n}.json", rec)
        ctx.tms.justify(f"{'complete' if complete else 'incomplete'}@{n}",
                        f"round {n}: {'complete' if complete else 'incomplete'} (ratio {ratio}, run_ok {run_ok})", support, [],
                        f"skill:{ph['evaluate']}", "completeness")
        max_it = max(1, int(_cfg_value(ctx.cfg, ph.get("max_iterations"), 1)))
        reserve = float(ctx.cfg.get("loop.round_reserve_s", 120))
        stop = complete or n >= max_it or ctx.time_left() < reserve
        if not stop:
            ctx.gaps = gaps
            if ph.get("replan"):
                await self.replan(ph["replan"])
                if not ctx.pending_steps:
                    stop = True
        rec["stop"] = stop
        return stop, {"round": n, "ratio": ratio, "complete": complete, "run_ok": run_ok, "stop": stop}

    async def replan(self, skill: str) -> None:
        ctx = self.ctx
        n = ctx.iteration
        vars_ = self._plan_vars("repair")
        vars_.update({"gaps": ctx.gaps, "previous_plan": compact_json([{k: s.get(k) for k in ("id", "skill", "goal", "writes")}
                                                                       for s in (ctx.plan or {}).get("steps", [])],
                                                                      ctx.lim("previous_plan_chars", 6000)),
                      "evidence": compact_json(self.last_evidence, ctx.lim("evidence_chars", 3000)) if self.last_evidence else "",
                      "files_digest": ctx.files_digest(max_total=ctx.lim("repair_digest_chars", 20000))})
        plan, errors = None, ["no attempt"]
        for attempt in range(2):
            res = await ctx.run_skill(skill, vars_, step_id=f"replan{n}_{attempt}", kind="control")
            plan, errors = validate_plan(extract_json(res.text), ctx, mode="repair", existing_ids=ctx.executor.index.keys())
            if not errors:
                break
            vars_["validation_errors"] = errors
        if errors or plan is None:
            ctx.pending_steps = []
            ctx.tms.premise(f"replan_failed@{n}", f"repair plan of round {n} invalid: {truncate_head('; '.join(errors), 240)}",
                            "plan_failure", informant="engine")
            return
        ctx.pending_steps = plan["steps"]
        ctx.ws.write_json(f"plan_repair_{n}.json", plan)
        if ctx.plan is not None:
            order = list(ctx.plan["deliver"].get("order") or [])
            ctx.plan["deliver"]["order"] = order + [p for p in plan["deliver"]["order"] if p not in order]
        ctx.tms.premise(f"replan@{n}", f"repair plan for round {n + 1}: {len(plan['steps'])} steps", "plan", informant=f"skill:{skill}")

    # ---- livraison ----------------------------------------------------------------------------------------------------
    def _ordered_files(self) -> List[str]:
        files = self.ctx.ws.project_files()
        order = [p for p in ((self.ctx.plan or {}).get("deliver") or {}).get("order") or [] if p in files]
        return order + [f for f in files if f not in order]

    def assemble_files(self, ph: Dict[str, Any]) -> str:
        from local_llm_adk.skillforge_moa.project_runner import bundle_web_page, detect_project_kinds

        ctx = self.ctx
        tpl = ph.get("template") or {}
        langs = ctx.cfg.get("deliver.fence_languages") or {}
        files = self._ordered_files()
        parts: List[str] = []
        summary = ((ctx.plan or {}).get("summary") or "").strip()
        if summary:
            parts.append(summary)
        if not (len(files) == 1 and tpl.get("omit_tree_for_single_file")):
            parts.append(str(tpl.get("tree_title", "")).strip())
            parts.append("```\n" + "\n".join(files) + "\n```")
            if tpl.get("files_title"):
                parts.append(str(tpl["files_title"]).strip())
        for f in files:
            body = (ctx.ws.project / f).read_text(encoding="utf-8", errors="replace").rstrip("\n")
            lang = langs.get(Path(f).suffix.lower(), "")
            fence = "````" if "```" in body else "```"
            parts.append(f"### `{f}`\n{fence}{lang}\n{body}\n{fence}")
        if bool(ctx.cfg.get("deliver.include_bundled_html", True)) and len(files) > 1 and "web" in detect_project_kinds(ctx.ws.project):
            bundled, problems = bundle_web_page(ctx.ws.project)
            if bundled and not problems:
                b_body = bundled.rstrip("\n")
                b_fence = "````" if "```" in b_body else "```"
                b_title = str(ctx.cfg.get("deliver.bundled_html_title", "### Self-Contained HTML Bundle (all project files inlined)"))
                parts.append(f"{b_title}\n{b_fence}html\n{b_body}\n{b_fence}")
        return "\n\n".join(p for p in parts if p)

    def assemble_text(self, preview: bool = False) -> str:
        ctx = self.ctx
        files = [f for f in self._ordered_files()]
        if not files:
            return ctx.answer_text
        return "\n\n".join((ctx.ws.project / f).read_text(encoding="utf-8", errors="replace").strip() for f in files)

    def export(self, ph: Dict[str, Any]) -> Optional[str]:
        ctx = self.ctx
        root = ctx.cfg.get("deliver.export_root")
        if not root or not ctx.ws.project_files():
            return None
        name = (ctx.plan or {}).get("deliver", {}).get("export_dir") or (ctx.plan or {}).get("summary") or "app"
        dst = resolve_path(str(root)) / f"skillforge_{slug(str(name), 40)}_{ctx.ws.root.name}"
        shutil.copytree(ctx.ws.project, dst, dirs_exist_ok=True)
        (dst / "SKILLFORGE_PROVENANCE.json").write_text(json.dumps({
            "workspace": str(ctx.ws.root.relative_to(REPO_ROOT)) if REPO_ROOT in ctx.ws.root.parents else str(ctx.ws.root),
            "last_run": self.last_evidence.get("run_project"), "completeness": ctx.completeness[-1] if ctx.completeness else None,
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return str(dst.relative_to(REPO_ROOT)) if REPO_ROOT in dst.parents else str(dst)

    async def phase_deliver(self, ph: Dict[str, Any]) -> None:
        self.deliver_now(ph)

    def deliver_now(self, ph: Optional[Dict[str, Any]] = None) -> None:
        ctx = self.ctx
        ph = ph or next((p for p in ctx.wf.phases if p.get("type") == "deliver"), {})
        has_files = bool(ctx.ws.project_files())
        if ctx.deliverable == "text" and has_files:
            ctx.final_text = self.assemble_text()
        elif has_files:
            ctx.final_text = self.assemble_files(ph)
            try:
                ctx.export_dir = self.export(ph)
            except OSError as e:
                ctx.errors.append(f"export: {e}")
        elif (ctx.answer_text or "").strip():
            ctx.final_text = ctx.answer_text
        else:
            outs = [ctx.step_outputs.get(s["id"], "") for s in (ctx.plan or {}).get("steps", [])
                    if s["action"] in ("skill", "cot", "got")]
            ctx.final_text = "\n\n".join(o.strip() for o in outs if o.strip())
        ctx.ws.write_text("final.md", ctx.final_text)


class SkillForgeMoA(BaseArchitecture):
    """Architecture SkillForge : un objet par run du harnais ; le JTMS persistant s'accumule d'item en item."""

    def __init__(self, config_path: Any, **kwargs: Any) -> None:
        super().__init__(config_path, **kwargs)
        self.architecture_tag = str(self.config.get("architecture_tag") or self.config.get("architecture_id") or "topo_adk_skillforge_moa")
        self._persist: Dict[str, Any] = {}
        self._session = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self._items = 0

    # ---- JTMS persistant ------------------------------------------------------------------------------------------------
    def _persistent(self, cfg: SkillForgeConfig) -> Optional[Any]:
        if not cfg.get("jtms.persistent"):
            return None
        kind = str(cfg.get("jtms.persistent_kind") or cfg.require("jtms.kind"))
        if kind not in self._persist:
            snap = cfg.repo_path(str(cfg.require("jtms.snapshot_dir"))) / f"{kind}.json"
            self._persist[kind] = load_tms(kind, snap)
        return self._persist[kind]

    def _quarantine_root(self, cfg: SkillForgeConfig) -> Path:
        return cfg.repo_path(str(cfg.get("quarantine.root", "quarantine"))) / self._session

    def _save_persistent(self, cfg: SkillForgeConfig, tms: Any) -> Optional[str]:
        if tms is None or cfg.get("repo.read_only"):
            return None
        path = self._quarantine_root(cfg) / "jtms" / f"{tms.kind}.json"
        tms.save(path)
        return str(path)

    # ---- exécution ------------------------------------------------------------------------------------------------------
    def execute(self, *args: Any, prompt: Optional[str] = None, task_id: str = "default_task", variant: Any = None,
                **kwargs: Any) -> ArchitectureOutput:
        if prompt is None and args:
            prompt = args[0] if isinstance(args[0], str) else ""
        if isinstance(variant, str):
            variant = json.loads(variant) if variant.strip() else None
        t0 = time.perf_counter()
        cfg = load_config(self.config, variant)
        self._items += 1
        try:
            text, meta = run_sync(self._run(prompt or "", cfg, t0))
        except Exception as e:  # échec rapporté comme réponse vide + erreur, jamais de contenu de repli
            text, meta = "", {"errors": [f"{type(e).__name__}: {e}"[:600]], "failed": True}
        latency = time.perf_counter() - t0
        meta.update({"variant": variant or {}, "elapsed_s": round(latency, 1), "item_index": self._items,
                     "config_fingerprint": cfg.fingerprint()[:16]})
        return ArchitectureOutput(architecture_tag=self.architecture_tag, synthesized_text=text, final_text=text,
                                  latency_seconds=latency, iterations_count=int(meta.get("iterations") or 1),
                                  iterations=int(meta.get("iterations") or 1), proposers_count=int(meta.get("agents_spawned") or 1),
                                  metadata=meta, total_tokens=int(meta.get("gen_tokens") or 0), task_id=task_id)

    async def _run(self, prompt: str, cfg: SkillForgeConfig, t0: float) -> Tuple[str, Dict[str, Any]]:
        from local_llm_adk.skillforge_moa.prereqs import ensure_prerequisites

        read_only = bool(cfg.get("repo.read_only"))
        await asyncio.to_thread(ensure_prerequisites, cfg, not read_only, True, True)
        use_q = bool(cfg.get("quarantine.use_verified_in_run", True)) and not read_only
        qroot = self._quarantine_root(cfg)
        skills = SkillRepository(cfg.repo_dir, quarantine_dir=qroot / "skills", allow_quarantine=use_q)
        wf = load_workflow(cfg.repo_path(str(cfg.require("workflow"))))
        problems = validate_workflow(wf, skills)
        if problems:
            raise WorkflowError("; ".join(problems))
        tools = ToolRepository(cfg, allow_quarantine=use_q, quarantine_dir=qroot / "tools")
        ws = Workspace.create(resolve_path(str(cfg.require("workspace_root"))), prompt)
        tms = make_tms(str(cfg.require("jtms.kind")))
        persist = self._persistent(cfg)
        rt = AdkRuntime(cfg)
        events: List[Dict[str, Any]] = []
        forge = ToolForge(cfg, ws, tms, tools, on_event=events.append)
        deadline = t0 + float(cfg.require("budgets.max_item_seconds"))
        ctx = TaskContext(prompt=prompt, cfg=cfg, skills=skills, wf=wf, ws=ws, tms=tms, persist=persist, rt=rt, tools=tools,
                          forge=forge, t0=t0, deadline=deadline, tool_events=events)
        ctx.analyst = ExecutionAnalyst(ctx)
        ctx.reasoner = Reasoner(ctx)
        ctx.executor = StepExecutor(ctx)
        ctx.orchestrator = make_orchestrator(ctx)
        run = TaskRun(ctx)
        hard = float(cfg.require("budgets.max_item_seconds")) + float(cfg.get("budgets.hard_grace_s", 120))
        timed_out = False
        try:
            await asyncio.wait_for(run.run(), timeout=max(30.0, hard - (time.perf_counter() - t0)))
        except asyncio.TimeoutError:
            timed_out = True
            ctx.errors.append("item hard timeout: delivering current state")
            ctx.tms.premise("timeout", "item hard timeout reached; current state delivered", "timeout", informant="engine")
            run.deliver_now()
        if not ctx.final_text:
            run.deliver_now()
        tms.save(ws.root / "jtms.json")
        persist_path = self._save_persistent(cfg, persist)
        last = ctx.completeness[-1] if ctx.completeness else {}
        meta = {
            "orchestration": cfg.get("orchestration.mode"), "gate_mode": cfg.get("gate.mode"),
            "jtms_kind": cfg.get("jtms.kind"), "jtms_persistent": bool(cfg.get("jtms.persistent")),
            "persistent_kind": (persist.kind if persist is not None else None),
            "complex": ctx.complex, "deliverable": ctx.deliverable, "iterations": ctx.iteration,
            "completeness": last.get("ratio"), "complete": last.get("complete"), "run_ok": last.get("run_ok"),
            "requirements": len(ctx.requirements), "steps_planned": len((ctx.plan or {}).get("steps", [])),
            "steps_executed": len(ctx.executed_steps), "agents_spawned": ctx.agents_spawned,
            "llm_calls": rt.counters["llm_calls"], "gen_tokens": rt.counters["gen_tokens"],
            "truncations": rt.counters["truncations"], "agent_errors": rt.counters["errors"],
            "tool_calls": sum(forge.counters.values()), "tool_counts": dict(forge.counters),
            "analysis_calls": ctx.analyst.calls, "analysis_applied": dict(ctx.analyst.applied),
            "jtms": {k: v for k, v in tms.stats().items() if k != "unstable"},
            "persistent_jtms": ({k: v for k, v in persist.stats().items() if k != "unstable"} if persist is not None else None),
            "persistent_snapshot": persist_path, "timed_out": timed_out,
            "workspace": str(ws.root.relative_to(REPO_ROOT)) if REPO_ROOT in ws.root.parents else str(ws.root),
            "export_dir": ctx.export_dir, "repo_fingerprint": skills.fingerprint()[:16],
            "tools_fingerprint": tools.fingerprint()[:16], "workflow": wf.name,
            "quarantine_skills": [s.name for s in skills.all() if s.status == "quarantine"],
            "errors": ctx.errors[:12], "phases": ctx.phase_log,
        }
        ws.write_json("result.json", meta)
        return ctx.final_text, meta
