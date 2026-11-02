"""Validation générique d'un plan produit par le skill `plan` (point 11) et ordonnancement par niveaux de dépendances.

Le plan est un JSON : deliverable (files|text), summary, contract, files, steps[], deliver{order, export_dir}.
Chaque étape : id, action (skill|tool|cot|got), skill / tool, inputs{goal, ...}, writes[], depends_on[], budget.
Vérifications : identifiants uniques, skills/outils existants, chemins sûrs, dépendances connues et sans cycle,
budgets bornés par le min/max du skill puis ramenés proportionnellement sous le budget global de la config.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from local_llm_adk.skillforge_moa.project_runner import safe_join

ACTIONS = ("skill", "tool", "cot", "got")
DELIVERABLES = ("files", "text")


def _as_list(v: Any) -> List[str]:
    if v is None or v == "":
        return []
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [str(v).strip()]


def validate_plan(raw: Any, ctx: Any, mode: str = "create", existing_ids: Iterable[str] = ()) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    if not isinstance(raw, dict):
        return None, ["the plan must be a single JSON object"]
    steps = raw.get("steps")
    if not isinstance(steps, list) or not steps:
        return None, ["'steps' must be a non-empty list"]
    existing = set(existing_ids)
    deliverable = str(raw.get("deliverable") or (ctx.plan or {}).get("deliverable") or ctx.deliverable or "").lower()
    if deliverable not in DELIVERABLES:
        errors.append("'deliverable' must be \"files\" or \"text\"")
    max_steps = int(ctx.cfg.get("plan.max_steps", 16) if mode == "create" else ctx.cfg.get("plan.max_repair_steps", 8))
    if len(steps) > max_steps:
        errors.append(f"too many steps ({len(steps)} > {max_steps}); merge related work into fewer steps")
    cot_skill = str(ctx.cfg.require("reasoning.cot_skill"))
    got_skill = str(ctx.cfg.require("reasoning.got_skill"))
    ids: List[str] = []
    norm: List[Dict[str, Any]] = []
    expanded_map: Dict[str, List[str]] = {}
    for i, st in enumerate(steps):
        if not isinstance(st, dict):
            errors.append(f"step #{i + 1} is not an object")
            continue
        raw_sid = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(st.get("id") or f"s{i + 1}").strip())[:40]
        sid = raw_sid
        if mode == "repair" and sid in existing:
            sid = f"r{ctx.iteration}_{sid}"
            expanded_map[raw_sid] = [sid]
        if sid in ids:
            errors.append(f"duplicate step id {sid!r}")
        action = str(st.get("action") or ("skill" if st.get("skill") else ("tool" if st.get("tool") else ""))).lower()
        skill_name = str(st.get("skill") or "")
        tool_name = str(st.get("tool") or "")
        if action not in ACTIONS and ctx.skills.has(action):
            skill_name, action = skill_name or action, "skill"
        elif action not in ACTIONS and ctx.tools.has(action):
            tool_name, action = tool_name or action, "tool"
        if action not in ACTIONS:
            errors.append(f"step {sid}: action must be one of {list(ACTIONS)}")
        elif action == "skill" and not ctx.skills.has(skill_name):
            errors.append(f"step {sid}: unknown skill {skill_name!r}")
        elif action == "tool" and not ctx.tools.has(tool_name):
            errors.append(f"step {sid}: unknown tool {tool_name!r}")
        if action == "cot":
            skill_name = cot_skill
        elif action == "got":
            skill_name = got_skill
        inputs = st.get("inputs")
        if not isinstance(inputs, dict):
            inputs = {"goal": str(inputs or "")}
        goal = str(inputs.get("goal") or st.get("goal") or st.get("reasoning") or "").strip()
        if action != "tool" and not goal:
            errors.append(f"step {sid}: inputs.goal is required")
        writes = _as_list(st.get("writes"))
        for w in writes:
            try:
                safe_join(ctx.ws.project, w)
            except ValueError as e:
                errors.append(f"step {sid}: {e}")
        step_mode = str(st.get("mode") or ("repair" if mode == "repair" else "create"))
        deps = _as_list(st.get("depends_on"))
        reason = str(st.get("reasoning") or "")[:300]
        if len(writes) > 1 and action in ("skill", "cot", "got"):
            sub_ids: List[str] = []
            for k, w in enumerate(writes, start=1):
                sub_id = f"{sid}_{k}"
                while sub_id in ids or sub_id in existing:
                    sub_id = f"{sub_id}x"
                sub_goal = f"{goal} (Write ONLY the file `{w}`)" if goal else f"Write `{w}`"
                sub_inputs = {**inputs, "goal": sub_goal}
                norm.append({"id": sub_id, "action": action, "skill": skill_name or None, "tool": tool_name or None,
                             "inputs": sub_inputs, "goal": sub_goal, "writes": [w], "depends_on": list(deps),
                             "budget": st.get("budget"), "mode": step_mode, "reasoning": reason})
                ids.append(sub_id)
                sub_ids.append(sub_id)
            expanded_map[raw_sid] = sub_ids
            expanded_map[sid] = sub_ids
        else:
            norm.append({"id": sid, "action": action, "skill": skill_name or None, "tool": tool_name or None,
                         "inputs": inputs, "goal": goal, "writes": writes, "depends_on": deps,
                         "budget": st.get("budget"), "mode": step_mode, "reasoning": reason})
            ids.append(sid)
    for st in norm:
        rewritten: List[str] = []
        for d in st["depends_on"]:
            rewritten.extend(expanded_map.get(d, [d]))
        st["depends_on"] = [d for d in dict.fromkeys(rewritten) if d != st["id"]]
    known = set(ids) | existing
    for st in norm:
        unknown = [d for d in st["depends_on"] if d not in known]
        if unknown:
            errors.append(f"step {st['id']}: unknown depends_on {unknown}")
    if not errors and _has_cycle(norm):
        errors.append("depends_on contains a cycle")
    contract_str = str(raw.get("contract") or "").strip()
    if not errors and mode == "create" and contract_str:
        by_id = {s["id"]: s for s in norm}
        code_levels = len(dependency_levels([s for s in norm if s.get("skill") == "code-writer"]))
        for st in norm:
            if not st["writes"]:
                continue
            if st.get("skill") == "code-writer" and code_levels <= 2:
                continue
            w0 = st["writes"][0].lower().rsplit("/", 1)[-1]
            is_entry = bool(re.match(r"^(?:main|index|app|__main__|test_|.*_test)\.", w0))
            if st.get("skill") == "code-writer" and is_entry:
                continue
            explicit_reads = set(_as_list(st["inputs"].get("read")))
            kept: List[str] = []
            for d in st["depends_on"]:
                up = by_id.get(d)
                if up and up["writes"] and up.get("skill") == st.get("skill") and not (explicit_reads & set(up["writes"])):
                    continue
                kept.append(d)
            st["depends_on"] = kept
    limit = int(ctx.cfg.get("budgets.task_total_tokens") if mode == "create" else ctx.cfg.get("budgets.repair_total_tokens"))
    _fit_budgets(norm, ctx, limit, errors)
    deliver = raw.get("deliver") if isinstance(raw.get("deliver"), dict) else {}
    written = [w for st in norm for w in st["writes"]]
    order = [p for p in _as_list(deliver.get("order")) if p in written] or written
    plan = {"deliverable": deliverable, "summary": str(raw.get("summary") or "").strip(),
            "contract": contract_str, "files": raw.get("files") if isinstance(raw.get("files"), list) else [],
            "steps": norm, "deliver": {"order": order, "export_dir": deliver.get("export_dir")}}
    return plan, errors


def _fit_budgets(steps: List[Dict[str, Any]], ctx: Any, limit: int, errors: List[str]) -> None:
    llm_steps = [s for s in steps if s["action"] in ("skill", "cot", "got") and s.get("skill") and ctx.skills.has(s["skill"])]
    for s in llm_steps:
        try:
            req = int(s["budget"]) if s.get("budget") not in (None, "") else None
        except (TypeError, ValueError):
            req = None
        s["budget"] = ctx.skills.get(s["skill"]).clamp_budget(req)
    for s in steps:
        if s not in llm_steps:
            s["budget"] = 0
    total = sum(s["budget"] for s in llm_steps)
    if limit > 0 and total > limit:
        factor = limit / float(total)
        for s in llm_steps:
            s["budget"] = ctx.skills.get(s["skill"]).clamp_budget(max(1, int(s["budget"] * factor)))
        total = sum(s["budget"] for s in llm_steps)
        if total > limit:
            errors.append(f"plan needs {total} tokens even at minimal budgets (limit {limit}); use fewer steps")


def _has_cycle(steps: List[Dict[str, Any]]) -> bool:
    ids = {s["id"] for s in steps}
    deps = {s["id"]: [d for d in s["depends_on"] if d in ids] for s in steps}
    state: Dict[str, int] = {}

    def visit(n: str) -> bool:
        if state.get(n) == 1:
            return True
        if state.get(n) == 2:
            return False
        state[n] = 1
        if any(visit(d) for d in deps[n]):
            return True
        state[n] = 2
        return False

    return any(visit(s["id"]) for s in steps)


def dependency_levels(steps: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Niveaux d'exécution ; les dépendances hors du lot (tours précédents) sont considérées satisfaites."""
    ids = {s["id"] for s in steps}
    remaining = list(steps)
    done: set = set()
    levels: List[List[Dict[str, Any]]] = []
    while remaining:
        ready = [s for s in remaining if all(d in done or d not in ids for d in s["depends_on"])]
        if not ready:
            ready = remaining[:1]
        levels.append(ready)
        done.update(s["id"] for s in ready)
        remaining = [s for s in remaining if s["id"] not in done]
    return levels
