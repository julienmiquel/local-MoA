"""Workflow SkillForge : ordre des phases lu dans un fichier JSON, invariants vérifiés par le moteur.

Phases (champ `type`) : `gate`, `skill`, `plan`, `loop`, `deliver` ; champ `when` ∈ {always, complex, simple}.
Le moteur n'ajoute aucune phase : il interprète la liste et refuse un workflow qui ne respecte pas les invariants.

Invariants reconnus (demandés par l'utilisateur, le moteur ne fait que les vérifier) :
  - plan_before_complex_execution : une phase `plan` précède toute boucle qui exécute le travail d'une tâche complexe ;
  - analysis_after_each_step      : `hooks.after_step.skill` est un skill de type `analysis` appliqué aux skills, CoT,
                                    GoT et à au moins un outil ;
  - completeness_loop_present     : au moins une phase `loop` évalue la complétude avec un skill de type `evaluation`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from local_llm_adk.skillforge_moa.skills import SkillRepository

PHASE_TYPES = {"gate", "skill", "plan", "loop", "deliver"}
WHEN_VALUES = {"always", "complex", "simple"}
KNOWN_INVARIANTS = {"plan_before_complex_execution", "analysis_after_each_step", "completeness_loop_present"}


class WorkflowError(ValueError):
    pass


@dataclass
class Workflow:
    name: str
    phases: List[Dict[str, Any]]
    hooks: Dict[str, Any]
    invariants: List[str]
    path: Path
    raw: Dict[str, Any] = field(default_factory=dict)

    def phases_for(self, complex_task: bool) -> List[Dict[str, Any]]:
        want = "complex" if complex_task else "simple"
        return [p for p in self.phases if p.get("when", "always") in ("always", want)]

    def analysis_hook(self) -> Dict[str, Any]:
        return dict(self.hooks.get("after_step") or {})

    def applies_analysis(self, event_kind: str) -> bool:
        """event_kind : 'skill', 'cot', 'got', 'tool:<nom>' ; `tool:*` couvre tous les outils."""
        applies = set(self.analysis_hook().get("applies_to") or [])
        if event_kind in applies:
            return True
        return event_kind.startswith("tool:") and "tool:*" in applies


def load_workflow(path: Path) -> Workflow:
    raw = json.loads(path.read_text(encoding="utf-8"))
    phases = raw.get("phases") or []
    for ph in phases:
        if ph.get("type") not in PHASE_TYPES:
            raise WorkflowError(f"{path}: type de phase inconnu {ph.get('type')!r}")
        if ph.get("when", "always") not in WHEN_VALUES:
            raise WorkflowError(f"{path}: when inconnu {ph.get('when')!r}")
    return Workflow(name=str(raw.get("name") or path.stem), phases=phases, hooks=raw.get("hooks") or {},
                    invariants=list(raw.get("invariants") or []), path=path, raw=raw)


def validate_workflow(wf: Workflow, skills: SkillRepository) -> List[str]:
    """Liste des violations (vide si le workflow est valide)."""
    errors: List[str] = []
    for inv in wf.invariants:
        if inv not in KNOWN_INVARIANTS:
            errors.append(f"invariant inconnu : {inv}")
    for ph in wf.phases:
        for key in ("skill", "evaluate", "replan"):
            name = ph.get(key)
            if name and not skills.has(name):
                errors.append(f"phase {ph.get('id')}: skill {name!r} absent du dépôt")
        ex = str(ph.get("execute") or "")
        if ex.startswith("skill:") and not skills.has(ex.split(":", 1)[1]):
            errors.append(f"phase {ph.get('id')}: skill {ex.split(':', 1)[1]!r} absent du dépôt")
        elif ph.get("type") == "loop" and ex != "orchestrator" and not ex.startswith("skill:"):
            errors.append(f"phase {ph.get('id')}: execute doit valoir 'orchestrator' ou 'skill:<nom>'")
    if "plan_before_complex_execution" in wf.invariants:
        seen_plan = False
        for ph in wf.phases:
            if ph.get("when", "always") not in ("always", "complex"):
                continue
            if ph["type"] == "plan":
                seen_plan = True
            if ph["type"] == "loop" and ph.get("execute") == "orchestrator" and not seen_plan:
                errors.append(f"phase {ph.get('id')}: exécution d'une tâche complexe sans phase plan préalable")
    if "analysis_after_each_step" in wf.invariants:
        hook = wf.analysis_hook()
        name = hook.get("skill")
        if not name or not skills.has(name):
            errors.append("hooks.after_step.skill absent ou inconnu")
        elif skills.get(name).kind != "analysis":
            errors.append(f"hooks.after_step.skill {name!r} n'est pas de type analysis")
        applies = set(hook.get("applies_to") or [])
        for needed in ("skill", "cot", "got"):
            if needed not in applies:
                errors.append(f"hooks.after_step.applies_to doit inclure {needed!r}")
        if not any(a.startswith("tool:") for a in applies):
            errors.append("hooks.after_step.applies_to doit inclure au moins un outil (tool:...)")
    if "completeness_loop_present" in wf.invariants:
        loops = [ph for ph in wf.phases if ph["type"] == "loop"]
        ok = any(ph.get("evaluate") and skills.has(ph["evaluate"]) and skills.get(ph["evaluate"]).kind == "evaluation"
                 for ph in loops)
        if not ok:
            errors.append("aucune boucle de complétude avec un skill de type evaluation")
    return errors
