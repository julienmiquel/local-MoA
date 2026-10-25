"""Forge de skills et de tools pendant un run (point 9) : propositions mises en quarantaine avec provenance.

Vérification en cours de run = structurelle uniquement (en-tête, type, rôle de modèle, budgets, taille, variables
autorisées pour un skill ; AST, imports autorisés, appels interdits, auto-test pour un tool). Le scan anti-fuite
complet contre les corpus de benchmark n'a lieu qu'à la promotion, hors du système évalué. Un dépôt en lecture seule
(runs holdout) désactive toute forge.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from local_llm_adk.skillforge_moa.skills import Skill, SkillError
from local_llm_adk.skillforge_moa.textutil import largest_block, sha8, truncate_head


def verify_forged_skill(sk: Skill, cfg: Any) -> Tuple[bool, str]:
    kinds = set(cfg.get("quarantine.skill_kinds") or [])
    if kinds and sk.kind not in kinds:
        return False, f"kind {sk.kind!r} non autorisé pour un skill forgé"
    if sk.model_role not in (cfg.get("models") or {}):
        return False, f"model_role inconnu : {sk.model_role}"
    if sk.budget_max > int(cfg.get("quarantine.max_skill_budget", 8000)):
        return False, "budget max trop élevé"
    if len(sk.body) > int(cfg.get("quarantine.max_skill_chars", 6000)):
        return False, "corps du skill trop long"
    allowed = set(cfg.get("quarantine.skill_variables") or [])
    unknown = sorted(set(sk.variables()) - allowed) if allowed else []
    if unknown:
        return False, f"variables non autorisées : {unknown}"
    return True, "ok"


def handle_forge_output(ctx: Any, skill: Skill, step_id: str, text: str) -> Optional[Dict[str, Any]]:
    produces = skill.meta.get("produces")
    if produces not in ("skill", "tool"):
        return None
    if ctx.cfg.get("repo.read_only") or not ctx.cfg.get("quarantine.enabled", True):
        out: Dict[str, Any] = {"ok": False, "reason": "repository is read-only in this run"}
        body = ""
    else:
        body = largest_block(text) or (text or "")
        prov = {"workspace": ctx.ws.root.name, "step": step_id, "skill": skill.name}
        if produces == "tool":
            out = ctx.tools.propose(body, prov)
        else:
            try:
                out = ctx.skills.propose(body, prov, lambda sk: verify_forged_skill(sk, ctx.cfg))
            except SkillError as e:
                out = {"ok": False, "reason": truncate_head(str(e), 300)}
    ctx.tms.premise(f"forge:{produces}:{out.get('name')}:{sha8(body)}",
                    f"forged {produces} {out.get('name')}: verified={out.get('ok')} ({truncate_head(str(out.get('reason')), 160)})",
                    "forge_result", {"ok": out.get("ok"), "produces": produces}, informant=f"skill:{skill.name}")
    ctx.tool_events.append({"kind": "tool:forged", "id": f"forge_{step_id}", "args": {"skill": skill.name}, "result": out})
    return out
