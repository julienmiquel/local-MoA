"""Skill d'analyse d'exécution (point 14) : alimente le JTMS après chaque CoT, GoT, skill ou outil.

Le moteur inscrit d'abord les faits de façon déterministe (prémisses d'étapes et résultats d'outils) ; le skill désigné
par `hooks.after_step.skill` du workflow lit ces événements (+ le contexte JTMS) et propose des croyances interprétées,
appliquées ici :
  - beliefs        : croyances justifiées par des nœuds existants, avec liste OUT (« sauf ») ; hypothèses = assume ;
  - requirements   : observation du statut d'une exigence (l'observation précédente de la même exigence est retirée) ;
  - reliability    : fiabilité générique d'un skill/outil → niveau persistant (jamais de contenu de tâche) ;
  - contradictions : nœud de contradiction → retour arrière du JTMS.
Les événements sont analysés par lots (taille dans la config) ; les lots d'un même niveau du plan sont analysés en
parallèle. Une sortie non exploitable est elle-même inscrite (échec d'analyse), jamais remplacée par une valeur.
"""
from __future__ import annotations

from typing import Any, Dict, List

from local_llm_adk.skillforge_moa.context import TaskContext
from local_llm_adk.skillforge_moa.textutil import compact_json, extract_json, sha8, slug, truncate_head

STATUSES = ("satisfied", "partial", "missing")


class ExecutionAnalyst:
    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx
        hook = ctx.wf.analysis_hook()
        self.skill_name = hook.get("skill")
        self.max_events = max(1, int(ctx.cfg.get("analysis.max_events_per_call", 6)))
        self.req_obs: Dict[str, str] = {}
        self.done_ids: set = set()
        self.calls = 0
        self.applied = {"beliefs": 0, "requirements": 0, "reliability": 0, "contradictions": 0, "failures": 0}

    # ---- nœuds d'événements ----------------------------------------------------------------------------------------
    def _ensure_event_node(self, ev: Dict[str, Any]) -> str:
        node = ev.get("node") or f"toolev:{ev['id']}"
        if not self.ctx.tms.has(node):
            res = ev.get("result") or {}
            self.ctx.tms.premise(node, f"{ev['kind']} {ev['id']} ok={res.get('ok')} {truncate_head(compact_json(ev.get('args') or {}, 200), 200)}",
                                 "tool_event", {"kind": ev["kind"]}, informant="engine")
        ev["node"] = node
        return node

    def _resolve(self, refs: Any, events: List[Dict[str, Any]]) -> List[str]:
        out: List[str] = []
        by_id = {str(e["id"]): e["node"] for e in events}
        for r in refs or []:
            r = str(r)
            if r in by_id:
                out.append(by_id[r])
            elif self.ctx.tms.has(r):
                out.append(r)
        return list(dict.fromkeys(out))

    # ---- analyse -------------------------------------------------------------------------------------------------
    def applicable(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [e for e in events if self.ctx.wf.applies_analysis(str(e.get("kind")))]

    def _event_view(self, ev: Dict[str, Any]) -> Dict[str, Any]:
        view = {k: ev.get(k) for k in ("id", "kind", "skill", "tokens", "budget", "truncated", "error", "goal", "path")
                if ev.get(k) not in (None, "")}
        view["node"] = ev["node"]
        if ev.get("output_preview"):
            view["output_preview"] = ev["output_preview"]
        if ev.get("result") is not None:
            view["result"] = truncate_head(compact_json(ev["result"], self.ctx.lim("analysis_tool_result_chars", 900)),
                                           self.ctx.lim("analysis_tool_result_chars", 900))
        return view

    async def analyze(self, events: List[Dict[str, Any]], label: str) -> None:
        evs = [e for e in self.applicable(events) if str(e.get("id")) not in self.done_ids]
        if not evs or not self.skill_name:
            return
        for ev in evs:
            self.done_ids.add(str(ev.get("id")))
            self._ensure_event_node(ev)
        skill = self.ctx.skills.get(self.skill_name)
        batches = [evs[i:i + self.max_events] for i in range(0, len(evs), self.max_events)]
        specs = []
        for i, batch in enumerate(batches):
            terms = [str(e.get("skill") or e.get("kind")) for e in batch] + [str(e.get("path") or "") for e in batch]
            specs.append(self.ctx.spec_for(skill, {
                "events": [self._event_view(e) for e in batch],
                "requirements": self.ctx.requirements or [],
                "jtms": self.ctx.jtms_context(terms),
            }, name=f"analysis_{slug(label, 24)}_{i}"))
        results = await self.ctx.rt.run_parallel(specs)
        for i, (batch, res) in enumerate(zip(batches, results)):
            self.calls += 1
            self.ctx.agents_spawned += 1
            data = extract_json(res.text)
            rel = self.ctx.ws.snapshot_name("analysis", "json", slug(label, 24))
            self.ctx.ws.write_json(rel, {"label": label, "events": [e["id"] for e in batch], "tokens": res.tokens,
                                         "truncated": res.truncated, "error": res.error, "parsed": data,
                                         "raw": truncate_head(res.text, 4000)})
            if isinstance(data, dict):
                self.apply(data, batch, label)
            else:
                self.applied["failures"] += 1
                key = f"analysis_failed:{slug(label, 24)}:{i}:{sha8(res.text)}"
                self.ctx.tms.justify(key, f"execution analysis of {label} produced no usable JSON (error={res.error})",
                                     [batch[0]["node"]], [], f"skill:{self.skill_name}", "analysis_failure")

    # ---- application des croyances ---------------------------------------------------------------------------------
    def apply(self, data: Dict[str, Any], events: List[Dict[str, Any]], label: str) -> None:
        tms = self.ctx.tms
        informant = f"skill:{self.skill_name}"
        default_support = [events[0]["node"]]
        for b in (data.get("beliefs") or [])[: self.ctx.lim("analysis_max_beliefs", 8)]:
            if not isinstance(b, dict) or not str(b.get("statement") or "").strip():
                continue
            stmt = truncate_head(str(b["statement"]).strip(), 300)
            key = f"belief:{slug(str(b.get('id') or stmt), 32)}:{sha8(stmt)}"
            sup = self._resolve(b.get("supported_by"), events) or default_support
            unless = self._resolve(b.get("unless"), events)
            if str(b.get("type", "")).lower() == "hypothesis":
                tms.justify(key, stmt, sup, unless or [f"nogood:{key}"], informant, "assumption")
            else:
                tms.justify(key, stmt, sup, unless, informant, "belief")
            self.applied["beliefs"] += 1
        for r in data.get("requirements") or []:
            if isinstance(r, dict) and str(r.get("status", "")).lower() in STATUSES and r.get("id"):
                self.observe_requirement(str(r["id"]), str(r["status"]).lower(), str(r.get("evidence") or ""),
                                         self._resolve(r.get("supported_by"), events) or default_support, informant)
        store = self.ctx.persist if self.ctx.persist is not None else tms
        for o in (data.get("reliability") or [])[: self.ctx.lim("analysis_max_reliability", 4)]:
            if not isinstance(o, dict):
                continue
            subject = str(o.get("subject") or "").strip()
            obs = truncate_head(str(o.get("observation") or "").strip(), 200)
            pol = "negative" if str(o.get("polarity", "")).lower().startswith("neg") else "positive"
            if not subject or not obs or not (subject.startswith("skill:") or subject.startswith("tool:")):
                continue
            self.record_reliability(store, subject, obs, pol, informant)
        for c in data.get("contradictions") or []:
            nodes = self._resolve((c or {}).get("nodes") if isinstance(c, dict) else c, events)
            if len(nodes) >= 2:
                tms.contradiction(f"contra:{sha8('|'.join(sorted(nodes)))}", nodes, informant)
                self.applied["contradictions"] += 1

    def observe_requirement(self, rid: str, status: str, evidence: str, support: List[str], informant: str) -> None:
        tms = self.ctx.tms
        prev = self.req_obs.get(rid)
        if prev:
            tms.retract(prev, informant=informant)
        obs = f"reqobs:{rid}@{self.ctx.ws.next_seq()}"
        tms.premise(obs, f"observation of {rid}: {status}", "requirement_obs", {"id": rid, "status": status}, informant=informant)
        self.req_obs[rid] = obs
        tms.justify(f"req:{rid}:{status}", f"{rid} {status}: {truncate_head(evidence, 200)}", [obs] + support, [],
                    informant, "requirement_status", {"id": rid, "status": status})
        self.applied["requirements"] += 1

    def record_reliability(self, store: Any, subject: str, observation: str, polarity: str, informant: str) -> None:
        okey = f"obs:{subject}:{sha8(observation)}"
        store.premise(okey, f"{subject}: {observation}", "observation", {"subject": subject, "polarity": polarity},
                      informant=informant)
        store.justify(f"rel:{subject}:{polarity}", f"{subject} has {polarity} reliability evidence", [okey], [],
                      informant, "reliability", {"subject": subject, "polarity": polarity})
        self.applied["reliability"] += 1
