"""Modules CoT et GoT (point 10), appelés par le plan comme des skills.

- CoT : le skill désigné par `reasoning.cot_skill` produit des étapes numérotées puis une conclusion repérée par le
  marqueur déclaré dans son en-tête (`conclusion_marker`) ; la trace complète est écrite sur disque et la conclusion
  inscrite dans le JTMS, justifiée par l'étape.
- GoT : le skill `reasoning.got_skill` porte dans son en-tête les instructions de chaque opération (`operations`) :
  générer (k agents en parallèle, rôles de modèles de `got.generator_roles`), évaluer (skill + contrôle de syntaxe
  ToolForge des blocs de code + consultation du JTMS), élaguer (`got.keep`), agréger, raffiner (profondeur `got.depth`).
  Chaque nœud est écrit sur disque (`got/<étape>/`) et inscrit dans le JTMS, justifié par ses parents.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from local_llm_adk.skillforge_moa.context import TaskContext
from local_llm_adk.skillforge_moa.skills import render_text
from local_llm_adk.skillforge_moa.textutil import extract_json, fenced_blocks, slug, truncate_head, truncate_middle


class Reasoner:
    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx

    # ---- CoT -----------------------------------------------------------------------------------------------------
    async def cot(self, step_id: str, problem: str, context: str = "", budget: Optional[int] = None,
                  extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        skill = self.ctx.skills.get(str(self.ctx.cfg.require("reasoning.cot_skill")))
        res = await self.ctx.run_skill(skill.name, {"problem": problem, "context": context, **(extra or {})},
                                       step_id=step_id, budget=budget, kind="cot")
        marker = str(skill.meta.get("conclusion_marker") or "").strip()
        text = res.text or ""
        conclusion = ""
        if marker and marker in text:
            conclusion = text.rsplit(marker, 1)[1].strip()
        elif text.strip():
            conclusion = text.strip().split("\n\n")[-1].strip()
        self.ctx.ws.write_text(f"thoughts/cot_{slug(step_id, 40)}.md", text)
        if conclusion:
            self.ctx.tms.justify(f"conclusion:{step_id}", truncate_head(conclusion, 300), [f"step:{step_id}"], [],
                                 f"skill:{skill.name}", "conclusion")
        return {"text": text, "conclusion": conclusion, "result": res,
                "events": [self.ctx.event_for(step_id, "cot", res, goal=truncate_head(problem, 200))]}

    # ---- GoT -----------------------------------------------------------------------------------------------------
    def _op_vars(self, skill_meta: Dict[str, Any], op: str, problem: str, context: str, candidates: str = "",
                 extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ops = skill_meta.get("operations") or {}
        if op not in ops:
            raise KeyError(f"opération GoT absente de l'en-tête du skill : {op}")
        base = {"operation": op, "problem": problem, "context": context, "candidates": candidates, **(extra or {})}
        base["operation_instructions"] = render_text(str(ops[op]).strip(), base)
        return base

    def _syntax_issues(self, text: str) -> List[str]:
        from local_llm_adk.architectures.toolforge_registry import verify_single_code_block

        issues = []
        for b in fenced_blocks(text):
            ok, err = verify_single_code_block(b["lang"], b["code"])
            if not ok:
                issues.append(truncate_head(err, 160))
        return issues

    def _uspace_bonuses(self, nodes: List[Dict[str, Any]]) -> Dict[str, float]:
        """Centralité U-Space TF-IDF corrigée d'auto-exclusion et pondérée par l'inverse du taux d'échec (point 0a)."""
        bonus_scale = float(self.ctx.cfg.get("got.uspace_bonus", 1.5))
        if bonus_scale <= 0 or len(nodes) < 2:
            return {n["id"]: 0.0 for n in nodes}
        fail_rates = self.ctx.cfg.get("models_fail_rate") or {}
        alpha = float(self.ctx.cfg.get("got.uspace_alpha", 0.5))
        import math
        import re
        from collections import Counter

        vecs: List[Dict[str, float]] = []
        df: Counter[str] = Counter()
        for n in nodes:
            toks = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{1,24}", (n.get("text") or "").lower())
            tf = Counter(toks)
            vecs.append({w: float(c) for w, c in tf.items()})
            df.update(tf.keys())
        n_docs = len(nodes)
        norms: List[float] = []
        for v in vecs:
            for w in list(v.keys()):
                v[w] *= math.log((1.0 + n_docs) / (1.0 + df[w])) + 1.0
            norms.append(math.sqrt(sum(x * x for x in v.values())) or 1.0)
        weights = []
        for n in nodes:
            p_fail = float(fail_rates.get(n.get("model", ""), 0.15))
            weights.append((1.0 / max(p_fail, 0.01)) ** alpha)
        raw_scores: List[float] = []
        for i in range(n_docs):
            num = 0.0
            den = 0.0
            for j in range(n_docs):
                if i == j:
                    continue
                vi, vj = vecs[i], vecs[j]
                if len(vi) > len(vj):
                    vi, vj = vj, vi
                cos = sum(val * vj.get(k, 0.0) for k, val in vi.items()) / (norms[i] * norms[j])
                num += weights[j] * cos
                den += weights[j]
            centrality = (num / den) if den > 0 else 0.0
            raw_scores.append(weights[i] * centrality)
        mx = max(raw_scores) if raw_scores else 0.0
        if mx <= 0:
            return {n["id"]: 0.0 for n in nodes}
        return {nodes[i]["id"]: round(bonus_scale * (raw_scores[i] / mx), 2) for i in range(n_docs)}

    async def got(self, step_id: str, problem: str, context: str = "", budget: Optional[int] = None,
                  extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ctx = self.ctx
        skill = ctx.skills.get(str(ctx.cfg.require("reasoning.got_skill")))
        k = max(1, int(ctx.cfg.get("got.k", 3)))
        depth = max(1, int(ctx.cfg.get("got.depth", 1)))
        keep = max(1, int(ctx.cfg.get("got.keep", 2)))
        roles = list(ctx.cfg.get("got.generator_roles") or [skill.model_role])
        temps = list(ctx.cfg.get("got.temperatures") or [])
        penalty = float(ctx.cfg.get("got.syntax_penalty", 3))
        per_cand = ctx.lim("got_candidate_chars", 5000)
        events: List[Dict[str, Any]] = []
        base = f"got/{slug(step_id, 40)}"

        async def spawn(op: str, n: int, candidates: str, tag: str, parents: List[str]) -> List[Dict[str, Any]]:
            specs = []
            for i in range(n):
                specs.append(ctx.spec_for(skill, self._op_vars(skill.meta, op, problem, context, candidates,
                                                               {**(extra or {}), "candidate_index": i + 1}),
                                          budget, name=f"{step_id}.{tag}n{i}", role=roles[i % len(roles)],
                                          temperature=(temps[i % len(temps)] if temps else None)))
            ctx.agents_spawned += len(specs)
            results = await ctx.rt.run_parallel(specs)
            nodes = []
            for i, r in enumerate(results):
                nid = f"{step_id}.{tag}n{i}"
                ctx.record_result(nid, "got", r, {"got_step": step_id, "op": op})
                ctx.ws.write_text(f"{base}/{tag}n{i}.md", r.text or "")
                if parents:
                    ctx.tms.justify(f"got:{nid}", f"GoT node {nid} ({op})", [f"step:{nid}"] + [f"step:{p}" for p in parents], [],
                                    f"skill:{skill.name}", "got_node")
                events.append(ctx.event_for(nid, "got", r, goal=f"{op} for {step_id}"))
                if (r.text or "").strip():
                    nodes.append({"id": nid, "text": r.text, "model": r.model, "score": 0.0, "critique": "", "parents": parents})
            return nodes

        nodes = await spawn("generate", k, "", "g0", [])
        final: Optional[Dict[str, Any]] = None
        for d in range(depth):
            if not nodes:
                break
            if d > 0 and final is not None:
                nodes = await spawn("refine", k, f"[{final['id']}]\n{truncate_middle(final['text'], per_cand)}\n\nCritiques: {final.get('critique', '')}",
                                    f"r{d}", [final["id"]]) or [final]
            cands = "\n\n".join(f"[{n['id']}]\n{truncate_middle(n['text'], per_cand)}" for n in nodes)
            sid = f"{step_id}.d{d}score"
            out_type = (skill.meta.get("operation_outputs") or {}).get("score", skill.output)
            sspec = ctx.spec_for(skill, self._op_vars(skill.meta, "score", problem, context, cands, extra), None,
                                 name=sid, meta={"output": out_type})
            ctx.agents_spawned += 1
            sres = await ctx.rt.run_one(sspec)
            ctx.record_result(sid, "got", sres, {"got_step": step_id, "op": "score"})
            events.append(ctx.event_for(sid, "got", sres, goal=f"score for {step_id}"))
            parsed = extract_json(sres.text)
            rows = parsed.get("scores") if isinstance(parsed, dict) else parsed
            by_id = {str(r.get("id")): r for r in rows if isinstance(r, dict)} if isinstance(rows, list) else {}
            uspace = self._uspace_bonuses(nodes)
            for n in nodes:
                row = by_id.get(n["id"]) or {}
                try:
                    n["score"] = float(row.get("score", 0))
                except (TypeError, ValueError):
                    n["score"] = 0.0
                n["score"] += uspace.get(n["id"], 0.0)
                n["critique"] = str(row.get("critique") or "")
                issues = self._syntax_issues(n["text"])
                if issues:
                    n["score"] -= penalty * len(issues)
                    n["critique"] += " | syntax: " + "; ".join(issues)
                if ctx.tms.is_in(f"nogood:got:{n['id']}"):
                    n["score"] -= penalty
                ctx.tms.justify(f"score:{n['id']}", f"GoT node {n['id']} ({n.get('model', '')}) scored {n['score']:.1f} (uspace +{uspace.get(n['id'], 0.0):.2f})",
                                [f"step:{n['id']}", f"step:{sid}"], [], f"skill:{skill.name}", "got_score",
                                {"score": n["score"], "uspace_bonus": uspace.get(n["id"], 0.0), "model": n.get("model", "")})
            nodes.sort(key=lambda n: n["score"], reverse=True)
            kept, pruned = nodes[:keep], nodes[keep:]
            for p in pruned:
                ctx.tms.justify(f"pruned:{p['id']}", f"GoT node {p['id']} pruned (score {p['score']:.1f})", [f"score:{p['id']}"],
                                [], "engine:got", "got_pruned")
            if len(kept) == 1:
                final = kept[0]
                continue
            agg_in = "\n\n".join(f"[{n['id']}] score={n['score']:.1f} critique={truncate_head(n['critique'], 300)}\n{truncate_middle(n['text'], per_cand)}"
                                 for n in kept)
            aid = f"{step_id}.g{d + 1}agg"
            ares = await ctx.run_skill(skill.name, self._op_vars(skill.meta, "aggregate", problem, context, agg_in, extra),
                                       step_id=aid, budget=budget, kind="got")
            ctx.ws.write_text(f"{base}/g{d + 1}agg.md", ares.text or "")
            ctx.tms.justify(f"got:{aid}", f"GoT aggregate {aid} of {', '.join(n['id'] for n in kept)}",
                            [f"step:{aid}"] + [f"step:{n['id']}" for n in kept], [], f"skill:{skill.name}", "got_node")
            events.append(ctx.event_for(aid, "got", ares, goal=f"aggregate for {step_id}"))
            if (ares.text or "").strip() and not ares.error:
                final = {"id": aid, "text": ares.text, "score": max(n["score"] for n in kept),
                         "critique": " | ".join(n["critique"] for n in kept if n["critique"])[:600], "parents": [n["id"] for n in kept]}
            else:
                final = kept[0]
        if final is None:
            return {"text": "", "conclusion": "", "events": events, "nodes": 0}
        ctx.ws.write_text(f"{base}/final.md", final["text"])
        ctx.tms.justify(f"conclusion:{step_id}", truncate_head(final["text"], 300), [f"step:{final['id']}"], [],
                        f"skill:{skill.name}", "conclusion")
        return {"text": final["text"], "conclusion": final["text"], "events": events, "best": final["id"]}
