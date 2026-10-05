"""
topo_dynamic_persona_moa — Proposeurs à personas DYNAMIQUES générées par énoncé (hypothèse H-20260927-01).

Topologie (un seul facteur varie entre les variantes : le prompt système des proposeurs) :
    Étape 1  générateur de personas (qwen2.5:3b) — reçoit UNIQUEMENT l'énoncé, propose K experts
             complémentaires « RÔLE | ANGLE » (ExpertPrompting, Xu 2023 ; SPP, Wang 2023). Il ne répond pas.
    Étape 2  K proposeurs (même modèle, même température, même max_tokens), chacun conditionné par sa persona ;
             option `n_neutral` : proposeurs neutres ajoutés (garde-fou Jekyll & Hyde, Kim 2024).
    Étape 3  agrégateur unique (identique pour toutes les variantes).

Modes `persona_mode` (ablation par `variant`, sans nouveau fichier) :
    dynamic  personas générées par item (+ `n_neutral` neutres)       → variante principale « dyn2n1 »
    static   personas génériques fixes (analyste / praticien / critique) → contrôle « persona inadaptée »
    none     tous les proposeurs neutres (Self-MoA, diversité par échantillonnage seulement) → contrôle

    moa_bench.py run --arch topo_dynamic_persona_moa --arch-kwargs '{"variant": {"persona_mode": "none"}}'

Règles anti-fuite (skill moa-scientific-rigor) : aucune entrée autre que l'énoncé ; aucun contenu, mot-clé ou
branche dérivé d'un item de benchmark ; pas de retouche de la sortie ; replis backend signalés.
"""
from __future__ import annotations

import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Union

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    safe_format,
    sanitize_thinking_output,
)

TAG = "topo_dynamic_persona_moa"
_FALLBACK_MARK = "Synthèse et raisonnement local ("


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def parse_personas(text: str, k: int) -> List[Dict[str, str]]:
    """Extrait jusqu'à k personas de lignes « RÔLE | ANGLE » (tolère numérotation, puces, « Role: »)."""
    personas: List[Dict[str, str]] = []
    seen = set()
    for line in (text or "").splitlines():
        s = line.strip().lstrip("-*•0123456789.) ").strip()
        if "|" not in s:
            continue
        role, _, focus = s.partition("|")
        role = role.split(":", 1)[-1].strip().strip("*").strip() if role.lower().startswith(("role", "rôle")) else role.strip().strip("*").strip()
        focus = focus.split(":", 1)[-1].strip() if focus.strip().lower().startswith(("focus", "angle")) else focus.strip()
        if not role or len(role) > 120 or role.lower() in seen:
            continue
        seen.add(role.lower())
        personas.append({"role": role[:120], "focus": focus[:240]})
        if len(personas) >= k:
            break
    return personas


class DynamicPersonaMoA(BaseArchitecture):
    """Proposeurs à personas dynamiques générées par énoncé (H-20260927-01)."""

    def __init__(self, config_path: Optional[Union[str, Dict[str, Any]]] = None, **kwargs: Any) -> None:
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "configs", f"{TAG}.json")
        super().__init__(config_path=config_path, architecture_tag=kwargs.get("architecture_tag", TAG))

    # ------------------------------------------------------------------ helpers
    def _call(self, spec: Dict[str, Any], prompt: str, system: str, traces: List[Dict[str, Any]], stage: str) -> str:
        """Appel LLM unique, instrumenté ; renvoie '' si le backend a renvoyé son faux texte de repli."""
        t0 = time.perf_counter()
        res = query_local_ollama(
            model=spec["model"],
            prompt=prompt,
            system_prompt=system,
            temp=spec.get("temperature", 0.2),
            max_tokens=spec.get("max_tokens", 800),
        )
        raw = str(res.get("response", ""))
        fallback = bool(res.get("backend_fallback")) or raw.startswith(_FALLBACK_MARK)
        text = "" if fallback else clean_model_verbiage(sanitize_thinking_output(raw)["clean_text"]).strip()
        traces.append({"stage": stage, "model": spec["model"], "latency_s": round(time.perf_counter() - t0, 3),
                       "words": len(text.split()), "backend_fallback": fallback})
        return text

    def _personas(self, prompt: str, cfg: Dict[str, Any], traces: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        mode = cfg.get("persona_mode", "dynamic")
        k = int(cfg.get("n_persona", 2))
        if mode == "none" or k <= 0:
            return []
        if mode == "static":
            return list(cfg["static_personas"])[:k]
        gen = cfg["persona_generator"]
        raw = self._call(gen, safe_format(gen["prompt_template"], prompt=prompt[: gen.get("prompt_chars", 1500)], k=k),
                         gen.get("system", ""), traces, "persona_generator")
        personas = parse_personas(raw, k)
        # Complément générique si l'analyse échoue (compté dans les métadonnées, pas masqué)
        for p in cfg["static_personas"]:
            if len(personas) >= k:
                break
            if p["role"].lower() not in {q["role"].lower() for q in personas}:
                personas.append(dict(p, fallback=True))
        return personas

    # ------------------------------------------------------------------ main
    def execute(self, prompt: str = "", context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> ArchitectureOutput:
        prompt = prompt or kwargs.get("task", "") or ""
        cfg = _deep_merge(self.config, kwargs.get("variant") or {})
        t0 = time.perf_counter()
        traces: List[Dict[str, Any]] = []
        mode = cfg.get("persona_mode", "dynamic")

        personas = self._personas(prompt, cfg, traces)
        n_neutral = int(cfg.get("n_neutral", 1))
        if mode == "none":
            n_neutral = int(cfg.get("n_persona", 2)) + n_neutral  # même nombre total de proposeurs
        prop = cfg["proposer"]
        systems = [safe_format(prop["persona_system_template"], role=p["role"], focus=p.get("focus", "")) for p in personas]
        systems += [prop["neutral_system"]] * n_neutral

        workers = max(1, int(cfg.get("parallel_workers", 1)))  # llama-server -np 1 → >1 ne fait que mettre en file
        with ThreadPoolExecutor(max_workers=workers) as ex:
            proposals = list(ex.map(
                lambda sp: self._call(prop, safe_format(prop.get("prompt_template", "{prompt}"), prompt=prompt), sp[1], traces, f"proposer_{sp[0]}"),
                enumerate(systems, 1),
            ))
        valid = [p for p in proposals if p]

        if not valid:
            final = ""
        elif len(valid) == 1:
            final = valid[0]
        else:
            joined = "\n\n".join(f"[Candidate {i}]\n{p[: int(cfg.get('proposal_chars', 1800))]}" for i, p in enumerate(valid, 1))
            agg = cfg["aggregator"]
            final = self._call(agg, safe_format(agg["prompt_template"], prompt=prompt, proposals=joined),
                               agg.get("system", ""), traces, "aggregate")
            if not final:  # agrégateur KO → première proposition valide plutôt qu'une réponse vide
                final = valid[0]

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final,
            final_text=final,
            latency_seconds=round(time.perf_counter() - t0, 3),
            iterations=1,
            proposers_count=len(valid),
            proposals=valid,
            metadata={
                "routed_category": f"PERSONA_{mode.upper()}",
                "persona_mode": mode,
                "personas": personas,
                "persona_fallbacks": sum(1 for p in personas if p.get("fallback")),
                "n_neutral": n_neutral,
                "models_used": sorted({t["model"] for t in traces}),
                "llm_calls": len(traces),
                "backend_fallbacks": sum(1 for t in traces if t["backend_fallback"]),
                "traces": traces,
            },
        )
