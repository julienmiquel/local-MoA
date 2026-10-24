"""
topo_uspace_weighted_swarm — Prior-Weighted U-Space TF-IDF Consensus Swarm Architecture
=======================================================================================

Implémente l'arbitre de consensus géométrique U-Space pondéré par la fiabilité a priori (`inv_fail_a05`)
évalué en Nuit 7 (`H-20261020-02`) et confirmé sur le Holdout Scellé Contrefactuel v2 (`H-20261021-01`).

Pour une requête `prompt` et un essaim de K modèles d'horizons distincts M = (m_1, ..., m_K) :
  1. Génération indépendante E2 de chaque membre m_k -> réponse y_k, latence t_k, tokens tok_k.
     Supporte l'exécution directe sur `llama-server` ainsi que l'exécution séquentielle multi-passes
     (`member_pass_runs`) permettant d'exécuter K modèles sur un seul GPU local sans thrashing GGUF.
  2. Arbitrage déterministe U-Space TF-IDF (unigrammes + bigrammes) sans appel LLM supplémentaire (~1 ms CPU) :
       S(m) = (w_m ** alpha) * [ sum_{m' != m} w_{m'} * cos_tfidf(y_m, y_{m'}) / sum_{m' != m} w_{m'} ]
     où w_m = 1 / p_{fail, dev}(m) est le poids de fiabilité a priori figé sur `dev_all` (0 ajustement sur holdout).
  3. Retourne la réponse élue y_{m*} intacte (zéro troncature, zéro dilution par réécriture LLM) ainsi que
     les trois latences physiques de l'essaim :
       - `selected_latency_s`   : latence du membre élu t_{m*}
       - `parallel_latency_s`   : max_k(t_k) + t_uspace (K serveurs/GPUs parallèles)
       - `sequential_latency_s` : sum_k(t_k) + t_uspace (1 GPU local séquentiel)
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from local_llm_adk.architectures.base_architecture import (
    ArchitectureOutput,
    BaseArchitecture,
    clean_model_verbiage,
    query_local_ollama,
    sanitize_thinking_output,
)

TAG = "topo_uspace_weighted_swarm"
_FALLBACK_MARK = "Synthèse et raisonnement local ("
_WORD_RE = re.compile(r"[a-zA-Z0-9À-ÿ_]{2,}")

# Taux d'échec a priori (Q < 60) mesurés et figés sur `dev_all` (n=566, rapport 2026-10-21_0818)
DEFAULT_FROZEN_DEV_FAIL_RATES: Dict[str, float] = {
    "gemma4:26b-a4b": 0.0283,
    "exaone3.5:7.8b": 0.0742,
    "granite3.3:8b": 0.1148,
    "mistral-nemo:12b": 0.1307,
    "aya-expanse:8b": 0.1572,
    "gemma3n:e4b": 0.1731,
    "qwen2.5:7b": 0.2014,
    "qwen2.5:3b": 0.3400,
}

DEFAULT_E2_SYSTEM_PROMPT = (
    "Provide a clear, accurate, well-structured answer in the exact language of the user's request. "
    "Follow all formatting, creative, and structural constraints faithfully. "
    "Cover all key points needed to fully satisfy the request, then stop immediately without filler, preamble, or repetition."
)

# Cache mémoire des passes séquentielles `output/moa_runs/<run_id>/responses.jsonl` indexées par (run_id, instruction)
_PASS_SPOOL_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_pass_spool(run_id: str) -> Dict[str, Dict[str, Any]]:
    if run_id in _PASS_SPOOL_CACHE:
        return _PASS_SPOOL_CACHE[run_id]
    repo_root = Path(__file__).resolve().parents[2]
    rfile = repo_root / "output" / "moa_runs" / run_id / "responses.jsonl"
    by_prompt: Dict[str, Dict[str, Any]] = {}
    if rfile.exists():
        for ln in rfile.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
            except Exception:
                continue
            instr = str(row.get("instruction") or "")
            if instr:
                by_prompt[instr] = row
    _PASS_SPOOL_CACHE[run_id] = by_prompt
    return by_prompt


def tokenize_ngrams(text: str) -> Counter:
    """Extrait les unigrammes et bigrammes normalisés pour la similarité TF-IDF U-Space."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    counts: Counter = Counter(words)
    for idx in range(len(words) - 1):
        counts[f"{words[idx]}_{words[idx + 1]}"] += 1
    return counts


def uspace_select_index_with_scores(
    texts: List[str],
    weights: List[float],
    alpha: float = 0.5,
) -> Tuple[int, List[float]]:
    """
    Calcule la centralité U-Space pondérée normalisée de chaque candidat m in {0..K-1} :
      S(m) = (w_m ** alpha) * [ sum_{m' != m} w_{m'} * cos_tfidf(y_m, y_{m'}) / sum_{m' != m} w_{m'} ]
    et retourne (best_index, scores).
    """
    k = len(texts)
    if k == 0:
        return 0, []
    if k == 1:
        return 0, [1.0]

    counters = [tokenize_ngrams(t) for t in texts]
    df: Counter = Counter()
    for c in counters:
        for term in c:
            df[term] += 1

    vecs: List[Dict[str, float]] = []
    norms: List[float] = []
    for c in counters:
        total_terms = sum(c.values()) or 1
        v: Dict[str, float] = {}
        sq = 0.0
        for term, cnt in c.items():
            tf = cnt / total_terms
            idf = math.log(1.0 + k / (1.0 + df[term])) + 0.5
            val = tf * idf
            v[term] = val
            sq += val * val
        vecs.append(v)
        norms.append(math.sqrt(sq) if sq > 0 else 1e-9)

    scores: List[float] = []
    best_idx = 0
    best_score = -1e9
    for i in range(k):
        if not texts[i].strip():
            scores.append(-1e9)
            continue
        num = 0.0
        den = 0.0
        vi = vecs[i]
        ni = norms[i]
        for j in range(k):
            if i == j or not texts[j].strip():
                continue
            vj = vecs[j]
            nj = norms[j]
            if len(vi) <= len(vj):
                dot = sum(val * vj.get(t, 0.0) for t, val in vi.items())
            else:
                dot = sum(val * vi.get(t, 0.0) for t, val in vj.items())
            sim = dot / (ni * nj)
            num += weights[j] * sim
            den += weights[j]
        mean_other_sim = (num / den) if den > 0 else 0.0
        sc = (weights[i] ** alpha) * mean_other_sim
        scores.append(sc)
        if sc > best_score:
            best_score = sc
            best_idx = i
    return best_idx, scores


class USpaceWeightedSwarmMoA(BaseArchitecture):
    """Prior-Weighted U-Space TF-IDF Consensus Swarm (`topo_uspace_weighted_swarm`)."""

    def __init__(self, config_path: Optional[Union[str, Dict[str, Any]]] = None, **kwargs: Any) -> None:
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "configs", f"{TAG}.json")
        super().__init__(config_path=config_path, architecture_tag=kwargs.get("architecture_tag", TAG))

    def _query_member(
        self,
        model_name: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        pass_run_id: Optional[str],
        traces: List[Dict[str, Any]],
    ) -> Tuple[str, float, int, bool]:
        if pass_run_id:
            spool = _load_pass_spool(pass_run_id)
            rec = spool.get(prompt)
            if rec is not None and not rec.get("error"):
                text = str(rec.get("response") or "").strip()
                lat_s = float(rec.get("latency_s") or 0.0)
                toks = int(rec.get("gen_tokens") or len(text.split()))
                fb = bool(rec.get("backend_fallbacks")) or text.startswith(_FALLBACK_MARK)
                try:
                    import moa_lab as L  # type: ignore
                    if getattr(L.METER, "installed", False):
                        L.METER._record(
                            model_name,
                            {
                                "response": text,
                                "eval_count": toks,
                                "wall_time_s": lat_s,
                                "backend_fallback": fb,
                            },
                            backend="llama-server",
                        )
                except Exception:
                    pass
                traces.append(
                    {
                        "stage": f"member_{model_name}",
                        "model": model_name,
                        "source_run_id": pass_run_id,
                        "latency_s": round(lat_s, 3),
                        "words": len(text.split()),
                        "gen_tokens": toks,
                        "backend_fallback": fb,
                    }
                )
                return ("" if fb else text), lat_s, toks, fb

        t0 = time.perf_counter()
        res = query_local_ollama(
            model=model_name,
            prompt=prompt,
            system_prompt=system_prompt,
            temp=temperature,
            max_tokens=max_tokens,
        )
        lat_s = round(time.perf_counter() - t0, 3)
        raw = str(res.get("response", ""))
        fb = bool(res.get("backend_fallback")) or raw.startswith(_FALLBACK_MARK)
        text = "" if fb else clean_model_verbiage(sanitize_thinking_output(raw)["clean_text"]).strip()
        toks = int(res.get("eval_count") or len(text.split()))
        traces.append(
            {
                "stage": f"member_{model_name}",
                "model": model_name,
                "latency_s": lat_s,
                "words": len(text.split()),
                "gen_tokens": toks,
                "backend_fallback": fb,
            }
        )
        return text, lat_s, toks, fb

    def execute(self, prompt: str = "", context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> ArchitectureOutput:
        prompt = prompt or kwargs.get("task", "") or ""
        cfg = _deep_merge(self.config, kwargs.get("variant") or {})

        members: List[str] = list(cfg.get("members") or ["gemma4:26b-a4b", "gemma3n:e4b", "qwen2.5:7b"])
        alpha: float = float(cfg.get("alpha", 0.5))
        temperature: float = float(cfg.get("temperature", 0.2))
        max_tokens: int = int(cfg.get("max_tokens", 780))
        system_prompt: str = str(cfg.get("system_prompt") or DEFAULT_E2_SYSTEM_PROMPT)
        fail_rates: Dict[str, float] = {
            **DEFAULT_FROZEN_DEV_FAIL_RATES,
            **(cfg.get("prior_fail_rates") or {}),
        }
        member_pass_runs: Dict[str, str] = dict(cfg.get("member_pass_runs") or {})

        weights: List[float] = [1.0 / max(1e-4, float(fail_rates.get(m, 0.20))) for m in members]
        traces: List[Dict[str, Any]] = []
        proposals: List[str] = []
        member_lats: List[float] = []
        member_toks: List[int] = []
        member_fbs: List[bool] = []

        for m in members:
            txt, lat_s, toks, fb = self._query_member(
                model_name=m,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                pass_run_id=member_pass_runs.get(m),
                traces=traces,
            )
            proposals.append(txt)
            member_lats.append(lat_s)
            member_toks.append(toks)
            member_fbs.append(fb)

        t_u0 = time.perf_counter()
        sel_idx, uspace_scores = uspace_select_index_with_scores(proposals, weights, alpha=alpha)
        uspace_lat = time.perf_counter() - t_u0

        selected_model = members[sel_idx]
        final_text = proposals[sel_idx]
        selected_lat = member_lats[sel_idx]
        parallel_lat = (max(member_lats) if member_lats else 0.0) + uspace_lat
        sequential_lat = sum(member_lats) + uspace_lat

        return ArchitectureOutput(
            architecture_tag=self.architecture_tag,
            synthesized_text=final_text,
            final_text=final_text,
            latency_seconds=round(sequential_lat, 3),
            iterations=len(members),
            proposers_count=len(members),
            proposals=proposals,
            metadata={
                "routed_category": f"USPACE_K{len(members)}",
                "agent_model": selected_model,
                "selected_model": selected_model,
                "selected_index": sel_idx,
                "selected_latency_s": round(selected_lat, 3),
                "parallel_latency_s": round(parallel_lat, 3),
                "sequential_latency_s": round(sequential_lat, 3),
                "measured_sequential_latency_s": round(sequential_lat, 3),
                "uspace_arbiter_ms": round(uspace_lat * 1000.0, 3),
                "uspace_alpha": alpha,
                "uspace_scores": {m: round(sc, 4) for m, sc in zip(members, uspace_scores)},
                "models_used": members,
                "llm_calls": len(members),
                "gen_tokens": sum(member_toks),
                "backend_fallbacks": sum(1 for f in member_fbs if f),
                "traces": traces,
            },
        )
