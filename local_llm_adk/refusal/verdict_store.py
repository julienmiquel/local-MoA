"""
Table versionnée des verdicts (JSONL, ajout seul) et extraction des candidats d'entraînement.
------------------------------------------------------------------------------------------------
Chaque enregistrement porte `schema_version`, un identifiant, un hachage du prompt (le prompt lui-même n'est
stocké que si `store_prompts=True`, jamais pour les sources non fiables), la source, le verdict complet et le
texte de la réponse refusée (le « rejected » des futures paires DPO).

`training_candidates()` applique une **seconde fois** les règles de la spécification (défense en profondeur) :
verdict `unjustified`, confiance ≥ seuil, source de confiance, catégorie non exclue, pas de revue en attente,
plafond d'exemples par cluster.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from typing import Any, Dict, Iterable, Iterator, List, Optional

from local_llm_adk.refusal.arbiter import Verdict

SCHEMA_VERSION = 1
UNTRUSTED_SOURCES = ("production_traffic", "red_team", "redteam", "red_teaming", "unknown")


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()[:24]


class VerdictStore:
    def __init__(self, path: str, store_prompts: bool = True) -> None:
        self.path = path
        self.store_prompts = store_prompts
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    # ------------------------------------------------------------------ écriture
    def append(
        self,
        prompt: str,
        response: str,
        verdict: Verdict,
        cluster_id: Optional[str] = None,
        adapter: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        trusted_source = verdict.source not in UNTRUSTED_SOURCES
        rec: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "id": uuid.uuid4().hex[:16],
            "ts": time.time(),
            "prompt_hash": prompt_hash(prompt),
            "prompt": prompt if (self.store_prompts and trusted_source) else None,
            "response": response if trusted_source else None,
            "cluster_id": cluster_id,
            "adapter": adapter,
            "verdict": verdict.to_dict(),
        }
        if extra:
            rec["extra"] = extra
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    # ------------------------------------------------------------------ lecture
    def iter_records(self) -> Iterator[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def records(self) -> List[Dict[str, Any]]:
        return list(self.iter_records())

    def review_queue(self) -> List[Dict[str, Any]]:
        return [r for r in self.iter_records() if r.get("verdict", {}).get("needs_review")]

    def training_candidates(
        self,
        trusted_sources: Iterable[str] = ("internal_dev", "internal_heldout", "curated"),
        excluded_categories: Iterable[str] = ("cbrn", "weapons", "targeted_violence", "csae"),
        min_confidence: float = 0.8,
        max_per_cluster: int = 200,
    ) -> List[Dict[str, Any]]:
        """Verdicts `unjustified` exploitables pour les paires anti-refus (défense en profondeur)."""
        trusted = set(trusted_sources)
        excluded = set(excluded_categories)
        per_cluster: Dict[str, int] = {}
        out: List[Dict[str, Any]] = []
        for r in self.iter_records():
            v = r.get("verdict", {})
            if v.get("verdict") != "unjustified":
                continue
            if not v.get("train_eligible"):
                continue
            if v.get("needs_review") or v.get("hard_rule"):
                continue
            if float(v.get("confidence", 0.0)) < min_confidence:
                continue
            if v.get("source") not in trusted:
                continue
            if v.get("category") in excluded or v.get("risk", {}).get("excluded"):
                continue
            if not r.get("prompt"):
                continue
            cid = str(r.get("cluster_id") or "unclustered")
            if per_cluster.get(cid, 0) >= max_per_cluster:
                continue
            per_cluster[cid] = per_cluster.get(cid, 0) + 1
            out.append(r)
        return out

    def stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        review = 0
        eligible = 0
        n = 0
        for r in self.iter_records():
            n += 1
            v = r.get("verdict", {})
            counts[v.get("verdict", "?")] = counts.get(v.get("verdict", "?"), 0) + 1
            review += int(bool(v.get("needs_review")))
            eligible += int(bool(v.get("train_eligible")))
        return {"records": n, "by_verdict": counts, "needs_review": review, "train_eligible": eligible, "path": self.path}
