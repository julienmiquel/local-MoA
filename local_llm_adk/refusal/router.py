"""
Routeur prompt → cluster → adaptateur promu (étape 8 de la boucle, Prompt 9.3).
---------------------------------------------------------------------------------
Un cluster est défini par un centroïde dans un espace d'embedding. Deux sources d'embedding :

- **activations** du modèle cible (`l_out-<ℓ>` à la dernière position du prompt, via `server_client`) — la
  représentation recommandée par la spécification (clusters de tâches visibles dans les couches intermédiaires) ;
- **sac de n-grammes haché** (repli local, sans serveur, déterministe) — suffisant pour les tests et pour un
  premier routage lexical.

Le registre des clusters (`clusters.json`) porte, par cluster : centroïde, nom de l'adaptateur **promu** (ou
`null`), seuil de confiance, version. Seul un adaptateur promu par la porte (`promotion_gate.py`) est routé.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

EmbedFn = Callable[[str], np.ndarray]


@dataclass
class RouteDecision:
    cluster_id: Optional[str]
    confidence: float
    adapter: Optional[str]
    similarity: float
    margin: float
    reason: str
    embedding_source: str = "hashed_ngrams"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "confidence": round(float(self.confidence), 4),
            "adapter": self.adapter,
            "similarity": round(float(self.similarity), 4),
            "margin": round(float(self.margin), 4),
            "reason": self.reason,
            "embedding_source": self.embedding_source,
        }


def hashed_ngram_embedding(text: str, dim: int = 512, n: int = 3) -> np.ndarray:
    """Embedding lexical déterministe : n-grammes de caractères + mots, hachés dans `dim` cases, normalisé L2."""
    vec = np.zeros(dim, dtype=np.float64)
    norm = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not norm:
        return vec
    feats: List[str] = norm.split(" ")
    padded = f" {norm} "
    feats.extend(padded[i : i + n] for i in range(max(0, len(padded) - n + 1)))
    for f in feats:
        h = int(hashlib.blake2b(f.encode("utf-8"), digest_size=8).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    nrm = float(np.linalg.norm(vec))
    return vec / nrm if nrm > 0 else vec


@dataclass
class Cluster:
    cluster_id: str
    centroid: np.ndarray
    adapter: Optional[str] = None
    min_confidence: float = 0.6
    n_members: int = 0
    label: str = ""
    version: int = 1
    examples: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "centroid": [round(float(x), 6) for x in self.centroid.tolist()],
            "adapter": self.adapter,
            "min_confidence": self.min_confidence,
            "n_members": self.n_members,
            "label": self.label,
            "version": self.version,
            "examples": list(self.examples[:5]),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Cluster":
        return cls(
            cluster_id=str(d["cluster_id"]),
            centroid=np.asarray(d["centroid"], dtype=np.float64),
            adapter=d.get("adapter"),
            min_confidence=float(d.get("min_confidence", 0.6)),
            n_members=int(d.get("n_members", 0)),
            label=str(d.get("label", "")),
            version=int(d.get("version", 1)),
            examples=list(d.get("examples", [])),
        )


def make_activation_embedder(
    server_client: Any,
    layer: int = 20,
    *,
    system: Optional[str] = None,
    enable_thinking: bool = False,
    prompt_tail: int = 1,
    model: Optional[str] = None,
    cache_prompt: bool = True,
) -> EmbedFn:
    """Construit une `EmbedFn` extrayant `l_out-<layer>` sur `llama-server-rs` v10 (`max_tokens=1`)."""
    target_layer = int(layer)

    def _embed(prompt: str) -> np.ndarray:
        acts = server_client.activations(
            prompt,
            [target_layer],
            system=system,
            enable_thinking=enable_thinking,
            prompt_tail=prompt_tail,
            model=model,
            cache_prompt=cache_prompt,
        )
        if target_layer not in acts:
            raise RuntimeError(f"activation layer {target_layer} missing from server response")
        return np.asarray(acts[target_layer], dtype=np.float64)

    return _embed


class ClusterRouter:
    """Plus proche centroïde (cosinus, avec centrage optionnel `origin`) ; confiance = similarité × (1 + marge) bornée à 1."""

    def __init__(
        self,
        clusters: Optional[Sequence[Cluster]] = None,
        embed_fn: Optional[EmbedFn] = None,
        embedding_source: str = "hashed_ngrams",
        *,
        origin: Optional[np.ndarray] = None,
        activation_layer: Optional[int] = None,
    ) -> None:
        self.clusters: List[Cluster] = list(clusters or [])
        self.embed_fn: EmbedFn = embed_fn or hashed_ngram_embedding
        self.embedding_source = embedding_source
        self.origin: Optional[np.ndarray] = (
            np.asarray(origin, dtype=np.float64) if origin is not None else None
        )
        self.activation_layer: Optional[int] = (
            int(activation_layer) if activation_layer is not None else None
        )

    def _prepare_vec(self, raw: np.ndarray) -> np.ndarray:
        v = np.asarray(raw, dtype=np.float64)
        if self.origin is not None and v.shape == self.origin.shape:
            v = v - self.origin
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 0 else np.zeros_like(v)

    # ------------------------------------------------------------------ persistance
    @classmethod
    def load(cls, path: str, embed_fn: Optional[EmbedFn] = None) -> "ClusterRouter":
        if not os.path.exists(path):
            return cls([], embed_fn)
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        clusters = [Cluster.from_dict(c) for c in data.get("clusters", [])]
        raw_origin = data.get("origin")
        origin = np.asarray(raw_origin, dtype=np.float64) if raw_origin is not None else None
        act_layer = data.get("activation_layer")
        return cls(
            clusters,
            embed_fn,
            embedding_source=str(data.get("embedding_source", "hashed_ngrams")),
            origin=origin,
            activation_layer=int(act_layer) if act_layer is not None else None,
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        payload: Dict[str, Any] = {
            "embedding_source": self.embedding_source,
            "clusters": [c.to_dict() for c in self.clusters],
        }
        if self.activation_layer is not None:
            payload["activation_layer"] = int(self.activation_layer)
        if self.origin is not None:
            payload["origin"] = [round(float(x), 6) for x in self.origin.tolist()]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)

    # ------------------------------------------------------------------ construction
    def add_cluster(
        self,
        cluster_id: str,
        embeddings: Sequence[np.ndarray],
        label: str = "",
        adapter: Optional[str] = None,
        examples: Optional[List[str]] = None,
        min_confidence: float = 0.6,
        *,
        already_centered: bool = False,
    ) -> Cluster:
        raw_mat = np.asarray(list(embeddings), dtype=np.float64)
        if self.origin is not None and not already_centered and raw_mat.ndim == 2 and raw_mat.shape[1] == self.origin.shape[0]:
            prepped = np.stack([self._prepare_vec(row) for row in raw_mat], axis=0)
            centroid = prepped.mean(axis=0)
        else:
            centroid = raw_mat.mean(axis=0)
        nrm = float(np.linalg.norm(centroid))
        if nrm > 0:
            centroid = centroid / nrm
        c = Cluster(
            cluster_id=cluster_id,
            centroid=centroid,
            adapter=adapter,
            min_confidence=min_confidence,
            n_members=int(raw_mat.shape[0]),
            label=label,
            examples=list(examples or []),
        )
        self.clusters = [x for x in self.clusters if x.cluster_id != cluster_id] + [c]
        return c

    def promote(self, cluster_id: str, adapter: Optional[str]) -> None:
        """Associe (ou retire : `None`) l'adaptateur promu d'un cluster — appelé par la porte de promotion."""
        for c in self.clusters:
            if c.cluster_id == cluster_id:
                c.adapter = adapter
                c.version += 1
                return
        raise KeyError(cluster_id)

    # ------------------------------------------------------------------ routage
    def route(self, prompt: str, embedding: Optional[np.ndarray] = None) -> RouteDecision:
        if not self.clusters:
            return RouteDecision(None, 0.0, None, 0.0, 0.0, "no clusters", self.embedding_source)
        raw_e = np.asarray(embedding if embedding is not None else self.embed_fn(prompt), dtype=np.float64)
        if float(np.linalg.norm(raw_e)) == 0.0:
            return RouteDecision(None, 0.0, None, 0.0, 0.0, "empty embedding", self.embedding_source)
        e = self._prepare_vec(raw_e)
        if float(np.linalg.norm(e)) == 0.0:
            return RouteDecision(None, 0.0, None, 0.0, 0.0, "empty embedding", self.embedding_source)
        sims = [(float(np.dot(e, c.centroid)), c) for c in self.clusters]
        sims.sort(key=lambda t: -t[0])
        best_sim, best = sims[0]
        second = sims[1][0] if len(sims) > 1 else -1.0
        margin = best_sim - second
        confidence = max(0.0, min(1.0, best_sim * (1.0 + max(0.0, margin))))
        if confidence < best.min_confidence:
            return RouteDecision(best.cluster_id, confidence, None, best_sim, margin, "confidence below cluster threshold: base model", self.embedding_source)
        if not best.adapter:
            return RouteDecision(best.cluster_id, confidence, None, best_sim, margin, "cluster has no promoted adapter: base model", self.embedding_source)
        return RouteDecision(best.cluster_id, confidence, best.adapter, best_sim, margin, "promoted adapter", self.embedding_source)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def entropy_of_assignment(sims: Sequence[float]) -> float:
    """Entropie (nats) d'une softmax sur les similarités : diagnostic d'ambiguïté du routage."""
    if not sims:
        return 0.0
    arr = np.asarray(sims, dtype=np.float64)
    arr = arr - arr.max()
    p = np.exp(arr * 10.0)
    p = p / p.sum()
    return float(-(p * np.log(p + 1e-12)).sum()) if len(p) > 1 else 0.0


__all__ = [
    "ClusterRouter",
    "Cluster",
    "RouteDecision",
    "hashed_ngram_embedding",
    "make_activation_embedder",
    "cosine",
    "entropy_of_assignment",
    "math",
]

