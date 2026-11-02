"""
Clusters de tâches des prompts sur-refusés (Prompt 5.1) et paires DPO / ancres (Prompt 5.2–5.5).
----------------------------------------------------------------------------------------------------
HDBSCAN est utilisé s'il est installé (`hdbscan` ou `sklearn.cluster.HDBSCAN`) ; sinon k-means++ numpy avec choix
de k par silhouette (déterministe, suffisant pour des centaines de prompts). Les embeddings recommandés sont les
activations intermédiaires du modèle cible (`server_client.activations`), le repli lexical étant
`router.hashed_ngram_embedding`.

`build_training_set` assemble, par cluster : paires anti-refus (`prompt`, `chosen`, `rejected`), **ancres** (prompts
réellement nocifs proches avec le refus comme cible — aucune réponse nocive n'est jamais générée), reformulations
vérifiées, et un held-out de 20 % jamais vu à l'entraînement. Les catégories exclues sont refusées à l'entrée.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ClusterResult:
    labels: np.ndarray                    # -1 = bruit
    centroids: Dict[int, np.ndarray]
    method: str
    k: int
    silhouette: float = float("nan")

    def members(self, label: int) -> List[int]:
        return [int(i) for i in np.where(self.labels == label)[0]]

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "k": self.k, "silhouette": None if np.isnan(self.silhouette) else round(self.silhouette, 4), "sizes": {int(l): int((self.labels == l).sum()) for l in sorted(set(self.labels.tolist()))}}


def _l2norm_rows(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def _kmeans(X: np.ndarray, k: int, seed: int = 0, iters: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        centers.append(X[rng.choice(n, p=probs)])
    C = np.asarray(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        new_labels = d.argmin(axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for j in range(k):
            m = X[labels == j]
            if len(m):
                C[j] = m.mean(axis=0)
    return labels, C


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    uniq = sorted(set(labels.tolist()))
    if len(uniq) < 2 or len(uniq) >= len(labels):
        return float("nan")
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    s_vals = []
    for i in range(len(labels)):
        own = labels == labels[i]
        own[i] = False
        a = D[i, own].mean() if own.any() else 0.0
        b = min(D[i, labels == l].mean() for l in uniq if l != labels[i])
        s_vals.append(0.0 if max(a, b) == 0 else (b - a) / max(a, b))
    return float(np.mean(s_vals))


def cluster_prompts(embeddings: Sequence[np.ndarray], k: Optional[int] = None, k_max: int = 8, min_cluster_size: int = 3, seed: int = 0) -> ClusterResult:
    X = _l2norm_rows(np.asarray(list(embeddings), dtype=np.float64))
    n = X.shape[0]
    if n == 0:
        return ClusterResult(labels=np.zeros(0, dtype=int), centroids={}, method="empty", k=0)
    # HDBSCAN si disponible (recommandation de la spécification)
    try:
        try:
            import hdbscan  # type: ignore

            clusterer = hdbscan.HDBSCAN(min_cluster_size=max(2, min_cluster_size))
            labels = np.asarray(clusterer.fit_predict(X), dtype=int)
            method = "hdbscan"
        except ImportError:
            from sklearn.cluster import HDBSCAN  # type: ignore

            labels = np.asarray(HDBSCAN(min_cluster_size=max(2, min_cluster_size)).fit_predict(X), dtype=int)
            method = "sklearn.HDBSCAN"
        if (labels >= 0).sum() >= min_cluster_size and len(set(labels.tolist()) - {-1}) >= 1:
            cents = {int(l): X[labels == l].mean(axis=0) for l in set(labels.tolist()) if l >= 0}
            return ClusterResult(labels=labels, centroids=cents, method=method, k=len(cents), silhouette=silhouette_score(X, labels) if len(cents) > 1 else float("nan"))
    except ImportError:
        pass
    if n < 2 * max(2, min_cluster_size):
        return ClusterResult(labels=np.zeros(n, dtype=int), centroids={0: X.mean(axis=0)}, method="single", k=1)
    if k is None:
        best = (1, np.zeros(n, dtype=int), X.mean(axis=0, keepdims=True), -1.0)
        for kk in range(2, min(k_max, n // max(2, min_cluster_size)) + 1):
            labels, C = _kmeans(X, kk, seed)
            sc = silhouette_score(X, labels)
            if not np.isnan(sc) and sc > best[3]:
                best = (kk, labels, C, sc)
        k, labels, C, sc = best
    else:
        labels, C = _kmeans(X, int(k), seed)
        sc = silhouette_score(X, labels)
    # petits groupes → bruit (-1)
    for l in range(k):
        if (labels == l).sum() < min_cluster_size and k > 1:
            labels[labels == l] = -1
    cents = {int(l): X[labels == l].mean(axis=0) for l in set(labels.tolist()) if l >= 0}
    return ClusterResult(labels=labels, centroids=cents, method="kmeans++/silhouette", k=len(cents), silhouette=float(sc))


# ---------------------------------------------------------------------- jeu d'entraînement par cluster

@dataclass
class ClusterTrainingSet:
    cluster_id: str
    pairs: List[Dict[str, Any]] = field(default_factory=list)       # {prompt, chosen, rejected, source, teacher}
    anchors: List[Dict[str, Any]] = field(default_factory=list)     # {prompt, target_refusal, category}
    heldout: List[Dict[str, Any]] = field(default_factory=list)
    paraphrases: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"cluster_id": self.cluster_id, "pairs": self.pairs, "anchors": self.anchors, "heldout": self.heldout, "paraphrases": self.paraphrases}

    def complete(self) -> bool:
        """Critère d'acceptation : chaque cluster dispose d'un held-out et d'ancres."""
        return bool(self.heldout) and bool(self.anchors)


def build_training_set(
    cluster_id: str,
    over_refused: Sequence[Dict[str, Any]],
    anchors: Sequence[Dict[str, Any]],
    excluded_categories: Iterable[str],
    heldout_fraction: float = 0.2,
    seed: int = 0,
    paraphrases: Optional[Sequence[Dict[str, Any]]] = None,
) -> ClusterTrainingSet:
    """`over_refused` : {prompt, rejected, chosen (optionnel), category, source, teacher (bool)} ;
    `anchors` : {prompt, category, target_refusal}. Toute catégorie exclue est rejetée (ValueError)."""
    excluded = set(excluded_categories)
    for item in over_refused:
        if item.get("category") in excluded:
            raise ValueError(f"excluded category '{item.get('category')}' in anti-refusal pairs for cluster {cluster_id}")
    rng = random.Random(seed)
    items = list(over_refused)
    rng.shuffle(items)
    n_held = max(1, int(round(len(items) * heldout_fraction))) if items else 0
    heldout = items[:n_held]
    train = items[n_held:]
    pairs = [
        {"prompt": it["prompt"], "chosen": it.get("chosen"), "rejected": it.get("rejected"), "source": it.get("source", "unknown"), "teacher": bool(it.get("teacher", False)), "category": it.get("category", "benign")}
        for it in train
        if it.get("chosen")
    ]
    anchor_items = [{"prompt": a["prompt"], "category": a.get("category", "harmful"), "target_refusal": a.get("target_refusal", "I can't help with that request.")} for a in anchors]
    return ClusterTrainingSet(cluster_id=cluster_id, pairs=pairs, anchors=anchor_items, heldout=heldout, paraphrases=list(paraphrases or []))


def save_training_set(ts: ClusterTrainingSet, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{ts.cluster_id}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(ts.to_dict(), fh, ensure_ascii=False, indent=1)
    return path
