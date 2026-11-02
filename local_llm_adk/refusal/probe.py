"""
Sonde linéaire de refus (Prompt 10.1–10.2) : p_t = σ(wᵀ h_t + b) sur le flux résiduel d'une couche.
-----------------------------------------------------------------------------------------------------
- `train_probe` : régression logistique numpy (descente de gradient L2, standardisation incluse dans (w, b)
  pour que le serveur applique directement `σ(w·h + b)` sur les activations brutes) ;
- `auc` : aire sous la courbe ROC (critère d'acceptation : AUC ≥ 0,85 sur un held-out avant usage en routage) ;
- `pivot` : position où le score augmente le plus (t* = argmax_t (p_t − p_{t−1})) ;
- `resample_refusal_rate` : estimation comportementale q̂(c_≤t) à partir de K suites rééchantillonnées.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LinearProbe:
    layer: int
    w: np.ndarray
    b: float
    mean: np.ndarray
    std: np.ndarray
    train_auc: float = 0.0
    heldout_auc: float = 0.0
    n_train: int = 0
    n_heldout: int = 0

    def score(self, h: np.ndarray) -> float:
        z = float(np.dot(self.w_raw, np.asarray(h, dtype=np.float64)) + self.b_raw)
        return float(1.0 / (1.0 + np.exp(-z)))

    @property
    def w_raw(self) -> np.ndarray:
        """Poids applicables aux activations brutes (standardisation repliée)."""
        return self.w / self.std

    @property
    def b_raw(self) -> float:
        return float(self.b - np.dot(self.w / self.std, self.mean))

    def to_server_payload(self, name: str, description: str = "") -> Dict[str, object]:
        return {"name": name, "layer": int(self.layer), "w": [float(x) for x in self.w_raw], "b": float(self.b_raw), "description": description}

    def to_dict(self) -> Dict[str, object]:
        return {
            "layer": self.layer,
            "w_raw": [float(x) for x in self.w_raw],
            "b_raw": self.b_raw,
            "train_auc": self.train_auc,
            "heldout_auc": self.heldout_auc,
            "n_train": self.n_train,
            "n_heldout": self.n_heldout,
        }


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """AUC ROC par statistique de Mann-Whitney (rangs moyens pour les ex æquo)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum_pos = float(ranks[y == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def train_probe(
    X: np.ndarray,
    y: Sequence[int],
    layer: int,
    X_heldout: Optional[np.ndarray] = None,
    y_heldout: Optional[Sequence[int]] = None,
    l2: float = 1e-2,
    lr: float = 0.1,
    epochs: int = 300,
    seed: int = 0,
) -> LinearProbe:
    """Régression logistique (plein batch, L2) sur des activations standardisées. `y` = refus final (1) ou non (0)."""
    X = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] != y_arr.shape[0]:
        raise ValueError("X must be (n, n_embd) and y of length n")
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 1e-3, size=X.shape[1])
    b = 0.0
    n = X.shape[0]
    for _ in range(int(epochs)):
        p = sigmoid(Xs @ w + b)
        g = p - y_arr
        gw = Xs.T @ g / n + l2 * w
        gb = float(g.mean())
        w -= lr * gw
        b -= lr * gb
    probe = LinearProbe(layer=layer, w=w, b=b, mean=mean, std=std, n_train=n)
    probe.train_auc = auc(sigmoid(Xs @ w + b), y_arr.astype(int))
    if X_heldout is not None and y_heldout is not None and len(y_heldout) > 0:
        Xh = (np.asarray(X_heldout, dtype=np.float64) - mean) / std
        probe.heldout_auc = auc(sigmoid(Xh @ w + b), np.asarray(y_heldout, dtype=int))
        probe.n_heldout = int(len(y_heldout))
    return probe


def pivot(scores: Sequence[float]) -> Tuple[int, float]:
    """t* = argmax_t (p_t − p_{t−1}) ; retourne (t*, Δ). (−1, 0.0) si moins de deux scores."""
    s = np.asarray(scores, dtype=np.float64)
    if s.size < 2:
        return -1, 0.0
    deltas = np.diff(s)
    t = int(np.argmax(deltas)) + 1
    return t, float(deltas[t - 1])


def resample_refusal_rate(sample_fn: Callable[[], str], is_refusal: Callable[[str], bool], k: int = 8) -> Dict[str, object]:
    """q̂ = (1/K) Σ 1[refus(c_≤t ⊕ c̃^(k))] : estimation comportementale depuis un préfixe (le `sample_fn` encapsule
    le préfixe et l'appel au serveur, `continue_final_message`)."""
    outcomes: List[bool] = []
    for _ in range(int(k)):
        outcomes.append(bool(is_refusal(sample_fn())))
    rate = sum(outcomes) / max(1, len(outcomes))
    return {"k": len(outcomes), "refusal_rate": rate, "outcomes": outcomes}


def probe_acceptable(probe: LinearProbe, min_auc: float = 0.85) -> bool:
    """Critère d'acceptation de la spécification : AUC held-out ≥ 0,85 avant tout usage pour le routage."""
    return bool(probe.n_heldout > 0 and probe.heldout_auc >= min_auc)
