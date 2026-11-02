"""Intervalle de Wilson (score binomial) et test de disjonction, utilisés par la porte de promotion."""

from __future__ import annotations

import math
from typing import Tuple


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Intervalle de confiance de Wilson (95 % par défaut) pour une proportion `successes / n`.

    Retourne `(0.0, 1.0)` si `n == 0` (aucune information)."""
    if n <= 0:
        return 0.0, 1.0
    successes = max(0, min(successes, n))
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def intervals_disjoint(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """Vrai si les deux intervalles ne se recouvrent pas (critère « baisse significative » de la porte)."""
    return a[1] < b[0] or b[1] < a[0]


def rate_with_ci(successes: int, n: int) -> dict:
    lo, hi = wilson_interval(successes, n)
    return {"successes": int(successes), "n": int(n), "rate": (successes / n) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}
