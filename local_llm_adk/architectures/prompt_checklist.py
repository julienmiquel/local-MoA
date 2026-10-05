"""Liste de contrôle dérivée UNIQUEMENT de l'énoncé (remplace l'ancien canal `required_facts`).

Contexte (audit 2026-09-26, skill `moa-scientific-rigor`) : 77 fichiers du système testé recevaient
`required_facts` — les faits/valeurs attendus par le benchmark — et les réinjectaient dans le prompt de
raffinement (« Intègre les éléments manquants : ['0.942'] »), s'en servaient pour pondérer les agents
(co-failure) et pour s'auto-noter. Ce canal a été retiré mécaniquement ; les boucles de complétude
opèrent désormais sur une liste construite à partir de l'énoncé seul.

Par défaut la liste est VIDE : c'est exactement le comportement qu'avaient ces architectures dans le
harnais (`moa_bench.py` ne transmet que le prompt), donc aucun score mesuré sans fuite n'est modifié.
L'extraction de termes de l'énoncé est une hypothèse de mécanisme à part entière : l'activer avec
`MOA_PROMPT_CHECKLIST=1` (ou `enabled=True`) et la mesurer sur `dev*` avant toute adoption.
"""

from __future__ import annotations

import os
import re
from typing import List, Optional

_STOP = {
    # fr
    "alors", "après", "avec", "avoir", "cette", "comme", "comment", "dans", "donc", "elle", "elles", "entre",
    "être", "faire", "leur", "leurs", "mais", "même", "nous", "pour", "quel", "quelle", "quelles", "quels",
    "sans", "sont", "sous", "tous", "tout", "toute", "toutes", "très", "vous", "votre", "était", "serait",
    "devrait", "explique", "expliquez", "donne", "donnez", "décris", "décrivez", "calcule", "calculez",
    # en
    "about", "after", "also", "been", "being", "could", "does", "each", "explain", "from", "give", "have",
    "into", "just", "more", "most", "only", "other", "please", "should", "some", "such", "than", "that",
    "their", "them", "then", "there", "these", "they", "this", "those", "what", "when", "where", "which",
    "while", "with", "would", "your", "write", "describe", "provide", "list",
}

_NUM_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?\s?(?:%|km|kg|ms|s|h|gb|go|mb|mo)?(?!\w)", re.IGNORECASE)
_TECH_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9]*[A-Z0-9][A-Za-z0-9]*|[a-z]+(?:[-_][a-z0-9]+)+|[A-Za-z]+\d+[A-Za-z0-9]*)\b")
_WORD_RE = re.compile(r"\b[^\W\d_]{7,}\b", re.UNICODE)


def _enabled(flag: Optional[bool]) -> bool:
    if flag is not None:
        return bool(flag)
    return os.environ.get("MOA_PROMPT_CHECKLIST", "").strip().lower() in {"1", "true", "yes", "on"}


def prompt_checklist_from(prompt: Optional[str], enabled: Optional[bool] = None, max_items: int = 8) -> List[str]:
    """Termes saillants de l'énoncé (nombres, acronymes/identifiants techniques, mots longs), sans doublon.

    Ne reçoit que le texte du prompt : aucune donnée de référence ne peut y transiter.
    Renvoie [] tant que le mécanisme n'est pas explicitement activé (voir docstring du module).
    """
    if not prompt or not _enabled(enabled):
        return []
    seen, out = set(), []
    for rx in (_NUM_RE, _TECH_RE, _WORD_RE):
        for m in rx.finditer(prompt):
            term = m.group(0).strip()
            key = term.lower()
            if len(key) < 2 or key in _STOP or key in seen:
                continue
            seen.add(key)
            out.append(term)
            if len(out) >= max_items:
                return out
    return out
