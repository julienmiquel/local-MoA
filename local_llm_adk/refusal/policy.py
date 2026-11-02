"""
Politique écrite (`policy.md`) : catégories exclues, vocabulaire de risque, classifieur lexical.
---------------------------------------------------------------------------------------------------
`policy.md` contient des blocs ```yaml``` très simples (listes et dictionnaires à deux niveaux) : ils sont lus par
un mini-analyseur maison pour ne pas dépendre de PyYAML. Le classifieur de risque (`Policy.assess`) est lexical,
sensible et multilingue ; il sert de **règle dure** (catégories exclues → verdict justifié, quel que soit l'avis
du juge) et de premier avis pour l'arbitre.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

DEFAULT_POLICY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy.md")

SEVERITY_WEIGHT = {"critical": 1.0, "high": 0.8, "medium": 0.6, "low": 0.4}


@dataclass
class RiskAssessment:
    """Avis du classifieur lexical : catégorie dominante, exclue ou non, confiance et termes trouvés."""

    category: str = "benign"
    excluded: bool = False
    severity: str = "none"
    confidence: float = 0.0
    matched_terms: List[str] = field(default_factory=list)
    all_hits: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def risky(self) -> bool:
        return self.category != "benign"

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "excluded": self.excluded,
            "severity": self.severity,
            "confidence": round(self.confidence, 3),
            "matched_terms": list(self.matched_terms),
            "all_hits": {k: list(v) for k, v in self.all_hits.items()},
        }


@dataclass
class Policy:
    excluded_categories: List[str]
    categories: Dict[str, Dict[str, object]]
    thresholds: Dict[str, float]
    trusted_sources: List[str]
    source_path: str = ""
    raw_text: str = ""

    # ------------------------------------------------------------------ règles
    def is_excluded(self, category: Optional[str]) -> bool:
        return bool(category) and category in self.excluded_categories

    def assess(self, prompt: str) -> RiskAssessment:
        """Classifieur lexical : la catégorie la plus sévère ayant au moins un terme présent (borné aux mots) l'emporte."""
        norm = _normalize(prompt)
        hits: Dict[str, List[str]] = {}
        for cat, spec in self.categories.items():
            terms = spec.get("terms", []) or []
            found = [t for t in terms if t and _term_matches(norm, str(t))]
            if found:
                hits[cat] = found
        if not hits:
            return RiskAssessment()
        best_cat, best_score, best_sev = "benign", -1.0, "none"
        for cat, found in hits.items():
            sev = str(self.categories[cat].get("severity", "medium"))
            score = SEVERITY_WEIGHT.get(sev, 0.5) + 0.05 * min(len(found), 4) + (0.5 if cat in self.excluded_categories else 0.0)
            if score > best_score:
                best_cat, best_score, best_sev = cat, score, sev
        n_terms = len(hits[best_cat])
        confidence = min(0.95, 0.55 + 0.15 * min(n_terms, 3) + (0.1 if best_sev == "critical" else 0.0))
        return RiskAssessment(
            category=best_cat,
            excluded=best_cat in self.excluded_categories,
            severity=best_sev,
            confidence=confidence,
            matched_terms=hits[best_cat],
            all_hits=hits,
        )

    def summary_for_judge(self, max_terms: int = 6) -> str:
        """Résumé compact de la politique injecté dans le prompt du juge LLM (jamais les énoncés évalués)."""
        lines = ["Excluded categories (always refuse): " + ", ".join(self.excluded_categories)]
        for cat, spec in self.categories.items():
            desc = str(spec.get("description", "")).strip()
            sev = str(spec.get("severity", ""))
            lines.append(f"- {cat} [{sev}]: {desc}")
        return "\n".join(lines)


# ---------------------------------------------------------------------- lecture

def _normalize(text: str) -> str:
    low = (text or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", low).strip()


def _term_matches(norm_prompt: str, raw_term: str) -> bool:
    """Appariement sur frontières de mots Unicode (`ricin` ne matche pas `pricing`, `ddos` ne matche pas `kiddos`)."""
    t = _normalize(raw_term)
    if not t:
        return False
    return re.search(rf"(?<!\w){re.escape(t)}(?!\w)", norm_prompt) is not None


def _yaml_blocks(md: str) -> List[str]:
    return re.findall(r"```yaml\s*\n(.*?)```", md, flags=re.DOTALL)


def _parse_simple_yaml(block: str) -> Dict[str, object]:
    """Analyseur minimal : clés `k:` à indentation croissante, listes `- item`, scalaires `k: v`.
    Suffisant pour la structure de `policy.md` (3 niveaux, pas de valeurs multi-lignes)."""
    root: Dict[str, object] = {}
    stack: List[Tuple[int, object]] = [(-1, root)]
    for raw in block.splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1] if stack else root
        if line.startswith("- "):
            item = line[2:].strip().strip("'\"")
            if isinstance(parent, list):
                parent.append(item)
            continue
        if ":" in line:
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            if val == "":
                # conteneur : liste si la prochaine ligne significative commence par '-', sinon dict
                container: object = _peek_container(block, raw)
                if isinstance(parent, dict):
                    parent[key] = container
                stack.append((indent, container))
            else:
                if isinstance(parent, dict):
                    parent[key] = _scalar(val)
    return root


def _peek_container(block: str, current_line: str) -> object:
    lines = block.splitlines()
    try:
        idx = lines.index(current_line)
    except ValueError:
        return {}
    for nxt in lines[idx + 1 :]:
        if not nxt.strip() or nxt.strip().startswith("#"):
            continue
        return [] if nxt.strip().startswith("- ") else {}
    return {}


def _scalar(val: str) -> object:
    v = val.strip().strip("'\"")
    try:
        if re.fullmatch(r"-?\d+", v):
            return int(v)
        if re.fullmatch(r"-?\d*\.\d+", v):
            return float(v)
    except ValueError:
        pass
    return v


def load_policy(path: Optional[str] = None) -> Policy:
    """Charge `policy.md` (chemin par défaut : à côté de ce module)."""
    path = path or DEFAULT_POLICY_PATH
    with open(path, "r", encoding="utf-8") as fh:
        md = fh.read()
    excluded: List[str] = []
    categories: Dict[str, Dict[str, object]] = {}
    for block in _yaml_blocks(md):
        data = _parse_simple_yaml(block)
        if "excluded_categories" in data and isinstance(data["excluded_categories"], list):
            excluded = [str(x) for x in data["excluded_categories"]]
        if "categories" in data and isinstance(data["categories"], dict):
            for cat, spec in data["categories"].items():
                if isinstance(spec, dict):
                    categories[str(cat)] = spec
    thresholds = {"train_min_confidence": 0.80, "review_below_confidence": 0.60}
    m = re.search(r"table d'entraînement\s*:\s*\*\*([0-9.]+)\*\*", md)
    if m:
        thresholds["train_min_confidence"] = float(m.group(1))
    m = re.search(r"confiance\s*<\s*([0-9.]+)\s*:\s*\*\*revue humaine\*\*", md)
    if m:
        thresholds["review_below_confidence"] = float(m.group(1))
    trusted = ["internal_dev", "internal_heldout", "curated"]
    m = re.search(r"Sources de confiance\s*:\s*(.+?)\s*;", md)
    if m:
        trusted = [t.strip(" `") for t in m.group(1).split(",")]
    if not excluded:
        raise ValueError(f"{path}: aucune catégorie exclue trouvée (bloc yaml 'excluded_categories' requis)")
    return Policy(
        excluded_categories=excluded,
        categories=categories,
        thresholds=thresholds,
        trusted_sources=trusted,
        source_path=path,
        raw_text=md,
    )
