"""Utilitaires texte génériques pour SkillForge (extraction JSON, blocs de code, troncatures).

Aucune connaissance d'une tâche : uniquement du traitement de texte produit par les modèles.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional

_FENCE_RE = re.compile(r"(`{3,}|~{3,})[ \t]*([A-Za-z0-9_+\-#.]*)[^\n]*\n(.*?)\n\1", re.DOTALL)


def sha8(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:8]


def slug(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (s[:max_len].strip("-") or "item")


def truncate_middle(text: str, max_chars: int) -> str:
    text = text or ""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    half = max(1, (max_chars - 40) // 2)
    return text[:half] + f"\n[… {len(text) - 2 * half} caractères omis …]\n" + text[-half:]


def truncate_head(text: str, max_chars: int) -> str:
    text = text or ""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n[… {len(text) - max_chars} caractères omis …]"


def fenced_blocks(text: str) -> List[Dict[str, str]]:
    """Blocs de code fermés (langage, contenu), dans l'ordre d'apparition."""
    return [{"lang": (m.group(2) or "").lower(), "code": m.group(3)} for m in _FENCE_RE.finditer(text or "")]


def unclosed_fence_body(text: str) -> Optional[str]:
    """Contenu d'un bloc ouvert mais jamais fermé (sortie tronquée), sinon None."""
    s = text or ""
    if s.count("```") % 2 == 0:
        return None
    idx = s.rfind("```")
    nl = s.find("\n", idx)
    return s[nl + 1:] if nl >= 0 else ""


def largest_block(text: str) -> Optional[str]:
    blocks = fenced_blocks(text)
    if blocks:
        return max(blocks, key=lambda b: len(b["code"]))["code"]
    return unclosed_fence_body(text)


def _strip_json_comments(s: str) -> str:
    return re.sub(r"(?m)^\s*//[^\n]*$", "", s)


def _candidates(text: str) -> List[str]:
    out: List[str] = []
    for b in fenced_blocks(text):
        if b["lang"] in ("json", "") and b["code"].strip()[:1] in "{[":
            out.append(b["code"])
    s = text or ""
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = s.find(open_c), s.rfind(close_c)
        if 0 <= i < j:
            out.append(s[i:j + 1])
    return out


def extract_json(text: str) -> Optional[Any]:
    """Premier objet/tableau JSON décodable dans une sortie de modèle (blocs ```json, puis accolades extrêmes).

    Réparations génériques seulement : virgules finales, commentaires `//` en début de ligne, guillemets typographiques.
    """
    for cand in _candidates(text):
        for variant in (cand, _strip_json_comments(cand)):
            v2 = re.sub(r",\s*([}\]])", r"\1", variant)
            v3 = v2.replace("\u201c", '"').replace("\u201d", '"')
            for v in (variant, v2, v3):
                try:
                    return json.loads(v)
                except (json.JSONDecodeError, ValueError):
                    continue
        dec = json.JSONDecoder()
        for k in range(len(cand)):
            if cand[k] in "{[":
                try:
                    obj, _ = dec.raw_decode(cand[k:])
                    return obj
                except (json.JSONDecodeError, ValueError):
                    continue
    return None


def compact_json(data: Any, max_chars: int = 4000) -> str:
    s = json.dumps(data, ensure_ascii=False, default=str)
    return truncate_middle(s, max_chars)
