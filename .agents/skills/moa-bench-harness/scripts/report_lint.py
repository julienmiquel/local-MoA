#!/usr/bin/env python3
"""
report_lint.py — Repère les superlatifs et formulations promotionnelles dans un rapport Markdown
(revue critique du 2026-10-24, §3.8 et §5.8 : « pas de superlatifs »).

Avertissement seulement (code retour 0) ; `--strict` → code 1 dès qu'une formulation est trouvée.
Ignorés : blocs de code ```…```, code en ligne `…`, cibles de liens et URL, commentaires HTML, zones
`<!-- report-lint: off -->` … `<!-- report-lint: on -->` (citations verbatim, critiques du juge), et les tournures
niées (« n'est pas prouvé », « non garanti », « not proven »).

Usage :
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/report_lint.py output/<rapport>.md [...] [--strict] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

# (étiquette, motif) — FR puis EN ; mots entiers, insensible à la casse
HYPE_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("drastique", r"\bdrastique(?:s|ment)?\b|\bdrastic(?:ally)?\b"),
    ("spectaculaire", r"\bspectaculaire(?:s|ment)?\b|\bspectacular(?:ly)?\b"),
    ("révolutionnaire", r"\brévolutionnaire(?:s)?\b|\brevolutionar(?:y|ies)\b"),
    ("suprême", r"\bsuprêmes?\b|\bsupreme\b"),
    ("écrasant", r"\bécrasant(?:e|es|s)?\b|\bcrushing\b"),
    ("parfait", r"\bparfait(?:e|es|s)?\b|\bparfaitement\b|\bperfect(?:ly)?\b|\bflawless(?:ly)?\b"),
    ("prouvé", r"\bprouv(?:é|ée|és|ées)\b|\bproven\b"),
    ("garantit", r"\bgaranti(?:t|ssent|e|es|s)?\b|\bguarantee(?:s|d)?\b"),
    ("incontestable", r"\bincontestabl(?:e|es|ement|y)\b|\bindiscutable(?:s|ment)?\b|\bindisputabl(?:e|y)\b"
                      r"|\bundeniabl(?:e|y)\b"),
    ("définitivement", r"\bdéfinitivement\b|\bdefinitively\b|\bdefinitely\b"),
    ("record", r"\brecords?\b|\brecord-breaking\b"),
    ("sans précédent", r"\bsans précédent\b|\bunprecedented\b|\bgroundbreaking\b|\bgame[- ]chang(?:er|ing)\b"),
    ("Tier S", r"\btier[- ]s\b|\bs[- ]tier\b"),
    ("emoji de palmarès", r"🏆|🥇|👑"),
)
_COMPILED = tuple((label, re.compile(pat, re.IGNORECASE)) for label, pat in HYPE_PATTERNS)
# Étiquettes neutralisées par une négation proche (« n'est pas prouvé », « non garanti », « not perfect »)
NEGATABLE = {"parfait", "prouvé", "garantit", "incontestable", "définitivement"}
_NEGATION = re.compile(r"\b(?:pas|non|ni|jamais|aucun|aucune|sans|not|no|never|without|nor)\b|\bn['’]", re.IGNORECASE)
_LINT_OFF = re.compile(r"<!--\s*report-lint:\s*off\s*-->", re.IGNORECASE)
_LINT_ON = re.compile(r"<!--\s*report-lint:\s*on\s*-->", re.IGNORECASE)


def _clean(line: str) -> str:
    line = re.sub(r"<!--.*?-->", " ", line)
    line = re.sub(r"`[^`]*`", " ", line)
    line = re.sub(r"\]\([^)]*\)", "]", line)
    line = re.sub(r"https?://\S+", " ", line)
    # mention entre guillemets (« Tier S », "record") : citée, pas employée
    return re.sub(r"«[^»]*»|“[^”]*”|\"[^\"]*\"", " ", line)


def lint_text(text: str) -> List[Dict[str, Any]]:
    """Liste de constats {'line', 'label', 'match', 'context'} (numéros de ligne à partir de 1)."""
    hits: List[Dict[str, Any]] = []
    in_code = False
    fence = ""
    off = False
    in_comment = False
    for no, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if in_code:
            if stripped.startswith(fence):
                in_code = False
            continue
        if stripped.startswith(("```", "~~~")):
            in_code, fence = True, stripped[:3]
            continue
        if _LINT_OFF.search(raw):
            off = True
            continue
        if _LINT_ON.search(raw):
            off = False
            continue
        if off:
            continue
        if in_comment:
            if "-->" in raw:
                in_comment = False
            continue
        if "<!--" in raw and "-->" not in raw.split("<!--", 1)[1]:
            in_comment = True
            raw = raw.split("<!--", 1)[0]
        line = _clean(raw)
        for label, rx in _COMPILED:
            for m in rx.finditer(line):
                if label in NEGATABLE and _NEGATION.search(line[max(0, m.start() - 30):m.start()]):
                    continue
                hits.append({"line": no, "label": label, "match": m.group(0), "context": raw.strip()[:160]})
    return hits


def lint_file(path: Path) -> List[Dict[str, Any]]:
    return lint_text(Path(path).read_text(encoding="utf-8", errors="replace"))


def format_hits(hits: Sequence[Dict[str, Any]], path: str = "") -> List[str]:
    prefix = f"{path}:" if path else "l."
    return [f"{prefix}{h['line']}: [{h['label']}] « {h['match']} » — {h['context']}" for h in hits]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="fichiers Markdown à contrôler")
    ap.add_argument("--strict", action="store_true", help="code retour 1 si au moins une formulation est trouvée")
    ap.add_argument("--json", action="store_true", help="sortie JSON")
    a = ap.parse_args()
    total = 0
    report: Dict[str, List[Dict[str, Any]]] = {}
    for f in a.files:
        hits = lint_file(Path(f))
        report[f] = hits
        total += len(hits)
        if not a.json:
            for line in format_hits(hits, f):
                print(line)
    if a.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"report_lint : {total} formulation(s) à revoir dans {len(a.files)} fichier(s)"
              + (" (avertissement)" if not a.strict else ""))
    return 1 if (a.strict and total) else 0


if __name__ == "__main__":
    sys.exit(main())
