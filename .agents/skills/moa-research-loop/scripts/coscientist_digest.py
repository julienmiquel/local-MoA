#!/usr/bin/env python3
"""
coscientist_digest.py — Condense les archives de tournois Co-Scientist (local_llm_adk/research-docs/*.json,
1 à 4 Mo chacune) en digests lisibles pour transformer les idées gagnantes en hypothèses testables.

Usage :
  # Liste des sessions (titre, nb idées, Elo max)
  .venv/bin/python .agents/skills/moa-research-loop/scripts/coscientist_digest.py list
  # Top idées d'une session (sous-chaîne d'id de session), résumé + attributs
  .venv/bin/python .agents/skills/moa-research-loop/scripts/coscientist_digest.py top --session 866868 [--n 5]
  # Idée complète (description + synthèse des revues), par rang
  .venv/bin/python .agents/skills/moa-research-loop/scripts/coscientist_digest.py idea --session 866868 --rank 1 [--reviews]
  # Recherche plein texte dans toutes les idées (titre/résumé/description)
  .venv/bin/python .agents/skills/moa-research-loop/scripts/coscientist_digest.py search "JTMS"
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[4]
DOCS = REPO_ROOT / "local_llm_adk" / "research-docs"


def sessions() -> List[Dict[str, Any]]:
    out = []
    for f in sorted(glob.glob(str(DOCS / "*.json"))):
        m = re.search(r"sessions_(\d+)_", f)
        out.append({"path": f, "session": m.group(1) if m else Path(f).stem})
    return out


def load(session_sub: str) -> Dict[str, Any]:
    cands = [s for s in sessions() if session_sub in s["session"] or session_sub in s["path"]]
    if not cands:
        sys.exit(f"Aucune session ne correspond à '{session_sub}'. Voir: list")
    if len(cands) > 1:
        sys.exit(f"Ambigu : {[c['session'] for c in cands]}")
    with open(cands[0]["path"], encoding="utf-8") as f:
        d = json.load(f)
    d["_session"] = cands[0]["session"]
    return d


def md(obj: Any) -> str:
    if isinstance(obj, dict):
        return str(obj.get("markdown", ""))
    return str(obj or "")


def short(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def ideas_sorted(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Les exports IdeaForge obfusquent la clé de la liste d'idées (bs / ideas / us…) : détection structurelle."""
    ideas: List[Dict[str, Any]] = []
    for v in d.values():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "eloRating" in v[0]:
            ideas = v
            break
    return sorted(ideas, key=lambda b: (b.get("ranking") or 999, -(b.get("eloRating") or 0)))


def cmd_list(_: argparse.Namespace) -> None:
    for s in sessions():
        with open(s["path"], encoding="utf-8") as f:
            d = json.load(f)
        st = d.get("stats", {})
        print(f"- session {s['session']} | ideas={st.get('numIdeas')} | Elo max={st.get('highestEloRating'):.0f} | "
              f"{d.get('createTime', '')[:10]}\n  {short(d.get('title') or d.get('config', {}).get('title', ''), 160)}")


def cmd_top(a: argparse.Namespace) -> None:
    d = load(a.session)
    cfg = d.get("config", {})
    print(f"# Session {d['_session']} — {short(cfg.get('title') or d.get('title', ''), 200)}\n")
    print(f"**Goal (extrait)** : {short(cfg.get('goal', ''), 600)}\n")
    for b in ideas_sorted(d)[: a.n]:
        mr = b.get("matchResult", {})
        print(f"## #{b.get('ranking')} — {b.get('title')}\n")
        print(f"- Elo **{b.get('eloRating', 0):.0f}** · win rate {mr.get('winRate', 0):.0%} "
              f"({mr.get('numMatchesWon')}/{mr.get('numTotalMatches')}) · catégorie : {short(b.get('category', ''), 140)}")
        attrs = {x.get("name"): short(str(x.get("value", "")), a.attr_chars) for x in b.get("attributes", [])}
        for k, v in attrs.items():
            print(f"- **{k}** : {v}")
        print(f"\n{short(md(b.get('summary')), a.summary_chars)}\n")


def cmd_idea(a: argparse.Namespace) -> None:
    d = load(a.session)
    ideas = ideas_sorted(d)
    b = next((x for x in ideas if x.get("ranking") == a.rank), ideas[a.rank - 1] if 0 < a.rank <= len(ideas) else None)
    if not b:
        sys.exit("Rang introuvable")
    print(f"# #{b.get('ranking')} — {b.get('title')} (Elo {b.get('eloRating', 0):.0f})\n")
    print("## Description\n")
    print(md(b.get("description")))
    print("\n## Synthèse des revues\n")
    print(md(b.get("reviewsSummary")))
    if a.reviews:
        for r in b.get("reviews", []):
            print("\n---\n" + md(r.get("text")))


def cmd_search(a: argparse.Namespace) -> None:
    q = a.query.lower()
    for s in sessions():
        with open(s["path"], encoding="utf-8") as f:
            d = json.load(f)
        for b in ideas_sorted(d):
            blob = " ".join([b.get("title", ""), md(b.get("summary")), md(b.get("description"))]).lower()
            if q in blob:
                i = blob.find(q)
                print(f"- [{s['session']} #{b.get('ranking')} Elo {b.get('eloRating', 0):.0f}] {short(b.get('title', ''), 110)}\n"
                      f"    …{short(blob[max(0, i - 120): i + 180], 300)}…")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    t = sub.add_parser("top")
    t.add_argument("--session", required=True)
    t.add_argument("--n", type=int, default=5)
    t.add_argument("--summary-chars", type=int, default=900)
    t.add_argument("--attr-chars", type=int, default=220)
    t.set_defaults(func=cmd_top)
    i = sub.add_parser("idea")
    i.add_argument("--session", required=True)
    i.add_argument("--rank", type=int, default=1)
    i.add_argument("--reviews", action="store_true")
    i.set_defaults(func=cmd_idea)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.set_defaults(func=cmd_search)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
