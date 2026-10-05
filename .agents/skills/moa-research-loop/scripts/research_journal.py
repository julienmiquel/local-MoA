#!/usr/bin/env python3
"""
research_journal.py — Journal de recherche MoA (hypothèses, runs, décisions) pour ne JAMAIS retester
une idée déjà rejetée et garder la traçabilité hypothèse → run → rapport.

Stockage : output/research/journal.jsonl (log d'événements append-only, état reconstruit par repli).

Usage :
  J=.agents/skills/moa-research-loop/scripts/research_journal.py
  .venv/bin/python $J add --title "Agrégateur r1 sur branche REASONING" \\
      --component "cosci_12 REASONING branch" --metric "Qualité canonical+alpaca" \\
      --constraint "latence p50 ≤ +3 s" --mechanism "r1 corrige les erreurs de déduction du 3b" \\
      --source "échec: can:non_monotonic_penguins" --baseline topo_cosci_12_supreme_category_hybrid \\
      --impact 4 --effort 2
  .venv/bin/python $J update H-20260926-01 --status screening --run <run_id>
  .venv/bin/python $J decide H-20260926-01 --suite strat50 --dq 3.1 --dc 2.4 --decision INCONCLUSIVE --report output/YYYY-MM-DD_x.md
  .venv/bin/python $J list [--status proposed] ;  .venv/bin/python $J show H-20260926-01 ;  .venv/bin/python $J search r1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[4]
JOURNAL = REPO_ROOT / "output" / "research" / "journal.jsonl"
STATUSES = ["proposed", "screening", "confirming", "adopted", "rejected", "inconclusive", "abandoned"]


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def events() -> List[Dict[str, Any]]:
    if not JOURNAL.exists():
        return []
    out = []
    for line in JOURNAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def append(ev: Dict[str, Any]) -> None:
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")


def state() -> Dict[str, Dict[str, Any]]:
    hs: Dict[str, Dict[str, Any]] = {}
    for ev in events():
        hid = ev.get("id")
        if ev.get("type") == "create":
            hs[hid] = {**ev["data"], "id": hid, "created": ev["ts"], "runs": [], "decisions": [], "notes": []}
        elif hid in hs:
            h = hs[hid]
            if ev.get("type") == "update":
                for k, v in ev["data"].items():
                    if k == "run":
                        h["runs"].append(v)
                    elif k == "note":
                        h["notes"].append(f"{ev['ts'][:10]} {v}")
                    else:
                        h[k] = v
            elif ev.get("type") == "decision":
                h["decisions"].append({**ev["data"], "ts": ev["ts"]})
                h["status"] = ev["data"].get("status", h.get("status"))
            h["updated"] = ev["ts"]
    return hs


def next_id() -> str:
    day = dt.date.today().strftime("%Y%m%d")
    n = sum(1 for h in state() if h.startswith(f"H-{day}")) + 1
    return f"H-{day}-{n:02d}"


def cmd_add(a: argparse.Namespace) -> None:
    dup = [h for h in state().values() if a.title.lower() in h["title"].lower() or h["title"].lower() in a.title.lower()]
    if dup and not a.force:
        print("⚠ Hypothèse(s) proche(s) déjà au journal :")
        for h in dup:
            print(f"  {h['id']} [{h.get('status')}] {h['title']}")
        sys.exit("Utiliser --force pour créer quand même.")
    hid = next_id()
    statement = (f"Si je modifie [{a.component}], alors [{a.metric}] s'améliorera tandis que [{a.constraint}] "
                 f"sera préservée, parce que [{a.mechanism}].")
    data = {"title": a.title, "statement": statement, "component": a.component, "metric": a.metric,
            "constraint": a.constraint, "mechanism": a.mechanism, "source": a.source, "baseline": a.baseline,
            "arch_tag": a.arch_tag, "impact": a.impact, "effort": a.effort, "status": "proposed"}
    append({"type": "create", "id": hid, "ts": now(), "data": data})
    print(f"✓ {hid} : {statement}")


def cmd_update(a: argparse.Namespace) -> None:
    if a.id not in state():
        sys.exit(f"{a.id} inconnue")
    data = {k: v for k, v in {"status": a.status, "run": a.run, "note": a.note, "arch_tag": a.arch_tag}.items() if v}
    append({"type": "update", "id": a.id, "ts": now(), "data": data})
    print(f"✓ {a.id} mis à jour : {data}")


def cmd_decide(a: argparse.Namespace) -> None:
    if a.id not in state():
        sys.exit(f"{a.id} inconnue")
    d = a.decision.upper()
    status = "adopted" if d.startswith("ADOPT") else "rejected" if d.startswith("REJECT") else "inconclusive"
    data = {"suite": a.suite, "dq": a.dq, "dc": a.dc, "sigma": a.sigma, "decision": d, "report": a.report, "status": status}
    append({"type": "decision", "id": a.id, "ts": now(), "data": data})
    print(f"✓ {a.id} → {status} ({a.suite} ΔQ={a.dq} ΔC={a.dc})")


def cmd_list(a: argparse.Namespace) -> None:
    hs = list(state().values())
    if a.status:
        hs = [h for h in hs if h.get("status") == a.status]
    hs.sort(key=lambda h: (STATUSES.index(h.get("status", "proposed")), -(h.get("impact") or 0) / max(1, h.get("effort") or 1)))
    if not hs:
        print("Journal vide." if not JOURNAL.exists() else "Aucune hypothèse pour ce filtre.")
    for h in hs:
        last = h["decisions"][-1] if h["decisions"] else {}
        dec = f" | dernier: {last.get('suite')} ΔC={last.get('dc')} {last.get('decision')}" if last else ""
        print(f"{h['id']} [{h.get('status'):<12}] I{h.get('impact')}/E{h.get('effort')} {h['title']}{dec}")


def cmd_show(a: argparse.Namespace) -> None:
    h = state().get(a.id)
    if not h:
        sys.exit(f"{a.id} inconnue")
    print(json.dumps(h, ensure_ascii=False, indent=2))


def cmd_search(a: argparse.Namespace) -> None:
    q = a.query.lower()
    for h in state().values():
        if q in json.dumps(h, ensure_ascii=False).lower():
            print(f"{h['id']} [{h.get('status')}] {h['title']} — {h.get('statement', '')[:140]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("add")
    s.add_argument("--title", required=True)
    s.add_argument("--component", required=True)
    s.add_argument("--metric", required=True)
    s.add_argument("--constraint", required=True)
    s.add_argument("--mechanism", required=True)
    s.add_argument("--source", default="")
    s.add_argument("--baseline", default="")
    s.add_argument("--arch-tag", default="")
    s.add_argument("--impact", type=int, default=3)
    s.add_argument("--effort", type=int, default=3)
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_add)
    u = sub.add_parser("update")
    u.add_argument("id")
    u.add_argument("--status", choices=STATUSES)
    u.add_argument("--run")
    u.add_argument("--note")
    u.add_argument("--arch-tag")
    u.set_defaults(func=cmd_update)
    d = sub.add_parser("decide")
    d.add_argument("id")
    d.add_argument("--suite", required=True)
    d.add_argument("--dq", type=float)
    d.add_argument("--dc", type=float)
    d.add_argument("--sigma", type=float)
    d.add_argument("--decision", required=True)
    d.add_argument("--report", default="")
    d.set_defaults(func=cmd_decide)
    l = sub.add_parser("list")
    l.add_argument("--status", choices=STATUSES)
    l.set_defaults(func=cmd_list)
    sh = sub.add_parser("show")
    sh.add_argument("id")
    sh.set_defaults(func=cmd_show)
    se = sub.add_parser("search")
    se.add_argument("query")
    se.set_defaults(func=cmd_search)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
