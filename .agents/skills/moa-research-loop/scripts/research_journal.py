#!/usr/bin/env python3
"""
research_journal.py — Journal de recherche MoA (hypothèses, runs, décisions) pour ne JAMAIS retester
une idée déjà rejetée et garder la traçabilité hypothèse → run → rapport.

Stockage : output/research/journal.jsonl (log d'événements append-only {type, id, ts, data}, état reconstruit par repli).
Benchmarks / panoramas (pas des interventions) : output/research/benchmarks.jsonl (`add --kind benchmark`).
Autre fichier (tests) : `--journal PATH` ou `MOA_RESEARCH_JOURNAL` (benchmarks.jsonl à côté, ou `MOA_RESEARCH_BENCHMARKS`).

Discipline (revue critique du 2026-10-24 §3.4 / §5.5) :
  * `decide` exige `--from-compare <decision.json>` (JSON écrit par compare_runs.py) OU `--manual-reason "…"`
    (enregistré manual=true). Seules les décisions de compare_runs font foi ; `compare_runs.py --decide H-…` écrit
    directement la décision avec ses champs calculés.
  * ADOPT n'est accepté que si sigma_source == "measured" (σ A/A mesuré par compare_runs) ou avec une raison manuelle.
  * `requalify` ajoute un enregistrement {type: "requalification"} ; `list` / `show` utilisent la dernière décision ou
    requalification. Les enregistrements hérités hors schéma (ex. event/verdict au lieu de type/data) sont tolérés et
    signalés (⚠ hors schéma).

Usage :
  J=.agents/skills/moa-research-loop/scripts/research_journal.py
  .venv/bin/python $J add --title "Agrégateur r1 sur branche REASONING" \\
      --component "cosci_12 REASONING branch" --metric "Qualité canonical+alpaca" \\
      --constraint "latence p50 ≤ +3 s" --mechanism "r1 corrige les erreurs de déduction du 3b" \\
      --source "échec: can:non_monotonic_penguins" --baseline topo_cosci_12_supreme_category_hybrid \\
      --impact 4 --effort 2
  .venv/bin/python $J add --kind benchmark --title "Panorama dev42" --report output/YYYY-MM-DD_HHMM_x.md
  .venv/bin/python $J update H-20260926-01 --status screening --run <run_id>
  .venv/bin/python $J decide H-20260926-01 --from-compare output/YYYY-MM-DD_HHMM_x.json [--candidate RUN]
  .venv/bin/python $J decide H-20260926-01 --manual-reason "…" --suite strat50 --dq 3.1 --dc 2.4 --decision INCONCLUSIVE
  .venv/bin/python $J requalify H-20261022-01 --status rejected --reason "…" --evidence output/…md
  .venv/bin/python $J list [--status proposed] [--all] ;  $J list-benchmarks ;  $J stats
  .venv/bin/python $J show H-20260926-01 ;  .venv/bin/python $J search r1
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[4]
JOURNAL = REPO_ROOT / "output" / "research" / "journal.jsonl"
STATUSES = ["proposed", "screening", "confirming", "adopted", "rejected", "inconclusive", "abandoned"]
REQUALIFY_STATUSES = ["adopted", "rejected", "inconclusive", "benchmark", "contaminated", "dev_only", "abandoned"]
ALL_STATUSES = STATUSES + [s for s in REQUALIFY_STATUSES if s not in STATUSES]
SIGMA_SOURCES = ("measured", "imposed", "unmeasured")
_JOURNAL_OVERRIDE: Optional[Path] = None   # --journal


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def journal_path(path: Optional[Path] = None) -> Path:
    if path:
        return Path(path)
    if _JOURNAL_OVERRIDE:
        return _JOURNAL_OVERRIDE
    env = os.environ.get("MOA_RESEARCH_JOURNAL", "").strip()
    return Path(env) if env else JOURNAL


def benchmarks_path(path: Optional[Path] = None) -> Path:
    env = os.environ.get("MOA_RESEARCH_BENCHMARKS", "").strip()
    if env and path is None:
        return Path(env)
    return journal_path(path).with_name("benchmarks.jsonl")


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def status_from_decision(decision: str) -> str:
    d = (decision or "").strip().upper()
    return "adopted" if d.startswith("ADOPT") else "rejected" if d.startswith("REJECT") else "inconclusive"


def _normalize(raw: Dict[str, Any], line_no: int) -> Dict[str, Any]:
    """Événement au schéma {type, id, ts, data} ; les enregistrements hérités hors schéma sont convertis et marqués."""
    if isinstance(raw.get("type"), str) and isinstance(raw.get("data"), dict):
        return {**raw, "_line": line_no}
    typ = raw.get("type") or raw.get("event") or "unknown"
    data = {k: v for k, v in raw.items() if k not in ("type", "event", "id", "ts", "data")}
    if isinstance(raw.get("data"), dict):
        data.update(raw["data"])
    if "decision" not in data and "verdict" in data:
        data["decision"] = data["verdict"]
    if typ == "decision" and "status" not in data and data.get("decision"):
        data["status"] = status_from_decision(str(data["decision"]))
    return {"type": typ, "id": raw.get("id"), "ts": str(raw.get("ts") or ""), "data": data, "_line": line_no,
            "_offschema": True, "_raw_keys": sorted(raw)}


def _read_events(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(raw, dict):
                out.append(_normalize(raw, i))
    return out


def events(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    return _read_events(journal_path(path))


def append(ev: Dict[str, Any], path: Optional[Path] = None) -> None:
    p = journal_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")


def state(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    hs: Dict[str, Dict[str, Any]] = {}
    for ev in events(path):
        hid = ev.get("id")
        typ = ev.get("type")
        if typ == "create":
            hs[hid] = {**ev["data"], "id": hid, "created": ev["ts"], "runs": [], "decisions": [],
                       "requalifications": [], "notes": [], "offschema_lines": []}
            if ev.get("_offschema"):
                hs[hid]["offschema_lines"].append(ev["_line"])
        elif hid in hs:
            h = hs[hid]
            if ev.get("_offschema"):
                h["offschema_lines"].append(ev["_line"])
            if typ == "update":
                for k, v in ev["data"].items():
                    if k == "run":
                        h["runs"].append(v)
                    elif k == "note":
                        h["notes"].append(f"{ev['ts'][:10]} {v}")
                    else:
                        h[k] = v
            elif typ == "decision":
                dec = {**ev["data"], "ts": ev["ts"]}
                if ev.get("_offschema"):
                    dec.update({"offschema": True, "line": ev["_line"]})
                h["decisions"].append(dec)
                h["status"] = ev["data"].get("status", h.get("status"))
                h["last"] = {"kind": "decision", **dec}
            elif typ == "requalification":
                req = {**ev["data"], "ts": ev["ts"]}
                h["requalifications"].append(req)
                h["status"] = ev["data"].get("status", h.get("status"))
                h["last"] = {"kind": "requalification", **req}
            h["updated"] = ev["ts"]
    return hs


def hypothesis_exists(hid: str, path: Optional[Path] = None) -> bool:
    return bool(hid) and hid in state(path)


def next_id(path: Optional[Path] = None) -> str:
    day = dt.date.today().strftime("%Y%m%d")
    n = sum(1 for h in state(path) if h.startswith(f"H-{day}")) + 1
    return f"H-{day}-{n:02d}"


def benchmarks(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    return [ev for ev in _read_events(benchmarks_path(path)) if ev.get("type") == "benchmark"]


def next_benchmark_id(path: Optional[Path] = None) -> str:
    day = dt.date.today().strftime("%Y%m%d")
    n = sum(1 for b in benchmarks(path) if str(b.get("id", "")).startswith(f"B-{day}")) + 1
    return f"B-{day}-{n:02d}"


# --------------------------------------------------------------------------------------
# Décisions (règle : seules les décisions écrites par compare_runs font foi)
# --------------------------------------------------------------------------------------
def validate_decision(data: Mapping[str, Any]) -> None:
    """Lève ValueError si la décision viole la règle du dépôt (ADOPT sans σ mesuré ni raison manuelle)."""
    status = data.get("status") or status_from_decision(str(data.get("decision", "")))
    if data.get("sigma_source") not in (None,) + SIGMA_SOURCES:
        raise ValueError(f"sigma_source invalide : {data.get('sigma_source')!r} (attendu : {', '.join(SIGMA_SOURCES)})")
    if status != "adopted":
        return
    if data.get("manual"):
        if not str(data.get("manual_reason") or "").strip():
            raise ValueError("ADOPT manuel sans raison : --manual-reason obligatoire")
        return
    if data.get("sigma_source") != "measured":
        raise ValueError(f"ADOPT refusé : σ {data.get('sigma_source') or 'non renseigné'} — seul un σ MESURÉ par A/A "
                         "(compare_runs --noise) autorise ADOPT ; sinon --manual-reason \"…\" (tracé manual=true)")


def append_decision(hid: str, data: Mapping[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    if not hypothesis_exists(hid, path):
        raise KeyError(f"{hid} inconnue du journal {journal_path(path)}")
    d = dict(data)
    d["status"] = d.get("status") or status_from_decision(str(d.get("decision", "")))
    validate_decision(d)
    ev = {"type": "decision", "id": hid, "ts": now(), "data": d}
    append(ev, path)
    return ev


def decision_record_from_compare(doc: Mapping[str, Any], cand: Mapping[str, Any],
                                 source_path: Optional[Path] = None) -> Dict[str, Any]:
    """Champs calculés d'une décision compare_runs (même format pour --from-compare et compare_runs --decide)."""
    sig = doc.get("sigma") or {}
    cont = doc.get("contamination") or {}
    base = doc.get("baseline") or {}
    rec: Dict[str, Any] = {
        "source": "compare_runs", "manual": False,
        "from_compare": _rel(source_path) if source_path else doc.get("json_path"),
        "compare_sha256": hashlib.sha256(Path(source_path).read_bytes()).hexdigest() if source_path else None,
        "suite": doc.get("suite"), "n": cand.get("n"),
        "candidate_run": cand.get("run_id"), "candidate_target": cand.get("target"),
        "baseline_run": base.get("run_id"), "baseline_target": base.get("target"),
        "noise_runs": list(doc.get("noise_runs") or []),
        "dq": cand.get("dq"), "ci_q": cand.get("ci_q"), "dc": cand.get("dc"), "ci_c": cand.get("ci_c"),
        "dl": cand.get("dl"), "p": cand.get("p"), "p_holm": cand.get("p_holm"),
        "holm_significant": cand.get("holm_significant"), "n_candidates": len(doc.get("candidates") or []),
        "decision": cand.get("decision"), "status": status_from_decision(str(cand.get("decision", ""))),
        "sigma": cand.get("sigma"), "sigma_source": cand.get("sigma_source") or sig.get("source"),
        "sigma_transposed": bool(sig.get("transposed")),
        "judge_signature": doc.get("judge_signature"),
        "judge_mismatch_allowed": bool(doc.get("allow_judge_mismatch")),
        "contaminated": bool(cont.get("contaminated")), "contamination_reason": cont.get("reason"),
        "objective": doc.get("objective"), "valid_only": bool(doc.get("valid_only")),
        "unverified_provenance_runs": [r.get("run_id") for r in (doc.get("runs") or [])
                                       if not (r.get("provenance") or {}).get("verified")],
        "not_proven": list(cand.get("not_proven") or []) + list(doc.get("not_proven_global") or []),
        "report": doc.get("report_path"),
    }
    return rec


def decision_from_compare(path: Path, candidate: Optional[str] = None) -> Dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    cands = doc.get("candidates") or []
    if not cands:
        raise ValueError(f"aucun candidat dans {path} (rapport de bruit seul ?)")
    if candidate:
        pick = [c for c in cands if candidate in (c.get("run_id"), c.get("target"))]
        if not pick:
            raise ValueError(f"candidat {candidate} absent de {path} (disponibles : {[c.get('run_id') for c in cands]})")
        cand = pick[0]
    elif len(cands) == 1:
        cand = cands[0]
    else:
        raise ValueError(f"{len(cands)} candidats dans {path} : préciser --candidate RUN")
    return decision_record_from_compare(doc, cand, source_path=Path(path))


# --------------------------------------------------------------------------------------
# Commandes
# --------------------------------------------------------------------------------------
def cmd_add(a: argparse.Namespace) -> None:
    if a.kind == "benchmark":
        bid = next_benchmark_id()
        data = {"title": a.title, "summary": a.summary, "suite": a.suite, "report": a.report,
                "results_json": a.results_json, "runs": a.run or [], "source": a.source, "baseline": a.baseline}
        p = benchmarks_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "benchmark", "id": bid, "ts": now(), "data": data}, ensure_ascii=False) + "\n")
        print(f"✓ {bid} (benchmark, hors journal des hypothèses) → {_rel(p)} : {a.title}")
        return
    missing = [f"--{k}" for k in ("component", "metric", "constraint", "mechanism") if not getattr(a, k)]
    if missing:
        sys.exit(f"Hypothèse : {', '.join(missing)} obligatoire(s) (ou --kind benchmark pour un panorama / benchmark).")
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
    if a.from_compare:
        try:
            data = decision_from_compare(Path(a.from_compare), candidate=a.candidate)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            sys.exit(f"✗ --from-compare : {e}")
        if a.decision and status_from_decision(a.decision) != data["status"]:
            sys.exit(f"✗ --decision {a.decision} contredit la décision calculée par compare_runs ({data['decision']}).")
        if a.suite and a.suite != data.get("suite"):
            sys.exit(f"✗ --suite {a.suite} ≠ suite de la comparaison ({data.get('suite')}).")
        if a.report and not data.get("report"):
            data["report"] = a.report
    else:
        if not a.suite or not a.decision:
            sys.exit("✗ --manual-reason exige aussi --suite et --decision.")
        sigma_source = a.sigma_source or ("imposed" if a.sigma is not None else "unmeasured")
        data = {"suite": a.suite, "dq": a.dq, "dc": a.dc, "sigma": a.sigma, "sigma_source": sigma_source,
                "decision": a.decision.upper(), "report": a.report, "source": "manual", "manual": True,
                "manual_reason": a.manual_reason}
    try:
        ev = append_decision(a.id, data)
    except (KeyError, ValueError) as e:
        sys.exit(f"✗ {e}")
    d = ev["data"]
    print(f"✓ {a.id} → {d['status']} ({d.get('suite')} ΔQ={d.get('dq')} ΔC={d.get('dc')} σ={d.get('sigma')} "
          f"[{d.get('sigma_source')}]{' MANUEL' if d.get('manual') else ''})")


def cmd_requalify(a: argparse.Namespace) -> None:
    hs = state()
    if a.id not in hs:
        sys.exit(f"{a.id} inconnue")
    if not a.reason.strip():
        sys.exit("✗ --reason obligatoire")
    evidence = None
    if a.evidence:
        p = Path(a.evidence)
        p_abs = p if p.is_absolute() else REPO_ROOT / p
        if not p_abs.exists():
            sys.exit(f"✗ --evidence introuvable : {a.evidence}")
        evidence = _rel(p_abs)
    if a.status == "adopted" and not evidence:
        sys.exit("✗ requalifier en « adopted » exige --evidence (décision compare_runs, rapport).")
    data = {"status": a.status, "reason": a.reason, "evidence": evidence, "previous_status": hs[a.id].get("status"),
            "manual": True}
    append({"type": "requalification", "id": a.id, "ts": now(), "data": data})
    print(f"✓ {a.id} requalifiée : {hs[a.id].get('status')} → {a.status}")


def _status_rank(s: Optional[str]) -> int:
    return ALL_STATUSES.index(s) if s in ALL_STATUSES else len(ALL_STATUSES)


def _last_str(h: Dict[str, Any]) -> str:
    last = h.get("last")
    if not last:
        return ""
    if last.get("kind") == "requalification":
        return f" | requalifiée {last.get('ts', '')[:10]} : {str(last.get('reason', ''))[:80]}"
    src = " MANUEL" if last.get("manual") else (" compare_runs" if last.get("source") == "compare_runs" else "")
    sig = f" σ={last.get('sigma')}[{last.get('sigma_source') or '?'}]" if "sigma" in last else ""
    return f" | dernier: {last.get('suite')} ΔC={last.get('dc')}{sig} {last.get('decision')}{src}"


def cmd_list(a: argparse.Namespace) -> None:
    hs = list(state().values())
    if a.status:
        hs = [h for h in hs if h.get("status") == a.status]
    elif not a.all:
        hs = [h for h in hs if h.get("status") != "benchmark"]
    hs.sort(key=lambda h: (_status_rank(h.get("status", "proposed")), -(h.get("impact") or 0) / max(1, h.get("effort") or 1)))
    if not hs:
        print("Journal vide." if not journal_path().exists() else "Aucune hypothèse pour ce filtre.")
    for h in hs:
        flag = f" ⚠ hors schéma (l. {', '.join(map(str, h['offschema_lines']))})" if h.get("offschema_lines") else ""
        print(f"{h['id']} [{str(h.get('status')):<12}] I{h.get('impact')}/E{h.get('effort')} {h['title']}{_last_str(h)}{flag}")


def cmd_list_benchmarks(_: argparse.Namespace) -> None:
    rows = [(b["id"], b["ts"], b["data"].get("title"), b["data"].get("report") or "", "benchmarks.jsonl")
            for b in benchmarks()]
    rows += [(h["id"], h.get("updated", ""), h.get("title"), (h.get("last") or {}).get("evidence") or "",
              "journal (requalifiée)") for h in state().values() if h.get("status") == "benchmark"]
    if not rows:
        print("Aucun benchmark enregistré.")
    for bid, ts, title, report, src in rows:
        print(f"{bid} {str(ts)[:16]} [{src}] {title}{' → ' + report if report else ''}")


def cmd_show(a: argparse.Namespace) -> None:
    if a.id.startswith("B-"):
        b = [x for x in benchmarks() if x.get("id") == a.id]
        if not b:
            sys.exit(f"{a.id} inconnu")
        print(json.dumps({k: v for k, v in b[-1].items() if not k.startswith("_")}, ensure_ascii=False, indent=2))
        return
    h = state().get(a.id)
    if not h:
        sys.exit(f"{a.id} inconnue")
    print(json.dumps({**h, "effective_status": h.get("status")}, ensure_ascii=False, indent=2))


def cmd_search(a: argparse.Namespace) -> None:
    q = a.query.lower()
    for h in state().values():
        if q in json.dumps(h, ensure_ascii=False).lower():
            print(f"{h['id']} [{h.get('status')}] {h['title']} — {h.get('statement', '')[:140]}")


def compute_stats(path: Optional[Path] = None) -> Dict[str, Any]:
    hs = list(state(path).values())
    hyps = [h for h in hs if h.get("status") != "benchmark"]
    counts = Counter(str(h.get("status")) for h in hyps)
    decisions = [d for h in hyps for d in h["decisions"]]
    from_compare = sum(1 for d in decisions if d.get("source") == "compare_runs")
    manual = sum(1 for d in decisions if d.get("manual"))
    adopt_unmeasured = sum(1 for d in decisions if status_from_decision(str(d.get("decision", ""))) == "adopted"
                           and not d.get("manual") and d.get("sigma_source") != "measured")
    evs = events(path)
    known = {h["id"] for h in hs}
    return {
        "hypotheses": len(hyps), "adopted": counts.get("adopted", 0), "rejected": counts.get("rejected", 0),
        "inconclusive": counts.get("inconclusive", 0),
        "other_statuses": {k: v for k, v in counts.items() if k not in ("adopted", "rejected", "inconclusive")},
        "decisions": len(decisions), "decisions_compare_runs": from_compare, "decisions_manual": manual,
        "decisions_legacy": len(decisions) - from_compare - manual,
        "adopt_without_measured_sigma": adopt_unmeasured,
        "requalified": sum(1 for h in hyps if h.get("requalifications")),
        "offschema_records": sum(1 for ev in evs if ev.get("_offschema")),
        "orphan_events": sum(1 for ev in evs if ev.get("type") != "create" and ev.get("id") not in known),
        "benchmarks": len(benchmarks(path)) + sum(1 for h in hs if h.get("status") == "benchmark"),
    }


def cmd_stats(a: argparse.Namespace) -> None:
    st = compute_stats()
    if a.json:
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return
    print(f"Hypothèses : {st['hypotheses']} — adopted {st['adopted']} · rejected {st['rejected']} · "
          f"inconclusive {st['inconclusive']}" + (f" · autres {st['other_statuses']}" if st["other_statuses"] else ""))
    print(f"Décisions : {st['decisions']} (compare_runs {st['decisions_compare_runs']} · manuelles "
          f"{st['decisions_manual']} · héritées {st['decisions_legacy']}) ; ADOPT sans σ mesuré ni raison manuelle : "
          f"{st['adopt_without_measured_sigma']}")
    print(f"Requalifiées : {st['requalified']} · benchmarks : {st['benchmarks']} · enregistrements hors schéma : "
          f"{st['offschema_records']} · événements orphelins : {st['orphan_events']}")


def main() -> None:
    global _JOURNAL_OVERRIDE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--journal", default=None, help="fichier journal (défaut : output/research/journal.jsonl ou "
                                                    "$MOA_RESEARCH_JOURNAL)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("add")
    s.add_argument("--kind", choices=["hypothesis", "benchmark"], default="hypothesis",
                   help="benchmark / panorama → output/research/benchmarks.jsonl (hors journal des hypothèses)")
    s.add_argument("--title", required=True)
    s.add_argument("--component")
    s.add_argument("--metric")
    s.add_argument("--constraint")
    s.add_argument("--mechanism")
    s.add_argument("--source", default="")
    s.add_argument("--baseline", default="")
    s.add_argument("--arch-tag", default="")
    s.add_argument("--impact", type=int, default=3)
    s.add_argument("--effort", type=int, default=3)
    s.add_argument("--force", action="store_true")
    s.add_argument("--summary", default="", help="(benchmark) résumé factuel")
    s.add_argument("--suite", default="", help="(benchmark) suite")
    s.add_argument("--report", default="", help="(benchmark) rapport .md")
    s.add_argument("--results-json", default="", help="(benchmark) JSON de résultats")
    s.add_argument("--run", action="append", help="(benchmark) run du harnais (répétable)")
    s.set_defaults(func=cmd_add)
    u = sub.add_parser("update")
    u.add_argument("id")
    u.add_argument("--status", choices=STATUSES)
    u.add_argument("--run")
    u.add_argument("--note")
    u.add_argument("--arch-tag")
    u.set_defaults(func=cmd_update)
    d = sub.add_parser("decide", help="décision : --from-compare <decision.json> (compare_runs) ou --manual-reason")
    d.add_argument("id")
    g = d.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-compare", help="JSON écrit par compare_runs.py (à côté du rapport ou --json)")
    g.add_argument("--manual-reason", help="décision manuelle (tracée manual=true) : raison obligatoire")
    d.add_argument("--candidate", help="(--from-compare) run candidat si la comparaison en a plusieurs")
    d.add_argument("--suite")
    d.add_argument("--dq", type=float)
    d.add_argument("--dc", type=float)
    d.add_argument("--sigma", type=float)
    d.add_argument("--sigma-source", choices=SIGMA_SOURCES, help="(manuel) défaut : imposed si --sigma, sinon unmeasured")
    d.add_argument("--decision")
    d.add_argument("--report", default="")
    d.set_defaults(func=cmd_decide)
    r = sub.add_parser("requalify", help="requalifier une hypothèse (enregistrement {type: requalification})")
    r.add_argument("id")
    r.add_argument("--status", choices=REQUALIFY_STATUSES, required=True)
    r.add_argument("--reason", required=True)
    r.add_argument("--evidence", default=None, help="rapport / JSON justificatif (chemin existant)")
    r.set_defaults(func=cmd_requalify)
    l = sub.add_parser("list")
    l.add_argument("--status", choices=ALL_STATUSES)
    l.add_argument("--all", action="store_true", help="inclure les entrées requalifiées « benchmark »")
    l.set_defaults(func=cmd_list)
    lb = sub.add_parser("list-benchmarks")
    lb.set_defaults(func=cmd_list_benchmarks)
    sh = sub.add_parser("show")
    sh.add_argument("id")
    sh.set_defaults(func=cmd_show)
    se = sub.add_parser("search")
    se.add_argument("query")
    se.set_defaults(func=cmd_search)
    st = sub.add_parser("stats", help="compteurs adopted / rejected / inconclusive (hypothèses seulement)")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_stats)
    a = ap.parse_args()
    _JOURNAL_OVERRIDE = Path(a.journal) if a.journal else None
    a.func(a)


if __name__ == "__main__":
    main()
