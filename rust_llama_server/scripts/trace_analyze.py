#!/usr/bin/env python3
"""Analyse hors ligne des sessions de trace de llamaserver.rust (fichiers `<trace-dir>/<id>.json`, stdlib uniquement).

Ne nécessite ni serveur ni modèle : les fichiers d'archive (ou les exports de l'interface) suffisent.

Usage :
  scripts/trace_analyze.py DIR_OU_FICHIERS... [--experts] [--thr 0.05] [--csv out.csv] [--json out.json] [--model M]

Par session : tokens, fin, tok/s, premier token, prefill, entropies moyennes, surprise, p95, tokens incertains,
U-Space (valeurs serveur `end.uspace` si présentes, sinon recalcul), porte, experts (couverture, entropie du routeur,
renouvellement). `--experts` ajoute l'analyse inter-sessions (même modèle) : paires (couche, expert) communes à toutes
les sessions, spécifiques à une seule, Jaccard par paire, experts les plus communs / spécifiques.
"""
import argparse
import csv
import json
import math
import os
import sys


def load_sessions(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".json") and not f.endswith(".tmp"))
        else:
            files.append(p)
    out = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fh:
                j = json.load(fh)
        except (OSError, ValueError) as e:  # fichier partiel ou étranger
            print(f"  ! {f}: {e}", file=sys.stderr)
            continue
        evs = j.get("events") if isinstance(j, dict) else j
        if not isinstance(evs, list) or not evs:
            continue
        out.append({"file": f, "session": (j.get("session") or {}) if isinstance(j, dict) else {}, "events": evs})
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def pctl(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    pos = p * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


CATS = ["ambiguity", "incompleteness", "conflicting_evidence", "general_uncertainty"]


def uspace_client(toks):
    """Recalcul client (mêmes formules que uspace.rs) quand `end.uspace` est absent."""
    zw, w_sum, pos, hsum = [0.0] * 4, 0.0, [0.0] * 4, 0.0
    for t in toks:
        z = t.get("z") or [0.0] * 4
        h = t.get("h") or 0.0
        w = h + 0.05
        w_sum += w
        hsum += h
        for c in range(4):
            zw[c] += w * z[c]
            pos[c] += max(0.0, z[c])
    n = max(1, len(toks))
    tr = [v / w_sum for v in zw] if w_sum else [0.0] * 4
    nrm = math.sqrt(sum(v * v for v in tr)) + 1e-30
    g = [math.log1p(math.exp(2 * v / nrm)) for v in tr]
    ac = math.sqrt(sum(v * v for v in g))
    gs = sum(g) + 1e-30
    shares = [v / gs for v in g]
    cen = [v / n * 100 for v in pos]
    dom = max(range(4), key=lambda c: cen[c]) if max(cen) > 0 else max(range(4), key=lambda c: shares[c])
    pe = hsum / n
    ulens = ac * pe
    lf = 1 + 0.15 * max(0.0, math.log(n) - math.log(32))
    return {"a_cone": ac, "ulens": ulens, "ulens_debiased": ulens / lf, "shares": shares, "dominant": CATS[dom], "source": "client"}


def session_metrics(s):
    evs = s["events"]
    start = next((e for e in evs if e.get("ev") == "start"), {})
    end = next((e for e in evs if e.get("ev") in ("end", "error")), None)
    toks = [e for e in evs if e.get("ev") == "tok"]
    steps = [e for e in evs if e.get("ev") == "step"]
    gates = [e for e in evs if e.get("ev") == "gate"]
    n = len(toks)
    m = {
        "id": s["session"].get("id") or start.get("sid") or os.path.basename(s["file"]),
        "model": start.get("model") or s["session"].get("model"),
        "n_tokens": n,
        "n_prompt": start.get("n_prompt"),
        "temp": start.get("temp"),
        "seed": start.get("seed"),
        "fork": (start.get("fork") or {}).get("id"),
        "finish": (end.get("finish") if end and end.get("ev") == "end" else ("erreur" if end else "en cours")),
        "tok_s": end.get("tok_s") if end else None,
        "ttft_ms": toks[0].get("t") if toks else None,
        "prefill_ms": end.get("prompt_ms") if end else None,
        "gen_ms": end.get("predicted_ms") if end else None,
        "ms_step": mean([e.get("ms") for e in steps]),
        "h_mean": mean([t.get("h") for t in toks]),
        "hf_mean": mean([t.get("hf") for t in toks]),
        "nll_mean": mean([-t["lp"] for t in toks if t.get("lp") is not None]),
        "h_p95": pctl([t.get("h") for t in toks], 0.95),
        "h_max": max((t.get("h") or 0.0) for t in toks) if toks else None,
        "uncertain_frac": (sum(1 for t in toks if (t.get("h") or 0.0) >= 0.85) / n) if n else None,
        "gates": " ".join(f"{g.get('n')}:{g.get('decision')}" for g in gates) or None,
        "chars": sum(len(t.get("p", "")) for t in toks),
    }
    us = end.get("uspace") if end else None
    if isinstance(us, dict) and "ulens" in us:
        m.update({"a_cone": us.get("a_cone"), "ulens": us.get("ulens"), "ulens_debiased": us.get("ulens_debiased"),
                  "dominant": us.get("dominant_category"), "shares": [us.get("shares", {}).get(c) for c in CATS], "uspace_source": "serveur"})
    elif toks and any(t.get("z") for t in toks):
        u = uspace_client(toks)
        m.update({"a_cone": u["a_cone"], "ulens": u["ulens"], "ulens_debiased": u["ulens_debiased"], "dominant": u["dominant"], "shares": u["shares"], "uspace_source": "client"})
    moe = start.get("moe")
    if moe and toks and toks[0].get("xe"):
        nl, ne, nu = len(moe["layers"]), moe["n_expert"], moe["n_used"]
        counts = {}
        prev = None
        hs, turns = [], []
        for t in toks:
            sel = []
            for l, ids in enumerate(t.get("xe", [])):
                used = (t.get("xs") or [None] * nl)[l] if t.get("xs") else None
                used = used if used else ids[:nu]
                sel.append(set(used))
                for e in used:
                    counts[(l, e)] = counts.get((l, e), 0) + 1
            xh = t.get("xh") or []
            if xh:
                hs.append(sum(xh) / len(xh) / math.log(max(2, ne)))
            if prev:
                tot = sum(len(a) for a in sel)
                same = sum(len(a & b) for a, b in zip(sel, prev))
                if tot:
                    turns.append(1 - same / tot)
            prev = sel
        m.update({"moe": f"{ne}x{nl}/{nu}", "coverage": len(counts) / (nl * ne), "pairs": len(counts), "router_entropy": mean(hs), "turnover": mean(turns), "_counts": counts, "_moe": (nl, ne, nu)})
    return m


def fmt(v, kind="n3"):
    if v is None:
        return "—"
    if kind == "s":
        return str(v)
    if kind == "pct":
        return f"{100 * v:.1f} %"
    if kind == "n0":
        return f"{v:.0f}"
    if kind == "n1":
        return f"{v:.1f}"
    return f"{v:.3f}"


COLUMNS = [
    ("id", "s"), ("model", "s"), ("n_tokens", "n0"), ("finish", "s"), ("tok_s", "n1"), ("ttft_ms", "n0"), ("prefill_ms", "n0"), ("ms_step", "n1"),
    ("h_mean", "n3"), ("hf_mean", "n3"), ("nll_mean", "n3"), ("h_p95", "n3"), ("uncertain_frac", "pct"),
    ("ulens", "n3"), ("ulens_debiased", "n3"), ("a_cone", "n3"), ("dominant", "s"), ("gates", "s"),
    ("moe", "s"), ("coverage", "pct"), ("router_entropy", "pct"), ("turnover", "pct"), ("fork", "s"),
]


def markdown_table(ms):
    cols = [c for c in COLUMNS if any(m.get(c[0]) is not None for m in ms)]
    lines = ["| " + " | ".join(c[0] for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for m in ms:
        lines.append("| " + " | ".join(fmt(m.get(k), kind) for k, kind in cols) + " |")
    return "\n".join(lines)


def experts_overlap(ms, thr):
    groups = {}
    for m in ms:
        if m.get("_counts"):
            groups.setdefault((m["model"], m["_moe"]), []).append(m)
    out = []
    for (model, (nl, ne, nu)), group in groups.items():
        if len(group) < 2:
            continue
        used = []
        for m in group:
            n = max(1, m["n_tokens"])
            used.append({k: v / n for k, v in m["_counts"].items() if (v / n >= thr if thr > 0 else v > 0)})
        sets = [set(u) for u in used]
        all_used = set().union(*sets)
        core = set.intersection(*sets)
        single = {k for k in all_used if sum(1 for s in sets if k in s) == 1}
        jac = []
        for a in range(len(sets)):
            for b in range(a + 1, len(sets)):
                inter, uni = len(sets[a] & sets[b]), len(sets[a] | sets[b])
                jac.append((group[a]["id"], group[b]["id"], inter / uni if uni else 0.0))
        core_top = sorted(((k, min(u[k] for u in used)) for k in core), key=lambda x: -x[1])[:8]
        spec_top = sorted(((k, max(u.get(k, 0) for u in used), next(group[i]["id"] for i, s in enumerate(sets) if k in s)) for k in single), key=lambda x: -x[1])[:8]
        out.append({"model": model, "sessions": [m["id"] for m in group], "n_expert": ne, "n_layers": nl, "threshold": thr, "pairs_used": len(all_used), "pairs_total": nl * ne,
                    "core": len(core), "core_frac_of_used": len(core) / len(all_used) if all_used else 0.0, "single": len(single), "jaccard": jac,
                    "core_top": [f"L{l}:e{e} ≥{100 * f:.0f} %" for (l, e), f in core_top], "specific_top": [f"L{l}:e{e} ({who} {100 * f:.0f} %)" for (l, e), f, who in spec_top]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="répertoire d'archive et/ou fichiers de session")
    ap.add_argument("--experts", action="store_true", help="analyse inter-sessions des experts MoE (même modèle)")
    ap.add_argument("--thr", type=float, default=0.0, help="part minimale des tokens pour compter un expert comme utilisé (défaut : ≥ 1 token)")
    ap.add_argument("--model", help="ne garder que les sessions de ce modèle")
    ap.add_argument("--csv", help="écrire les métriques par session en CSV")
    ap.add_argument("--json", help="écrire métriques et analyse experts en JSON")
    args = ap.parse_args()
    sessions = load_sessions(args.paths)
    if not sessions:
        print("aucune session lisible", file=sys.stderr)
        return 1
    ms = [session_metrics(s) for s in sessions]
    if args.model:
        ms = [m for m in ms if m.get("model") == args.model]
    ms.sort(key=lambda m: m.get("id") or "")
    print(f"{len(ms)} session(s)\n")
    print(markdown_table(ms))
    ov = experts_overlap(ms, args.thr) if args.experts else []
    for o in ov:
        print(f"\n### Experts inter-sessions — {o['model']} ({o['n_expert']} experts × {o['n_layers']} couches, seuil {o['threshold']:g})")
        print(f"sessions : {', '.join(o['sessions'])}")
        print(f"paires utilisées : {o['pairs_used']} / {o['pairs_total']} · communes à toutes : {o['core']} ({100 * o['core_frac_of_used']:.0f} % des utilisées) · spécifiques à une seule : {o['single']}")
        print("Jaccard : " + " · ".join(f"{a}∩{b} {j:.2f}" for a, b, j in o["jaccard"]))
        print("top communs : " + " · ".join(o["core_top"]))
        print("top spécifiques : " + " · ".join(o["specific_top"]))
    public = [{k: v for k, v in m.items() if not k.startswith("_")} for m in ms]
    if args.csv:
        keys = [c[0] for c in COLUMNS]
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for m in public:
                w.writerow({k: ("" if m.get(k) is None else m.get(k)) for k in keys})
        print(f"\nCSV écrit : {args.csv}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"sessions": public, "experts": ov}, fh, ensure_ascii=False, indent=1)
        print(f"JSON écrit : {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
