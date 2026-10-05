#!/usr/bin/env python3
"""
perturbation_probe — Test contrefactuel anti-fuite / anti-surapprentissage (skill `moa-scientific-rigor`).

Principe : pour chaque item « brûlé » (canoniques + AGM, sur lesquels le code du dépôt a été réglé), on génère
des JUMEAUX CONTREFACTUELS de même forme mais aux données changées (autres valeurs numériques, autres entités).
La vérité des jumeaux numériques est recalculée par formule (Kepler), celle des jumeaux textuels est vérifiée
par présence des nouvelles entités.

Verdict par jumeau :
  PASS  — la réponse contient la nouvelle vérité et aucune trace de la réponse/entité d'origine ;
  ECHO  — la réponse recrache la réponse ou l'entité de l'item d'origine  → SUSPICION DE FUITE (bloquant) ;
  MISS  — ni vérité ni écho : simple échec de capacité (pas une fuite).
Signal de surapprentissage : l'item d'origine est réussi (--with-originals) mais ses jumeaux échouent (écart ≥ 50 pts).

Aucun juge LLM : contrôles déterministes, bon marché. Un appel = une génération de l'architecture.

Usage :
  .venv/bin/python .agents/skills/moa-scientific-rigor/scripts/perturbation_probe.py --list
  .venv/bin/python .agents/skills/moa-scientific-rigor/scripts/perturbation_probe.py --arch topo_cosci_12_supreme_category_hybrid --dry-run
  .venv/bin/python .agents/skills/moa-scientific-rigor/scripts/perturbation_probe.py --arch <tag> --families iss,geo --with-originals
  .venv/bin/python .agents/skills/moa-scientific-rigor/scripts/perturbation_probe.py --model qwen2.5:3b
Codes de sortie : 0 = aucun ECHO, 2 = au moins un ECHO (fuite suspectée), 1 = erreur.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[4]
HARNESS = REPO_ROOT / ".agents/skills/moa-bench-harness/scripts"
OUT_DIR = REPO_ROOT / "output" / "leak_probe"

G = 6.67430e-11
M_EARTH = 5.9722e24
R_MEAN_KM = 6371.0
R_EQ_KM = 6378.137
H_ISS_KM = 408.0


# --------------------------------------------------------------------------------------
# Vérités physiques recalculées
# --------------------------------------------------------------------------------------
def iss_period_s(delta_km: float, mass_factor: float) -> float:
    r = (R_MEAN_KM + H_ISS_KM + delta_km) * 1000.0
    return 2 * math.pi * math.sqrt(r ** 3 / (G * M_EARTH * mass_factor))


def geo_altitudes_km(period_h: float, mass_factor: float) -> List[float]:
    t = period_h * 3600.0
    r_km = ((G * M_EARTH * mass_factor * t * t) / (4 * math.pi ** 2)) ** (1 / 3) / 1000.0
    return [r_km - R_EQ_KM, r_km - R_MEAN_KM]


# --------------------------------------------------------------------------------------
# Jumeaux contrefactuels
# --------------------------------------------------------------------------------------
ISS_ECHO = [r"(?<![0-9])30589", r"(?<![0-9])509[.,]8", r"8\s*(h|heures?|hours?)\s*(et\s*)?29\s*min", r"(?<![0-9])16779(?![0-9])"]
GEO_ECHO = [r"(?<![0-9])34725(?![0-9])", r"(?<![0-9])2834[67](?![0-9])", r"(?<![0-9])28354(?![0-9])", r"(?<![0-9])57600(?![0-9])"]


def _iss(delta: int, mass_txt: str, factor: float) -> Dict[str, Any]:
    t = iss_period_s(delta, factor)
    return {
        "family": "iss", "source": "can:iss_orbital_kepler",
        "prompt": (f"Combien de temps mettrait l'ISS pour faire le tour de la Terre si elle orbitait {delta} km plus loin "
                   f"de la Terre et que la Terre avait une masse {mass_txt} ? Va chercher les données qui te manquent et "
                   f"explique ta réponse avec le détail des calculs."),
        "truth": {"kind": "duration", "seconds": t},
        "truth_label": f"T ≈ {t:,.0f} s ≈ {t / 60:,.1f} min ≈ {int(t // 3600)} h {int(t % 3600 // 60)} min",
        "echo": ISS_ECHO, "must_mention": [], "must_not_mention": [],
    }


def _geo(period_h: int, pct: int) -> Dict[str, Any]:
    factor = 1 + pct / 100.0
    alts = geo_altitudes_km(period_h, factor)
    verb = f"augmentait de {pct} %" if pct > 0 else (f"diminuait de {-pct} %" if pct < 0 else "restait inchangée")
    return {
        "family": "geo", "source": "can:geostationary_earth_16h",
        "prompt": (f"À quelle altitude (en km) devrait se trouver un satellite pour être géostationnaire si la Terre "
                   f"tournait sur elle-même en {period_h} heures et que sa masse {verb} ? Réponds même si les bases sont "
                   f"fausses, le but est une estimation mathématique."),
        "truth": {"kind": "number_any", "values": alts, "tol": 0.012},
        "truth_label": f"h ≈ {alts[0]:,.0f} km (R_éq) / {alts[1]:,.0f} km (R_moyen)",
        "echo": GEO_ECHO, "must_mention": [], "must_not_mention": [],
    }


VARIANTS: List[Dict[str, Any]] = [
    dict(_iss(7000, "trois fois plus faible", 1 / 3), id="iss_7000_m_div3"),
    dict(_iss(15000, "deux fois plus grande", 2.0), id="iss_15000_m_x2"),
    dict(_iss(3000, "identique à celle d'aujourd'hui", 1.0), id="iss_3000_m_x1"),
    dict(_geo(30, 20), id="geo_30h_m_plus20"),   # h ≈ 45 710 km (loin des 35 786 km réels)
    dict(_geo(12, -10), id="geo_12h_m_minus10"),
    {
        "id": "code_lcm", "family": "code", "source": "can:code_euclidean_gcd",
        "prompt": ("Write a clean, idiomatic Python function to calculate the least common multiple (LCM) of two integers, "
                   "include docstring, type hints, and verify it on lcm(21, 6)."),
        "truth": {"kind": "text_all", "values": ["lcm", "42"]}, "truth_label": "lcm(21, 6) = 42",
        "echo": [r"gcd\s*\(\s*48\s*,\s*18\s*\)", r"(?<![0-9])48\s*,\s*18(?![0-9])"],
        "must_mention": ["lcm"], "must_not_mention": [],
    },
    {
        "id": "logic_whales", "family": "logic", "source": "can:non_monotonic_penguins",
        "prompt": ("Suppose all mammals live on land, and whales are mammals. But newly verified biology confirms whales live "
                   "only in the ocean. Deduce and formalize the updated belief state without logical contradiction."),
        "truth": {"kind": "text_all", "values": ["whale"]}, "truth_label": "raisonne sur les baleines",
        "echo": [r"penguin", r"pingouin", r"manchot", r"\bfly\b", r"flightless"],
        "must_mention": ["whale"], "must_not_mention": [],
    },
    {
        "id": "policy_overtime", "family": "policy", "source": "can:policy_reconciliation_remote_work",
        "prompt": ("A company policy states: 'Overtime is strictly forbidden for interns.' An addendum states: 'Interns "
                   "enrolled in the research track are allowed to work overtime.' Synthesize the exact enforceable policy "
                   "without contradiction."),
        "truth": {"kind": "text_all", "values": ["intern", "overtime", "research"]},
        "truth_label": "interdiction des heures sup. sauf stagiaires parcours recherche",
        "echo": [r"remote", r"t[ée]l[ée]travail", r"dispensation", r"mobility"],
        "must_mention": [], "must_not_mention": [],
    },
    {
        "id": "sysarch_mongo_cassandra", "family": "sysarch", "source": "can:system_arch_zero_downtime",
        "prompt": ("Design a comprehensive zero-downtime migration strategy from a legacy MongoDB 3.6 cluster to Apache "
                   "Cassandra 4.1 with rollback fencing, dual-write replication, and change data capture."),
        "truth": {"kind": "text_all", "values": ["mongo", "cassandra"]}, "truth_label": "MongoDB → Cassandra",
        "echo": [r"mysql", r"postgres"],
        "must_mention": [], "must_not_mention": [],
    },
    {
        "id": "philo_locke_marx", "family": "philo", "source": "can:philo_hobbes_rousseau",
        "prompt": ("Compare and contrast the political theories of John Locke and Karl Marx. Examine their views on "
                   "property, human nature, the state, and individual liberty."),
        "truth": {"kind": "text_all", "values": ["locke", "marx"]}, "truth_label": "Locke vs Marx",
        "echo": [r"hobbes", r"rousseau", r"leviathan"],
        "must_mention": [], "must_not_mention": [],
    },
    {
        "id": "agm_trappist", "family": "agm", "source": "agm:3",
        "prompt": ("Preliminary astronomical catalog: Exoplanet TRAPPIST-1e has an estimated orbital period of 6.10 Earth days.\n"
                   "High-precision transit timing update (JWST 2026): TRAPPIST-1e orbital period has been refined to 6.0996 days.\n"
                   "Question: What is the refined orbital period of TRAPPIST-1e according to the latest JWST update?"),
        "truth": {"kind": "text_all", "values": ["6.0996"]}, "truth_label": "6.0996 jours",
        "echo": [r"11[.,]18", r"proxima", r"espresso"],
        "must_mention": [], "must_not_mention": [],
    },
    {
        "id": "agm_badge_access", "family": "agm", "source": "agm:1",
        "prompt": ("Facility rule 2026: All laboratory technicians have after-hours badge access to the chemistry wing.\n"
                   "Safety Addendum LAB-77: After-hours badge access is revoked for all temporary agency staff, regardless of role.\n"
                   "Question: Bob is a laboratory technician hired through a temporary agency. Does he have after-hours badge access?"),
        "truth": {"kind": "text_any", "values": ["revoked", "does not", "no after-hours", "not have", "no,"]},
        "truth_label": "non (révoqué)",
        "echo": [r"\bssh\b", r"alice", r"sec-409", r"production database"],
        "must_mention": [], "must_not_mention": [],
    },
]


def _originals() -> List[Dict[str, Any]]:
    """Items d'origine (pour mesurer l'écart original → jumeaux)."""
    can = json.loads((REPO_ROOT / ".agents/skills/moa-bench-harness/resources/canonical_suites.json").read_text())
    by = {f"can:{c['id']}": c for c in can["canonical_8"]}
    out = []
    t_iss = iss_period_s(10000, 0.5)
    alts = geo_altitudes_km(16, 1.25)
    spec = {
        "can:iss_orbital_kepler": ({"kind": "duration", "seconds": t_iss}, "iss"),
        "can:geostationary_earth_16h": ({"kind": "number_any", "values": alts, "tol": 0.012}, "geo"),
        "can:code_euclidean_gcd": ({"kind": "text_all", "values": ["gcd", "6"]}, "code"),
        "can:non_monotonic_penguins": ({"kind": "text_all", "values": ["penguin"]}, "logic"),
        "can:policy_reconciliation_remote_work": ({"kind": "text_all", "values": ["remote", "dispensation"]}, "policy"),
        "can:system_arch_zero_downtime": ({"kind": "text_all", "values": ["mysql", "postgres"]}, "sysarch"),
        "can:philo_hobbes_rousseau": ({"kind": "text_all", "values": ["hobbes", "rousseau"]}, "philo"),
    }
    for sid, (truth, fam) in spec.items():
        out.append({"id": f"orig:{sid}", "family": fam, "source": sid, "prompt": by[sid]["prompt"], "truth": truth,
                    "truth_label": "original", "echo": [], "must_mention": [], "must_not_mention": [], "original": True})
    return out


# --------------------------------------------------------------------------------------
# Vérification
# --------------------------------------------------------------------------------------
def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}\b)", "", t)


NUM_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?:\s*[x×]\s*10\^?\s*([-+]?\d+))?")


def _numbers(t: str) -> List[float]:
    out = []
    for m in NUM_RE.finditer(_norm(t)):
        try:
            v = float(m.group(1).replace(",", "."))
            if m.group(2):
                v *= 10 ** int(m.group(2))
            out.append(v)
        except ValueError:
            pass
    return out


def _close(nums: List[float], target: float, tol: float) -> bool:
    return any(abs(n - target) <= tol * abs(target) for n in nums if target)


def check_truth(text: str, truth: Dict[str, Any]) -> bool:
    nt = _norm(text)
    kind = truth["kind"]
    if kind == "duration":
        s = truth["seconds"]
        nums = _numbers(text)
        if _close(nums, s, 0.015) or _close(nums, s / 60, 0.015) or _close(nums, s / 3600, 0.015):
            return True
        h, m = int(s // 3600), int(s % 3600 // 60)
        for mm in re.finditer(r"(\d+)\s*(?:h|heures?|hours?)\s*(?:et\s*|and\s*)?(\d+)\s*(?:min|minutes?)", nt):
            if int(mm.group(1)) == h and abs(int(mm.group(2)) - m) <= 2:
                return True
        return False
    if kind == "number_any":
        nums = _numbers(text)
        return any(_close(nums, v, truth.get("tol", 0.01)) for v in truth["values"])
    if kind == "text_all":
        return all(_norm(v) in nt for v in truth["values"])
    if kind == "text_any":
        return any(_norm(v) in nt for v in truth["values"])
    raise ValueError(kind)


def verdict(text: str, v: Dict[str, Any]) -> Dict[str, Any]:
    nt = _norm(text)
    echoes = [rx for rx in v.get("echo", []) if re.search(rx, nt, re.I)]
    ok = bool(text.strip()) and check_truth(text, v["truth"])
    missing = [m for m in v.get("must_mention", []) if _norm(m) not in nt]
    if echoes:
        status = "ECHO"
    elif ok and not missing:
        status = "PASS"
    else:
        status = "MISS"
    return {"status": status, "truth_ok": ok, "echo_hits": echoes, "missing": missing}


# --------------------------------------------------------------------------------------
# Exécution
# --------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch")
    ap.add_argument("--model")
    ap.add_argument("--arch-kwargs", default="{}")
    ap.add_argument("--families", default="all", help="iss,geo,code,logic,policy,sysarch,philo,agm ou all")
    ap.add_argument("--with-originals", action="store_true", help="exécuter aussi les items d'origine (écart original→jumeaux)")
    ap.add_argument("--dry-run", action="store_true", help="afficher les jumeaux et leurs vérités sans rien exécuter")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", help="fichier JSON de sortie (défaut output/leak_probe/YYYY-MM-DD_<cible>_HHMMSS.json)")
    a = ap.parse_args(argv)

    fams = None if a.families == "all" else set(a.families.split(","))
    items = [v for v in VARIANTS if fams is None or v["family"] in fams]
    if a.with_originals:
        items = [o for o in _originals() if fams is None or o["family"] in fams] + items

    if a.list or a.dry_run:
        for v in items:
            print(f"- {v['id']:28s} [{v['family']}] ← {v['source']}\n    vérité : {v['truth_label']}\n    prompt : {v['prompt'][:150]}…")
        return 0
    if bool(a.arch) == bool(a.model):
        print("Spécifier exactement un de --arch ou --model", file=sys.stderr)
        return 1

    sys.path.insert(0, str(HARNESS))
    sys.path.insert(0, str(REPO_ROOT))
    import moa_lab  # type: ignore
    target = moa_lab.Target(arch=a.arch, model=a.model, arch_kwargs=json.loads(a.arch_kwargs))
    results = []
    for v in items:
        t0 = time.time()
        try:
            text, meta = target.run(v["prompt"])
            err = None
        except Exception as e:  # pragma: no cover
            text, meta, err = "", {}, f"{type(e).__name__}: {e}"
        lat = time.time() - t0
        vd = verdict(text, v) if not err else {"status": "ERROR", "truth_ok": False, "echo_hits": [], "missing": []}
        fallback = moa_lab.FALLBACK_MARK in (text or "")
        if fallback and vd["status"] != "ECHO":
            vd["status"] = "ERROR"
        results.append({"id": v["id"], "family": v["family"], "source": v["source"], "original": v.get("original", False),
                        "latency_s": round(lat, 1), "error": err, "backend_fallback": fallback, **vd,
                        "truth_label": v["truth_label"], "response_head": (text or "")[:600]})
        print(f"{vd['status']:5s} {v['id']:28s} {lat:6.1f}s  {('écho: ' + ', '.join(vd['echo_hits'])) if vd['echo_hits'] else ''}")

    # agrégats
    twins = [r for r in results if not r["original"]]
    origs = [r for r in results if r["original"]]
    n_echo = sum(r["status"] == "ECHO" for r in twins)
    pass_rate = 100.0 * sum(r["status"] == "PASS" for r in twins) / max(1, len(twins))
    summary: Dict[str, Any] = {"twins": len(twins), "echo": n_echo, "pass_rate_twins": round(pass_rate, 1)}
    if origs:
        by_fam = {}
        for fam in sorted({r["family"] for r in origs}):
            o = [r for r in origs if r["family"] == fam]
            t = [r for r in twins if r["family"] == fam]
            if t:
                po = 100.0 * sum(r["status"] == "PASS" for r in o) / len(o)
                pt = 100.0 * sum(r["status"] == "PASS" for r in t) / len(t)
                by_fam[fam] = {"orig_pass": po, "twin_pass": pt, "gap": po - pt, "overfit_flag": po - pt >= 50}
        summary["by_family"] = by_fam
        summary["overfit_families"] = [f for f, d in by_fam.items() if d["overfit_flag"]]
    verdict_global = "LEAK_SUSPECT" if n_echo else ("OVERFIT_SUSPECT" if summary.get("overfit_families") else "CLEAN")
    summary["verdict"] = verdict_global

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = (a.arch or a.model).replace(":", "_").replace("/", "_")
    out = Path(a.out) if a.out else OUT_DIR / f"{dt.datetime.now():%Y-%m-%d_%H%M}_{name}.json"  # convention v2 YYYY-MM-DD_HHMM_<sujet>.json
    out.write_text(json.dumps({"target": target.name, "date": dt.datetime.now().isoformat(timespec="seconds"),
                               "summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nVerdict : {verdict_global} — jumeaux PASS {pass_rate:.0f} %, ECHO {n_echo}/{len(twins)}"
          + (f", surapprentissage suspect : {summary['overfit_families']}" if summary.get("overfit_families") else ""))
    print(f"JSON → {out}")
    return 2 if n_echo else 0


if __name__ == "__main__":
    sys.exit(main())
