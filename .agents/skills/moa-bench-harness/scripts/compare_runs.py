#!/usr/bin/env python3
"""
compare_runs.py — Comparaison appariée baseline vs candidat(s) + décision ADOPT / REJECT / INCONCLUSIVE.

Règles (skills moa-test-protocol + moa-scientific-rigor) :
  * Appariement strict par id d'item, en INTENTION DE TRAITER (défaut) : un échec du système (erreur, repli backend,
    réponse vide) compte 0 ; seuls les échecs du JUGE retirent la paire (anti biais de survivance).
    `--valid-only` restaure l'ancien mode (paires valides des deux côtés) — à signaler dans le rapport.
  * Juge : signature identique OBLIGATOIRE (sinon erreur ; `--allow-judge-mismatch` pour forcer, déconseillé).
  * Plusieurs candidats : correction de Holm sur p bootstrap unilatéral (ADOPT exige p_Holm < 0,05).
  * Garde-fous : taux d'échec candidat > baseline + 5 pts → pas d'ADOPT ; suite `canonical8`/contenant des canoniques
    → avertissement « contaminée » ; suite `dev*` → ADOPT provisoire, confirmation obligatoire sur `holdout*`.
  * σ_noise (bruit A/A = relancer la MÊME cible) — cf. `noise_model()` :
      - `--noise RUN` (répétable) : runs répétés de la baseline (même cible, même réglage ; suite libre, p. ex. dev92).
        La baseline rejoint le pool A/A si sa cible est identique. Pour chaque paire A/A : différences par item.
      - s_AA = écart-type poolé des différences de composite par item ; biais = part du décalage moyen d'une paire
        non expliquée par le hasard (max(0, |d̄| − 1,96·s/√n)).
      - σ(n) = max(1.0, s_AA·√(2/π)/√n + biais) : |Δ| attendu d'un A/A sur n paires → extrapolable à toute suite
        (mesurer sur dev92, décider sur s808). Si une paire A/A porte sur la MÊME suite que la baseline, σ n'est
        jamais inférieur au |ΔComposite| observé (ancienne règle, conservatrice).
      - `--sigma X` : valeur imposée (à justifier dans le rapport). Sans --noise ni --sigma : σ = 1.0 (NON MESURÉ).
      - `--candidate` est optionnel si `--noise` est fourni (rapport de bruit A/A seul).
  * ADOPT        : ΔComposite > σ ET borne basse IC95 % bootstrap > 0
  * REJECT       : ΔComposite ≤ 0 OU borne haute IC95 % < 0
  * INCONCLUSIVE : sinon → agrandir la suite (strat50 → strat100 → s408).
  * Garde-fou : ΔQualité < −σ est signalé même si le composite progresse (gain de latence masquant une perte).

Discipline (revue critique du 2026-10-24, §3.4 / §5.5 / §5.8) :
  * ADOPT exige un σ MESURÉ (source `measured`, runs `--noise`) : sinon « INCONCLUSIVE (σ non mesuré) » ou
    « INCONCLUSIVE (σ imposé) ». Une suite contaminée (canoniques, holdouts v2/v3 réutilisés) ne donne jamais
    d'ADOPT : « INCONCLUSIVE (suite contaminée : diagnostic seulement) ». Partition dev (dev*, pdev*) : ADOPT provisoire.
  * `--decide H-… [--decide-candidate RUN]` écrit la décision et ses champs calculés dans le journal de recherche
    (suite, n, ΔQ/ΔObjectif + IC, ΔLat, p, p_Holm, σ et sa source, signature du juge, contamination, runs, rapport).
  * Rapport : commence par « ## Synthèse (1 page) » (décision, IC, σ et sa source, « Ce qui n'est pas prouvé »
    généré automatiquement) ; toutes les tables sont rendues depuis UN dict de données écrit en JSON à côté du
    rapport (même nom, `.json`) ; `report_lint.py` signale les superlatifs du rapport (avertissement seulement).

Exemples :
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/compare_runs.py --baseline RUN_A --candidate RUN_B
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/compare_runs.py --baseline RUN_A --noise RUN_A2 \\
      --candidate RUN_B --candidate RUN_C --report output/YYYY-MM-DD_hc_<sujet>.md --title "Hill Climbing <sujet>"
  # bruit mesuré sur dev92 (3 runs A/A), décision sur s808 (σ extrapolé en 1/√n) :
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/compare_runs.py --baseline ref2_mono_qwen25_3b_808 \\
      --noise aa_mono3b_dev92_a --noise aa_mono3b_dev92_b --noise aa_mono3b_dev92_c --candidate ref3_...
  # rapport de bruit seul :
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/compare_runs.py --baseline aa_mono3b_dev92_a \\
      --noise aa_mono3b_dev92_b --noise aa_mono3b_dev92_c --report output/sigma_noise_mono3b_dev92.md
  # décision journalisée (seules les décisions écrites par compare_runs font foi) :
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/compare_runs.py --baseline B --noise B2 --candidate C \\
      --report output/YYYY-MM-DD_HHMM_<sujet>.md --decide H-YYYYMMDD-NN
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moa_lab as L  # noqa: E402
import report_lint  # noqa: E402

TIE_MARGIN = 2.0
MIN_PAIRS_POWER = 60
JOURNAL_SCRIPTS = L.REPO_ROOT / ".agents" / "skills" / "moa-research-loop" / "scripts"
SIGMA_SOURCE_LABEL = {"measured": "mesuré A/A", "imposed": "imposé (--sigma)", "unmeasured": "non mesuré"}


def _fmt(x: Optional[float], nd: int = 2, sign: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _itt_view(rows: List[Dict[str, Any]], valid_only: bool) -> Dict[str, Dict[str, Any]]:
    out = {}
    for r in rows:
        if valid_only:
            if r["valid"]:
                out[r["id"]] = r
        elif r.get("itt_quality") is not None:
            out[r["id"]] = {**r, "quality": r["itt_quality"], "composite": r["itt_composite"]}
    return out


def paired(base_rows: List[Dict[str, Any]], cand_rows: List[Dict[str, Any]], valid_only: bool = False) -> Dict[str, Any]:
    b = _itt_view(base_rows, valid_only)
    c = _itt_view(cand_rows, valid_only)
    ids = sorted(set(b) & set(c))
    dq = [c[i]["quality"] - b[i]["quality"] for i in ids]
    dc = [c[i]["composite"] - b[i]["composite"] for i in ids]
    dl = [c[i]["latency_s"] - b[i]["latency_s"] for i in ids]
    wins = sum(1 for d in dq if d > TIE_MARGIN)
    losses = sum(1 for d in dq if d < -TIE_MARGIN)
    per_ds: Dict[str, List[float]] = {}
    for i in ids:
        per_ds.setdefault(b[i]["dataset"] or "?", []).append(c[i]["quality"] - b[i]["quality"])
    worst = [i for i in sorted(ids, key=lambda i: c[i]["quality"] - b[i]["quality"]) if c[i]["quality"] < b[i]["quality"]][:5]
    best = [i for i in sorted(ids, key=lambda i: c[i]["quality"] - b[i]["quality"], reverse=True) if c[i]["quality"] > b[i]["quality"]][:3]
    return {
        "n": len(ids), "ids": ids,
        "dq": round(statistics.fmean(dq), 3) if dq else None,
        "dc": round(statistics.fmean(dc), 3) if dc else None,
        "dl": round(statistics.fmean(dl), 3) if dl else None,
        "ci_q": L.bootstrap_ci(dq), "ci_c": L.bootstrap_ci(dc), "p_c": L.bootstrap_p_le_zero(dc),
        "fail_base": L.summarize(base_rows).get("candidate_failure_rate"),
        "fail_cand": L.summarize(cand_rows).get("candidate_failure_rate"),
        "wins": wins, "ties": len(ids) - wins - losses, "losses": losses,
        "per_ds": {k: (round(statistics.fmean(v), 2), len(v)) for k, v in sorted(per_ds.items())},
        "worst": [(i, b[i], c[i]) for i in worst], "best": [(i, b[i], c[i]) for i in best],
    }


CONTAMINATED_SUITES = set(L.CANONICAL_CONTAMINATED_SUITES) | set(L.CONTAMINATED_HOLDOUT_SUITES)


def contamination(suite: str) -> Dict[str, Any]:
    """contamination_status() de moa_lab, étendu à CONTAMINATED_SUITES (liste locale)."""
    st = L.contamination_status(suite or "")
    if (suite or "") in CONTAMINATED_SUITES and not st["contaminated"]:
        st = {**st, "contaminated": True, "category": "listed", "reason": "suite listée dans CONTAMINATED_SUITES"}
    return st


def is_dev_suite(suite: str) -> bool:
    """Partition dev : dev*, pdev*, ou liste d'ids dont le nom de fichier contient « dev »."""
    s = suite or ""
    if re.match(r"^p?dev", s):
        return True
    return s.startswith(("ids:", "pids:")) and "dev" in Path(s.split(":", 1)[1]).name.lower()


def decide(p: Dict[str, Any], sigma: float, holm_ok: bool = True, suite: str = "",
           sigma_source: Optional[str] = None) -> str:
    """Décision appariée. `sigma_source` ∈ {measured, imposed, unmeasured} ; None = appelant historique (pas de règle σ)."""
    if p["n"] < 5 or p["dc"] is None:
        return "INCONCLUSIVE (trop peu de paires valides)"
    lo, hi = p["ci_c"]
    if p["dc"] > sigma and lo is not None and lo > 0:
        verdict = "ADOPT"
        if sigma_source == "unmeasured":
            verdict = "INCONCLUSIVE (σ non mesuré)"
        elif sigma_source == "imposed":
            verdict = "INCONCLUSIVE (σ imposé)"
        elif not holm_ok:
            verdict = "INCONCLUSIVE (non significatif après correction de Holm)"
        elif (p.get("fail_cand") or 0) > (p.get("fail_base") or 0) + 5:
            verdict = "INCONCLUSIVE (taux d'échec candidat > baseline + 5 pts)"
        elif contamination(suite)["contaminated"]:
            verdict = "INCONCLUSIVE (suite contaminée : diagnostic seulement)"
        elif is_dev_suite(suite):
            verdict = "ADOPT (provisoire, dev) → confirmer sur holdout*"
    elif p["dc"] <= 0 or (hi is not None and hi < 0):
        verdict = "REJECT"
    else:
        verdict = "INCONCLUSIVE → agrandir la suite"
    if p["dq"] is not None and p["dq"] < -sigma:
        verdict += " ⚠ régression de qualité"
    return verdict


def status_of(decision: str) -> str:
    d = (decision or "").upper()
    return "adopted" if d.startswith("ADOPT") else "rejected" if d.startswith("REJECT") else "inconclusive"


SIGMA_FLOOR = 1.0
_E_ABS = math.sqrt(2.0 / math.pi)   # E|Z| pour Z ~ N(0, 1)


def _target_key(run: Dict[str, Any]) -> tuple:
    """Identité de la cible (un A/A exige la même cible ET le même réglage)."""
    m = run["meta"]
    td = m.get("target_details") or {}
    return (m.get("target"), repr(td.get("arch_kwargs") or {}), td.get("max_tokens"), td.get("temperature"))


def noise_model(pool: List[tuple], valid_only: bool, base_suite: str) -> Dict[str, Any]:
    """Bruit A/A à partir de ≥ 2 runs de la même cible : une ligne par paire + s_AA poolé + biais systématique.

    σ(n) = max(SIGMA_FLOOR, s_AA·√(2/π)/√n + biais) = |ΔComposite| attendu d'un A/A sur n paires.
    """
    pairs = []
    for (ra, rows_a), (rb, rows_b) in itertools.combinations(pool, 2):
        va, vb = _itt_view(rows_a, valid_only), _itt_view(rows_b, valid_only)
        ids = sorted(set(va) & set(vb))
        if len(ids) < 5:
            continue
        dc = [vb[i]["composite"] - va[i]["composite"] for i in ids]
        dq = [vb[i]["quality"] - va[i]["quality"] for i in ids]
        dl = [vb[i]["latency_s"] - va[i]["latency_s"] for i in ids]
        n = len(ids)
        mean_c, sd_c = statistics.fmean(dc), statistics.stdev(dc)
        same_suite = ra["meta"].get("suite") == rb["meta"].get("suite") == base_suite
        pairs.append({
            "a": ra["run_id"], "b": rb["run_id"], "n": n, "same_suite": same_suite,
            "dc": mean_c, "dq": statistics.fmean(dq), "dl": statistics.fmean(dl),
            "sd_c": sd_c, "sd_q": statistics.stdev(dq), "sd_l": statistics.stdev(dl),
            "bias": max(0.0, abs(mean_c) - 1.96 * sd_c / math.sqrt(n)),
        })
    if not pairs:
        return {"pairs": [], "s_aa": None, "bias": 0.0, "observed_same_suite": None}
    dof = sum(p["n"] - 1 for p in pairs)
    s_aa = math.sqrt(sum((p["n"] - 1) * p["sd_c"] ** 2 for p in pairs) / dof)
    s_q = math.sqrt(sum((p["n"] - 1) * p["sd_q"] ** 2 for p in pairs) / dof)
    s_l = math.sqrt(sum((p["n"] - 1) * p["sd_l"] ** 2 for p in pairs) / dof)
    same = [p for p in pairs if p["same_suite"]]
    return {"pairs": pairs, "s_aa": s_aa, "s_q": s_q, "s_l": s_l, "bias": max(p["bias"] for p in pairs),
            "observed_same_suite": max(abs(p["dc"]) for p in same) if same else None,
            "observed_same_suite_n": min(p["n"] for p in same) if same else None}


def sigma_for(nm: Optional[Dict[str, Any]], n: int, forced: Optional[float]) -> float:
    if forced is not None:
        return forced
    if not nm or nm.get("s_aa") is None or n < 1:
        return SIGMA_FLOOR
    s = nm["s_aa"] * _E_ABS / math.sqrt(n) + nm["bias"]
    # ancienne règle (|Δ| A/A observé) : seulement pour une comparaison de même taille que la paire A/A même suite
    n_same = nm.get("observed_same_suite_n")
    if nm.get("observed_same_suite") is not None and n_same and 0.9 * n_same <= n <= 1.1 * n_same:
        s = max(s, nm["observed_same_suite"])
    return max(SIGMA_FLOOR, s)


def sigma_source_for(forced: Optional[float], nm: Optional[Dict[str, Any]]) -> str:
    if forced is not None:
        return "imposed"
    if nm and nm.get("s_aa") is not None:
        return "measured"
    return "unmeasured"


def holm_adjusted(pvals: List[Optional[float]]) -> List[Optional[float]]:
    """p ajustés de Holm-Bonferroni (monotones, plafonnés à 1) ; None conservé."""
    idx = sorted([i for i, p in enumerate(pvals) if p is not None], key=lambda i: pvals[i])  # type: ignore[index]
    m = len(idx)
    out: List[Optional[float]] = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * float(pvals[i])))  # type: ignore[arg-type]
        out[i] = round(running, 6)
    return out


def integrity_scan(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Scan statique (skill moa-scientific-rigor) des modules des architectures comparées."""
    out: List[Dict[str, Any]] = []
    tags = sorted({(r["meta"].get("target") or "")[5:] for r in runs if (r["meta"].get("target") or "").startswith("arch:")})
    if not tags:
        return out
    try:
        rigor = L.REPO_ROOT / ".agents/skills/moa-scientific-rigor/scripts"
        sys.path.insert(0, str(rigor))
        import leak_scan  # type: ignore
        for tag in tags:
            f = leak_scan.arch_module_file(tag)
            if not f:
                out.append({"tag": tag, "module": None, "critical": None, "high": None, "error": "module introuvable"})
                continue
            fs = [x for x in leak_scan.run_scan([str(f)]) if not x.suppressed]
            out.append({"tag": tag, "module": str(f.relative_to(L.REPO_ROOT)),
                        "critical": sum(x.severity == "CRITICAL" for x in fs),
                        "high": sum(x.severity == "HIGH" for x in fs), "error": None})
    except Exception as e:  # pragma: no cover
        out.append({"tag": "—", "module": None, "critical": None, "high": None, "error": f"scan impossible : {e}"})
    return out


def _integrity_row(e: Dict[str, Any]) -> str:
    if e.get("error") and e.get("module") is None and e.get("tag") != "—":
        return f"| `{e['tag']}` | {e['error']} | — |"
    if e.get("error"):
        return f"| — | {e['error']} | — |"
    return (f"| `{e['tag']}` | `{e['module']}` | CRITICAL={e['critical']} · HIGH={e['high']}"
            + (" ⚠ résultats non probants tant que non corrigé" if e["critical"] else "") + " |")


def integrity_lines(runs: List[Dict[str, Any]]) -> List[str]:
    """Lignes Markdown du scan d'intégrité (compatibilité : rendues depuis integrity_scan())."""
    return [_integrity_row(e) for e in integrity_scan(runs)]


def run_provenance(run: Dict[str, Any]) -> Dict[str, Any]:
    """Résumé de provenance d'un run (verified=False : méta sans empreinte, arbre sale, code modifié en cours de run)."""
    m = run["meta"]
    p = m.get("provenance") or {}
    code_changes = [h for h in (m.get("provenance_history") or []) if h.get("kind") == "code_change"]
    if not p:
        return {"known": False, "verified": False, "git_sha": m.get("git_sha"), "git_dirty": None, "diff_sha256": None,
                "engine": None, "engine_sha256": None, "engine_version": None, "dirty_artifacts": False,
                "code_changes": 0, "issue": "méta sans empreinte de provenance, antérieure au 2026-10-24"}
    eng = p.get("engine") or {}
    dirty = p.get("git_dirty")
    issue = None
    if dirty is None:
        issue = "état git inconnu"
    elif dirty:
        issue = "arbre sale (diff tracé dans code_diff.patch)" if p.get("dirty_artifacts") else "arbre sale"
    elif code_changes:
        issue = f"code modifié en cours de run ({len(code_changes)} reprise(s) --allow-code-change)"
    version = eng.get("version")
    return {"known": True, "verified": issue is None, "git_sha": p.get("git_sha_short") or m.get("git_sha"),
            "git_dirty": dirty, "diff_sha256": p.get("diff_sha256"), "engine": eng.get("name"),
            "engine_sha256": eng.get("sha256"), "engine_version": str(version).splitlines()[0] if version else None,
            "dirty_artifacts": bool(p.get("dirty_artifacts")), "code_changes": len(code_changes), "issue": issue}


def declared_latency_share(run: Dict[str, Any]) -> Tuple[int, int]:
    """(réponses dont la latence est DÉCLARÉE par l'architecture — measured_sequential_latency_s —, total)."""
    n = tot = 0
    for r in run["responses"].values():
        tot += 1
        src = r.get("latency_source")
        if src == "declared" or (src is None and (r.get("arch_metadata") or {}).get("measured_sequential_latency_s") is not None):
            n += 1
    return n, tot


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(L.REPO_ROOT))
    except ValueError:
        return str(p)


def _dated(path: Path) -> Path:
    """Convention du dépôt (v2, 2026-10-04) : YYYY-MM-DD_HHMM_<sujet>.<ext> (préfixe ajouté s'il manque)."""
    if re.match(r"^\d{4}-\d{2}-\d{2}_\d{4}_", path.name):
        return path
    stem = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", path.name)
    dated = path.with_name(f"{dt.datetime.now():%Y-%m-%d_%H%M}_{stem}")
    print(f"ℹ Nom préfixé par la date et l'heure (convention YYYY-MM-DD_HHMM_<sujet>) : {path.name} → {dated.name}")
    return dated


def _journal_module():
    if str(JOURNAL_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(JOURNAL_SCRIPTS))
    import research_journal  # type: ignore
    return research_journal


# --------------------------------------------------------------------------------------
# « Ce qui n'est pas prouvé » (généré depuis le dict de données)
# --------------------------------------------------------------------------------------
def not_proven_global(d: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    sig = d["sigma"]
    if d["candidates"]:
        if sig["source"] == "unmeasured":
            out.append("σ non mesuré (valeur par défaut 1.00) : seuil d'ADOPT non calibré ; fournir `--noise` "
                       "(runs A/A répétés de la baseline).")
        elif sig["source"] == "imposed":
            out.append(f"σ imposé (`--sigma {sig['forced']:g}`), non mesuré par A/A : aucune décision ADOPT possible.")
        elif sig.get("transposed"):
            out.append("σ mesuré sur une autre cible que la baseline (transposition) : bruit supposé comparable, "
                       "non vérifié.")
    cont = d["contamination"]
    if cont["contaminated"]:
        out.append(f"Suite `{d['suite']}` contaminée ({cont['reason']}) : diagnostic seulement, pas une preuve.")
    if d["candidates"] and is_dev_suite(d["suite"]):
        out.append(f"Résultat sur la partition dev (`{d['suite']}`) uniquement : aucune confirmation hors échantillon "
                   "(holdout scellé `pholdout_v4_60` / `pholdout_v4_all`, un seul run par hypothèse) à ce stade.")
    if d["judge_mismatch_runs"]:
        out.append("Comparaison forcée entre juges différents (`--allow-judge-mismatch`) : non probante ("
                   + ", ".join(f"`{r}`" for r in d["judge_mismatch_runs"]) + ").")
    if d["valid_only"]:
        out.append("Mode `--valid-only` : échecs du système exclus (biais de survivance possible).")
    if d["suite_mismatch_runs"]:
        out.append("Suites différentes de la baseline pour " + ", ".join(f"`{r}`" for r in d["suite_mismatch_runs"])
                   + " : seules les paires communes comptent.")
    bad = [r for r in d["runs"] if not r["provenance"]["verified"]]
    if bad:
        out.append("Provenance du code non vérifiable pour : " + " ; ".join(
            f"`{r['run_id']}` ({r['provenance']['issue']})" for r in bad) + ".")
    decl = [r for r in d["runs"] if r["role"] != "noise" and r["declared_latency"]["n"]]
    if decl:
        out.append("Latences déclarées par l'architecture (`measured_sequential_latency_s`, rejeu possible), non "
                   "chronométrées par le harnais : " + ", ".join(
                       f"`{r['run_id']}` ({r['declared_latency']['n']}/{r['declared_latency']['total']})" for r in decl)
                   + " → ΔLatence et ΔObjectif reposent sur ces déclarations.")
    crit = [e["tag"] for e in d["integrity"] if e.get("critical")]
    if crit:
        out.append("Constats CRITICAL du scan anti-fuite : " + ", ".join(f"`{t}`" for t in crit) + " → non probant.")
    return out


def not_proven_candidate(c: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if c["status"] != "adopted":
        out.append(f"`{c['run_id']}` : aucun gain établi ({c['decision']}).")
    elif "provisoire" in c["decision"]:
        out.append(f"`{c['run_id']}` : ADOPT provisoire (dev), non confirmé sur holdout scellé.")
    if c["n"] < MIN_PAIRS_POWER:
        out.append(f"`{c['run_id']}` : n = {c['n']} paires (< {MIN_PAIRS_POWER}) : puissance limitée, IC larges.")
    if "régression de qualité" in c["decision"]:
        out.append(f"`{c['run_id']}` : régression de qualité (ΔQ < −σ) ; un gain d'objectif éventuel vient de la latence "
                   "ou de la longueur.")
    return out


# --------------------------------------------------------------------------------------
# Rendu Markdown (exclusivement depuis le dict de données)
# --------------------------------------------------------------------------------------
def _ci(ci: List[Optional[float]], sep: str = ", ") -> str:
    lo, hi = (list(ci) + [None, None])[:2]
    return f"[{_fmt(lo)}{sep}{_fmt(hi)}]"


def render_markdown(d: Dict[str, Any]) -> str:
    lines: List[str] = [f"# 📊 {d['title']}\n", f"**Date**: {d['generated_at']}\n", "## Synthèse (1 page)\n",
                        d["verdict_line"] + "\n"]
    sig = d["sigma"]
    if d["candidates"]:
        lines.append("| Candidat | Décision | ΔQ [IC95] | ΔObjectif [IC95] | ΔLat (s) | n | σ (source) |")
        lines.append("|---|---|:---:|:---:|:---:|:---:|:---:|")
        for c in d["candidates"]:
            lines.append(f"| `{c['run_id']}` ({c['target']}) | **{c['decision']}** | {_fmt(c['dq'], sign=True)} "
                         f"{_ci(c['ci_q'], ' ; ')} | {_fmt(c['dc'], sign=True)} {_ci(c['ci_c'], ' ; ')} | "
                         f"{_fmt(c['dl'], sign=True)} | {c['n']} | {c['sigma']:.2f} ({SIGMA_SOURCE_LABEL[c['sigma_source']]}) |")
        lines.append("")
    elif d["noise"] and d["noise"].get("s_aa") is not None:
        sb = d["noise"]["sigma_by_n"]
        lines.append("| s_AA (pt/item) | Biais | σ(42) | σ(92) | σ(808) | Paires A/A |")
        lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|")
        lines.append(f"| {d['noise']['s_aa']:.2f} | {d['noise']['bias']:.2f} | {sb['42']:.2f} | {sb['92']:.2f} | "
                     f"{sb['808']:.2f} | {len(d['noise']['pairs'])} |\n")
    lines.append("### Ce qui n'est pas prouvé\n")
    items = [x for c in d["candidates"] for x in c["not_proven"]] + d["not_proven_global"]
    if items:
        lines.extend(f"- {x}" for x in items)
    else:
        lines.append("- Aucune réserve détectée automatiquement (σ mesuré, suite non contaminée hors dev, n ≥ "
                     f"{MIN_PAIRS_POWER}, provenance vérifiée) ; les limites du protocole (juge unique, suite unique) "
                     "restent à discuter.")
    lines.append("")
    lines.append(f"> Tables rendues depuis le dict de données de ce rapport : "
                 f"`{d['json_path'] or 'JSON non écrit (ni --report ni --json)'}`.\n")
    lines.append(f"> Harnais : `moa-bench-harness` · objectif : `{d['objective']}` · base de coût : `{d['cost_basis']}` · "
                 f"σ_noise : {sig['note']} · égalité si |ΔQ| ≤ {d['tie_margin']} · appariement : "
                 f"{'valides uniquement' if d['valid_only'] else 'intention de traiter (échec système = 0)'}"
                 f"{' · Holm sur ' + str(len(d['candidates'])) + ' candidats' if len(d['candidates']) > 1 else ''}\n")
    for w in d["warnings"]:
        lines.append(f"> [!WARNING]\n> {w}\n")

    nz = d["noise"]
    if nz and nz.get("pairs"):
        lines.append("## Bruit A/A (σ_noise)\n")
        lines.append("| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |")
        lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for q in nz["pairs"]:
            lines.append(f"| `{q['a']}` ↔ `{q['b']}` | {q['n']} | {q['dq']:+.2f} | {q['dc']:+.2f} | {q['dl']:+.2f} | "
                         f"{q['sd_c']:.2f} | {q['sd_q']:.2f} | {q['sd_l']:.2f} | {q['bias']:.2f} |")
        lines.append(f"\n**Poolé** : s_AA objectif = {nz['s_aa']:.2f}, qualité = {nz['s_q']:.2f}, latence = {nz['s_l']:.2f} s ; "
                     f"biais systématique max = {nz['bias']:.2f}.\n")
        lines.append("| Taille de suite n | 42 | 92 | 120 | 408 | 808 |")
        lines.append("|---|:---:|:---:|:---:|:---:|:---:|")
        lines.append("| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | "
                     + " | ".join(f"{nz['sigma_by_n'][str(n)]:.2f}" for n in (42, 92, 120, 408, 808)) + " |\n")

    lines.append("## Classement\n")
    lines.append(f"| Run | Cible | n valides/total | Qualité ITT | Objectif décision (`{d['objective']}`) ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |")
    lines.append("|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for r in d["runs"]:
        if r["role"] == "noise":
            continue
        s = r["summary"]
        lines.append(f"| `{r['run_id']}` | {r['target']} | {s['n_valid']}/{s['n_total']} | {_fmt(s['itt_quality_mean'])} | "
                     f"**{_fmt(s['itt_composite_mean'])}** | {_fmt(s['itt_composite_category_mean'])} | {_fmt(s['itt_composite_uniform_mean'])} | {_fmt(s['latency_mean'])} | "
                     f"{_fmt(s['latency_p50'])} | {_fmt(s['latency_p90'])} | {_fmt(s['words_mean'], 0)} | {_fmt(s['gen_tokens_mean'], 0)} | "
                     f"{_fmt(s['llm_calls_mean'], 1)} | {s['n_judge_fallback']}/{s['n_backend_fallback']}/{s['n_errors']} |")

    if d["candidates"]:
        lines.append("\n## Décisions appariées\n")
        lines.append("| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | p Holm | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |")
        lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|")
        for c in d["candidates"]:
            lines.append(f"| `{c['run_id']}` ({c['target']}) | {c['n']} | {_fmt(c['dq'], sign=True)} {_ci(c['ci_q'])} | "
                         f"{_fmt(c['dc'], sign=True)} {_ci(c['ci_c'])} | {c['sigma']:.2f} | {_fmt(c['p'], 4)} | {_fmt(c['p_holm'], 4)} | "
                         f"{_fmt(c['dl'], sign=True)} | {_fmt(c['fail_base'], 1)}→{_fmt(c['fail_cand'], 1)} | "
                         f"{c['wins']}/{c['ties']}/{c['losses']} | **{c['decision']}** |")

    if d["categories"]:
        lines.append("\n## Meilleure cible par catégorie de complexité (descriptif, sans test statistique)\n")
        lines.append("| Catégorie | SLA cible | Poids ($w_{\\text{lat}}$, $w_{\\text{cost}}$) | $n$ | Meilleur objectif | Objectif | Qualité | Latence | 2e (Objectif) |")
        lines.append("|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|")
        for e in d["categories"]:
            b = e["best"]
            second = f"`{e['second']['run_id']}` ({e['second']['objective']:.2f})" if e["second"] else "—"
            lines.append(f"| **`{e['category']}`** | $\\le {e['sla_s']:.0f}\\text{{ s}}$ | `{e['w_latency']:.2f}/s`, "
                         f"`{e['w_cost']:.3f}/mot` | {e['n']} | `{b['run_id']}` (`{b['target']}`) | {b['objective']:.2f} | "
                         f"{_fmt(b['quality'])} | {_fmt(b['latency'])} s | {second} |")
    if d["cofailure"]:
        lines.append("\n## 🔗 Niveau de co-défaillance $\\beta(70)$, corrélation $\\rho$ et plafond Oracle par catégorie\n")
        lines.append("| Catégorie | $n$ | Co-défaillance $\\beta(70)$ | $\\beta_{\\text{indép}}$ théorique | Corrélation $\\bar{\\rho}_{\\text{err}}$ | Taille effective $n_{\\text{eff}}$ | Oracle Qualité $\\max(Q)$ | Oracle Objectif $\\max(\\text{Obj})$ |")
        lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for cat, st in d["cofailure"].items():
            lines.append(f"| **`{cat}`** | {st['n']} | **{st['beta_pct']:.2f} %** ({st['beta_count']}/{st['n']}) | "
                         f"{st['beta_indep_pct']:.2f} % | {st['rho_mean']:.3f} | **{st['n_eff']:.2f}** | "
                         f"**{st['oracle_quality']:.2f}** | **{st['oracle_objective']:.2f}** |")

    if d["integrity"]:
        lines.append("\n## Intégrité (scan anti-fuite `moa-scientific-rigor`)\n")
        lines.append("| Architecture | Module | Constats actifs |")
        lines.append("|---|---|---|")
        lines.extend(_integrity_row(e) for e in d["integrity"])

    for c in d["candidates"]:
        lines.append(f"\n### {c['target']} — détail\n")
        lines.append("ΔQ par sous-dataset : " + ", ".join(f"`{k}` {v[0]:+.1f} (n={v[1]})" for k, v in c["per_ds"].items()) + "\n")
        lines.append("Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :\n")
        lines.append("<!-- report-lint: off -->")
        lines.append("| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |")
        lines.append("|---|:---:|:---:|---|")
        for w in c["worst"]:
            lines.append(f"| `{w['id']}` | {w['q_base']:.0f} → {w['q_cand']:.0f} | {w['lat_base']:.1f} → {w['lat_cand']:.1f} | {w['critique']} |")
        if not c["worst"]:
            lines.append("| — | aucune régression | | |")
        lines.append("<!-- report-lint: on -->")
        lines.append("\nMeilleurs gains : " + (", ".join(f"`{b['id']}` {b['q_base']:.0f}→{b['q_cand']:.0f}" for b in c["best"]) or "aucun") + "\n")

    lines.append("\n## Reproductibilité\n")
    for r in d["runs"]:
        pv = r["provenance"]
        prov = (f"git `{pv['git_sha']}`" + (f", diff `{str(pv['diff_sha256'])[:12]}`" if pv.get("diff_sha256") else "")
                + (f", moteur `{pv['engine']}` sha `{str(pv['engine_sha256'])[:12]}`" if pv.get("engine") else "")
                + ("" if pv["verified"] else f" ⚠ {pv['issue']}"))
        lines.append(f"- `{r['run_id']}` ({r['role']}) : cible `{r['target']}` {r['arch_kwargs'] or ''}, suite `{r['suite']}` "
                     f"(seed {r['seed']}, limit {r['limit'] or '∅'}), {prov}, hypothèse `{r['hypothesis_id'] or '∅'}` — "
                     f"données : `{r['data_dir']}`")
    return "\n".join(lines) + "\n"


def _verdict_line(d: Dict[str, Any]) -> str:
    if d["candidates"]:
        parts = [f"`{c['run_id']}` → **{c['decision']}** (ΔObjectif {_fmt(c['dc'], sign=True)} {_ci(c['ci_c'], ' ; ')}, "
                 f"ΔQ {_fmt(c['dq'], sign=True)}, n = {c['n']}, σ = {c['sigma']:.2f} {SIGMA_SOURCE_LABEL[c['sigma_source']]})"
                 for c in d["candidates"]]
        return (f"Verdict : {' ; '.join(parts)} — suite `{d['suite']}`, baseline `{d['baseline']['target']}`, "
                f"juge `{d['judge_signature']}`.")
    nz = d["noise"]
    if nz and nz.get("s_aa") is not None:
        sb = nz["sigma_by_n"]
        return (f"Bruit A/A de `{d['baseline']['target']}` (juge `{d['judge_signature']}`) sur {len(nz['pairs'])} paire(s) "
                f"de runs : s_AA = {nz['s_aa']:.2f} pt/item (composite), biais systématique {nz['bias']:.2f} → "
                f"σ_noise = {sb['42']:.2f} (n=42), {sb['92']:.2f} (n=92), {sb['808']:.2f} (n=808).")
    return f"Bruit A/A de `{d['baseline']['target']}` non estimable (moins de 2 runs ou moins de 5 items communs)."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", action="append", default=[])
    ap.add_argument("--noise", action="append", default=[],
                    help="run répété de la baseline (même cible et réglage ; répétable ; suite libre) pour mesurer σ_noise")
    ap.add_argument("--sigma", type=float, default=None, help="σ_noise imposé (prioritaire sur --noise ; à justifier ; "
                                                               "interdit ADOPT : « INCONCLUSIVE (σ imposé) »)")
    ap.add_argument("--judge-sig", default=None, help="Signature de juge imposée (sinon celle du run)")
    ap.add_argument("--cost-basis", choices=["words", "tokens"], default="words")
    ap.add_argument("--objective", choices=list(L.OBJECTIVE_MODES), default="category",
                    help="category (défaut) : poids de latence et de longueur adaptés à la complexité de la tâche ; uniform : ancien 0.80/s et 0.02/mot ; "
                         "quality20 : Q − latence/20 s, sans pénalité de longueur (qualité d'abord)")
    ap.add_argument("--report", default=None, help="Chemin .md (dans output/) ; JSON des données écrit à côté ; lance build_rapport_index.py")
    ap.add_argument("--json", default=None, help="Chemin du JSON de données (défaut : même nom que --report, .json)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--no-index", action="store_true")
    ap.add_argument("--valid-only", action="store_true", help="ancien mode : paires valides des deux côtés (biais de survivance)")
    ap.add_argument("--allow-judge-mismatch", action="store_true", help="déconseillé : comparer des scores de juges différents")
    ap.add_argument("--no-integrity", action="store_true", help="ne pas lancer le scan anti-fuite des architectures")
    ap.add_argument("--decide", default=None, metavar="H-ID",
                    help="journaliser la décision (champs calculés) pour l'hypothèse H-… du journal de recherche")
    ap.add_argument("--decide-candidate", default=None, metavar="RUN",
                    help="candidat dont la décision est journalisée (obligatoire si plusieurs --candidate)")
    ap.add_argument("--journal", default=None, help="journal de recherche (défaut : output/research/journal.jsonl "
                                                    "ou $MOA_RESEARCH_JOURNAL)")
    a = ap.parse_args()
    if not a.candidate and not a.noise:
        ap.error("fournir au moins un --candidate (comparaison) ou un --noise (rapport de bruit A/A)")
    RJ = None
    journal = Path(a.journal) if a.journal else None
    if a.decide:
        if not a.candidate:
            ap.error("--decide exige au moins un --candidate")
        if len(a.candidate) > 1 and not a.decide_candidate:
            ap.error("--decide avec plusieurs candidats : préciser --decide-candidate RUN")
        RJ = _journal_module()
        if not RJ.hypothesis_exists(a.decide, journal):
            print(f"ERREUR : {a.decide} absente du journal de recherche ({RJ.journal_path(journal)}) : "
                  "`research_journal.py add …` avant de décider.", file=sys.stderr)
            return 1

    base = L.load_run(a.baseline, a.judge_sig)
    base_rows = L.rows_for_run(base, a.cost_basis, a.objective)
    sig = base["judge_sig"]
    suite = str(base["meta"].get("suite") or "")
    warnings: List[str] = []

    # ---- Bruit A/A (σ_noise) ----
    nm: Optional[Dict[str, Any]] = None
    noise_runs: List[tuple] = []
    transposed = False
    if a.noise:
        pool = []
        for nid in a.noise:
            nr = L.load_run(nid, sig)
            if nr["judge_sig"] != sig or sig not in (nr.get("judge_sigs") or []):
                print(f"ERREUR : juge différent pour le run de bruit {nr['run_id']} (requis : {sig}).", file=sys.stderr)
                return 1
            noise_runs.append((nr, L.rows_for_run(nr, a.cost_basis, a.objective)))
        ref_key = _target_key(noise_runs[0][0])
        for nr, _ in noise_runs:
            if _target_key(nr) != ref_key:
                print(f"ERREUR : les runs de bruit doivent avoir la même cible et le même réglage ({nr['run_id']} : "
                      f"{_target_key(nr)} ≠ {ref_key}).", file=sys.stderr)
                return 1
        if _target_key(base) == ref_key:
            pool.append((base, base_rows))
        else:
            transposed = True
            warnings.append(f"Runs de bruit sur une cible différente de la baseline ({ref_key[0]} ≠ {base['meta'].get('target')}) : "
                            "σ appliqué par transposition (hypothèse : bruit comparable).")
        pool.extend(noise_runs)
        nm = noise_model(pool, a.valid_only, suite)
        if nm["s_aa"] is None:
            warnings.append("Bruit A/A non estimable (moins de 2 runs ou moins de 5 items communs) : σ = 1.0.")
    sigma_source = sigma_source_for(a.sigma, nm)

    def sigma_note_for(n: int) -> str:
        if a.sigma is not None:
            return f"imposé = {a.sigma:.2f} (--sigma)"
        if not nm or nm.get("s_aa") is None:
            return "NON MESURÉ (défaut 1.0 — fournir --noise)"
        return (f"mesuré A/A = max(1, {nm['s_aa']:.1f}·√(2/π)/√{n} + biais {nm['bias']:.2f}"
                + (f", |Δ| observé même suite {nm['observed_same_suite']:.2f}" if nm.get("observed_same_suite") is not None else "")
                + f") = {sigma_for(nm, n, None):.2f}")

    all_runs = [(base, base_rows)]
    mismatched: List[str] = []
    suite_mismatch: List[str] = []
    for cid in a.candidate:
        cr = L.load_run(cid, sig)
        if cr["judge_sig"] != sig or sig not in (cr.get("judge_sigs") or []):
            msg = (f"Juge différent pour {cr['run_id']} (disponibles : {cr.get('judge_sigs')} ; requis : {sig}) : "
                   f"re-juger ce run avec le même juge (`moa_bench.py judge`).")
            if not a.allow_judge_mismatch:
                print(f"ERREUR : {msg}", file=sys.stderr)
                return 1
            mismatched.append(cr["run_id"])
            warnings.append(msg + " (comparaison forcée : NON PROBANTE)")
        if cr["meta"].get("suite") != base["meta"].get("suite"):
            suite_mismatch.append(cr["run_id"])
            warnings.append(f"Suite différente pour {cr['run_id']} ({cr['meta'].get('suite')} ≠ {base['meta'].get('suite')}) : seules les paires communes comptent.")
        all_runs.append((cr, L.rows_for_run(cr, a.cost_basis, a.objective)))

    cont = contamination(suite)
    if cont["contaminated"]:
        if cont["category"] == "holdout_reused":
            warnings.append(f"Suite `{suite}` CONTAMINÉE : {cont['reason']}. Résultat de diagnostic seulement — "
                            "confirmer sur `pholdout_v4_60` / `pholdout_v4_all` (scellés).")
        else:
            warnings.append(f"Suite `{suite}` contient des items canoniques sur lesquels le code du dépôt a été réglé "
                            "(contaminés) : résultat indicatif — confirmer sur `holdout60`/`holdout120`.")
    if a.valid_only:
        warnings.append("Mode `--valid-only` : les échecs du système sont exclus (biais de survivance possible).")

    pairs = [(cr, paired(base_rows, rows, a.valid_only)) for cr, rows in all_runs[1:]]
    holm_flags = L.holm([p["p_c"] for _, p in pairs]) if len(pairs) > 1 else [True] * len(pairs)
    p_holm = holm_adjusted([p["p_c"] for _, p in pairs]) if len(pairs) > 1 else [p["p_c"] for _, p in pairs]
    candidates: List[Dict[str, Any]] = []
    for (cr, p), hk, ph in zip(pairs, holm_flags, p_holm):
        s_c = sigma_for(nm, p["n"], a.sigma)
        dcs = decide(p, s_c, holm_ok=hk, suite=suite, sigma_source=sigma_source)
        c = {
            "run_id": cr["run_id"], "target": cr["meta"].get("target"), "suite": cr["meta"].get("suite"),
            "n": p["n"], "dq": p["dq"], "ci_q": list(p["ci_q"]), "dc": p["dc"], "ci_c": list(p["ci_c"]), "dl": p["dl"],
            "p": p["p_c"], "p_holm": ph, "holm_significant": bool(hk), "sigma": round(s_c, 4),
            "sigma_source": sigma_source, "decision": dcs, "status": status_of(dcs),
            "fail_base": p["fail_base"], "fail_cand": p["fail_cand"],
            "wins": p["wins"], "ties": p["ties"], "losses": p["losses"],
            "per_ds": {k: [v[0], v[1]] for k, v in p["per_ds"].items()},
            "worst": [{"id": i, "q_base": b["quality"], "q_cand": c_["quality"], "lat_base": b["latency_s"],
                       "lat_cand": c_["latency_s"],
                       "critique": (c_.get("critique") or "").replace("|", "/").replace("\n", " ")[:160]}
                      for i, b, c_ in p["worst"]],
            "best": [{"id": i, "q_base": b["quality"], "q_cand": c_["quality"]} for i, b, c_ in p["best"]],
        }
        c["not_proven"] = not_proven_candidate(c)
        candidates.append(c)

    n_ref = pairs[0][1]["n"] if pairs else len(base_rows)
    sigma = sigma_for(nm, n_ref, a.sigma)

    run_entries: List[Dict[str, Any]] = []
    seen = set()
    roles = [("baseline", base, base_rows)] + [("candidate", cr, rows) for cr, rows in all_runs[1:]] \
        + [("noise", nr, rows) for nr, rows in noise_runs]
    for role, run, rows in roles:
        if run["run_id"] in seen:
            continue
        seen.add(run["run_id"])
        m = run["meta"]
        n_decl, n_tot = declared_latency_share(run)
        run_entries.append({
            "run_id": run["run_id"], "role": role, "target": m.get("target"), "suite": m.get("suite"),
            "seed": m.get("seed"), "limit": m.get("limit"), "hypothesis_id": m.get("hypothesis_id"),
            "arch_kwargs": (m.get("target_details") or {}).get("arch_kwargs") or {},
            "judge_sigs": run.get("judge_sigs"), "data_dir": _rel(run["dir"]),
            "summary": L.summarize(rows), "provenance": run_provenance(run),
            "declared_latency": {"n": n_decl, "total": n_tot},
        })

    categories: List[Dict[str, Any]] = []
    cofailure: Dict[str, Any] = {}
    if len(all_runs) > 1:
        summaries = [(run["run_id"], run["meta"].get("target"), L.summarize(rows)) for run, rows in all_runs]
        for cat, spec in L.TASK_OBJECTIVE_SPECS.items():
            cat_ranks = []
            for rid, tgt, s in summaries:
                pc = (s.get("per_category") or {}).get(cat)
                if pc and pc.get("itt_composite_category_mean") is not None:
                    cat_ranks.append((pc["itt_composite_category_mean"], rid, tgt, pc["itt_quality_mean"], pc["latency_mean"], pc["n"]))
            if not cat_ranks:
                continue
            cat_ranks.sort(key=lambda t: (t[0], t[1]), reverse=True)
            best_obj, best_rid, best_tgt, best_q, best_lat, cat_n = cat_ranks[0]
            categories.append({
                "category": cat, "sla_s": spec["sla_s"], "w_latency": spec["w_latency"], "w_cost": spec["w_cost"], "n": cat_n,
                "best": {"run_id": best_rid, "target": best_tgt, "objective": best_obj, "quality": best_q, "latency": best_lat},
                "second": ({"run_id": cat_ranks[1][1], "objective": cat_ranks[1][0]} if len(cat_ranks) > 1 else None),
            })
        cofailure = L.cofailure_by_category([(run["run_id"], rows) for run, rows in all_runs], tau=70.0)

    # ---- Chemins de sortie (connus avant le rendu : le rapport cite son JSON) ----
    rp: Optional[Path] = None
    jp: Optional[Path] = None
    if a.report:
        rp = Path(a.report)
        if not rp.is_absolute():
            rp = L.REPO_ROOT / rp
        rp = _dated(rp)
        jp = rp.with_suffix(".json")
    if a.json:
        jp = Path(a.json)
        if not jp.is_absolute():
            jp = L.REPO_ROOT / jp
        jp = _dated(jp)

    if candidates:
        title = a.title or f"Comparaison MoA — {base['meta'].get('target')} vs {len(candidates)} candidat(s)"
    else:
        title = a.title or f"Bruit A/A (σ_noise) — {base['meta'].get('target')}"
    data: Dict[str, Any] = {
        "schema": "compare_runs/v1", "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "title": title,
        "suite": suite, "baseline": {"run_id": base["run_id"], "target": base["meta"].get("target")},
        "noise_runs": [nr["run_id"] for nr, _ in noise_runs], "judge_signature": sig,
        "objective": a.objective, "cost_basis": a.cost_basis, "valid_only": bool(a.valid_only), "tie_margin": TIE_MARGIN,
        "allow_judge_mismatch": bool(a.allow_judge_mismatch), "judge_mismatch_runs": mismatched,
        "suite_mismatch_runs": suite_mismatch, "contamination": cont,
        "sigma": {"source": sigma_source, "value_ref": round(sigma, 4), "n_ref": n_ref, "note": sigma_note_for(n_ref),
                  "forced": a.sigma, "transposed": transposed},
        "noise": None if not nm else {
            "pairs": nm["pairs"], "s_aa": nm.get("s_aa"), "s_q": nm.get("s_q"), "s_l": nm.get("s_l"),
            "bias": nm.get("bias"), "observed_same_suite": nm.get("observed_same_suite"),
            "observed_same_suite_n": nm.get("observed_same_suite_n"),
            "sigma_by_n": {str(n): round(sigma_for(nm, n, None), 4) for n in (42, 92, 120, 408, 808)},
        },
        "runs": run_entries, "candidates": candidates, "categories": categories, "cofailure": cofailure,
        "integrity": [] if a.no_integrity else integrity_scan([r for r, _ in all_runs]),
        "warnings": warnings,
        "report_path": _rel(rp) if rp else None, "json_path": _rel(jp) if jp else None,
    }
    data["not_proven_global"] = not_proven_global(data)
    data["verdict_line"] = _verdict_line(data)
    md = render_markdown(data)
    hits = report_lint.lint_text(md)
    data["lint"] = {"n": len(hits), "hits": hits}
    print(md)
    if hits:
        print(f"⚠ report_lint : {len(hits)} formulation(s) à revoir dans le rapport (avertissement) :")
        for line in report_lint.format_hits(hits):
            print(f"  {line}")

    if rp:
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(md, encoding="utf-8")
        print(f"✓ Rapport écrit : {rp}")
    if jp:
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"✓ Données JSON : {jp}")
    if rp and not a.no_index:
        subprocess.run([str(L.REPO_ROOT / ".venv" / "bin" / "python"), "build_rapport_index.py"], cwd=L.REPO_ROOT, check=False)
        idx = (L.REPO_ROOT / "_rapport_index.md").read_text(encoding="utf-8")
        print("✓ Indexé dans _rapport_index.md" if rp.name in idx else "⚠ Rapport absent de _rapport_index.md : vérifier build_rapport_index.py")

    if a.decide and RJ is not None:
        want = a.decide_candidate
        pick = [c for c in candidates if not want or want in (c["run_id"], c["target"])]
        if not pick:
            print(f"ERREUR : --decide-candidate {want} absent des candidats {[c['run_id'] for c in candidates]}.", file=sys.stderr)
            return 1
        rec = RJ.decision_record_from_compare(data, pick[0], source_path=jp if jp else None)
        try:
            RJ.append_decision(a.decide, rec, journal)
        except (KeyError, ValueError) as e:
            print(f"ERREUR journal : {e}", file=sys.stderr)
            return 1
        print(f"✓ Décision journalisée : {a.decide} → {rec['status']} ({rec['decision']} ; σ {rec['sigma']:.2f} "
              f"{rec['sigma_source']}) dans {RJ.journal_path(journal)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
