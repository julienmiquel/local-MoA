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
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moa_lab as L  # noqa: E402

TIE_MARGIN = 2.0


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


def decide(p: Dict[str, Any], sigma: float, holm_ok: bool = True, suite: str = "") -> str:
    if p["n"] < 5 or p["dc"] is None:
        return "INCONCLUSIVE (trop peu de paires valides)"
    lo, hi = p["ci_c"]
    if p["dc"] > sigma and lo is not None and lo > 0:
        verdict = "ADOPT"
        if not holm_ok:
            verdict = "INCONCLUSIVE (non significatif après correction de Holm)"
        elif (p.get("fail_cand") or 0) > (p.get("fail_base") or 0) + 5:
            verdict = "INCONCLUSIVE (taux d'échec candidat > baseline + 5 pts)"
        elif suite.startswith("dev"):
            verdict = "ADOPT (provisoire, dev) → confirmer sur holdout*"
    elif p["dc"] <= 0 or (hi is not None and hi < 0):
        verdict = "REJECT"
    else:
        verdict = "INCONCLUSIVE → agrandir la suite"
    if p["dq"] is not None and p["dq"] < -sigma:
        verdict += " ⚠ régression de qualité"
    return verdict


CONTAMINATED_SUITES = {"canonical8", "strat50", "strat100", "s408", "s808", "smoke5"}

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


def integrity_lines(runs: List[Dict[str, Any]]) -> List[str]:
    """Scan statique (skill moa-scientific-rigor) des modules des architectures comparées."""
    out: List[str] = []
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
                out.append(f"| `{tag}` | module introuvable | — |")
                continue
            fs = [x for x in leak_scan.run_scan([str(f)]) if not x.suppressed]
            c = sum(x.severity == "CRITICAL" for x in fs)
            h = sum(x.severity == "HIGH" for x in fs)
            out.append(f"| `{tag}` | `{f.relative_to(L.REPO_ROOT)}` | CRITICAL={c} · HIGH={h}"
                       + (" ⚠ résultats non probants tant que non corrigé" if c else "") + " |")
    except Exception as e:  # pragma: no cover
        out.append(f"| — | scan impossible : {e} | — |")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", action="append", default=[])
    ap.add_argument("--noise", action="append", default=[],
                    help="run répété de la baseline (même cible et réglage ; répétable ; suite libre) pour mesurer σ_noise")
    ap.add_argument("--sigma", type=float, default=None, help="σ_noise imposé (prioritaire sur --noise ; à justifier)")
    ap.add_argument("--judge-sig", default=None, help="Signature de juge imposée (sinon celle du run)")
    ap.add_argument("--cost-basis", choices=["words", "tokens"], default="words")
    ap.add_argument("--objective", choices=["category", "uniform"], default="category",
                    help="category (défaut) : poids de latence et de longueur adaptés à la complexité de la tâche ; uniform : ancien 0.80/s et 0.02/mot")
    ap.add_argument("--report", default=None, help="Chemin .md (dans output/) ; lance build_rapport_index.py")
    ap.add_argument("--title", default=None)
    ap.add_argument("--no-index", action="store_true")
    ap.add_argument("--valid-only", action="store_true", help="ancien mode : paires valides des deux côtés (biais de survivance)")
    ap.add_argument("--allow-judge-mismatch", action="store_true", help="déconseillé : comparer des scores de juges différents")
    ap.add_argument("--no-integrity", action="store_true", help="ne pas lancer le scan anti-fuite des architectures")
    a = ap.parse_args()
    if not a.candidate and not a.noise:
        ap.error("fournir au moins un --candidate (comparaison) ou un --noise (rapport de bruit A/A)")

    base = L.load_run(a.baseline, a.judge_sig)
    base_rows = L.rows_for_run(base, a.cost_basis, a.objective)
    sig = base["judge_sig"]
    suite = str(base["meta"].get("suite") or "")
    warnings: List[str] = []

    # ---- Bruit A/A (σ_noise) ----
    nm: Optional[Dict[str, Any]] = None
    if a.noise:
        pool = []
        noise_runs = []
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
            warnings.append(f"Runs de bruit sur une cible différente de la baseline ({ref_key[0]} ≠ {base['meta'].get('target')}) : "
                            "σ appliqué par transposition (hypothèse : bruit comparable).")
        pool.extend(noise_runs)
        nm = noise_model(pool, a.valid_only, suite)
        if nm["s_aa"] is None:
            warnings.append("Bruit A/A non estimable (moins de 2 runs ou moins de 5 items communs) : σ = 1.0.")

    def sigma_note_for(n: int) -> str:
        if a.sigma is not None:
            return f"imposé = {a.sigma:.2f} (--sigma)"
        if not nm or nm.get("s_aa") is None:
            return "NON MESURÉ (défaut 1.0 — fournir --noise)"
        return (f"mesuré A/A = max(1, {nm['s_aa']:.1f}·√(2/π)/√{n} + biais {nm['bias']:.2f}"
                + (f", |Δ| observé même suite {nm['observed_same_suite']:.2f}" if nm.get("observed_same_suite") is not None else "")
                + f") = {sigma_for(nm, n, None):.2f}")

    all_runs = [(base, base_rows)]
    for cid in a.candidate:
        cr = L.load_run(cid, sig)
        if cr["judge_sig"] != sig or sig not in (cr.get("judge_sigs") or []):
            msg = (f"Juge différent pour {cr['run_id']} (disponibles : {cr.get('judge_sigs')} ; requis : {sig}) : "
                   f"re-juger ce run avec le même juge (`moa_bench.py judge`).")
            if not a.allow_judge_mismatch:
                print(f"ERREUR : {msg}", file=sys.stderr)
                return 1
            warnings.append(msg + " (comparaison forcée : NON PROBANTE)")
        if cr["meta"].get("suite") != base["meta"].get("suite"):
            warnings.append(f"Suite différente pour {cr['run_id']} ({cr['meta'].get('suite')} ≠ {base['meta'].get('suite')}) : seules les paires communes comptent.")
        all_runs.append((cr, L.rows_for_run(cr, a.cost_basis, a.objective)))

    today = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines: List[str] = []
    results = []
    if suite in CONTAMINATED_SUITES:
        warnings.append(f"Suite `{suite}` contient des items canoniques sur lesquels le code du dépôt a été réglé "
                        "(contaminés) : résultat indicatif — confirmer sur `holdout60`/`holdout120`.")
    if a.valid_only:
        warnings.append("Mode `--valid-only` : les échecs du système sont exclus (biais de survivance possible).")
    pairs = [(cr, paired(base_rows, rows, a.valid_only)) for cr, rows in all_runs[1:]]
    holm_flags = L.holm([p["p_c"] for _, p in pairs]) if len(pairs) > 1 else [True] * len(pairs)
    for (cr, p), hk in zip(pairs, holm_flags):
        s_c = sigma_for(nm, p["n"], a.sigma)
        results.append((cr, p, decide(p, s_c, holm_ok=hk, suite=suite), s_c))

    n_ref = pairs[0][1]["n"] if pairs else len(base_rows)
    sigma = sigma_for(nm, n_ref, a.sigma)
    sigma_note = sigma_note_for(n_ref)
    if results:
        title = a.title or f"Comparaison MoA — {base['meta'].get('target')} vs {len(results)} candidat(s)"
    else:
        title = a.title or f"Bruit A/A (σ_noise) — {base['meta'].get('target')}"
    lines.append(f"# 📊 {title}\n")
    lines.append(f"**Date**: {today}\n")
    if results:
        head = "; ".join(f"{cr['meta'].get('target')} : ΔQ={_fmt(p['dq'], sign=True)}, ΔObjectif={_fmt(p['dc'], sign=True)} "
                         f"(n={p['n']}, σ={s_c:.2f}) → {d}" for cr, p, d, s_c in results)
        lines.append(f"Comparaison appariée sur la suite `{base['meta'].get('suite')}` contre la baseline `{base['meta'].get('target')}` "
                     f"(juge `{sig}`, objectif `{a.objective}`, σ_noise {sigma:.2f}) — {head}.\n")
    elif nm and nm.get("s_aa") is not None:
        lines.append(f"Bruit A/A de `{base['meta'].get('target')}` (juge `{sig}`) sur {len(nm['pairs'])} paire(s) de runs : "
                     f"s_AA = {nm['s_aa']:.2f} pt/item (composite), biais systématique {nm['bias']:.2f} → "
                     f"σ_noise = {sigma_for(nm, 42, None):.2f} (n=42), {sigma_for(nm, 92, None):.2f} (n=92), "
                     f"{sigma_for(nm, 808, None):.2f} (n=808).\n")
    lines.append(f"> Harnais : `moa-bench-harness` · objectif : `{a.objective}` · base de coût : `{a.cost_basis}` · σ_noise : {sigma_note} · "
                 f"égalité si |ΔQ| ≤ {TIE_MARGIN} · appariement : {'valides uniquement' if a.valid_only else 'intention de traiter (échec système = 0)'}"
                 f"{' · Holm sur ' + str(len(pairs)) + ' candidats' if len(pairs) > 1 else ''}\n")
    for w in warnings:
        lines.append(f"> [!WARNING]\n> {w}\n")

    if nm and nm.get("pairs"):
        lines.append("## Bruit A/A (σ_noise)\n")
        lines.append("| Paire A/A | Items communs | ΔQ | ΔObjectif | ΔLatence (s) | σ item objectif | σ item qualité | σ item latence | Biais |")
        lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for q in nm["pairs"]:
            lines.append(f"| `{q['a']}` ↔ `{q['b']}` | {q['n']} | {q['dq']:+.2f} | {q['dc']:+.2f} | {q['dl']:+.2f} | "
                         f"{q['sd_c']:.2f} | {q['sd_q']:.2f} | {q['sd_l']:.2f} | {q['bias']:.2f} |")
        lines.append(f"\n**Poolé** : s_AA objectif = {nm['s_aa']:.2f}, qualité = {nm['s_q']:.2f}, latence = {nm['s_l']:.2f} s ; "
                     f"biais systématique max = {nm['bias']:.2f}.\n")
        lines.append("| Taille de suite n | 42 | 92 | 120 | 408 | 808 |")
        lines.append("|---|:---:|:---:|:---:|:---:|:---:|")
        lines.append("| σ_noise(n) = max(1, s_AA·√(2/π)/√n + biais) | "
                     + " | ".join(f"{sigma_for(nm, n, None):.2f}" for n in (42, 92, 120, 408, 808)) + " |\n")

    lines.append("## Classement\n")
    lines.append("| Run | Cible | n valides/total | Qualité ITT | Objectif Cat. ITT | Composite Unif. ITT | Lat. moy (s) | p50 | p90 | Mots | Tokens gén. | Appels LLM | Replis |")
    lines.append("|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for run, rows in all_runs:
        s = L.summarize(rows)
        lines.append(f"| `{run['run_id']}` | {run['meta'].get('target')} | {s['n_valid']}/{s['n_total']} | {_fmt(s['itt_quality_mean'])} | "
                     f"**{_fmt(s['itt_composite_category_mean'])}** | {_fmt(s['itt_composite_uniform_mean'])} | {_fmt(s['latency_mean'])} | {_fmt(s['latency_p50'])} | {_fmt(s['latency_p90'])} | "
                     f"{_fmt(s['words_mean'], 0)} | {_fmt(s['gen_tokens_mean'], 0)} | {_fmt(s['llm_calls_mean'], 1)} | "
                     f"{s['n_judge_fallback']}/{s['n_backend_fallback']}/{s['n_errors']} |")

    if results:
        lines.append("\n## Décisions appariées\n")
        lines.append("| Candidat | Paires | ΔQ [IC95] | ΔObjectif [IC95] | σ_noise | p (Δ≤0) | ΔLatence (s) | Échecs base→cand (%) | V/N/D | Décision |")
        lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|")
    for cr, p, d, s_c in results:
        lines.append(f"| `{cr['run_id']}` ({cr['meta'].get('target')}) | {p['n']} | {_fmt(p['dq'], sign=True)} [{_fmt(p['ci_q'][0])}, {_fmt(p['ci_q'][1])}] | "
                     f"{_fmt(p['dc'], sign=True)} [{_fmt(p['ci_c'][0])}, {_fmt(p['ci_c'][1])}] | {s_c:.2f} | {_fmt(p['p_c'], 4)} | {_fmt(p['dl'], sign=True)} | "
                     f"{_fmt(p['fail_base'], 1)}→{_fmt(p['fail_cand'], 1)} | {p['wins']}/{p['ties']}/{p['losses']} | **{d}** |")

    if len(all_runs) > 1:
        lines.append("\n## 🏆 Architecture gagnante par catégorie de complexité de tâche\n")
        lines.append("| Catégorie | SLA cible | Poids ($w_{\\text{lat}}$, $w_{\\text{cost}}$) | $n$ | 🏆 Gagnant Catégorie | Objectif Gagnant | Qualité Gagnant | Latence Gagnant | 2e meilleur (Objectif) |")
        lines.append("|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|")
        summaries = [(run["run_id"], run["meta"].get("target"), L.summarize(rows)) for run, rows in all_runs]
        for cat, spec in L.TASK_OBJECTIVE_SPECS.items():
            cat_ranks = []
            for rid, tgt, s in summaries:
                pc = (s.get("per_category") or {}).get(cat)
                if pc and pc.get("itt_composite_category_mean") is not None:
                    cat_ranks.append((pc["itt_composite_category_mean"], rid, tgt, pc["itt_quality_mean"], pc["latency_mean"], pc["n"]))
            if not cat_ranks:
                continue
            cat_ranks.sort(reverse=True)
            best_obj, best_rid, best_tgt, best_q, best_lat, cat_n = cat_ranks[0]
            second_str = f"`{cat_ranks[1][1]}` ({cat_ranks[1][0]:.2f})" if len(cat_ranks) > 1 else "—"
            lines.append(
                f"| **`{cat}`** | $\\le {spec['sla_s']:.0f}\\text{{ s}}$ | `{spec['w_latency']:.2f}/s`, `{spec['w_cost']:.3f}/mot` | {cat_n} | "
                f"**`{best_rid}`** (`{best_tgt}`) | **{best_obj:.2f}** | {best_q:.2f} | {best_lat:.2f} s | {second_str} |"
            )

        cf = L.cofailure_by_category([(run["run_id"], rows) for run, rows in all_runs], tau=70.0)
        if cf:
            lines.append("\n## 🔗 Niveau de co-défaillance $\\beta(70)$, corrélation $\\rho$ et plafond Oracle par catégorie\n")
            lines.append("| Catégorie | $n$ | Co-défaillance $\\beta(70)$ | $\\beta_{\\text{indép}}$ théorique | Corrélation $\\bar{\\rho}_{\\text{err}}$ | Taille effective $n_{\\text{eff}}$ | Oracle Qualité $\\max(Q)$ | Oracle Objectif $\\max(\\text{Obj})$ |")
            lines.append("|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            for cat, st in cf.items():
                lines.append(
                    f"| **`{cat}`** | {st['n']} | **{st['beta_pct']:.2f} %** ({st['beta_count']}/{st['n']}) | {st['beta_indep_pct']:.2f} % | "
                    f"{st['rho_mean']:.3f} | **{st['n_eff']:.2f}** | **{st['oracle_quality']:.2f}** | **{st['oracle_objective']:.2f}** |"
                )

    if not a.no_integrity:
        il = integrity_lines([r for r, _ in all_runs])
        if il:
            lines.append("\n## Intégrité (scan anti-fuite `moa-scientific-rigor`)\n")
            lines.append("| Architecture | Module | Constats actifs |")
            lines.append("|---|---|---|")
            lines.extend(il)

    for cr, p, d, _s in results:
        lines.append(f"\n### {cr['meta'].get('target')} — détail\n")
        lines.append("ΔQ par sous-dataset : " + ", ".join(f"`{k}` {v[0]:+.1f} (n={v[1]})" for k, v in p["per_ds"].items()) + "\n")
        lines.append("Pires régressions (à analyser en priorité — étape 3 « motifs d'échec ») :\n")
        lines.append("| Item | Q base → cand | Lat. base → cand | Critique du juge (candidat) |")
        lines.append("|---|:---:|:---:|---|")
        for i, b, c in p["worst"]:
            crit = (c.get("critique") or "").replace("|", "/").replace("\n", " ")[:160]
            lines.append(f"| `{i}` | {b['quality']:.0f} → {c['quality']:.0f} | {b['latency_s']:.1f} → {c['latency_s']:.1f} | {crit} |")
        if not p["worst"]:
            lines.append("| — | aucune régression | | |")
        lines.append("\nMeilleurs gains : " + (", ".join(f"`{i}` {b['quality']:.0f}→{c['quality']:.0f}" for i, b, c in p["best"]) or "aucun") + "\n")

    lines.append("\n## Reproductibilité\n")
    repro = list(all_runs) + [(nr, None) for nr, _ in (noise_runs if a.noise else []) if nr["run_id"] != base["run_id"]]
    for run, _ in repro:
        m = run["meta"]
        lines.append(f"- `{run['run_id']}` : cible `{m.get('target')}` {m.get('target_details', {}).get('arch_kwargs') or ''}, suite `{m.get('suite')}` "
                     f"(seed {m.get('seed')}, limit {m.get('limit') or '∅'}), git `{m.get('git_sha')}`, hypothèse `{m.get('hypothesis_id') or '∅'}` — "
                     f"données : `{run['dir'].relative_to(L.REPO_ROOT) if str(run['dir']).startswith(str(L.REPO_ROOT)) else run['dir']}`")
    md = "\n".join(lines) + "\n"
    print(md)

    if a.report:
        rp = Path(a.report)
        if not rp.is_absolute():
            rp = L.REPO_ROOT / rp
        # Convention du dépôt (v2, 2026-10-04) : tout rapport commence par sa date et son heure → YYYY-MM-DD_HHMM_<sujet>.md
        if not re.match(r"^\d{4}-\d{2}-\d{2}_\d{4}_", rp.name):
            stem = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", rp.name)
            dated = rp.with_name(f"{dt.datetime.now():%Y-%m-%d_%H%M}_{stem}")
            print(f"ℹ Nom de rapport préfixé par la date et l'heure (convention YYYY-MM-DD_HHMM_<sujet>.md) : {rp.name} → {dated.name}")
            rp = dated
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(md, encoding="utf-8")
        print(f"✓ Rapport écrit : {rp}")
        if not a.no_index:
            subprocess.run([str(L.REPO_ROOT / ".venv" / "bin" / "python"), "build_rapport_index.py"], cwd=L.REPO_ROOT, check=False)
            idx = (L.REPO_ROOT / "_rapport_index.md").read_text(encoding="utf-8")
            print("✓ Indexé dans _rapport_index.md" if rp.name in idx else "⚠ Rapport absent de _rapport_index.md : vérifier build_rapport_index.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
