#!/usr/bin/env python3
"""
moa_bench.py — Harnais unique pour générer, juger et résumer un run d'architecture MoA locale.

Sous-commandes :
  run      Génère les réponses d'une cible (--arch TAG | --model NOM) sur une suite, reprise auto.
  judge    Juge (ou re-juge avec un autre juge) les réponses d'un run existant, en parallèle.
  summary  Résumé chiffré d'un run (qualité, composite, latences, replis).
  status   Liste les runs de output/moa_runs/ avec leur progression.
  suites   Liste les suites disponibles et leur taille.

Provenance (revue critique du 2026-10-24, §3.7 / §5.1) : `run` enregistre meta['provenance'] (provenance.py : sha git,
diff_sha256, moteur, binaire, version, env LLAMA_*/MOA_*, processus llama-server). Arbre sale → refus, sauf
--allow-dirty (code_diff.patch + untracked_files.txt sauvegardés dans le run). Reprise d'un run dont le code a changé
→ refus, sauf --allow-code-change (tracé dans meta['provenance_history']).
Holdouts (holdout_policy.py) : pholdout_v2*/v3* CONTAMINÉS (diagnostic seulement, --diagnostic-contaminated) ;
pholdout_v4_* SCELLÉS (hypothèse au journal + --confirm-holdout, arbre propre, 1 run par hypothèse/suite/cible).
Juge : mémoïsation par empreinte de réponse (défaut ; --no-judge-cache), --double-judge (refus et cas limites).

Exemples :
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/moa_bench.py run --arch topo_cosci_12_supreme_category_hybrid --suite strat50 --dry-run
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/moa_bench.py run --model qwen2.5:3b --suite smoke5 --judge keywords
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/moa_bench.py judge --run-id <id> --judge gemini
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/moa_bench.py summary --run-id <id>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moa_lab as L  # noqa: E402
import provenance as P  # noqa: E402
import holdout_policy as HP  # noqa: E402

JOURNAL_SCRIPTS = L.REPO_ROOT / ".agents" / "skills" / "moa-research-loop" / "scripts"


def _judge_from_args(a: argparse.Namespace, suite: str = "") -> L.Judge:
    # Suites décontaminées (p*) : la référence Alpaca ne correspond plus à l'énoncé modifié → juge sans référence,
    # signature suffixée « -noref ». --no-reference force ce mode (témoin apparié sur les runs d'origine).
    if suite in ("family_dev", "family_holdout") and a.judge != "none":
        return L.Judge(kind="family_bench")
    noref = bool(getattr(a, "no_reference", False)) or L.is_perturbed_suite(suite or "")
    double = bool(getattr(a, "double_judge", False))
    if double and a.judge != "gemini":
        print(f"  ⚠ --double-judge ignoré : juge déterministe `{a.judge}`")
    return L.Judge(kind=a.judge, model=a.judge_model, temperature=a.judge_temp, no_reference=noref,
                   cache=not getattr(a, "no_judge_cache", False), double_judge=double,
                   dj_band=float(getattr(a, "dj_band", L.DJ_BAND_DEFAULT)),
                   thinking_budget=getattr(a, "judge_thinking_budget", None),
                   sandbox_blend=bool(getattr(a, "sandbox_blend", False)))


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in s)[:80]


def cmd_suites(_: argparse.Namespace) -> int:
    for name, desc in L.SUITES_HELP.items():
        try:
            n = len(L.load_suite(name))
        except Exception as e:  # fichier manquant
            n = f"ERR {e}"
        print(f"{name:<22} n={n!s:<5} {desc}")
    return 0


def _apply_loud_failure_env(a: argparse.Namespace) -> dict:
    """Échecs bruyants par défaut dans le harnais : modèle indisponible ou couche de config ignorée → erreur.

    --allow-substitution rétablit l'ancien comportement (substitution silencieuse, tracée dans meta/réponses).
    --backend : llama-server (défaut, seul backend d'exécution autorisé) ; auto = ancien routage Ollama → llama-server,
    uniquement pour reproduire un run historique (ref2 / ref4).
    """
    import os
    strict = "0" if getattr(a, "allow_substitution", False) else "1"
    os.environ["MOA_STRICT_MODELS"] = strict
    os.environ["MOA_STRICT_LAYERS"] = strict
    backend = getattr(a, "backend", "llama-server") or "llama-server"
    os.environ["MOA_BACKEND"] = backend
    return {"strict_models": strict == "1", "strict_layers": strict == "1", "backend": backend}


def _hypothesis_exists(hid: str) -> Optional[bool]:
    """Présence de l'hypothèse au journal de recherche (MOA_RESEARCH_JOURNAL respecté) ; None si journal illisible."""
    if not hid:
        return False
    try:
        if str(JOURNAL_SCRIPTS) not in sys.path:
            sys.path.insert(0, str(JOURNAL_SCRIPTS))
        import research_journal as RJ  # type: ignore
        return RJ.hypothesis_exists(hid)
    except Exception:
        return None


def _target_key(target: L.Target) -> str:
    return HP.target_key(target.name, target.arch_kwargs, target.max_tokens if target.model else None,
                         target.temperature if target.model else None)


def provenance_gate(a: argparse.Namespace, run_id: str, prev_meta: Dict[str, Any], prov: Dict[str, Any],
                    dry_run: bool) -> Tuple[Optional[str], List[str], Optional[Dict[str, Any]]]:
    """(erreur bloquante | None, avertissements, entrée de provenance_history | None) — sans E/S."""
    warnings: List[str] = []
    history = None
    if prov.get("git_dirty") is None:
        warnings.append(f"état git inconnu ({prov.get('git_error')}) : provenance du code non vérifiable")
    if prov.get("git_dirty") and not getattr(a, "allow_dirty", False):
        files = prov.get("dirty_files") or []
        listing = "".join(f"\n    {f}" for f in files[:15]) + (f"\n    … {len(files) - 15} autre(s)" if len(files) > 15 else "")
        msg = (f"Arbre de travail sale ({prov.get('n_dirty_files')} fichier(s) hors chemins neutres) : run non traçable "
               "(revue 2026-10-24 §5.1). Faire commiter le code, ou relancer avec --allow-dirty (diff sauvegardé "
               f"dans le run : code_diff.patch + untracked_files.txt).{listing}")
        if dry_run:
            warnings.append("le run réel sera REFUSÉ : " + msg)
        else:
            return "✗ " + msg, warnings, None
    if prev_meta and not dry_run:
        old = prev_meta.get("provenance")
        changes = P.provenance_changes(old, prov)
        if changes:
            if not getattr(a, "allow_code_change", False):
                return (f"✗ Reprise de {run_id} refusée : code différent de celui du début du run ({'; '.join(changes)}). "
                        "--allow-code-change pour forcer (tracé dans meta['provenance_history']), ou un nouveau --run-id."
                        ), warnings, None
            history = {"ts": L.now_iso(), "kind": "code_change", "changes": changes,
                       "previous": P.compact(old) if old else {"git_sha": prev_meta.get("git_sha")},
                       "current": P.compact(prov)}
            warnings.append(f"--allow-code-change : reprise malgré {'; '.join(changes)} (tracé)")
        else:
            env_changes = P.environment_changes(old, prov)
            if env_changes:
                history = {"ts": L.now_iso(), "kind": "environment_change", "changes": env_changes,
                           "previous": P.compact(old or {}), "current": P.compact(prov)}
                warnings.append("environnement modifié depuis le début du run (tracé) : " + "; ".join(env_changes[:6]))
    return None, warnings, history


def cmd_run(a: argparse.Namespace) -> int:
    arch_kwargs = json.loads(a.arch_kwargs) if a.arch_kwargs else {}
    loud = _apply_loud_failure_env(a)
    target = L.Target(arch=a.arch, model=a.model, arch_kwargs=arch_kwargs,
                      max_tokens=a.max_tokens, temperature=a.temperature)
    try:
        items = L.load_suite(a.suite, seed=a.seed)
    except ValueError as e:  # sceau du holdout v4 absent ou rompu, suite inconnue…
        print(f"✗ {e}", file=sys.stderr)
        return 2
    if a.limit:
        items = items[: a.limit]
    run_id = a.run_id or f"{_slug(target.name.replace(':', '-'))}__{a.suite}__{dt.datetime.now():%Y%m%d-%H%M}"
    rd = L.run_dir(run_id)
    meta_path = rd / "meta.json"
    prev_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    # Provenance (revue 2026-10-24 §5.1) : arbre sale refusé sauf --allow-dirty ; reprise refusée si le code a changé.
    prov = P.collect_provenance()
    err, prov_warnings, history = provenance_gate(a, run_id, prev_meta, prov, a.dry_run)
    print("  Provenance : " + "\n               ".join(P.summary_lines(prov, max_files=0)))
    for w in prov_warnings:
        print(f"  ⚠ {w}")
    if err:
        print(err, file=sys.stderr)
        return 2

    # Garde-fou holdout (skill moa-scientific-rigor + holdout_policy.py) : la partition scellée ne sert qu'à CONFIRMER
    # une hypothèse ; chaque consultation est tracée (un holdout consulté 20 fois n'est plus un holdout).
    access_mode = "open"
    if L.is_holdout_suite(a.suite) or a.diagnostic_contaminated:
        log = HP.access_log_path()
        records = L.read_jsonl(log)
        dec = HP.evaluate_access(
            a.suite, hypothesis=a.hypothesis, confirm_holdout=a.confirm_holdout,
            diagnostic_contaminated=a.diagnostic_contaminated, allow_dirty=a.allow_dirty, prov=prov,
            target_name=target.name, target_key=_target_key(target), arch_kwargs=arch_kwargs, run_id=run_id,
            access_records=records,
            hypothesis_exists=_hypothesis_exists(a.hypothesis) if L.is_sealed_holdout(a.suite) else None)
        for w in dec["warnings"]:
            print(f"  ⚠ {w}")
        if not dec["allowed"]:
            for e in dec["errors"]:
                print(f"✗ {e}", file=sys.stderr)
            return 2
        access_mode = dec["mode"]
        if not a.dry_run and dec["record"]:
            L.append_jsonl(log, dec["record"])
            n_all = len(records) + 1
            n_h = sum(1 for r in records if a.hypothesis and r.get("hypothesis") == a.hypothesis) + 1
            who = f" (dont {n_h} pour {a.hypothesis})" if a.hypothesis else ""
            print(f"  ⚠ Accès holdout n°{n_all}{who} [{access_mode}] tracé dans {P._rel(log, L.REPO_ROOT)}")

    done = L.latest_by_id(L.read_jsonl(rd / "responses.jsonl"))
    if a.retry_errors:
        done = {k: v for k, v in done.items() if not v.get("error") and not v.get("backend_fallbacks")}
    todo = [it for it in items if it["id"] not in done]

    by_ds: dict = {}
    for it in items:
        by_ds[it["dataset"]] = by_ds.get(it["dataset"], 0) + 1
    med = L.median_latency_for_target(target.name)
    eta = f"~{med * len(todo) / max(1, a.workers) / 60:.1f} min (médiane historique {med}s/item)" if med else "inconnue (aucun run antérieur de cette cible)"
    print(f"▶ Run      : {run_id}\n  Cible    : {target.name} {arch_kwargs or ''}\n  Suite    : {a.suite} ({len(items)} items : {by_ds})")
    print(f"  Restant  : {len(todo)} | workers={a.workers} | ETA {eta}")

    if a.dry_run:
        try:
            target.load()
            print(f"  ✓ Cible instanciée : {target.describe()}")
        except Exception as e:
            print(f"  ✗ Échec d'instanciation de la cible : {type(e).__name__}: {e}")
            return 2
        print("  (dry-run : aucune génération)")
        return 0

    rd.mkdir(parents=True, exist_ok=True)
    target.load()
    meta = dict(prev_meta)
    if prov.get("git_dirty"):
        prov = {**prov, "dirty_artifacts": P.write_dirty_artifacts(rd)}
        art = prov["dirty_artifacts"]
        print(f"  ⚠ --allow-dirty : diff du code sauvegardé dans le run ({art['code_diff_patch']['file']} sha256 "
              f"{art['code_diff_patch']['sha256'][:12]}, {art['untracked_files_txt']['n']} fichier(s) non suivi(s))")
    history_list = list(meta.get("provenance_history") or [])
    if history:
        history_list.append(history)
    judge_cfg = {"judge": a.judge, "judge_cache": not a.no_judge_cache, "double_judge": bool(a.double_judge),
                 "dj_band": a.dj_band, "judge_thinking_budget": getattr(a, "judge_thinking_budget", None),
                 "sandbox_blend": bool(getattr(a, "sandbox_blend", False))}
    meta.update({
        "run_id": run_id, "target": target.name, "target_details": target.describe(),
        "suite": a.suite, "seed": a.seed, "limit": a.limit, "workers": a.workers,
        "git_sha": L.git_sha(), "created_at": meta.get("created_at", L.now_iso()), "updated_at": L.now_iso(),
        "llama_server_port": __import__("os").environ.get("LLAMA_SERVER_PORT", "8088"),
        "llama_models_max": int(__import__("os").environ.get("LLAMA_MODELS_MAX", "8")),
        "llama_server_engine": (prov.get("engine") or {}).get("name"),
        "notes": a.notes or meta.get("notes", ""), "hypothesis_id": a.hypothesis or meta.get("hypothesis_id"),
        "cold_only": True, **loud,
        "provenance": prov, "provenance_history": history_list,
        "run_flags": {"allow_dirty": bool(a.allow_dirty), "allow_code_change": bool(a.allow_code_change),
                      "diagnostic_contaminated": bool(a.diagnostic_contaminated), "holdout_access": access_mode,
                      **judge_cfg},
    })
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str))

    exact_meter = a.workers == 1
    L.METER.install()
    L.METER.per_model = {}
    lock = threading.Lock()
    judge = _judge_from_args(a, a.suite) if a.judge != "none" else None
    jpath = rd / f"judgements__{judge.signature}.jsonl" if judge else None
    judged = L.latest_by_id(L.read_jsonl(jpath)) if jpath else {}
    t_start = time.perf_counter()
    counter = {"n": 0, "fail": 0}

    def work(it: dict) -> dict:
        c0, t0k, f0 = L.METER.snapshot()
        t0 = time.perf_counter()
        err = None
        text, meta_out = "", {}
        try:
            text, meta_out = target.run(it["instruction"])
        except Exception as e:  # l'architecture a planté : on l'enregistre, on continue
            err = f"{type(e).__name__}: {e}"[:500]
        wall_lat = round(time.perf_counter() - t0, 3)
        declared = meta_out.get("measured_sequential_latency_s")
        lat = round(float(declared or wall_lat), 3)
        c1, t1k, f1 = L.METER.snapshot()
        fallback_in_text = text.startswith(L.FALLBACK_MARK)
        rec = {
            "id": it["id"], "dataset": it["dataset"], "category": it["category"],
            "instruction": it["instruction"], "response": text, "latency_s": lat,
            # revue 2026-10-24 §3.5 : latence chronométrée par le harnais vs latence déclarée par l'architecture
            "wall_latency_s": wall_lat, "latency_source": "declared" if declared else "wall",
            "output_words": len(text.split()),
            "gen_tokens": (t1k - t0k) if exact_meter else None,
            "llm_calls": (c1 - c0) if exact_meter else None,
            "backend_fallbacks": ((f1 - f0) if exact_meter else 0) + int(fallback_in_text),
            "token_source": "llama_server_eval_count" if exact_meter else "words",
            "error": err or ("empty_response" if not text.strip() else None),
            "arch_metadata": L._compact_meta(meta_out), "timestamp": L.now_iso(),
        }
        L.append_jsonl(rd / "responses.jsonl", rec, lock)
        return rec

    def judge_one(it: dict, rec: dict) -> None:
        if judge and it["id"] not in judged and not rec.get("error"):
            try:
                L.append_jsonl(jpath, judge.score(it, rec["response"], rec.get("arch_metadata")), lock)
            except Exception as e:
                L.append_jsonl(jpath, {"id": it["id"], "judge": judge.signature, "score": None,
                                       "judge_fallback": True, "critique": f"harness judge error {e}"}, lock)

    judge_pool = ThreadPoolExecutor(max_workers=a.judge_workers) if judge else None
    futures_j = []
    if judge_pool:
        items_by_id = {it["id"]: it for it in items}
        for rid, rec in done.items():
            if rid in items_by_id and rid not in judged:
                futures_j.append(judge_pool.submit(judge_one, items_by_id[rid], rec))
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = {pool.submit(work, it): it for it in todo}
            for fut in as_completed(futs):
                it = futs[fut]
                rec = fut.result()
                counter["n"] += 1
                counter["fail"] += int(bool(rec["error"] or rec["backend_fallbacks"]))
                el = time.perf_counter() - t_start
                rate = el / counter["n"]
                m_meta = rec.get("arch_metadata") or {}
                m_model = str(m_meta.get("agent_model") or "")
                is_qwen38 = "qwen3.8" in m_model.lower() or "27b" in m_model.lower()
                m_tag = "👑 QWEN-3.8-27B" if is_qwen38 else "⚡ SLM-3B"
                cat_tag = str(m_meta.get("routed_category") or it.get("category") or "")
                print(f"  [{counter['n']}/{len(todo)}] {it['id']:<30} [{cat_tag:<22} -> {m_tag:<16}] {rec['latency_s']:>6.1f}s "
                      f"{rec['output_words']:>5}w calls={rec['llm_calls']} fb={rec['backend_fallbacks']} "
                      f"{'ERR ' + rec['error'][:60] if rec['error'] else ''} | ETA {rate * (len(todo) - counter['n']) / 60:.1f} min",
                      flush=True)
                if judge_pool:
                    futures_j.append(judge_pool.submit(judge_one, it, rec))
                if a.max_failures and counter["fail"] >= a.max_failures:
                    print(f"⛔ {counter['fail']} échecs/replis backend : arrêt (serveur llama-server KO ?). Vérifier preflight.py.")
                    for f in futs:
                        f.cancel()
                    break
    finally:
        if judge_pool:
            for f in futures_j:
                f.result()
            judge_pool.shutdown()
        meta["updated_at"] = L.now_iso()
        meta["per_model_usage"] = L.METER.per_model
        try:
            from local_llm_adk.inference.llama_server_manager import MODEL_RESOLUTIONS
            meta["model_resolutions"] = {k: {kk: v.get(kk) for kk in ("gguf_id", "status", "ollama_native",
                                                                        "llama_server_native", "available_native")}
                                         for k, v in MODEL_RESOLUTIONS.items()}
        except Exception:
            pass
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str))

    return cmd_summary(argparse.Namespace(run_id=run_id, judge_sig=judge.signature if judge else None, cost_basis="words"))


def cmd_judge(a: argparse.Namespace) -> int:
    rd = L.run_dir(a.run_id)
    responses = L.latest_by_id(L.read_jsonl(rd / "responses.jsonl"))
    meta = json.loads((rd / "meta.json").read_text()) if (rd / "meta.json").exists() else {}
    judge = _judge_from_args(a, meta.get("suite", ""))
    jpath = rd / f"judgements__{judge.signature}.jsonl"
    judged = L.latest_by_id(L.read_jsonl(jpath))
    if a.retry_fallbacks:
        judged = {k: v for k, v in judged.items() if not v.get("judge_fallback")}
    suite_items = {}
    try:
        suite_items = {it["id"]: it for it in L.load_suite(meta.get("suite", "s808"), seed=meta.get("seed", 42))}
    except Exception:
        pass
    todo = [r for rid, r in responses.items() if rid not in judged and not r.get("error")]
    print(f"▶ Jugement {judge.signature} : {len(todo)} réponses à juger ({len(judged)} déjà jugées)"
          f"{' · mémoïsation ON' if judge.cache_enabled else ''}{' · double jugement ON' if judge.double_judge else ''}")
    lock = threading.Lock()

    def one(r: dict) -> dict:
        it = suite_items.get(r["id"]) or {"id": r["id"], "instruction": r["instruction"], "reference": None, "expected_keywords": []}
        try:
            res = judge.score(it, r["response"], r.get("arch_metadata"))
        except Exception as e:
            res = {"id": r["id"], "judge": judge.signature, "score": None, "judge_fallback": True, "critique": f"harness judge error {e}"}
        L.append_jsonl(jpath, res, lock)
        return res

    n_fb = n_memo = n_dj = 0
    with ThreadPoolExecutor(max_workers=a.judge_workers) as pool:
        for i, res in enumerate(pool.map(one, todo), 1):
            n_fb += int(bool(res.get("judge_fallback")))
            n_memo += int(bool(res.get("memoized")))
            n_dj += int(bool(res.get("double_judged")))
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} jugés (replis juge: {n_fb} · mémoïsés: {n_memo} · doubles: {n_dj})", flush=True)
    return cmd_summary(argparse.Namespace(run_id=a.run_id, judge_sig=judge.signature, cost_basis="words"))


def cmd_summary(a: argparse.Namespace) -> int:
    run = L.load_run(a.run_id, a.judge_sig)
    rows = L.rows_for_run(run, a.cost_basis)
    s = L.summarize(rows)
    print(f"\n═══ {run['run_id']} — {run['meta'].get('target')} — suite {run['meta'].get('suite')} — juge {run['judge_sig']}")
    for k, v in s.items():
        print(f"  {k:<22} {v}")
    if s["n_judge_fallback"]:
        print(f"  ⚠ {s['n_judge_fallback']} replis du juge exclus → relancer: moa_bench.py judge --run-id {run['run_id']} --retry-fallbacks")
    if s["n_backend_fallback"] or s["n_errors"]:
        print(f"  ⚠ {s['n_errors']} erreurs / {s['n_backend_fallback']} replis backend exclus → relancer: moa_bench.py run --run-id {run['run_id']} ... --retry-errors")
    by_ds: dict = {}
    for r in rows:
        if r["valid"]:
            by_ds.setdefault(r["dataset"], []).append(r["quality"])
    if by_ds:
        print("  Qualité par sous-dataset : " + ", ".join(f"{k}={sum(v)/len(v):.1f} (n={len(v)})" for k, v in sorted(by_ds.items())))
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    runs = L.list_runs()
    if not runs:
        print("Aucun run dans output/moa_runs/")
        return 0
    print(f"{'run_id':<70} {'suite':<10} {'rép.':>5} {'jugés':>6}  maj")
    for rd in runs:
        meta = json.loads((rd / "meta.json").read_text())
        n_resp = len(L.latest_by_id(L.read_jsonl(rd / "responses.jsonl")))
        judged = [f"{p.name[12:-6]}:{len(L.latest_by_id(L.read_jsonl(p)))}" for p in rd.glob("judgements__*.jsonl")]
        try:
            n_suite = len(L.load_suite(meta.get("suite", ""), seed=meta.get("seed", 42)))
            if meta.get("limit"):
                n_suite = min(n_suite, meta["limit"])
        except Exception:
            n_suite = "?"
        print(f"{rd.name:<70} {meta.get('suite', ''):<10} {n_resp:>3}/{n_suite!s:<4} {' '.join(judged) or '-':>6}  {meta.get('updated_at', '')}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_judge_args(sp: argparse.ArgumentParser, default: str) -> None:
        sp.add_argument("--judge", choices=["gemini", "keywords", "family_bench", "swebench", "none"], default=default)
        sp.add_argument("--judge-model", default="gemini-4-argon",
                        help="modèle juge réellement appelé (les alias historiques gemini-3.8/3.6-flash appellent gemini-2.5-flash)")
        sp.add_argument("--judge-temp", type=float, default=0.0)
        sp.add_argument("--judge-workers", type=int, default=8)
        sp.add_argument("--no-reference", action="store_true",
                        help="juge sans référence (signature -noref) ; automatique sur les suites décontaminées p*")
        sp.add_argument("--no-judge-cache", action="store_true",
                        help="désactive la mémoïsation (texte identique → note identique, output/judge_cache/<signature>.jsonl)")
        sp.add_argument("--double-judge", action="store_true",
                        help="2e jugement des refus et cas limites (|note − 70| ≤ --dj-band) → moyenne ; signature suffixée __dj")
        sp.add_argument("--dj-band", type=float, default=L.DJ_BAND_DEFAULT,
                        help="demi-largeur de la bande « cas limite » autour de 70 (défaut 15 ; autre valeur → __dj<bande>)")
        sp.add_argument("--judge-thinking-budget", type=int, default=None,
                        help="budget de pensée explicite du juge Gemini (défaut : pensée dynamique historique) ; signature suffixée __tb<N>")
        sp.add_argument("--sandbox-blend", action="store_true",
                        help="note = 0,5·juge LLM + 0,5·exécution réelle (sandbox Python/Rust/Node.js/HTML5) sur les items "
                             "polyglot_/deepswe:/app: ; signature suffixée __sbx50 (jamais mélangée au juge simple)")

    sp = sub.add_parser("run")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--arch", help="Tag d'architecture (registry.get_architecture)")
    g.add_argument("--model", help="Modèle seul (baseline mono-modèle), ex: qwen2.5:3b")
    sp.add_argument("--suite", default="smoke5")
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--workers", type=int, default=1, help="≤ slots llama-server (-np). 1 = méteur de tokens exact")
    sp.add_argument("--arch-kwargs", default="", help='JSON passé à execute(), ex: \'{"reflection_level":"LOW"}\'')
    sp.add_argument("--max-tokens", type=int, default=1500, help="(--model seulement)")
    sp.add_argument("--temperature", type=float, default=0.2, help="(--model seulement)")
    sp.add_argument("--run-id", default="", help="Reprendre / nommer un run")
    sp.add_argument("--retry-errors", action="store_true", help="Régénérer les items en erreur / repli backend")
    sp.add_argument("--max-failures", type=int, default=5, help="Arrêt après N échecs (0 = jamais)")
    sp.add_argument("--hypothesis", default="", help="Id d'hypothèse du journal de recherche (H-...)")
    sp.add_argument("--notes", default="")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--confirm-holdout", action="store_true", help="autorise une suite holdout* (confirmation finale, tracée)")
    sp.add_argument("--diagnostic-contaminated", action="store_true",
                    help="autorise un run de DIAGNOSTIC (non probant) sur un holdout contaminé (pholdout_v2*/v3*), tracé diagnostic=true")
    sp.add_argument("--allow-dirty", action="store_true",
                    help="autorise un arbre git sale : code_diff.patch + untracked_files.txt sauvegardés dans le run "
                         "(interdit sur un holdout scellé)")
    sp.add_argument("--allow-code-change", action="store_true",
                    help="reprise d'un run malgré un code différent (sha git / diff_sha256) ; tracé dans provenance_history")
    sp.add_argument("--allow-substitution", action="store_true",
                    help="tolère les modèles indisponibles (substitution) et les couches de config ignorées ; "
                         "par défaut : erreur (MOA_STRICT_MODELS=1, MOA_STRICT_LAYERS=1)")
    sp.add_argument("--backend", choices=["llama-server", "auto"], default="llama-server",
                    help="exécution : llama-server (défaut ; Ollama ne sert qu'à télécharger) ; auto = routage historique "
                         "Ollama → llama-server, uniquement pour reproduire ref2/ref4")
    add_judge_args(sp, "gemini")
    sp.set_defaults(func=cmd_run)

    sj = sub.add_parser("judge")
    sj.add_argument("--run-id", required=True)
    sj.add_argument("--retry-fallbacks", action="store_true")
    add_judge_args(sj, "gemini")
    sj.set_defaults(func=cmd_judge)

    ss = sub.add_parser("summary")
    ss.add_argument("--run-id", required=True)
    ss.add_argument("--judge-sig", default=None)
    ss.add_argument("--cost-basis", choices=["words", "tokens"], default="words")
    ss.set_defaults(func=cmd_summary)

    sub.add_parser("status").set_defaults(func=cmd_status)
    sub.add_parser("suites").set_defaults(func=cmd_suites)

    a = p.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
