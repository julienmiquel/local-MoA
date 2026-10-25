#!/usr/bin/env python3
"""Métrique d'exécution réelle des réponses d'un ou plusieurs runs (pré-enregistrée pour H-20261025-02).

Pour chaque item de code ou d'application (catégorie `CODE*` ou `COMPLETE_APP`), la réponse est reconstruite en
projet quand elle suit le format « chemin + bloc » (projet multi-fichiers), sinon vérifiée bloc par bloc ; puis le
projet est exécuté par langage (Python, Node.js, Rust, navigateur headless) — même procédure pour tous les systèmes
(`local_llm_adk.skillforge_moa.project_runner.verify_response_execution`). Métrique descriptive : jamais un critère
de décision à elle seule (skill moa-scientific-rigor).

    .venv/bin/python .agents/skills/moa-bench-harness/scripts/exec_metric.py --runs RUN_A RUN_B --topic skillforge_stage1
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "output" / "moa_runs"


def is_exec_item(category: str) -> bool:
    c = (category or "").upper()
    return c.startswith("CODE") or c == "COMPLETE_APP"


def run_metric(run_id: str, timeout_s: float) -> Dict[str, Any]:
    from local_llm_adk.skillforge_moa.project_runner import verify_response_execution

    rows = [json.loads(line) for line in (RUNS / run_id / "responses.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    items: List[Dict[str, Any]] = []
    for r in rows:
        if not is_exec_item(r.get("category", "")):
            continue
        ok, err, det = verify_response_execution(r.get("response") or "", timeout_s=timeout_s)
        items.append({"id": r["id"], "category": r.get("category"), "ok": bool(ok), "mode": det.get("mode"),
                      "languages": det.get("languages_tested") or [], "error": (err or "")[:300]})
    by_cat: Dict[str, List[bool]] = defaultdict(list)
    by_lang: Dict[str, List[bool]] = defaultdict(list)
    by_mode: Dict[str, List[bool]] = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it["ok"])
        by_mode[str(it["mode"])].append(it["ok"])
        for lang in it["languages"] or ["none"]:
            by_lang[lang].append(it["ok"])

    def agg(d: Dict[str, List[bool]]) -> Dict[str, str]:
        return {k: f"{sum(v)}/{len(v)}" for k, v in sorted(d.items())}

    return {"run_id": run_id, "n": len(items), "pass": sum(i["ok"] for i in items),
            "by_category": agg(by_cat), "by_language": agg(by_lang), "by_mode": agg(by_mode), "items": items}


def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--topic", required=True, help="sujet snake_case du fichier JSON écrit dans output/")
    ap.add_argument("--timeout", type=float, default=12.0)
    a = ap.parse_args(argv)
    res = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "metric": "real_execution",
           "runs": [run_metric(r, a.timeout) for r in a.runs]}
    out = ROOT / "output" / f"{datetime.datetime.now():%Y-%m-%d_%H%M}_{a.topic}_exec.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in res["runs"]:
        print(f"{r['run_id']}: {r['pass']}/{r['n']}  {r['by_category']}  {r['by_language']}")
    print(f"→ {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
