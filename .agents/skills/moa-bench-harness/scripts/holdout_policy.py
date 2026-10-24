#!/usr/bin/env python3
"""
holdout_policy.py — Politique d'accès aux suites holdout du harnais (revue critique du 2026-10-24, §3.2 et §5.2).

Trois régimes, décidés par `evaluate_access()` (fonction pure, sans E/S, testable) :
  * CONTAMINÉ (pholdout_v2*, pholdout_v3*, leurs tranches, listes pids2:/pids3:) : `--confirm-holdout` est refusé ; un run
    n'est possible qu'en diagnostic explicite `--diagnostic-contaminated` (accès tracé avec diagnostic=true).
  * SCELLÉ (pholdout_v4_60, pholdout_v4_all) : `--hypothesis` présente au journal de recherche + `--confirm-holdout`,
    arbre propre (ni état sale ni `--allow-dirty`), au plus UN run par (hypothèse, suite, cible+réglage) : reprendre le
    même run-id est autorisé, un nouveau run-id pour le même triplet est refusé. sha git + diff_sha256 tracés.
  * Holdout historique (holdout60, holdout_fresh, pholdout_fresh, family_holdout, swebench_holdout*, ids:…holdout…) :
    `--hypothesis` + `--confirm-holdout`, accès tracé, avertissement si l'hypothèse a déjà consulté un holdout.

moa_bench lit le journal d'accès et le journal de recherche, appelle `evaluate_access()`, puis ajoute
l'enregistrement renvoyé à output/research/holdout_access.jsonl (`MOA_HOLDOUT_ACCESS_LOG` pour un autre fichier).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moa_lab as L  # noqa: E402

DEFAULT_ACCESS_LOG = L.OUTPUT_DIR / "research" / "holdout_access.jsonl"


def access_log_path() -> Path:
    env = os.environ.get("MOA_HOLDOUT_ACCESS_LOG", "").strip()
    return Path(env) if env else DEFAULT_ACCESS_LOG


def target_key(target_name: str, arch_kwargs: Optional[Mapping[str, Any]] = None,
               max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> str:
    """Identité « cible + réglage » (même notion que compare_runs._target_key) : nom, kwargs, max_tokens, température."""
    d: Dict[str, Any] = {"target": target_name, "arch_kwargs": dict(arch_kwargs or {})}
    if max_tokens is not None:
        d["max_tokens"] = max_tokens
    if temperature is not None:
        d["temperature"] = temperature
    return json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)


def evaluate_access(suite: str, *, hypothesis: Optional[str], confirm_holdout: bool, diagnostic_contaminated: bool,
                    allow_dirty: bool, prov: Mapping[str, Any], target_name: str, target_key: str,
                    arch_kwargs: Optional[Mapping[str, Any]], run_id: str,
                    access_records: Sequence[Mapping[str, Any]],
                    hypothesis_exists: Optional[bool]) -> Dict[str, Any]:
    """Décision d'accès : {'allowed', 'mode' ('open'|'diagnostic'|'sealed'|'holdout'), 'errors', 'warnings', 'record'}."""
    st = L.contamination_status(suite)
    errors: List[str] = []
    warnings: List[str] = []
    hyp = (hypothesis or "").strip()
    resume = False

    if not st["holdout"]:
        if diagnostic_contaminated:
            warnings.append(f"--diagnostic-contaminated ignoré : `{suite}` n'est pas un holdout.")
        return {"allowed": True, "mode": "open", "errors": [], "warnings": warnings, "record": None}

    if st["contaminated"]:
        mode = "diagnostic"
        if confirm_holdout:
            errors.append(f"`{suite}` est CONTAMINÉ ({st['reason']}) : --confirm-holdout refusé. Confirmer sur un "
                          "holdout scellé (pholdout_v4_60 / pholdout_v4_all), ou lancer un diagnostic non probant "
                          "avec --diagnostic-contaminated (sans --confirm-holdout).")
        elif not diagnostic_contaminated:
            errors.append(f"`{suite}` est CONTAMINÉ ({st['reason']}) : run de diagnostic uniquement, avec "
                          "--diagnostic-contaminated (accès tracé diagnostic=true, résultat non probant).")
        else:
            warnings.append(f"`{suite}` CONTAMINÉ : run de DIAGNOSTIC (non probant pour une adoption), accès tracé.")
    elif st["sealed"]:
        mode = "sealed"
        if diagnostic_contaminated:
            warnings.append("--diagnostic-contaminated ignoré : le holdout scellé v4 n'admet que des confirmations.")
        if not hyp or not confirm_holdout:
            errors.append(f"Holdout SCELLÉ `{suite}` : exige --hypothesis H-… ET --confirm-holdout (confirmation "
                          "unique d'une hypothèse pré-enregistrée).")
        elif hypothesis_exists is not True:
            errors.append(f"Holdout SCELLÉ `{suite}` : l'hypothèse {hyp} est absente du journal de recherche "
                          "(research_journal.py add … AVANT tout accès).")
        if allow_dirty:
            errors.append(f"Holdout SCELLÉ `{suite}` : --allow-dirty interdit (code gelé et commité avant l'accès).")
        elif prov.get("git_dirty") is not False:
            errors.append(f"Holdout SCELLÉ `{suite}` : arbre de travail sale ou état git inconnu "
                          f"({prov.get('n_dirty_files', '?')} fichier(s)) : commiter le code avant l'accès.")
        if hyp:
            same = [r for r in access_records
                    if r.get("hypothesis") == hyp and r.get("suite") == suite and not r.get("diagnostic")
                    and (r.get("target_key") == target_key if r.get("target_key") else r.get("target") == target_name)]
            others = [r for r in same if r.get("run_id") != run_id]
            if others:
                o = others[0]
                errors.append(f"Holdout SCELLÉ `{suite}` : {hyp} l'a déjà consulté avec cette cible (run "
                              f"{o.get('run_id') or '?'} le {o.get('ts')}) : un seul run par (hypothèse, suite, cible). "
                              "Reprendre ce run-id ou pré-enregistrer une nouvelle hypothèse.")
            elif same:
                resume = True
                warnings.append(f"Reprise du même run {run_id} sur le holdout scellé (autorisée).")
            n_targets = len({r.get("target_key") or r.get("target") for r in access_records
                             if r.get("hypothesis") == hyp and r.get("suite") == suite and not r.get("diagnostic")})
            if n_targets and not same:
                warnings.append(f"{hyp} a déjà consulté `{suite}` pour {n_targets} autre(s) cible(s).")
    else:
        mode = "holdout"
        if diagnostic_contaminated:
            warnings.append(f"--diagnostic-contaminated ignoré : `{suite}` n'est pas marqué contaminé.")
        if not hyp or not confirm_holdout:
            errors.append("Suite holdout scellée : exige --hypothesis H-… ET --confirm-holdout (confirmation finale "
                          "d'une hypothèse adoptée sur dev*). Pour itérer, utiliser dev42/dev92.")
        else:
            prev = [r for r in access_records if r.get("hypothesis") == hyp]
            if prev:
                warnings.append(f"{hyp} a déjà consulté le holdout {len(prev)} fois : toute itération après "
                                "consultation invalide la confirmation (à déclarer dans le rapport).")

    if errors:
        return {"allowed": False, "mode": mode, "errors": errors, "warnings": warnings, "record": None}
    record = {
        "ts": _dt.datetime.now().isoformat(timespec="seconds"), "hypothesis": hyp or None, "suite": suite,
        "target": target_name, "target_key": target_key, "arch_kwargs": dict(arch_kwargs or {}), "run_id": run_id,
        "mode": mode, "diagnostic": mode == "diagnostic", "sealed": mode == "sealed", "resume": resume,
        "git": prov.get("git_sha_short"), "git_sha": prov.get("git_sha"), "diff_sha256": prov.get("diff_sha256"),
        "git_dirty": prov.get("git_dirty"),
    }
    return {"allowed": True, "mode": mode, "errors": [], "warnings": warnings, "record": record}
