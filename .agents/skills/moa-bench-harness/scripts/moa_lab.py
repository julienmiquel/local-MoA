"""
moa_lab — Bibliothèque partagée du harnais d'expérimentation MoA local (skill `moa-bench-harness`).

Objectif : UN seul chemin de mesure pour toutes les recherches d'architecture MoA du dépôt,
afin que les chiffres soient comparables d'un run à l'autre :

  * Suites de prompts stables avec identifiants fixes (`alpaca:<i>`, `can:<id>`, `lf:<i>`).
  * Méteur de tokens réel (patch de `query_llama_server`) + détection du faux texte de repli.
  * Juge Gemini honnête : les erreurs du juge sont marquées `judge_fallback=True` (jamais un 80 silencieux).
  * Score composite unique à arguments nommés : Q − 0.02·coût − 0.80·latence.
  * Stockage JSONL append-only, reprise par identifiant, re-jugement possible sans régénérer.
  * Statistiques appariées (bootstrap IC95 %, victoires/égalités/défaites).

Aucune dépendance hors stdlib pour la partie stats/IO ; `local_llm_adk` et `google.genai`
ne sont importés que paresseusement (au moment de générer / juger).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import random
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

# --------------------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------------------
SKILL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "output"
RUNS_DIR = OUTPUT_DIR / "moa_runs"
ALPACA_FILE = DATA_DIR / "official_alpaca_eval_805.json"
LONGFORM_FILE = DATA_DIR / "long_form_bench_sample.json"
CANONICAL_FILE = SKILL_DIR / "resources" / "canonical_suites.json"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Poids standard du dépôt (skill moa-test-protocol §1)
W_COST = 0.02
W_LATENCY = 0.80
# Objectif « qualité d'abord » (décision utilisateur du 2026-10-25) : 20 s de latence = 1 point de qualité, sans
# pénalité de longueur. Sélectionné par --objective quality20 (moa_bench / compare_runs).
QUALITY20_W_LATENCY = 1.0 / 20.0
OBJECTIVE_MODES = ("category", "uniform", "quality20")


def _select_objective(row: Dict[str, Any], prefix: str, objective_mode: str) -> Optional[float]:
    """Valeur d'objectif de la ligne selon le mode : `<prefix>_category` (défaut), `_uniform` ou `_quality20`."""
    if objective_mode == "uniform":
        return row.get(f"{prefix}_uniform")
    if objective_mode == "quality20":
        return row.get(f"{prefix}_quality20")
    return row.get(f"{prefix}_category")
FALLBACK_MARK = "Synthèse et raisonnement local ("
JUDGE_FALLBACK_MARK = "Evaluation fallback"
# Version du prompt de juge (fait partie de la signature → pas de mélange de scores entre versions)
JUDGE_PROMPT_VERSION = "ref2"
REF_LABEL_BASELINE = ("BASELINE-MODEL REFERENCE ANSWER (from an older model; may be incomplete, outdated or wrong — "
                      "use only as a hint, do NOT reward similarity or length)")
REF_LABEL_KEYFACTS = "KEY FACTS/VALUES A CORRECT ANSWER IS EXPECTED TO CONTAIN (verify correctness, not mere mention)"
REF_LABEL_SWEBENCH_GOLD = (
    "OFFICIAL SWE-BENCH VERIFIED GOLD PATCH & TARGET FILES (ground-truth commit diff resolving the issue "
    "and passing FAIL_TO_PASS unit tests — verify root-cause localization, AST validity, and patch semantic equivalence)"
)


# --------------------------------------------------------------------------------------
# Suites de prompts (identifiants stables)
# --------------------------------------------------------------------------------------
SUITES_HELP = {
    "smoke5": "3 Alpaca stratifiés + can:code_euclidean_gcd + can:non_monotonic_penguins (sanity < 5 min)",
    "canonical8": "8 défis canoniques (ISS, géostationnaire, long doc, GCD, pingouins, migration, politique, Hobbes)",
    "strat50": "42 Alpaca stratifiés par sous-dataset (seed fixe) + 8 canoniques — criblage rapide",
    "strat100": "92 Alpaca stratifiés + 8 canoniques — confirmation intermédiaire",
    "sample50": "50 premiers items du fichier Alpaca (compatibilité avec les runs qwen38 historiques)",
    "s408": "Alpaca[:400] + 8 canoniques (compatible protocole Hill Climbing historique)",
    "s808": "Alpaca[:800] + 8 canoniques (validation suprême)",
    "alpaca805": "Les 805 prompts AlpacaEval complets",
    "longform3": "Les 3 items long_form_bench du fichier Alpaca (indices 805-807)",
    "longform5": "data/long_form_bench_sample.json (5 documents 4000+ mots)",
}


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _alpaca_items() -> List[Dict[str, Any]]:
    raw = _load_json(ALPACA_FILE)
    items = []
    for i, it in enumerate(raw):
        ds = it.get("dataset", "alpaca")
        is_lf = ds == "long_form_bench"
        items.append({
            "id": f"lf:{i}" if is_lf else f"alpaca:{i}",
            "index": i,
            "dataset": ds,
            "category": "LONG_FORM" if is_lf else "ALPACA",
            "instruction": it.get("instruction", ""),
            "reference": it.get("output", ""),
            "expected_keywords": [],
        })
    return items


def _canonical_items() -> List[Dict[str, Any]]:
    data = _load_json(CANONICAL_FILE)
    out = []
    for c in data["canonical_8"]:
        out.append({
            "id": f"can:{c['id']}",
            "index": None,
            "dataset": "canonical",
            "category": c.get("category", "CANONICAL"),
            "instruction": c["prompt"],
            "reference": None,
            "expected_keywords": c.get("expected_keywords", []),
            "title": c.get("title", ""),
        })
    return out


def _stratified(alpaca: List[Dict[str, Any]], n: int, seed: int) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for it in alpaca:
        groups.setdefault(it["dataset"], []).append(it)
    total = len(alpaca)
    quotas = {k: n * len(v) / total for k, v in groups.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    remainder = n - sum(alloc.values())
    for k in sorted(quotas, key=lambda k: quotas[k] - alloc[k], reverse=True)[:remainder]:
        alloc[k] += 1
    rng = random.Random(seed)
    picked = []
    for k in sorted(groups):
        picked.extend(rng.sample(groups[k], min(alloc[k], len(groups[k]))))
    return sorted(picked, key=lambda x: x["index"])


def load_suite(name: str, seed: int = 42) -> List[Dict[str, Any]]:
    """Retourne la liste d'items d'une suite. `ids:<fichier>` = liste d'ids personnalisée (1 par ligne)."""
    all_alpaca = _alpaca_items()
    alpaca = [x for x in all_alpaca if x["dataset"] != "long_form_bench"]
    lf3 = [x for x in all_alpaca if x["dataset"] == "long_form_bench"]
    can = _canonical_items()
    by_id = {x["id"]: x for x in all_alpaca + can}

    if name.startswith("ids:"):
        wanted = [l.strip() for l in open(name[4:], encoding="utf-8") if l.strip() and not l.startswith("#")]
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise ValueError(f"Ids inconnus: {missing[:5]}")
        return [by_id[w] for w in wanted]
    if name == "smoke5":
        base = _stratified(alpaca, 3, seed)
        return base + [by_id["can:code_euclidean_gcd"], by_id["can:non_monotonic_penguins"]]
    if name == "canonical8":
        return can
    if name == "strat50":
        return _stratified(alpaca, 42, seed) + can
    if name == "strat100":
        return _stratified(alpaca, 92, seed) + can
    if name == "sample50":
        return all_alpaca[:50]
    if name == "s408":
        return alpaca[:400] + can
    if name == "s808":
        return alpaca[:800] + can
    if name == "alpaca805":
        return alpaca
    if name == "longform3":
        return lf3
    if name == "longform5":
        out = []
        for i, it in enumerate(_load_json(LONGFORM_FILE)):
            out.append({
                "id": f"lf5:{it.get('id', i)}", "index": i, "dataset": "long_form_5",
                "category": f"LONG_FORM/{it.get('domain', '')}", "instruction": it["instruction"],
                "reference": None, "expected_keywords": [], "target_words": it.get("target_words"),
            })
        return out
    if name == "deepswe16":
        from local_llm_adk.benchmarks.deepswe_dataset import DEEPSWE_MINI_16_SPECS
        out = []
        for i, (tname, spec) in enumerate(DEEPSWE_MINI_16_SPECS.items()):
            out.append({
                "id": f"deepswe:{tname}",
                "index": i,
                "dataset": "deepswe_mini_16",
                "category": "CODE",
                "instruction": spec["problem_statement"],
                "reference": None,
                "expected_keywords": [],
            })
        return out
    if name in ("family_dev", "family_holdout"):
        from local_llm_adk.family_bench.dataset import load_family_suite
        return load_family_suite(name)
    if name in SWEBENCH_SUITES:
        from local_llm_adk.benchmarks.swebench_dataset import load_swebench_suite_items
        return load_swebench_suite_items(name, seed=seed)
    if name in COMPLEX_SUITES:
        from local_llm_adk.benchmarks.complex_suites_dataset import load_complex_suite
        return load_complex_suite(name)
    # Partitions figées dev / holdout (skill moa-scientific-rigor) : jamais de canoniques (contaminés).
    if name == "holdout_fresh":
        pool = [x for x in alpaca if partition_of(x["id"]) == "holdout"]
        used = {x["id"] for x in _stratified(pool, 60, seed)}
        return [x for x in pool if x["id"] not in used]
    if name in HOLDOUT_SUITES:
        part, n = HOLDOUT_SUITES[name]
        pool = [x for x in alpaca if partition_of(x["id"]) == part]
        return pool if n is None else _stratified(pool, n, seed)
    raise ValueError(f"Suite inconnue '{name}'. Choix: {', '.join(SUITES_HELP)} ou ids:<fichier>")


# --------------------------------------------------------------------------------------
# Suites « décontaminées » (2026-10-04) : hypothèse que les LLM ont appris les réponses des benchmarks publics.
# `p<suite>` (pdev42, pdev92, pdev_all, pholdout_fresh…) et `pids:<fichier>` = mêmes items que la suite d'origine,
# énoncé remplacé par sa variante légèrement modifiée et figée (work/build_perturbed_suite.py). La référence
# d'origine ne correspond plus → aucune référence au juge (signature suffixée « -noref »). Partition dev/holdout
# héritée de l'id d'origine. Items sans variante validée : exclus (listés dans le fichier, clé `rejected`).
# --------------------------------------------------------------------------------------
PERTURBED_FILE = REPO_ROOT / "data" / "perturbed" / "alpaca_perturbed_v1.json"
PERTURBED_V2_FILE = REPO_ROOT / "data" / "perturbed" / "alpaca_perturbed_v2_holdout.json"
PERTURBED_V3_FILE = REPO_ROOT / "data" / "perturbed" / "alpaca_perturbed_v3_holdout.json"
PERTURBED_PREFIX = "p"
PERTURBED_V2_PREFIX = "p2"
PERTURBED_V3_PREFIX = "p3"
# Holdout SCELLÉ v4 (revue critique du 2026-10-24 §5.2) : variantes dans un fichier non suivi (data/perturbed/), dont
# l'empreinte sha256 et la liste des bases sont scellées dans output/research/holdout_v4_seal.json (suivi par git,
# clés `sha256` et `base_ids`). Le chargeur refuse tout accès si le sceau manque ou ne correspond plus au fichier.
PERTURBED_V4_FILE = REPO_ROOT / "data" / "perturbed" / "alpaca_perturbed_v4_holdout.json"
HOLDOUT_V4_SEAL_FILE = REPO_ROOT / "output" / "research" / "holdout_v4_seal.json"
PERTURBED_V4_PREFIX = "p4"
HOLDOUT_V4_SEED_OFFSET = 4047
_load_suite_original = load_suite

SWEBENCH_SUITES = (
    "swebench_smoke5",
    "swebench_dev24",
    "swebench_dev48",
    "swebench_dev_all",
    "swebench_holdout30",
    "swebench_holdout60",
    "swebench_holdout_all",
    "swebench_verified500",
)
SWEBENCH_HOLDOUT_SUITES = (
    "swebench_holdout30",
    "swebench_holdout60",
    "swebench_holdout_all",
)
COMPLEX_SUITES = (
    "app_dev4",
    "longdoc_dev8",
    "code_dev8",
    "complex_dev12",
    "polyglot_dev12",
    "skillforge_dev18",
    "complex_holdout10",
)
COMPLEX_HOLDOUT_SUITES = (
    "complex_holdout10",
)

HOLDOUT_V2_SLICE_SUITES: Dict[str, str] = {
    "pholdout_v2_numeric": "work/slices/holdout_v2_numeric.ids",
    "pholdout_v2_research": "work/slices/holdout_v2_research.ids",
    "pholdout_v2_code": "work/slices/holdout_v2_code.ids",
    "pholdout_v2_long_doc": "work/slices/holdout_v2_long_doc.ids",
    "pholdout_v2_general": "work/slices/holdout_v2_general.ids",
}
HOLDOUT_V2_MAIN_SUITES = ("pholdout_v2", "pholdout_v2_60", "pholdout_v2_all")

HOLDOUT_V3_SLICE_SUITES: Dict[str, str] = {
    "pholdout_v3_numeric": "work/slices/holdout_v3_numeric.ids",
    "pholdout_v3_research": "work/slices/holdout_v3_research.ids",
    "pholdout_v3_code": "work/slices/holdout_v3_code.ids",
    "pholdout_v3_long_doc": "work/slices/holdout_v3_long_doc.ids",
    "pholdout_v3_general": "work/slices/holdout_v3_general.ids",
}
HOLDOUT_V3_MAIN_SUITES = ("pholdout_v3", "pholdout_v3_60", "pholdout_v3_all")
HOLDOUT_V4_MAIN_SUITES = ("pholdout_v4_60", "pholdout_v4_all")
SEALED_HOLDOUT_SUITES = frozenset(HOLDOUT_V4_MAIN_SUITES + COMPLEX_HOLDOUT_SUITES)

# Holdouts CONTAMINÉS (revue critique du 2026-10-24 §3.2) : le 21/10, pholdout_v2_60 a été ouvert 16 fois et
# pholdout_v3_60 3 fois par trois hypothèses, et H-20261021-02 a été conçue à partir d'échecs sur pholdout_v2_60.
# Toute la famille v2/v3 (suites principales, tranches, listes pids2:/pids3:) ne sert plus qu'au diagnostic.
REVIEW_2026_10_24 = "output/2026-10-24_1421_revue_critique_resultats_21_24_oct.md"
CONTAMINATED_HOLDOUT_REASON = (
    "réutilisé par plusieurs hypothèses (H-20261021-01/-02/-03) et utilisé pour la conception le 2026-10-21 "
    f"— voir {REVIEW_2026_10_24} §3.2"
)
CONTAMINATED_HOLDOUT_SUITES: Dict[str, str] = {
    name: CONTAMINATED_HOLDOUT_REASON
    for name in (HOLDOUT_V2_MAIN_SUITES + tuple(HOLDOUT_V2_SLICE_SUITES)
                 + HOLDOUT_V3_MAIN_SUITES + tuple(HOLDOUT_V3_SLICE_SUITES))
}
CONTAMINATED_HOLDOUT_PREFIXES = ("pids2:", "pids3:")
# Suites de diagnostic contenant des items canoniques / Alpaca vus pendant le développement (compare_runs)
CANONICAL_CONTAMINATED_SUITES = ("canonical8", "strat50", "strat100", "s408", "s808", "smoke5")
CANONICAL_CONTAMINATION_REASON = ("contient des items canoniques sur lesquels le code du dépôt a été réglé "
                                  "(diagnostic seulement, confirmer sur un holdout scellé)")


def is_perturbed_suite(name: str) -> bool:
    if not name:
        return False
    if name.startswith(("pids:", "pids2:", "pids3:")):
        return True
    if (
        name in HOLDOUT_V2_MAIN_SUITES
        or name in HOLDOUT_V2_SLICE_SUITES
        or name in HOLDOUT_V3_MAIN_SUITES
        or name in HOLDOUT_V3_SLICE_SUITES
        or name in HOLDOUT_V4_MAIN_SUITES
        or name in COMPLEX_HOLDOUT_SUITES
    ):
        return True
    return name.startswith(PERTURBED_PREFIX) and (name[1:] in HOLDOUT_SUITES or name[1:] == "holdout_fresh")


def is_holdout_suite(name: str) -> bool:
    if not name:
        return False
    if (
        name in HOLDOUT_V2_MAIN_SUITES
        or name in HOLDOUT_V2_SLICE_SUITES
        or name in HOLDOUT_V3_MAIN_SUITES
        or name in HOLDOUT_V3_SLICE_SUITES
        or name in HOLDOUT_V4_MAIN_SUITES
        or name in SWEBENCH_HOLDOUT_SUITES
        or name in COMPLEX_HOLDOUT_SUITES
        or name.startswith(("pids2:", "pids3:"))
    ):
        return True
    base = name[1:] if is_perturbed_suite(name) and not name.startswith("pids:") else name
    return base.startswith("holdout") or base == "family_holdout" or ("holdout" in name and name.startswith(("pids:", "ids:")))


def is_sealed_holdout(name: str) -> bool:
    """Holdout scellé (v4) : sceau sha256 vérifié, confirmation unique par (hypothèse, suite, cible), arbre propre."""
    return bool(name) and name in SEALED_HOLDOUT_SUITES


def contamination_status(suite: str) -> Dict[str, Any]:
    """État de contamination d'une suite.

    Renvoie {'suite', 'contaminated', 'category' ('holdout_reused' | 'canonical' | None), 'reason', 'holdout', 'sealed'}.
    """
    s = suite or ""
    out: Dict[str, Any] = {"suite": s, "contaminated": False, "category": None, "reason": None,
                           "holdout": is_holdout_suite(s), "sealed": is_sealed_holdout(s)}
    if s in CONTAMINATED_HOLDOUT_SUITES or s.startswith(CONTAMINATED_HOLDOUT_PREFIXES):
        out.update(contaminated=True, category="holdout_reused", reason=CONTAMINATED_HOLDOUT_REASON)
    elif s in CANONICAL_CONTAMINATED_SUITES:
        out.update(contaminated=True, category="canonical", reason=CANONICAL_CONTAMINATION_REASON)
    return out


def _rel_repo(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_holdout_v4_sealed() -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """(sceau, variantes) du holdout scellé v4 ; refus explicite si un fichier manque ou si l'empreinte diffère.

    Le fichier de variantes est lu UNE fois : l'empreinte est vérifiée sur les octets mêmes qui sont décodés.
    """
    import hashlib
    hint = ".agents/skills/moa-scientific-rigor/scripts/build_holdout_v4.py --seal"
    seal_f, data_f = Path(HOLDOUT_V4_SEAL_FILE), Path(PERTURBED_V4_FILE)
    if not seal_f.exists():
        raise ValueError(f"Holdout scellé v4 : sceau absent ({_rel_repo(seal_f)}). Le coordinateur doit générer les "
                         f"variantes puis le sceau ({hint}) avant tout accès à pholdout_v4_*.")
    if not data_f.exists():
        raise ValueError(f"Holdout scellé v4 : fichier de variantes absent ({_rel_repo(data_f)}) alors que le sceau "
                         f"existe — restaurer le fichier scellé (empreinte dans {_rel_repo(seal_f)}) ; ne pas le régénérer.")
    try:
        seal = json.loads(seal_f.read_text(encoding="utf-8"))
    except Exception as e:
        raise ValueError(f"Holdout scellé v4 : sceau illisible ({_rel_repo(seal_f)} : {e})") from e
    raw = data_f.read_bytes()
    got, want = hashlib.sha256(raw).hexdigest(), str(seal.get("sha256") or "")
    if got != want:
        raise ValueError(f"Holdout scellé v4 : empreinte de {_rel_repo(data_f)} = {got[:16]}… ≠ sceau "
                         f"{want[:16] or '∅'}… → fichier modifié après scellement : accès refusé.")
    base_ids = seal.get("base_ids")
    if not isinstance(base_ids, list) or not base_ids or not all(isinstance(b, str) for b in base_ids):
        raise ValueError(f"Holdout scellé v4 : clé `base_ids` absente ou invalide dans {_rel_repo(seal_f)}.")
    items = json.loads(raw.decode("utf-8")).get("items") or {}
    missing = [b for b in base_ids if b not in items]
    if missing:
        raise ValueError(f"Holdout scellé v4 : {len(missing)} base(s) du sceau sans variante (ex. {missing[:3]}).")
    return seal, items


def _perturbed_map(version: str = "v1") -> Dict[str, Dict[str, Any]]:
    if version == "v4":
        return load_holdout_v4_sealed()[1]
    if version == "v3":
        target_file = PERTURBED_V3_FILE
        script_hint = "work/build_holdout_v3.py"
    elif version == "v2":
        target_file = PERTURBED_V2_FILE
        script_hint = "work/build_holdout_v2.py"
    else:
        target_file = PERTURBED_FILE
        script_hint = "work/build_perturbed_suite.py"
    if not target_file.exists():
        raise ValueError(f"Variantes décontaminées ({version}) absentes : {target_file} (lancer {script_hint})")
    return _load_json(target_file)["items"]


def perturb_items(items: List[Dict[str, Any]], version: str = "v1") -> List[Dict[str, Any]]:
    pm = _perturbed_map(version=version)
    if version == "v4":
        prefix = PERTURBED_V4_PREFIX
        cat_suffix = "PERTURBED_V4"
    elif version == "v3":
        prefix = PERTURBED_V3_PREFIX
        cat_suffix = "PERTURBED_V3"
    elif version == "v2":
        prefix = PERTURBED_V2_PREFIX
        cat_suffix = "PERTURBED_V2"
    else:
        prefix = PERTURBED_PREFIX
        cat_suffix = "PERTURBED"
    out = []
    for it in items:
        rec = pm.get(it["id"])
        if not rec:
            continue
        out.append({
            **it,
            "id": f"{prefix}{it['id']}",
            "orig_id": it["id"],
            "instruction": rec["instruction"],
            "reference": None,
            "expected_keywords": [],
            "perturbation": rec.get("kind"),
            "target_slice": rec.get("target_slice"),
            "category": f"{it.get('category', 'ALPACA')}_{cat_suffix}",
        })
    return out


def _load_holdout_v4(name: str, seed: int) -> List[Dict[str, Any]]:
    """pholdout_v4_all = toutes les bases du sceau ; pholdout_v4_60 = 60 stratifiées (graine seed + 4047)."""
    seal, _ = load_holdout_v4_sealed()
    by_id = {x["id"]: x for x in _alpaca_items()}
    unknown = [b for b in seal["base_ids"] if b not in by_id]
    if unknown:
        raise ValueError(f"Holdout scellé v4 : {len(unknown)} base(s) inconnue(s) d'AlpacaEval (ex. {unknown[:3]}).")
    base = [by_id[b] for b in dict.fromkeys(seal["base_ids"])]
    if name == "pholdout_v4_60":
        base = _stratified(base, 60, seed + HOLDOUT_V4_SEED_OFFSET)
    else:
        base = sorted(base, key=lambda x: x["index"])
    return perturb_items(base, version="v4")


def load_suite(name: str, seed: int = 42) -> List[Dict[str, Any]]:  # noqa: F811 — enveloppe la version d'origine
    if name in COMPLEX_SUITES:
        return _load_suite_original(name, seed)
    if name in HOLDOUT_V4_MAIN_SUITES:
        return _load_holdout_v4(name, seed)
    if name.startswith("pids3:"):
        return perturb_items(_load_suite_original("ids:" + name[6:], seed), version="v3")
    if name in HOLDOUT_V3_SLICE_SUITES:
        rel_ids = HOLDOUT_V3_SLICE_SUITES[name]
        return perturb_items(_load_suite_original(f"ids:{REPO_ROOT / rel_ids}", seed), version="v3")
    if name == "pholdout_v3_all":
        return perturb_items(_load_suite_original("holdout_all", seed), version="v3")
    if name == "pholdout_v3_60":
        return perturb_items(_load_suite_original("holdout60", seed + 3039), version="v3")
    if name == "pholdout_v3":
        all_ho = _load_suite_original("holdout_all", seed)
        return perturb_items(_stratified(all_ho, 180, seed + 3039), version="v3")
    if name.startswith("pids2:"):
        return perturb_items(_load_suite_original("ids:" + name[6:], seed), version="v2")
    if name in HOLDOUT_V2_SLICE_SUITES:
        rel_ids = HOLDOUT_V2_SLICE_SUITES[name]
        return perturb_items(_load_suite_original(f"ids:{REPO_ROOT / rel_ids}", seed), version="v2")
    if name == "pholdout_v2_all":
        return perturb_items(_load_suite_original("holdout_all", seed), version="v2")
    if name == "pholdout_v2_60":
        return perturb_items(_load_suite_original("holdout60", seed + 2026), version="v2")
    if name == "pholdout_v2":
        all_ho = _load_suite_original("holdout_all", seed)
        return perturb_items(_stratified(all_ho, 180, seed + 2026), version="v2")
    if name.startswith("pids:"):
        return perturb_items(_load_suite_original("ids:" + name[5:], seed), version="v1")
    if is_perturbed_suite(name):
        return perturb_items(_load_suite_original(name[1:], seed), version="v1")
    return _load_suite_original(name, seed)


# --------------------------------------------------------------------------------------
# Partition dev / holdout (anti-surapprentissage du benchmark)
# --------------------------------------------------------------------------------------
HOLDOUT_SALT = "moa-holdout-v1"   # NE JAMAIS CHANGER : casserait l'étanchéité dev/holdout
HOLDOUT_FRACTION_PCT = 30         # ~30 % des prompts Alpaca sont scellés en holdout

HOLDOUT_SUITES: Dict[str, Tuple[str, Optional[int]]] = {
    "dev42": ("dev", 42),
    "dev92": ("dev", 92),
    "dev_all": ("dev", None),
    "holdout60": ("holdout", 60),
    "holdout120": ("holdout", 120),
    "holdout_all": ("holdout", None),
}
SUITES_HELP.update({
    "dev42": "42 Alpaca stratifiés de la partition DEV (criblage / hill climbing autorisé)",
    "dev92": "92 Alpaca stratifiés de la partition DEV",
    "dev_all": "Toute la partition DEV (~70 % d'Alpaca)",
    "holdout60": "60 Alpaca stratifiés de la partition HOLDOUT scellée (confirmation finale uniquement)",
    "holdout120": "120 Alpaca stratifiés de la partition HOLDOUT scellée",
    "holdout_all": "Toute la partition HOLDOUT (~30 % d'Alpaca, ~240 prompts)",
    "holdout_fresh": "Partition HOLDOUT vierge : holdout_all \\ holdout60 (179 prompts jamais consultés sur holdout60)",
    "deepswe16": "16 tâches logicielles calibrées DeepSWE v1.1 (LocalLLaMA/deepswe-mini, énoncé pur sans fuite)",
    "app_dev4": "4 applications complètes HTML5/Canvas/WebGL/WebAudio (prompts/05, 07, 11, 12 — DEV)",
    "longdoc_dev8": "8 documents longs multi-chapitres (5 longform5 + nouvelle SF, rapport macro zone euro, traité compilateur — DEV)",
    "code_dev8": "8 tâches d'ingénierie logicielle multi-fonctions (DeepSWE v1.1 tranche DEV)",
    "complex_dev12": "Suite DEV unifiée haute-marge : 4 applications complètes + 4 documents longs + 4 tâches code",
    "polyglot_dev12": "Suite DEV polyglotte 12 items : 3 Python SWE + 3 Rust SWE + 3 Node.js SWE + 3 Applications HTML5/JS complètes",
    "skillforge_dev18": "Suite DEV 18 items = union dédoublonnée de polyglot_dev12 et complex_dev12 (4 apps, 4 documents longs, 10 tâches code Python/Rust/Node.js)",
    "complex_holdout10": "Holdout SCELLÉ haute-marge (4 apps inédites + 3 docs longs inédits + 3 tâches code, sceau sha256)",
    "swebench_smoke5": "5 issues SWE-bench Verified (DEV, 5 dépôts distincts) — sanity check rapide (< 2 min)",
    "swebench_dev24": "24 issues SWE-bench Verified stratifiées (DEV, 12 dépôts × 4 difficultés, énoncé GitHub pur G1)",
    "swebench_dev48": "48 issues SWE-bench Verified stratifiées (DEV, 12 dépôts × 4 difficultés, confirmation dev)",
    "swebench_dev_all": "Toutes les issues DEV de SWE-bench Verified (~350 issues GitHub réelles, 12 dépôts Python)",
    "swebench_holdout30": "30 issues SWE-bench Verified stratifiées (HOLDOUT scellé : --hypothesis + --confirm-holdout)",
    "swebench_holdout60": "60 issues SWE-bench Verified stratifiées (HOLDOUT scellé : --hypothesis + --confirm-holdout)",
    "swebench_holdout_all": "Toutes les issues HOLDOUT de SWE-bench Verified (~150 issues scellées)",
    "swebench_verified500": "Les 500 issues officielles complètes de princeton-nlp/SWE-bench_Verified",
    "family_dev": "96 tâches familiales françaises FamilyBench-FR (DEV : 7 serveurs MCP à état + optimiseur panier T8)",
    "family_holdout": "64 tâches familiales françaises FamilyBench-FR (HOLDOUT scellé : --hypothesis + --confirm-holdout)",
})
SUITES_HELP.update({
    "pdev42": "dev42 DÉCONTAMINÉ : énoncés légèrement modifiés et figés (data/perturbed/alpaca_perturbed_v1.json), juge sans référence",
    "pdev92": "dev92 DÉCONTAMINÉ (énoncés modifiés, juge -noref)",
    "pdev_all": "dev_all DÉCONTAMINÉ (énoncés modifiés, juge -noref) — suite d'itération par défaut depuis le 2026-10-04",
    "pholdout_fresh": "holdout_fresh DÉCONTAMINÉ v1 (scellé : --hypothesis + --confirm-holdout)",
    "pholdout_v2": "NOUVEAU Holdout Scellé v2 (180 items contrefactuels équilibrés, disjoint de v1, juge -noref)",
    "pholdout_v2_60": "NOUVEAU Holdout Scellé v2 rapide (60 items stratifiés contrefactuels v2, juge -noref)",
    "pholdout_v2_all": "NOUVEAU Holdout Scellé v2 complet (239 items contrefactuels v2, juge -noref)",
    "pholdout_v2_numeric": "Tranche NUMERIC du Holdout Scellé v2 (calculs exacts multi-étapes, cible Sandbox T2)",
    "pholdout_v2_research": "Tranche RESEARCH du Holdout Scellé v2 (recherche STEM/épistémique, cible MediaWiki T1 / U-Space)",
    "pholdout_v2_code": "Tranche CODE du Holdout Scellé v2 (algorithmique & Python, cible Sonde AST / CodeFix)",
    "pholdout_v2_long_doc": "Tranche LONG_DOC du Holdout Scellé v2 (rapports 600-800 mots multi-sections, cible Span-Infilling P1)",
    "pholdout_v2_general": "Tranche FAST_GENERAL du Holdout Scellé v2 (questions rapides SLA ≤ 5s)",
    "pholdout_v3": "NOUVEAU Holdout Scellé v3 (180 items contrefactuels équilibrés, disjoint de orig/v1/v2, juge -noref)",
    "pholdout_v3_60": "NOUVEAU Holdout Scellé v3 rapide (60 items stratifiés contrefactuels v3, graine dédiée, juge -noref)",
    "pholdout_v3_all": "NOUVEAU Holdout Scellé v3 complet (239 items contrefactuels v3, juge -noref)",
    "pholdout_v3_numeric": "Tranche NUMERIC du Holdout Scellé v3 (calculs exacts multi-étapes, cible Sandbox T2)",
    "pholdout_v3_research": "Tranche RESEARCH du Holdout Scellé v3 (recherche STEM/épistémique, cible MediaWiki T1 / U-Space)",
    "pholdout_v3_code": "Tranche CODE du Holdout Scellé v3 (algorithmique & Python, cible Sonde AST / CodeFix)",
    "pholdout_v3_long_doc": "Tranche LONG_DOC du Holdout Scellé v3 (rapports 600-800 mots multi-sections, cible Span-Infilling P1)",
    "pholdout_v3_general": "Tranche FAST_GENERAL du Holdout Scellé v3 (questions rapides SLA ≤ 5s)",
})
SUITES_HELP.update({
    "pholdout_v4_60": "Holdout SCELLÉ v4 rapide (60 bases stratifiées du sceau, graine seed+4047, juge -noref) : "
                      "--hypothesis + --confirm-holdout, arbre propre, 1 run par (hypothèse, suite, cible)",
    "pholdout_v4_all": "Holdout SCELLÉ v4 complet (toutes les bases de output/research/holdout_v4_seal.json, juge -noref)",
})
for _name in CONTAMINATED_HOLDOUT_SUITES:
    if _name in SUITES_HELP and not SUITES_HELP[_name].startswith("⚠ CONTAMINÉ"):
        SUITES_HELP[_name] = ("⚠ CONTAMINÉ (revue 2026-10-24, diagnostic seulement : --diagnostic-contaminated) — "
                              + SUITES_HELP[_name])


def partition_of(item_id: str) -> str:
    """'dev' ou 'holdout', déterministe (sha256 de l'id + sel figé), indépendant de l'ordre du fichier."""
    import hashlib
    if item_id.startswith(("p2alpaca:", "p3alpaca:", "p4alpaca:")):
        item_id = item_id[2:]
    elif item_id.startswith("palpaca:"):  # variante décontaminée : même partition que l'item d'origine
        item_id = item_id[1:]
    h = int(hashlib.sha256(f"{HOLDOUT_SALT}:{item_id}".encode()).hexdigest(), 16)
    return "holdout" if (h % 100) < HOLDOUT_FRACTION_PCT else "dev"


# --------------------------------------------------------------------------------------
# Méteur de tokens / appels LLM (patch de query_llama_server)
# --------------------------------------------------------------------------------------
class TokenMeter:
    """Compte les appels llama-server, tokens générés réels et replis silencieux.

    Exact quand workers == 1 (compteurs globaux). Avec workers > 1, les deltas par item
    se chevauchent : le harnais bascule alors sur `token_source="words"`.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls = 0
        self.gen_tokens = 0
        self.fallbacks = 0
        self.per_model: Dict[str, Dict[str, float]] = {}
        self.installed = False

    def snapshot(self) -> Tuple[int, int, int]:
        with self.lock:
            return self.calls, self.gen_tokens, self.fallbacks

    def _record(self, model: str, res: Dict[str, Any], backend: str = "llama-server") -> None:
        text = str(res.get("response", ""))
        fb = bool(res.get("backend_fallback")) or text.startswith(FALLBACK_MARK)
        toks = res.get("eval_count")
        if toks is None:
            rt = res.get("reasoning_trace") or ""
            rt = " ".join(rt) if isinstance(rt, list) else str(rt)
            toks = len(text.split()) + len(rt.split())
        with self.lock:
            self.calls += 1
            self.gen_tokens += int(toks or 0)
            self.fallbacks += int(fb)
            # clé = nom demandé ; suffixe @ollama pour les appels servis par le démon Ollama (backend distinct)
            key = model if backend == "llama-server" else f"{model}@{backend}"
            pm = self.per_model.setdefault(
                key,
                {
                    "calls": 0,
                    "tokens": 0,
                    "wall_s": 0.0,
                    "backend": backend,
                    "spec_drafted": 0,
                    "spec_accepted": 0,
                    "spec_steps": 0,
                    "decode_steps": 0,
                },
            )
            pm["calls"] += 1
            pm["tokens"] += int(toks or 0)
            pm["wall_s"] += float(res.get("wall_time_s") or 0.0)
            pm["spec_drafted"] = int(pm.get("spec_drafted", 0)) + int(res.get("spec_drafted") or 0)
            pm["spec_accepted"] = int(pm.get("spec_accepted", 0)) + int(res.get("spec_accepted") or 0)
            pm["spec_steps"] = int(pm.get("spec_steps", 0)) + int(res.get("spec_steps") or 0)
            pm["decode_steps"] = int(pm.get("decode_steps", 0)) + int(res.get("decode_steps") or 0)

    def install(self) -> None:
        if self.installed:
            return
        import local_llm_adk.inference.llama_server_manager as lsm

        original = getattr(lsm.query_llama_server, "__wrapped_original__", lsm.query_llama_server)
        meter = self

        def metered(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            res = original(*args, **kwargs)
            model = kwargs.get("model") or (args[0] if args else "?")
            try:
                meter._record(str(model), res if isinstance(res, dict) else {})
            except Exception:
                pass
            return res

        metered.__wrapped_original__ = original  # type: ignore[attr-defined]
        lsm.query_llama_server = metered
        # Modules ayant fait `from ... import query_llama_server` au chargement
        for mod in list(sys.modules.values()):
            try:
                if mod is not None and getattr(mod, "query_llama_server", None) is original:
                    setattr(mod, "query_llama_server", metered)
            except Exception:
                continue
        self._install_ollama()
        self.installed = True

    def _install_ollama(self) -> None:
        """Compte aussi les appels servis par le démon Ollama (étape 3 de query_local_ollama : SLM non-27B).

        Avant le 2026-09-28, ces appels n'étaient pas métrés (llm_calls = 0 pour ref2 / ref4 / fast-path ref3).
        """
        try:
            import local_llm_adk.architectures.google_adk_supreme_moa as gsm
        except Exception:
            return
        original = getattr(gsm.query_local_fast_ollama, "__wrapped_original__", gsm.query_local_fast_ollama)
        meter = self

        def metered_ollama(*args: Any, **kwargs: Any) -> Any:
            res = original(*args, **kwargs)
            model = kwargs.get("model") or (args[0] if args else "?")
            try:
                if isinstance(res, dict) and res.get("response"):
                    meter._record(str(model), res, backend="ollama")
            except Exception:
                pass
            return res

        metered_ollama.__wrapped_original__ = original  # type: ignore[attr-defined]
        gsm.query_local_fast_ollama = metered_ollama
        for mod in list(sys.modules.values()):
            try:
                if mod is not None and getattr(mod, "query_local_fast_ollama", None) is original:
                    setattr(mod, "query_local_fast_ollama", metered_ollama)
            except Exception:
                continue


METER = TokenMeter()


# --------------------------------------------------------------------------------------
# Cibles : architecture MoA ou modèle seul (baseline mono-modèle)
# --------------------------------------------------------------------------------------
def _output_to_text_and_meta(out: Any) -> Tuple[str, Dict[str, Any]]:
    if out is None:
        return "", {}
    if isinstance(out, str):
        return out, {}
    if isinstance(out, dict):
        txt = out.get("final_text") or out.get("synthesized_text") or out.get("response") or out.get("text") or ""
        return str(txt), {k: v for k, v in out.items() if k not in ("final_text", "synthesized_text", "response", "text")}
    if isinstance(out, tuple) and out:
        return _output_to_text_and_meta(out[0])
    txt = getattr(out, "final_text", None) or getattr(out, "synthesized_text", None) or ""
    meta = dict(getattr(out, "metadata", {}) or {})
    for k in ("proposers_count", "iterations_count", "iterations"):
        if hasattr(out, k):
            meta.setdefault(k, getattr(out, k))
    return str(txt), meta


def _compact_meta(meta: Dict[str, Any], limit: int = 400) -> Dict[str, Any]:
    keep: Dict[str, Any] = {}
    for k, v in meta.items():
        if k in ("traces", "intermediate_traces", "blackboard", "proposals"):
            continue
        if k == "family_final_state":
            keep[k] = v
            continue
        try:
            s = json.dumps(v, ensure_ascii=False, default=str)
        except Exception:
            s = str(v)
        keep[k] = v if len(s) <= limit else s[:limit] + "…"
    return keep


class Target:
    """Enveloppe uniforme : `--arch <tag>` (registry) ou `--model <nom>` (mono-modèle)."""

    def __init__(self, arch: Optional[str] = None, model: Optional[str] = None,
                 arch_kwargs: Optional[Dict[str, Any]] = None, max_tokens: int = 1500,
                 temperature: float = 0.2, system_prompt: str = "") -> None:
        if bool(arch) == bool(model):
            raise ValueError("Spécifier exactement un de --arch ou --model")
        self.arch_tag = arch
        self.model = model
        self.arch_kwargs = arch_kwargs or {}
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self._arch = None

    @property
    def name(self) -> str:
        return f"arch:{self.arch_tag}" if self.arch_tag else f"model:{self.model}"

    def load(self) -> None:
        if self.arch_tag and self._arch is None:
            from local_llm_adk.architectures.registry import get_architecture
            self._arch = get_architecture(self.arch_tag)

    def describe(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"target": self.name, "arch_kwargs": self.arch_kwargs}
        if self._arch is not None:
            d["class"] = type(self._arch).__module__ + "." + type(self._arch).__name__
            cfg = getattr(self._arch, "config", {}) or {}
            d["config_models"] = cfg.get("models") or cfg.get("model") or None
        if self.model:
            d.update({"max_tokens": self.max_tokens, "temperature": self.temperature})
        return d

    def run(self, instruction: str) -> Tuple[str, Dict[str, Any]]:
        is_fbench = False
        try:
            from local_llm_adk.family_bench.dataset import find_public_family_task_by_instruction
            from local_llm_adk.family_bench.mcp_servers import FamilyEnvironment, get_active_family_env, set_active_family_env
            f_task = find_public_family_task_by_instruction(instruction)
            if f_task is not None:
                is_fbench = True
                set_active_family_env(FamilyEnvironment(f_task.get("initial_state")))
        except Exception:
            pass

        if self.model:
            from local_llm_adk.architectures.base_architecture import query_local_ollama
            res = query_local_ollama(model=self.model, prompt=instruction, system_prompt=self.system_prompt,
                                     temp=self.temperature, max_tokens=self.max_tokens)
            txt = str(res.get("response", ""))
            meta = {"model": res.get("model"), "tps": res.get("tps"),
                    "backend": res.get("backend"),
                    "model_resolution": res.get("model_resolution")}
        else:
            self.load()
            arch = self._arch
            try:
                out = arch.execute(prompt=instruction, **self.arch_kwargs)
            except TypeError:
                out = arch.execute(instruction, **self.arch_kwargs)
            if hasattr(out, "__await__"):
                import asyncio
                out = asyncio.run(out)
            txt, meta = _output_to_text_and_meta(out)

        if is_fbench:
            try:
                from local_llm_adk.family_bench.mcp_servers import get_active_family_env
                meta["family_final_state"] = get_active_family_env().snapshot()
            except Exception:
                pass
        return txt, meta


# --------------------------------------------------------------------------------------
# Juges
# --------------------------------------------------------------------------------------
def _kw_hit(keyword: str, low_text: str) -> bool:
    import re as _re
    k = keyword.lower().strip()
    return bool(_re.search(r"(?<![a-z0-9])" + _re.escape(k) + r"(?![a-z0-9])", low_text))


def discriminative_keywords(item: Dict[str, Any]) -> List[str]:
    """Mots-clés attendus ABSENTS de l'énoncé (ceux déjà dans le prompt se gagnent par simple écho)."""
    low_prompt = (item.get("instruction") or "").lower()
    return [k for k in (item.get("expected_keywords") or []) if not _kw_hit(k, low_prompt)]


def keyword_recall(text: str, keywords: List[str]) -> Optional[float]:
    """Rappel de mots-clés (mot entier). Indicatif seulement : jamais un critère de décision (skill moa-scientific-rigor)."""
    if not keywords:
        return None
    low = text.lower()
    hit = sum(1 for k in keywords if _kw_hit(k, low))
    return round(100.0 * hit / len(keywords), 2)


DJ_BAND_DEFAULT = 15.0   # double jugement si |note − 70| ≤ bande (cas limites) ou refus
DJ_CENTER = 70.0


def _judge_cache_module():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import judge_cache  # type: ignore  # même dossier que moa_lab
    return judge_cache


class Judge:
    """kind ∈ {gemini, keywords, family_bench, swebench, none}. Signature = identifiant de comparabilité des scores.

    Options du juge LLM (`gemini` seulement ; sans effet sur les juges déterministes) :
      * cache=True : mémoïsation (signature, id, énoncé, texte de la réponse) → même note (revue 2026-10-24 §3.6),
        cache append-only output/judge_cache/<signature>.jsonl (judge_cache.py) ; un jugement servi par le cache porte
        memoized=True. Les échecs du juge ne sont jamais mis en cache.
      * double_judge=True : 2e jugement indépendant des refus et des cas limites (|note − 70| ≤ dj_band) → moyenne,
        scores=[s1, s2], double_judged=True. Signature suffixée « __dj » (« __dj<bande> » si bande ≠ 15) : compare_runs
        refuse de mélanger avec des jugements simples. La 1re note peut venir du cache de la signature de base.
    """

    def __init__(self, kind: str = "gemini", model: str = "gemini-4-argon", temperature: float = 0.0,
                 no_reference: bool = False, cache: bool = False, double_judge: bool = False,
                 dj_band: float = DJ_BAND_DEFAULT, cache_dir: Optional[Path] = None,
                 thinking_budget: Optional[int] = None, sandbox_blend: bool = False) -> None:
        self.kind = kind
        self.model = model
        self.temperature = temperature
        self.no_reference = no_reference  # juge sans référence (suites décontaminées / témoin apparié)
        self.cache_enabled = bool(cache) and kind == "gemini"
        self.double_judge = bool(double_judge) and kind == "gemini"
        self.dj_band = float(dj_band)
        self.cache_dir = cache_dir
        # Options opt-in (défaut = juge historique) ; chacune modifie la signature :
        #   thinking_budget → « __tb<N> » (budget de pensée explicite du juge Gemini)
        #   sandbox_blend   → « __sbx50 » (note = 0,5·juge LLM + 0,5·exécution réelle en sandbox polyglotte)
        self.thinking_budget = None if thinking_budget is None else int(thinking_budget)
        self.sandbox_blend = bool(sandbox_blend) and kind == "gemini"
        self._caches: Dict[str, Any] = {}
        self._cache_lock = threading.Lock()
        self._g = None

    @property
    def base_signature(self) -> str:
        """Signature sans le suffixe de double jugement (clé du cache des jugements simples)."""
        if self.kind == "family_bench":
            return "family_bench_v1"
        if self.kind == "swebench":
            return "swebench_v1"
        if self.kind == "gemini":
            suffix = "-noref" if self.no_reference else ""
            tb = f"__tb{self.thinking_budget}" if self.thinking_budget is not None else ""
            return f"gemini__{self.model}__t{self.temperature:g}__{JUDGE_PROMPT_VERSION}{suffix}{tb}"
        return self.kind

    @property
    def signature(self) -> str:
        sig = self.base_signature
        if self.sandbox_blend:
            sig += "__sbx50"
        if self.double_judge:
            sig += "__dj" if abs(self.dj_band - DJ_BAND_DEFAULT) < 1e-9 else f"__dj{self.dj_band:g}"
        return sig

    def _gemini(self):
        if self._g is None:
            from local_llm_adk.evaluators.gemini_judge import GeminiJudge
            self._g = GeminiJudge(model_name=self.model, temperature=self.temperature,
                                  thinking_budget=self.thinking_budget)
        return self._g

    def _cache_for(self, signature: str):
        with self._cache_lock:
            c = self._caches.get(signature)
            if c is None:
                c = _judge_cache_module().JudgeCache(signature, root=self.cache_dir)
                self._caches[signature] = c
            return c

    def _raw_llm(self, item: Dict[str, Any], response: str, reference: Optional[str], label: str) -> Dict[str, Any]:
        """Un appel au juge LLM (jamais mis en cache ici)."""
        try:
            res = self._gemini().evaluate(item["instruction"], response, reference, reference_label=label)
        except TypeError:  # ancienne signature de GeminiJudge
            res = self._gemini().evaluate(item["instruction"], response, reference)
        crit = str(res.get("critique", ""))
        fb = crit.startswith(JUDGE_FALLBACK_MARK) or bool(res.get("judge_fallback"))
        return {"score": None if fb else float(res.get("score", 0.0)), "judge_fallback": fb,
                "critique": crit[:600], "is_refusal": res.get("is_refusal"),
                "language_match": res.get("language_match"), "judge_api_model": res.get("judge_api_model")}

    def _memo(self, signature: str, item: Dict[str, Any], response: str, compute: Callable[[], Dict[str, Any]],
              ) -> Dict[str, Any]:
        """Sert la note mémoïsée de (signature, id, énoncé, réponse) ou calcule puis enregistre (premier écrit = foi)."""
        if not self.cache_enabled:
            return {**compute(), "memoized": False}
        jc = _judge_cache_module()
        cache = self._cache_for(signature)
        key = jc.make_key(signature, item["id"], item.get("instruction"), response)
        hit = cache.get(key)
        if hit is not None:
            return {**jc.public_fields(hit), "memoized": True, "memo_key": key, "memo_judged_at": hit.get("judged_at")}
        res = compute()
        if res.get("judge_fallback") or res.get("score") is None:
            return {**res, "memoized": False}
        stored = cache.put(key, {**jc.public_fields(res), "id": item["id"], "judged_at": now_iso(),
                                 "response_sha256": jc.text_sha256(response),
                                 "instruction_sha256": jc.text_sha256(item.get("instruction"))})
        if stored.get("score") != res.get("score"):  # un autre écrivain a jugé le même texte avant nous
            return {**jc.public_fields(stored), "memoized": True, "memo_key": key,
                    "memo_judged_at": stored.get("judged_at")}
        return {**res, "memoized": False, "memo_key": key}

    def _llm_judgement(self, item: Dict[str, Any], response: str, reference: Optional[str], label: str) -> Dict[str, Any]:
        def single() -> Dict[str, Any]:
            return self._memo(self.base_signature, item, response,
                              lambda: self._raw_llm(item, response, reference, label))

        if not self.double_judge:
            return single()

        def double() -> Dict[str, Any]:
            first = single()
            if first.get("judge_fallback") or first.get("score") is None:
                return {**first, "double_judged": False}
            s1 = float(first["score"])
            common = {k: v for k, v in first.items() if k not in ("memoized", "memo_key", "memo_judged_at")}
            if not (bool(first.get("is_refusal")) or abs(s1 - DJ_CENTER) <= self.dj_band):
                return {**common, "scores": [s1], "double_judged": False,
                        "first_memoized": bool(first.get("memoized"))}
            second = self._raw_llm(item, response, reference, label)  # 2e avis indépendant : jamais servi par le cache
            if second.get("judge_fallback") or second.get("score") is None:
                return {**common, "score": None, "judge_fallback": True, "scores": [s1], "double_judged": False,
                        "first_memoized": bool(first.get("memoized")),
                        "critique": f"double jugement : 2e appel en échec — {str(second.get('critique'))[:300]}"}
            s2 = float(second["score"])
            return {**common, "score": round((s1 + s2) / 2.0, 3), "scores": [s1, s2], "double_judged": True,
                    "critique_2": str(second.get("critique", ""))[:300], "is_refusal_2": second.get("is_refusal"),
                    "first_memoized": bool(first.get("memoized"))}

        return self._memo(self.signature, item, response, double)

    def score(self, item: Dict[str, Any], response: str, arch_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        kws = discriminative_keywords(item)
        kw = keyword_recall(response, kws)
        base = {"id": item["id"], "judge": self.signature, "keyword_recall": kw, "judged_at": now_iso()}
        if not response.strip() or response.startswith(FALLBACK_MARK):
            return {**base, "score": 0.0, "judge_fallback": False, "critique": "Réponse vide ou repli backend"}
        if self.kind == "none":
            return {**base, "score": None, "judge_fallback": False, "critique": ""}
        if self.kind == "family_bench" or str(item.get("id", "")).startswith("fbench:"):
            from local_llm_adk.benchmarks.family_bench_evaluator import FamilyBenchEvaluator
            final_state = (arch_metadata or {}).get("family_final_state") or {}
            ev = FamilyBenchEvaluator.evaluate_task(item["id"], final_state, response)
            return {
                **base,
                "score": float(ev.quality_score),
                "task_success": bool(ev.task_success),
                "milestone_score": float(ev.milestone_score),
                "safety_gate_ok": bool(ev.safety_gate_ok),
                "optimality_gap_pct": ev.optimality_gap_pct,
                "keyword_recall": 100.0 if ev.task_success else 0.0,
                "judge_fallback": False,
                "critique": ev.rationale[:600],
            }
        is_swebench = str(item.get("id", "")).startswith("swebench:")
        swebench_payload: Dict[str, Any] = {}
        if is_swebench or self.kind == "swebench":
            from local_llm_adk.benchmarks.swebench_evaluator import SWEBenchEvaluator
            sw_ev = SWEBenchEvaluator.evaluate(item, response)
            swebench_payload = {
                "swebench_eval": sw_ev.to_dict(),
                "task_success": bool(sw_ev.task_success),
                "localization_score": float(sw_ev.localization_score),
                "ast_sandbox_score": float(sw_ev.ast_sandbox_score),
                "patch_alignment_score": float(sw_ev.patch_alignment_score),
                "test_verification_score": float(sw_ev.test_verification_score),
            }
            if self.kind == "swebench":
                return {
                    **base,
                    **swebench_payload,
                    "score": float(sw_ev.quality_score),
                    "judge_fallback": False,
                    "critique": sw_ev.rationale[:600],
                }
        if self.kind == "keywords":
            return {**base, **swebench_payload, "score": kw, "judge_fallback": kw is None, "critique": "keyword recall"}
        reference, label = item.get("reference"), REF_LABEL_BASELINE
        if is_swebench and reference:
            label = REF_LABEL_SWEBENCH_GOLD
        elif kws:
            reference, label = ", ".join(kws), REF_LABEL_KEYFACTS
        elif item.get("expected_keywords"):
            reference = None   # tous les mots-clés sont dans l'énoncé : aucune information utile pour le juge
        if self.no_reference:
            reference = None
        llm_j = self._llm_judgement(item, response, reference, label)
        iid_str = str(item.get("id", ""))
        cat_str = str(item.get("category", "")).upper()
        is_polyglot_exec_item = (
            iid_str.startswith(("polyglot_", "deepswe:", "app:"))
            or cat_str in ("CODE_PYTHON", "CODE_RUST", "CODE_NODEJS", "COMPLETE_APP")
        )
        if self.sandbox_blend and is_polyglot_exec_item and not llm_j.get("judge_fallback") and llm_j.get("score") is not None:
            from local_llm_adk.architectures.adk_parallel_forge_moa import _verify_polyglot_code_in_sandbox
            poly_ok, poly_err, poly_det = _verify_polyglot_code_in_sandbox(response)
            langs_tested = poly_det.get("languages_tested") or []
            real_exec_pass = bool(poly_ok and len(langs_tested) > 0)
            s_llm = float(llm_j["score"])
            s_exec = 100.0 if real_exec_pass else 0.0
            blended_score = round(0.50 * s_llm + 0.50 * s_exec, 3)
            exec_tag = (
                f"[SANDBOX PASS ({','.join(langs_tested)})] "
                if real_exec_pass
                else f"[SANDBOX FAIL: {poly_err[:160]}] "
            )
            llm_j = {
                **llm_j,
                "llm_raw_score": s_llm,
                "polyglot_sandbox_ok": real_exec_pass,
                "polyglot_sandbox_score": s_exec,
                "polyglot_languages_tested": langs_tested,
                "polyglot_sandbox_error": poly_err[:400],
                "score": blended_score,
                "critique": (exec_tag + str(llm_j.get("critique", "")))[:600],
            }
        return {**base, **swebench_payload, **llm_j}


# --------------------------------------------------------------------------------------
# Métriques & Fonction d'Objectif Dépendante de la Complexité de la Tâche
# --------------------------------------------------------------------------------------
# Chaque catégorie de tâche possède un objectif de vitesse (SLA_s) et de longueur adapté à sa complexité :
#   Objectif(c) = Q - w_cost(c) * cost_units - w_latency(c) * latency_s
# avec w_latency(c) = 4.0 / SLA_s(c) (une tâche qui répond pile à son SLA perd 4.0 pts sur 100).
TASK_OBJECTIVE_SPECS: Dict[str, Dict[str, Any]] = {
    "FAST_GENERAL": {
        "label": "Questions rapides / Général (SLA ≤ 5s)",
        "sla_s": 5.0,
        "w_latency": 0.80,
        "w_cost": 0.020,
    },
    "CODE": {
        "label": "Code, Algorithmes & Architecture logicielle (SLA ≤ 20s)",
        "sla_s": 20.0,
        "w_latency": 0.20,
        "w_cost": 0.005,
    },
    "RESEARCH": {
        "label": "Recherche, STEM, Math, Logique & Analyse (SLA ≤ 30s)",
        "sla_s": 30.0,
        "w_latency": 0.15,
        "w_cost": 0.004,
    },
    "LONG_DOC": {
        "label": "Rédaction de longs documents & Rapports (SLA ≤ 90s)",
        "sla_s": 90.0,
        "w_latency": 0.05,
        "w_cost": 0.000,
    },
}

_TASK_CODE_HINTS = (
    "```", "def ", "class ", "python", "function", "fonction", "algorithm",
    "algorithme", "bug", "regex", "sql", "javascript", "typescript", "bash",
    "shell", "c++", "rust", "golang", "html", "css", "json", "programa",
    "programme", "code ", "coding", "script", "compile", "runtime", "malbolge",
    "assembly", "leetcode", "complexity",
)

_TASK_LONG_DOC_HINTS = (
    "long document", "comprehensive report", "detailed report", "full report",
    "research report", "technical report", "economic report", "write an exhaustive",
    "exhaustive ", "developer handbook", "handbook", "manual",
    "write an essay", "write a detailed", "write a comprehensive", "in-depth report",
    "in-depth analysis", "rapport complet", "rapport détaillé", "1000 words",
    "1500 words", "2000 words", "3000 words", "4000 words", "500 words", "800 words",
    "business plan", "whitepaper", "article complet", "guide complet",
    "multiple sections", "step-by-step guide", "synthèse complète", "long_document",
    "write a blog post", "write an article", "write a speech", "write a story",
    "write a short story", "write a letter", "cover letter", "formal letter",
    "draft a proposal", "write a proposal", "press release", "case study",
    "literature review", "research paper", "monograph", "dissertation",
    "rédige un rapport", "écris un essai", "écris un article", "rédige une synthèse",
)

_TASK_RESEARCH_HINTS = (
    "physics", "physique", "chemistry", "chimie", "biology", "biologie",
    "astronomy", "astronomie", "thermodynamics", "quantum", "wavelength",
    "frequency", "velocity", "acceleration", "gravity", "orbital", "energy",
    "photon", "electron", "atom", "molecule", "chemical", "reaction",
    "temperature", "pressure", "voltage", "current", "resistor", "circuit",
    "u-factor", "insulation", "thermal", "parsec", "light-year", "planet",
    "galaxy", "solar", "isotope", "enzyme", "protein", "dna", "rna",
    "species", "extinct", "taxonomy", "calorie", "kcal", "nutrient",
    "sodium", "vitamin", "metabolism", "clinical", "symptom", "diagnosis",
    "calculate", "calculer", "compute", "prove", "proof", "démontrer",
    "theorem", "théorème", "equation", "équation", "formula", "formule",
    "derivative", "integral", "matrix", "probability", "probabilité",
    "statistics", "variance", "standard deviation", "logarithm", "prime",
    "modulo", "combinatorics", "permutation", "deduce", "syllogism",
    "logic", "premise", "history", "historical", "histoire", "century",
    "siècle", "emperor", "dynasty", "treaty", "constitution", "amendment",
    "gdp", "inflation", "interest rate", "macroeconomic", "market",
    "efficiency", "economic", "philosopher", "philosophy", "epistemology",
    "theory", "hypothesis", "compare and contrast", "what is the difference",
    "what does ", "how does ", "why does ", "why is ", "explain the ",
    "explain why", " explain ", "according to ", "who was ", "when did ",
    "policy", "règlement", "politique", "avenant", "addendum", "compliance",
)


def classify_task_complexity(instruction: str, item_id: str = "", category: str = "") -> str:
    """Classifie déterministement une requête en {FAST_GENERAL, CODE, RESEARCH, LONG_DOC}."""
    low = " " + (instruction or "").lower() + " "
    cat_up = (category or "").upper()
    if item_id.startswith("app:") or cat_up == "COMPLETE_APP":
        return "LONG_DOC"
    if (
        item_id.startswith(("swebench:", "deepswe:", "polyglot_"))
        or cat_up in ("CODE", "CODE_AST_INVARIANT", "CODE_PYTHON", "CODE_RUST", "CODE_NODEJS", "CODE_JS")
    ):
        return "CODE"
    if (
        item_id.startswith("lf")
        or "LONG_FORM" in cat_up
        or item_id == "can:long_document_economic_report"
        or any(h in low for h in _TASK_LONG_DOC_HINTS)
    ):
        return "LONG_DOC"
    if any(h in low for h in _TASK_CODE_HINTS):
        return "CODE"
    if len((instruction or "").split()) > 140:
        return "LONG_DOC"
    if (
        cat_up in ("SCIENTIFIC_GROUNDING", "NON_MONOTONIC_LOGIC", "POLICY_RECONCILIATION", "SYSTEM_ARCHITECTURE", "DEEP_COMPLEX_SYNTHESIS")
        or any(h in low for h in _TASK_RESEARCH_HINTS)
    ):
        return "RESEARCH"
    return "FAST_GENERAL"


def objective_weights(task_cat: str) -> Tuple[float, float]:
    """Retourne (w_cost, w_latency) pour la catégorie de complexité `task_cat`."""
    spec = TASK_OBJECTIVE_SPECS.get(task_cat) or TASK_OBJECTIVE_SPECS["FAST_GENERAL"]
    return float(spec["w_cost"]), float(spec["w_latency"])


def composite(*, quality: float, latency_s: float, cost_units: float,
              w_cost: Optional[float] = None, w_latency: Optional[float] = None,
              task_cat: Optional[str] = None) -> float:
    """Score d'objectif du dépôt : pondéré par catégorie de tâche si `task_cat` est fourni, sinon poids standard."""
    if task_cat is not None and (w_cost is None or w_latency is None):
        wc, wl = objective_weights(task_cat)
        if w_cost is None:
            w_cost = wc
        if w_latency is None:
            w_latency = wl
    if w_cost is None:
        w_cost = W_COST
    if w_latency is None:
        w_latency = W_LATENCY
    return round(quality - w_cost * cost_units - w_latency * latency_s, 3)


def pct(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


def bootstrap_ci(deltas: List[float], n_boot: int = 2000, seed: int = 7, alpha: float = 0.05) -> Tuple[Optional[float], Optional[float]]:
    if len(deltas) < 2:
        return None, None
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(rng.choice(deltas) for _ in range(n)) / n for _ in range(n_boot))
    return round(means[int(alpha / 2 * n_boot)], 3), round(means[int((1 - alpha / 2) * n_boot) - 1], 3)


# --------------------------------------------------------------------------------------
# Stockage des runs
# --------------------------------------------------------------------------------------
def bootstrap_p_le_zero(deltas: List[float], n_boot: int = 4000, seed: int = 11) -> Optional[float]:
    """p unilatéral bootstrap ≈ P(moyenne ≤ 0) sous rééchantillonnage (pour la correction de Holm)."""
    if len(deltas) < 3:
        return None
    rng = random.Random(seed)
    n = len(deltas)
    le = 0
    for _ in range(n_boot):
        if statistics.fmean(rng.choice(deltas) for _ in range(n)) <= 0:
            le += 1
    return (le + 1) / (n_boot + 1)


def holm(pvals: List[Optional[float]], alpha: float = 0.05) -> List[bool]:
    """Correction de Holm-Bonferroni : True = significatif après correction."""
    idx = sorted([i for i, p in enumerate(pvals) if p is not None], key=lambda i: pvals[i])
    m = len(idx)
    out = [False] * len(pvals)
    for rank, i in enumerate(idx):
        if pvals[i] <= alpha / (m - rank):
            out[i] = True
        else:
            break
    return out


def now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def run_dir(run_id: str) -> Path:
    p = Path(run_id)
    if p.is_dir():
        return p
    return RUNS_DIR / run_id


def append_jsonl(path: Path, record: Dict[str, Any], lock: Optional[threading.Lock] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    if lock:
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
    else:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # ligne tronquée par une interruption : ignorée, sera régénérée
    return out


def latest_by_id(records: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    d: Dict[str, Dict[str, Any]] = {}
    for r in records:
        d[r["id"]] = r
    return d


def load_run(run_id: str, judge_sig: Optional[str] = None) -> Dict[str, Any]:
    rd = run_dir(run_id)
    meta = _load_json(rd / "meta.json") if (rd / "meta.json").exists() else {}
    responses = latest_by_id(read_jsonl(rd / "responses.jsonl"))
    judge_files = sorted(rd.glob("judgements__*.jsonl"))
    if judge_sig is None and judge_files:
        judge_sig = max(judge_files, key=lambda p: p.stat().st_size).name[len("judgements__"):-len(".jsonl")]
    judgements = latest_by_id(read_jsonl(rd / f"judgements__{judge_sig}.jsonl")) if judge_sig else {}
    return {"dir": rd, "run_id": rd.name, "meta": meta, "responses": responses,
            "judgements": judgements, "judge_sig": judge_sig,
            "judge_sigs": [p.name[len("judgements__"):-len(".jsonl")] for p in judge_files]}


def rows_for_run(run: Dict[str, Any], cost_basis: str = "words", objective_mode: str = "category") -> List[Dict[str, Any]]:
    """Joint réponses + jugements ; calcule le score d'objectif par catégorie (`category`) et uniforme (`uniform`)."""
    rows = []
    for rid, r in run["responses"].items():
        j = run["judgements"].get(rid, {})
        cost = r.get("gen_tokens") if (cost_basis == "tokens" and r.get("gen_tokens") is not None) else r.get("output_words", 0)
        q = j.get("score")
        valid = (not r.get("error")) and not r.get("backend_fallbacks") and q is not None and not j.get("judge_fallback")
        tcat = classify_task_complexity(r.get("instruction", ""), rid, str(r.get("category") or ""))
        wc, wl = objective_weights(tcat)
        row = {
            "id": rid, "dataset": r.get("dataset"), "category": r.get("category"),
            "task_category": tcat, "w_cost": wc, "w_latency": wl,
            "routed": (r.get("arch_metadata") or {}).get("routed_category")
                      or (r.get("arch_metadata") or {}).get("category_routed")
                      or (r.get("arch_metadata") or {}).get("category"),
            "latency_s": r.get("latency_s", 0.0), "output_words": r.get("output_words", 0),
            "gen_tokens": r.get("gen_tokens"), "llm_calls": r.get("llm_calls"),
            "quality": q, "keyword_recall": j.get("keyword_recall"), "critique": j.get("critique", ""),
            "error": r.get("error"), "backend_fallbacks": r.get("backend_fallbacks", 0),
            "judge_fallback": j.get("judge_fallback", False), "valid": bool(valid),
        }
        row["composite_uniform"] = composite(quality=q, latency_s=row["latency_s"], cost_units=cost or 0, w_cost=W_COST, w_latency=W_LATENCY) if q is not None else None
        row["composite_category"] = composite(quality=q, latency_s=row["latency_s"], cost_units=cost or 0, task_cat=tcat) if q is not None else None
        row["composite_quality20"] = composite(quality=q, latency_s=row["latency_s"], cost_units=0, w_cost=0.0, w_latency=QUALITY20_W_LATENCY) if q is not None else None
        row["composite"] = _select_objective(row, "composite", objective_mode)
        # Intention de traiter (ITT) : un échec du CANDIDAT (erreur, repli backend, réponse vide) compte 0 ;
        # seul un échec du JUGE (ou l'absence de jugement) retire l'item. Évite le biais de survivance.
        cand_fail = bool(r.get("error")) or bool(r.get("backend_fallbacks")) or not (r.get("response") or "").strip()
        row["candidate_failure"] = cand_fail
        if cand_fail:
            row["itt_quality"] = 0.0
        elif q is not None and not j.get("judge_fallback"):
            row["itt_quality"] = q
        else:
            row["itt_quality"] = None
        row["itt_composite_uniform"] = (
            composite(quality=row["itt_quality"], latency_s=row["latency_s"], cost_units=cost or 0, w_cost=W_COST, w_latency=W_LATENCY)
            if row["itt_quality"] is not None else None
        )
        row["itt_composite_category"] = (
            composite(quality=row["itt_quality"], latency_s=row["latency_s"], cost_units=cost or 0, task_cat=tcat)
            if row["itt_quality"] is not None else None
        )
        row["itt_composite_quality20"] = (
            composite(quality=row["itt_quality"], latency_s=row["latency_s"], cost_units=0, w_cost=0.0, w_latency=QUALITY20_W_LATENCY)
            if row["itt_quality"] is not None else None
        )
        row["itt_composite"] = _select_objective(row, "itt_composite", objective_mode)
        rows.append(row)
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    v = [r for r in rows if r["valid"]]
    lat = [r["latency_s"] for r in rows if not r.get("error")]
    def m(key: str, src: List[Dict[str, Any]]) -> Optional[float]:
        vals = [r[key] for r in src if r.get(key) is not None]
        return round(statistics.fmean(vals), 3) if vals else None
    per_cat: Dict[str, Dict[str, Any]] = {}
    for cat in TASK_OBJECTIVE_SPECS:
        c_rows = [r for r in rows if r.get("task_category") == cat]
        if c_rows:
            c_lat = [r["latency_s"] for r in c_rows if not r.get("error")]
            per_cat[cat] = {
                "n": len(c_rows),
                "itt_quality_mean": m("itt_quality", c_rows),
                "itt_composite_mean": m("itt_composite", c_rows),
                "itt_composite_category_mean": m("itt_composite_category", c_rows),
                "itt_composite_uniform_mean": m("itt_composite_uniform", c_rows),
                "itt_composite_quality20_mean": m("itt_composite_quality20", c_rows),
                "latency_mean": round(statistics.fmean(c_lat), 3) if c_lat else None,
                "words_mean": m("output_words", c_rows),
            }
    return {
        "n_total": len(rows), "n_valid": len(v),
        "n_errors": sum(1 for r in rows if r.get("error")),
        "n_backend_fallback": sum(1 for r in rows if r.get("backend_fallbacks")),
        "n_judge_fallback": sum(1 for r in rows if r.get("judge_fallback")),
        "n_unjudged": sum(1 for r in rows if r.get("quality") is None and not r.get("judge_fallback")),
        "candidate_failure_rate": round(100.0 * sum(1 for r in rows if r.get("candidate_failure")) / len(rows), 2) if rows else None,
        "itt_quality_mean": m("itt_quality", rows),
        "itt_composite_mean": m("itt_composite", rows),
        "itt_composite_category_mean": m("itt_composite_category", rows),
        "itt_composite_uniform_mean": m("itt_composite_uniform", rows),
        "itt_composite_quality20_mean": m("itt_composite_quality20", rows),
        "quality_mean": m("quality", v),
        "composite_mean": m("composite", v),
        "composite_category_mean": m("composite_category", v),
        "composite_uniform_mean": m("composite_uniform", v),
        "composite_quality20_mean": m("composite_quality20", v),
        "keyword_recall_mean": m("keyword_recall", rows),
        "latency_mean": round(statistics.fmean(lat), 3) if lat else None,
        "latency_p50": pct(lat, 50), "latency_p90": pct(lat, 90),
        "words_mean": m("output_words", rows), "gen_tokens_mean": m("gen_tokens", rows),
        "llm_calls_mean": m("llm_calls", rows),
        "per_category": per_cat,
    }


def cofailure_by_category(named_runs: List[Tuple[str, List[Dict[str, Any]]]], tau: float = 70.0) -> Dict[str, Any]:
    """Calcule le taux de co-défaillance β(τ), β_indép, la corrélation ρ, n_eff et le plafond Oracle par catégorie."""
    import math
    by_name = {name: {r["id"]: r for r in rows if r.get("itt_quality") is not None} for name, rows in named_runs}
    names = [name for name, _ in named_runs]
    if not names:
        return {}
    common_ids = sorted(set.intersection(*(set(by_name[nm].keys()) for nm in names)))
    first_map = by_name[names[0]]
    cat_ids: Dict[str, List[str]] = {cat: [] for cat in TASK_OBJECTIVE_SPECS}
    for iid in common_ids:
        tcat = first_map[iid].get("task_category") or "FAST_GENERAL"
        cat_ids.setdefault(tcat, []).append(iid)
    cat_ids["GLOBAL"] = common_ids

    out: Dict[str, Any] = {}
    for cat, iids in cat_ids.items():
        if not iids:
            continue
        n = len(iids)
        fails = {nm: [1 if by_name[nm][i]["itt_quality"] < tau else 0 for i in iids] for nm in names}
        fail_rates = {nm: round(100.0 * sum(fails[nm]) / n, 2) for nm in names}
        co_all = sum(1 for idx in range(n) if all(fails[nm][idx] == 1 for nm in names)) / n
        indep_all = 1.0
        for nm in names:
            indep_all *= (sum(fails[nm]) / n)
        rhos = []
        for idx1 in range(len(names)):
            for idx2 in range(idx1 + 1, len(names)):
                m1, m2 = names[idx1], names[idx2]
                p1, p2 = sum(fails[m1]) / n, sum(fails[m2]) / n
                p11 = sum(1 for k in range(n) if fails[m1][k] == 1 and fails[m2][k] == 1) / n
                denom = math.sqrt(max(1e-9, p1 * (1.0 - p1) * p2 * (1.0 - p2)))
                rhos.append((p11 - p1 * p2) / denom if denom > 1e-6 else 0.0)
        rho_bar = statistics.fmean(rhos) if rhos else 0.0
        k = len(names)
        n_eff = k / (1.0 + (k - 1) * max(0.0, rho_bar)) if k > 1 else 1.0
        oracle_q = statistics.fmean(max(by_name[nm][i]["itt_quality"] for nm in names) for i in iids)
        oracle_obj = statistics.fmean(max(by_name[nm][i]["itt_composite_category"] for nm in names) for i in iids)
        out[cat] = {
            "n": n,
            "tau": tau,
            "fail_rates_pct": fail_rates,
            "beta_pct": round(100.0 * co_all, 2),
            "beta_count": sum(1 for idx in range(n) if all(fails[nm][idx] == 1 for nm in names)),
            "beta_indep_pct": round(100.0 * indep_all, 2),
            "rho_mean": round(rho_bar, 3),
            "n_eff": round(n_eff, 2),
            "oracle_quality": round(oracle_q, 2),
            "oracle_objective": round(oracle_obj, 2),
        }
    return out


def list_runs() -> List[Path]:
    if not RUNS_DIR.exists():
        return []
    return sorted([p for p in RUNS_DIR.iterdir() if (p / "meta.json").exists()], key=lambda p: p.stat().st_mtime)


def median_latency_for_target(target_name: str) -> Optional[float]:
    lats: List[float] = []
    for rd in list_runs():
        try:
            if _load_json(rd / "meta.json").get("target") != target_name:
                continue
        except Exception:
            continue
        lats += [r.get("latency_s", 0.0) for r in read_jsonl(rd / "responses.jsonl") if not r.get("error")]
    return round(statistics.median(lats), 2) if lats else None


def git_sha() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"
