#!/usr/bin/env python3
"""build_holdout_v4.py — Holdout scellé v4 (`pholdout_v4_*`), construit après la revue critique du 2026-10-24.

Pourquoi un v4 :
  * `pholdout_v2_60` et `pholdout_v3_60` sont CONTAMINÉS : réutilisés par plusieurs hypothèses le 2026-10-21 et
    utilisés pour concevoir des architectures (revue : output/2026-10-24_1421_revue_critique_resultats_21_24_oct.md).

Règles (moa-scientific-rigor G1-G3) :
  * Bases : partition holdout (`partition_of == "holdout"`, sel `moa-holdout-v1`) MOINS les bases déjà exposées
    dans `holdout60` (21 accès), `pholdout_v2_60` et `pholdout_v3_60` → 102 bases.
  * Le générateur (Gemini) ne reçoit QUE l'énoncé original et les variantes v1/v2/v3 à NE PAS répéter ; aucune
    réponse de référence, aucun score, aucune sortie de modèle.
  * Mode STANDARD uniquement : même catégorie de tâche, ton, format et difficulté que l'original (pas de
    re-ciblage vers les composants des architectures, contrairement aux tranches NUMERIC/CODE/LONG_DOC de v3).
  * Contrôle strict : similarité ≤ 0.80 à l'original et à v1/v2/v3, même alphabet ; sinon l'item est REJETÉ
    (v3 conservait la dernière tentative même en échec).
  * Scellement : `output/research/holdout_v4_seal.json` (suivi par git) contient l'empreinte sha256 du fichier de
    données (non suivi : `data/perturbed/`), la liste des bases et la politique d'accès. Le harnais refuse de
    charger `pholdout_v4_*` si l'empreinte ne correspond plus.
  * Le constructeur n'affiche jamais les énoncés générés (seulement des compteurs et des similarités).

Usage : .venv/bin/python .agents/skills/moa-scientific-rigor/scripts/build_holdout_v4.py [--workers 8] [--seal]
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"))

import moa_lab as L  # noqa: E402

PERTURBED_DIR = ROOT / "data" / "perturbed"
VARIANT_FILES = {
    "v1": PERTURBED_DIR / "alpaca_perturbed_v1.json",
    "v2": PERTURBED_DIR / "alpaca_perturbed_v2_holdout.json",
    "v3": PERTURBED_DIR / "alpaca_perturbed_v3_holdout.json",
}
OUT_FILE = PERTURBED_DIR / "alpaca_perturbed_v4_holdout.json"
SEAL_FILE = ROOT / "output" / "research" / "holdout_v4_seal.json"
GEN_MODEL = "gemini-2.5-flash"
GEN_TEMPERATURE = 0.60
MAX_SIMILARITY = 0.80
VERSION = "v4"
EXPOSED_SUITES = ("holdout60", "pholdout_v2_60", "pholdout_v3_60")

BASE_PROMPT = """You are building a SEALED HOLDOUT benchmark prompt (counterfactual variant v4) used to evaluate
local LLMs without data leakage or memorization.

You are given the ORIGINAL public prompt and up to three PREVIOUS variants. Write ONE new prompt that:
- keeps the same task category, tone, output format and difficulty level as the ORIGINAL;
- changes the phrasing AND every specific entity, number, date, example or subject detail, so that the
  correct answer is genuinely different from the answers to the ORIGINAL and to the previous variants;
- does NOT reuse the entities, numbers or specific subjects of the previous variants;
- keeps the EXACT SAME language as the ORIGINAL;
- contains no answer, hint or meta-commentary.

ORIGINAL PROMPT:
<<<
{orig_prompt}
>>>
{previous_block}
Return ONLY a valid JSON object: {{"perturbed_v4": "<the new prompt>", "answer_changes": true}}"""

RETRY_HINT = (
    "\n\nIMPORTANT: your previous attempt was too similar to the ORIGINAL or to a previous variant. "
    "Rewrite the phrasing completely and change every specific subject, number and entity."
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _script(s: str) -> str:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return "none"
    latin = sum(1 for c in letters if ord(c) < 0x250)
    return "latin" if latin / len(letters) > 0.7 else "other"


def _sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def check_v4(orig: str, previous: Dict[str, str], cand: str) -> Optional[str]:
    """None si la variante est acceptable, sinon la raison du rejet."""
    if not cand or not cand.strip():
        return "vide"
    if _norm(cand) == _norm(orig) or any(_norm(cand) == _norm(p) for p in previous.values() if p):
        return "identique à une version existante"
    s_orig = _sim(orig, cand)
    if s_orig > MAX_SIMILARITY:
        return f"trop proche de l'original (sim={s_orig:.2f})"
    for name, prev in previous.items():
        s = _sim(prev, cand)
        if s > MAX_SIMILARITY:
            return f"trop proche de {name} (sim={s:.2f})"
    if _script(orig) != _script(cand):
        return "alphabet/langue différent"
    return None


def base_pool() -> List[Dict[str, Any]]:
    holdout = L._load_suite_original("holdout_all")
    exposed = set()
    for suite in EXPOSED_SUITES:
        for it in L.load_suite(suite):
            exposed.add(it.get("orig_id") or it["id"])
    return [it for it in holdout if it["id"] not in exposed]


def _load_variants() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for name, path in VARIANT_FILES.items():
        out[name] = json.loads(path.read_text(encoding="utf-8")).get("items", {}) if path.exists() else {}
    return out


class Generator:
    def __init__(self) -> None:
        from google.genai import types
        from local_llm_adk.evaluators.gemini_judge import GeminiJudge

        self.types = types
        self.judge = GeminiJudge(model_name=GEN_MODEL)
        self.client = self.judge.client

    def __call__(self, prompt: str) -> Dict[str, Any]:
        last: Optional[Exception] = None
        for attempt in range(4):
            try:
                r = self.client.models.generate_content(
                    model=GEN_MODEL,
                    contents=prompt,
                    config=self.types.GenerateContentConfig(
                        temperature=GEN_TEMPERATURE, response_mime_type="application/json"
                    ),
                )
                data = json.loads(r.text)
                return data[0] if isinstance(data, list) else data
            except Exception as exc:  # noqa: BLE001 — repli explicite, re-levé après 4 essais
                last = exc
                self.client = self.judge._init_gcloud_fallback_client() or self.client
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Échec de génération Gemini : {last}")


def build_one(gen: Generator, it: Dict[str, Any], variants: Dict[str, Dict[str, Any]]) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
    orig_id, orig = it["id"], it["instruction"]
    previous = {name: str((variants[name].get(orig_id) or {}).get("instruction") or "") for name in VARIANT_FILES}
    prev_block = "".join(
        f"\nPREVIOUS VARIANT {name.upper()} (DO NOT REUSE ITS ENTITIES, NUMBERS OR SUBJECT):\n<<<\n{txt}\n>>>\n"
        for name, txt in previous.items()
        if txt
    )
    base = BASE_PROMPT.format(orig_prompt=orig, previous_block=prev_block)
    why: Optional[str] = None
    for attempt in range(3):
        data = gen(base + (RETRY_HINT if attempt else ""))
        cand = str(data.get("perturbed_v4") or "").strip()
        why = check_v4(orig, previous, cand)
        if why is None:
            rec = {
                "orig_id": orig_id,
                "instruction": cand,
                "kind": "counterfactual_v4_standard",
                "target_slice": "STANDARD",
                "answer_changes": True,
                "similarity_to_orig": round(_sim(orig, cand), 3),
                **{f"similarity_to_{n}": round(_sim(p, cand), 3) for n, p in previous.items() if p},
            }
            return orig_id, rec, None
    return orig_id, None, why


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def write_seal(db: Dict[str, Any]) -> Dict[str, Any]:
    file_sha = hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()
    builder_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    seal = {
        "version": VERSION,
        "sealed_at": dt.datetime.now().isoformat(timespec="seconds"),
        "sha256": file_sha,
        "data_file": str(OUT_FILE.relative_to(ROOT)),
        "builder": str(Path(__file__).resolve().relative_to(ROOT)),
        "builder_sha256": builder_sha,
        "git_head_at_seal": _git_head(),
        "generator_model": GEN_MODEL,
        "temperature": GEN_TEMPERATURE,
        "max_similarity": MAX_SIMILARITY,
        "exclusion_rule": "holdout_all moins les bases de " + ", ".join(EXPOSED_SUITES),
        "n_items": len(db["items"]),
        "n_rejected": len(db["rejected"]),
        "base_ids": sorted(db["items"].keys(), key=lambda x: int(x.split(":")[1])),
        "access_policy": (
            "Confirmation uniquement (--hypothesis + --confirm-holdout), code commité (arbre propre), "
            "au plus UN run par (hypothèse, suite, cible) ; aucun énoncé n'est lu par les concepteurs."
        ),
    }
    SEAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEAL_FILE.write_text(json.dumps(seal, indent=2, ensure_ascii=False), encoding="utf-8")
    return seal


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seal", action="store_true", help="écrire le sceau après génération")
    ap.add_argument("--dry-run", action="store_true", help="compter la population sans appeler Gemini")
    args = ap.parse_args()

    pool = base_pool()
    if args.limit:
        pool = pool[: args.limit]
    if SEAL_FILE.exists():
        print(f"✗ Holdout v4 déjà scellé ({SEAL_FILE.relative_to(ROOT)}) : régénération interdite.")
        return 2
    print(f"▶ Holdout v4 : {len(pool)} bases (holdout_all moins {', '.join(EXPOSED_SUITES)})")
    if args.dry_run:
        return 0

    variants = _load_variants()
    db: Dict[str, Any] = json.loads(OUT_FILE.read_text(encoding="utf-8")) if OUT_FILE.exists() else {}
    db.setdefault("meta", {
        "version": VERSION,
        "generator_model": GEN_MODEL,
        "temperature": GEN_TEMPERATURE,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "partition_salt": L.HOLDOUT_SALT,
        "source": "partition holdout AlpacaEval, bases jamais exposées dans holdout60 / pholdout_v2_60 / pholdout_v3_60",
    })
    db.setdefault("items", {})
    db.setdefault("rejected", {})
    todo = [it for it in pool if it["id"] not in db["items"]]
    gen = Generator()
    lock = threading.Lock()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(build_one, gen, it, variants) for it in todo]
        for fut in as_completed(futs):
            oid, rec, why = fut.result()
            with lock:
                done += 1
                if rec:
                    db["items"][oid] = rec
                    db["rejected"].pop(oid, None)
                else:
                    db["rejected"][oid] = why
                if done % 20 == 0 or done == len(todo):
                    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
                    OUT_FILE.write_text(json.dumps(db, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(f"  [{done}/{len(todo)}] acceptés={len(db['items'])} rejetés={len(db['rejected'])}")
    OUT_FILE.write_text(json.dumps(db, indent=2, ensure_ascii=False), encoding="utf-8")
    sims = [v["similarity_to_orig"] for v in db["items"].values()]
    if sims:
        print(f"✓ {len(db['items'])} acceptés, {len(db['rejected'])} rejetés ; similarité moyenne à l'original {sum(sims) / len(sims):.3f}")
    if args.seal:
        seal = write_seal(db)
        print(f"✓ Scellé : sha256={seal['sha256'][:16]}… n={seal['n_items']} → {SEAL_FILE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
