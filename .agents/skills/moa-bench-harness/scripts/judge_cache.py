#!/usr/bin/env python3
"""
judge_cache.py — Mémoïsation append-only des jugements LLM (skill `moa-bench-harness`, revue 2026-10-24 §3.6 / §5.6).

Constat de la revue : des textes identiques octet pour octet étaient re-notés différemment (±5 à ±22 points ; un même
refus noté 10 ou 90), ce qui fabriquait des écarts « significatifs » sans aucun changement de réponse.

Règle : (signature du juge, id d'item, énoncé, texte de la réponse) → une seule note : la première écrite.
  * Fichier : output/judge_cache/<signature>.jsonl (une ligne par clé, append-only ; `MOA_JUDGE_CACHE_DIR` pour un autre
    dossier). Clé = sha256 du quadruplet. Les jugements en échec (judge_fallback) ne sont jamais mis en cache.
  * Sûr entre threads (verrou) et entre processus (flock + relecture de la fin du fichier avant chaque écriture) :
    si deux écrivains jugent la même clé en même temps, le premier enregistrement écrit fait foi pour les deux.

Usage autonome (statistiques) :
  .venv/bin/python .agents/skills/moa-bench-harness/scripts/judge_cache.py [--dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

try:  # verrou inter-processus (macOS / Linux)
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CACHE_DIR = REPO_ROOT / "output" / "judge_cache"
# Champs d'un jugement restitués par le cache (les champs d'en-tête id / judge / judged_at restent ceux de l'appelant)
JUDGEMENT_FIELDS = ("score", "judge_fallback", "critique", "is_refusal", "language_match", "scores", "double_judged",
                    "critique_2", "is_refusal_2", "first_memoized", "judge_api_model")


def default_cache_dir() -> Path:
    env = os.environ.get("MOA_JUDGE_CACHE_DIR", "").strip()
    return Path(env) if env else DEFAULT_CACHE_DIR


def safe_name(signature: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", signature) or "judge"


def text_sha256(text: Optional[str]) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def make_key(signature: str, item_id: Any, instruction: Optional[str], response: Optional[str]) -> str:
    payload = json.dumps([signature, str(item_id), instruction or "", response or ""], ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def public_fields(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: rec[k] for k in JUDGEMENT_FIELDS if k in rec}


class JudgeCache:
    """Cache append-only d'une signature de juge : clé sha256 → premier jugement écrit."""

    def __init__(self, signature: str, root: Optional[Path] = None) -> None:
        self.signature = signature
        self.root = Path(root) if root else default_cache_dir()
        self.path = self.root / f"{safe_name(signature)}.jsonl"
        self._lock = threading.Lock()
        self._index: Dict[str, Dict[str, Any]] = {}
        self._offset = 0

    make_key = staticmethod(make_key)

    def _refresh_locked(self) -> None:
        """Indexe les lignes complètes ajoutées depuis la dernière lecture (autres threads ou processus)."""
        try:
            with open(self.path, "rb") as f:
                f.seek(self._offset)
                data = f.read()
        except FileNotFoundError:
            return
        end = data.rfind(b"\n")
        if end < 0:
            return
        chunk = data[:end + 1]
        self._offset += len(chunk)
        for line in chunk.splitlines():
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue  # ligne tronquée par une interruption : ignorée
            key = rec.get("key") if isinstance(rec, dict) else None
            if key and key not in self._index:  # le premier enregistrement écrit fait foi
                self._index[key] = rec

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._index.get(key)
            if rec is None:
                self._refresh_locked()
                rec = self._index.get(key)
            return dict(rec) if rec is not None else None

    def put(self, key: str, record: Dict[str, Any]) -> Dict[str, Any]:
        """Ajoute `record` si la clé est absente ; renvoie l'enregistrement qui fait foi (le premier écrit)."""
        rec = {**record, "key": key, "signature": self.signature}
        line = (json.dumps(rec, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        with self._lock:
            existing = self._index.get(key)
            if existing is not None:
                return dict(existing)
            self.root.mkdir(parents=True, exist_ok=True)
            with open(self.path, "ab") as f:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    self._refresh_locked()
                    existing = self._index.get(key)
                    if existing is not None:
                        return dict(existing)
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
                finally:
                    if fcntl is not None:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            self._index[key] = rec
            return dict(rec)

    def __len__(self) -> int:
        with self._lock:
            self._refresh_locked()
            return len(self._index)


def stats(root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    base = Path(root) if root else default_cache_dir()
    for p in sorted(base.glob("*.jsonl")):
        keys, dj, first, last = set(), 0, None, None
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("key") in keys:
                    continue
                keys.add(rec.get("key"))
                dj += int(bool(rec.get("double_judged")))
                ts = rec.get("judged_at")
                if ts:
                    first = ts if first is None or ts < first else first
                    last = ts if last is None or ts > last else last
        out[p.stem] = {"entries": len(keys), "double_judged": dj, "first": first, "last": last}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=None, help="dossier du cache (défaut : output/judge_cache ou $MOA_JUDGE_CACHE_DIR)")
    a = ap.parse_args()
    st = stats(Path(a.dir) if a.dir else None)
    if not st:
        print(f"Cache vide : {Path(a.dir) if a.dir else default_cache_dir()}")
    for sig, s in st.items():
        print(f"{sig:<60} {s['entries']:>6} entrées · {s['double_judged']:>5} doubles · {s['first']} → {s['last']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
