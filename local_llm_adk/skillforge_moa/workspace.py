"""Espace de travail d'une tâche : tous les résultats intermédiaires sont écrits sur disque (point 12).

Arborescence : `<root>/<horodatage>_<empreinte>/` avec `project/` (fichiers produits), `thoughts/` (CoT, GoT, sorties
de skills), `analysis/` (analyses d'exécution), `completeness/` (évaluations par tour), `events.jsonl` (trace),
`jtms.json` (état du JTMS de la tâche). Les étapes suivantes lisent ces fichiers plutôt que la mémoire de conversation.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from local_llm_adk.skillforge_moa.project_runner import list_project_files, safe_join


class Workspace:
    SUBDIRS = ("project", "thoughts", "analysis", "completeness", "got")

    def __init__(self, root: Path) -> None:
        self.root = root
        self.project = root / "project"
        for d in self.SUBDIRS:
            (root / d).mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0

    @classmethod
    def create(cls, base_dir: Path, prompt: str) -> "Workspace":
        sha = hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()[:10]
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        root = base_dir / f"{stamp}_{sha}"
        n = 1
        while root.exists():
            n += 1
            root = base_dir / f"{stamp}_{sha}_{n}"
        ws = cls(root)
        ws.write_text("task.md", prompt or "")
        return ws

    def next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def path(self, rel: str) -> Path:
        return safe_join(self.root, rel)

    def write_text(self, rel: str, text: str) -> Path:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text or "", encoding="utf-8")
        return p

    def write_json(self, rel: str, data: Any) -> Path:
        return self.write_text(rel, json.dumps(data, ensure_ascii=False, indent=2, default=str))

    def read_text(self, rel: str, default: str = "") -> str:
        p = self.path(rel)
        return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else default

    def read_json(self, rel: str, default: Any = None) -> Any:
        p = self.path(rel)
        if not p.is_file():
            return default
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return default

    def event(self, kind: str, **fields: Any) -> Dict[str, Any]:
        rec = {"ts": round(time.time(), 3), "seq": self.next_seq(), "kind": kind, **fields}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            with open(self.root / "events.jsonl", "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return rec

    def project_files(self) -> list:
        return list_project_files(self.project)

    def project_tree_hash(self) -> str:
        h = hashlib.sha256()
        for rel in self.project_files():
            h.update(rel.encode("utf-8"))
            h.update(hashlib.sha256((self.project / rel).read_bytes()).digest())
        return h.hexdigest()[:12]

    def snapshot_name(self, prefix: str, ext: str = "md", label: Optional[str] = None) -> str:
        seq = self.next_seq()
        tag = f"_{label}" if label else ""
        return f"{prefix}/{seq:03d}{tag}.{ext}"
