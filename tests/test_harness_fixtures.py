"""Fixtures partagées des tests du harnais (revue critique 2026-10-24) : faux runs, faux juge, dépôt git temporaire.

Aucun test n'appelle de vrai modèle, de vrai juge Gemini ni llama-server ; tout est écrit dans des dossiers temporaires.
"""
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / ".agents" / "skills" / "moa-bench-harness" / "scripts"
J = ROOT / ".agents" / "skills" / "moa-research-loop" / "scripts"
PY = str(ROOT / ".venv" / "bin" / "python")
for _p in (str(H), str(J)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SIG = "gemini__test__t0__ref2"


def make_run(tmp, name, suite, ids, scores, lat, words=200, target="model:toy", temp=0.2, sig=SIG,
             meta_extra=None, response_extra=None):
    """Faux run du harnais (meta.json, responses.jsonl, judgements__<sig>.jsonl) dans `tmp/name`."""
    d = Path(tmp) / name
    d.mkdir(parents=True)
    meta = {"run_id": name, "target": target, "suite": suite, "seed": 42,
            "target_details": {"target": target, "arch_kwargs": {}, "max_tokens": 1500, "temperature": temp}}
    meta.update(meta_extra or {})
    (d / "meta.json").write_text(json.dumps(meta))
    with open(d / "responses.jsonl", "w") as f:
        for i, la in zip(ids, lat):
            rec = {"id": i, "dataset": "x", "response": "ok", "latency_s": la, "output_words": words}
            rec.update(response_extra or {})
            f.write(json.dumps(rec) + "\n")
    with open(d / f"judgements__{sig}.jsonl", "w") as f:
        for i, s in zip(ids, scores):
            f.write(json.dumps({"id": i, "score": s, "judge_fallback": False}) + "\n")
    return d


def aa_runs(tmp, n=92, k=3, sd=10.0, suite="dev92", seed=0, prefix="aa"):
    """k runs A/A de la même cible (bruit gaussien autour d'une qualité « vraie » par item)."""
    import math
    import random
    rng = random.Random(seed)
    ids = [f"alpaca:{i}" for i in range(n)]
    true_q = [rng.uniform(40, 90) for _ in ids]
    runs = []
    for r in range(k):
        q = [min(100, max(0, t + rng.gauss(0, sd / math.sqrt(2)))) for t in true_q]
        la = [7 + rng.gauss(0, 0.5) for _ in ids]
        runs.append(make_run(tmp, f"{prefix}_{r}", suite, ids, q, la))
    return ids, true_q, runs


def run_cli(script, *args, env_extra=None, cwd=ROOT):
    env = {k: v for k, v in os.environ.items() if k not in ("MOA_RESEARCH_BENCHMARKS",)}
    env.update(env_extra or {})
    return subprocess.run([PY, str(script), *map(str, args)], capture_output=True, text=True, cwd=str(cwd), env=env)


class FakeGemini:
    """Faux GeminiJudge : renvoie les notes de `scores` à tour de rôle (le vrai juge varie sur un texte identique)."""

    def __init__(self, scores, refusal=False, fallback=False):
        self.scores = list(scores)
        self.refusal = refusal
        self.fallback = fallback
        self.calls = 0
        self.lock = threading.Lock()

    def evaluate(self, instruction, candidate_output, reference_output=None, reference_label="REF"):
        with self.lock:
            i = self.calls
            self.calls += 1
        if self.fallback:
            return {"score": 80.0, "is_refusal": False, "language_match": True,
                    "critique": "Evaluation fallback due to exception: test", "judge_fallback": True}
        return {"score": float(self.scores[i % len(self.scores)]), "is_refusal": self.refusal, "language_match": True,
                "critique": f"fake critique {i}", "judge_fallback": False}


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, text=True).stdout


def init_repo(path):
    """Dépôt git temporaire : un fichier de code, un journal du harnais et un rapport, tous commités."""
    path = Path(path)
    (path / "src").mkdir(parents=True)
    (path / "output" / "research").mkdir(parents=True)
    (path / "src" / "a.py").write_text("x = 1\n")
    (path / "output" / "research" / "holdout_access.jsonl").write_text("{}\n")
    (path / "output" / "2026-10-01_1200_old.md").write_text("# old\n")
    (path / ".gitignore").write_text("ignored/\n")
    git(path, "init", "-q")
    git(path, "config", "user.email", "test@example.com")
    git(path, "config", "user.name", "test")
    git(path, "config", "commit.gpgsign", "false")
    git(path, "config", "core.hooksPath", "/dev/null")   # dépôt jetable : aucun hook global
    git(path, "add", "-A")
    git(path, "commit", "-qm", "init")
    return path
