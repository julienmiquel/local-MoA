"""Tests du modèle de bruit A/A de compare_runs.py (σ_noise multi-runs, extrapolation 1/√n, --sigma)."""
import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / ".agents/skills/moa-bench-harness/scripts"
sys.path.insert(0, str(H))

import compare_runs as C  # noqa: E402
import moa_lab as L  # noqa: E402

SIG = "gemini__test__t0__ref2"


def _make_run(tmp: Path, name: str, suite: str, ids, scores, lat, words=200, target="model:toy", temp=0.2):
    d = tmp / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({
        "run_id": name, "target": target, "suite": suite, "seed": 42,
        "target_details": {"target": target, "arch_kwargs": {}, "max_tokens": 1500, "temperature": temp}}))
    with open(d / "responses.jsonl", "w") as f:
        for i, l in zip(ids, lat):
            f.write(json.dumps({"id": i, "dataset": "x", "response": "ok", "latency_s": l, "output_words": words}) + "\n")
    with open(d / f"judgements__{SIG}.jsonl", "w") as f:
        for i, s in zip(ids, scores):
            f.write(json.dumps({"id": i, "score": s, "judge_fallback": False}) + "\n")
    return d


def _aa_runs(tmp, n=92, k=3, sd=15.0, suite="dev92", seed=0):
    rng = random.Random(seed)
    ids = [f"alpaca:{i}" for i in range(n)]
    true_q = [rng.uniform(40, 90) for _ in ids]
    runs = []
    for r in range(k):
        q = [min(100, max(0, t + rng.gauss(0, sd / math.sqrt(2)))) for t in true_q]
        lat = [7 + rng.gauss(0, 0.5) for _ in ids]
        runs.append(_make_run(tmp, f"aa_{r}", suite, ids, q, lat))
    return ids, true_q, runs


def test_noise_model_recovers_item_sd(tmp_path):
    ids, _, runs = _aa_runs(tmp_path, n=400, sd=15.0)
    pool = [(L.load_run(str(d)), None) for d in runs]
    pool = [(r, L.rows_for_run(r)) for r, _ in pool]
    nm = C.noise_model(pool, False, "dev92")
    assert len(nm["pairs"]) == 3                      # C(3,2)
    assert 12.0 < nm["s_aa"] < 18.0                  # ≈ 15 (bruit qualité + latence, clipping)
    s92, s808 = C.sigma_for(nm, 92, None), C.sigma_for(nm, 808, None)
    assert s92 > s808 >= C.SIGMA_FLOOR               # décroît en 1/√n, plancher 1.0
    assert math.isclose(C.sigma_for(nm, 92, 3.3), 3.3)  # --sigma prioritaire


def test_systematic_bias_is_added(tmp_path):
    ids, true_q, runs = _aa_runs(tmp_path, n=300, sd=10.0)
    # 4e run : même cible mais +6 s de latence partout (contention) → biais de composite ≈ −4,8
    lat = [13.0 for _ in ids]
    biased = _make_run(tmp_path, "aa_biased", "dev92", ids, true_q, lat)
    pool = [(L.load_run(str(d)), None) for d in runs + [biased]]
    pool = [(r, L.rows_for_run(r)) for r, _ in pool]
    nm = C.noise_model(pool, False, "dev92")
    assert nm["bias"] > 3.0
    assert C.sigma_for(nm, 808, None) > 3.0          # le biais ne se moyenne pas avec n


def test_cli_noise_only_and_candidate(tmp_path):
    ids, true_q, runs = _aa_runs(tmp_path, n=92, sd=10.0)
    py = str(ROOT / ".venv/bin/python")
    out = subprocess.run([py, str(H / "compare_runs.py"), "--baseline", str(runs[0]), "--noise", str(runs[1]),
                          "--noise", str(runs[2]), "--no-integrity", "--no-index"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "## Bruit A/A (σ_noise)" in out.stdout and "σ_noise(n)" in out.stdout
    # candidat nettement meilleur (+20 pts) → ADOPT (provisoire, dev)
    better = _make_run(tmp_path, "cand", "dev92", ids, [min(100, q + 20) for q in true_q], [7.0] * len(ids))
    out = subprocess.run([py, str(H / "compare_runs.py"), "--baseline", str(runs[0]), "--noise", str(runs[1]),
                          "--noise", str(runs[2]), "--candidate", str(better), "--no-integrity", "--no-index"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "ADOPT" in out.stdout


def test_cli_rejects_mixed_targets(tmp_path):
    ids, true_q, runs = _aa_runs(tmp_path, n=20)
    other = _make_run(tmp_path, "other", "dev92", ids, true_q, [7.0] * len(ids), target="model:other")
    py = str(ROOT / ".venv/bin/python")
    out = subprocess.run([py, str(H / "compare_runs.py"), "--baseline", str(runs[0]), "--noise", str(runs[1]),
                          "--noise", str(other), "--no-integrity", "--no-index"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1 and "même cible" in out.stderr


# --- Exécution sans pytest (le dépôt utilise unittest) : `.venv/bin/python tests/test_compare_runs_noise.py` ---
import tempfile  # noqa: E402
import unittest  # noqa: E402


class NoiseModelTests(unittest.TestCase):
    def _run(self, fn):
        with tempfile.TemporaryDirectory() as d:
            fn(Path(d))

    def test_recovers_item_sd(self):
        self._run(test_noise_model_recovers_item_sd)

    def test_systematic_bias(self):
        self._run(test_systematic_bias_is_added)

    def test_cli(self):
        self._run(test_cli_noise_only_and_candidate)

    def test_mixed_targets(self):
        self._run(test_cli_rejects_mixed_targets)


if __name__ == "__main__":
    unittest.main()
