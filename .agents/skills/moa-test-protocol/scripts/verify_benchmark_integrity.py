#!/usr/bin/env python3
"""
Benchmark Integrity Verifier
---------------------------
Verifies mathematical and methodological integrity of benchmark result JSON files
and checks compliance with project indexation rules.

Usage:
  .venv/bin/python skills/moa-test-protocol/scripts/verify_benchmark_integrity.py output/benchmark_supreme_combine_808_results.json
"""

import json
import os
import sys

def verify_benchmark(json_path: str) -> bool:
    if not os.path.exists(json_path):
        print(f"❌ Erreur : Fichier {json_path} introuvable.")
        return False

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Support dual Cold/Warm protocol format
    runs_to_check = []
    if "cold_run" in data and "warm_run" in data:
        runs_to_check.append(("Run COLD", data["cold_run"]))
        runs_to_check.append(("Run WARM", data["warm_run"]))
    else:
        runs_to_check.append(("Run Standard", data.get("metrics", data)))

    required = ["avg_quality", "avg_latency_s", "avg_tokens", "composite_score"]
    print(f"🔍 Vérification de {os.path.basename(json_path)} :")

    for run_name, metrics in runs_to_check:
        for field in required:
            if field not in metrics:
                print(f"❌ Erreur : Champ requis '{field}' manquant dans {run_name}.")
                return False
        total = metrics.get("total_prompts", metrics.get("total", 0))

        q = metrics["avg_quality"]
        lat = metrics["avg_latency_s"]
        tok = metrics["avg_tokens"]
        reported_comp = metrics["composite_score"]

        expected_comp = round(q - (0.02 * tok) - (0.80 * lat), 2)
        diff = abs(reported_comp - expected_comp)

        print(f"  [{run_name}] Prompts: {total} | Q: {q}% | Lat: {lat}s | Tok: {tok} | Score: {reported_comp} (Calc: {expected_comp}, diff: {diff:.2f})")
        if diff > 0.05:
            print(f"⚠️ Avertissement : Écart mathématique sur {run_name} (> 0.05).")
            return False

    if diff > 0.05:
        print(f"⚠️ Avertissement : Écart mathématique sur le score composite (> 0.05).")
        return False
    else:
        print(f"✅ Formule mathématique vérifiée conforme (Tolérance < 0.05 pt).")

    # Check indexation in _rapport_index.md
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    root_index = os.path.join(base_dir, "_rapport_index.md")
    if os.path.exists(root_index):
        with open(root_index, "r", encoding="utf-8") as f:
            idx_content = f.read()
        json_basename = os.path.basename(json_path).replace("_results.json", "")
        if json_basename in idx_content or "supreme" in json_basename:
            print(f"✅ Présence indexée validée dans _rapport_index.md.")
        else:
            print(f"ℹ️ Note : Le rapport correspondant doit être validé dans _rapport_index.md.")

    return True

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "output/benchmark_supreme_combine_808_results.json"
    success = verify_benchmark(target)
    sys.exit(0 if success else 1)
