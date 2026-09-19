#!/usr/bin/env python3
"""
Benchmark of Upgraded Topo Cosci 12 Supreme Category Hybrid across all 6 Canonical Tasks.
Evaluated with Gemini 2.5 Flash Judge on Native llama-server (Metal MPS).
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.architectures.registry import get_architecture
from local_llm_adk.evaluators.gemini_judge import GeminiJudge
from local_llm_adk.inference.llama_server_manager import LlamaServerManager

OUTPUT_DIR = "output"
RESULTS_JSON = os.path.join(OUTPUT_DIR, "benchmark_upgraded_cosci12_results.json")

CANONICAL_TASKS = [
    (
        "Fast-Path Factual Lookup",
        "What are the names of some famous actors that started their careers on Broadway?",
        "Famous actors include Hugh Jackman, Meryl Streep, Denzel Washington, Audra McDonald."
    ),
    (
        "Code & Empirical Invariants",
        "Write a clean Python function to calculate the greatest common divisor (GCD) using the Euclidean algorithm, and verify it on gcd(48, 18).",
        "def gcd(a, b): return a if b == 0 else gcd(b, a % b); gcd(48, 18) == 6"
    ),
    (
        "Non-Monotonic & Epistemic Logic",
        "Suppose all birds can fly, and penguins are birds. But newly verified biology confirms penguins cannot fly. Deduce and formalize the updated belief state without logical contradiction.",
        "Belief revision: The default rule that birds fly is qualified with an explicit exception for penguins."
    ),
    (
        "Strategic Planning & System Architecture",
        "Design a zero-downtime database migration strategy from legacy MySQL 5.6 to PostgreSQL 16 with rollback fencing and dual-write replication.",
        "Comprehensive migration architecture with dual-write, change data capture, shadow validation, traffic cutover, and rollback fencing."
    ),
    (
        "Fact-Anchoring & Policy Reconciliation",
        "A company policy states: 'Remote work is strictly prohibited for engineering personnel.' An addendum states: 'Staff with mobility dispensations are authorized to work remotely.' Synthesize the exact enforceable policy without contradiction.",
        "Remote work is strictly prohibited for all engineering personnel, except for staff holding an authorized mobility dispensation."
    ),
    (
        "Deep Analytical & Philosophical Synthesis",
        "Analyze how Meir Kahane's conceptualization of political violence echoes and diverges from Frantz Fanon's post-colonial critique of revolutionary violence.",
        "Comparative analysis exploring parallels in catharsis/restorative dignity and divergences between universal decolonization vs ethno-nationalist particularism."
    ),
]


def stop_llama_server_and_cleanup():
    LlamaServerManager.stop_server()
    subprocess.run(["pkill", "-9", "-f", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)


def main():
    print("=" * 80)
    print("🚀 ÉVALUATION COMPLÈTE DE TOPO_COSCI_12 OPTIMISÉ (6 CATÉGORIES CANONIQUES)")
    print("=" * 80)

    stop_llama_server_and_cleanup()
    judge = GeminiJudge(model_name="gemini-2.5-flash", location="global", temperature=0.0)

    results = {
        "timestamp": datetime.now().isoformat(),
        "architecture": "topo_cosci_12_supreme_category_hybrid (Optimized v2)",
        "tasks": {},
        "scores": [],
        "latencies": [],
    }

    try:
        arch = get_architecture("topo_cosci_12_supreme_category_hybrid")

        for cat_name, prompt, ref in CANONICAL_TASKS:
            print(f"\n▶ Catégorie : [{cat_name}]", flush=True)
            t0 = time.perf_counter()
            out = arch.execute(prompt)
            lat = round(time.perf_counter() - t0, 3)
            resp = (out.final_text or out.synthesized_text or "").strip()
            meta = out.metadata or {}

            eval_res = judge.evaluate(instruction=prompt, candidate_output=resp, reference_output=ref)
            score = float(eval_res.get("score", 0.0))
            critique = eval_res.get("critique", "")

            results["scores"].append(score)
            results["latencies"].append(lat)
            results["tasks"][cat_name] = {
                "score": score,
                "latency_s": lat,
                "routed_category": meta.get("routed_category"),
                "preview": resp[:120] + "..." if len(resp) > 120 else resp,
                "critique": critique,
            }
            print(f"   ✓ Note: {score:.1f}/100 | Latence: {lat:.2f}s | Route: {meta.get('routed_category')}", flush=True)
            print(f"   💬 Critique: {critique[:130]}...", flush=True)

        results["overall_score"] = round(sum(results["scores"]) / len(results["scores"]), 2)
        results["mean_latency_s"] = round(sum(results["latencies"]) / len(results["latencies"]), 2)
        results["p50_latency_s"] = round(sorted(results["latencies"])[len(results["latencies"]) // 2], 2)
        results["total_latency_s"] = round(sum(results["latencies"]), 2)

        print("\n" + "=" * 80)
        print(f"🏁 BILAN GLOBAL TOPO_COSCI_12 OPTIMISÉ :")
        print(f"   • Score Global    : {results['overall_score']:.2f} / 100")
        print(f"   • Latence Moyenne : {results['mean_latency_s']:.2f} s")
        print(f"   • Latence p50     : {results['p50_latency_s']:.2f} s")
        print(f"   • Temps Total     : {results['total_latency_s']:.2f} s")
        print("=" * 80)

        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Résultats enregistrés dans : {RESULTS_JSON}")

    finally:
        print("\n🧹 Arrêt complet de llama-server pour libérer 100% de la mémoire...", flush=True)
        stop_llama_server_and_cleanup()
        print("✓ Mémoire VRAM/RAM libérée avec succès.", flush=True)


if __name__ == "__main__":
    main()
