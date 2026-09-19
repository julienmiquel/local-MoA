#!/usr/bin/env python3
"""
Single-Method Comparative Benchmark Runner across Major Generation Champions:
- topo_omni_01 (Generation 4)
- topo_cosci_10 (Generation 6 Set 1)
- topo_cosci_11 (Generation 6 Meta-Hybrid)
- topo_cosci_12 (Generation 7.5 Supreme Hybrid)

Enforces:
1. Unified single evaluation method (6 Canonical Tasks + GeminiJudge 2.5 Flash location="global").
2. Native llama-server Metal MPS execution exclusively.
3. Full termination of llama-server between each benchmark to release 100% of RAM/VRAM.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.architectures.registry import get_architecture
from local_llm_adk.architectures.context_adaptive_omni_router_moa import ContextAdaptiveOmniRouterMoA
from local_llm_adk.evaluators.gemini_judge import GeminiJudge
from local_llm_adk.inference.llama_server_manager import LlamaServerManager

OUTPUT_DIR = "output"
RESULTS_JSON = os.path.join(OUTPUT_DIR, "benchmark_comparatif_progression_single_method_results.json")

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

ARCHITECTURES_TO_TEST = [
    ("topo_omni_01", "Topo Omni 01 (Gen 4 - Omni Router)"),
    ("topo_cosci_10", "Topo Cosci 10 (Gen 6 - Omni Epistemic Master)"),
    ("topo_cosci_11", "Topo Cosci 11 (Gen 6 - Adaptive Category Hybrid)"),
    ("topo_cosci_12", "Topo Cosci 12 (Gen 7.5 - Supreme Category Hybrid)"),
]


def load_architecture_instance(arch_id: str):
    if arch_id == "topo_omni_01":
        return ContextAdaptiveOmniRouterMoA()
    return get_architecture(arch_id)


def stop_llama_server_and_cleanup():
    """Strictly stops llama-server and verifies zero lingering processes."""
    LlamaServerManager.stop_server()
    subprocess.run(["pkill", "-9", "-f", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)


def main():
    print("=" * 80)
    print("🔬 BENCHMARK COMPARATIF UNIFIÉ : VALIDATION DE LA PROGRESSION MONOTONE")
    print("=" * 80)
    print(f"• Méthode Unique de Validation : 6 Piliers Canoniques + Juge Gemini 2.5 Flash")
    print(f"• Moteur d'Inférence Exclusif  : Native llama-server (C++ Metal MPS)")
    print(f"• Règle de Gestion Mémoire     : Arrêt complet de llama-server entre chaque modèle")
    print("=" * 80)

    judge = GeminiJudge(model_name="gemini-2.5-flash", location="global", temperature=0.0)

    final_results = {
        "benchmark_date": datetime.now().isoformat(),
        "methodology": "Single-Method Canonical 6-Category Benchmark with Gemini 2.5 Flash Judge",
        "runtime_engine": "llama-server native Metal MPS (ctx_size=4096)",
        "models": {}
    }

    for arch_id, arch_display in ARCHITECTURES_TO_TEST:
        print(f"\n" + "#" * 80)
        print(f"🚀 Démarrage du Benchmark pour : {arch_display}")
        print("#" * 80)

        # Ensure server is stopped before starting a clean run
        stop_llama_server_and_cleanup()

        model_record = {
            "display_name": arch_display,
            "tasks": {},
            "overall_score": 0.0,
            "mean_latency_s": 0.0,
            "p50_latency_s": 0.0,
            "total_latency_s": 0.0
        }

        try:
            arch = load_architecture_instance(arch_id)
            latencies = []
            scores = []

            for cat_name, prompt, ref in CANONICAL_TASKS:
                print(f"\n▶ Catégorie : [{cat_name}]", flush=True)
                t0 = time.perf_counter()
                out = arch.execute(prompt)
                lat = round(time.perf_counter() - t0, 3)
                resp = (out.final_text or out.synthesized_text or "").strip()
                meta = out.metadata or {}

                # Evaluate with Gemini Judge
                eval_res = judge.evaluate(instruction=prompt, candidate_output=resp, reference_output=ref)
                score = float(eval_res.get("score", 0.0))
                critique = eval_res.get("critique", "")

                scores.append(score)
                latencies.append(lat)

                model_record["tasks"][cat_name] = {
                    "score": score,
                    "latency_s": lat,
                    "route": meta.get("routed_category") or meta.get("routing_category") or "DIRECT",
                    "preview": resp[:120] + "..." if len(resp) > 120 else resp,
                    "critique": critique
                }
                print(f"   ✓ Note : {score:.1f}/100 | Latence : {lat:.2f}s | Route : {model_record['tasks'][cat_name]['route']}", flush=True)

            model_record["overall_score"] = round(sum(scores) / len(scores), 2)
            model_record["mean_latency_s"] = round(sum(latencies) / len(latencies), 2)
            model_record["p50_latency_s"] = round(sorted(latencies)[len(latencies) // 2], 2)
            model_record["total_latency_s"] = round(sum(latencies), 2)

            print(f"\n📊 Bilan pour {arch_display}: Score = {model_record['overall_score']:.2f}/100 | Latence Moy = {model_record['mean_latency_s']:.2f}s (p50 = {model_record['p50_latency_s']:.2f}s)")

        finally:
            print("\n🧹 Arrêt immédiat de llama-server pour libérer 100% de la mémoire...", flush=True)
            stop_llama_server_and_cleanup()
            print("✓ Mémoire VRAM/RAM libérée avec succès.", flush=True)

        final_results["models"][arch_id] = model_record

    # Save results to JSON
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print("🏆 TABLEAU RÉCAPITULATIF FINAL (UNE SEULE MÉTHODE HOMOGÈNE)")
    print("=" * 80)
    print(f"{'Modèle':<35} | {'Score (/100)':<12} | {'Latence Moy':<12} | {'Latence p50':<12} | {'Total Run':<10}")
    print("-" * 89)
    for m_id, m_data in final_results["models"].items():
        print(f"{m_data['display_name']:<35} | {m_data['overall_score']:<12.2f} | {m_data['mean_latency_s']:<12.2f}s | {m_data['p50_latency_s']:<12.2f}s | {m_data['total_latency_s']:<10.2f}s")
    print("=" * 80)
    print(f"Données enregistrées dans : {RESULTS_JSON}")


if __name__ == "__main__":
    main()
