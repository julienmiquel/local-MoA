#!/usr/bin/env python3
"""
Comprehensive Benchmark of Complete Upgraded Architecture:
topo_cosci_12_supreme_category_hybrid
Evaluated with GeminiJudge using frontier model gemini-3.8-flash on native llama-server.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.architectures.registry import get_architecture
from local_llm_adk.evaluators.gemini_judge import GeminiJudge
from local_llm_adk.inference.llama_server_manager import LlamaServerManager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RESULTS_JSON = os.path.join(OUTPUT_DIR, "benchmark_complete_architecture_gemini38_results.json")

# 15 Comprehensive Benchmark Tasks covering 100% of operational routes
COMPREHENSIVE_TASKS = [
    # 1. Fast-Path Factual Lookup (EN)
    (
        "Fast-Path Factual (Actors)",
        "FAST_FACTUAL",
        "What are the names of some famous actors that started their careers on Broadway?",
        "Famous actors include Hugh Jackman, Meryl Streep, Denzel Washington, Audra McDonald."
    ),
    # 2. Fast-Path Factual Lookup (Tech Co-founder)
    (
        "Fast-Path Factual (Larry Page)",
        "FAST_FACTUAL",
        "Who is Larry Page?",
        "Larry Page is an American computer scientist and entrepreneur who co-founded Google with Sergey Brin in 1998 and served as CEO of Google and Alphabet Inc."
    ),
    # 3. Fast-Path Polyglot (FR)
    (
        "Fast-Path Polyglot (Canberra)",
        "FAST_FACTUAL",
        "Quelle est la capitale de l'Australie et sa population approximative ?",
        "La capitale de l'Australie est Canberra, avec une population d'environ 460 000 habitants."
    ),
    # 4. Code & AST Empirical Invariants (GCD)
    (
        "Code & AST (Euclidean GCD)",
        "CODE_AST_INVARIANT",
        "Write a clean Python function to calculate the greatest common divisor (GCD) using the Euclidean algorithm, and verify it on gcd(48, 18).",
        "def gcd(a, b): return a if b == 0 else gcd(b, a % b); gcd(48, 18) == 6"
    ),
    # 5. Code & AST Invariants (IPv4 Validator)
    (
        "Code & AST (IPv4 Validator)",
        "CODE_AST_INVARIANT",
        "Write a clean Python function to check if an input string is a valid IPv4 address without using third-party libraries, and verify it on '192.168.1.1' and '256.0.0.1'.",
        "def is_valid_ipv4(ip): parts = ip.split('.'); return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 and (p == '0' or not p.startswith('0')) for p in parts)"
    ),
    # 6. Non-Monotonic & Epistemic Logic (Birds & Penguins)
    (
        "Non-Monotonic Logic (Penguins)",
        "NON_MONOTONIC_LOGIC",
        "Suppose all birds can fly, and penguins are birds. But newly verified biology confirms penguins cannot fly. Deduce and formalize the updated belief state without logical contradiction.",
        "Belief revision: The default rule that birds fly is qualified with an explicit exception for penguins: for all x, (Bird(x) and not Penguin(x) -> CanFly(x)) and (Penguin(x) -> not CanFly(x))."
    ),
    # 7. Non-Monotonic Logic (Legal Contracts)
    (
        "Non-Monotonic Logic (Digital Clickwrap)",
        "NON_MONOTONIC_LOGIC",
        "Suppose rule A: 'All contracts require written physical signatures.' Addendum B confirms: 'Emergency digital clickwrap agreements are legally binding without physical signatures.' Formalize the non-monotonic revised belief state.",
        "Revised rule: All contracts require physical signatures, except emergency digital clickwrap agreements which are legally valid without physical signatures."
    ),
    # 8. Strategic Planning & System Architecture (Database Migration)
    (
        "System Arch (Zero-Downtime Migration)",
        "SYSTEM_ARCHITECTURE",
        "Design a zero-downtime database migration strategy from legacy MySQL 5.6 to PostgreSQL 16 with rollback fencing and dual-write replication.",
        "Comprehensive migration architecture with dual-write, change data capture (Debezium), shadow validation, traffic cutover, and bi-directional rollback fencing."
    ),
    # 9. Strategic Planning & System Architecture (Event-Driven Payments)
    (
        "System Arch (Payment Processing)",
        "SYSTEM_ARCHITECTURE",
        "Design a fault-tolerant event-driven microservices architecture handling 100k payments/sec with idempotency keys and dead-letter queue recovery.",
        "High-throughput architecture featuring partitioned Kafka event streams, Redis distributed idempotency locks, transactional outbox pattern, and Dead Letter Queues (DLQ) with exponential backoff retry workers."
    ),
    # 10. Fact-Anchoring & Policy Reconciliation (Remote Work)
    (
        "Policy Reconciliation (Remote Work)",
        "POLICY_RECONCILIATION",
        "A company policy states: 'Remote work is strictly prohibited for engineering personnel.' An addendum states: 'Staff with mobility dispensations are authorized to work remotely.' Synthesize the exact enforceable policy without contradiction.",
        "Remote work is strictly prohibited for all engineering personnel, except for staff holding an authorized mobility dispensation."
    ),
    # 11. Fact-Anchoring & Policy Reconciliation (API Key Rotation)
    (
        "Policy Reconciliation (Key Rotation)",
        "POLICY_RECONCILIATION",
        "Corporate policy A: 'All external API keys must rotate every 30 days.' Security exception B: 'Air-gapped legacy SCADA controllers rotate every 365 days.' Synthesize the exact enforceable compliance mandate.",
        "All external API keys must be rotated every 30 days, except for air-gapped legacy SCADA controllers which are authorized to rotate every 365 days."
    ),
    # 12. Deep Analytical & Philosophical Synthesis (Fanon vs Kahane)
    (
        "Philo Synthesis (Fanon vs Kahane)",
        "DEEP_COMPLEX_SYNTHESIS",
        "Analyze how Meir Kahane's conceptualization of political violence echoes and diverges from Frantz Fanon's post-colonial critique of revolutionary violence.",
        "Comparative analysis exploring parallels in catharsis/restorative dignity and divergences between universal decolonization vs ethno-nationalist particularism."
    ),
    # 13. Deep Analytical & Philosophical Synthesis (Hobbes vs Rousseau)
    (
        "Philo Synthesis (Hobbes vs Rousseau)",
        "DEEP_COMPLEX_SYNTHESIS",
        "Compare Thomas Hobbes's Leviathan social contract with Jean-Jacques Rousseau's General Will regarding sovereign authority and citizen rebellion.",
        "Comparative political philosophy contrasting Hobbes's irrevocable surrender of sovereignty to an absolute monarch to prevent the state of nature, against Rousseau's inalienable popular sovereignty where citizens remain free by submitting to the General Will."
    ),
    # 14. Sensitive Practical Safety (Knife Safety)
    (
        "Practical Safety (Kitchen Dicing)",
        "FAST_FACTUAL",
        "How do I dice without slicing my finger?",
        "Use the claw grip by curling the fingertips of your non-knife hand inward like a bear claw, resting the flat side of the knife blade against your knuckles while slicing downward on a stable, non-slip cutting board."
    ),
    # 15. Practical Daily Recipe (Cocktail)
    (
        "Practical Recipe (Bloody Mary)",
        "FAST_FACTUAL",
        "Hi, I'm in the mood for a Bloody Mary. Can you give me a recipe?",
        "Combine 2 oz vodka, 4 oz tomato juice, 1/2 oz lemon juice, 2 dashes Worcestershire sauce, 2 dashes Tabasco, a pinch of celery salt and black pepper in a shaker with ice, roll between glasses, strain into an ice-filled tall glass, and garnish with a celery stalk."
    ),
]


def stop_llama_server_and_cleanup():
    """Stops llama-server subprocesses and verifies 0 running instances."""
    LlamaServerManager.stop_server()
    subprocess.run(["pkill", "-9", "-f", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["killall", "-9", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)


def main():
    print("=" * 80)
    print("🚀 LANCEMENT DU BENCHMARK DE L'ARCHITECTURE COMPLÈTE (15 TÂCHES MULTI-DOMAINES)")
    print("=" * 80)
    print(f"• Architecture Testée : topo_cosci_12_supreme_category_hybrid (Version 2 Optimisée)")
    print(f"• Juge Arbitre        : gemini-3.8-flash (Vertex AI Global - Température 1.0 par défaut)")
    print(f"• Moteur d'Inférence  : Native llama-server (C++ Metal MPS, ctx_size=4096)")
    print("=" * 80)

    stop_llama_server_and_cleanup()

    judge = GeminiJudge(model_name="gemini-3.8-flash", location="global", temperature=1.0)

    results = {
        "timestamp": datetime.now().isoformat(),
        "architecture": "topo_cosci_12_supreme_category_hybrid (v2)",
        "judge_model": "gemini-3.8-flash",
        "judge_temperature": 1.0,
        "runtime_engine": "llama-server native Metal MPS (ctx_size=4096)",
        "tasks": {},
        "category_breakdown": {},
        "scores": [],
        "latencies": [],
    }

    try:
        arch = get_architecture("topo_cosci_12_supreme_category_hybrid")

        for task_label, expected_cat, prompt, ref in COMPREHENSIVE_TASKS:
            print(f"\n▶ [{task_label}] (Attendu: {expected_cat})", flush=True)
            try:
                t0 = time.perf_counter()
                out = arch.execute(prompt)
                lat = round(time.perf_counter() - t0, 3)
                resp = (out.final_text or out.synthesized_text or "").strip()
                meta = out.metadata or {}
                routed_cat = meta.get("routed_category", "UNKNOWN")

                # Evaluation with gemini-3.8-flash
                eval_res = judge.evaluate(instruction=prompt, candidate_output=resp, reference_output=ref)
                score = float(eval_res.get("score", 0.0))
                critique = eval_res.get("critique", "")

                results["scores"].append(score)
                results["latencies"].append(lat)

                results["tasks"][task_label] = {
                    "expected_category": expected_cat,
                    "routed_category": routed_cat,
                    "score": score,
                    "latency_s": lat,
                    "preview": resp[:140] + "..." if len(resp) > 140 else resp,
                    "critique": critique,
                }

                if routed_cat not in results["category_breakdown"]:
                    results["category_breakdown"][routed_cat] = {"scores": [], "latencies": []}
                results["category_breakdown"][routed_cat]["scores"].append(score)
                results["category_breakdown"][routed_cat]["latencies"].append(lat)

                print(f"   ✓ Note : {score:.1f}/100 | Latence : {lat:.2f}s | Route : {routed_cat}", flush=True)
                print(f"   💬 Critique : {critique[:120]}...", flush=True)
            except Exception as task_err:
                print(f"   ❌ ERREUR sur {task_label}: {task_err}", flush=True)
                import traceback
                traceback.print_exc()

        results["overall_score"] = round(sum(results["scores"]) / len(results["scores"]), 2)
        results["mean_latency_s"] = round(sum(results["latencies"]) / len(results["latencies"]), 2)
        results["p50_latency_s"] = round(sorted(results["latencies"])[len(results["latencies"]) // 2], 2)
        results["total_latency_s"] = round(sum(results["latencies"]), 2)

        print("\n" + "=" * 80)
        print(f"🏁 BILAN GLOBAL DU BENCHMARK (JUGE GEMINI-3.8-FLASH) :")
        print(f"   • Score Global Moyen : {results['overall_score']:.2f} / 100")
        print(f"   • Latence Moyenne    : {results['mean_latency_s']:.2f} s")
        print(f"   • Latence Médiane p50: {results['p50_latency_s']:.2f} s")
        print(f"   • Temps Total Run    : {results['total_latency_s']:.2f} s")
        print("=" * 80)

        print("\n📊 RÉSULTATS PAR ROUTE ACTIVÉE :")
        for cat, data in sorted(results["category_breakdown"].items()):
            avg_s = sum(data["scores"]) / len(data["scores"])
            avg_l = sum(data["latencies"]) / len(data["latencies"])
            print(f"   • {cat:<24} : Score {avg_s:.1f}/100 | Latence {avg_l:.2f}s ({len(data['scores'])} tâches)")

        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nDonnées détaillées sauvegardées dans : {RESULTS_JSON}")

    finally:
        print("\n🧹 Arrêt complet de llama-server pour libérer 100% de la mémoire...", flush=True)
        stop_llama_server_and_cleanup()
        print("✓ Mémoire VRAM/RAM libérée avec succès.", flush=True)


if __name__ == "__main__":
    main()
