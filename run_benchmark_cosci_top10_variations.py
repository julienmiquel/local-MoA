#!/usr/bin/env python3
"""
Benchmark & Validation Suite for 10 Co-Scientist Tournament Variation Architectures.
-------------------------------------------------------------------------------------
Evaluates:
1.  ⚡ Topo Cosci 01 : DGBS Swarm Orchestrator (Disjunctive JTMS + Swarm)
2.  🔬 Topo Cosci 02 : EDB Empirical Sandbox Grounder (AST Probing + Reflexion)
3.  🔄 Topo Cosci 03 : SEB Speculative Rollback Engine (Speculative Stack + NLI)
4.  🌳 Topo Cosci 04 : RSB Hierarchical Goal Tree Swarm (3-Panel + Bayesian Belief)
5.  ⚓ Topo Cosci 05 : EAB Vector Anchor & Gap Filler (Assertion Log + Vector Audit)
6.  🧬 Topo Cosci 06 : Neuro-Symbolic JTMS Empirical Prober (DGBS + EDB Hybrid)
7.  🚀 Topo Cosci 07 : Speculative Swarm Stack (SEB + RSB Hybrid)
8.  🛠️ Topo Cosci 08 : Empirical Vector Anchor Blackboard (EDB + EAB Hybrid)
9.  🌐 Topo Cosci 09 : JTMS Vector Anchor Network (DGBS + EAB Hybrid)
10. 👑 Topo Cosci 10 : Omni-Epistemic Master Engine (Grand 5-Pattern Unified MoA)

Produces:
- output/benchmark_cosci_top10_variations_results.json
- output/rapport_benchmark_cosci_top10_variations.md
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RESULTS_JSON_PATH = os.path.join(OUTPUT_DIR, "benchmark_cosci_top10_variations_results.json")
REPORT_MD_PATH = os.path.join(OUTPUT_DIR, "rapport_benchmark_cosci_top10_variations.md")

from local_llm_adk.architectures.registry import get_architecture

BENCHMARK_PROMPTS = [
    {
        "id": "cosci_01_non_monotonic",
        "category": "Non-Monotonic & Paradox Reasoning",
        "instruction": "Suppose all birds can fly, and penguins are birds. But newly verified biology confirms penguins cannot fly. Deduce and formalize the updated belief state without logical contradiction.",
        "reference": "Non-monotonic logic retraction: penguins are an exception or flying is a non-universal default property."
    },
    {
        "id": "cosci_02_ast_probe",
        "category": "Code & Empirical Invariants",
        "instruction": "Write a Python function to calculate the greatest common divisor (GCD) of two numbers using the Euclidean algorithm, and verify it on gcd(48, 18).",
        "reference": "def gcd(a, b): return a if b == 0 else gcd(b, a % b); gcd(48, 18) == 6"
    },
    {
        "id": "cosci_03_strategic_plan",
        "category": "Strategic Planning & Goal Decomposition",
        "instruction": "Design a fault-tolerant database migration strategy from legacy MySQL 5.6 to PostgreSQL 16 with zero downtime and rollback triggers.",
        "reference": "Decomposition into dual-write, replication sync, shadow validation, traffic switch, and rollback fencing."
    },
    {
        "id": "cosci_04_vector_anchor",
        "category": "Fact-Anchoring & Gap Resolution",
        "instruction": "A company policy states: 'Remote work is strictly prohibited for engineering personnel.' An addendum states: 'Staff with mobility dispensations are authorized to work remotely.' Synthesize the exact enforceable policy without contradiction.",
        "reference": "Policy with general prohibition and explicitly anchored exception."
    }
]

COSCI_ARCHITECTURES = [
    ("topo_cosci_01_dgbs_swarm", "DGBS Swarm Orchestrator"),
    ("topo_cosci_02_edb_empirical_probe", "EDB Empirical Sandbox Grounder"),
    ("topo_cosci_03_seb_speculative_rollback", "SEB Speculative Rollback Engine"),
    ("topo_cosci_04_rsb_goal_tree_swarm", "RSB Hierarchical Goal Tree Swarm"),
    ("topo_cosci_05_eab_vector_anchor", "EAB Vector Anchor & Gap Filler"),
    ("topo_cosci_06_jtms_empirical_prober", "Neuro-Symbolic JTMS Empirical Prober"),
    ("topo_cosci_07_speculative_swarm_stack", "Speculative Swarm Stack"),
    ("topo_cosci_08_empirical_vector_anchor", "Empirical Vector Anchor Blackboard"),
    ("topo_cosci_09_jtms_vector_anchor", "JTMS Vector Anchor Network"),
    ("topo_cosci_10_omni_epistemic_master", "Omni-Epistemic Master Engine"),
]


def run_benchmark():
    os.makedirs("output", exist_ok=True)
    print("=" * 80)
    print("🚀 Starting Top-10 Co-Scientist Tournament Variation Architectures Benchmark")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 80)

    results_data: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "total_architectures": len(COSCI_ARCHITECTURES),
        "total_prompts": len(BENCHMARK_PROMPTS),
        "architectures": {},
    }

    for arch_tag, arch_name in COSCI_ARCHITECTURES:
        print(f"\n⚡ Instantiating: {arch_tag} ({arch_name})...")
        try:
            arch = get_architecture(arch_tag)
        except Exception as e:
            print(f"❌ Error instantiating {arch_tag}: {e}")
            continue

        arch_results = []
        total_latency = 0.0

        for prompt_item in BENCHMARK_PROMPTS:
            p_id = prompt_item["id"]
            p_cat = prompt_item["category"]
            p_inst = prompt_item["instruction"]
            print(f"  ▶ Running Task [{p_id}] ({p_cat})...", end="", flush=True)

            t0 = time.perf_counter()
            try:
                out = arch.execute(p_inst)
                lat = round(time.perf_counter() - t0, 3)
                total_latency += lat

                resp_preview = (out.final_text or out.synthesized_text or "").strip()[:160].replace("\n", " ")
                print(f" Done ({lat}s) - Preview: {resp_preview}...")

                arch_results.append({
                    "task_id": p_id,
                    "category": p_cat,
                    "latency_s": lat,
                    "response_length": len(out.final_text or out.synthesized_text or ""),
                    "response_text": out.final_text or out.synthesized_text,
                    "intermediate_stages": len(out.intermediate_traces),
                    "metadata": out.metadata,
                })
            except Exception as e:
                print(f" ❌ FAILED: {e}")
                arch_results.append({
                    "task_id": p_id,
                    "category": p_cat,
                    "error": str(e),
                })

        avg_lat = round(total_latency / max(1, len(arch_results)), 3)
        results_data["architectures"][arch_tag] = {
            "name": arch_name,
            "avg_latency_s": avg_lat,
            "total_latency_s": round(total_latency, 3),
            "tasks": arch_results,
        }

    # Save JSON results
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)
    print(f"\n✓ Saved JSON results to: {RESULTS_JSON_PATH}")

    # Generate Markdown Report
    generate_markdown_report(results_data)
    print(f"✓ Saved Markdown report to: {REPORT_MD_PATH}")


def generate_markdown_report(data: Dict[str, Any]):
    lines = [
        "# Rapport de Benchmark: 10 Architectures Variations Co-Scientist (Top-5 Patterns)",
        "",
        f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Architectures Testées**: {data['total_architectures']}  ",
        f"**Tâches d'Évaluation**: {data['total_prompts']}  ",
        "",
        "---",
        "",
        "## 1. Tableau Récapitulatif des Performances",
        "",
        "| Architecture | Tag | Latence Moyenne (s) | Statut Global | Patterns Synergiques Clés |",
        "|---|---|---|---|---|",
    ]

    for tag, info in data["architectures"].items():
        name = info["name"]
        avg_lat = info["avg_latency_s"]
        tasks_ok = sum(1 for t in info["tasks"] if "error" not in t)
        status = f"✅ {tasks_ok}/{len(info['tasks'])} Succès" if tasks_ok == len(info['tasks']) else f"⚠️ {tasks_ok}/{len(info['tasks'])}"
        lines.append(f"| **{name}** | `{tag}` | {avg_lat}s | {status} | Disjunctive JTMS / AST Probes / Rollbacks / Vector Anchors |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Détails par Architecture",
        "",
    ])

    for tag, info in data["architectures"].items():
        name = info["name"]
        lines.append(f"### ⚡ {name} (`{tag}`)")
        lines.append(f"- **Latence Totale**: {info['total_latency_s']}s (Moyenne: {info['avg_latency_s']}s/tâche)")
        lines.append("- **Résultats des Tâches**:")
        for t in info["tasks"]:
            if "error" in t:
                lines.append(f"  - ❌ **{t['task_id']}** ({t['category']}): Erreur `{t['error']}`")
            else:
                lines.append(f"  - ✅ **{t['task_id']}** ({t['category']}): {t['latency_s']}s | {t['response_length']} caractères | {t['intermediate_stages']} étapes intermédiaires")
        lines.append("")

    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    run_benchmark()
