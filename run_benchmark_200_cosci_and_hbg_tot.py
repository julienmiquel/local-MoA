#!/usr/bin/env python3
"""
Comprehensive 200-Prompt Benchmark: 10 Co-Scientist Variations + H-BG-ToT Flagship.
-----------------------------------------------------------------------------------
Evaluates 11 architectures across 200 diverse benchmark prompts:
1.  ⚡ topo_cosci_01_dgbs_swarm              : DGBS Swarm Orchestrator (JTMS + Swarm)
2.  🔬 topo_cosci_02_edb_empirical_probe     : EDB Empirical Sandbox Grounder (AST Probing)
3.  🔄 topo_cosci_03_seb_speculative_rollback: SEB Speculative Rollback Engine (Stack Rollbacks)
4.  🌳 topo_cosci_04_rsb_goal_tree_swarm     : RSB Hierarchical Goal Tree Swarm (Goal Tree + Bayesian)
5.  ⚓ topo_cosci_05_eab_vector_anchor       : EAB Vector Anchor & Gap Filler (Vector RAG Anchor)
6.  🧬 topo_cosci_06_jtms_empirical_prober   : Neuro-Symbolic JTMS Empirical Prober (JTMS + AST)
7.  🚀 topo_cosci_07_speculative_swarm_stack : Speculative Swarm Stack (SEB + Swarm Stack)
8.  🛠️ topo_cosci_08_empirical_vector_anchor : Empirical Vector Anchor Blackboard (Dual-Anchor)
9.  🌐 topo_cosci_09_jtms_vector_anchor      : JTMS Vector Anchor Network (JTMS + Live RAG)
10. 👑 topo_cosci_10_omni_epistemic_master   : Omni-Epistemic Master Engine (5-Pattern Unified MoA)
11. 🏆 topo_hbg_tot_dialectical_tree         : Hierarchical Blackboard-Gated Dialectical Tree of Thoughts

Generates:
- output/benchmark_200_cosci_and_hbg_tot_progress.json
- output/benchmark_200_cosci_and_hbg_tot_results.json
- output/rapport_benchmark_200_cosci_and_hbg_tot.md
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
PROGRESS_JSON_PATH = os.path.join(OUTPUT_DIR, "benchmark_200_cosci_and_hbg_tot_progress.json")
RESULTS_JSON_PATH = os.path.join(OUTPUT_DIR, "benchmark_200_cosci_and_hbg_tot_results.json")
REPORT_MD_PATH = os.path.join(OUTPUT_DIR, "rapport_benchmark_200_cosci_and_hbg_tot.md")

from local_llm_adk.architectures.registry import get_architecture

TARGET_ARCHITECTURES = [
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
    ("topo_hbg_tot_dialectical_tree", "H-BG-ToT Dialectical Tree of Thoughts"),
]


def load_benchmark_prompts(num_prompts: int = 200) -> List[Dict[str, Any]]:
    alpaca_file = os.path.join(BASE_DIR, "data", "official_alpaca_eval_805.json")
    if os.path.exists(alpaca_file):
        with open(alpaca_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data[:num_prompts]
    
    # Fallback synthetic suite if alpaca dataset missing
    prompts = []
    for i in range(num_prompts):
        prompts.append({
            "instruction": f"Explain the key principles of step {i+1} in high-reliability system design.",
            "dataset": "synthetic_bench"
        })
    return prompts


def generate_markdown_report(data: Dict[str, Any]):
    lines = [
        "# Rapport de Benchmark 200 Prompts: 10 Architectures Co-Scientist + Flagship H-BG-ToT",
        "",
        f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Nombre d'architectures**: {len(data.get('architectures', {}))}  ",
        f"**Nombre de prompts par architecture**: {data.get('total_prompts', 200)}  ",
        f"**Total des inférences évaluées**: {data.get('total_inferences', 0)}  ",
        "",
        "---",
        "",
        "## 1. Tableau Comparatif Global des Performances",
        "",
        "| Rang | Architecture | Tag | Latence Moy. (s) | Succès (%) | Caractères Moy. | Pattern Clé |",
        "|---|---|---|---|---|---|---|",
    ]

    sorted_archs = sorted(
        data["architectures"].items(),
        key=lambda item: item[1].get("avg_latency_s", 9999)
    )

    for rank, (tag, info) in enumerate(sorted_archs, 1):
        name = info["name"]
        avg_lat = info.get("avg_latency_s", 0.0)
        success_rate = info.get("success_rate_pct", 100.0)
        avg_chars = info.get("avg_response_chars", 0)
        lines.append(f"| {rank} | **{name}** | `{tag}` | {avg_lat:.2f}s | {success_rate:.1f}% | {avg_chars} | {info.get('core_pattern', 'Hybrid MoA')} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Analyse Détaillée par Architecture",
        "",
    ])

    for tag, info in data["architectures"].items():
        name = info["name"]
        lines.append(f"### ⚡ {name} (`{tag}`)")
        lines.append(f"- **Latence Moyenne**: {info.get('avg_latency_s', 0.0):.2f}s")
        lines.append(f"- **Latence Totale**: {info.get('total_latency_s', 0.0):.2f}s")
        lines.append(f"- **Taux de Succès**: {info.get('success_rate_pct', 100.0):.1f}% ({info.get('success_count', 0)}/{len(info.get('tasks', []))})")
        lines.append(f"- **Longueur Moyenne des Réponses**: {info.get('avg_response_chars', 0)} caractères")
        lines.append("")

    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_benchmark():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    prompts = load_benchmark_prompts(200)

    print("=" * 80)
    print("🚀 LANCEMENT DU GRAND BENCHMARK 200 PROMPTS")
    print(f"Architectures: {len(TARGET_ARCHITECTURES)} (10 CoSci + H-BG-ToT)")
    print(f"Total Inférences Prévues: {len(TARGET_ARCHITECTURES) * len(prompts)}")
    print(f"Date de démarrage: {datetime.now().isoformat()}")
    print("=" * 80)

    benchmark_data: Dict[str, Any] = {
        "timestamp_start": datetime.now().isoformat(),
        "total_architectures": len(TARGET_ARCHITECTURES),
        "total_prompts": len(prompts),
        "total_inferences": 0,
        "architectures": {},
    }

    # Load existing progress if available
    if os.path.exists(PROGRESS_JSON_PATH):
        try:
            with open(PROGRESS_JSON_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
                benchmark_data["architectures"] = saved.get("architectures", {})
                benchmark_data["total_inferences"] = saved.get("total_inferences", 0)
                print(f"ℹ️ Progression existante chargée ({benchmark_data['total_inferences']} inférences déjà exécutées).")
        except Exception:
            pass

    for arch_idx, (arch_tag, arch_name) in enumerate(TARGET_ARCHITECTURES, 1):
        print(f"\n[{arch_idx}/{len(TARGET_ARCHITECTURES)}] ⚡ Architecture: {arch_tag} ({arch_name})")
        
        if arch_tag in benchmark_data["architectures"] and len(benchmark_data["architectures"][arch_tag].get("tasks", [])) >= len(prompts):
            print(f"  ✓ Déjà entièrement complétée ({len(prompts)}/{len(prompts)} prompts). Passage à la suivante.")
            continue

        try:
            arch = get_architecture(arch_tag)
        except Exception as e:
            print(f"  ❌ Erreur instanciation architecture {arch_tag}: {e}")
            continue

        arch_entry = benchmark_data["architectures"].setdefault(arch_tag, {
            "name": arch_name,
            "tasks": [],
            "total_latency_s": 0.0,
            "success_count": 0,
            "core_pattern": "Hybrid MoA",
        })

        executed_prompts_count = len(arch_entry["tasks"])
        total_lat = arch_entry["total_latency_s"]
        success_cnt = arch_entry["success_count"]

        for p_idx in range(executed_prompts_count, len(prompts)):
            p_item = prompts[p_idx]
            prompt_text = p_item["instruction"]
            
            print(f"  ▶ Prompt #{p_idx+1:03d}/200: \"{prompt_text[:50]}...\" ...", end="", flush=True)
            t0 = time.perf_counter()
            try:
                out = arch.execute(prompt_text)
                lat = round(time.perf_counter() - t0, 3)
                total_lat += lat
                success_cnt += 1
                resp_text = (out.final_text or out.synthesized_text or "").strip()
                resp_len = len(resp_text)
                preview = resp_text[:80].replace("\n", " ")
                print(f" Done ({lat:.2f}s | {resp_len} chars) -> {preview}...")

                arch_entry["tasks"].append({
                    "prompt_index": p_idx + 1,
                    "instruction": prompt_text,
                    "latency_s": lat,
                    "response_length": resp_len,
                    "stages_count": len(out.intermediate_traces),
                    "status": "PASS",
                })
            except Exception as ex:
                lat = round(time.perf_counter() - t0, 3)
                total_lat += lat
                print(f" ❌ FAILED ({lat:.2f}s): {ex}")
                arch_entry["tasks"].append({
                    "prompt_index": p_idx + 1,
                    "instruction": prompt_text,
                    "latency_s": lat,
                    "error": str(ex),
                    "status": "FAIL",
                })

            benchmark_data["total_inferences"] += 1
            arch_entry["total_latency_s"] = round(total_lat, 3)
            arch_entry["success_count"] = success_cnt
            arch_entry["avg_latency_s"] = round(total_lat / max(1, len(arch_entry["tasks"])), 3)
            arch_entry["success_rate_pct"] = round((success_cnt / max(1, len(arch_entry["tasks"]))) * 100, 2)
            total_chars = sum(t.get("response_length", 0) for t in arch_entry["tasks"])
            arch_entry["avg_response_chars"] = int(total_chars / max(1, len(arch_entry["tasks"])))

            # Save progress periodically (every 5 prompts)
            if (p_idx + 1) % 5 == 0 or (p_idx + 1) == len(prompts):
                with open(PROGRESS_JSON_PATH, "w", encoding="utf-8") as pf:
                    json.dump(benchmark_data, pf, indent=2)
                generate_markdown_report(benchmark_data)

    benchmark_data["timestamp_end"] = datetime.now().isoformat()
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as rf:
        json.dump(benchmark_data, rf, indent=2)
    generate_markdown_report(benchmark_data)

    print("\n" + "=" * 80)
    print("🏁 BENCHMARK 200 PROMPTS ENTIÈREMENT TERMINÉ !")
    print(f"Rapport sauvegardé : {REPORT_MD_PATH}")
    print(f"Données brutes : {RESULTS_JSON_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
