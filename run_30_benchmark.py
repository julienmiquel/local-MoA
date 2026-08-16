#!/usr/bin/env python3
"""
Root Executable for the 30 Combinatorial Topologies Benchmark.
--------------------------------------------------------------
Runs all 30 combinatorial configurations on the standardized task,
evaluates multi-dimensional metrics, validates scientific hypotheses,
selects the best combination, and compiles the report.

Target Report: output/rapport_benchmark_30_combinatoires_modeles_prompts.md
"""

import argparse
import os
import sys
import time

# Auto re-exec inside local .venv if not already active
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.benchmarks.runner import BenchmarkRunner


def main():
    parser = argparse.ArgumentParser(
        description="Benchmarking Systématique des 30 Combinatoires de Modèles & Prompts Multi-Agents"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output/rapport_benchmark_30_combinatoires_modeles_prompts.md",
        help="Chemin de sauvegarde du rapport comparatif final",
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["hybrid", "ollama", "gguf", "hf", "emulated"],
        default="hybrid",
        help="Backend LLM local utilisé (défaut: hybrid)",
    )

    args = parser.parse_args()

    print("\033[1;96m" + "=" * 84)
    print("🔬 BENCHMARK SYSTÉMATIQUE DES 30 COMBINATOIRES MULTI-MODÈLES & PROMPTS")
    print("   Google ADK Local LLM — Sélection de la Meilleure Topologie Agentique")
    print("=" * 84 + "\033[0m\n")

    print(f"⚡ Backend d'inférence: \033[92m{args.backend}\033[0m")
    print(f"💾 Fichier de sortie  : \033[94m{args.output}\033[0m\n")

    runner = BenchmarkRunner(backend_preference=args.backend)

    def progress_callback(idx: int, total: int, cfg, eval_res):
        pct = (idx / total) * 100.0
        score_color = "\033[92m" if eval_res.composite_score >= 85 else ("\033[93m" if eval_res.composite_score >= 70 else "\033[91m")
        print(
            f"[\033[96m{idx:02d}/{total:02d}\033[0m] (\033[93m{pct:4.1f}%\033[0m) "
            f"Combo #{cfg.combo_id:02d} ({cfg.category:<24}) ➜ "
            f"Score: {score_color}{eval_res.composite_score:5.1f}/100\033[0m | "
            f"Latence: {eval_res.wall_clock_latency_s:4.2f}s | "
            f"Diversité: {eval_res.epistemic_diversity_score:.3f} | "
            f"CUR: {eval_res.compute_to_utility_ratio:4.2f}"
        )

    print("🚀 Lancement des 30 runs expérimentaux sur la tâche de consensus Byzantin...\n")
    t0 = time.perf_counter()
    evaluations = runner.run_all(progress_cb=progress_callback)
    duration = time.perf_counter() - t0

    print(f"\n✨ \033[1;92mLes 30 combinatoires ont été évaluées en {duration:.2f}s !\033[0m")

    # Compile and save final report
    report_text = runner.compile_markdown_report(evaluations, output_file=args.output)

    # Display podium
    sorted_by_score = sorted(evaluations, key=lambda e: e.composite_score, reverse=True)
    champion = sorted_by_score[0]
    runner_up = sorted_by_score[1]
    third = sorted_by_score[2]

    print("\n" + "=" * 84)
    print("🏆 \033[1;93mPODIUM DES MEILLEURES COMBINATOIRES D'AGENTS :\033[0m")
    print(f"  🥇 \033[1;92m1ère Place : Combo #{champion.combo_id:02d}\033[0m (Score: \033[1m{champion.composite_score}/100\033[0m) ➜ {champion.combo_name}")
    print(f"  🥈 \033[1;96m2ème Place : Combo #{runner_up.combo_id:02d}\033[0m (Score: \033[1m{runner_up.composite_score}/100\033[0m) ➜ {runner_up.combo_name}")
    print(f"  🥉 \033[1;94m3ème Place : Combo #{third.combo_id:02d}\033[0m (Score: \033[1m{third.composite_score}/100\033[0m) ➜ {third.combo_name}")
    print("=" * 84)
    print(f"\n📄 Rapport comparatif complet sauvegardé dans : \033[94m{args.output}\033[0m\n")


if __name__ == "__main__":
    main()
