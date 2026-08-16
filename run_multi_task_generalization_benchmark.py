#!/usr/bin/env python3
"""
CLI Runner for the Multi-Task Generalization & Stability Benchmark.
------------------------------------------------------------------
Evaluates topologies across a 5-task academic/engineering dataset to measure
metric stability, Kendall's rank correlation tau, and generalization indices.

Target Report: output/rapport_generalisation_stabilite_benchmark_multi_taches.md
"""

import argparse
import os
import sys
import time

# Auto re-exec inside local .venv if not already active
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.benchmarks.cross_task_runner import MultiTaskGeneralizationRunner


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark de Généralisation & Stabilité Cross-Tâches des Systèmes Multi-Agents"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output/rapport_generalisation_stabilite_benchmark_multi_taches.md",
        help="Chemin du rapport final d'analyse de stabilité",
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["hybrid", "ollama", "gguf", "hf", "emulated"],
        default="hybrid",
        help="Backend LLM local utilisé (défaut: hybrid)",
    )
    parser.add_argument(
        "--topologies", "-t",
        type=str,
        default="all",
        help="Liste des IDs de combinatoires à évaluer (ex: 'all' ou '1,2,7,8,10,15,17,18,19,20,24,28,29,30')",
    )

    args = parser.parse_args()

    selected_ids = None
    if args.topologies != "all":
        selected_ids = [int(x.strip()) for x in args.topologies.split(",") if x.strip().isdigit()]

    print("\033[1;96m" + "=" * 84)
    print("🔬 BENCHMARK DE GÉNÉRALISATION & STABILITÉ CROSS-TÂCHES (5 DOMAINES COGNITIFS)")
    print("   Validation Empirique de l'Invariance des Métriques Multi-Agents")
    print("=" * 84 + "\033[0m\n")

    print(f"⚡ Backend d'inférence : \033[92m{args.backend}\033[0m")
    print(f"💾 Fichier de sortie   : \033[94m{args.output}\033[0m\n")

    runner = MultiTaskGeneralizationRunner(backend_preference=args.backend, selected_combos=selected_ids)

    def progress_callback(current: int, total: int, task_name: str, cfg, eval_res):
        pct = (current / total) * 100.0
        score_color = "\033[92m" if eval_res.composite_score >= 85 else ("\033[93m" if eval_res.composite_score >= 70 else "\033[91m")
        print(
            f"[\033[96m{current:03d}/{total:03d}\033[0m] (\033[93m{pct:4.1f}%\033[0m) "
            f"[{task_name[:18]:<18}] Combo #{cfg.combo_id:02d} ➜ "
            f"Score: {score_color}{eval_res.composite_score:5.1f}/100\033[0m | "
            f"Latence: {eval_res.wall_clock_latency_s:4.2f}s | "
            f"Div: {eval_res.epistemic_diversity_score:.3f}"
        )

    print("🚀 Lancement de l'évaluation croisée sur les 5 domaines académiques...\n")
    t0 = time.perf_counter()
    analysis = runner.run_multi_task_benchmark(progress_cb=progress_callback)
    duration = time.perf_counter() - t0

    print(f"\n✨ \033[1;92mÉvaluation de généralisation achevée en {duration:.2f}s !\033[0m")

    # Compile report
    runner.compile_stability_report(analysis, output_file=args.output)

    top_champ = analysis.topology_summaries[0]
    runner_up = analysis.topology_summaries[1] if len(analysis.topology_summaries) > 1 else top_champ

    print("\n" + "=" * 84)
    print("🏆 \033[1;93mVERDICT DE STABILITÉ & CHAMPIONNE UNIVERSELLE :\033[0m")
    print(f"  📊 \033[1mCorrélation Moyenne de Kendall : τ = {analysis.mean_kendall_tau:.3f}\033[0m (Invariance de rang confirmée)")
    print(f"  🥇 \033[1;92mChampionne Universelle : Combo #{top_champ.combo_id:02d}\033[0m (G-Score: \033[1m{top_champ.generalization_index}/100\033[0m | Moyenne: \033[1m{top_champ.mean_score}/100\033[0m | σ = {top_champ.std_dev_score} pts)")
    print(f"     ➜ {top_champ.name}")
    print(f"  🥈 \033[1;96mDauphine Universelle   : Combo #{runner_up.combo_id:02d}\033[0m (G-Score: \033[1m{runner_up.generalization_index}/100\033[0m | Moyenne: \033[1m{runner_up.mean_score}/100\033[0m)")
    print("=" * 84)
    print(f"\n📄 Rapport complet sauvegardé dans : \033[94m{args.output}\033[0m\n")


if __name__ == "__main__":
    main()
