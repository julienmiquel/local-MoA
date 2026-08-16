#!/usr/bin/env python3
"""
Root Executable Entrypoint to generate the Academic Treatise on Collective LLM Intelligence.
---------------------------------------------------------------------------------------------
Title: « L'Intelligence Collective des LLMs : Fondements Théoriques et Supériorité Opérationnelle des Systèmes Multi-Agents Parallèles »
Target: output/traite_intelligence_collective_multi_agents.md
"""

import argparse
import os
import sys
import time

# Auto re-exec inside local .venv if not already active
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.collective_agents.treatise_engine import TreatiseEngine


def main():
    parser = argparse.ArgumentParser(
        description="Générateur du Traité Scientifique : L'Intelligence Collective des LLMs"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output/traite_intelligence_collective_multi_agents.md",
        help="Chemin du fichier Markdown de destination",
    )
    parser.add_argument(
        "--nodes", "-n",
        type=int,
        default=5,
        help="Nombre de nœuds locaux dans le collège d'auteurs (défaut: 5)",
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["hybrid", "ollama", "gguf", "hf", "emulated"],
        default="hybrid",
        help="Backend LLM local utilisé (défaut: hybrid)",
    )

    args = parser.parse_args()

    print("\033[1;96m" + "=" * 84)
    print("🏛️  GÉNÉRATEUR DU TRAITÉ SCIENTIFIQUE D'INTELLIGENCE COLLECTIVE MULTI-LLMS")
    print("    « L'Intelligence Collective des LLMs : Fondements Théoriques & Supériorité »")
    print("=" * 84 + "\033[0m\n")

    print(f"👥 Collège d'auteurs : \033[93m{args.nodes} nœuds locaux\033[0m")
    print(f"⚡ Backend d'inférence: \033[92m{args.backend}\033[0m")
    print(f"💾 Fichier de sortie  : \033[94m{args.output}\033[0m\n")

    engine = TreatiseEngine(
        backend=args.backend,
        num_nodes=args.nodes,
        output_path=args.output,
    )

    def progress_callback(step_name: str, step_idx: int, total_steps: int):
        pct = (step_idx / total_steps) * 100.0
        print(f"[\033[92m{step_idx}/{total_steps}\033[0m] (\033[93m{pct:.0f}%\033[0m) ✍️  Rédaction & Revue : \033[1m{step_name}\033[0m...")

    t0 = time.perf_counter()
    treatise_text = engine.generate_full_treatise(progress_cb=progress_callback)
    duration = time.perf_counter() - t0

    size_kb = len(treatise_text.encode("utf-8")) / 1024.0

    print(f"\n✨ \033[1;92mTraité généré avec succès en {duration:.2f}s !\033[0m")
    print(f"📄 Taille du document : \033[1m{size_kb:.1f} KB\033[0m ({len(treatise_text.split())} mots)")
    print(f"💾 Sauvegardé dans    : \033[94m{args.output}\033[0m\n")


if __name__ == "__main__":
    main()
