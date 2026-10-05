#!/usr/bin/env python3
"""
Benchmark Runner for SLM Nano Swarm Tri-Tier MoA Engine
-------------------------------------------------------
Evaluates `topo_slm_nano_swarm_tri_tier_moa` powered by lightweight local models (< 4.5 GB VRAM):
- Tier 0: Qwen 2.5 0.5B (Polyglot Semantic Intent Router)
- Tier 1: Qwen 2.5 Coder 1.5B (Code) / DeepSeek-R1 1.5B (Reasoning) / SmolLM2 1.7B (Factual) / Qwen 2.5 3B (Strategy)
- Tier 2: Llama 3.2 1B (Synthesis & Strict Adherence Validator)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

# Virtualenv auto-reexec
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(BASE_DIR, ".venv", "bin", "python")
if os.path.exists(VENV_PYTHON) and os.path.abspath(sys.executable) != os.path.abspath(VENV_PYTHON):
    os.execv(VENV_PYTHON, [VENV_PYTHON] + sys.argv)

from local_llm_adk.architectures.registry import get_architecture
from local_llm_adk.evaluators.gemini_judge import GeminiJudge

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RESULTS_PATH = os.path.join(OUTPUT_DIR, "benchmark_slm_nano_swarm_results.json")
REPORT_PATH = os.path.join(OUTPUT_DIR, "rapport_benchmark_slm_nano_swarm_tri_tier.md")
INDEX_BUILDER = os.path.join(BASE_DIR, "build_rapport_index.py")

TEST_TASKS = [
    {
        "index": 1,
        "category": "FACTUAL",
        "title": "Fast Factual (Broadway Careers)",
        "instruction": "What are the names of some famous actors that started their careers on Broadway?",
        "reference": "Famous actors include Hugh Jackman, Meryl Streep, Denzel Washington, Audra McDonald, Viola Davis.",
    },
    {
        "index": 2,
        "category": "CODE",
        "title": "Code Generation (Euclidean GCD)",
        "instruction": "Write a clean Python function to calculate the greatest common divisor (GCD) using the Euclidean algorithm, and verify it on gcd(48, 18).",
        "reference": "def gcd(a, b): return a if b == 0 else gcd(b, a % b); assert gcd(48, 18) == 6",
    },
    {
        "index": 3,
        "category": "REASONING",
        "title": "Non-Monotonic Logic (Penguins)",
        "instruction": "Suppose all birds can fly, and penguins are birds. But newly verified biology confirms penguins cannot fly. Deduce and formalize the updated belief state without logical contradiction.",
        "reference": "Belief revision: Default rule qualified with exception for penguins: for all x, (Bird(x) and not Penguin(x) -> CanFly(x)) and (Penguin(x) -> not CanFly(x)).",
    },
    {
        "index": 4,
        "category": "SYSTEM_ARCHITECTURE",
        "title": "System Architecture (Zero-Downtime Migration)",
        "instruction": "Design a zero-downtime database migration strategy from legacy MySQL 5.6 to PostgreSQL 16 with rollback fencing and dual-write replication.",
        "reference": "Comprehensive zero-downtime architecture with dual-write replication, CDC stream, shadow validation, gradual traffic cutover, and rollback fencing.",
    },
]


def run_benchmark(skip_judge: bool = False) -> Dict[str, Any]:
    print("=" * 70)
    print("🚀 Démarrage du Benchmark : SLM Nano Swarm Tri-Tier MoA Engine")
    print("   Architecture : topo_slm_nano_swarm_tri_tier_moa (< 4.5 GB VRAM)")
    print("=" * 70)

    arch = get_architecture("topo_slm_nano_swarm_tri_tier_moa")
    judge = None if skip_judge else GeminiJudge(model_name="gemini-3.6-flash", location="global")

    results = []
    for task in TEST_TASKS:
        idx = task["index"]
        title = task["title"]
        prompt = task["instruction"]
        ref = task["reference"]

        print(f"\n[{idx}/4] Exécution Tâche : {title}...")
        t0 = time.perf_counter()
        out = arch.execute(prompt)
        duration = round(time.perf_counter() - t0, 3)

        txt = out.final_text or out.synthesized_text or ""
        meta = out.metadata or {}
        routed = meta.get("category_routed", "UNKNOWN")
        engine = meta.get("engine_pipeline", "UNKNOWN")

        print(f"    ✓ Terminé en {duration}s | Aiguillé vers: {routed} ({engine})")
        print(f"    ✓ Longueur de sortie : {len(txt)} caractères (~{len(txt.split())} mots)")

        score = 0.0
        critique = "Non évalué par le juge"
        if judge:
            try:
                j_res = judge.evaluate(instruction=prompt, candidate_output=txt, reference_output=ref)
                score = j_res.get("score", 0.0)
                critique = j_res.get("critique", "")
                print(f"    ✓ Score Juge : {score}/100")
            except Exception as e:
                print(f"    ⚠️ Erreur Juge : {e}")

        results.append({
            "index": idx,
            "title": title,
            "category": routed,
            "engine": engine,
            "latency_s": duration,
            "words": len(txt.split()),
            "score": score,
            "critique": critique,
            "output_preview": txt[:300] + ("..." if len(txt) > 300 else ""),
        })

    # Save results
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Résultats bruts sauvegardés dans : {RESULTS_PATH}")

    # Generate Markdown Report
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    avg_lat = sum(r["latency_s"] for r in results) / len(results)
    avg_score = sum(r["score"] for r in results) / len(results)

    report_lines = [
        "# 🔬 Rapport d'Évaluation : SLM Nano Swarm Tri-Tier MoA Engine",
        f"> **Date d'exécution** : {now_str}  ",
        "> **Architecture Testée** : `topo_slm_nano_swarm_tri_tier_moa`  ",
        "> **Empreinte VRAM** : `< 4.5 GB VRAM` (Compatible MacBook Air 8GB / Mini-PC)  ",
        f"> **Latence Moyenne** : `{avg_lat:.2f}s` | **Score Moyen** : `{avg_score:.1f}/100`  ",
        "",
        "---",
        "",
        "## 📊 1. Synthèse des Résultats par Tâche",
        "",
        "| N° | Tâche | Aiguillage (Tier 0) | Moteur d'Inférence (Tier 1 & 2) | Latence (s) | Mots | Score Juge |",
        "|:---:|---|:---:|---|:---:|:---:|:---:|",
    ]

    for r in results:
        report_lines.append(
            f"| {r['index']} | {r['title']} | `{r['category']}` | {r['engine']} | **{r['latency_s']:.2f}s** | {r['words']} | **{r['score']}/100** |"
        )

    report_lines.extend([
        "",
        "---",
        "",
        "## 🔍 2. Détail des Réponses & Critiques d'Évaluation",
        "",
    ])

    for r in results:
        report_lines.extend([
            f"### Tâche {r['index']} : {r['title']}",
            f"- **Aiguillage** : `{r['category']}`",
            f"- **Pipeline** : `{r['engine']}`",
            f"- **Durée** : `{r['latency_s']}s` | **Score** : `{r['score']}/100`",
            f"- **Critique Juge** : *{r['critique']}*",
            "",
            "**Extrait de la réponse finale générée :**",
            "```text",
            r["output_preview"],
            "```",
            "",
        ])

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"✓ Rapport Markdown généré dans : {REPORT_PATH}")

    # Index update
    if os.path.exists(INDEX_BUILDER):
        os.system(f"{VENV_PYTHON} {INDEX_BUILDER}")

    return {"results": results, "avg_latency": avg_lat, "avg_score": avg_score}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SLM Nano Swarm Benchmark Runner")
    parser.add_argument("--skip-judge", action="store_true", help="Skip Gemini judge evaluation")
    args = parser.parse_args()

    run_benchmark(skip_judge=args.skip_judge)
