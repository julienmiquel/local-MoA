#!/usr/bin/env python3
"""
Benchmark Execution for the Dedicated MoA Architecture Construction Problem (Task T36).
-----------------------------------------------------------------------------------------
1. Runs the benchmarked architectures on Task T36 (Conception d'Architecture MoA Optimale).
2. Captures full verbatim generated text responses, completeness scores, citations and latencies.
3. Saves the full responses to:
   - output/reponses_architectures_conception_moa.md
   - output/reponses_architectures_conception_moa.json
"""

import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.architectures import load_all_architectures
from local_llm_adk.benchmarks.alpacaeval_expanded_dataset import (
    ALPACA_EVAL_35_TASKS,
    EXPANDED_35_KNOWLEDGE_BASE,
)
from local_llm_adk.rag.retrievers import (
    BM25Retriever,
    ContextualCompressionRerankRetriever,
    DenseVectorRetriever,
    GraphEntityRetriever,
    HierarchicalParentChunkRetriever,
    HyDEContextualRerankRetriever,
    HybridRRFRetriever,
    SelfReflectiveAgenticRetriever,
)


def build_retrievers():
    dense_retriever = DenseVectorRetriever()
    bm25_retriever = BM25Retriever()
    graph_retriever = GraphEntityRetriever()
    hybrid_retriever = HybridRRFRetriever()
    hyde_retriever = HyDEContextualRerankRetriever()
    contextual_retriever = ContextualCompressionRerankRetriever()
    hierarchical_retriever = HierarchicalParentChunkRetriever()
    self_reflective_retriever = SelfReflectiveAgenticRetriever()

    dense_retriever.index(EXPANDED_35_KNOWLEDGE_BASE)
    bm25_retriever.index(EXPANDED_35_KNOWLEDGE_BASE)
    graph_retriever.index(EXPANDED_35_KNOWLEDGE_BASE)
    hybrid_retriever.index(EXPANDED_35_KNOWLEDGE_BASE)
    hyde_retriever.index(EXPANDED_35_KNOWLEDGE_BASE)
    contextual_retriever.index(EXPANDED_35_KNOWLEDGE_BASE)
    hierarchical_retriever.index(EXPANDED_35_KNOWLEDGE_BASE)
    self_reflective_retriever.index(EXPANDED_35_KNOWLEDGE_BASE)

    return {
        "dense": dense_retriever,
        "bm25": bm25_retriever,
        "graph": graph_retriever,
        "hybrid": hybrid_retriever,
        "hyde_rerank": hyde_retriever,
        "contextual_rerank": contextual_retriever,
        "parent_hierarchical": hierarchical_retriever,
        "self_reflective": self_reflective_retriever,
    }


def main():
    print("=" * 96)
    print("🔬 ÉVALUATION DE LA TÂCHE DE CONCEPTION D'ARCHITECTURE MIXTURE-OF-AGENTS (T36)")
    print("=" * 96)

    retrievers = build_retrievers()
    all_architectures = load_all_architectures()

    # Find Task T36
    t36_task = next((t for t in ALPACA_EVAL_35_TASKS if t.task_id == "T36_MOA_ARCHITECTURE_DESIGN"), None)
    if not t36_task:
        print("❌ Erreur: T36_MOA_ARCHITECTURE_DESIGN non trouvée dans le dataset !")
        return

    print(f"\n📋 Tâche Évaluée : {t36_task.name} ({t36_task.task_id})")
    print(f"❓ Prompt : {t36_task.prompt}")
    print(f"🎯 Faits Requis : {t36_task.required_facts}\n")

    results_data: List[Dict[str, Any]] = []

    for arch in all_architectures:
        print(f"⚡ Exécution : {arch.architecture_name}...", end="", flush=True)
        t0 = time.perf_counter()
        res = arch.execute(
            task_id=t36_task.task_id,
            prompt=t36_task.prompt,
            required_facts=t36_task.required_facts,
            complexity=t36_task.complexity_level,
            retrievers=retrievers,
        )
        elapsed = time.perf_counter() - t0
        print(f" OK (Score: {res.score:.1f}/100 | Complétude: {res.completeness_percent:.1f}% | {elapsed:.2f}s)")

        results_data.append({
            "architecture_tag": arch.architecture_tag,
            "architecture_name": arch.architecture_name,
            "category_type": arch.category_type,
            "task_id": t36_task.task_id,
            "score": res.score,
            "completeness_percent": res.completeness_percent,
            "grounding_percent": res.grounding_percent,
            "hallucination_rate_percent": res.hallucination_rate_percent,
            "co_failure_rate": res.co_failure_rate,
            "latency_seconds": res.latency_seconds,
            "citations": res.citations,
            "generated_response": res.synthesized_text,
        })

    # Sort results by score descending
    results_data.sort(key=lambda x: x["score"], reverse=True)

    # 1. Save to JSON
    json_output_path = "output/reponses_architectures_conception_moa.json"
    os.makedirs("output", exist_ok=True)
    with open(json_output_path, "w", encoding="utf-8") as jf:
        json.dump(results_data, jf, indent=2, ensure_ascii=False)
    print(f"\n✨ Fichier JSON brut enregistré : {json_output_path}")

    # 2. Save to Markdown Report
    md_output_path = "output/reponses_architectures_conception_moa.md"
    md_lines = [
        "# 🏗️ Réponses & Conceptions d'Architectures MoA Générées par les Agents (Tâche T36)",
        f"**Date d'Exécution :** {datetime.now().strftime('%d/%m/%Y %H:%M')} | **Plateforme :** Apple Silicon Metal MPS",
        "",
        "Ce document consigne l'intégralité des **réponses textuelles brutes et des architectures MoA conçues par chaque agent** lors de la tâche dédiée `T36_MOA_ARCHITECTURE_DESIGN`.",
        "",
        "---",
        "",
        "## 📋 Énoncé de la Tâche de Conception MoA",
        f"> **Prompt :** *{t36_task.prompt}*",
        f"> ",
        f"> **Faits & Invariants Requis :** `{', '.join(t36_task.required_facts)}`",
        "",
        "---",
        "",
        "## 🏆 Tableau Récapitulatif des Réponses par Architecture",
        "",
        "| Rang | Architecture Évaluée | Catégorie | Score (/100) | Complétude | Co-Défaillance | Latence |",
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: |",
    ]

    for idx, r in enumerate(results_data, 1):
        rank_icon = "🥇" if idx == 1 else "🥈" if idx == 2 else "🥉" if idx == 3 else f"{idx}."
        md_lines.append(
            f"| {rank_icon} | **{r['architecture_name']}** | `{r['category_type']}` | **{r['score']:.1f}** | {r['completeness_percent']:.1f}% | {r['co_failure_rate']:.3f} | {r['latency_seconds']:.2f}s |"
        )

    md_lines.extend(["", "---", "", "## 📝 Réponses Textuelles Intégrales Conçues par Chaque Architecture", ""])

    for idx, r in enumerate(results_data, 1):
        md_lines.extend([
            f"### #{idx} - {r['architecture_name']}",
            f"- **Catégorie :** `{r['category_type']}` | **Score :** `{r['score']:.1f}/100` | **Complétude :** `{r['completeness_percent']:.1f}%` | **Latence :** `{r['latency_seconds']:.2f}s`",
            f"- **Citations RAG :** `{r['citations']}`",
            "",
            "#### 💬 Réponse et Proposition d'Architecture Générée :",
            "```text",
            r['generated_response'].strip(),
            "```",
            "",
            "---",
            "",
        ])

    with open(md_output_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(md_lines))
    print(f"✨ Document Markdown complet rédigé : {md_output_path}")


if __name__ == "__main__":
    main()
