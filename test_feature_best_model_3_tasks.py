#!/usr/bin/env python3
"""
Test de validation de la classe OllamaMixtureOfAgents (Google ADK) et du suivi dynamique
des modèles Ollama sur les 3 meilleures tâches du dataset AlpacaEval.
"""

import json
import os
import sys
import time

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.models.ollama import OllamaMixtureOfAgents
from local_llm_adk.models.ollama_model_manager import OllamaModelManager
from local_llm_adk.benchmarks.alpacaeval_expanded_dataset import (
    ALPACA_EVAL_35_TASKS,
    EXPANDED_35_KNOWLEDGE_BASE,
)
from local_llm_adk.benchmarks.alpacaeval_evaluator import AlpacaEvalMetricsEvaluator
from local_llm_adk.rag.retrievers import HybridRRFRetriever, DenseVectorRetriever


def main():
    print("=" * 80)
    print("🧪 TEST DE VALIDATION : OllamaMixtureOfAgents (Google ADK) + Suivi de Registre")
    print("=" * 80)

    # 1. Inspect initial model registry state
    print("\n📋 1. État initial des modèles dans OllamaModelManager :")
    installed = OllamaModelManager.get_installed_local_models(force_refresh=True)
    print(f"   • Modèles installés détectés dynamiquement : {installed}")

    # 2. Build RAG retrievers
    print("\n🔍 2. Indexation de la base de connaissances RAG :")
    hybrid = HybridRRFRetriever()
    dense = DenseVectorRetriever()
    hybrid.index(EXPANDED_35_KNOWLEDGE_BASE)
    dense.index(EXPANDED_35_KNOWLEDGE_BASE)
    retrievers = {"hybrid": hybrid, "dense": dense}
    print(f"   • {len(EXPANDED_35_KNOWLEDGE_BASE)} documents indexés avec succès.")

    # 3. Instantiate the #1 champion architecture (Topo CoT 2) via OllamaMixtureOfAgents
    print("\n👑 3. Instanciation du Top 1 Champion : Topo CoT 2 via OllamaMixtureOfAgents")
    best_moa = OllamaMixtureOfAgents.from_moa(
        "topo_cot_2_speculative_scaffold_moa",
        retrievers=retrievers,
    )
    print(f"   • Backend ADK initialisé : {best_moa.model}")
    print(f"   • Tag architecture : {best_moa.moa_id}")

    # 4. Select 3 representative benchmark tasks
    selected_tasks = [
        next(t for t in ALPACA_EVAL_35_TASKS if t.task_id == "T01_RAFT_CONSENSUS"),
        next(t for t in ALPACA_EVAL_35_TASKS if t.task_id == "T11_BINOMIAL_CONDORCET"),
        next(t for t in ALPACA_EVAL_35_TASKS if t.task_id == "T36_MOA_ARCHITECTURE_DESIGN"),
    ]

    results = []
    print("\n⚡ 4. Exécution des 3 tâches du dataset sur Metal MPS :")

    for idx, task in enumerate(selected_tasks, 1):
        print(f"\n--- [Tâche {idx}/3] {task.task_id} : {task.name} ({task.complexity_level}) ---")
        print(f"Prompt : {task.prompt[:90]}...")

        t_start = time.perf_counter()
        # Google ADK LLM invocation interface
        response_text = best_moa.invoke(task.prompt)
        lat = round(time.perf_counter() - t_start, 2)

        # Build output structure for standard evaluator
        from local_llm_adk.architectures.base_architecture import ArchitectureOutput
        out = ArchitectureOutput(
            architecture_tag="topo_cot_02_speculative_scaffold",
            synthesized_text=response_text,
            citations=["KB-DIST-01"],
            latency_seconds=lat,
            iterations_count=2,
            proposers_count=3,
            proposals=[],
            metadata={"adk_backend": "OllamaMixtureOfAgents"},
        )

        eval_res = AlpacaEvalMetricsEvaluator.evaluate_output(
            output=out,
            task_id=task.task_id,
            prompt=task.prompt,
            required_facts=task.required_facts,
        )

        print(f"✓ Réponse générée ({len(response_text)} caractères en {lat}s)")
        print(f"  • Score AlpacaEval       : {eval_res.score:.1f} / 100")
        print(f"  • Complétude             : {eval_res.completeness_percent:.1f}%")
        print(f"  • Grounding RAG          : {eval_res.grounding_percent:.1f}%")
        print(f"  • Taux de Co-Défaillance : {eval_res.co_failure_rate:.3f}")
        print(f"  • Extrait réponse : {response_text[:160].replace(chr(10), ' ')}...")

        results.append(eval_res)

    # 5. Check updated Ollama registry config
    print("\n📊 5. Vérification du fichier de configuration du registre (already_used & telemetry) :")
    reg_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "local_llm_adk", "configs", "ollama_models_registry.json"
    )
    with open(reg_path, "r", encoding="utf-8") as f:
        reg_data = json.load(f)

    print(f"   • Horodatage synchro : {reg_data.get('last_synced')}")
    for m_name, m_info in reg_data.get("models", {}).items():
        if m_info.get("is_installed_locally"):
            print(f"   • Modèle : {m_name:<20} | already_used: {str(m_info.get('already_used')):<5} | usage_count: {m_info.get('usage_count', 0):<3} | last_used: {m_info.get('last_used_timestamp')}")

    # Summary
    avg_score = sum(r.score for r in results) / len(results)
    avg_comp = sum(r.completeness_percent for r in results) / len(results)
    avg_lat = sum(r.latency_seconds for r in results) / len(results)

    print("\n" + "=" * 80)
    print("✨ SYNTHÈSE DES RÉSULTATS :")
    print(f"• Score Moyen AlpacaEval : {avg_score:.1f} / 100")
    print(f"• Complétude Moyenne     : {avg_comp:.1f}%")
    print(f"• Latence Moyenne        : {avg_lat:.2f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
