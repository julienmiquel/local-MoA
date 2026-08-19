#!/usr/bin/env python3
"""
Validation Script: Tests decoupled Option A and Option B Engines on Metal MPS.
--------------------------------------------------------------------------------
Engines perform pure generation (ArchitectureOutput).
Evaluation is performed separately by AlpacaEvalMetricsEvaluator.
"""

import json
import os
import sys
import time

# Auto re-exec in .venv
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.architectures.engines.declarative_moa_engine import DeclarativeMoAEngine
from local_llm_adk.architectures.engines.archetypes import (
    CoTDeliberativeMoAEngine,
    DAGVotingMoAEngine,
    MonoAndRouterMoAEngine,
    SpeculativeDraftTargetMoAEngine,
)
from local_llm_adk.benchmarks.alpacaeval_expanded_dataset import (
    ALPACA_EVAL_35_TASKS,
    EXPANDED_35_KNOWLEDGE_BASE,
)
from local_llm_adk.benchmarks.alpacaeval_evaluator import AlpacaEvalMetricsEvaluator
from local_llm_adk.rag.retrievers import HybridRRFRetriever, DenseVectorRetriever, BM25Retriever, GraphEntityRetriever


def build_retrievers():
    dense = DenseVectorRetriever()
    bm25 = BM25Retriever()
    graph = GraphEntityRetriever()
    hybrid = HybridRRFRetriever()
    dense.index(EXPANDED_35_KNOWLEDGE_BASE)
    bm25.index(EXPANDED_35_KNOWLEDGE_BASE)
    graph.index(EXPANDED_35_KNOWLEDGE_BASE)
    hybrid.index(EXPANDED_35_KNOWLEDGE_BASE)
    return {"dense": dense, "bm25": bm25, "graph": graph, "hybrid": hybrid}


def main():
    print("=" * 96)
    print("🔬 TEST COMPARATIF DES DEUX APPROCHES DE FACTORISATION (OPTION A & OPTION B)")
    print("   (Engines 100% Découplés de l'Évaluation)")
    print("=" * 96)

    retrievers = build_retrievers()
    test_task = next(t for t in ALPACA_EVAL_35_TASKS if t.task_id == "T01_RAFT_CONSENSUS")
    configs_dir = "local_llm_adk/architectures/configs"

    # Test 1: Option A (DeclarativeMoAEngine on Topo Master 1)
    print("\n--- 🌟 Test Option A : Moteur Déclaratif Universel Unique ---")
    cfg_path_a = os.path.join(configs_dir, "topo_master_1_credispec_complete.json")
    engine_a = DeclarativeMoAEngine(cfg_path_a)
    print(f"⚡ Exécution de '{engine_a.architecture_name}' via DeclarativeMoAEngine...")
    out_a = engine_a.execute(prompt=test_task.prompt, complexity=test_task.complexity_level, retrievers=retrievers)
    res_a = AlpacaEvalMetricsEvaluator.evaluate_output(out_a, test_task.task_id, test_task.prompt, test_task.required_facts)
    print(f"✅ Option A Réussie : Score {res_a.score:.1f}/100 | Complétude {res_a.completeness_percent:.1f}% | Co-défaillance {res_a.co_failure_rate:.3f} | {res_a.latency_seconds:.2f}s")

    # Test 2: Option B (Archetype SpeculativeDraftTargetMoAEngine on Topo Ultimate 2)
    print("\n--- ⚡ Test Option B : Archétype 1 (Spéculatif) ---")
    cfg_path_b1 = os.path.join(configs_dir, "topo_ultimate_2_speculative_draft_cascaded_moa.json")
    engine_b1 = SpeculativeDraftTargetMoAEngine(cfg_path_b1)
    print(f"⚡ Exécution de '{engine_b1.architecture_name}' via SpeculativeDraftTargetMoAEngine...")
    out_b1 = engine_b1.execute(prompt=test_task.prompt, complexity=test_task.complexity_level, retrievers=retrievers)
    res_b1 = AlpacaEvalMetricsEvaluator.evaluate_output(out_b1, test_task.task_id, test_task.prompt, test_task.required_facts)
    print(f"✅ Option B1 Réussie : Score {res_b1.score:.1f}/100 | Complétude {res_b1.completeness_percent:.1f}% | {res_b1.latency_seconds:.2f}s")

    # Test 3: Option B (Archetype DAGVotingMoAEngine on Topo 5a)
    print("\n--- 🌟 Test Option B : Archétype 2 (DAG Voting & Graph-of-Thoughts) ---")
    cfg_path_b2 = os.path.join(configs_dir, "topo_5a_dag_voting_with_completeness_loop.json")
    engine_b2 = DAGVotingMoAEngine(cfg_path_b2)
    print(f"⚡ Exécution de '{engine_b2.architecture_name}' via DAGVotingMoAEngine...")
    out_b2 = engine_b2.execute(prompt=test_task.prompt, complexity=test_task.complexity_level, retrievers=retrievers)
    res_b2 = AlpacaEvalMetricsEvaluator.evaluate_output(out_b2, test_task.task_id, test_task.prompt, test_task.required_facts)
    print(f"✅ Option B2 Réussie : Score {res_b2.score:.1f}/100 | Complétude {res_b2.completeness_percent:.1f}% | {res_b2.latency_seconds:.2f}s")

    # Test 4: Option B (Archetype CoTDeliberativeMoAEngine on Topo CoT 3)
    print("\n--- 🛡️ Test Option B : Archétype 3 (CoT Délibératif & Invariant Audit) ---")
    cfg_path_b3 = os.path.join(configs_dir, "topo_cot_3_self_reflective_cot_loop.json")
    engine_b3 = CoTDeliberativeMoAEngine(cfg_path_b3)
    print(f"⚡ Exécution de '{engine_b3.architecture_name}' via CoTDeliberativeMoAEngine...")
    out_b3 = engine_b3.execute(prompt=test_task.prompt, complexity=test_task.complexity_level, retrievers=retrievers)
    res_b3 = AlpacaEvalMetricsEvaluator.evaluate_output(out_b3, test_task.task_id, test_task.prompt, test_task.required_facts)
    print(f"✅ Option B3 Réussie : Score {res_b3.score:.1f}/100 | Complétude {res_b3.completeness_percent:.1f}% | Co-défaillance {res_b3.co_failure_rate:.3f} | {res_b3.latency_seconds:.2f}s")

    # Test 5: Option B (Archetype MonoAndRouterMoAEngine on Topo NextGen 3)
    print("\n--- 🚀 Test Option B : Archétype 4 (Mono-Model & Fast-Path Router) ---")
    cfg_path_b4 = os.path.join(configs_dir, "topo_nextgen_3_tri_tier_entropy_router.json")
    engine_b4 = MonoAndRouterMoAEngine(cfg_path_b4)
    print(f"⚡ Exécution de '{engine_b4.architecture_name}' via MonoAndRouterMoAEngine...")
    out_b4 = engine_b4.execute(prompt=test_task.prompt, complexity=test_task.complexity_level, retrievers=retrievers)
    res_b4 = AlpacaEvalMetricsEvaluator.evaluate_output(out_b4, test_task.task_id, test_task.prompt, test_task.required_facts)
    print(f"✅ Option B4 Réussie : Score {res_b4.score:.1f}/100 | Complétude {res_b4.completeness_percent:.1f}% | {res_b4.latency_seconds:.2f}s")

    print("\n✨ TOUS LES TESTS D'EXÉCUTION DES OPTIONS A ET B ONT RÉUSSI AVEC SUCCÈS SUR METAL MPS !")


if __name__ == "__main__":
    main()
