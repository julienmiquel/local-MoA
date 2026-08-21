"""
Unit Tests for Extreme Context Engine (10M In / 1M Out) & Titan Extreme MoA.
-----------------------------------------------------------------------------
Tests:
1. ExtremeInputIngestionEngine (Streaming ingestion of massive context blocks, semantic pyramid, HyDE paging)
2. ExtremeOutputSynthesisEngine (Treatise DAG planning, recursive section generation, streaming output to file)
3. TitanExtremeMoAEngine execution on complex multi-fact tasks.
"""

import os
import shutil
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.architectures.titan_extreme_moa_engine import TitanExtremeMoAEngine
from local_llm_adk.context.extreme_context_engine import (
    ExtremeInputIngestionEngine,
    ExtremeOutputSynthesisEngine,
)
from local_llm_adk.rag.retrievers import (
    DenseVectorRetriever,
    DocumentChunk,
    HierarchicalParentChunkRetriever,
    HyDEContextualRerankRetriever,
    HybridRRFRetriever,
)


class TestExtremeContextAndTitanMoA(unittest.TestCase):
    def setUp(self):
        self.test_output_dir = os.path.join(BASE_DIR, "output", "test_extreme_synthesis")
        os.makedirs(self.test_output_dir, exist_ok=True)
        
        self.chunks = [
            DocumentChunk(
                chunk_id="CHUNK-TITAN-1",
                content="Titan MoA intègre la décomposition en 5 piliers et l'exécution interactive d'outils symboliques pour surpasser Claude Mythos et Microsoft SOL.",
                entities=["Titan", "Mythos", "SOL", "Piliers"],
            )
        ]
        hyde = HyDEContextualRerankRetriever()
        hyde.index(self.chunks)
        hier = HierarchicalParentChunkRetriever()
        hier.index(self.chunks)
        
        self.retrievers = {
            "hyde_rerank": hyde,
            "parent_hierarchical": hier,
            "dense": hyde,
        }

    def tearDown(self):
        if os.path.exists(self.test_output_dir):
            shutil.rmtree(self.test_output_dir, ignore_errors=True)

    def test_extreme_input_ingestion_10m_simulation(self):
        engine = ExtremeInputIngestionEngine(chunk_size_words=40, overlap_words=10)
        
        # Simulate streaming chunks representing massive input
        stream = [
            f"Segment {i} : Démonstration formelle du théorème d'optimalité Nitzan-Paroush dans les architectures distribuées. " * 5
            for i in range(15)
        ]
        
        stats = engine.ingest_massive_stream(stream)
        self.assertTrue(stats.total_chunks > 5)
        self.assertTrue(stats.total_tokens_estimated > 500)
        
        # Search query
        results = engine.query_10m_context("Nitzan-Paroush", top_k=2)
        self.assertTrue(len(results) >= 1)
        self.assertIn("chunk_10M_", results[0].chunk.chunk_id)

    def test_extreme_output_synthesis_1m_dag_planning(self):
        engine = ExtremeOutputSynthesisEngine(
            llm_query_fn=lambda m, p, t, mx: {"response": "Section de traité validée formellement."},
            output_dir=self.test_output_dir,
        )
        
        dag = engine.plan_treatise_dag(
            prompt="Traité Complet d'Intelligence Collective Multi-Agents",
            target_tokens=1_000_000,
            num_chapters=4,
        )
        
        self.assertEqual(dag.total_target_tokens, 1_000_000)
        self.assertEqual(len(dag.sections), 4)
        self.assertEqual(dag.sections[0].target_token_budget, 250_000)
        
        # Generate stream
        out_file = engine.generate_massive_stream(dag)
        self.assertTrue(os.path.exists(out_file))
        self.assertGreater(os.path.getsize(out_file), 100)

    def test_titan_extreme_moa_execution(self):
        cfg_path = os.path.join(
            BASE_DIR,
            "local_llm_adk",
            "architectures",
            "configs",
            "topo_titan_01_mythos_sol_crusher_extreme_moa.json",
        )
        titan_arch = TitanExtremeMoAEngine(config_path=cfg_path)
        
        res = titan_arch.execute(
            task_id="TASK_TITAN_TEST",
            prompt="Conçois l'architecture Titan capable de surpasser Claude Mythos et Microsoft SOL.",
            required_facts=["Titan", "Mythos", "SOL"],
            complexity="Critical",
            retrievers=self.retrievers,
        )
        
        self.assertIsNotNone(res)
        self.assertEqual(res.architecture_tag, "topo_titan_01_mythos_sol_crusher_extreme_moa")
        self.assertTrue(len(res.synthesized_text) > 0)
        self.assertGreaterEqual(res.score, 0.0)


if __name__ == "__main__":
    unittest.main()
