"""
Unit Tests for RAG Retrievers and MoA RAG Integrator.
------------------------------------------------------
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.rag.retrievers import (
    BM25Retriever,
    DenseVectorRetriever,
    DocumentChunk,
    GraphEntityRetriever,
    HybridRRFRetriever,
    SelfReflectiveAgenticRetriever,
)
from local_llm_adk.rag.moa_rag_integrator import MoARagSwarm


class TestRagRetrieversAndMoA(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            DocumentChunk(
                chunk_id="CHUNK-1",
                content="Raft consensus requires a majority quorum of floor(N/2) + 1 nodes.",
                entities=["Raft", "quorum", "majority"],
            ),
            DocumentChunk(
                chunk_id="CHUNK-2",
                content="Apple Silicon unified memory uses Metal MTLResourceStorageModeShared for zero-copy.",
                entities=["Apple Silicon", "Metal", "zero-copy"],
            ),
            DocumentChunk(
                chunk_id="CHUNK-3",
                content="Ed25519 cryptographic signatures protect against nonce replay attacks.",
                entities=["Ed25519", "nonce", "replay"],
            ),
        ]

    def test_bm25_retriever(self):
        bm25 = BM25Retriever()
        bm25.index(self.chunks)
        res = bm25.retrieve("Raft quorum majority", top_k=1)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].chunk.chunk_id, "CHUNK-1")

    def test_dense_vector_retriever(self):
        dense = DenseVectorRetriever()
        dense.index(self.chunks)
        res = dense.retrieve("Apple Metal shared memory", top_k=1)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].chunk.chunk_id, "CHUNK-2")

    def test_hybrid_rrf_retriever(self):
        hybrid = HybridRRFRetriever()
        hybrid.index(self.chunks)
        res = hybrid.retrieve("Ed25519 signature replay", top_k=1)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].chunk.chunk_id, "CHUNK-3")

    def test_graph_entity_retriever(self):
        graph = GraphEntityRetriever()
        graph.index(self.chunks)
        res = graph.retrieve("What does Raft do with quorum?", top_k=1)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].chunk.chunk_id, "CHUNK-1")

    def test_self_reflective_agentic_retriever(self):
        crag = SelfReflectiveAgenticRetriever()
        crag.index(self.chunks)
        res = crag.retrieve("Explain Metal zero-copy on Apple Silicon", top_k=1)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].chunk.chunk_id, "CHUNK-2")

    def test_moa_rag_swarm_execution(self):
        swarm = MoARagSwarm(self.chunks)
        out = swarm.execute_rag_pipeline("Raft consensus and Ed25519 security", rag_mode="decentralized_multi_rag")
        self.assertTrue(out.rag_enabled)
        self.assertGreater(out.global_factual_grounding, 90.0)
        self.assertLess(out.hallucination_rate_percent, 5.0)
        self.assertGreater(len(out.citations), 0)


if __name__ == "__main__":
    unittest.main()
