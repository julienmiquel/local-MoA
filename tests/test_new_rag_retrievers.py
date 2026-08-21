"""
Unit Tests for Novel RAG Retrievers:
- HyDEContextualRerankRetriever
- ContextualCompressionRerankRetriever
- HierarchicalParentChunkRetriever
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.rag.retrievers import (
    ContextualCompressionRerankRetriever,
    DocumentChunk,
    HierarchicalParentChunkRetriever,
    HyDEContextualRerankRetriever,
)


class TestNewRagRetrievers(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            DocumentChunk(
                chunk_id="CHUNK-NITZAN",
                content="La théorie de Nitzan-Paroush prouve que la règle de décision optimale est une somme pondérée par les log-odds des compétences individuelles des agents.",
                entities=["Nitzan-Paroush", "Log-Odds", "Vote", "Optimale"],
            ),
            DocumentChunk(
                chunk_id="CHUNK-CRDT",
                content="Les Conflict-Free Replicated Data Types (CRDTs) garantissent la convergence éventuelle forte sans coordination centrale via des semi-treillis semi-ordonnés.",
                entities=["CRDT", "Convergence", "Semi-treillis"],
            ),
            DocumentChunk(
                chunk_id="CHUNK-DIFFUSION",
                content="Diffusion Gemma utilise la diffusion discrète par masquage de blocs pour générer des canevas textuels en temps constant de manière non-autorégressive.",
                entities=["Diffusion Gemma", "Discrète", "Non-autorégressif"],
            ),
        ]

    def test_hyde_contextual_rerank_retriever(self):
        retriever = HyDEContextualRerankRetriever()
        retriever.index(self.chunks)
        
        # Test hypothetical document generation and retrieval
        results = retriever.retrieve("Comment fonctionne la règle de vote optimale de Nitzan-Paroush ?", top_k=1)
        self.assertTrue(len(results) >= 1)
        self.assertEqual(results[0].chunk.chunk_id, "CHUNK-NITZAN")
        self.assertEqual(results[0].retrieval_method, "HyDE_Contextual_Rerank")
        self.assertGreater(results[0].score, 0.0)

    def test_contextual_compression_rerank_retriever(self):
        retriever = ContextualCompressionRerankRetriever()
        retriever.index(self.chunks)
        
        results = retriever.retrieve("convergence éventuelle sans coordination CRDT", top_k=1)
        self.assertTrue(len(results) >= 1)
        self.assertIn("CHUNK-CRDT", results[0].chunk.chunk_id)
        self.assertEqual(results[0].retrieval_method, "Contextual_Compression_Rerank")
        self.assertIn("crdt", results[0].chunk.content.lower())

    def test_hierarchical_parent_chunk_retriever(self):
        retriever = HierarchicalParentChunkRetriever()
        retriever.index(self.chunks)
        
        results = retriever.retrieve("diffusion discrète non-autorégressive", top_k=1)
        self.assertTrue(len(results) >= 1)
        self.assertEqual(results[0].chunk.chunk_id, "CHUNK-DIFFUSION")
        self.assertEqual(results[0].retrieval_method, "Hierarchical_Parent_Chunk")


if __name__ == "__main__":
    unittest.main()
