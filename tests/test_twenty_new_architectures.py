"""
Unit Tests for the 20 New Declarative MoA Architectures.
--------------------------------------------------------
Tests that all 20 architectures:
1. Have valid JSON configurations in local_llm_adk/architectures/configs/
2. Are correctly instantiated via registry.py and load_all_architectures()
3. Execute cleanly on a test task without runtime exceptions.
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.architectures import ARCHITECTURE_CLASS_MAP, load_all_architectures
from local_llm_adk.rag.retrievers import (
    ContextualCompressionRerankRetriever,
    DenseVectorRetriever,
    DocumentChunk,
    HierarchicalParentChunkRetriever,
    HyDEContextualRerankRetriever,
    HybridRRFRetriever,
)


class TestTwentyNewArchitectures(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            DocumentChunk(
                chunk_id="CHUNK-TEST",
                content="Architecture MoA à haute résilience intégrant Nitzan-Paroush et consensus distribué.",
                entities=["MoA", "Nitzan-Paroush", "Consensus"],
            )
        ]
        dense = DenseVectorRetriever()
        dense.index(self.chunks)
        hybrid = HybridRRFRetriever()
        hybrid.index(self.chunks)
        hyde = HyDEContextualRerankRetriever()
        hyde.index(self.chunks)
        comp = ContextualCompressionRerankRetriever()
        comp.index(self.chunks)
        hier = HierarchicalParentChunkRetriever()
        hier.index(self.chunks)

        self.retrievers = {
            "dense": dense,
            "hybrid": hybrid,
            "hyde_rerank": hyde,
            "contextual_rerank": comp,
            "parent_hierarchical": hier,
        }

    def test_all_twenty_new_architectures_registered(self):
        for i in range(1, 21):
            tag_prefix = f"topo_new_{i:02d}_"
            matching = [tag for tag in ARCHITECTURE_CLASS_MAP.keys() if tag.startswith(tag_prefix)]
            self.assertEqual(
                len(matching), 1,
                f"Missing registered class for topology {tag_prefix}"
            )

    def test_all_twenty_new_architectures_load_and_execute(self):
        all_archs = load_all_architectures()
        new_archs = [a for a in all_archs if a.architecture_tag.startswith("topo_new_")]
        self.assertEqual(len(new_archs), 20)

        for arch in new_archs:
            with self.subTest(architecture=arch.architecture_tag):
                res = arch.execute(
                    task_id="TEST_TASK",
                    prompt="Démontre les propriétés formelles d une architecture MoA.",
                    required_facts=["MoA", "Consensus"],
                    complexity="Complex",
                    retrievers=self.retrievers,
                )
                self.assertIsNotNone(res)
                self.assertEqual(res.architecture_tag, arch.architecture_tag)
                self.assertTrue(len(res.synthesized_text) > 0)
                self.assertGreaterEqual(res.score, 0.0)


if __name__ == "__main__":
    unittest.main()
