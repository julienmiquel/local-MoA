"""
Integration and Structural Tests for the Collective LLM Intelligence Treatise Engine.
-------------------------------------------------------------------------------------
Verifies that the generated academic treatise strictly adheres to structural,
mathematical, and bibliographical requirements.
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.collective_agents.treatise_engine import TreatiseEngine


class TestTreatiseEngine(unittest.TestCase):
    def setUp(self):
        self.test_output = os.path.join(BASE_DIR, "output", "test_traite_output.md")

    def tearDown(self):
        if os.path.exists(self.test_output):
            try:
                os.remove(self.test_output)
            except Exception:
                pass

    def test_treatise_generation_and_completeness(self):
        engine = TreatiseEngine(
            backend="emulated",
            num_nodes=5,
            output_path=self.test_output,
        )
        content = engine.generate_full_treatise()

        self.assertTrue(os.path.exists(self.test_output))
        self.assertGreater(len(content), 5000)

        # 1. Verify 5 Chapters
        self.assertIn("## 1. INTRODUCTION & FONDEMENTS", content)
        self.assertIn("## 2. CADRE THÉORIQUE DU PARALLÉLISME COGNITIF", content)
        self.assertIn("## 3. TYPOLOGIES ARCHITECTURALES D'AGRÉGATION", content)
        self.assertIn("## 4. ANALYSE DE L'EFFICIENCE & ÉCONOMIE DU CALCUL", content)
        self.assertIn("## 5. LIMITES, VULNÉRABILITÉS & DÉFIS OUVERTS", content)

        # 2. Verify Mathematical Formulations
        self.assertIn("Condorcet", content)
        self.assertIn(r"P_N(p) =", content)
        self.assertIn("Nitzan-Paroush", content)
        self.assertIn(r"w_i^* = \ln", content)
        self.assertIn("Amdahl", content)
        self.assertIn("Pareto", content)

        # 3. Verify Comparative Table
        self.assertIn("SYNTHÈSE COMPARATIVE MULTIDIMENSIONNELLE", content)
        self.assertIn("Workflow Mono-Modèle Monolithique", content)
        self.assertIn("Workflow Multi-Modèles Parallèle", content)

        # 4. Verify Exhaustive Bibliography (All 13 fundamental citations)
        self.assertIn("Wang, J., Wang, J., Athiwaratkun, B.", content)
        self.assertIn("Mixture-of-Agents Enhances Large Language Model Capabilities", content)
        self.assertIn("LLM-Blender: Ensembling Large Language Models", content)
        self.assertIn("More Agents Is All You Need", content)
        self.assertIn("Improving Factuality and Reasoning in Language Models through Multiagent Debate", content)
        self.assertIn("Encouraging Divergent Thinking in Large Language Models", content)
        self.assertIn("Self-Consistency Improves Chain of Thought Reasoning", content)
        self.assertIn("When Agents Disagree: The Selection Bottleneck", content)
        self.assertIn("Minority Sentinel: Safeguarding High-Conviction Dissenting Opinions", content)
        self.assertIn("FrugalGPT: How to Use Large Language Models", content)
        self.assertIn("RouteLLM: Learning to Route LLMs with Preference Data", content)


if __name__ == "__main__":
    unittest.main()
