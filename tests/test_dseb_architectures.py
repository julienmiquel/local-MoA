"""
Integration test for DSEB Option A and Option B architecture instantiation and execution.
"""

import unittest
from local_llm_adk.architectures.registry import get_architecture
from local_llm_adk.architectures.dseb_option_a_fast_matrix_moa import DSEBOptionAFastMatrixMoA
from local_llm_adk.architectures.dseb_option_b_deep_auditor_moa import DSEBOptionBDeepAuditorMoA


class TestDSEBArchitectures(unittest.TestCase):
    """Test suite verifying registry instantiation and execution interfaces for DSEB A & B."""

    def test_instantiate_option_a_from_registry(self):
        arch_a = get_architecture("topo_dseb_01_fast_matrix_moa")
        self.assertIsInstance(arch_a, DSEBOptionAFastMatrixMoA)
        self.assertEqual(arch_a.architecture_tag, "topo_dseb_01_fast_matrix_moa")

    def test_instantiate_option_b_from_registry(self):
        arch_b = get_architecture("topo_dseb_02_deep_auditor_moa")
        self.assertIsInstance(arch_b, DSEBOptionBDeepAuditorMoA)
        self.assertEqual(arch_b.architecture_tag, "topo_dseb_02_deep_auditor_moa")

    def test_fast_path_routing_option_a(self):
        arch_a = get_architecture("topo_dseb_01_fast_matrix_moa")
        # Direct execution of simple query
        res = arch_a.execute("What is 2+2?")
        self.assertIsNotNone(res)
        self.assertGreater(len(res.final_text), 0)

    def test_fast_path_routing_option_b(self):
        arch_b = get_architecture("topo_dseb_02_deep_auditor_moa")
        res = arch_b.execute("Define recursion in one sentence.")
        self.assertIsNotNone(res)
        self.assertGreater(len(res.final_text), 0)


if __name__ == "__main__":
    unittest.main()
