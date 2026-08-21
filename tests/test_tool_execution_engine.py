"""
Unit Tests for the Autonomous Tool Execution Engine.
----------------------------------------------------
Tests:
1. PythonCodeExecutionTool (Single expressions, multi-line blocks, math calculations, error handling)
2. AstSyntaxValidatorTool (Valid/Invalid Python, JSON parsing)
3. LocalToolRegistry (XML tag interception and live execution response augmentation)
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from local_llm_adk.tools.tool_executor import (
    AstSyntaxValidatorTool,
    LocalToolRegistry,
    PythonCodeExecutionTool,
)


class TestToolExecutionEngine(unittest.TestCase):
    def setUp(self):
        self.registry = LocalToolRegistry()
        self.python_tool = PythonCodeExecutionTool()
        self.ast_tool = AstSyntaxValidatorTool()

    def test_python_eval_single_expression(self):
        res = self.python_tool.execute("2 ** 10")
        self.assertTrue(res.success)
        self.assertIn("1024", res.output)

    def test_python_eval_multiline_computation(self):
        code = """
import math
vals = [math.sin(x) for x in range(5)]
round(sum(vals), 4)
"""
        res = self.python_tool.execute(code)
        self.assertTrue(res.success)
        self.assertIn("Result: 0.1429", res.output)

    def test_python_eval_syntax_error_handling(self):
        res = self.python_tool.execute("def broken_func(")
        self.assertFalse(res.success)
        self.assertIsNotNone(res.error)

    def test_ast_syntax_validator_python(self):
        valid_code = "def add(a: int, b: int) -> int:\n    return a + b\n"
        res = self.ast_tool.execute(valid_code, "python")
        self.assertTrue(res.success)
        self.assertIn("VALID_PYTHON_AST", res.output)

        invalid_code = "class A: def __init__(self"
        res_err = self.ast_tool.execute(invalid_code, "python")
        self.assertFalse(res_err.success)

    def test_ast_syntax_validator_json(self):
        valid_json = '{"name": "MoA", "nodes": 5, "active": true}'
        res = self.ast_tool.execute(valid_json, "json")
        self.assertTrue(res.success)

        invalid_json = '{"name": "MoA", "nodes": 5,'
        res_err = self.ast_tool.execute(invalid_json, "json")
        self.assertFalse(res_err.success)

    def test_tool_call_interception_and_augmentation(self):
        prompt_with_tool = (
            "Début de réflexion.\n"
            "<tool_call>\n"
            "{\"tool\": \"python_eval\", \"args\": {\"code\": \"import math; math.comb(10, 5)\"}}\n"
            "</tool_call>\n"
            "Fin de réflexion."
        )
        augmented, executed_results = self.registry.parse_and_execute_tool_calls(prompt_with_tool)
        
        self.assertEqual(len(executed_results), 1)
        self.assertTrue(executed_results[0].success)
        self.assertIn("252", executed_results[0].output)
        self.assertIn("<tool_response tool=\"python_eval\">", augmented)
        self.assertIn("252", augmented)


if __name__ == "__main__":
    unittest.main()
