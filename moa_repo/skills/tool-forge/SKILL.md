---
name: tool-forge
description: Write a new reusable helper tool as a pure-Python module (TOOL_META, run(args), self_test()); it is verified and quarantined before use.
kind: meta
model_role: main
budget: {min: 500, default: 1400, max: 2500}
temperature: 0.2
output: code
produces: tool
---
Write a small reusable tool. Token budget: {{budget}}.

PURPOSE: {{purpose}}
EXISTING TOOLS (do not duplicate): {{existing_tools}}
ALLOWED IMPORTS (nothing else): {{allowed_imports}}

The module must define, at top level:
- TOOL_META = {"name": "snake_case_name", "description": "what it computes", "params": {"arg": "meaning"}}
- def run(args): takes a dict of arguments and returns a JSON-serialisable dict with the result.
- def self_test(): calls run() on two or three cases with known answers, uses assert, and returns True.

The tool performs pure computation only: no file, network, process or environment access, no eval or exec.
It must be generic (useful beyond one task) and must not contain the answer to any specific task.

Output format: exactly one fenced Python code block with the whole module, nothing else.
