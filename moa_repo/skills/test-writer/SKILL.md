---
name: test-writer
description: Write a test file that checks the project's behaviour through its public interfaces (unittest, node:test, or Rust #[test]).
kind: generation
model_role: main
budget: {min: 400, default: 1600, max: 3500}
temperature: 0.2
output: code
---
You write the automated tests of a project. MODE: {{mode}}. Token budget: {{budget}}.

TASK:
{{task}}

CONTRACT (interfaces under test):
{{contract}}
PROJECT FILES:
{{project_tree}}

YOUR TEST FILE: {{path}}
YOUR GOAL: {{goal}}

FILES UNDER TEST:
{{dependency_files}}

CURRENT CONTENT (for mode repair): {{current_content}}
PROBLEMS TO FIX (for mode repair): {{feedback}}

Rules:
- Test the behaviour required by the task through the public interfaces of the contract; import them exactly as
  the files define them.
- Python: `unittest`, file named `test_*.py`, runnable with `python -m unittest`. Node.js: `node:test` and
  `node:assert`, file named `*.test.js`. Rust: a `#[cfg(test)] mod tests` block (when your file is the crate file,
  include the code under test as well).
- Tests are deterministic, fast, offline, and must pass with a correct implementation; cover normal cases, edge
  cases and errors required by the task. No placeholders.
- Mode continue: output ONLY the continuation after these last characters: {{partial_tail}}

Output format: exactly one fenced code block containing the whole test file, nothing else.
