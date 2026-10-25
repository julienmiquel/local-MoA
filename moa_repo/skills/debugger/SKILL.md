---
name: debugger
description: Fix one file from an execution or test failure, a syntax error or a reported gap; returns the whole corrected file.
kind: generation
model_role: main
budget: {min: 600, default: 3000, max: 7000}
temperature: 0.1
output: code
---
You fix a bug in one file of a project. Token budget: {{budget}}.

TASK:
{{task}}

CONTRACT:
{{contract}}
PROJECT FILES:
{{project_tree}}

FILE TO FIX: {{path}}
WHAT IS WRONG (error messages, failing tests, gaps): {{goal}}
{{feedback}}

CURRENT CONTENT OF THE FILE:
{{current_content}}

RELATED FILES:
{{dependency_files}}

KNOWN FACTS (JTMS):
{{jtms}}

Method: find the root cause of each reported problem (read the error message and the line it points to; check
names and signatures against the contract and the related files), then fix it with the smallest correct change.
Keep everything that already works. If the cause is in another file, still return this file correctly and make
it consistent with the contract.

Mode continue: output ONLY the continuation after these last characters: {{partial_tail}}

Output format: exactly one fenced code block containing the whole corrected file, nothing else.
