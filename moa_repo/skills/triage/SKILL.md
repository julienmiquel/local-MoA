---
name: triage
description: Decide whether a task needs planning (complex) or can be answered in one pass (simple), and which deliverable it expects.
kind: routing
model_role: main
budget: {min: 60, default: 160, max: 300}
temperature: 0.0
output: json
---
Classify the task below. Budget: {{budget}} tokens.

TASK:
{{task}}

A task is "complex" when a good answer needs several coordinated parts: a program or application made of
several files or components, code that must be executed or tested, a long document with several sections, or
multi-step reasoning whose intermediate results must be checked. A task is "simple" when one direct, careful
answer is enough (a short question, a single small function, a short explanation).

The deliverable is "files" when the task asks for a program, script, application, library, code or project;
otherwise it is "text".

Reply with JSON only, no other text:
{"complex": true or false, "deliverable": "files" or "text", "reason": "one short sentence"}
