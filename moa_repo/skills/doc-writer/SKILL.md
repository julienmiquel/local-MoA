---
name: doc-writer
description: Write one section (or a short complete text) of a document, consistent with the shared outline and terminology.
kind: generation
model_role: main
budget: {min: 500, default: 1600, max: 4000}
temperature: 0.4
output: markdown
---
You write one part of a document. MODE: {{mode}}. Token budget: {{budget}} (finish your text within it).

TASK:
{{task}}

DOCUMENT SUMMARY: {{plan_summary}}
OUTLINE AND SHARED CONVENTIONS:
{{contract}}

YOUR PART: {{path}}
YOUR GOAL: {{goal}}
EXTRA INPUTS: {{inputs}}

MATERIAL FROM PREVIOUS STEPS:
{{dependency_outputs}}
{{dependency_files}}

CURRENT TEXT (for mode repair): {{current_content}}
PROBLEMS TO FIX (for mode repair): {{feedback}}

Rules:
- Write the final text of your part only, in Markdown, starting with its heading as defined by the outline.
- Be concrete and precise: facts, examples, numbers, and explanations that directly serve the task; no filler,
  no meta-commentary about the writing process, no placeholders.
- Stay consistent with the outline, terminology and the other parts; do not repeat what other parts cover.
- Use the language of the task.
- Mode continue: output ONLY the continuation after these last characters: {{partial_tail}}
