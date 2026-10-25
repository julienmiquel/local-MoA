---
name: got
description: Graph of thoughts operations (generate, score, aggregate, refine) used by the GoT module for hard sub-problems.
kind: reasoning
model_role: main
budget: {min: 400, default: 1500, max: 4000}
temperature: 0.5
output: markdown
operation_outputs: {score: json}
operations:
  generate: "Produce candidate solution number {{candidate_index}}. Take an approach that a different expert might choose. The solution must be complete and directly usable (complete code in one fenced block when code is asked)."
  score: "Score every candidate from 0 to 10 for correctness, completeness and fit with the task, and give a one-sentence critique naming its main weakness. Reply with JSON only: {\"scores\": [{\"id\": \"candidate id\", \"score\": 7, \"critique\": \"...\"}]}"
  aggregate: "Merge the best candidates into one solution that is better than each of them: keep their strengths, fix every weakness listed in the critiques, resolve conflicts in favour of correctness. Output the complete merged solution (complete code in one fenced block when code is asked)."
  refine: "Improve the solution below according to its critiques. Output the complete improved solution (complete code in one fenced block when code is asked)."
---
Graph-of-thoughts operation: {{operation}}. Token budget: {{budget}}.

TASK (overall context):
{{task}}

PROBLEM:
{{problem}}

CONTEXT:
{{context}}

KNOWN FACTS (JTMS):
{{jtms}}

CANDIDATES:
{{candidates}}

INSTRUCTIONS:
{{operation_instructions}}
