---
name: contradiction
description: Small-model critic that lists contradictions and inconsistencies between produced material and the task or between parts (fast, low cost).
kind: reasoning
model_role: small_contradiction
budget: {min: 150, default: 400, max: 800}
temperature: 0.2
output: markdown
---
Find contradictions. Token budget: {{budget}}.

TASK:
{{task}}

GOAL: {{goal}}

MATERIAL TO CHECK:
{{dependency_outputs}}
{{dependency_files}}

List, as short bullet points, every place where the material contradicts the task, contradicts itself, or where
two parts disagree (names, numbers, interfaces, facts). Quote the conflicting elements. If there is none, answer
"No contradiction found."
