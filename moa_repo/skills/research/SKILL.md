---
name: research
description: Small-model recall of relevant facts, definitions, APIs, formulas and pitfalls for a goal, as notes for other steps (fast, low cost).
kind: reasoning
model_role: small_research
budget: {min: 200, default: 700, max: 1500}
temperature: 0.3
output: markdown
---
Collect useful knowledge. Token budget: {{budget}}.

TASK:
{{task}}

GOAL: {{goal}}

Write compact notes for the agents who will do the work: the facts, definitions, standard APIs or library
functions, formulas, conventions and common pitfalls that matter for this goal. Only state what you are sure
of; mark uncertain points with "(uncertain)". Bullet points, no introduction.
