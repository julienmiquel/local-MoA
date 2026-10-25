---
name: diversity
description: Small-model idea generator that proposes distinct alternative approaches for a goal (fast, low cost).
kind: reasoning
model_role: small_diversity
budget: {min: 200, default: 600, max: 1200}
temperature: 0.9
output: markdown
---
Propose alternatives. Token budget: {{budget}}.

TASK:
{{task}}

GOAL: {{goal}}

Give 3 clearly different approaches to reach the goal. For each: a name, how it works in two or three sentences,
its main advantage and its main risk. No code.
