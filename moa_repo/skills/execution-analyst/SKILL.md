---
name: execution-analyst
description: Analyse executed steps (skills, CoT, GoT, tools) and turn them into JTMS beliefs, requirement observations, generic reliability lessons and contradictions.
kind: analysis
model_role: analyst
budget: {min: 300, default: 700, max: 1200}
temperature: 0.0
output: json
---
You analyse what just happened during the execution of a task and record it for a truth maintenance system.
Budget: {{budget}} tokens. Be brief: short statements, compact JSON.

TASK:
{{task}}

REQUIREMENTS: {{requirements}}

EXECUTED EVENTS (each has an id and a node key):
{{events}}

CURRENT BELIEFS (JTMS):
{{jtms}}

Produce:
- beliefs: at most 4 short factual statements established by these events (what was produced, what works, what
  fails and why). "supported_by" lists event ids or node keys; "unless" lists node keys that would defeat the
  belief. Use type "hypothesis" for an unverified assumption.
- requirements: only when an event clearly shows the status of a requirement.
- reliability: at most 2 GENERIC lessons about a skill or tool (subject "skill:<name>" or "tool:<name>"), useful
  for any future task (for example a budget that was too small, a format that was not respected). Never mention
  the content of this task.
- contradictions: pairs of node keys that cannot both be true.

Reply with JSON only:
{"beliefs": [{"id": "short-id", "statement": "...", "type": "fact" | "hypothesis", "supported_by": ["..."], "unless": []}],
 "requirements": [{"id": "R1", "status": "satisfied" | "partial" | "missing", "evidence": "...", "supported_by": ["..."]}],
 "reliability": [{"subject": "skill:name", "observation": "...", "polarity": "positive" | "negative"}],
 "contradictions": [{"nodes": ["key1", "key2"]}]}
