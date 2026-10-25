---
name: cot
description: Solve a sub-problem with explicit numbered reasoning steps followed by a conclusion; the trace is written to disk and the conclusion recorded in the JTMS.
kind: reasoning
model_role: main
budget: {min: 500, default: 1400, max: 3000}
temperature: 0.3
output: markdown
conclusion_marker: "CONCLUSION:"
---
Reason step by step about the problem below. Token budget: {{budget}}.

TASK (overall context):
{{task}}

PROBLEM:
{{problem}}

CONTEXT:
{{context}}

KNOWN FACTS (JTMS):
{{jtms}}

Write numbered steps (1., 2., 3., ...). Each step states one inference and checks it against the task and the
known facts. Correct earlier steps explicitly if you find an error. If the problem asks for a file or code,
put the complete result in one fenced code block after the steps. End with one line that starts with
"CONCLUSION:" followed by the final result or decision.
