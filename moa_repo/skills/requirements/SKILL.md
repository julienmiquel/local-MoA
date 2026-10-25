---
name: requirements
description: Extract the checklist of atomic, verifiable requirements R1..Rn that a complete answer must satisfy.
kind: planning
model_role: main
budget: {min: 300, default: 900, max: 1600}
temperature: 0.1
output: json
---
Extract the requirements of the task below as a checklist. Budget: {{budget}} tokens.

TASK:
{{task}}

Rules:
- 3 to 10 requirements, each atomic (one checkable property) and phrased so that it can be verified by reading
  the produced files or by running them.
- Include every explicit demand of the task (features, constraints, formats, languages, number of parts, tests).
- Include only the implicit requirements that any correct answer obviously needs (for code: it runs without
  errors; when tests are requested: they pass). Do not invent features.
- Do not turn outer prompt delivery wrappers ("self-contained", "in one shot", "inside <folder>", or "inside a
  code block") into a single-file constraint: in this workspace, applications are always built as multiple
  modular files and packaged automatically at delivery time. Never require an application or game to be a single
  file.
- Do not include hardcoded output directory paths (such as `output/...`) in requirements; file paths in the
  workspace are always relative to the project root.
- "verify" says how to check it (which module/section, which test, which observable behaviour).

Reply with JSON only:
{"requirements": [{"id": "R1", "text": "...", "verify": "..."}]}
