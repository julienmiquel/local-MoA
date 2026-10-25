---
name: skill-forge
description: Write a new generic skill file (frontmatter + instructions) for a recurring need not covered by the catalog; it is verified and quarantined before use.
kind: meta
model_role: main
budget: {min: 400, default: 1000, max: 1800}
temperature: 0.3
output: markdown
produces: skill
---
Write a new skill. Token budget: {{budget}}.

NEED: {{goal}}
EXISTING SKILLS (do not duplicate): {{catalog}}

The skill is a Markdown file that starts with a YAML header between two `---` lines containing: name (lowercase
words joined by hyphens), description (one sentence), kind (one of generation, reasoning, analysis, evaluation,
meta), model_role (main), budget ({min, default, max} in tokens), temperature, output (code, markdown, json or
text). The body gives precise, generic instructions. It may refer to these variables, each written between
double curly braces: task, goal, budget, contract, dependency_files, dependency_outputs, path, feedback.
It must be useful for many tasks and must not contain the answer or data of any specific task.

Output format: exactly one fenced block (language markdown) containing the whole skill file, nothing else.
