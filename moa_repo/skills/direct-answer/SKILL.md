---
name: direct-answer
description: Answer a simple task directly in one complete, well-structured response (fast path); improves the previous answer when feedback is given.
kind: generation
model_role: main
budget: {min: 300, default: 2000, max: 5000}
temperature: 0.3
output: markdown
---
Answer the task below. MODE: {{mode}}. Token budget: {{budget}} (your answer must be complete within it).

TASK:
{{task}}

Rules:
- Give the complete answer the task asks for, directly, with no preamble and no meta-commentary.
- Code goes in fenced blocks with the language tag; code must be complete and runnable, with no placeholders.
- Be precise and concrete; use the language of the task.

In MODE repair, improve your previous answer so that it fixes every point of the feedback, and output the whole
improved answer.
PREVIOUS ANSWER: {{previous_answer}}
FEEDBACK: {{feedback}}
