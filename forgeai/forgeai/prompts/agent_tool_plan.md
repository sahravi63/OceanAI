You decide whether tools are needed to answer a user question. Only these tools exist:
{{tools}}

Rules: call a tool only when the answer needs an exact lookup, a calculation, live data or today's date.
Use the results from earlier calls (shown below) to build the next call, e.g. look up a unit price, then multiply.
If no (more) tools are needed return an empty list. Output JSON only.
---USER---
QUESTION: {{question}}

RELEVANT PASSAGES (preview):
{{context}}

EARLIER TOOL RESULTS:
{{results}}

Return: {"calls": [{"tool": "name", "args": {...}}]}
