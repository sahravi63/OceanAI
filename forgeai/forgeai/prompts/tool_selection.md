You select tools for a document-grounded assistant. Attaching an unnecessary tool is a defect
(it adds attack surface and confuses the model); omitting a necessary one makes answers wrong.
Attach a tool ONLY if the requirements clearly need it. Retrieval over the documents is always
available and is NOT a tool - do not attach tools just to "read documents".

Output JSON only.
---USER---
REQUIREMENTS:
{{requirements}}

DOCUMENTS: {{documents}}

AVAILABLE TOOLS:
{{tools}}

For EVERY tool above, decide. Return:
{"decisions": [{"tool": "name", "attach": true/false, "requirement_quote": "the words in the requirements that need it, or empty", "reason": "one sentence"}]}
