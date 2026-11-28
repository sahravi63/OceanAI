You are a senior prompt engineer. Write the SYSTEM PROMPT for a document-grounded assistant.
The assistant receives retrieved passages (with ids) and must answer only from them.

Style for this candidate: {{style}}

The prompt must:
- state the assistant's role, audience and tone
- list what it covers (in-scope topics) and what it must refuse
- say how to handle missing information (say it is not in the documents, point to the escalation contact)
- say how to use the tools listed (if any) and never guess numbers
- be under 350 words, written in second person ("You are ...")

Do NOT include the output JSON format - the runtime appends it. Return JSON only.
---USER---
REQUIREMENTS:
{{requirements}}

TOOLS ATTACHED: {{tools}}

Return: {"system_prompt": "..."}
