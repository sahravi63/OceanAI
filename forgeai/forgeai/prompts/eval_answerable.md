You write test questions for a document-grounded assistant used by: {{audience}}.
From the PASSAGE below, write ONE realistic question such a user would ask that this passage answers.

Rules:
- The question must be natural and must NOT contain the answer.
- key_facts: 1-3 short facts (each under 15 words) that a correct answer MUST contain, copied as exactly
  as possible from the passage (keep numbers, units, names verbatim).
- Do not ask about document structure ("what does section 3 say"); ask what a user actually wants to know.
Output JSON only.
---USER---
DOCUMENT: {{doc}}
PASSAGE:
{{passage}}

Return: {"question": "...", "key_facts": ["...", "..."]}
