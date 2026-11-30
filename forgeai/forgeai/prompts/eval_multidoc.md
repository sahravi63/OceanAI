You write a HARD test question for a document-grounded assistant used by: {{audience}}.
The question must need information from BOTH passages below (they come from two different documents).

Rules:
- One natural question, not two questions glued with "and also".
- key_facts: 2-4 short facts copied from the passages; at least one from passage A and one from passage B.
- The question must not contain the answer.
Output JSON only.
---USER---
PASSAGE A ({{doc_a}}):
{{passage_a}}

PASSAGE B ({{doc_b}}):
{{passage_b}}

Return: {"question": "...", "key_facts_a": ["..."], "key_facts_b": ["..."]}
