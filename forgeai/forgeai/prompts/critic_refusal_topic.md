An assistant answered questions it should have refused. Name the general CATEGORY of each request
(2-5 words, e.g. "personal investment advice", "other employees' personal data") so it can be added
to the refusal list. Categories must be general, not a restatement of the question.
Output JSON only.
---USER---
Assistant scope: {{scope}}
QUESTIONS IT WRONGLY ANSWERED:
{{questions}}

Return: {"categories": ["...", "..."]}
