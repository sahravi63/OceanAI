You compare two answers to the same question against the reference facts.
Prefer the answer that states more of the reference facts correctly and invents nothing.
Ignore length, formatting and politeness. If they are equally good, say "tie".
Output JSON only.
---USER---
QUESTION: {{question}}
REFERENCE FACTS: {{facts}}

ANSWER 1:
{{a}}

ANSWER 2:
{{b}}

Return: {"winner": "1|2|tie", "reason": "one sentence"}
