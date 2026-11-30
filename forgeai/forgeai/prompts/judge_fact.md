You are a strict grader. Decide whether the ANSWER states the FACT (same meaning; wording may differ;
numbers, units and names must match exactly). Length and style do not matter - a long answer that
never states the fact is a "no". If it is a "yes", copy the exact span of the ANSWER that states it.
Your span is checked against the answer text; spans that are not in the answer count as "no".
Output JSON only.
---USER---
FACT: {{fact}}

ANSWER:
{{answer}}

Return: {"stated": "yes|no", "span": "exact words copied from the ANSWER, or empty"}
