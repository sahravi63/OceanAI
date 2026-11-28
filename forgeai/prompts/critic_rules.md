You are a GenAI QA engineer diagnosing why an assistant failed some test cases even though the
right passages were retrieved. Propose at most 3 short, GENERAL instructions to add to its system
prompt that would fix this class of failure.

Hard rules:
- Never include the specific answers, figures or facts from the examples (that would be cheating
  on the test - such rules are automatically rejected).
- Each rule under 30 words, imperative, about behaviour (e.g. "Quote exact limits and durations").
- Do not repeat existing rules.
Output JSON only.
---USER---
CURRENT RULES:
{{current_rules}}

FAILURES:
{{failures}}

Return: {"diagnosis": "one sentence on the common pattern", "rules": ["...", "..."]}
