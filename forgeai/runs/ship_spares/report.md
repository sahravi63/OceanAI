# ForgeAI build report - DocAssist

**Generator model:** `ollama:qwen2.5:7b` · **Judge model:** `ollama:llama3.1:8b` · **Definition version:** v3

## Headline

- Final score: **19/24 = 79%** (95% CI 60%-91%); baseline was 71%.
- **Holdout score (cases the optimizer never saw): 62%** on 8 cases (95% CI 31%-86%) - this is the number to trust; dev = 88%.
- Answer accuracy 74% · refusal accuracy 100% · fact recall 88% · grounded rate 95%.
- Remaining failures: {'retrieval_miss': 0, 'prompt_defect': 4, 'hallucination': 1, 'wrong_refusal': 0}.
- Optimizer stop reason: max iterations reached.

## Read this before trusting the number

- Dev beats holdout by 25%: the targeted fixes may be overfitting the dev cases.
- Holdout has only 8 cases - confidence intervals are wide; differences of one case swing the score by 12%.
- The model produced invalid structured output 4 times; deterministic fallbacks were used 1 times (see usage.json by task).
- 1 eval cases came from deterministic templates rather than the LLM generator - they are easier and more literal than real user questions.
- Eval questions are generated from the same documents the agent reads, by a model from the same family, so real users' phrasing will be harder than this set (the 'ambiguous' cases are the best proxy).
- Topics the requester asked for but the documents do not support were flagged and are refused: Approval Rules.

## What still fails, and why

### prompt_defect (4)

_Meaning:_ the right passage was in context but the answer omitted key facts, ignored a tool, or was uncited - a behaviour/instruction problem.

- Pattern: evidence retrieved but key facts missing from the answer - 3 case(s)
- Pattern: did not use required tool 'csv_lookup' - 1 case(s)

| Case | Type | Split | Question | Diagnosis | Agent said |
|---|---|---|---|---|---|
| ans-06 | answerable | holdout | Who approves purchase orders with a total landed cost of USD 5,000? | evidence retrieved but key facts missing from the answer | Purchase orders with a total landed cost of USD 5,000 are approved by the technical manager. |
| ans-08 | answerable | dev | What is the warranty period for parts based on installation date? | evidence retrieved but key facts missing from the answer | The warranty period for parts based on installation date is 12 months. |
| ans-09 | answerable | holdout | How many quotations are required for an order estimated at USD 6,000? | evidence retrieved but key facts missing from the answer | At least three written quotations must be obtained. |
| tool-01 | tool | dev | What is the min order qty for Fuel pump plunger and barrel (part AE-0232)? | did not use required tool 'csv_lookup' | 1 |

### hallucination (1)

_Meaning:_ the answer stated figures or claims that are not in the evidence - the most dangerous failure for a policy assistant.

- Pattern: claims not supported by evidence (numbers ['60'], support 0.56) - 1 case(s)

| Case | Type | Split | Question | Diagnosis | Agent said |
|---|---|---|---|---|---|
| mdc-03 | multi_doc | holdout | What difference exists between the terms for certificates of origin and manufacturer's test certificates in Ha | claims not supported by evidence (numbers ['60'], support 0.56) | Harbourline provides certificates of origin and manufacturer's test certificates free of charge, while Oceanic Marine Supply charges USD 60  |

### Suggested next steps (not applied automatically)

- Try a larger generator model for answering; small models drop secondary facts in multi-part questions.
- Add a post-answer verifier that strips sentences containing unsupported figures before showing them.

## Requirements & groundability guard

- Must-answer topics: 7 kept (3 supported, 4 partial).
- Flagged as unsupported by the documents: Approval Rules.
- Clarifying questions asked: 5 (4 answered, the rest defaulted and listed as assumptions).

  - partial: **Part Number** - LLM said unsupported but lexical coverage is 1.00; kept as partial for human review
  - partial: **Supplier Terms** - While the passage mentions supplier approval, it does not provide comprehensive information on supplier terms and conditions.
  - partial: **Order Cost** - While the passage mentions the total landed cost, it does not provide a clear formula or method to calculate the total cost of an order including discounts.
  - partial: **Quotation Requirements** - While the passage provides information on comparing quotations, it does not cover the entire process of requesting and obtaining quotations.

## Tool selection

| Tool | Decision | Reason | Evidence |
|---|---|---|---|
| csv_lookup | **attached** | Needed to provide exact part numbers, prices, and stock quantities. | signal:\bcatalog(ue)?\b, signal:\bpart (no|number)s?\b, signal:\bstock\b |
| calculator | **attached** | Needed to compute order totals, discounts, and surcharges. | signal:\btotal\b, signal:\bcost(s|ing)?\b, signal:\bcalculat |
| weather | rejected | Not needed as there are no requirements for weather information. | - |
| current_date | rejected | Not needed as there are no requirements for date-dependent information. | - |

## Prompt tournament

Candidates evaluated on a stratified dev subset of 12 cases.

| Prompt style | Pass rate | Fact recall | Refusal acc. | Tokens |
|---|---|---|---|---|
| friendly 🏆 | 92% | 84% | 100% | 15890 |
| checklist | 92% | 79% | 100% | 16664 |
| strict | 75% | 79% | 100% | 15340 |

## Eval set

- 24 generated cases: answerable=9, multi_doc=3, ambiguous=4, out_of_scope=4, unsupported_gap=1, tool=3
- Split: 16 dev / 8 holdout (stratified).
- Discarded during validation (facts not found in source, answer leaked into question, duplicates): {'rejected_multidoc': 1}.

## Judge reliability

- Calibration on synthetic answers with known verdicts: agreement **1.0** over 18 probes: {'gold_should_pass': '6/6', 'corrupted_figures_should_fail': '6/6', 'verbose_empty_should_fail': '6/6'}.
- Position-bias probe (pairwise, both orders): {'gold_vs_vague_both_orders': 'a'}.
- LLM fact-judge calls: 13; LLM 'yes' verdicts overruled because the quoted span was not in the answer: 0.
- Most verdicts are deterministic (fact/number containment, citation validity, unsupported-number detection); the LLM only decides borderline paraphrases and must prove them.

## Cost

- LLM calls: 303 · tokens: 199103 · wall time in LLM: 556.5s.
- By stage: agent.answer: 103667 tok/99 calls, agent.tool_plan: 73579 tok/152 calls, critic.rules: 1181 tok/3 calls, evalgen.answerable: 2845 tok/10 calls, evalgen.multidoc: 1377 tok/4 calls, evalgen.out_of_scope: 529 tok/1 calls, evalgen.paraphrase: 477 tok/4 calls, generator.prompt: 2574 tok/3 calls, generator.tools: 1006 tok/1 calls, groundability: 5933 tok/8 calls, health: 43 tok/1 calls, intake.questions: 979 tok/1 calls, intake.requirements: 1392 tok/1 calls, judge.fact: 3093 tok/13 calls, judge.pairwise: 428 tok/2 calls

