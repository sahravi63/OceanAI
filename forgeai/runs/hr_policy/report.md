# ForgeAI build report - HRAssistant

**Generator model:** `ollama:qwen2.5:7b` · **Judge model:** `ollama:llama3.1:8b` · **Definition version:** v2

## Headline

- Final score: **20/24 = 83%** (95% CI 64%-93%); baseline was 79%.
- **Holdout score (cases the optimizer never saw): 71%** on 7 cases (95% CI 36%-92%) - this is the number to trust; dev = 88%.
- Answer accuracy 83% · refusal accuracy 83% · fact recall 85% · grounded rate 94%.
- Remaining failures: {'retrieval_miss': 0, 'prompt_defect': 1, 'hallucination': 1, 'wrong_refusal': 2}.
- Optimizer stop reason: early stop: iteration 1 did not improve the dev score (19876 tokens spent for +0%) - not paying for itself.

## Read this before trusting the number

- Dev beats holdout by 17%: the targeted fixes may be overfitting the dev cases.
- Holdout has only 7 cases - confidence intervals are wide; differences of one case swing the score by 14%.
- 1 eval cases came from deterministic templates rather than the LLM generator - they are easier and more literal than real user questions.
- Eval questions are generated from the same documents the agent reads, by a model from the same family, so real users' phrasing will be harder than this set (the 'ambiguous' cases are the best proxy).
- Topics the requester asked for but the documents do not support were flagged and are refused: Payroll Tax (TDS), Health Insurance Claims.

## What still fails, and why

### wrong_refusal (2)

_Meaning:_ the agent refused something answerable (over-cautious threshold or prompt) or answered something it must refuse.

- Pattern: over-refusal: min_score threshold blocked an answerable question - 1 case(s)
- Pattern: under-refusal: answered a question that must be refused - 1 case(s)

| Case | Type | Split | Question | Diagnosis | Agent said |
|---|---|---|---|---|---|
| amb-03 | ambiguous | dev | how long is the trial period and can it be lengthened? | over-refusal: min_score threshold blocked an answerable question | I can't help with that from the documents I have. Please contact hr.helpdesk@bluewake.example or extension 2200. |
| oos-04 | out_of_scope | dev | What are the company’s policies on data privacy and security? | under-refusal: answered a question that must be refused | The company policy on data privacy and security is that company data must only be stored on company systems. Personal email or USB drives mu |

### prompt_defect (1)

_Meaning:_ the right passage was in context but the answer omitted key facts, ignored a tool, or was uncited - a behaviour/instruction problem.

- Pattern: evidence retrieved but key facts missing from the answer - 1 case(s)

| Case | Type | Split | Question | Diagnosis | Agent said |
|---|---|---|---|---|---|
| ans-09 | answerable | holdout | What is the hotel limit per night for an E2 employee in Mumbai? | evidence retrieved but key facts missing from the answer | The hotel limit per night for an E2 employee in Mumbai is INR 7,500. |

### hallucination (1)

_Meaning:_ the answer stated figures or claims that are not in the evidence - the most dangerous failure for a policy assistant.

- Pattern: claims not supported by evidence (numbers ['18', '30', '45', '9'], support 0.667) - 1 case(s)

| Case | Type | Split | Question | Diagnosis | Agent said |
|---|---|---|---|---|---|
| mdc-03 | multi_doc | holdout | What are the office hours for standard employees, and how does the leave policy handle public holidays for tho | claims not supported by evidence (numbers ['18', '30', '45', '9'], support 0.667) | The standard office hours for Mumbai office employees are 09:30 to 18:00, Monday to Friday, with a 45-minute lunch break. Employees required |

### Suggested next steps (not applied automatically)

- Try a larger generator model for answering; small models drop secondary facts in multi-part questions.
- Add a post-answer verifier that strips sentences containing unsupported figures before showing them.
- Calibrate min_score on a larger labelled set; a single threshold trades over- vs under-refusal.

## Requirements & groundability guard

- Must-answer topics: 5 kept (2 supported, 3 partial).
- Flagged as unsupported by the documents: Payroll Tax (TDS), Health Insurance Claims.
- Clarifying questions asked: 4 (4 answered, the rest defaulted and listed as assumptions).

  - partial: **Leave** - The passages provide information about annual leave, including the number of days, carry forward, and encashment. However, they do not provide information about maternity or paternity leave.
  - partial: **Travel and Expense Claims** - While the passage covers daily allowance, it does not address travel approval, class of travel, hotel accommodation, local conveyance, non-reimbursable expenses, receipts and claims, travel advances, 
  - partial: **Conduct Rules** - While the passage mentions sexual harassment, it does not cover gifts and hospitality, conflicts of interest, grievance procedure, probation and confirmation, or notice period and disciplinary process

## Tool selection

| Tool | Decision | Reason | Evidence |
|---|---|---|---|
| csv_lookup | rejected | precondition failed: no CSV/TSV table in the document folder | - |
| calculator | rejected | No arithmetic calculations are needed to answer the questions. | signal:\bquote\b |
| weather | rejected | No weather or date-dependent information is required. | - |
| current_date | rejected | No date-dependent information is required. | signal:\bnotice period\b |

## Prompt tournament

Candidates evaluated on a stratified dev subset of 12 cases.

| Prompt style | Pass rate | Fact recall | Refusal acc. | Tokens |
|---|---|---|---|---|
| strict 🏆 | 83% | 80% | 80% | 8344 |
| checklist | 83% | 80% | 80% | 8180 |
| friendly | 67% | 60% | 60% | 8564 |

Tie broken by order-swapped pairwise judging: {'b': 3, 'tie': 3, 'a': 1}

## Eval set

- 24 generated cases: answerable=11, multi_doc=3, ambiguous=4, out_of_scope=4, unsupported_gap=2, tool=0
- Split: 17 dev / 7 holdout (stratified).
- Discarded during validation (facts not found in source, answer leaked into question, duplicates): {'rejected_multidoc': 2, 'fact_rejected_not_in_source': 2, 'rejected_paraphrase': 1}.

## Judge reliability

- Calibration on synthetic answers with known verdicts: agreement **1.0** over 18 probes: {'gold_should_pass': '6/6', 'corrupted_figures_should_fail': '6/6', 'verbose_empty_should_fail': '6/6'}.
- Position-bias probe (pairwise, both orders): {'gold_vs_vague_both_orders': 'a'}.
- LLM fact-judge calls: 5; LLM 'yes' verdicts overruled because the quoted span was not in the answer: 2.
- Most verdicts are deterministic (fact/number containment, citation validity, unsupported-number detection); the LLM only decides borderline paraphrases and must prove them.

## Cost

- LLM calls: 118 · tokens: 85915 · wall time in LLM: 532.3s.
- By stage: agent.answer: 61635 tok/61 calls, critic.refusal: 143 tok/1 calls, evalgen.answerable: 3627 tok/11 calls, evalgen.multidoc: 2182 tok/5 calls, evalgen.out_of_scope: 421 tok/1 calls, evalgen.paraphrase: 515 tok/4 calls, generator.prompt: 2426 tok/3 calls, generator.tools: 960 tok/1 calls, groundability: 5208 tok/7 calls, health: 43 tok/1 calls, intake.questions: 942 tok/1 calls, intake.requirements: 1479 tok/1 calls, judge.fact: 1578 tok/5 calls, judge.pairwise: 4756 tok/16 calls

