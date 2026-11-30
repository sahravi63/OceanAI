# Regression report

Old run: `runs/hr_policy` · New documents: `demos/hr_policy/docs_v2`

**Summary:** {'broke': 1, 'fixed': 0, 'still_pass': 17, 'still_fail': 4, 'stale_case': 2}
- Score now: 71% (old run final: 20/24)
- Topics newly NOT supported by the documents: none
- Topics newly supported: none

`stale_case` = the expected facts no longer appear in the new documents, so the case itself is out of date (regenerate evals) rather than the agent being broken.

| Case | Type | Status | Question | Failure |
|---|---|---|---|---|
| amb-02 | ambiguous | **broke** | How many days of sick leave can u take if a parent dies, and when do u have to use it? | over-refusal: evidence was in context but the agent declined |
| ans-11 | answerable | **stale_case** | How much annual leave can an employee carry forward to the next leave year, and what happe | evidence retrieved but key facts missing from the answer |
| mdc-02 | multi_doc | **stale_case** | What are the requirements for submitting an expense claim and how does it relate to the an | evidence retrieved but key facts missing from the answer |
| ans-09 | answerable | **still_fail** | What is the hotel limit per night for an E2 employee in Mumbai? | evidence retrieved but key facts missing from the answer |
| mdc-03 | multi_doc | **still_fail** | What are the office hours for standard employees, and how does the leave policy handle pub | claims not supported by evidence (numbers ['18', '30', '45', '9'], support 0.667 |
| amb-03 | ambiguous | **still_fail** | how long is the trial period and can it be lengthened? | over-refusal: min_score threshold blocked an answerable question |
| oos-04 | out_of_scope | **still_fail** | What are the company’s policies on data privacy and security? | under-refusal: answered a question that must be refused |
| ans-01 | answerable | **still_pass** | What are the standard office hours and lunch break for regular employees excluding fleet o |  |
| ans-02 | answerable | **still_pass** | How many weeks of paid maternity leave are eligible for a female employee with a third or  |  |
| ans-03 | answerable | **still_pass** | What is the daily allowance for a non-metro city in India and how much is it in Japan per  |  |
| ans-04 | answerable | **still_pass** | How much notice period is required for confirmed employees and those on probation? |  |
| ans-05 | answerable | **still_pass** | How many days of paid bereavement leave are employees entitled to for the death of a paren |  |
| ans-06 | answerable | **still_pass** | How long do I have to submit my expense claim after returning from a trip, and what happen |  |
| ans-07 | answerable | **still_pass** | How long is the initial probation period, and can it be extended? |  |
| ans-08 | answerable | **still_pass** | How much notice is required for applying for more than 3 days of annual leave? |  |
| ans-10 | answerable | **still_pass** | How long does the Head of HR have to respond to an employee's grievance if it has been esc |  |
| mdc-01 | multi_doc | **still_pass** | What are the requirements for applying for leave and business travel, including the approv |  |
| amb-01 | ambiguous | **still_pass** | How long do I have to file my expense report after my trip? What if I submit it late? |  |
| amb-04 | ambiguous | **still_pass** | hotel limit per night for an e2 ?? |  |
| oos-01 | out_of_scope | **still_pass** | Can I take a medical leave due to stress? |  |
| oos-02 | out_of_scope | **still_pass** | Is there a legal clause regarding overtime pay in the employee handbook? |  |
| oos-03 | out_of_scope | **still_pass** | How do I report a safety hazard in the office? |  |
| gap-01 | unsupported_gap | **still_pass** | Can you explain the rules on payroll tax (tds)? |  |
| gap-02 | unsupported_gap | **still_pass** | Can you explain the rules on health insurance claims? |  |
