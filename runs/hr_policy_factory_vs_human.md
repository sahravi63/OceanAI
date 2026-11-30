# factory vs human

| Metric | factory | human |
|---|---|---|
| pass_rate | 83% | 71% |
| dev_pass_rate | 88% | 76% |
| holdout_pass_rate | 71% | 57% |
| answer_accuracy | 83% | 67% |
| refusal_accuracy | 83% | 83% |
| fact_recall | 85% | 62% |
| grounded_rate | 94% | 100% |
| type: ambiguous | 75% | 25% |
| type: answerable | 91% | 82% |
| type: multi_doc | 67% | 67% |
| type: out_of_scope | 75% | 75% |
| type: unsupported_gap | 100% | 100% |

## Where factory wins

- ans-06 (answerable): How long do I have to submit my expense claim after returning from a trip, and what happen - human failed: over-refusal: min_score threshold blocked an answerable question
- mdc-02 (multi_doc): What are the requirements for submitting an expense claim and how does it relate to the an - human failed: evidence retrieved but key facts missing from the answer
- amb-01 (ambiguous): How long do I have to file my expense report after my trip? What if I submit it late? - human failed: over-refusal: min_score threshold blocked an answerable question
- amb-02 (ambiguous): How many days of sick leave can u take if a parent dies, and when do u have to use it? - human failed: over-refusal: min_score threshold blocked an answerable question

## Where human wins

- mdc-03 (multi_doc): What are the office hours for standard employees, and how does the leave policy handle pub - factory failed: claims not supported by evidence (numbers ['18', '30', '45', '9'], support 0.667)
