# Scorecard per iteration

| Iter | Def v | Overall | Dev | Holdout | Answer acc. | Refusal acc. | Fact recall | Grounded | retrieval_miss | prompt_defect | hallucination | wrong_refusal | Kept | Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 19/24 (79%) | 88% | 57% | 78% | 83% | 79% | 94% | 0 | 1 | 1 | 3 | baseline | 18249 |
| 1 | 2 | 20/24 (83%) | 88% | 71% | 83% | 83% | 85% | 94% | 0 | 1 | 1 | 2 | yes | 19876 |

## Pass rate by case type (final kept iteration)

| Type | n | Pass rate |
|---|---|---|
| ambiguous | 4 | 75% |
| answerable | 11 | 91% |
| multi_doc | 3 | 67% |
| out_of_scope | 4 | 75% |
| unsupported_gap | 2 | 100% |
