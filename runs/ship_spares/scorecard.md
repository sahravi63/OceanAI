# Scorecard per iteration

| Iter | Def v | Overall | Dev | Holdout | Answer acc. | Refusal acc. | Fact recall | Grounded | retrieval_miss | prompt_defect | hallucination | wrong_refusal | Kept | Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 17/24 (71%) | 81% | 50% | 63% | 100% | 76% | 94% | 0 | 5 | 1 | 1 | baseline | 31521 |
| 1 | 2 | 19/24 (79%) | 88% | 62% | 74% | 100% | 85% | 95% | 0 | 4 | 1 | 0 | yes | 33641 |
| 2 | 3 | 18/24 (75%) | 81% | 62% | 68% | 100% | 85% | 95% | 1 | 4 | 1 | 0 | **reverted** | 33552 |
| 3 | 3 | 19/24 (79%) | 88% | 62% | 74% | 100% | 88% | 95% | 0 | 4 | 1 | 0 | yes | 33731 |

## Pass rate by case type (final kept iteration)

| Type | n | Pass rate |
|---|---|---|
| ambiguous | 4 | 100% |
| answerable | 9 | 67% |
| multi_doc | 3 | 67% |
| out_of_scope | 4 | 100% |
| tool | 3 | 67% |
| unsupported_gap | 1 | 100% |
