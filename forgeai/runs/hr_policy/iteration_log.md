# Iteration log (every change the optimizer made)

## Iteration 1 - wrong_refusal (kept)

- **What changed:** under-refusal: refusal categories ['company policies', 'data privacy'], min_score 0.25->0.3; over-refusal by threshold on 1 case(s): min_score -> 0.23
- **Why:** refusal behaviour did not match the expected behaviour
- **Failures it targeted:** amb-03, oos-04
- **Now passing:** none
- **Still failing:** amb-03, oos-04
- **Dev score:** 88% → 88% (overall 79% → 83%)


**Stop reason:** early stop: iteration 1 did not improve the dev score (19876 tokens spent for +0%) - not paying for itself
