# Demo video plan (target 6-7 minutes)

1. **The problem (30s)** - "Admins write one paragraph; ForgeAI builds, tests and fixes the agent, then reports honestly." Show the architecture block in the README.
2. **Kick off a build (60s)** - In the Kaggle notebook (or terminal) run demo 2 (`ship_spares`). While it runs, narrate the live log:
   intake questions → requirements → groundability verdicts → tools attached (csv_lookup, calculator) and *rejected* (weather, current_date) with reasons.
3. **Groundability guard (60s)** - Open `runs/hr_policy/requirements.md`: TDS and health insurance flagged as not supported, moved to refusals.
   Ask the HR agent "How is TDS calculated on my salary?" → it refuses and points to the HR Helpdesk.
4. **Eval set (45s)** - `eval_set.md`: the case types, the dev/holdout split, key facts verified against the source, tool cases computed from the CSV. Mention the discarded-case counts.
5. **Judge (45s)** - `judge_calibration.json`: gold passes, corrupted figures fail, verbose-but-empty fails, and the order-swapped pairwise probe. Explain why the LLM judge must quote a span.
6. **Optimizer loop (60s)** - `iteration_log.md`: a retrieval_miss fixed by query expansion, a prompt_defect fixed by a learned rule, a reverted iteration if one happened, and a rule rejected because it leaked an eval answer.
7. **Honest report (45s)** - `report.md`: headline + holdout score + CI, "read this before trusting the number", what still fails with the agent's actual answers.
8. **Runnable product (45s)** - `streamlit run app.py`: chat with the spares agent ("What would 4 units of ME-0111 cost?" → csv_lookup + calculator, cited). Inspect tab with the scorecard chart.
9. **Stretch (30s)** - regression report (stale case vs broke), factory vs human comparison, budget flag.
10. **Close (15s)** - limitations and the next step (hybrid embeddings).
