# ForgeAI - the agent that builds agents

# Youttube demo video link : https://youtu.be/r1Z39k2O5KM

ForgeAI takes a **one-paragraph brief** and a **folder of documents** and, unattended, produces a **working, tested agent**:
system prompt, retrieval configuration, tool selection, output contract and an auto-generated eval set. It then
**judges, diagnoses and repairs** that agent for up to 3 iterations and ships it with an **honest report**.

> Built for small, imperfect open models (Qwen 2.5 3B/7B, Llama 3.x 8B via Ollama). The whole design assumes every
> LLM output may be wrong, so each LLM stage gets a deterministic check that catches it when it is.

```
brief + docs ──► 1 Intake ──► 2 Groundability ──► 3 Generator ──► 4 Eval generator ──► 5 Judge ──► 6 Critic/Optimizer ──► 7 Report
                  ≤5 Qs        guard (quote-        prompt ×3,       ≥20 cases, each       det. checks    classify → targeted     scorecards,
                  requirements verified)            tools (2-key),   verified against      + LLM with     patch → re-run (≤3),    iteration log,
                  doc          flags gaps           retrieval,       its source            proof          rollback on regression  what still fails
                                                    contract                                                                       ▼
                                                                                              8 Generic runner (CLI / Streamlit) loads any definition
```

## The nine core requirements → where they live

| # | Requirement | Implementation | Key file |
|---|---|---|---|
| 1 | Intake interviewer | Reads brief + document inventory (headings, CSV schema), asks **≤5** questions (hard-capped, de-duplicated) interactively, from a file, or unattended with defaults that are recorded as *assumptions*. Writes `requirements.json/.md` (scope, audience, tone, must-answer, must-refuse, capability needs) | `forgeai/intake.py` |
| 2 | Groundability guard | Every must-answer topic is checked against retrieved passages. The LLM must give a verdict **plus a verbatim quote**; the quote is verified against the passage, and an invented quote downgrades the verdict. Unsupported topics are **flagged in the requirements**, moved to the refusal list and turned into `unsupported_gap` eval cases. `--strict` aborts the build instead | `forgeai/groundability.py` |
| 3 | Agent generator | Declarative `AgentDefinition` (JSON): system prompt (LLM-written + a factory-owned *grounding contract*), chunking/retrieval parameters derived from document statistics, tools, output contract (JSON schema + rules), refusal policy | `forgeai/generator.py`, `schemas.py` |
| - | Tool selection | **Two-key gate**: the LLM proposes tools *and* the requirements text must contain capability signals (negation-aware, so "refuse weather questions" doesn't count as a need), plus hard preconditions (`csv_lookup` needs a table). Rejected tools are logged with reasons | `generator.select_tools`, `tools.py` |
| 4 | Eval generator | ≥20 cases from the documents: answerable (source doc + key facts), multi-document, ambiguous paraphrases, out-of-scope, unsupported-gap, tool cases computed from the CSV (ground truth by construction). Every key fact must be found in its source passage and the question must not leak the answer, or the case is discarded. Stratified **dev/holdout split**. Prompts are committed in `forgeai/prompts/` | `forgeai/evalgen.py` |
| 5 | Judge | Deterministic first (fact & number containment, citation validity, unsupported-number detection, support ratio, refusal flag). The LLM only grades borderline paraphrases, **one atomic fact at a time**, and must return a span that is verified to exist in the answer. Pairwise comparisons run in **both orders**, and disagreement counts as a tie. Optional separate judge model. **Calibration probes** (gold / corrupted figures / verbose-but-empty) are reported | `forgeai/judge.py` |
| 6 | Critic–optimizer loop | Every failure is classified as `retrieval_miss / prompt_defect / hallucination / wrong_refusal`, and each category gets a targeted patch (query-expansion synonyms + top_k, learned rule, grounding rule + threshold, refusal categories / threshold). Re-runs the **full** set; **reverts** any patch batch that lowers the dev score; ≤3 iterations; every change logged with before/after scores. Patches that would leak eval answers into the prompt are rejected | `forgeai/critic.py`, `optimizer.py` |
| 7 | Honest reporting | `report.md`: headline with 95% CI, **holdout score**, auto-generated caveats (100% is suspicious, dev≫holdout = overfitting, template-generated cases, judge calibration), what still fails grouped by cause with the agent's actual answers, tool decisions, tournament, cost | `forgeai/report.py` |
| 8 | Runnable product | Generic runtime used by evals, CLI chat and the Streamlit UI, so what's tested is what ships | `forgeai/agent_runtime.py`, `cli.py`, `app.py` |
| 9 | Two demonstrations | `runs/hr_policy` and `runs/ship_spares`: full artifacts (see below) | `demos/`, `runs/` |

### Stretch goals implemented

| Stretch goal | How |
|---|---|
| Prompt tournament | 3 prompt styles (strict / friendly / checklist) evaluated on a stratified dev subset; ties broken by order-swapped pairwise judging → `tournament.json`, report table |
| Budget enforcement | `--budget N` tokens for the whole run (generator + judge share one meter); the loop stops when the remaining budget can't pay for another eval run, or when an iteration doesn't improve the dev score |
| Human checkpoint | `--checkpoint`: approve / edit the requirements JSON / abort before generation |
| Factory vs human baseline | `baselines/hr_policy_human.json` + `forgeai compare` → per-metric and per-case wins/losses |
| Regression mode | `forgeai regress`: regenerate from saved requirements over changed docs, re-run the old eval set, label each case `broke / fixed / still_pass / still_fail / stale_case` (expected facts no longer in the docs) |
| UI and hosting | Streamlit app: interview → build with live log → inspect artifacts → chat with any run |

## Quick start

```bash
git clone https://github.com/YOUR_USERNAME/forgeai.git && cd forgeai
python -m venv .venv && .venv\Scripts\activate      # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env                               # (macOS/Linux: cp) then pick a backend
```

**Backends** (set in `.env`):

| Backend | When | Settings |
|---|---|---|
| Ollama local | offline, any laptop (slow on CPU) | `FORGE_BACKEND=ollama`, `FORGE_MODEL=qwen2.5:3b` (`ollama pull qwen2.5:3b`) |
| **Ollama on Kaggle GPU** | demo runs, review day | open `kaggle_run.ipynb` on Kaggle (GPU T4 x2, Internet on) |
| OpenAI-compatible | Groq free tier / LM Studio / vLLM | `FORGE_BACKEND=openai`, `FORGE_BASE_URL=...`, `FORGE_MODEL=...`, `FORGE_API_KEY=...` |
| Stub | smoke test, no model | `FORGE_BACKEND=stub` (deterministic fallbacks only - not a real agent) |

```bash
# build an agent (unattended; simulated requester answers the clarifying questions)
python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out runs/hr_policy --answers demos/hr_policy/requester_answers.json

# same, but answer the questions yourself and approve the requirements
python -m forgeai build --brief my_brief.txt --docs my_docs/ --out runs/mine --interactive --checkpoint

# talk to the produced agent
python -m forgeai chat runs/hr_policy -v
python -m forgeai ask runs/ship_spares "What would 4 units of ME-0111 cost?"

# stretch commands
python -m forgeai regress --run runs/hr_policy --docs demos/hr_policy/docs_v2 --out runs/hr_policy_regression
python -m forgeai compare --a runs/hr_policy/agent_definition.json --b baselines/hr_policy_human.json --docs demos/hr_policy/docs --evals runs/hr_policy/eval_set.json --out runs/hr_policy_factory_vs_human.md

# web UI
streamlit run app.py

# tests (include a scripted *misbehaving* LLM that invents quotes, lies as a judge, leaks answers, calls unattached tools)
python -m pytest -q
```

Useful `build` flags: `--styles strict,friendly` (tournament candidates), `--max-iters 3`, `--budget 1500000`, `--n-evals 30`, `--strict` (abort on unsupported topics).

## Hosting the UI (Streamlit Community Cloud / Hugging Face Spaces)

1. Push the repo (with the committed `runs/`) to GitHub.
2. Streamlit Community Cloud → *New app* → pick the repo, main file `app.py`.
3. A hosted app can't reach your local Ollama, so set **Secrets** for an OpenAI-compatible endpoint:
   ```toml
   FORGE_BACKEND = "openai"
   FORGE_BASE_URL = "https://api.groq.com/openai/v1"
   FORGE_MODEL = "llama-3.1-8b-instant"
   FORGE_API_KEY = "..."
   ```
   The *Inspect a run* tab works without any model (it reads the committed artifacts). *Chat* and *Build* need the endpoint.
   Free-tier rate limits make a full build slow there, so build on Kaggle and use the hosted app to inspect and chat.

## Run folder (what gets committed for each demo)

| File | Content |
|---|---|
| `brief.txt` | the input brief |
| `requirements.json` / `.md` | requirements document incl. interview, assumptions, groundability verdicts, flagged gaps |
| `definitions/candidate_*.json` | tournament candidates |
| `definitions/iteration_N.json` | the definition after each iteration (kept or reverted) |
| `agent_definition.json` | **the shipped agent** |
| `eval_set.json` / `.md` | generated eval set (type, split, key facts, sources, generating prompt id) |
| `tournament.json` | prompt tournament results |
| `judge_calibration.json` | judge reliability probes |
| `scorecards.json`, `scorecard.md` | per-iteration scorecard (overall/dev/holdout, by type, by failure category, tokens) |
| `changelog.json`, `iteration_log.md` | every change: what, why, which failures, score before/after, kept/reverted |
| `final_results.jsonl` | per-case answer, citations, retrieved passages, tool calls, verdict, failure category |
| `report.md` | the honest report |
| `usage.json`, `events.jsonl` | tokens/latency by stage, fallbacks, full event log |

## Demo runs

Real runs on a Kaggle T4: generator `qwen2.5:7b`, judge `llama3.1:8b` (Ollama). Full artifacts in `runs/`. Regression run on the changed leave policy: 1 broke, 2 stale cases detected.

| Demo | Documents | What it tests | Result |
|---|---|---|---|
| `hr_policy` | 3 policy PDFs (leave, travel & expense, conduct) | Brief also asks for **payroll tax (TDS)** and **health insurance**, which no document covers → the guard must flag them and the agent must refuse. No tools should be attached | **83% overall (20/24), 71% holdout**; TDS + Health Insurance flagged and refused; no tools attached; judge calibration 18/18; factory 83% vs hand-written 71% |
| `ship_spares` | catalogue CSV (34 parts) + 2 supplier terms PDFs + internal procurement guidelines PDF | Needs `csv_lookup` + `calculator` but **not** `weather`/`current_date`; numbers differ across suppliers; tool cases are computed from the CSV | **79% overall (19/24), 62% holdout**; only `csv_lookup` + `calculator` attached; iteration 2 auto-reverted by the regression guard; 'Approval Rules' false flag explained below |

All demo documents are synthetic (fictional companies). The synthesis prompts are in `data_synthesis/synthesis_prompts.md`.
Regenerate them with `python data_synthesis/render_pdfs.py`. `docs_v2` is a changed edition of the leave policy, used by regression mode.

## Design notes: building checks that catch the pipeline lying

* **Every LLM call has a deterministic fallback and a validator** (`LLMClient.chat_json`): JSON mode → tolerant repair → one re-ask showing the model its broken output → fallback. Fallback counts go into the report, so you can see how often the small model failed.
* **Quotes are verified, not trusted**: groundability evidence, judge spans, eval key facts.
* **Numbers are the hallucination tripwire**: any figure in an answer that's absent from the cited passages and tool results marks the answer as ungrounded.
* **Holdout split**: the optimizer only sees dev failures. If dev climbs while holdout doesn't, the report says the fixes are overfitting.
* **No teaching to the test**: critic rules containing figures, or overlapping any eval fact or question (dev *or* holdout), are rejected and logged.
* **Regression guard**: a patch batch that lowers the dev score is reverted; the next iteration tries only the dominant failure category.
* **Retrieval is BM25 on purpose**: deterministic, explainable, no model download; unseen query words count fully against coverage, so "payroll tax" in an HR corpus scores low and triggers refusal. Hybrid embeddings are the listed next step.

## Bugs the real runs caught (and the tests that now pin them)

The first Kaggle runs on `qwen2.5:7b` exposed groundability mistakes that the stub and the scripted fake LLM had not:

| Run | Symptom | Root cause | Fix |
|---|---|---|---|
| v1 | "Health Insurance" rated *partial* | the model quoted a real sentence about **travel** insurance; quote verification only checked that the quote exists | a topic whose distinctive key term never occurs in the corpus is unsupported, whatever the model quotes |
| v1 | "Part Details" falsely flagged on the spares catalogue | the guard only saw CSV rows, never the table's columns | a schema passage per table (columns + example row) joins the guard's evidence |
| v3 | "Approval Rules" falsely flagged | the generic-word list ("rules", "requirements") was compared before stemming | the generic list is stemmed like topic tokens |

Each one is a regression test in `tests/test_units.py::test_groundability_key_terms_and_table_schema`.

## Limitations (also stated in each report)

* Eval questions come from the same documents, generated by a model from the same family, so they're easier than real traffic.
* BM25 + synonym expansion can't close every vocabulary gap ("WFH" vs "work from home" is learned only if a case fails on it).
* With ~24 cases the confidence intervals are wide; a one-case change moves the holdout score by 10-15 points.
* Scanned PDFs (no text layer) are flagged but not OCR'd.

## Repository layout

```
forgeai/            the factory (one module per stage) + prompts/ (all generation prompts, versioned)
app.py              Streamlit UI
kaggle_run.ipynb    GPU run: Ollama + open models → both demos + stretch runs → zip of artifacts
demos/              briefs, simulated requester answers, document folders (docs_v2 = changed docs)
data_synthesis/     synthesis prompts, Markdown sources, PDF/CSV generators
baselines/          hand-written human baseline agent
runs/               committed artifacts of the demo runs
tests/              unit tests + scripted misbehaving-LLM integration tests
```
