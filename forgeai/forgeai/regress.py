"""Stretch - Regression mode and factory-vs-human comparison.

Regression: documents change -> regenerate the agent from the saved requirements (no interview),
re-run the OLD eval set, and report what broke. Each old case is first checked for staleness:
if its expected facts no longer exist anywhere in the new documents, a failure there means
"the documents changed", not "the agent broke".
"""
from __future__ import annotations

import json
from pathlib import Path

from . import console
from .documents import load_folder
from .evalgen import load_cases
from .generator import generate_definition
from .groundability import run_guard, schema_chunks
from .judge import Judge
from .llm import LLMClient
from .optimizer import run_evals
from .report import write_json, write_rows
from .retrieval import BM25Index, chunk_documents
from .schemas import AgentDefinition, Requirements, Topic
from .textutil import fact_in_text


def _passed_map(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[r["case_id"]] = r["verdict"]["passed"]
    return out


def regress(old_run: str | Path, new_docs: str | Path, out_dir: str | Path, llm: LLMClient | None = None,
            judge_llm: LLMClient | None = None) -> dict:
    old = Path(old_run)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    llm = llm or LLMClient.from_env("main")
    judge_llm = judge_llm or LLMClient.from_env("judge")
    req = Requirements.model_validate_json((old / "requirements.json").read_text(encoding="utf-8"))
    old_def = AgentDefinition.model_validate_json((old / "agent_definition.json").read_text(encoding="utf-8"))
    cases = load_cases(old / "eval_set.json")
    old_pass = _passed_map(old / "final_results.jsonl")
    docs = load_folder(new_docs)

    # re-check groundability of ALL previously requested topics against the new documents
    req.must_answer_topics = [Topic(name=t.name, description=t.description) for t in req.must_answer_topics + req.unsupported_topics]
    req = run_guard(llm, BM25Index(chunk_documents(docs, 800, 100) + schema_chunks(docs)), req)

    style = old_def.provenance.get("prompt_style", "strict")
    new_def = generate_definition(llm, req, docs, [style])[0][0]
    # carry forward what the optimizer learned (it is part of the agent, not of the documents)
    new_def.learned_rules = list(old_def.learned_rules)
    new_def.retrieval.synonyms = dict(old_def.retrieval.synonyms)
    new_def.retrieval.top_k = old_def.retrieval.top_k
    new_def.retrieval.min_score = old_def.retrieval.min_score
    new_def.out_of_scope_topics = list(dict.fromkeys(new_def.out_of_scope_topics + old_def.out_of_scope_topics))
    new_def.version = old_def.version + 1
    new_def.provenance.update({"regenerated_from": str(old), "docs_dir": str(new_docs)})

    # staleness is checked passage by passage: a figure must still appear next to its own words
    passages = [c.text for c in chunk_documents(docs, 600, 150)]

    def still_there(fact: str) -> bool:
        return any(fact_in_text(fact, p, 0.8)[0] for p in passages)

    stale = {c.id for c in cases if c.expected_behavior == "answer" and c.key_facts and "{{TODAY}}" not in c.key_facts
             and not all(still_there(f) for f in c.key_facts)}
    res = run_evals(new_def, docs, cases, llm, Judge(judge_llm), label="regression")
    rows = []
    for r in res["rows"]:
        cid = r["case"].id
        was, now = old_pass.get(cid), r["verdict"].passed
        status = ("stale_case" if cid in stale and not now else
                  "broke" if was and not now else "fixed" if was is False and now else
                  "still_pass" if now else "still_fail")
        rows.append({"case_id": cid, "type": r["case"].type, "question": r["case"].question, "was_passing": was,
                     "now_passing": now, "status": status, "failure": r["verdict"].failure_detail})
    summary = {s: sum(x["status"] == s for x in rows) for s in ("broke", "fixed", "still_pass", "still_fail", "stale_case")}
    old_flag = {t.name for t in Requirements.model_validate_json((old / "requirements.json").read_text(encoding="utf-8")).unsupported_topics}
    new_flag = {t.name for t in req.unsupported_topics}
    write_json(out / "agent_definition.json", new_def.model_dump())
    write_json(out / "regression.json", {"summary": summary, "cases": rows, "scorecard": res["scorecard"],
                                         "newly_unsupported_topics": sorted(new_flag - old_flag),
                                         "newly_supported_topics": sorted(old_flag - new_flag)})
    write_rows(out / "regression_results.jsonl", res["rows"])
    L = ["# Regression report", "", f"Old run: `{old}` · New documents: `{new_docs}`", "",
         f"**Summary:** {summary}", f"- Score now: {res['scorecard']['pass_rate']:.0%} (old run final: "
         f"{sum(1 for v in old_pass.values() if v)}/{len(old_pass)})",
         f"- Topics newly NOT supported by the documents: {sorted(new_flag - old_flag) or 'none'}",
         f"- Topics newly supported: {sorted(old_flag - new_flag) or 'none'}", "",
         "`stale_case` = the expected facts no longer appear in the new documents, so the case itself is out of date "
         "(regenerate evals) rather than the agent being broken.", "",
         "| Case | Type | Status | Question | Failure |", "|---|---|---|---|---|"]
    for x in sorted(rows, key=lambda x: ["broke", "stale_case", "still_fail", "fixed", "still_pass"].index(x["status"])):
        L.append(f"| {x['case_id']} | {x['type']} | **{x['status']}** | {x['question'][:90]} | {x['failure'][:80]} |")
    (out / "regression_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    console.info("regress", f"{summary} -> {out}/regression_report.md")
    return {"summary": summary, "out": str(out)}


def compare(definition_a: str, definition_b: str, docs_dir: str, eval_set: str, out_path: str,
            label_a: str = "factory", label_b: str = "human", llm: LLMClient | None = None, judge_llm: LLMClient | None = None) -> dict:
    """Factory vs human baseline on the same eval set."""
    llm = llm or LLMClient.from_env("main")
    judge = Judge(judge_llm or LLMClient.from_env("judge"))
    docs = load_folder(docs_dir)
    cases = load_cases(eval_set)
    res = {}
    for label, path in ((label_a, definition_a), (label_b, definition_b)):
        d = AgentDefinition.model_validate_json(Path(path).read_text(encoding="utf-8"))
        res[label] = run_evals(d, docs, cases, llm, judge, label=label)
    a, b = res[label_a], res[label_b]
    L = [f"# {label_a} vs {label_b}", "", f"| Metric | {label_a} | {label_b} |", "|---|---|---|"]
    for k in ("pass_rate", "dev_pass_rate", "holdout_pass_rate", "answer_accuracy", "refusal_accuracy", "fact_recall", "grounded_rate"):
        L.append(f"| {k} | {(a['scorecard'][k] or 0):.0%} | {(b['scorecard'][k] or 0):.0%} |")
    for t in a["scorecard"]["by_type"]:
        L.append(f"| type: {t} | {a['scorecard']['by_type'][t]['pass_rate']:.0%} | {b['scorecard']['by_type'].get(t, {}).get('pass_rate', 0):.0%} |")
    L += ["", f"## Where {label_a} wins", ""]
    wins, losses = [], []
    for ra, rb in zip(a["rows"], b["rows"]):
        if ra["verdict"].passed and not rb["verdict"].passed:
            wins.append(f"- {ra['case'].id} ({ra['case'].type}): {ra['case'].question[:90]} - {label_b} failed: {rb['verdict'].failure_detail}")
        if rb["verdict"].passed and not ra["verdict"].passed:
            losses.append(f"- {ra['case'].id} ({ra['case'].type}): {ra['case'].question[:90]} - {label_a} failed: {ra['verdict'].failure_detail}")
    L += wins or ["_none_"]
    L += ["", f"## Where {label_b} wins", ""] + (losses or ["_none_"])
    Path(out_path).write_text("\n".join(L) + "\n", encoding="utf-8")
    return {label_a: a["scorecard"], label_b: b["scorecard"]}
