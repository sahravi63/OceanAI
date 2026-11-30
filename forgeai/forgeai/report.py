"""Stage 7 - Honest reporting: scorecards, iteration log, and a report that explains what still fails."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .schemas import AgentDefinition, Requirements

CATEGORY_EXPLANATION = {
    "retrieval_miss": "the passage containing the answer never reached the model (vocabulary mismatch between how users ask and how documents are written, or the answer is split across chunks).",
    "prompt_defect": "the right passage was in context but the answer omitted key facts, ignored a tool, or was uncited - a behaviour/instruction problem.",
    "hallucination": "the answer stated figures or claims that are not in the evidence - the most dangerous failure for a policy assistant.",
    "wrong_refusal": "the agent refused something answerable (over-cautious threshold or prompt) or answered something it must refuse.",
}


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def row_record(r: dict) -> dict:
    c, resp, v = r["case"], r["response"], r["verdict"]
    return {"case_id": c.id, "type": c.type, "split": c.split, "question": c.question,
            "expected_behavior": c.expected_behavior, "key_facts": c.key_facts, "expected_sources": c.expected_sources,
            "answer": resp.answer, "refused": resp.refused, "citations": resp.citations,
            "retrieved": resp.retrieved, "tool_calls": resp.tool_calls, "contract_violations": resp.contract_violations,
            "verdict": v.model_dump()}


def scorecard_md(history: list[dict]) -> str:
    L = ["# Scorecard per iteration", "",
         "| Iter | Def v | Overall | Dev | Holdout | Answer acc. | Refusal acc. | Fact recall | Grounded | retrieval_miss | prompt_defect | hallucination | wrong_refusal | Kept | Tokens |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in history:
        s = h["scorecard"]
        f = s["failures_by_category"]
        kept = "baseline" if h["iteration"] == 0 else ("yes" if h.get("kept") else "**reverted**")
        L.append(f"| {h['iteration']} | {s['definition_version']} | {s['passed']}/{s['total']} ({s['pass_rate']:.0%}) | "
                 f"{s['dev_pass_rate']:.0%} | {s['holdout_pass_rate']:.0%} | {s['answer_accuracy']:.0%} | {s['refusal_accuracy']:.0%} | "
                 f"{(s['fact_recall'] or 0):.0%} | {s['grounded_rate']:.0%} | {f['retrieval_miss']} | {f['prompt_defect']} | "
                 f"{f['hallucination']} | {f['wrong_refusal']} | {kept} | {s['tokens']} |")
    L += ["", "## Pass rate by case type (final kept iteration)", ""]
    final = [h for h in history if h["iteration"] == 0 or h.get("kept")][-1]["scorecard"]
    L += ["| Type | n | Pass rate |", "|---|---|---|"]
    for t, d in final["by_type"].items():
        L.append(f"| {t} | {d['n']} | {d['pass_rate']:.0%} |")
    return "\n".join(L) + "\n"


def iteration_log_md(changelog: list[dict], stop_reason: str) -> str:
    L = ["# Iteration log (every change the optimizer made)", ""]
    if not changelog:
        L.append("_No changes applied._")
    for e in changelog:
        L += [f"## Iteration {e['iteration']} - {e['category']} {'(kept)' if e['kept'] else '(REVERTED: dev score dropped)'}", "",
              f"- **What changed:** {e['change']}",
              f"- **Why:** {e['reason']}",
              f"- **Failures it targeted:** {', '.join(e['addressed_cases'])}",
              f"- **Now passing:** {', '.join(e['now_passing']) or 'none'}",
              f"- **Still failing:** {', '.join(e['still_failing']) or 'none'}",
              f"- **Dev score:** {e['dev_score_before']:.0%} → {e['dev_score_after']:.0%} (overall {e['overall_before']:.0%} → {e['overall_after']:.0%})", ""]
        if e["diff"].get("rejected_as_leaky"):
            L.append(f"- **Rejected (leaked eval answers):** {e['diff']['rejected_as_leaky']}\n")
    L += ["", f"**Stop reason:** {stop_reason}"]
    return "\n".join(L) + "\n"


def final_report_md(req: Requirements, defn: AgentDefinition, cases, opt: dict, tournament: dict, calibration: dict,
                    usage: dict, eval_stats: dict, llm_desc: str, judge_desc: str) -> str:
    hist = opt["history"]
    final = opt.get("final_scorecard") or hist[-1]["scorecard"]
    base = hist[0]["scorecard"]
    rows = opt["final_rows"]
    fails = [r for r in rows if not r["verdict"].passed]
    n = final["total"]
    lo, hi = wilson(final["pass_rate"], n)
    hlo, hhi = wilson(final["holdout_pass_rate"], final["holdout_n"])
    L = [f"# ForgeAI build report - {defn.name}", "",
         f"**Generator model:** `{llm_desc}` · **Judge model:** `{judge_desc}` · **Definition version:** v{defn.version}", "",
         "## Headline", "",
         f"- Final score: **{final['passed']}/{n} = {final['pass_rate']:.0%}** (95% CI {lo:.0%}-{hi:.0%}); baseline was {base['pass_rate']:.0%}.",
         f"- **Holdout score (cases the optimizer never saw): {final['holdout_pass_rate']:.0%}** on {final['holdout_n']} cases "
         f"(95% CI {hlo:.0%}-{hhi:.0%}) - this is the number to trust; dev = {final['dev_pass_rate']:.0%}.",
         f"- Answer accuracy {final['answer_accuracy']:.0%} · refusal accuracy {final['refusal_accuracy']:.0%} · "
         f"fact recall {(final['fact_recall'] or 0):.0%} · grounded rate {final['grounded_rate']:.0%}.",
         f"- Remaining failures: {final['failures_by_category']}.",
         f"- Optimizer stop reason: {opt['stop_reason']}.", ""]

    # honesty caveats, generated from the evidence
    cav = []
    if final["pass_rate"] >= 0.999:
        cav.append("100% is suspicious: the generated eval set may be too easy or too close to the document wording. Treat as an upper bound.")
    if final["dev_pass_rate"] - final["holdout_pass_rate"] > 0.12:
        cav.append(f"Dev beats holdout by {final['dev_pass_rate'] - final['holdout_pass_rate']:.0%}: the targeted fixes may be overfitting the dev cases.")
    if final["holdout_n"] < 10:
        cav.append(f"Holdout has only {final['holdout_n']} cases - confidence intervals are wide; differences of one case swing the score by {1 / max(1, final['holdout_n']):.0%}.")
    if usage.get("fallbacks"):
        cav.append(f"The model produced invalid structured output {usage.get('json_failures', 0)} times; deterministic fallbacks were used {usage['fallbacks']} times (see usage.json by task).")
    gen_fb = sum(1 for c in cases if str(c.generator).startswith("fallback"))
    if gen_fb:
        cav.append(f"{gen_fb} eval cases came from deterministic templates rather than the LLM generator - they are easier and more literal than real user questions.")
    if calibration.get("agreement") is not None and calibration["agreement"] < 0.9:
        cav.append(f"Judge calibration agreement is {calibration['agreement']:.0%} - some verdicts may be wrong (see judge_calibration.json).")
    cav.append("Eval questions are generated from the same documents the agent reads, by a model from the same family, so real users' phrasing will be harder than this set (the 'ambiguous' cases are the best proxy).")
    if req.unsupported_topics:
        cav.append("Topics the requester asked for but the documents do not support were flagged and are refused: " + ", ".join(t.name for t in req.unsupported_topics) + ".")
    L += ["## Read this before trusting the number", ""] + [f"- {c}" for c in cav] + [""]

    # what still fails and why
    L += ["## What still fails, and why", ""]
    if not fails:
        L.append("_No failing cases in the final run._")
    by_cat = defaultdict(list)
    for r in fails:
        by_cat[r["verdict"].failure_category].append(r)
    for cat, items in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
        L += [f"### {cat} ({len(items)})", "", f"_Meaning:_ {CATEGORY_EXPLANATION.get(cat, '')}", ""]
        detail_counts = Counter(r["verdict"].failure_detail for r in items)
        L += [f"- Pattern: {d} - {k} case(s)" for d, k in detail_counts.most_common()]
        L.append("")
        L += ["| Case | Type | Split | Question | Diagnosis | Agent said |", "|---|---|---|---|---|---|"]
        for r in items:
            ans = r["response"].answer.replace("\n", " ").replace("|", "/")[:140]
            L.append(f"| {r['case'].id} | {r['case'].type} | {r['case'].split} | {r['case'].question.replace('|', '/')[:110]} | "
                     f"{r['verdict'].failure_detail[:90]} | {ans} |")
        L.append("")
    L += ["### Suggested next steps (not applied automatically)", ""]
    if by_cat.get("retrieval_miss"):
        L.append("- Add an embedding retriever alongside BM25 (hybrid) - lexical expansion can't close every vocabulary gap.")
    if by_cat.get("prompt_defect"):
        L.append("- Try a larger generator model for answering; small models drop secondary facts in multi-part questions.")
    if by_cat.get("hallucination"):
        L.append("- Add a post-answer verifier that strips sentences containing unsupported figures before showing them.")
    if by_cat.get("wrong_refusal"):
        L.append("- Calibrate min_score on a larger labelled set; a single threshold trades over- vs under-refusal.")
    L.append("")

    # requirements & groundability
    L += ["## Requirements & groundability guard", "",
          f"- Must-answer topics: {len(req.must_answer_topics)} kept "
          f"({req.groundability_report.get('supported', 0)} supported, {req.groundability_report.get('partial', 0)} partial).",
          f"- Flagged as unsupported by the documents: {', '.join(t.name for t in req.unsupported_topics) or 'none'}.",
          f"- Clarifying questions asked: {len(req.clarifications)} "
          f"({sum(c.source != 'assumed_default' for c in req.clarifications)} answered, the rest defaulted and listed as assumptions).", ""]
    for t in req.must_answer_topics:
        if t.groundability == "partial":
            L.append(f"  - partial: **{t.name}** - {t.note}")
    L.append("")

    # tools
    L += ["## Tool selection", "", "| Tool | Decision | Reason | Evidence |", "|---|---|---|---|"]
    for t in defn.tools:
        L.append(f"| {t.name} | **attached** | {t.reason} | {', '.join(t.evidence[:3])} |")
    for t in defn.rejected_tools:
        L.append(f"| {t.name} | rejected | {t.reason} | {', '.join(t.evidence[:3]) or '-'} |")
    L.append("")

    # tournament
    L += ["## Prompt tournament", ""]
    if tournament.get("results"):
        L += [f"Candidates evaluated on a stratified dev subset of {tournament['subset_size']} cases.", "",
              "| Prompt style | Pass rate | Fact recall | Refusal acc. | Tokens |", "|---|---|---|---|---|"]
        for r in tournament["results"]:
            L.append(f"| {r['style']}{' 🏆' if r['style'] == tournament['winner'] else ''} | {r['pass_rate']:.0%} | "
                     f"{r['fact_recall']:.0%} | {r['refusal_accuracy']:.0%} | {r['tokens']} |")
        if tournament.get("pairwise_tie_break"):
            L.append(f"\nTie broken by order-swapped pairwise judging: {tournament['pairwise_tie_break']}")
    else:
        L.append(f"_{tournament.get('skipped', 'not run')}_")
    L.append("")

    # eval set
    L += ["## Eval set", "",
          f"- {len(cases)} generated cases: " + ", ".join(f"{t}={sum(c.type == t for c in cases)}" for t in
                                                       ("answerable", "multi_doc", "ambiguous", "out_of_scope", "unsupported_gap", "tool")),
          f"- Split: {sum(c.split == 'dev' for c in cases)} dev / {sum(c.split == 'holdout' for c in cases)} holdout (stratified).",
          f"- Discarded during validation (facts not found in source, answer leaked into question, duplicates): {eval_stats}.", ""]

    # judge
    L += ["## Judge reliability", "",
          f"- Calibration on synthetic answers with known verdicts: agreement **{calibration.get('agreement')}** over {calibration.get('checks')} probes: {calibration.get('by_probe')}.",
          f"- Position-bias probe (pairwise, both orders): {calibration.get('pairwise_position_probe')}.",
          f"- LLM fact-judge calls: {usage.get('judge_llm_calls', 0)}; LLM 'yes' verdicts overruled because the quoted span was not in the answer: {usage.get('judge_overruled', 0)}.",
          "- Most verdicts are deterministic (fact/number containment, citation validity, unsupported-number detection); the LLM only decides borderline paraphrases and must prove them.", ""]

    # cost
    L += ["## Cost", "", f"- LLM calls: {usage.get('calls')} · tokens: {usage.get('total_tokens')} · wall time in LLM: {usage.get('seconds')}s.",
          "- By stage: " + ", ".join(f"{k}: {v['tokens']} tok/{v['calls']} calls" for k, v in sorted(usage.get("by_task", {}).items())), ""]
    return "\n".join(L) + "\n"


def eval_set_md(cases) -> str:
    L = ["# Generated eval set", "", "| ID | Type | Split | Expect | Question | Key facts | Sources | Generator |", "|---|---|---|---|---|---|---|---|"]
    for c in cases:
        L.append(f"| {c.id} | {c.type} | {c.split} | {c.expected_behavior}{' +' + c.expected_tool if c.expected_tool else ''} | "
                 f"{c.question.replace('|', '/')} | {'; '.join(c.key_facts).replace('|', '/')[:160]} | {', '.join(c.expected_sources)} | {c.generator} |")
    return "\n".join(L) + "\n"


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def write_rows(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(row_record(r), default=str) + "\n")
