"""Stage 6b - Eval harness, prompt tournament and the critic-optimizer loop."""
from __future__ import annotations

import time
from collections import Counter, defaultdict

from . import console
from .agent_runtime import Agent
from .critic import CATEGORIES, Critic, classify
from .documents import Document
from .judge import Judge
from .llm import BudgetExceeded, LLMClient
from .schemas import AgentDefinition, EvalCase


def run_evals(defn: AgentDefinition, docs: list[Document], cases: list[EvalCase], llm: LLMClient, judge: Judge,
              label: str = "") -> dict:
    agent = Agent(defn, docs, llm)
    t0, tok0 = time.time(), llm.usage.total_tokens
    rows = []
    for case in cases:
        resp = agent.answer(case.question)
        v = judge.grade(case, resp, agent)
        if not v.passed:
            v.failure_category, v.failure_detail = classify(case, v, resp, agent)
        rows.append({"case": case, "response": resp, "verdict": v})
    sc = scorecard(rows)
    sc.update({"label": label, "seconds": round(time.time() - t0, 1), "tokens": llm.usage.total_tokens - tok0,
               "definition_version": defn.version})
    console.info("eval", f"{label}: pass {sc['passed']}/{sc['total']} ({sc['pass_rate']:.0%}) | dev {sc['dev_pass_rate']:.0%} "
                 f"holdout {sc['holdout_pass_rate']:.0%} | failures {sc['failures_by_category']}")
    return {"rows": rows, "scorecard": sc, "agent": agent}


def _rate(rows):
    return round(sum(r["verdict"].passed for r in rows) / len(rows), 4) if rows else 0.0


def scorecard(rows: list[dict]) -> dict:
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["case"].type].append(r)
    dev = [r for r in rows if r["case"].split == "dev"]
    hold = [r for r in rows if r["case"].split == "holdout"]
    fails = Counter(r["verdict"].failure_category for r in rows if not r["verdict"].passed)
    answer_rows = [r for r in rows if r["case"].expected_behavior == "answer"]
    refuse_rows = [r for r in rows if r["case"].expected_behavior == "refuse"]
    fact_total = sum(len(r["verdict"].fact_hits) for r in answer_rows)
    fact_hit = sum(sum(r["verdict"].fact_hits) for r in answer_rows)
    return {
        "total": len(rows),
        "passed": sum(r["verdict"].passed for r in rows),
        "pass_rate": _rate(rows),
        "dev_pass_rate": _rate(dev),
        "holdout_pass_rate": _rate(hold),
        "dev_n": len(dev), "holdout_n": len(hold),
        "by_type": {t: {"n": len(v), "pass_rate": _rate(v)} for t, v in sorted(by_type.items())},
        "answer_accuracy": _rate(answer_rows),
        "refusal_accuracy": _rate(refuse_rows),
        "fact_recall": round(fact_hit / fact_total, 4) if fact_total else None,
        "grounded_rate": round(sum(bool(r["verdict"].grounded) for r in answer_rows if not r["response"].refused) /
                               max(1, sum(not r["response"].refused for r in answer_rows)), 4),
        "failures_by_category": {k: fails.get(k, 0) for k in CATEGORIES},
        "contract_violations": sum(len(r["response"].contract_violations) for r in rows),
        "fallback_answers": sum(r["response"].used_fallback for r in rows),
    }


def stratified_subset(cases: list[EvalCase], n: int = 12) -> list[EvalCase]:
    dev = [c for c in cases if c.split == "dev"]
    by_type = defaultdict(list)
    for c in dev:
        by_type[c.type].append(c)
    out = []
    while len(out) < min(n, len(dev)):
        for t in list(by_type):
            if by_type[t] and len(out) < n:
                out.append(by_type[t].pop(0))
    return out


def tournament(candidates: list[AgentDefinition], docs, cases, llm, judge) -> tuple[AgentDefinition, dict]:
    if len(candidates) == 1:
        return candidates[0], {"skipped": "single candidate"}
    subset = stratified_subset(cases, 12)
    results = []
    for cand in candidates:
        style = cand.provenance.get("prompt_style")
        res = run_evals(cand, docs, subset, llm, judge, label=f"tournament[{style}]")
        sc = res["scorecard"]
        results.append({"style": style, "pass_rate": sc["pass_rate"], "fact_recall": sc["fact_recall"] or 0.0,
                        "refusal_accuracy": sc["refusal_accuracy"], "tokens": sc["tokens"], "_res": res, "_cand": cand})
    results.sort(key=lambda r: (r["pass_rate"], r["fact_recall"], -r["tokens"]), reverse=True)
    tie_break = None
    if len(results) > 1 and results[0]["pass_rate"] == results[1]["pass_rate"] and results[0]["fact_recall"] == results[1]["fact_recall"]:
        # tie: position-bias-safe pairwise judgement on answers to shared answerable cases
        a, b = results[0], results[1]
        votes = Counter()
        for ra, rb in zip(a["_res"]["rows"], b["_res"]["rows"]):
            if ra["case"].expected_behavior != "answer":
                continue
            w = judge.pairwise(ra["case"].question, ra["case"].key_facts, ra["response"].answer, rb["response"].answer)
            votes[w] += 1
        tie_break = dict(votes)
        if votes["b"] > votes["a"]:
            results[0], results[1] = results[1], results[0]
    winner = results[0]["_cand"]
    table = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    console.info("tournament", f"winner: {winner.provenance.get('prompt_style')} | " +
                 ", ".join(f"{r['style']}={r['pass_rate']:.0%}" for r in table))
    return winner, {"subset_size": len(subset), "subset_ids": [c.id for c in subset], "results": table,
                    "winner": winner.provenance.get("prompt_style"), "pairwise_tie_break": tie_break}


def optimize(defn: AgentDefinition, docs, cases, llm: LLMClient, judge: Judge, critic: Critic,
             max_iters: int = 3, min_gain: float = 0.0) -> dict:
    """Run evals -> classify -> targeted patch -> re-run. <= max_iters improvement rounds.
    Regression guard: a patch batch that lowers the dev score is reverted.
    Budget: stops early when the remaining token budget cannot pay for another eval run."""
    history, changelog = [], []
    stop_reason = "max iterations reached"
    current = defn.model_copy(deep=True)
    try:
        res = run_evals(current, docs, cases, llm, judge, label="iteration 0 (baseline)")
    except BudgetExceeded as e:
        return {"final": current, "history": [], "changelog": [], "stop_reason": f"budget: {e}", "final_rows": []}
    history.append({"iteration": 0, "scorecard": res["scorecard"], "definition": current.model_dump()})
    best_res = res
    conservative = None
    for it in range(1, max_iters + 1):
        sc = best_res["scorecard"]
        dev_fail = [(r["case"], r["verdict"], r["response"]) for r in best_res["rows"]
                    if not r["verdict"].passed and r["case"].split == "dev"]
        if not dev_fail:
            stop_reason = "all dev cases pass"
            break
        remaining = llm.remaining_budget()
        if remaining is not None and remaining < sc["tokens"] * 1.1:
            stop_reason = f"budget: {remaining} tokens left < cost of one eval run (~{sc['tokens']})"
            break
        patches = critic.propose(current, dev_fail, best_res["agent"], only=conservative)
        if not patches:
            stop_reason = "critic found no applicable targeted fix"
            break
        candidate = current.model_copy(deep=True)
        for p in patches:
            p.apply(candidate)
        candidate.version = current.version + 1
        try:
            new_res = run_evals(candidate, docs, cases, llm, judge, label=f"iteration {it}")
        except BudgetExceeded as e:
            stop_reason = f"budget exhausted during iteration {it}: {e}"
            break
        nsc = new_res["scorecard"]
        before_ids = {r["case"].id for r in best_res["rows"] if not r["verdict"].passed}
        after_ids = {r["case"].id for r in new_res["rows"] if not r["verdict"].passed}
        kept = nsc["dev_pass_rate"] >= sc["dev_pass_rate"]
        for p in patches:
            changelog.append({
                "iteration": it, "category": p.category, "change": p.change, "reason": p.reason,
                "addressed_cases": p.addressed_cases,
                "now_passing": sorted(set(p.addressed_cases) - after_ids),
                "still_failing": sorted(set(p.addressed_cases) & after_ids),
                "dev_score_before": sc["dev_pass_rate"], "dev_score_after": nsc["dev_pass_rate"],
                "overall_before": sc["pass_rate"], "overall_after": nsc["pass_rate"],
                "kept": kept, "diff": p.diff,
            })
        newly_broken = sorted(after_ids - before_ids)
        history.append({"iteration": it, "scorecard": nsc, "patches": [p.change for p in patches], "kept": kept,
                        "newly_broken": newly_broken, "definition": candidate.model_dump()})
        if kept:
            gain = nsc["dev_pass_rate"] - sc["dev_pass_rate"]
            current, best_res, conservative = candidate, new_res, None
            console.info("optimizer", f"iteration {it}: kept ({gain:+.0%} dev); newly broken: {newly_broken or 'none'}")
            if gain <= min_gain and it < max_iters:
                stop_reason = (f"early stop: iteration {it} did not improve the dev score "
                               f"({nsc['tokens']} tokens spent for {gain:+.0%}) - not paying for itself")
                break
        else:
            conservative = max(CATEGORIES, key=lambda k: sc["failures_by_category"].get(k, 0))
            console.info("optimizer", f"iteration {it}: REVERTED (dev {sc['dev_pass_rate']:.0%} -> {nsc['dev_pass_rate']:.0%}); "
                         f"next round only tries '{conservative}'")
    return {"final": current, "history": history, "changelog": changelog, "stop_reason": stop_reason,
            "final_rows": best_res["rows"], "final_scorecard": best_res["scorecard"]}
