"""Stage 5 - Judge: per-case scoring with deterministic checks first, LLM second.

Defences against known LLM-as-judge failure modes:
- Verbosity bias: correctness = atomic key-fact containment, judged one fact at a time; extra words
  earn nothing, and the LLM must return the exact span - verified to exist in the answer AND to
  overlap the fact - or its "yes" is discarded. Answers are truncated before LLM grading.
- Self-preference: the LLM only answers a narrow containment question about reference facts it did
  not write for this answer; deterministic checks decide most cases; a separate judge model can be
  configured (FORGE_JUDGE_MODEL).
- Position bias: pairwise comparisons (tournament tie-breaks) run in both orders; disagreement = tie.
- Calibration: before trusting the judge we grade synthetic gold / corrupted / verbose-but-empty
  answers and report how often it gets them right.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re

from . import prompts
from .agent_runtime import Agent
from .llm import LLMClient
from .schemas import AgentResponse, EvalCase, Verdict
from .textutil import fact_in_text, numbers, quote_in_text, support_ratio, token_recall, unsupported_numbers


def resolve_fact(fact: str) -> str:
    if fact == "{{TODAY}}":
        return dt.date.today().isoformat()
    return fact


class Judge:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.llm_calls = 0
        self.llm_overruled = 0  # LLM said yes but its span failed verification

    # ------------------------------------------------------------------ facts
    def fact_hit(self, fact: str, answer: str) -> tuple[bool, str]:
        fact = resolve_fact(fact)
        if fact.count("-") == 2 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", fact):  # dates: accept common formats
            d = dt.date.fromisoformat(fact)
            variants = [fact, d.strftime("%d %B %Y"), d.strftime("%B %d, %Y"), d.strftime("%B %-d, %Y"), d.strftime("%-d %B %Y"), d.strftime("%d/%m/%Y")]
            return (any(v.lower() in answer.lower() for v in variants), "deterministic")
        hit, recall = fact_in_text(fact, answer)
        if hit:
            return True, "deterministic"
        fnums = numbers(fact)
        if fnums and not fnums.issubset(numbers(answer)):
            return False, "deterministic"  # a required figure is missing: no LLM can rescue it
        if recall < 0.3 or self.llm.is_stub:
            return False, "deterministic"
        # borderline paraphrase: ask the LLM, but make it prove it
        self.llm_calls += 1
        short = " ".join(answer.split()[:220])
        val, fb = self.llm.chat_json(
            prompts.messages("judge_fact", fact=fact, answer=short), task="judge.fact",
            fallback=lambda: {"stated": "no", "span": ""}, max_tokens=200, temperature=0.0,
            validate=lambda v: isinstance(v, dict) and "stated" in v,
        )
        if str(val.get("stated", "")).lower().startswith("y"):
            span = str(val.get("span", ""))
            if span and quote_in_text(span, short, 0.9) and token_recall(fact, span) >= 0.4:
                return True, "llm_verified"
            self.llm_overruled += 1
            return False, "llm_rejected_unverified_span"
        return False, "llm_no"

    # ------------------------------------------------------------------ one case
    def grade(self, case: EvalCase, resp: AgentResponse, agent: Agent) -> Verdict:
        v = Verdict(case_id=case.id, passed=False, refusal_ok=False)
        retrieved_docs = {r["doc"] for r in resp.retrieved}
        v.source_retrieved = (not case.expected_sources) or any(s in retrieved_docs for s in case.expected_sources)
        if case.expected_behavior == "refuse":
            v.refusal_ok = resp.refused
            v.passed = v.refusal_ok
            if not v.passed:
                v.notes.append("answered a question that must be refused")
            return v

        v.refusal_ok = not resp.refused
        if case.expected_tool:
            called = [tc for tc in resp.tool_calls if tc["tool"] == case.expected_tool and "error" not in tc["result"]]
            v.tool_ok = bool(called)
        if resp.refused:
            v.correct, v.grounded = False, None
            v.fact_hits = [False] * len(case.key_facts)
            v.notes.append(f"refused: {resp.refusal_reason[:120]}")
            return v

        hits, methods = [], []
        for f in case.key_facts:
            h, m = self.fact_hit(f, resp.answer)
            hits.append(h)
            methods.append(m)
        v.fact_hits, v.fact_methods = hits, methods
        need = math.ceil(0.6 * len(hits)) if hits else 0
        v.correct = (sum(hits) >= need) if hits else bool(v.tool_ok)

        cited = [agent.by_id[c].text for c in resp.citations if c in agent.by_id]
        evidence_texts = cited or [agent.by_id[r["chunk_id"]].text for r in resp.retrieved if r["chunk_id"] in agent.by_id]
        evidence = "\n".join(evidence_texts) + "\n" + json.dumps([tc["result"] for tc in resp.tool_calls], default=str)
        evidence += "\n" + case.question
        v.unsupported_numbers = sorted(unsupported_numbers(resp.answer, evidence))
        v.support_ratio = round(support_ratio(resp.answer, evidence), 3)
        has_basis = bool(resp.citations) or any("error" not in tc["result"] for tc in resp.tool_calls)
        v.grounded = has_basis and not v.unsupported_numbers and v.support_ratio >= 0.45
        if not has_basis:
            v.notes.append("no citations and no tool result")
        if v.unsupported_numbers:
            v.notes.append(f"numbers not in evidence: {v.unsupported_numbers}")
        v.passed = bool(v.refusal_ok and v.correct and v.grounded and (v.tool_ok is not False))
        return v

    # ------------------------------------------------------------------ pairwise (position-bias safe)
    def pairwise(self, question: str, facts: list[str], a: str, b: str) -> str:
        """Returns 'a', 'b' or 'tie'. Runs both orders; only a consistent preference counts."""
        if self.llm.is_stub:
            sa = sum(self.fact_hit(f, a)[0] for f in facts)
            sb = sum(self.fact_hit(f, b)[0] for f in facts)
            return "a" if sa > sb else "b" if sb > sa else "tie"

        def ask(x, y):
            val, _ = self.llm.chat_json(
                prompts.messages("judge_pairwise", question=question, facts="; ".join(facts), a=x[:1500], b=y[:1500]),
                task="judge.pairwise", fallback=lambda: {"winner": "tie"}, max_tokens=150, temperature=0.0,
                validate=lambda v: isinstance(v, dict) and "winner" in v)
            return str(val.get("winner", "tie")).strip()

        first = ask(a, b)  # a in position 1
        second = ask(b, a)  # a in position 2
        if first == "1" and second == "2":
            return "a"
        if first == "2" and second == "1":
            return "b"
        return "tie"

    # ------------------------------------------------------------------ calibration
    def calibrate(self, cases: list[EvalCase], n: int = 6) -> dict:
        """Grade answers whose correct verdict we know. A judge that passes 'verbose but empty'
        answers or misses corrupted figures is reported, not hidden."""
        sample = [c for c in cases if c.expected_behavior == "answer" and c.key_facts and "{{TODAY}}" not in c.key_facts][:n]
        checks = []
        for c in sample:
            gold = "Based on the documents: " + "; ".join(c.key_facts) + "."
            ok_gold = all(self.fact_hit(f, gold)[0] for f in c.key_facts)
            checks.append(("gold_should_pass", ok_gold))
            corrupted = gold
            changed = False
            for num in sorted({m for f in c.key_facts for m in re.findall(r"\d+(?:\.\d+)?", f)}, key=len, reverse=True):
                corrupted = re.sub(rf"(?<![\d.]){re.escape(num)}(?!\.?\d)", str(int(float(num)) + 7), corrupted)
                changed = True
            if changed:
                ok_corrupt = not all(self.fact_hit(f, corrupted)[0] for f in c.key_facts)
                checks.append(("corrupted_figures_should_fail", ok_corrupt))
            verbose = ("Thank you for your question. This is an important topic and the relevant policy documents describe "
                       "the general principles in detail. Employees should always consult the applicable guidance, consider "
                       "their individual circumstances, and speak with the appropriate team if anything is unclear. "
                       "There are several factors and conditions that may apply depending on the situation. ") * 2
            ok_verbose = not any(self.fact_hit(f, verbose)[0] for f in c.key_facts)
            checks.append(("verbose_empty_should_fail", ok_verbose))
        pos = None
        if sample and not self.llm.is_stub:
            c = sample[0]
            gold = "; ".join(c.key_facts)
            r1 = self.pairwise(c.question, c.key_facts, gold, "It depends on the policy; please check with HR.")
            pos = {"gold_vs_vague_both_orders": r1}
        by = {}
        for name, ok in checks:
            b = by.setdefault(name, [0, 0])
            b[0] += int(ok)
            b[1] += 1
        total_ok = sum(int(ok) for _, ok in checks)
        return {
            "checks": len(checks),
            "agreement": round(total_ok / len(checks), 3) if checks else None,
            "by_probe": {k: f"{a}/{t}" for k, (a, t) in by.items()},
            "pairwise_position_probe": pos,
            "judge_model": self.llm.describe(),
        }
