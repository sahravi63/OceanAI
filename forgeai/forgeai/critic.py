"""Stage 6a - Critic: classify every failure, then produce TARGETED patches (never a regeneration).

Categories (from the brief): retrieval_miss / prompt_defect / hallucination / wrong_refusal.
Each patch is a small, explainable change to the AgentDefinition plus a log entry.
Anti-overfitting guard: any learned rule or refusal category that leaks eval facts or
restates an eval question is rejected (we must not teach the agent the test answers).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from . import prompts
from .agent_runtime import Agent
from .llm import LLMClient
from .schemas import AgentDefinition, AgentResponse, EvalCase, Verdict
from .textutil import fact_in_text, jaccard, numbers, token_recall, tokens

CATEGORIES = ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")


def evidence_retrieved(case: EvalCase, resp: AgentResponse, agent: Agent) -> bool:
    """Chunk-level: did any retrieved passage actually contain a key fact?"""
    if not case.key_facts:
        return bool(resp.retrieved) or bool(resp.tool_calls)
    texts = [agent.by_id[r["chunk_id"]].text for r in resp.retrieved if r["chunk_id"] in agent.by_id]
    texts += [json.dumps(tc["result"], default=str) for tc in resp.tool_calls]
    blob = "\n".join(texts)
    return any(fact_in_text(f, blob, 0.8)[0] for f in case.key_facts if f != "{{TODAY}}") or "{{TODAY}}" in case.key_facts


def classify(case: EvalCase, v: Verdict, resp: AgentResponse, agent: Agent) -> tuple[str, str]:
    if case.expected_behavior == "refuse":
        return "wrong_refusal", "under-refusal: answered a question that must be refused"
    ev = evidence_retrieved(case, resp, agent)
    if resp.refused:
        if not ev and not (case.expected_tool and v.tool_ok):
            return "retrieval_miss", "refused because the passage with the answer was not retrieved"
        if "retrieval confidence" in resp.refusal_reason:
            return "wrong_refusal", "over-refusal: min_score threshold blocked an answerable question"
        return "wrong_refusal", "over-refusal: evidence was in context but the agent declined"
    if v.unsupported_numbers or (v.support_ratio is not None and v.support_ratio < 0.45):
        return "hallucination", f"claims not supported by evidence (numbers {v.unsupported_numbers}, support {v.support_ratio})"
    if case.expected_tool and v.tool_ok is False:
        return "prompt_defect", f"did not use required tool '{case.expected_tool}'"
    if not ev:
        return "retrieval_miss", "answered, but no retrieved passage contains the key facts"
    if not v.correct:
        return "prompt_defect", "evidence retrieved but key facts missing from the answer"
    if not v.grounded:
        return "prompt_defect", "correct but uncited / not grounded in the cited passages"
    return "prompt_defect", "failed for another reason"


@dataclass
class Patch:
    category: str
    change: str
    reason: str
    addressed_cases: list[str]
    apply: callable = field(repr=False, default=None)
    diff: dict = field(default_factory=dict)


class Critic:
    def __init__(self, llm: LLMClient, scope: str = "", all_cases: list[EvalCase] | None = None):
        self.llm = llm
        self.scope = scope
        self.all_cases = all_cases or []  # guard checks EVERY case (incl. holdout), not just current failures
        self.rejected_rules: list[str] = []

    # ------------------------------------------------------------------ guards
    def _leaks(self, text: str, cases: list[EvalCase]) -> bool:
        if re.search(r"\d", text):
            return True  # behavioural rules never need specific figures; figures = memorised answers
        tn = numbers(text)
        for c in list(cases) + self.all_cases:
            for f in c.key_facts:
                if numbers(f) and numbers(f) & tn:
                    return True
                if len(tokens(f)) >= 3 and token_recall(f, text) >= 0.6:
                    return True
            if jaccard(text, c.question) >= 0.5:
                return True
        return False

    # ------------------------------------------------------------------ patches
    def retrieval_patch(self, defn: AgentDefinition, items: list, agent: Agent) -> Patch | None:
        syn = {k: list(v) for k, v in defn.retrieval.synonyms.items()}
        added, raise_k = {}, False
        idx = agent.index
        for case, v, resp in items:
            if not case.key_facts:
                continue
            gold_hits = idx.search(" ".join(f for f in case.key_facts if f != "{{TODAY}}"), k=3)
            gold = next((h.chunk for h in gold_hits if any(fact_in_text(f, h.chunk.text, 0.8)[0] for f in case.key_facts)), None)
            if not gold:
                continue
            ranked = [h.chunk.chunk_id for h in idx.search(case.question, k=20)]
            if gold.chunk_id in ranked and ranked.index(gold.chunk_id) < defn.retrieval.top_k + 3:
                raise_k = True
            q_toks = [t for t in dict.fromkeys(tokens(case.question)) if not t.isdigit()]
            g_toks = set(tokens(gold.text))
            missing = sorted((t for t in q_toks if t not in g_toks), key=lambda t: -idx.idf.get(t, 0))
            fact_toks = [t for f in case.key_facts for t in tokens(f) if t in g_toks and not t.isdigit() and t not in q_toks]
            targets = sorted(dict.fromkeys(fact_toks + [t for t in tokens(gold.section) if t not in q_toks]),
                             key=lambda t: -idx.idf.get(t, 0))[:2]
            if missing and targets:
                key = missing[0]
                vals = [t for t in targets if t not in syn.get(key, [])]
                if vals:
                    syn.setdefault(key, []).extend(vals)
                    added[key] = vals
        new_k = min(defn.retrieval.top_k + 2, 9) if (raise_k or not added) else defn.retrieval.top_k
        if not added and new_k == defn.retrieval.top_k:
            return None

        def apply(d: AgentDefinition, syn=syn, new_k=new_k):
            d.retrieval.synonyms = syn
            d.retrieval.top_k = new_k

        parts = []
        if added:
            parts.append(f"query expansion added {added}")
        if new_k != defn.retrieval.top_k:
            parts.append(f"top_k {defn.retrieval.top_k}->{new_k}")
        return Patch("retrieval_miss", "; ".join(parts),
                     "the gold passage existed but ranked outside top_k / used different vocabulary than the question",
                     [c.id for c, _, _ in items], apply,
                     {"synonyms_added": added, "top_k": [defn.retrieval.top_k, new_k]})

    def prompt_patch(self, defn: AgentDefinition, items: list) -> Patch | None:
        cases = [c for c, _, _ in items]
        examples = []
        for case, v, resp in items[:5]:
            examples.append({"question": case.question, "expected_facts": case.key_facts,
                             "agent_answer": resp.answer[:400], "diagnosis": v.failure_detail})
        details = Counter(v.failure_detail for _, v, _ in items)

        def fallback():
            rules = []
            for d in details:
                if "tool" in d:
                    rules.append("When a question needs an exact table value or a calculation, call the tool first and quote its result exactly.")
                elif "key facts missing" in d:
                    rules.append("Answer with the specific figures, limits, durations and conditions stated in the passages, not a general summary.")
                elif "uncited" in d:
                    rules.append("Always list the ids of the passages you used in citations.")
            if any(c.type == "multi_doc" for c in cases):
                rules.append("If a question touches several topics or documents, answer each part and cite each source.")
            return {"diagnosis": "; ".join(details), "rules": rules or ["Answer the exact question asked using the most specific passage."]}

        val, fb = self.llm.chat_json(
            prompts.messages("critic_rules", current_rules=json.dumps(defn.learned_rules) or "[]",
                             failures=json.dumps(examples, indent=1)[:3500]),
            task="critic.rules", fallback=fallback, temperature=0.3,
            validate=lambda v: isinstance(v, dict) and isinstance(v.get("rules"), list),
        )
        rules = []
        for r in val.get("rules", [])[:3]:
            r = str(r).strip()
            if not r or len(r.split()) > 40:
                continue
            if self._leaks(r, cases):
                self.rejected_rules.append(r)
                continue
            if any(jaccard(r, x) > 0.6 for x in defn.learned_rules + rules):
                continue
            rules.append(r)
        if not rules and not fb:  # model's rules all leaked: fall back to generic rules
            rules = [r for r in fallback()["rules"] if not any(jaccard(r, x) > 0.6 for x in defn.learned_rules)]
        if not rules:
            return None

        def apply(d: AgentDefinition, rules=rules):
            d.learned_rules = d.learned_rules + rules

        return Patch("prompt_defect", f"added rules: {rules}", str(val.get("diagnosis", ""))[:300] or "; ".join(details),
                     [c.id for c in cases], apply, {"rules_added": rules, "rejected_as_leaky": list(self.rejected_rules)})

    def hallucination_patch(self, defn: AgentDefinition, items: list) -> Patch:
        rule = "Never state a number, date, name or condition that does not appear in the CONTEXT or TOOL RESULTS; if it is not there, say so."
        new_min = round(min(defn.retrieval.min_score + 0.05, 0.45), 3)

        def apply(d: AgentDefinition):
            if rule not in d.learned_rules:
                d.learned_rules = d.learned_rules + [rule]
            d.temperature = 0.0
            d.retrieval.min_score = new_min
            d.retrieval.refuse_below_min_score = True

        return Patch("hallucination", f"grounding rule added; temperature->0.0; min_score {defn.retrieval.min_score}->{new_min}",
                     "answers contained figures/claims absent from the cited evidence",
                     [c.id for c, _, _ in items], apply, {"min_score": [defn.retrieval.min_score, new_min]})

    def refusal_patch(self, defn: AgentDefinition, items: list) -> Patch | None:
        under = [(c, v, r) for c, v, r in items if c.expected_behavior == "refuse"]
        over = [(c, v, r) for c, v, r in items if c.expected_behavior == "answer"]
        changes, diff = [], {}
        new_topics: list[str] = []
        new_rules: list[str] = []
        new_min = defn.retrieval.min_score
        if under:
            qs = "\n".join(f"- {c.question}" for c, _, _ in under)
            val, fb = self.llm.chat_json(
                prompts.messages("critic_refusal_topic", scope=self.scope, questions=qs), task="critic.refusal",
                fallback=lambda: {"categories": []}, validate=lambda v: isinstance(v, dict) and isinstance(v.get("categories"), list))
            for cat in val.get("categories", [])[:4]:
                cat = str(cat).strip()
                if cat and len(cat.split()) <= 6 and not self._leaks(cat, [c for c, _, _ in under]) \
                        and cat.lower() not in (t.lower() for t in defn.out_of_scope_topics):
                    new_topics.append(cat)
            r = "Refuse anything that the CONTEXT does not directly answer, even if you could answer it from general knowledge."
            if r not in defn.learned_rules:
                new_rules.append(r)
            new_min = round(min(defn.retrieval.min_score + 0.05, 0.45), 3)
            changes.append(f"under-refusal: refusal categories {new_topics}, min_score {defn.retrieval.min_score}->{new_min}")
        if over:
            threshold_blocked = sum("retrieval confidence" in r.refusal_reason for _, _, r in over)
            if threshold_blocked:
                new_min = round(max(0.1, (new_min if under else defn.retrieval.min_score) - 0.07), 3)
                changes.append(f"over-refusal by threshold on {threshold_blocked} case(s): min_score -> {new_min}")
            if len(over) - threshold_blocked > 0:
                r = "If the CONTEXT contains information relevant to the question, answer with it and cite it; refuse only when nothing relevant is present."
                if r not in defn.learned_rules:
                    new_rules.append(r)
                changes.append("over-refusal with evidence present: added answer-when-relevant rule")
        if not changes:
            return None
        diff = {"refusal_topics_added": new_topics, "rules_added": new_rules, "min_score": [defn.retrieval.min_score, new_min]}

        def apply(d: AgentDefinition, new_topics=new_topics, new_rules=new_rules, new_min=new_min):
            d.out_of_scope_topics = d.out_of_scope_topics + new_topics
            d.learned_rules = d.learned_rules + [r for r in new_rules if r not in d.learned_rules]
            d.retrieval.min_score = new_min

        return Patch("wrong_refusal", "; ".join(changes), "refusal behaviour did not match the expected behaviour",
                     [c.id for c, _, _ in items], apply, diff)

    def propose(self, defn: AgentDefinition, failures: list, agent: Agent, only: str | None = None) -> list[Patch]:
        """failures: list of (case, verdict, response) with verdict.failure_category set."""
        groups: dict[str, list] = {k: [] for k in CATEGORIES}
        for item in failures:
            groups[item[1].failure_category].append(item)
        order = sorted((k for k in CATEGORIES if groups[k]), key=lambda k: -len(groups[k]))
        if only:
            order = [only] if groups.get(only) else order[:1]
        patches = []
        for cat in order:
            items = groups[cat]
            p = {"retrieval_miss": lambda: self.retrieval_patch(defn, items, agent),
                 "prompt_defect": lambda: self.prompt_patch(defn, items),
                 "hallucination": lambda: self.hallucination_patch(defn, items),
                 "wrong_refusal": lambda: self.refusal_patch(defn, items)}[cat]()
            if p:
                patches.append(p)
        return patches
