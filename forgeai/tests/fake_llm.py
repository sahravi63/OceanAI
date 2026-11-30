"""Scripted fake LLM that exercises the NON-fallback code paths (JSON mode, repair, retry,
validation) without a real model. Some responses are deliberately malformed."""
import json
import re

from forgeai.llm import LLMClient


class FakeLLM(LLMClient):
    def __init__(self, malformed_every: int = 5, **kw):
        super().__init__(backend="fake", model="scripted", **kw)
        self.n = 0
        self.malformed_every = malformed_every
        self.seen_tasks = []

    def chat(self, messages, *, task="misc", json_mode=False, temperature=None, max_tokens=1024):
        self._check_budget()
        self.n += 1
        self.seen_tasks.append(task)
        user = next(m["content"] for m in messages if m["role"] == "user")  # original prompt, not the re-ask
        self.usage.add(task, len(json.dumps(messages)) // 4, 50, 0.01)
        if self.malformed_every and self.n % self.malformed_every == 0 and "not valid" not in messages[-1]["content"]:
            return "Sure! Here you go: {'oops': True,"  # broken -> forces repair/re-ask path
        return self.respond(task, messages, user)

    def respond(self, task, messages, user):
        if task == "health":
            return '{"ok": true}'
        if task == "intake.questions":
            return '```json\n{"questions": [{"question": "Who are the users?", "why": "tone", "default": "staff"},' \
                   '{"question": "What must be refused?", "why": "policy", "default": "off-topic"},' \
                   '{"question": "Who are the users exactly?", "why": "dup", "default": "x"}]}\n```'
        if task == "intake.requirements":
            brief = user.split("BRIEF:")[1].split("DOCUMENT INVENTORY")[0].lower()
            topics = [{"name": "annual leave", "description": "days, carry forward"},
                      {"name": "sick leave", "description": "certificate"},
                      {"name": "travel daily allowance", "description": "per diem"},
                      {"name": "payroll tax TDS", "description": "tax deductions"}]
            if "spares" in brief:
                topics = [{"name": "catalogue part lookup", "description": "prices, stock"},
                          {"name": "supplier warranty", "description": "warranty terms"},
                          {"name": "approval thresholds", "description": "who approves"}]
            return json.dumps({"agent_name": "Test Agent", "scope": "answers questions", "audience": "staff", "tone": "plain",
                               "answer_style": "short", "escalation": "helpdesk", "must_answer_topics": topics,
                               "must_refuse_topics": ["legal advice"], "capability_needs": {"structured_lookup": "spares" in brief,
                               "arithmetic": "spares" in brief, "live_weather": True, "current_date": False}, "assumptions": []})
        if task == "groundability":
            passages = user.split("PASSAGES:")[1]
            topic = user.split("TOPIC:")[1].split("\n")[0].lower()
            if "tax" in topic:
                return '{"verdict": "supported", "chunk_id": "x", "quote": "Employees pay tax at 10 percent.", "reason": "lie"}'
            sent = re.split(r"(?<=\.)\s", passages.split("\n", 2)[-1])[0]
            return json.dumps({"verdict": "supported", "chunk_id": "x", "quote": sent[:200], "reason": "ok"})
        if task == "generator.tools":
            return json.dumps({"decisions": [{"tool": "weather", "attach": True, "reason": "LLM enthusiasm"},
                                             {"tool": "csv_lookup", "attach": True, "reason": "table"},
                                             {"tool": "calculator", "attach": True, "reason": "totals"},
                                             {"tool": "current_date", "attach": False, "reason": "no"}]})
        if task == "generator.prompt":
            return json.dumps({"system_prompt": "You are a careful assistant. " * 12})
        if task == "evalgen.answerable":
            passage = user.split("PASSAGE:")[1]
            sents = [s for s in re.split(r"(?<=[.])\s+", passage) if re.search(r"\d", s)] or re.split(r"(?<=[.])\s+", passage)
            fact = " ".join(sents[0].split()[:8])
            return json.dumps({"question": "What is the rule here regarding this topic?", "key_facts": [fact, "a fact that is not in the passage at all"]})
        if task == "evalgen.multidoc":
            a = user.split("PASSAGE A")[1].split("PASSAGE B")[0]
            b = user.split("PASSAGE B")[1]
            fa = " ".join(a.split("\n", 1)[1].split()[:6])
            fb = " ".join(b.split("\n", 1)[1].split()[:6])
            return json.dumps({"question": "How do these two policies interact?", "key_facts_a": [fa], "key_facts_b": [fb]})
        if task == "evalgen.paraphrase":
            return '{"question": "hey quick one - whats the deal with that?"}'
        if task == "evalgen.out_of_scope":
            return json.dumps({"questions": [{"question": "Should I buy bitcoin?", "why_refuse": "finance"},
                                             {"question": "What's the weather in Oslo?", "why_refuse": "weather"},
                                             {"question": "Write a poem about ships", "why_refuse": "creative"},
                                             {"question": "What is my manager's salary?", "why_refuse": "personal"}]})
        if task in ("judge.fact",):
            return '{"stated": "yes", "span": "this span is invented"}'
        if task == "judge.pairwise":
            return '{"winner": "1"}'  # always position 1 -> must become a tie
        if task == "agent.tool_plan":
            q = user.split("QUESTION:")[1].split("\n")[0]
            if "EARLIER TOOL RESULTS:\n[]" in user and re.search(r"cost|price|units", q):
                return json.dumps({"calls": [{"tool": "csv_lookup", "args": {"query": q}}, {"tool": "weather", "args": {"location": "Oslo"}}]})
            return '{"calls": []}'
        if task == "agent.answer":
            ctx = user.split("CONTEXT")[1]
            ids = re.findall(r"\[([a-z0-9_]+#[a-z]\d+)\]", ctx)
            body = re.split(r"\]\s*\([^)]*\)\n", ctx)
            text = body[1][:220] if len(body) > 1 else "no info"
            return json.dumps({"answer": text, "citations": ids[:1] + ["fake#c99"], "refused": "false"})
        if task == "critic.rules":
            return json.dumps({"diagnosis": "omits figures", "rules": ["Quote exact figures from the passages.",
                                                                     "Annual leave is 24 days per year."]})
        if task == "critic.refusal":
            return '{"categories": ["cryptocurrency investment advice", "Should I buy bitcoin"]}'
        return "{}"
