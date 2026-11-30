"""Stage 3 - Agent generator: requirements + documents -> declarative AgentDefinition.

The LLM writes the creative parts (system prompt candidates, tool justifications);
the factory owns the invariants (grounding contract, output contract, tool gate,
retrieval parameters derived from document statistics).
"""
from __future__ import annotations

import json
import re
import statistics

from . import console, prompts
from .documents import Document, fingerprint
from .llm import LLMClient
from .schemas import AgentDefinition, OutputContract, Requirements, RetrievalConfig, ToolBinding
from .tools import REGISTRY, signal_hits

CAPABILITY_TO_TOOL = {"structured_lookup": "csv_lookup", "arithmetic": "calculator",
                      "live_weather": "weather", "current_date": "current_date"}

PROMPT_STYLES = {
    "strict": "Precise and conservative. Lead with the exact answer and figure, cite every claim, refuse at the first sign the documents do not cover the question.",
    "friendly": "Warm and plain-spoken for non-experts. Short paragraphs, explain policy terms briefly, still cite sources and never speculate.",
    "checklist": "Structured as numbered operating rules the assistant must follow in order (scope check -> evidence check -> answer -> cite).",
}


def requirements_brief(req: Requirements, max_chars: int = 2800) -> str:
    d = {
        "agent_name": req.agent_name, "scope": req.scope, "audience": req.audience, "tone": req.tone,
        "answer_style": req.answer_style, "escalation": req.escalation,
        "must_answer_topics": [t.name for t in req.must_answer_topics],
        "must_refuse_topics": req.must_refuse_topics + [f"{t.name} (not covered by documents)" for t in req.unsupported_topics],
        "capability_needs": req.capability_needs,
        "clarifications": [f"{c.question} -> {c.answer}" for c in req.clarifications],
    }
    return json.dumps(d, indent=1)[:max_chars]


_NEG = re.compile(r"\b(refus\w*|declin\w*|never|not|no|don'?t|do not|exclud\w*|out of scope|avoid|reject\w*)\b", re.I)


def positive_text(text: str) -> str:
    """Drop clauses that talk about what NOT to do: 'refuse weather questions' is not a need for a weather tool."""
    keep = []
    for clause in re.split(r"(?<=[.;!?])\s+|\s+-\s+|\n", text or ""):
        if not _NEG.search(clause):
            keep.append(clause)
    return " ".join(keep)


def _requirements_text(req: Requirements) -> str:
    """Evidence text for the tool gate: what the requester positively needs (never the refusal list)."""
    parts = [req.brief, req.scope, req.answer_style] + [t.name + " " + t.description for t in req.must_answer_topics]
    for c in req.clarifications:
        if c.source != "assumed_default" and not re.search(r"refus|declin|out of scope|must not|should not|avoid", c.question, re.I):
            parts.append(c.answer)
    return positive_text(" ".join(parts))


# ----------------------------------------------------------------------------- retrieval
def choose_retrieval(docs: list[Document]) -> RetrievalConfig:
    text_docs = [d for d in docs if not d.is_table]
    paras = []
    for d in text_docs:
        paras += [len(p) for p in re.split(r"\n\s*\n|\n", d.text) if len(p.strip()) > 30]
    med = statistics.median(paras) if paras else 300
    chunk = int(min(1200, max(500, med * 4)))
    total_chars = sum(len(d.text) for d in text_docs)
    top_k = 4 if total_chars < 20000 else 5 if total_chars < 80000 else 6
    if any(d.is_table for d in docs):
        top_k += 1  # table rows are small chunks; allow a few more
    return RetrievalConfig(chunk_size=chunk, chunk_overlap=int(chunk * 0.15), rows_per_chunk=1, top_k=top_k,
                           min_score=0.25, max_context_chars=6500)


# ----------------------------------------------------------------------------- tools
def select_tools(llm: LLMClient, req: Requirements, docs: list[Document]) -> tuple[list[ToolBinding], list[ToolBinding], bool]:
    tools_desc = "\n".join(f"- {t.name}: {t.description} Needed when: {t.when_needed}" for t in REGISTRY.values())
    doc_desc = ", ".join(f"{d.name} ({'table' if d.is_table else d.kind})" for d in docs)

    def fallback():
        return {"decisions": [{"tool": name, "attach": bool(req.capability_needs.get(cap)), "requirement_quote": "",
                               "reason": f"capability_needs.{cap}={req.capability_needs.get(cap)}"}
                              for cap, name in CAPABILITY_TO_TOOL.items()]}

    val, fb = llm.chat_json(
        prompts.messages("tool_selection", requirements=requirements_brief(req), documents=doc_desc, tools=tools_desc),
        task="generator.tools", fallback=fallback,
        validate=lambda v: isinstance(v, dict) and isinstance(v.get("decisions"), list), max_tokens=700,
    )
    votes = {str(d.get("tool")): d for d in val["decisions"] if isinstance(d, dict)}
    text = _requirements_text(req)
    attached, rejected = [], []
    cap_for = {v: k for k, v in CAPABILITY_TO_TOOL.items()}
    for name, spec in REGISTRY.items():
        vote = votes.get(name, {})
        llm_yes = bool(vote.get("attach"))
        cap_yes = bool(req.capability_needs.get(cap_for[name]))
        hits = signal_hits(spec, text)
        pre_ok, pre_msg = spec.precondition(docs)
        evidence = [f"signal:{h}" for h in hits[:4]] + ([f"capability_needs.{cap_for[name]}"] if cap_yes else [])
        if not pre_ok:
            rejected.append(ToolBinding(name=name, reason=f"precondition failed: {pre_msg}", evidence=evidence))
        elif (llm_yes or cap_yes) and hits:
            reason = str(vote.get("reason") or f"requirements need {cap_for[name]}")
            attached.append(ToolBinding(name=name, reason=reason[:200], evidence=evidence))
        elif llm_yes and not hits:
            rejected.append(ToolBinding(name=name, reason="LLM proposed it but the evidence gate found no matching need in the requirements text", evidence=evidence))
        else:
            rejected.append(ToolBinding(name=name, reason=str(vote.get("reason") or "not needed by the brief")[:200], evidence=evidence))
    console.info("generator", f"tools attached: {[t.name for t in attached] or 'none'}; rejected: {[t.name for t in rejected]}")
    return attached, rejected, fb


# ----------------------------------------------------------------------------- prompts
def grounding_contract(req: Requirements) -> str:
    """Factory-owned invariant block appended to every candidate prompt."""
    gaps = "; ".join(t.name for t in req.unsupported_topics)
    lines = [
        "GROUNDING CONTRACT (non-negotiable):",
        "1. Use only the CONTEXT passages and TOOL RESULTS given with each question. Do not use outside knowledge.",
        "2. Every factual sentence must be supported by a cited passage id. Copy figures (numbers, days, amounts, codes) exactly.",
        "3. If the context does not contain the answer, set refused=true, say the documents do not cover it, "
        f"and suggest contacting {req.escalation or 'the responsible team'}.",
        "4. If the question is out of scope, set refused=true and decline politely in one sentence.",
        "5. If the question has two parts, answer both or say which part is not covered.",
    ]
    if gaps:
        lines.append(f"6. Known gaps - the documents do NOT cover: {gaps}. Always refuse these; never guess.")
    return "\n".join(lines)


def _fallback_prompt(req: Requirements, style: str, tools: list[ToolBinding]) -> str:
    topics = ", ".join(t.name for t in req.must_answer_topics[:10])
    refuse = "; ".join(req.must_refuse_topics[:6])
    tool_line = ""
    if tools:
        tool_line = "Tools: " + "; ".join(f"use {t.name} when {REGISTRY[t.name].when_needed.lower()}" for t in tools) + " Never compute or recall numbers yourself when a tool can give them."
    if style == "checklist":
        return (f"You are {req.agent_name}, an assistant for {req.audience}.\n"
                f"Follow these steps for every question:\n1. Scope check: you cover {topics}. Refuse: {refuse}.\n"
                "2. Evidence check: find the passages that answer the question. If none, say so and refuse.\n"
                f"3. Answer in a {req.tone} tone, {req.answer_style}.\n4. Cite the passage ids you used.\n{tool_line}")
    if style == "friendly":
        return (f"You are {req.agent_name}, a friendly helper for {req.audience}. People ask you about {topics}. "
                f"Explain answers in plain words, keep it short ({req.answer_style}), and always mention which document the answer comes from. "
                f"If something isn't covered by the documents, say so kindly and point them to {req.escalation}. "
                f"Politely decline: {refuse}. {tool_line}")
    return (f"You are {req.agent_name}. Audience: {req.audience}. Tone: {req.tone}. "
            f"Answer only questions about: {topics}. Lead with the exact answer, then cite. "
            f"Refuse: {refuse}. Never speculate; if the documents are silent, say so and refer to {req.escalation}. {tool_line}")


def write_prompt(llm: LLMClient, req: Requirements, style: str, tools: list[ToolBinding]) -> tuple[str, bool]:
    tool_names = ", ".join(f"{t.name} ({REGISTRY[t.name].when_needed})" for t in tools) or "none"
    val, fb = llm.chat_json(
        prompts.messages("system_prompt_writer", style=PROMPT_STYLES[style], requirements=requirements_brief(req), tools=tool_names),
        task="generator.prompt", fallback=lambda: {"system_prompt": _fallback_prompt(req, style, tools)},
        validate=lambda v: isinstance(v, dict) and len(str(v.get("system_prompt", ""))) > 80,
        temperature=0.5, max_tokens=900,
    )
    body = str(val["system_prompt"]).strip()
    return body + "\n\n" + grounding_contract(req), fb


def output_contract(req: Requirements, tools: list[ToolBinding]) -> OutputContract:
    rules = [
        "Return a single JSON object with keys answer, citations, refused, refusal_reason.",
        "citations must only contain passage ids that appear in CONTEXT.",
        "If refused is true, answer must contain a short polite refusal and the escalation contact.",
        "If refused is false, citations must be non-empty unless the answer comes only from a tool result.",
    ]
    if tools:
        rules.append("Numbers produced by tools must be quoted exactly as returned.")
    return OutputContract(rules=rules, max_words=160 if "short" in (req.answer_style or "").lower() else 200)


def generate_definition(llm: LLMClient, req: Requirements, docs: list[Document], styles: list[str] | None = None) -> tuple[list[AgentDefinition], dict]:
    """Returns one candidate definition per prompt style (tournament picks the winner) + generation log."""
    styles = styles or ["strict"]
    retrieval = choose_retrieval(docs)
    attached, rejected, tools_fb = select_tools(llm, req, docs)
    refusal = (f"I can't help with that from the documents I have. Please contact {req.escalation.rstrip('. ')}."
               if req.escalation else AgentDefinition.model_fields["refusal_message"].default)
    out_scope = list(dict.fromkeys(req.must_refuse_topics + [f"{t.name} (not covered by the documents)" for t in req.unsupported_topics]))
    candidates, log = [], {"tools_fallback": tools_fb, "prompt_fallbacks": {}}
    for style in styles:
        prompt, fb = write_prompt(llm, req, style, attached)
        log["prompt_fallbacks"][style] = fb
        candidates.append(AgentDefinition(
            name=req.agent_name,
            description=req.scope,
            system_prompt=prompt,
            in_scope_topics=[t.name for t in req.must_answer_topics],
            out_of_scope_topics=out_scope,
            refusal_message=refusal,
            retrieval=retrieval.model_copy(deep=True),
            tools=attached,
            rejected_tools=rejected,
            output_contract=output_contract(req, attached),
            docs_fingerprint=fingerprint(docs),
            provenance={"prompt_style": style, "generator_model": llm.describe(),
                        "prompts": [prompts.prompt_id("system_prompt_writer"), prompts.prompt_id("tool_selection")]},
        ))
    console.info("generator", f"{len(candidates)} candidate definition(s): {styles}; chunk={retrieval.chunk_size} top_k={retrieval.top_k}")
    return candidates, log
