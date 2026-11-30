"""Stage 1 - Intake interviewer: brief + folder -> <=5 questions -> requirements document."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from . import console, prompts
from .documents import Document, inventory, inventory_text
from .llm import LLMClient
from .schemas import Clarification, Requirements, Topic
from .textutil import jaccard

MAX_QUESTIONS = 5


# ----------------------------------------------------------------------------- questions
def _fallback_questions(brief: str, inv: list[dict]) -> list[dict]:
    qs = [
        {"question": "Who exactly will use this assistant, and how familiar are they with the subject?",
         "why": "sets vocabulary, tone and level of detail", "default": "Non-expert staff who want short, precise answers."},
        {"question": "Which topics or requests must the assistant refuse or redirect to a human?",
         "why": "defines the refusal policy and out-of-scope evals",
         "default": "Anything not covered by the documents, personal advice (legal/medical/financial), and requests about specific individuals."},
        {"question": "What tone and answer format do you want (length, bullet points, citations)?",
         "why": "shapes the system prompt and output contract", "default": "Professional and friendly; 2-5 sentences; always cite the source document."},
        {"question": "When the assistant cannot answer, who should users be pointed to?",
         "why": "escalation path in refusals", "default": "The responsible department's helpdesk."},
    ]
    if any("columns" in it for it in inv):
        qs.append({"question": "Should the assistant do calculations (totals, discounts) from the table data, or only quote values?",
                   "why": "decides whether to attach a calculator", "default": "Quote values and compute simple totals when asked."})
    else:
        qs.append({"question": "Does the brief mention any topic you know is NOT in these documents?",
                   "why": "pre-empts gaps the groundability guard would flag", "default": "No - answer only from the documents."})
    return qs[:MAX_QUESTIONS]


def generate_questions(llm: LLMClient, brief: str, inv: list[dict]) -> tuple[list[dict], bool]:
    def valid(v):
        return isinstance(v, dict) and isinstance(v.get("questions"), list) and v["questions"]

    val, fb = llm.chat_json(
        prompts.messages("intake_questions", brief=brief, inventory=inventory_text(inv)),
        task="intake.questions", fallback=lambda: {"questions": _fallback_questions(brief, inv)}, validate=valid,
    )
    out = []
    for q in val["questions"]:
        if isinstance(q, str):
            q = {"question": q}
        text = str(q.get("question", "")).strip()
        if not text or any(jaccard(text, o["question"]) > 0.6 for o in out):
            continue
        out.append({"question": text, "why": str(q.get("why", "")), "default": str(q.get("default", "") or "No preference - use your judgement.")})
        if len(out) == MAX_QUESTIONS:  # hard cap regardless of what the model returned
            break
    return out, fb


_ROUTES = {  # ordered most specific -> most generic; ties go to the earlier route
    "escalation": r"escalat|contact|pointed|point (them|users)|human|can'?t answer|cannot answer|unable|hand ?off",
    "refuse": r"refus|declin|out of scope|should not|must not|redirect|avoid|sensitive|not (answer|cover)|off-limits|exclude",
    "calculations": r"calculat|compute|totals?|arithmetic|discount|estimate|math|numbers",
    "documents": r"document|up to date|current|complete|version|missing|other sources|cover(ed)? by",
    "tone": r"tone|format|style|length|concise|detail|bullet|formal|cite|citation",
    "audience": r"\bwho\b|audience|users?\b|staff|employees|familiar|expertise|level",
}


def route_answer(question: str, profile: dict) -> str:
    """Simulated requester: answer a model-generated question from a keyword-routed profile.
    Scores every route and picks the most specific match; returns '' when nothing matches."""
    best, score = "", 0
    for key, rx in _ROUTES.items():
        if key not in profile:
            continue
        hits = len(re.findall(rx, question, re.I))
        if hits > score:
            best, score = str(profile[key]), hits
    return best


def collect_answers(questions: list[dict], mode: str = "auto", answers_file: str | None = None,
                    ask: Callable[[str], str] = input) -> list[Clarification]:
    """mode: interactive | file | auto (unattended: defaults are used and marked as assumptions)."""
    provided: list = []
    if answers_file:
        data = json.loads(Path(answers_file).read_text(encoding="utf-8"))
        provided = data.get("answers", data) if isinstance(data, dict) else data
        mode = "file"
    out = []
    for i, q in enumerate(questions):
        ans, src = "", "assumed_default"
        if mode == "interactive":
            print(f"\nQ{i + 1}. {q['question']}\n    (why: {q['why']})\n    [default: {q['default']}]")
            ans = ask("    > ").strip()
            src = "requester" if ans else "assumed_default"
        elif mode == "file" and provided:
            if isinstance(provided, list) and i < len(provided):
                ans = str(provided[i] or "").strip()
            elif isinstance(provided, dict):
                ans = str(provided.get(q["question"], "") or "").strip() or route_answer(q["question"], provided)
            src = "answers_file" if ans else "assumed_default"
        if not ans:
            ans = q["default"]
        out.append(Clarification(question=q["question"], why=q["why"], answer=ans, source=src))
    return out


# ----------------------------------------------------------------------------- requirements
_ASK_PATTERNS = re.compile(
    r"(?:questions?|queries|ask|asks|help|answers?|assist(?:s|ance)?|covering|cover|about|on|including|such as|like|with|find|check|understand|explain|know)\s+"
    r"(?:about\s+|on\s+|with\s+)?([^.;:]+)", re.I)


def _topics_from_brief(brief: str) -> list[str]:
    topics = []
    for m in _ASK_PATTERNS.finditer(brief):
        seg = m.group(1)
        seg = re.split(r"\b(?:for|so that|who|which|because|but)\b", seg)[0]
        seg = re.sub(r"\(([A-Z]{2,6})\)", r" \1 ", seg)  # keep acronyms like "(TDS)"
        seg = re.sub(r"\([^)]*\)", "", seg)  # drop explanatory parentheticals
        for part in re.split(r",|\band\b|\bor\b|/|\blike\b", seg):
            p = part.strip(" -()'\"").lower()
            p = re.sub(r"^(employees|people|staff|users)\s+(with|about|on)\s+", "", p)
            p = re.sub(r"\s+(questions?|queries)$", "", p)
            p = re.sub(r"^(the|our|their|any|all|questions? (about|on))\s+", "", p)
            p = re.sub(r"\s+", " ", p)
            p = re.sub(r"^(understand|check|find|explain|know|work out|get|see)\s+(the\s+|our\s+)?", "", p)
            if p in ("short", "accurate", "concise", "clear", "correct", "fast", "friendly"):
                continue
            if re.match(r"^(must|should|it|never|always|be|is|are)\b", p):
                continue
            if 2 < len(p) < 50 and len(p.split()) <= 6 and p not in topics:
                topics.append(p)
    return topics[:12]


def _fallback_name(brief: str) -> str:
    m = re.search(r"(?:answers|with|for|help with)\s+(?:our\s+)?([A-Za-z]+(?:\s+[a-z]+)?)\s+(?:policy\s+)?(?:questions|queries|procurement)", brief, re.I)
    if m:
        words = m.group(1).split()
        name = " ".join(w.upper() if len(w) <= 3 else w.capitalize() for w in words)
        tail = " Policy" if re.search(r"policy", m.group(0), re.I) and "policy" not in name.lower() else (" Procurement" if "procurement" in m.group(0).lower() else "")
        return f"{name}{tail} Assistant"
    return "Document Assistant"


def _fallback_requirements(brief: str, inv: list[dict], clar: list[Clarification]) -> dict:
    topics = [{"name": t, "description": f"Questions about {t} (from the brief)"} for t in _topics_from_brief(brief)]
    for it in inv:
        if "columns" in it:
            topics.append({"name": f"{Path(it['name']).stem.replace('_', ' ')} records",
                           "description": f"Lookups over columns {', '.join(it['columns'][:6])}"})
        else:
            for h in it.get("headings", [])[:10]:
                if not re.match(r"^\d", h):
                    continue  # unnumbered lines are usually document titles
                name = re.sub(r"^[\d.)\s]+", "", h).strip()
                if re.search(r"^(purpose|scope|contacts?|introduction|definitions)\b", name, re.I):
                    continue
                if name and not any(jaccard(name, t["name"]) > 0.5 for t in topics):
                    topics.append({"name": name[:60], "description": f"Section '{name}' of {it['name']}"})
    refuse = ["legal, medical or personal financial advice", "topics not covered by the provided documents",
              "personal data about specific individuals"]
    for c in clar:
        if re.search(r"refus|decline|not answer|redirect", c.question, re.I):
            for part in re.split(r",|;|\band\b", c.answer):
                p = part.strip(" .")
                if 3 < len(p) < 80 and p.lower() not in (r.lower() for r in refuse):
                    refuse.append(p)
    from .generator import positive_text
    low = positive_text(brief + "\n" + "\n".join(c.answer for c in clar if not re.search(r"refus|declin|redirect", c.question, re.I))).lower()
    has_table = any("columns" in it for it in inv)
    return {
        "agent_name": _fallback_name(brief),
        "scope": brief.strip()[:300],
        "audience": next((c.answer for c in clar if "who" in c.question.lower()), "general staff"),
        "tone": next((c.answer for c in clar if "tone" in c.question.lower()), "professional and concise"),
        "answer_style": "short, specific, cites the source document",
        "escalation": next((c.answer for c in clar if re.search(r"pointed|escalat|cannot answer|can't answer|contact", c.question, re.I)), "the responsible team"),
        "must_answer_topics": topics[:12],
        "must_refuse_topics": refuse[:8],
        "capability_needs": {
            "structured_lookup": has_table,
            "arithmetic": bool(re.search(r"total|cost|calculat|discount|quote|how much|budget", low)),
            "live_weather": bool(re.search(r"weather|forecast", low)),
            "current_date": bool(re.search(r"\btoday\b|deadline|days (left|until)|current date", low)),
        },
        "assumptions": ["Requirements derived heuristically (LLM unavailable or returned invalid JSON)."],
    }


def build_requirements(llm: LLMClient, brief: str, docs: list[Document], clar: list[Clarification]) -> tuple[Requirements, bool]:
    inv = inventory(docs)
    interview = "\n".join(f"Q: {c.question}\nA: {c.answer} [{c.source}]" for c in clar) or "(no interview)"

    def valid(v):
        return isinstance(v, dict) and v.get("must_answer_topics") and v.get("scope")

    val, fb = llm.chat_json(
        prompts.messages("intake_requirements", brief=brief, inventory=inventory_text(inv), interview=interview),
        task="intake.requirements", fallback=lambda: _fallback_requirements(brief, inv, clar), validate=valid,
        max_tokens=1800,
    )
    topics = []
    for t in val.get("must_answer_topics", [])[:14]:
        if isinstance(t, str):
            t = {"name": t}
        name = str(t.get("name", "")).strip()
        if name and not any(jaccard(name, x.name) > 0.7 for x in topics):
            topics.append(Topic(name=name[:80], description=str(t.get("description", ""))[:300]))
    assumptions = [str(a) for a in val.get("assumptions", []) if a]
    assumptions += [f"Assumed (requester did not answer): {c.question} -> {c.answer}" for c in clar if c.source == "assumed_default"]
    caps = val.get("capability_needs") or {}
    req = Requirements(
        agent_name=str(val.get("agent_name") or "Document Assistant")[:60],
        brief=brief,
        scope=str(val.get("scope", ""))[:600],
        audience=str(val.get("audience", "")),
        tone=str(val.get("tone", "")),
        answer_style=str(val.get("answer_style", "")),
        escalation=str(val.get("escalation", "")),
        must_answer_topics=topics,
        must_refuse_topics=[str(x) for x in val.get("must_refuse_topics", [])][:10],
        capability_needs={k: bool(caps.get(k, False)) for k in ("structured_lookup", "arithmetic", "live_weather", "current_date")},
        clarifications=clar,
        assumptions=assumptions,
        documents=inv,
    )
    console.info("intake", f"requirements: {len(req.must_answer_topics)} must-answer topics, "
                 f"{len(req.must_refuse_topics)} must-refuse{' (fallback)' if fb else ''}")
    return req, fb


def requirements_markdown(req: Requirements) -> str:
    L = [f"# Requirements - {req.agent_name}", "", f"**Brief:** {req.brief}", "",
         f"**Scope:** {req.scope}", f"**Audience:** {req.audience}", f"**Tone:** {req.tone}",
         f"**Answer style:** {req.answer_style}", f"**Escalation:** {req.escalation}", "",
         "## Must-answer topics (with groundability verdict)", "",
         "| Topic | Verdict | Coverage | Evidence |", "|---|---|---|---|"]
    for t in req.must_answer_topics:
        L.append(f"| {t.name} | {t.groundability} | {t.coverage:.2f} | {', '.join(t.evidence[:2])} |")
    if req.unsupported_topics:
        L += ["", "## ⚠ Flagged by groundability guard - NOT supported by the documents", "",
              "The agent will refuse these and point to the escalation contact instead of guessing.", ""]
        for t in req.unsupported_topics:
            L.append(f"- **{t.name}** - {t.note or 'no supporting passage found'} (best coverage {t.coverage:.2f})")
    L += ["", "## Must-refuse topics", ""] + [f"- {t}" for t in req.must_refuse_topics]
    L += ["", "## Capability needs", ""] + [f"- {k}: {v}" for k, v in req.capability_needs.items()]
    L += ["", "## Clarification interview", ""]
    for c in req.clarifications:
        L.append(f"- **Q:** {c.question}\n  **A:** {c.answer} _({c.source})_")
    if req.assumptions:
        L += ["", "## Assumptions", ""] + [f"- {a}" for a in req.assumptions]
    L += ["", "## Documents", ""]
    for d in req.documents:
        extra = f"{d.get('rows')} rows, columns: {', '.join(d.get('columns', []))}" if "columns" in d else f"{d['chars']} chars"
        L.append(f"- `{d['name']}` ({d['kind']}, {extra})" + (f" ⚠ {'; '.join(d['warnings'])}" if d.get("warnings") else ""))
    if req.approved_by:
        L += ["", f"_Approved by: {req.approved_by}_"]
    return "\n".join(L) + "\n"
