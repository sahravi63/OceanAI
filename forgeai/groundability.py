"""Stage 2 - Groundability guard.

For every must-answer topic: retrieve evidence, ask the LLM for a verdict *with a verbatim quote*,
then verify the quote deterministically. Topics the documents cannot support are flagged at the
requirements stage and turned into refusal behaviour + 'unsupported_gap' eval cases, so the
generated agent cannot hallucinate the gap away.
"""
from __future__ import annotations

from . import console, prompts
from .llm import LLMClient
from .retrieval import BM25Index, Chunk
from .schemas import Requirements, Topic
from .textutil import quote_in_text, tokens

SUPPORTED_COV = 0.6
PARTIAL_COV = 0.34

# words that describe *kind* of question rather than its subject; they never decide groundability
_GENERIC_WORDS = ("detail details information info question questions rule rules policy policies general data overview "
                  "requirement requirements guideline guidelines procedure procedures process processes term terms "
                  "condition conditions faq help support query queries")
# compared AFTER stemming, exactly like topic tokens ("rules" -> "rul", "requirements" -> "require")
GENERIC = set(tokens(_GENERIC_WORDS))


def key_terms(topic: Topic) -> list[str]:
    toks = [t for t in tokens(topic.name) if t not in GENERIC and not t.isdigit()]
    return toks or tokens(topic.name)


def schema_chunks(docs) -> list[Chunk]:
    """One passage per table describing its columns, so 'part details' can be grounded in the schema."""
    out = []
    for d in docs:
        if getattr(d, "is_table", False):
            df = d.table
            example = "; ".join(f"{c}: {df.iloc[0][c]}" for c in df.columns) if len(df) else ""
            text = (f"Table {d.name} with {len(df)} rows (records). Columns: {', '.join(df.columns)}. "
                    f"Each row gives the details of one record. Example row: {example}")
            out.append(Chunk(f"{d.doc_id}#schema", d.doc_id, d.name, text, section="table schema"))
    return out


def _name_coverage(index: BM25Index, topic: Topic) -> tuple[float, list]:
    hits_name = index.search(" ".join(key_terms(topic)), k=4)
    hits_desc = index.search(f"{topic.name} {topic.description}", k=4)
    best = max([h.coverage for h in hits_name] or [0.0])
    seen, merged = set(), []
    for h in hits_name + hits_desc:
        if h.chunk.chunk_id not in seen:
            seen.add(h.chunk.chunk_id)
            merged.append(h)
    return best, merged[:5]


def check_topic(llm: LLMClient, index: BM25Index, topic: Topic) -> Topic:
    cov, hits = _name_coverage(index, topic)
    topic.coverage = round(cov, 3)
    topic.evidence = [h.chunk.chunk_id for h in hits[:3]]
    if not hits or not tokens(topic.name):
        topic.groundability, topic.note = "unsupported", "no passage shares vocabulary with this topic"
        return topic

    passages = "\n\n".join(f"[{h.chunk.chunk_id}] ({h.chunk.label()})\n{h.chunk.text[:900]}" for h in hits)

    def fallback():
        v = "supported" if cov >= SUPPORTED_COV else "partial" if cov >= PARTIAL_COV else "unsupported"
        return {"verdict": v, "chunk_id": hits[0].chunk.chunk_id, "quote": "", "reason": f"lexical coverage {cov:.2f}"}

    val, fb = llm.chat_json(
        prompts.messages("groundability_check", topic=topic.name, description=topic.description or topic.name, passages=passages),
        task="groundability", fallback=fallback,
        validate=lambda v: isinstance(v, dict) and str(v.get("verdict", "")).lower() in ("supported", "partial", "unsupported"),
        max_tokens=400,
    )
    verdict = str(val.get("verdict")).lower()
    quote = str(val.get("quote", "") or "")
    all_text = "\n".join(h.chunk.text for h in hits)
    note = str(val.get("reason", ""))[:200]

    if not fb and verdict in ("supported", "partial"):
        if quote and quote_in_text(quote, all_text):
            topic.evidence_quote = quote[:300]
        else:
            # the model claimed support but could not produce a real quote: distrust it
            downgraded = "partial" if cov >= SUPPORTED_COV else "unsupported"
            note = f"LLM said '{verdict}' but its evidence quote was not found in the passages -> downgraded to {downgraded}"
            verdict = downgraded
    elif not fb and verdict == "unsupported" and cov >= 0.85:
        verdict, note = "partial", f"LLM said unsupported but lexical coverage is {cov:.2f}; kept as partial for human review"
    # a distinctive word of the topic that never occurs in the corpus means the subject itself is absent
    # ("health insurance" when the documents only mention travel insurance), whatever the model quoted
    missing = [t for t in key_terms(topic) if t not in index.idf]
    if verdict != "unsupported" and missing:
        note = f"key term(s) {missing} never appear in the documents -> unsupported (was {verdict}: {note[:120]})"
        verdict = "unsupported"
    topic.groundability = verdict
    topic.note = note
    return topic


def run_guard(llm: LLMClient, index: BM25Index, req: Requirements) -> Requirements:
    kept, unsupported = [], []
    for t in req.must_answer_topics:
        t = check_topic(llm, index, t)
        console.info("groundability", f"{t.groundability:<11} cov={t.coverage:.2f}  {t.name}")
        (unsupported if t.groundability == "unsupported" else kept).append(t)
    req.must_answer_topics = kept
    req.unsupported_topics = unsupported
    req.groundability_report = {
        "checked": len(kept) + len(unsupported),
        "supported": sum(1 for t in kept if t.groundability == "supported"),
        "partial": sum(1 for t in kept if t.groundability == "partial"),
        "unsupported": len(unsupported),
        "flagged": [t.name for t in unsupported],
        "policy": "Unsupported topics are removed from must-answer, added to the refusal list with an escalation "
                  "pointer, and covered by 'unsupported_gap' eval cases that require a refusal.",
    }
    if unsupported:
        console.info("groundability", f"⚠ FLAGGED {len(unsupported)} topic(s) the documents cannot support: "
                     + ", ".join(t.name for t in unsupported))
    return req
