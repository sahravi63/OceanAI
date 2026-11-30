"""Deterministic text helpers shared by retrieval, eval validation and the judge.

These are the factory's "lie detectors": cheap, model-free checks we trust more
than any LLM output (fact containment, number grounding, quote verification).
"""
from __future__ import annotations

import re
from collections import Counter

STOPWORDS = set(
    """a an the and or but if of at by for with about against between into through during before after
    above below to from up down in out on off over under again further then once here there when where why
    how all any both each few more most other some such no nor not only own same so than too very s t can
    will just don should now is are was were be been being have has had having do does did doing i me my we
    our you your he him his she her it its they them their what which who whom this that these those am
    would could may might must shall also per via etc e g ie""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?![\w])")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def stem(tok: str) -> str:
    """Tiny suffix stripper - enough for 'days'/'day', 'approved'/'approval'."""
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ed", "es", "s", "al"):
        if len(tok) > len(suf) + 2 and tok.endswith(suf):
            base = tok[: -len(suf)]
            if suf in ("ies", "ied"):
                base += "y"
            return base
    return tok


def tokens(text: str, keep_stop: bool = False) -> list[str]:
    out = []
    for t in _TOKEN.findall(normalize(text)):
        if not keep_stop and t in STOPWORDS:
            continue
        out.append(stem(t) if not t[0].isdigit() else t)
    return out


def numbers(text: str) -> set[str]:
    """Canonical numbers in text: '1,200.50' -> '1200.5', '15' -> '15'."""
    out = set()
    for m in _NUM.finditer(text or ""):
        whole = m.group(1).replace(",", "")
        frac = (m.group(2) or "").rstrip("0")
        out.add(f"{int(whole)}.{frac}" if frac else str(int(whole)))
    return out


def token_recall(needle: str, haystack: str) -> float:
    """Fraction of needle content tokens present in haystack."""
    n = tokens(needle)
    if not n:
        return 1.0
    h = set(tokens(haystack))
    return sum(1 for t in n if t in h) / len(n)


def fact_in_text(fact: str, text: str, threshold: float = 0.7) -> tuple[bool, float]:
    """Deterministic fact containment: every number in the fact must appear,
    and most content tokens must appear."""
    fnums = numbers(fact)
    tnums = numbers(text)
    if fnums and not fnums.issubset(tnums):
        return False, 0.0
    r = token_recall(fact, text)
    if fnums and r >= threshold - 0.25:  # numbers matched: be a bit more lenient on wording
        return True, r
    return r >= threshold, r


def unsupported_numbers(answer: str, evidence: str) -> set[str]:
    """Numbers stated in the answer that appear nowhere in the evidence -> hallucination signal.
    Ignores tiny numbers commonly used in prose (list markers, 'one of 2 options')."""
    ev = numbers(evidence)
    return {n for n in numbers(answer) if n not in ev and not (n.isdigit() and int(n) <= 2)}


def support_ratio(answer: str, evidence: str) -> float:
    """Share of answer content tokens that occur in the evidence."""
    return token_recall(answer, evidence)


def quote_in_text(quote: str, text: str, threshold: float = 0.8) -> bool:
    """Verify an LLM-provided 'evidence quote' really exists in the source (fuzzy)."""
    q = normalize(quote).strip(" .\"'")
    if not q:
        return False
    if q in normalize(text):
        return True
    return token_recall(q, text) >= threshold and len(tokens(q)) >= 3


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokens(a)), set(tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])|\n{1,}", text or "")
    return [p.strip() for p in parts if len(p.strip()) > 3]


def top_keywords(text: str, n: int = 15) -> list[str]:
    c = Counter(t for t in tokens(text) if len(t) > 3 and not t.isdigit())
    return [w for w, _ in c.most_common(n)]


def word_count(text: str) -> int:
    return len((text or "").split())
