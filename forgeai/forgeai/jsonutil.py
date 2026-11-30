"""Tolerant JSON extraction for small local models.

Small models wrap JSON in prose, code fences, trailing commas, single quotes...
We try progressively more aggressive repairs and give up loudly (caller falls back).
"""
from __future__ import annotations

import json
import re
from typing import Any


class JSONExtractionError(ValueError):
    pass


_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def _balanced_spans(text: str):
    """Yield substrings that look like balanced {...} or [...] blocks (outermost first)."""
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        yield text[start : i + 1]
                        break
            start = text.find(opener, start + 1)


def _repairs(s: str):
    yield s
    t = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
    yield t
    t2 = re.sub(r"(?<![\w\"])'([^'\n]*?)'(?=\s*[:,}\]])", r'"\1"', t)  # 'key' -> "key"
    yield t2
    t3 = t2.replace("True", "true").replace("False", "false").replace("None", "null")
    yield t3
    # unquoted keys:  {key: 1}
    yield re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', t3)


def extract_json(text: str, expect: type | None = None) -> Any:
    """Return the first parseable JSON value in `text` (dict or list).

    expect: dict or list to prefer a particular top-level type.
    """
    if text is None:
        raise JSONExtractionError("empty response")
    candidates: list[str] = []
    candidates += [m.group(1) for m in _FENCE.finditer(text)]
    candidates.append(text.strip())
    candidates += list(_balanced_spans(text))
    for cand in candidates:
        for fixed in _repairs(cand.strip()):
            try:
                val = json.loads(fixed)
            except Exception:
                continue
            if expect is None or isinstance(val, expect):
                return val
            # model returned {"items":[...]} when we asked for a list, or vice versa
            if expect is list and isinstance(val, dict):
                for v in val.values():
                    if isinstance(v, list):
                        return v
            if expect is dict and isinstance(val, list) and val and isinstance(val[0], dict):
                return val[0]
    raise JSONExtractionError(f"no JSON found in: {text[:200]!r}")
