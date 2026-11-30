"""Prompt templates live as files in forgeai/prompts/ so they are versioned and reviewable.

Placeholders use {{name}} (not str.format) so JSON examples inside prompts need no escaping.
Each render returns (text, prompt_id) where prompt_id = name@sha8, recorded in artifacts.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


@lru_cache(maxsize=None)
def _load(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


def prompt_id(name: str) -> str:
    return f"{name}@{hashlib.sha256(_load(name).encode()).hexdigest()[:8]}"


def render(name: str, **kw) -> str:
    text = _load(name)

    def sub(m):
        key = m.group(1)
        if key not in kw:
            raise KeyError(f"prompt {name} needs {{{{{key}}}}}")
        return str(kw[key])

    return re.sub(r"\{\{(\w+)\}\}", sub, text)


def messages(name: str, system: str | None = None, **kw) -> list[dict]:
    """Templates may contain a '---USER---' separator: text before is the system message."""
    text = render(name, **kw)
    if "---USER---" in text:
        sys_part, user_part = text.split("---USER---", 1)
        return [{"role": "system", "content": sys_part.strip()}, {"role": "user", "content": user_part.strip()}]
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": text.strip()})
    return msgs
