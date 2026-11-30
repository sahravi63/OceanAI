"""Minimal console + event log (events.jsonl in the run folder)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_EVENTS: Path | None = None
_QUIET = False
_LISTENERS: list = []


def set_event_file(path: str | Path | None, quiet: bool = False):
    global _EVENTS, _QUIET
    _EVENTS = Path(path) if path else None
    _QUIET = quiet


def add_listener(fn):
    """UI hook (Streamlit) to receive progress lines."""
    _LISTENERS.append(fn)


def clear_listeners():
    _LISTENERS.clear()


def info(stage: str, msg: str, **data):
    line = f"[{time.strftime('%H:%M:%S')}] {stage:<13} {msg}"
    if not _QUIET:
        try:
            print(line, file=sys.stderr, flush=True)
        except UnicodeEncodeError:  # legacy Windows console code pages
            print(line.encode("ascii", "replace").decode(), file=sys.stderr, flush=True)
    for fn in _LISTENERS:
        try:
            fn(line)
        except Exception:
            pass
    if _EVENTS:
        with _EVENTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 2), "stage": stage, "msg": msg, **data}, default=str) + "\n")
