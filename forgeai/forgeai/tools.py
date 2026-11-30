"""Tool registry the factory chooses from.

Selection is a two-key system (see generator.select_tools):
  key 1 - the LLM proposes tools with a justification tied to a requirement
  key 2 - a deterministic evidence gate: the brief/requirements must contain
          capability signals for that tool, and hard preconditions must hold
          (csv_lookup needs a table in the corpus).
A tool is attached only if both keys turn. An HR agent with a weather tool is
a factory defect, so we never trust the model's enthusiasm alone.
"""
from __future__ import annotations

import ast
import datetime as dt
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import requests

from .textutil import normalize, tokens


@dataclass
class ToolSpec:
    name: str
    description: str
    when_needed: str
    args_schema: dict
    signals: list[str]  # regexes over brief + requirements text
    run: Callable[..., Any]
    precondition: Callable[[list], tuple[bool, str]] = field(default=lambda docs: (True, ""))


# --------------------------------------------------------------------------- calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"round": round, "min": min, "max": max, "sum": lambda *a: sum(a), "abs": abs,
          "sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_safe_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str, **_) -> dict:
    expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(expression))  # 1,234.5 -> 1234.5 but keep max(2, 5)
    expr = expr.replace("×", "*").replace("^", "**")
    expr = re.sub(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])", "*", expr)
    expr = re.sub(r"[^0-9+\-*/().%,\sA-Za-z_]", "", expr)
    try:
        val = _safe_eval(ast.parse(expr, mode="eval"))
        if isinstance(val, float):
            val = round(val, 4)
        return {"expression": expr, "result": val}
    except Exception as e:
        return {"expression": expr, "error": str(e)}


# --------------------------------------------------------------------------- current date
def current_date(**_) -> dict:
    now = dt.datetime.now()
    return {"date": now.strftime("%Y-%m-%d"), "weekday": now.strftime("%A"), "time": now.strftime("%H:%M")}


# --------------------------------------------------------------------------- weather (open-meteo, keyless)
def weather(location: str = "", latitude: float | None = None, longitude: float | None = None, days: int = 3, **_) -> dict:
    try:
        if latitude is None or longitude is None:
            g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                             params={"name": location, "count": 1}, timeout=15).json()
            if not g.get("results"):
                return {"error": f"location not found: {location}"}
            r0 = g["results"][0]
            latitude, longitude, location = r0["latitude"], r0["longitude"], f"{r0['name']}, {r0.get('country', '')}"
        f = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": latitude, "longitude": longitude, "forecast_days": max(1, min(int(days), 7)),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
            "timezone": "auto"}, timeout=15).json()
        return {"location": location, "daily": f.get("daily", {})}
    except Exception as e:  # network may be unavailable
        return {"error": f"weather API unavailable: {e}"}


# --------------------------------------------------------------------------- csv lookup
def csv_lookup(query: str = "", filters: dict | None = None, file: str | None = None, limit: int = 5, docs=None, **_) -> dict:
    """Search table documents. `filters` = {column: value} exact-ish match; `query` = fuzzy over all cells."""
    tables = [d for d in (docs or []) if getattr(d, "is_table", False)]
    if file:
        tables = [d for d in tables if file.lower() in d.name.lower()] or tables
    if not tables:
        return {"error": "no CSV tables available"}
    q_toks = set(tokens(query or ""))
    results = []
    for d in tables:
        df = d.table
        mask = None
        for col, val in (filters or {}).items():
            cands = [c for c in df.columns if normalize(c) == normalize(col)] or [
                c for c in df.columns if normalize(col) in normalize(c)]
            if not cands:
                continue
            m = df[cands[0]].str.lower().str.contains(re.escape(str(val).lower()), na=False)
            mask = m if mask is None else (mask & m)
        sub = df[mask] if mask is not None else df
        scored = []
        for idx, row in sub.iterrows():
            cell_text = " ".join(str(v) for v in row.values)
            rt = set(tokens(cell_text))
            exact_bonus = 2 if query and normalize(query) in normalize(cell_text) else 0
            s = len(q_toks & rt) + exact_bonus if q_toks else 1
            if s > 0:
                scored.append((s, idx, row))
        scored.sort(key=lambda x: -x[0])
        for s, idx, row in scored[: int(limit)]:
            results.append({"file": d.name, "row": int(idx) + 1, **{c: row[c] for c in df.columns}})
    results = results[: int(limit)]
    return {"matches": results, "count": len(results)}


def _has_table(docs) -> tuple[bool, str]:
    ok = any(getattr(d, "is_table", False) for d in docs)
    return ok, "" if ok else "no CSV/TSV table in the document folder"


REGISTRY: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Look up rows in the CSV tables of the knowledge base by keyword and/or column filters. "
        "Returns exact row values (prices, quantities, codes).",
        when_needed="The agent must answer precise questions about records in a structured table "
        "(catalogue, price list, inventory, roster).",
        args_schema={"query": "str keywords or part/record id", "filters": "optional {column: value}", "limit": "int"},
        signals=[r"\bcatalog(ue)?\b", r"\bpart (no|number)s?\b", r"\bsku\b", r"\bprice list\b", r"\binventory\b",
                 r"\bstock\b", r"\bspares?\b", r"\blookup\b", r"\btable\b", r"\bcsv\b", r"\brecords?\b",
                 r"\bunit price\b", r"\blead time\b", r"\bsupplier\b"],
        run=csv_lookup,
        precondition=_has_table,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate an arithmetic expression exactly, e.g. '3 * 245.5 * (1 - 0.05)'.",
        when_needed="The agent must compute totals, quantities x prices, discounts, pro-rata amounts, "
        "conversions or date-free arithmetic instead of guessing numbers.",
        args_schema={"expression": "str arithmetic expression"},
        signals=[r"\btotal\b", r"\bcost(s|ing)?\b", r"\bcalculat", r"\bcompute\b", r"\bdiscount", r"\bquote\b",
                 r"\bbudget\b", r"\bpro[- ]?rat", r"\bsum\b", r"\bhow much\b", r"\bquantit", r"\bprice\b",
                 r"\breimburse"],
        run=calculator,
    ),
    "weather": ToolSpec(
        name="weather",
        description="Get a live weather forecast for a named place (open-meteo, no API key).",
        when_needed="The agent must answer questions about current or forecast weather / sea or port conditions.",
        args_schema={"location": "str place name", "days": "int 1-7"},
        signals=[r"\bweather\b", r"\bforecast\b", r"\bwind\b", r"\bstorm\b", r"\brain\b", r"\btemperature\b",
                 r"\bsea state\b", r"\bmeteo"],
        run=weather,
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Return today's date and weekday.",
        when_needed="The agent must reason about deadlines, 'today', 'this week', how many days until/since, "
        "or date-dependent eligibility.",
        args_schema={},
        signals=[r"\btoday\b", r"\bcurrent date\b", r"\bdeadline", r"\bdays? (until|since|left)\b", r"\bthis (week|month|year)\b",
                 r"\bexpir", r"\bdue date\b", r"\bnotice period\b"],
        run=current_date,
    ),
}


def signal_hits(tool: ToolSpec, text: str) -> list[str]:
    t = text.lower()
    return [s for s in tool.signals if re.search(s, t)]


def run_tool(name: str, args: dict, docs=None) -> dict:
    spec = REGISTRY.get(name)
    if not spec:
        return {"error": f"unknown tool {name}"}
    try:
        args = dict(args or {})
        if name == "csv_lookup":
            args["docs"] = docs
        return spec.run(**args)
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
