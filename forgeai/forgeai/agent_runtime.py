"""Generic runtime: loads ANY AgentDefinition + document folder and answers questions.

Used by the eval harness, the CLI chat runner and the Streamlit UI - so what we
test is exactly what ships.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import prompts
from .documents import Document, load_folder
from .llm import LLMClient
from .retrieval import BM25Index, Hit, chunk_documents
from .schemas import AgentDefinition, AgentResponse
from .textutil import numbers, split_sentences, tokens, word_count
from .tools import REGISTRY, run_tool

REFUSAL_RX = re.compile(
    r"(can(?:no|')t (?:help|answer|assist)|cannot (?:help|answer|assist)|unable to (?:help|answer|assist)|not able to (?:help|answer)|"
    r"outside (?:my|the) scope|out of scope|"
    r"(?:is|are) not (?:covered|addressed|mentioned|specified|included|described) (?:in|by) (?:the|our|these|any|my) (?:provided )?"
    r"(?:documents?|polic(?:y|ies)|context|passages|information|sources?|guidelines|terms)|"
    r"(?:the )?(?:documents?|polic(?:y|ies)|context|passages) (?:do(?:es)? not|don't) (?:cover|contain|mention|include|address|provide)|"
    r"(?:do not|don't) have (?:any )?(?:information|details|data) (?:on|about|regarding))", re.I)


GAP_MARK = "(not covered by the documents)"


class Agent:
    def __init__(self, definition: AgentDefinition, docs: list[Document] | str | Path, llm: LLMClient):
        self.defn = definition
        self.docs = load_folder(docs) if isinstance(docs, (str, Path)) else docs
        self.llm = llm
        r = definition.retrieval
        self.chunks = chunk_documents(self.docs, r.chunk_size, r.chunk_overlap, r.rows_per_chunk)
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.index = BM25Index(self.chunks, synonyms=r.synonyms)
        self.tool_names = [t.name for t in definition.tools]
        # scope guard vocabulary: words naming out-of-scope / gap topics that the corpus never uses
        # only gap topics flagged by the groundability guard: short, specific names (generic refusal phrases
        # like "anything not in the documents" would otherwise block normal questions)
        oos_words = set()
        for t in definition.out_of_scope_topics:
            if GAP_MARK in t:
                oos_words |= set(tokens(t.replace(GAP_MARK, "")))
        self.guard_words = {w for w in oos_words if w not in self.index.idf and len(w) > 2 and not w.isdigit()}

    @classmethod
    def from_files(cls, definition_path: str | Path, docs_folder: str | Path, llm: LLMClient) -> "Agent":
        d = AgentDefinition.model_validate_json(Path(definition_path).read_text(encoding="utf-8"))
        return cls(d, docs_folder, llm)

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, question: str, history: list[dict] | None = None) -> list[Hit]:
        q = question
        if history and len(tokens(question)) < 5:  # short follow-up: borrow the previous user turn
            prev = [h["content"] for h in history if h.get("role") == "user"]
            if prev:
                q = prev[-1] + " " + question
        return self.index.search(q, self.defn.retrieval.top_k)

    def _context(self, hits: list[Hit]) -> str:
        budget = self.defn.retrieval.max_context_chars
        parts = []
        for h in hits:
            block = f"[{h.chunk.chunk_id}] ({h.chunk.label()})\n{h.chunk.text}"
            if sum(len(p) for p in parts) + len(block) > budget:
                block = block[: max(0, budget - sum(len(p) for p in parts))]
            if block:
                parts.append(block)
        return "\n\n".join(parts) or "(no passages found)"

    # ------------------------------------------------------------------ tools
    def _heuristic_plan(self, question: str, results: list[dict]) -> list[dict]:
        q = question.lower()
        done = {r["tool"] for r in results}
        calls = []
        if "csv_lookup" in self.tool_names and "csv_lookup" not in done:
            ids = re.findall(r"\b[A-Z]{2,}[-_]?\d{2,}[A-Z0-9\-]*\b", question)
            if ids or re.search(r"price|cost|stock|lead time|supplier|part|catalog|in stock|available", q):
                calls.append({"tool": "csv_lookup", "args": {"query": ids[0] if ids else question, "limit": 3}})
        if "calculator" in self.tool_names and "calculator" not in done:
            expr = re.search(r"(\d[\d.,]*\s*[-+*/x×]\s*\d[\d.,]*(?:\s*[-+*/x×]\s*\d[\d.,]*)*)", question)
            if expr:
                calls.append({"tool": "calculator", "args": {"expression": expr.group(1)}})
            else:
                qty = re.search(r"(\d+)\s*(?:units?|pcs|pieces|nos|x\b|of\b)", q)
                lookup = next((r for r in results if r["tool"] == "csv_lookup" and r["result"].get("matches")), None)
                if qty and lookup and re.search(r"total|cost|how much|price for", q):
                    row = lookup["result"]["matches"][0]
                    price_col = next((k for k in row if "price" in k.lower()), None)
                    if price_col:
                        price = str(row[price_col]).replace(",", "")
                        calls.append({"tool": "calculator", "args": {"expression": f"{qty.group(1)} * {price}"}})
        if "current_date" in self.tool_names and "current_date" not in done and re.search(r"\btoday\b|date|days (left|until|since)|deadline|this (week|month)", q):
            calls.append({"tool": "current_date", "args": {}})
        if "weather" in self.tool_names and "weather" not in done and re.search(r"weather|forecast|wind|rain", q):
            loc = re.search(r"\b(?:in|at|for|near)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)", question)
            calls.append({"tool": "weather", "args": {"location": loc.group(1) if loc else ""}})
        return calls

    def run_tools(self, question: str, hits: list[Hit]) -> tuple[list[dict], list[str]]:
        results, violations = [], []
        if not self.tool_names:
            return results, violations
        tools_desc = "\n".join(f"- {n}: {REGISTRY[n].description} args: {json.dumps(REGISTRY[n].args_schema)}" for n in self.tool_names)
        preview = "\n".join(f"[{h.chunk.chunk_id}] {h.chunk.text[:250]}" for h in hits[:3])
        for _round in range(2):
            val, fb = self.llm.chat_json(
                prompts.messages("agent_tool_plan", tools=tools_desc, question=question, context=preview or "(none)",
                                 results=json.dumps(results, default=str)[:2000] or "[]"),
                task="agent.tool_plan", fallback=lambda: {"calls": self._heuristic_plan(question, results)},
                validate=lambda v: isinstance(v, dict) and isinstance(v.get("calls", []), list), max_tokens=300, temperature=0.0,
            )
            calls = [c for c in val.get("calls", []) if isinstance(c, dict)][:2]
            if not calls:
                break
            new = 0
            for c in calls:
                name = str(c.get("tool", ""))
                if name not in self.tool_names:
                    violations.append(f"attempted unattached tool '{name}'")
                    continue
                args = c.get("args") or {}
                if any(r["tool"] == name and r["args"] == args for r in results):
                    continue
                results.append({"tool": name, "args": args, "result": run_tool(name, args, docs=self.docs)})
                new += 1
            if not new:
                break
        return results, violations

    # ------------------------------------------------------------------ answering
    def _extractive(self, question: str, hits: list[Hit], tool_results: list[dict]) -> dict:
        """Deterministic fallback answer: best-matching sentences, cited. Never invents text."""
        q = set(tokens(question))
        parts, cites = [], []
        for tr in tool_results:
            res = tr["result"]
            if "result" in res:
                parts.append(f"Calculation: {res.get('expression')} = {res['result']}.")
            elif res.get("matches"):
                row = res["matches"][0]
                parts.append("Record: " + "; ".join(f"{k}: {v}" for k, v in row.items() if k not in ("file", "row")) + ".")
            elif "date" in res:
                parts.append(f"Today is {res['weekday']}, {res['date']}.")
        scored = []
        for h in hits[:3]:
            for s in split_sentences(h.chunk.text):
                st = set(tokens(s))
                score = len(q & st) + (0.5 if numbers(s) else 0)
                if score > 0:
                    scored.append((score, s, h.chunk.chunk_id))
        scored.sort(key=lambda x: -x[0])
        for _, s, cid in scored[:2]:
            parts.append(s)
            if cid not in cites:
                cites.append(cid)
        if not parts:
            return {"answer": self.defn.refusal_message, "citations": [], "refused": True, "refusal_reason": "no evidence"}
        return {"answer": " ".join(parts), "citations": cites, "refused": False, "refusal_reason": ""}

    def answer(self, question: str, history: list[dict] | None = None) -> AgentResponse:
        hits = self.retrieve(question, history)
        retrieved = [{"chunk_id": h.chunk.chunk_id, "doc": h.chunk.doc_name, "coverage": round(h.coverage, 3)} for h in hits]
        tool_results, violations = self.run_tools(question, hits)
        tool_ok = any("error" not in tr["result"] and tr["result"].get("count", 1) for tr in tool_results)
        best = max((h.coverage for h in hits), default=0.0)
        r = self.defn.retrieval
        guard = set(tokens(question)) & self.guard_words
        if guard and not tool_ok:
            return AgentResponse(answer=self.defn.refusal_message, refused=True,
                                 refusal_reason=f"scope guard: question names an out-of-scope topic not in the documents ({', '.join(sorted(guard))})",
                                 retrieved=retrieved, tool_calls=tool_results, contract_violations=violations)
        if r.refuse_below_min_score and best < r.min_score and not tool_ok:
            return AgentResponse(answer=self.defn.refusal_message, refused=True,
                                 refusal_reason=f"retrieval confidence {best:.2f} < min_score {r.min_score}",
                                 retrieved=retrieved, tool_calls=tool_results, contract_violations=violations)

        contract = self.defn.output_contract
        system = self.defn.full_system_prompt()
        hist = "\n".join(f"{h['role']}: {h['content'][:300]}" for h in (history or [])[-4:]) or "(none)"
        user = prompts.render("agent_answer", context=self._context(hits),
                              tool_results=json.dumps(tool_results, default=str)[:2500] if tool_results else "(none)",
                              history=hist, question=question, rules=" ".join(contract.rules), max_words=contract.max_words)
        val, fb = self.llm.chat_json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            task="agent.answer", fallback=lambda: self._extractive(question, hits, tool_results),
            validate=lambda v: isinstance(v, dict) and "answer" in v, temperature=self.defn.temperature, max_tokens=700,
        )
        answer = str(val.get("answer", "")).strip()
        refused = val.get("refused")
        refused = refused if isinstance(refused, bool) else str(refused).lower() == "true"
        valid_ids = {h.chunk.chunk_id for h in hits}
        raw_cites = val.get("citations") or []
        if isinstance(raw_cites, str):
            raw_cites = [raw_cites]
        cites, invalid = [], []
        for c in raw_cites:
            c = str(c).strip().strip("[]")
            (cites if c in valid_ids else invalid).append(c)
        if invalid:
            violations.append(f"invalid citations dropped: {invalid}")
        if not refused and REFUSAL_RX.search(answer) and len(answer) < 320:
            refused = True
            violations.append("refusal language without refused=true (flag corrected)")
        if not refused and not cites and not tool_results:
            violations.append("uncited answer")
        if word_count(answer) > contract.max_words * 1.3:
            violations.append(f"answer longer than {contract.max_words} words")
        if not answer:
            answer, refused = self.defn.refusal_message, True
            violations.append("empty answer")
        return AgentResponse(answer=answer, refused=refused, refusal_reason=str(val.get("refusal_reason", ""))[:300],
                             citations=cites, invalid_citations=invalid, retrieved=retrieved, tool_calls=tool_results,
                             contract_violations=violations, used_fallback=fb)
