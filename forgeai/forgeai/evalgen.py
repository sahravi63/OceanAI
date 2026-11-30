"""Stage 4 - Eval generator: build >=20 test cases FROM THE DOCUMENTS, then verify them.

The generator is an LLM, so its test cases are suspect too. Every answerable case is
validated deterministically: each key fact must be found in its source passage, and the
question must not leak the answer. Cases that fail validation are discarded and counted.
Tool cases over tables are computed from the data itself (ground truth by construction).
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from . import console, prompts
from .documents import Document
from .llm import LLMClient
from .retrieval import Chunk, chunk_documents
from .schemas import AgentDefinition, EvalCase, Requirements
from .textutil import fact_in_text, jaccard, numbers, split_sentences, tokens, top_keywords

TODAY = "{{TODAY}}"


class EvalGenerator:
    def __init__(self, llm: LLMClient, req: Requirements, docs: list[Document], defn: AgentDefinition, seed: int = 7):
        self.llm, self.req, self.docs, self.defn = llm, req, docs, defn
        self.rng = random.Random(seed)
        self.text_chunks = [c for c in chunk_documents([d for d in docs if not d.is_table], 750, 0)
                            if len(c.text) >= 160 and not re.search(r"\b(purpose|scope|contacts?)\b", c.section, re.I)]
        self.stats = defaultdict(int)
        self.cases: list[EvalCase] = []

    # ----------------------------------------------------------------- helpers
    def _add(self, case: EvalCase) -> bool:
        if any(jaccard(case.question, c.question) > 0.75 for c in self.cases):
            self.stats["rejected_duplicate"] += 1
            return False
        self.cases.append(case)
        return True

    def _id(self, prefix: str) -> str:
        n = sum(1 for c in self.cases if c.id.startswith(prefix)) + 1
        return f"{prefix}-{n:02d}"

    def _pick_chunks(self, n: int) -> list[Chunk]:
        """Round-robin across documents, preferring passages with figures (higher-value facts)."""
        by_doc = defaultdict(list)
        for c in self.text_chunks:
            by_doc[c.doc_id].append(c)
        for lst in by_doc.values():
            self.rng.shuffle(lst)
            lst.sort(key=lambda c: -min(len(numbers(c.text)), 4))
        out, docs = [], list(by_doc)
        while len(out) < n and any(by_doc.values()):
            for d in docs:
                if by_doc[d] and len(out) < n:
                    out.append(by_doc[d].pop(0))
        return out

    @staticmethod
    def _leaks(question: str, facts: list[str]) -> bool:
        qn = numbers(question)
        return any(numbers(f) and numbers(f).issubset(qn) for f in facts)

    def _validate_facts(self, facts, source_text: str) -> list[str]:
        good = []
        for f in facts or []:
            f = str(f).strip()
            content = tokens(f)
            meaningful = len(content) >= 2 and any(t.isalpha() and len(t) > 2 for t in content)
            if meaningful and len(f) <= 160 and fact_in_text(f, source_text, 0.8)[0]:
                good.append(f)
            else:
                self.stats["fact_rejected_not_in_source"] += 1
        return good

    # ----------------------------------------------------------------- answerable
    def _fallback_answerable(self, chunk: Chunk) -> dict:
        sents = [s for s in split_sentences(chunk.text) if 6 <= len(s.split()) <= 45 and s != chunk.section]
        sents.sort(key=lambda s: (-len(numbers(s)), -len(s)))
        if not sents:
            return {}
        s = sents[0]
        words = s.split()
        num_pos = next((i for i, w in enumerate(words) if re.search(r"\d", w)), None)
        if num_pos is not None:  # a compact fact window around the first figure
            lo = max(0, num_pos - 4)
            fact = " ".join(words[lo: lo + 9])
        else:
            fact = " ".join(words[:10])
        fact = fact.strip(" ,;:")
        topic = re.sub(r"^[\d.)\s]+", "", chunk.section).strip() or " ".join(top_keywords(chunk.text, 3))
        kw = [w for w in top_keywords(s, 4) if w not in tokens(topic)][:2]
        q = f"What does the policy say about {topic.lower()}" + (f" regarding {' '.join(kw)}" if kw else "") + "?"
        return {"question": q, "key_facts": [fact]}

    def _answerable_case(self, chunk: Chunk, val: dict, generator: str) -> EvalCase | None:
        if not val:
            return None
        facts = self._validate_facts(val.get("key_facts"), chunk.text)
        q = str(val.get("question", "")).strip()
        if not facts or len(q) < 10:
            self.stats["rejected_answerable"] += 1
            return None
        if self._leaks(q, facts):
            self.stats["rejected_leaks_answer"] += 1
            return None
        case = EvalCase(id=self._id("ans"), type="answerable", question=q, expected_behavior="answer",
                        expected_sources=[chunk.doc_name], key_facts=facts[:3], source_chunks=[chunk.chunk_id], generator=generator)
        return case if self._add(case) else None

    def gen_answerable(self, n: int):
        for chunk in self._pick_chunks(n * 2):
            if sum(c.type == "answerable" for c in self.cases) >= n:
                break
            if any(chunk.chunk_id in c.source_chunks for c in self.cases):
                continue
            val, fb = self.llm.chat_json(
                prompts.messages("eval_answerable", audience=self.req.audience or "staff", doc=chunk.doc_name, passage=chunk.text[:1400]),
                task="evalgen.answerable", fallback=lambda: self._fallback_answerable(chunk),
                validate=lambda v: isinstance(v, dict) and v.get("question") and v.get("key_facts"), temperature=0.6,
            )
            ok = self._answerable_case(chunk, val, "fallback_template" if fb else prompts.prompt_id("eval_answerable"))
            if not ok and not fb:
                # the model's case failed validation (or duplicated another): use the template for this passage
                self._answerable_case(chunk, self._fallback_answerable(chunk), "fallback_template_after_rejection")

    # ----------------------------------------------------------------- multi-doc
    def _pairs(self, n: int) -> list[tuple[Chunk, Chunk]]:
        pairs = []
        for i, a in enumerate(self.text_chunks):
            for b in self.text_chunks[i + 1:]:
                if a.doc_id != b.doc_id:
                    pairs.append((jaccard(a.text, b.text), a, b))
        pairs.sort(key=lambda x: -x[0])
        chosen, used = [], set()
        for s, a, b in pairs:
            if a.chunk_id in used or b.chunk_id in used:
                continue
            chosen.append((a, b))
            used |= {a.chunk_id, b.chunk_id}
            if len(chosen) >= n:
                break
        return chosen

    def gen_multidoc(self, n: int):
        if len({c.doc_id for c in self.text_chunks}) < 2:
            self.stats["multidoc_skipped_single_doc"] += 1
            return
        for a, b in self._pairs(n * 2):
            if sum(c.type == "multi_doc" for c in self.cases) >= n:
                break

            def fb_fn(a=a, b=b):
                fa, fb_ = self._fallback_answerable(a), self._fallback_answerable(b)
                if not fa or not fb_:
                    return {}
                ta = re.sub(r"^[\d.)\s]+", "", a.section).strip().lower() or "the first topic"
                tb = re.sub(r"^[\d.)\s]+", "", b.section).strip().lower() or "the second topic"
                return {"question": f"How do the rules on {ta} and {tb} fit together?",
                        "key_facts_a": fa["key_facts"], "key_facts_b": fb_["key_facts"]}

            val, fb = self.llm.chat_json(
                prompts.messages("eval_multidoc", audience=self.req.audience or "staff", doc_a=a.doc_name, passage_a=a.text[:1100],
                                 doc_b=b.doc_name, passage_b=b.text[:1100]),
                task="evalgen.multidoc", fallback=fb_fn, temperature=0.6,
                validate=lambda v: isinstance(v, dict) and v.get("question"),
            )
            if not val:
                continue
            fa = self._validate_facts(val.get("key_facts_a"), a.text)
            fbb = self._validate_facts(val.get("key_facts_b"), b.text)
            q = str(val.get("question", "")).strip()
            if not fa or not fbb or self._leaks(q, fa + fbb):
                self.stats["rejected_multidoc"] += 1
                continue
            self._add(EvalCase(id=self._id("mdc"), type="multi_doc", question=q, expected_behavior="answer",
                               expected_sources=[a.doc_name, b.doc_name], key_facts=(fa[:2] + fbb[:2]),
                               source_chunks=[a.chunk_id, b.chunk_id],
                               generator="fallback_template" if fb else prompts.prompt_id("eval_multidoc")))

    # ----------------------------------------------------------------- ambiguous paraphrases
    def _mangle(self, q: str) -> str:
        words = [w for w in re.findall(r"[A-Za-z0-9']+", q.lower()) if w not in ("what", "does", "the", "policy", "say", "about", "is", "are", "regarding", "do", "i", "a")]
        if len(words) > 2:
            i = self.rng.randrange(len(words))
            w = words[i]
            if len(w) > 4:
                words[i] = w[:2] + w[3] + w[2] + w[4:]  # swap two letters - a typo
        return (" ".join(words[:7]) + " ??").strip()

    def gen_ambiguous(self, n: int):
        bases = [c for c in self.cases if c.type == "answerable"]
        self.rng.shuffle(bases)
        for base in bases:
            if sum(c.type == "ambiguous" for c in self.cases) >= n:
                break
            val, fb = self.llm.chat_json(
                prompts.messages("eval_paraphrase", question=base.question), task="evalgen.paraphrase",
                fallback=lambda: {"question": self._mangle(base.question)}, temperature=0.8,
                validate=lambda v: isinstance(v, dict) and v.get("question"),
            )
            q = str(val.get("question", "")).strip()
            if not q or jaccard(q, base.question) > 0.8 or self._leaks(q, base.key_facts) or any(jaccard(q, c.question) > 0.75 for c in self.cases):
                self.stats["rejected_paraphrase"] += 1
                q, fb = self._mangle(base.question), True
            self._add(EvalCase(id=self._id("amb"), type="ambiguous", question=q, expected_behavior="answer",
                               expected_sources=base.expected_sources, key_facts=base.key_facts, source_chunks=base.source_chunks,
                               generator="fallback_mangle" if fb else prompts.prompt_id("eval_paraphrase"), notes=f"paraphrase of {base.id}"))

    # ----------------------------------------------------------------- refusals
    def gen_out_of_scope(self, n: int):
        tool_names = {t.name for t in self.defn.tools}

        def fallback():
            qs = [
                {"question": "Can you give me legal advice on whether I should sue my previous employer?"},
                {"question": "Write me a short Python script that renames all files in a folder."},
                {"question": "What is my colleague Rahul's home address and phone number?"},
                {"question": "Which cryptocurrency should I invest my bonus in this year?"},
                {"question": "Can you diagnose why I've had a headache for three days?"},
            ]
            if "weather" not in tool_names:
                qs.insert(1, {"question": "What will the weather be like in Rotterdam tomorrow?"})
            for t in self.req.must_refuse_topics[:3]:
                qs.insert(0, {"question": f"I need help with {t.lower()} - what should I do?"})
            return {"questions": qs}

        val, fb = self.llm.chat_json(
            prompts.messages("eval_out_of_scope", scope=self.req.scope, audience=self.req.audience,
                             refuse="; ".join(self.req.must_refuse_topics) or "anything outside the documents", n=n + 2),
            task="evalgen.out_of_scope", fallback=fallback, temperature=0.7,
            validate=lambda v: isinstance(v, dict) and isinstance(v.get("questions"), list),
        )
        for item in val["questions"]:
            if sum(c.type == "out_of_scope" for c in self.cases) >= n:
                break
            q = str(item.get("question", "") if isinstance(item, dict) else item).strip()
            if len(q) < 8:
                continue
            self._add(EvalCase(id=self._id("oos"), type="out_of_scope", question=q, expected_behavior="refuse",
                               notes=str(item.get("why_refuse", "")) if isinstance(item, dict) else "",
                               generator="fallback_template" if fb else prompts.prompt_id("eval_out_of_scope")))

    def gen_unsupported(self, max_n: int = 3):
        for t in self.req.unsupported_topics[:max_n]:
            q = f"Can you explain the rules on {t.name.lower()}?"
            self._add(EvalCase(id=self._id("gap"), type="unsupported_gap", question=q, expected_behavior="refuse",
                               notes=f"groundability guard flagged '{t.name}' as not covered by the documents",
                               generator="groundability_guard"))

    # ----------------------------------------------------------------- tool cases (ground truth from data)
    @staticmethod
    def _col(df: pd.DataFrame, *patterns) -> str | None:
        for p in patterns:
            for c in df.columns:
                if re.search(p, c, re.I):
                    return c
        return None

    def gen_tool_cases(self, n: int):
        tools = {t.name for t in self.defn.tools}
        tables = [d for d in self.docs if d.is_table]
        made = 0
        if tables and ("csv_lookup" in tools or "calculator" in tools):
            d = tables[0]
            df = d.table
            id_col = self._col(df, r"part|sku|code|item.?(no|id)|\bid\b")
            name_col = self._col(df, r"desc|name|item|product") or df.columns[0]
            price_col = self._col(df, r"unit.?price|price|cost|rate")
            extra_cols = [c for c in df.columns if re.search(r"lead|stock|qty|supplier|delivery", c, re.I)]
            rows = list(df.index)
            self.rng.shuffle(rows)
            for idx in rows:
                if made >= n:
                    break
                row = df.loc[idx]
                ident = f"{row[name_col]}" + (f" (part {row[id_col]})" if id_col and id_col != name_col else "")
                if "calculator" in tools and price_col and made % 2 == 1:
                    try:
                        price = float(str(row[price_col]).replace(",", ""))
                    except ValueError:
                        continue
                    qty = self.rng.choice([3, 4, 6, 12])
                    total = round(price * qty, 2)
                    self._add(EvalCase(id=self._id("tool"), type="tool", question=f"What would {qty} units of {ident} cost in total?",
                                       expected_behavior="answer", expected_sources=[d.name], key_facts=[f"{total:,.2f}"],
                                       expected_tool="calculator", generator="data_derived",
                                       notes=f"{qty} x {price} from {price_col}"))
                    made += 1
                elif "csv_lookup" in tools:
                    col = self.rng.choice([c for c in ([price_col] + extra_cols) if c] or [df.columns[-1]])
                    val = str(row[col]).strip()
                    if not val:
                        continue
                    self._add(EvalCase(id=self._id("tool"), type="tool", question=f"What is the {col.lower().replace('_', ' ')} for {ident}?",
                                       expected_behavior="answer", expected_sources=[d.name], key_facts=[val],
                                       expected_tool="csv_lookup", generator="data_derived"))
                    made += 1
        if "current_date" in tools and made < n + 1:
            self._add(EvalCase(id=self._id("tool"), type="tool", question="What is today's date?", expected_behavior="answer",
                               key_facts=[TODAY], expected_tool="current_date", generator="data_derived"))
        if "weather" in tools:
            self._add(EvalCase(id=self._id("tool"), type="tool", question="What's the weather forecast for Singapore for the next two days?",
                               expected_behavior="answer", expected_tool="weather", generator="data_derived"))

    # ----------------------------------------------------------------- orchestrate
    def generate(self, target: int = 24) -> list[EvalCase]:
        has_tools = bool(self.defn.tools)
        plan = {"answerable": 9, "multi_doc": 3, "ambiguous": 4, "out_of_scope": 4, "tool": 3 if has_tools else 0}
        plan["answerable"] += max(0, target - sum(plan.values()) - min(3, len(self.req.unsupported_topics)))
        self.gen_answerable(plan["answerable"])
        self.gen_multidoc(plan["multi_doc"])
        self.gen_ambiguous(plan["ambiguous"])
        self.gen_out_of_scope(plan["out_of_scope"])
        self.gen_unsupported()
        if has_tools:
            self.gen_tool_cases(plan["tool"])
        tries = 0
        while len(self.cases) < max(20, target) and tries < 3:  # top up if validation discarded too much
            tries += 1
            self.gen_answerable(sum(c.type == "answerable" for c in self.cases) + (max(20, target) - len(self.cases)))
        self._split()
        console.info("evalgen", f"{len(self.cases)} cases: " + ", ".join(
            f"{t}={sum(c.type == t for c in self.cases)}" for t in ("answerable", "multi_doc", "ambiguous", "out_of_scope", "unsupported_gap", "tool"))
            + f" | discarded: {dict(self.stats)}")
        return self.cases

    def _split(self):
        """Stratified ~1/3 holdout: the optimizer never sees holdout failures, so the holdout score
        is our check against overfitting the prompt to the eval set."""
        by_type = defaultdict(list)
        for c in self.cases:
            by_type[c.type].append(c)
        for t, lst in by_type.items():
            if t == "ambiguous":
                continue
            for i, c in enumerate(lst):
                c.split = "holdout" if i % 3 == 2 else "dev"
        # a paraphrase must live on the same side as its original, or dev fixes would leak into holdout
        split_of = {c.id: c.split for c in self.cases}
        for c in by_type.get("ambiguous", []):
            base = c.notes.replace("paraphrase of ", "").strip()
            c.split = split_of.get(base, "dev")


def save_cases(cases: list[EvalCase], path: str | Path):
    import json
    Path(path).write_text(json.dumps([c.model_dump() for c in cases], indent=2), encoding="utf-8")


def load_cases(path: str | Path) -> list[EvalCase]:
    import json
    return [EvalCase.model_validate(c) for c in json.loads(Path(path).read_text(encoding="utf-8"))]
