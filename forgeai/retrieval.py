"""Chunking + BM25 retrieval (dependency-free, deterministic, explainable).

Every knob here is part of the agent definition (`RetrievalConfig`) so the
optimizer can make *targeted* retrieval fixes: top_k, chunk size, synonyms
(query expansion learned from retrieval misses), min_score refusal threshold.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .documents import Document, detect_headings
from .textutil import tokens


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    text: str
    section: str = ""
    meta: dict = field(default_factory=dict)

    def label(self) -> str:
        sec = f" > {self.section}" if self.section else ""
        return f"{self.doc_name}{sec}"


def _paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) <= 2:  # PDF extraction often loses blank lines - fall back to lines
        paras = [l.strip() for l in text.splitlines() if l.strip()]
    return paras


def chunk_document(doc: Document, chunk_size: int = 900, overlap: int = 150, rows_per_chunk: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    if doc.is_table:
        df = doc.table
        cols = list(df.columns)
        for start in range(0, len(df), rows_per_chunk):
            rows = df.iloc[start : start + rows_per_chunk]
            lines = ["; ".join(f"{c}: {r[c]}" for c in cols if str(r[c]) not in ("", "nan")) for _, r in rows.iterrows()]
            chunks.append(
                Chunk(f"{doc.doc_id}#r{start + 1}", doc.doc_id, doc.name, "\n".join(lines),
                      section=f"rows {start + 1}-{start + len(rows)}", meta={"row": start + 1})
            )
        return chunks

    headings = set(h.strip() for h in detect_headings(doc.text, 200))
    section = ""
    buf: list[str] = []
    buf_section = ""
    n = 0

    def flush():
        nonlocal buf, n
        body = "\n".join(buf).strip()
        if len(body) > 20:
            n += 1
            chunks.append(Chunk(f"{doc.doc_id}#c{n}", doc.doc_id, doc.name, body, section=buf_section))
        if overlap > 0 and body:
            tail = body[-overlap:]
            cut = tail.find(" ")
            buf = [tail[cut + 1 :]] if cut != -1 else []
        else:
            buf = []

    for para in _paragraphs(doc.text):
        if para in headings:
            # a new section starts: close current chunk so chunks don't straddle sections
            if sum(len(b) for b in buf) > overlap + 40:
                flush()
                buf = []
            section = para
            buf_section = section
            buf.append(para)
            continue
        if not buf:
            buf_section = section
        if sum(len(b) for b in buf) + len(para) > chunk_size and buf:
            flush()
            buf_section = section
        # very long paragraph: hard-split
        while len(para) > chunk_size * 1.5:
            cut = para.rfind(". ", 0, chunk_size)
            cut = cut + 1 if cut > chunk_size // 3 else chunk_size
            buf.append(para[:cut])
            flush()
            buf_section = section
            para = para[cut:].strip()
        buf.append(para)
    if buf:
        body = "\n".join(buf).strip()
        if len(body) > 20 and (not chunks or body not in chunks[-1].text):
            n += 1
            chunks.append(Chunk(f"{doc.doc_id}#c{n}", doc.doc_id, doc.name, body, section=buf_section))
    return chunks


def chunk_documents(docs: list[Document], chunk_size=900, overlap=150, rows_per_chunk=1) -> list[Chunk]:
    out = []
    for d in docs:
        out.extend(chunk_document(d, chunk_size, overlap, rows_per_chunk))
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float  # raw bm25
    coverage: float  # idf-weighted share of query terms matched, 0..1


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75, synonyms: dict | None = None):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.synonyms = {self._norm(k): [self._norm(x) for x in v] for k, v in (synonyms or {}).items()}
        self.docs_tokens = [tokens(f"{c.section} {c.doc_name} {c.text}") for c in chunks]
        self.tf = [Counter(t) for t in self.docs_tokens]
        self.dl = [len(t) for t in self.docs_tokens]
        self.avgdl = sum(self.dl) / max(1, len(self.dl))
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        N = max(1, len(chunks))
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        # words the corpus has never seen are the MOST informative part of a query ("payroll tax"
        # in an HR corpus without tax content) - they must count fully against coverage
        self.unseen_idf = math.log(1 + (N + 0.5) / 0.5)

    @staticmethod
    def _norm(s: str) -> str:
        return " ".join(tokens(s))

    def expand(self, q_tokens: list[str]) -> list[str]:
        out = list(q_tokens)
        joined = " ".join(q_tokens)
        for k, vals in self.synonyms.items():
            if k and (k in q_tokens or (" " in k and k in joined)):
                for v in vals:
                    out.extend(v.split())
        return out

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.expand(tokens(query))
        if not q:
            return []
        qset = set(q)
        q_idf_total = sum(self.idf.get(t, self.unseen_idf) for t in qset) or 1.0
        hits = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            matched = 0.0
            for t in qset:
                f = tf.get(t)
                if not f:
                    continue
                idf = self.idf.get(t, 0.0)
                matched += idf
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
            if s > 0:
                hits.append(Hit(self.chunks[i], s, matched / q_idf_total))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def find_chunks_containing(self, text: str, k: int = 3) -> list[Hit]:
        """Used by the critic: where in the corpus does an expected fact actually live?"""
        return self.search(text, k)
