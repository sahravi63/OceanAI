"""Load a document folder (PDF / TXT / MD / CSV / DOCX) and build an inventory."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .textutil import top_keywords

SUPPORTED = {".pdf", ".txt", ".md", ".csv", ".docx", ".tsv"}


@dataclass
class Document:
    doc_id: str
    name: str
    path: str
    kind: str
    text: str
    pages: list[str] = field(default_factory=list)
    table: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def is_table(self) -> bool:
        return self.table is not None


def _read_pdf(path: Path) -> tuple[str, list[str], list[str]]:
    from pypdf import PdfReader

    warnings = []
    reader = PdfReader(str(path))
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception as e:  # pragma: no cover
            pages.append("")
            warnings.append(f"page extraction failed: {e}")
    text = "\n\n".join(pages)
    if len(text.strip()) < 50:
        warnings.append("almost no extractable text (scanned PDF?) - OCR not supported")
    return text, pages, warnings


def _read_docx(path: Path) -> tuple[str, list[str]]:
    try:
        import docx  # python-docx
    except ImportError:
        return "", ["python-docx not installed; DOCX skipped"]
    d = docx.Document(str(path))
    return "\n".join(p.text for p in d.paragraphs), []


def _table_text(df: pd.DataFrame, max_rows: int = 2000) -> str:
    lines = []
    for _, row in df.head(max_rows).iterrows():
        lines.append("; ".join(f"{c}: {row[c]}" for c in df.columns if str(row[c]) not in ("", "nan")))
    return "\n".join(lines)


def load_folder(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(folder)
    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        rel = str(path.relative_to(folder))
        doc_id = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")[:40] or "doc"
        if any(d.doc_id == doc_id for d in docs):
            doc_id += "_" + hashlib.md5(rel.encode()).hexdigest()[:4]
        warnings: list[str] = []
        table = None
        pages: list[str] = []
        if ext == ".pdf":
            text, pages, warnings = _read_pdf(path)
        elif ext in (".csv", ".tsv"):
            table = pd.read_csv(path, sep="\t" if ext == ".tsv" else ",", dtype=str, keep_default_na=False)
            table.columns = [str(c).strip() for c in table.columns]
            text = _table_text(table)
        elif ext == ".docx":
            text, warnings = _read_docx(path)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            Document(doc_id=doc_id, name=rel, path=str(path), kind=ext.lstrip("."), text=text,
                     pages=pages, table=table, warnings=warnings)
        )
    return docs


_HEADING = re.compile(r"^\s*(?:(?:section|part|chapter)\s+)?(\d+(?:\.\d+)*[.)]?|[A-Z][.)])?\s*([A-Z][A-Za-z0-9 ,&/()'\-]{2,70})\s*$")


def detect_headings(text: str, limit: int = 40) -> list[str]:
    heads = []
    for line in text.splitlines():
        s = line.strip()
        if not s or len(s) > 75 or s.endswith((".", ",", ";")) and not re.match(r"^\d", s):
            continue
        m = _HEADING.match(s)
        if not m:
            continue
        words = m.group(2).split()
        if len(words) > 9:
            continue
        capish = sum(1 for w in words if w[:1].isupper() or not w.isalpha())
        if m.group(1) or capish >= max(1, len(words) - 1) or s.isupper():
            heads.append(s)
    seen, out = set(), []
    for h in heads:
        if h.lower() not in seen:
            seen.add(h.lower())
            out.append(h)
    return out[:limit]


def fingerprint(docs: list[Document]) -> str:
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda d: d.name):
        h.update(d.name.encode())
        h.update(d.text.encode(errors="ignore"))
    return h.hexdigest()[:16]


def inventory(docs: list[Document]) -> list[dict]:
    inv = []
    for d in docs:
        item = {
            "doc_id": d.doc_id,
            "name": d.name,
            "kind": d.kind,
            "chars": len(d.text),
            "pages": len(d.pages) or None,
            "keywords": top_keywords(d.text, 12),
            "warnings": d.warnings,
        }
        if d.is_table:
            item["columns"] = list(d.table.columns)
            item["rows"] = int(len(d.table))
            item["sample_rows"] = d.table.head(3).to_dict(orient="records")
            numeric = []
            for c in d.table.columns:
                vals = pd.to_numeric(d.table[c].str.replace(",", ""), errors="coerce")
                if vals.notna().mean() > 0.8:
                    numeric.append(c)
            item["numeric_columns"] = numeric
        else:
            item["headings"] = detect_headings(d.text, 25)
        inv.append(item)
    return inv


def inventory_text(inv: list[dict], max_chars: int = 3500) -> str:
    """Compact human/LLM readable inventory."""
    lines = []
    for it in inv:
        if "columns" in it:
            lines.append(
                f"- {it['name']} (CSV table, {it['rows']} rows) columns: {', '.join(it['columns'])}; "
                f"numeric: {', '.join(it.get('numeric_columns', [])) or 'none'}"
            )
        else:
            heads = "; ".join(it.get("headings", [])[:15])
            lines.append(f"- {it['name']} ({it['kind'].upper()}, {it['chars']} chars) sections: {heads or 'n/a'}")
    s = "\n".join(lines)
    return s[:max_chars]
