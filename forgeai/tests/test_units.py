import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forgeai.jsonutil import extract_json  # noqa: E402
from forgeai.textutil import fact_in_text, numbers, quote_in_text, unsupported_numbers  # noqa: E402
from forgeai.tools import calculator, csv_lookup  # noqa: E402


def test_extract_json_repairs():
    assert extract_json("```json\n{\"a\": 1,}\n```") == {"a": 1}
    assert extract_json("blah {'a': True} blah") == {"a": True}
    assert extract_json('{"items": [1,2]}', expect=list) == [1, 2]


def test_numbers_and_facts():
    assert numbers("USD 1,234.50 and 12 days") == {"1234.5", "12"}
    assert fact_in_text("24 days of paid annual leave", "You get 24 days annual leave, paid.")[0]
    assert not fact_in_text("24 days of paid annual leave", "You get 21 days of paid annual leave.")[0]
    assert unsupported_numbers("It costs USD 950", "price 952.27") == {"950"}
    assert quote_in_text("must give 60 days' notice", "Confirmed employees must give 60 days' notice of resignation")
    assert not quote_in_text("must give 90 days notice period always", "Confirmed employees must give 60 days' notice")


def test_calculator_safe():
    assert calculator("3 x 952.27")["result"] == 2856.81
    assert calculator("max(2, 5) * 2")["result"] == 10
    assert "error" in calculator("__import__('os').system('ls')")


def test_csv_lookup():
    from forgeai.documents import load_folder
    docs = load_folder(Path(__file__).resolve().parent.parent / "demos" / "ship_spares" / "docs")
    r = csv_lookup(query="ME-0111", docs=docs)
    assert r["matches"][0]["part_no"] == "ME-0111"


def test_groundability_key_terms_and_table_schema():
    """Regressions found on the first real Kaggle run (qwen2.5:7b)."""
    from forgeai.documents import load_folder
    from forgeai.groundability import check_topic, schema_chunks
    from forgeai.llm import LLMClient
    from forgeai.retrieval import BM25Index, chunk_documents
    from forgeai.schemas import Topic
    root = Path(__file__).resolve().parent.parent / "demos"
    stub = LLMClient(backend="stub")
    hr = load_folder(root / "hr_policy" / "docs")
    idx = BM25Index(chunk_documents(hr, 800, 100) + schema_chunks(hr))
    # the docs mention *travel* insurance only: health insurance must not pass as "partial"
    assert check_topic(stub, idx, Topic(name="Health Insurance")).groundability == "unsupported"
    assert check_topic(stub, idx, Topic(name="Working Hours")).groundability == "supported"
    sp = load_folder(root / "ship_spares" / "docs")
    idx = BM25Index(chunk_documents(sp, 800, 100) + schema_chunks(sp))
    # catalogue rows ARE part details: must not be flagged as a gap
    assert check_topic(stub, idx, Topic(name="Part Details")).groundability != "unsupported"
    # second real run: "Approval Rules" was flagged because "rules" stems to "rul" (generic list wasn't stemmed)
    assert check_topic(stub, idx, Topic(name="Approval Rules")).groundability != "unsupported"
    assert check_topic(stub, idx, Topic(name="Quotation Requirements")).groundability != "unsupported"
