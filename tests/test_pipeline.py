import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm import FakeLLM  # noqa: E402
from forgeai.llm import LLMClient  # noqa: E402
from forgeai.pipeline import build  # noqa: E402


def _run(demo, tmp, llm, judge):
    brief = (ROOT / "demos" / demo / "brief.txt").read_text()
    return build(brief, ROOT / "demos" / demo / "docs", tmp / demo, answers_file=str(ROOT / "demos" / demo / "requester_answers.json"),
                 llm=llm, judge_llm=judge, max_iters=2)


def test_fake_llm_paths_hr(tmp_path):
    llm, judge = FakeLLM(), FakeLLM(malformed_every=0)
    res = _run("hr_policy", tmp_path, llm, judge)
    out = Path(res["out"])
    req = json.loads((out / "requirements.json").read_text())
    # groundability: the fake model claims TDS is supported with an invented quote -> must be caught
    assert any("tax" in t["name"].lower() for t in req["unsupported_topics"]), req["unsupported_topics"]
    d = json.loads((out / "agent_definition.json").read_text())
    names = [t["name"] for t in d["tools"]]
    assert "weather" not in names, "tool gate must reject the LLM's weather enthusiasm for HR"
    assert "csv_lookup" not in names  # no table in HR docs
    # leaked critic rule ("24 days") must never enter the agent
    assert not any("24" in r for r in d["learned_rules"]), d["learned_rules"]
    cases = json.loads((out / "eval_set.json").read_text())
    assert len(cases) >= 20
    for c in cases:
        assert "a fact that is not in the passage at all" not in c["key_facts"]
    usage = json.loads((out / "usage.json").read_text())
    assert usage["json_failures"] > 0  # malformed outputs happened and were handled
    for f in ("report.md", "scorecard.md", "iteration_log.md", "eval_set.md", "requirements.md", "tournament.json", "judge_calibration.json"):
        assert (out / f).exists(), f


def test_fake_llm_paths_spares(tmp_path):
    res = _run("ship_spares", tmp_path, FakeLLM(), FakeLLM(malformed_every=0))
    d = json.loads((Path(res["out"]) / "agent_definition.json").read_text())
    names = {t["name"] for t in d["tools"]}
    assert names == {"csv_lookup", "calculator"}, names
    rows = [json.loads(l) for l in (Path(res["out"]) / "final_results.jsonl").read_text().splitlines()]
    for r in rows:
        for tc in r["tool_calls"]:
            assert tc["tool"] in names  # attempted weather call must be blocked
        assert "fake#c99" not in r["citations"]  # invalid citations dropped


def test_stub_end_to_end(tmp_path):
    res = _run("ship_spares", tmp_path, LLMClient(backend="stub"), LLMClient(backend="stub"))
    assert res["scorecard"]["total"] >= 20


def test_judge_rejects_unverified_llm_yes():
    from forgeai.judge import Judge
    j = Judge(FakeLLM(malformed_every=0))  # fake judge always says "yes" with an invented span
    hit, method = j.fact_hit("employees must notify their manager before noon", "Staff should tell the boss early, ideally notify their manager.")
    assert not hit and method == "llm_rejected_unverified_span"
    assert j.llm_overruled == 1


def test_pairwise_position_bias_becomes_tie():
    from forgeai.judge import Judge
    j = Judge(FakeLLM(malformed_every=0))  # fake always prefers position 1
    assert j.pairwise("q", ["f"], "answer A", "answer B") == "tie"


def test_scope_guard_refuses_flagged_gap_but_answers_normal_questions(tmp_path):
    from forgeai.agent_runtime import Agent
    res = _run("hr_policy", tmp_path, LLMClient(backend="stub"), LLMClient(backend="stub"))
    agent = Agent(res["definition"], ROOT / "demos" / "hr_policy" / "docs", LLMClient(backend="stub"))
    assert agent.answer("How is TDS calculated on my salary?").refused
    r = agent.answer("How many days of sick leave do I get per year?")
    assert not r.refused and "12" in r.answer
