"""End-to-end factory run: brief + folder -> tested agent + evidence, written to a run folder."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

from . import console
from .critic import Critic
from .documents import inventory, load_folder
from .evalgen import EvalGenerator, save_cases
from .generator import PROMPT_STYLES, generate_definition
from .groundability import run_guard, schema_chunks
from .intake import build_requirements, collect_answers, generate_questions, requirements_markdown
from .judge import Judge
from .llm import LLMClient
from .optimizer import optimize, tournament
from .report import (eval_set_md, final_report_md, iteration_log_md, scorecard_md, write_json, write_rows)
from .retrieval import BM25Index, chunk_documents
from .schemas import Requirements


def human_checkpoint(req: Requirements, out: Path, approve: str, ask: Callable[[str], str] = input) -> Requirements:
    """approve: auto | prompt. In prompt mode the requester can approve, edit the JSON, or abort."""
    if approve == "auto":
        req.approved_by = "auto (unattended run)"
        return req
    path = out / "requirements.json"
    print("\n" + "=" * 70 + f"\nREQUIREMENTS READY FOR REVIEW: {out / 'requirements.md'}\n" + "=" * 70)
    print(requirements_markdown(req)[:3000])
    while True:
        choice = ask("\nApprove requirements? [y]es / [e]dit JSON then continue / [n]o abort: ").strip().lower() or "y"
        if choice.startswith("y"):
            req.approved_by = "requester (CLI checkpoint)"
            return req
        if choice.startswith("e"):
            editor = os.environ.get("EDITOR")
            if editor:
                subprocess.call([editor, str(path)])
            else:
                ask(f"Edit {path} in any editor, save, then press Enter...")
            try:
                req = Requirements.model_validate_json(path.read_text(encoding="utf-8"))
                req.approved_by = "requester (edited at checkpoint)"
                print("Edited requirements loaded.")
                return req
            except Exception as e:
                print(f"Could not parse edited file: {e}")
        if choice.startswith("n"):
            raise SystemExit("Aborted at human checkpoint.")


def build(brief: str, docs_dir: str | Path, out_dir: str | Path, *, mode: str = "auto", answers_file: str | None = None,
          approve: str = "auto", styles: list[str] | None = None, max_iters: int = 3, budget_tokens: int | None = None,
          eval_target: int = 24, strict_groundability: bool = False, llm: LLMClient | None = None,
          judge_llm: LLMClient | None = None, ask: Callable[[str], str] = input,
          questions: list[dict] | None = None, answers: list[str] | None = None) -> dict:
    """questions/answers: let a UI run the interview itself (answers[i] answers questions[i]; '' = default)."""
    t0 = time.time()
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "definitions").mkdir(parents=True)
    console.set_event_file(out / "events.jsonl")
    llm = llm or LLMClient.from_env("main")
    llm.max_tokens_budget = budget_tokens
    judge_llm = judge_llm or LLMClient.from_env("judge")
    judge_llm.usage = llm.usage  # one budget for the whole run
    judge_llm.max_tokens_budget = budget_tokens
    ok, msg = llm.health_check()
    console.info("setup", f"generator {msg}; judge {judge_llm.describe()}")
    if not ok:
        raise SystemExit(f"LLM backend not reachable: {msg}\nStart Ollama (`ollama serve`) or set FORGE_BACKEND=stub for an offline dry run.")

    (out / "brief.txt").write_text(brief, encoding="utf-8")
    docs = load_folder(docs_dir)
    if not docs:
        raise SystemExit(f"No supported documents in {docs_dir}")
    console.info("setup", f"{len(docs)} documents: " + ", ".join(d.name for d in docs))

    # 1. intake
    if questions is None:
        questions, q_fb = generate_questions(llm, brief, inventory(docs))
        console.info("intake", f"{len(questions)} clarifying question(s){' (fallback)' if q_fb else ''}")
    if answers is not None:
        from .schemas import Clarification
        clar = [Clarification(question=q["question"], why=q.get("why", ""), answer=(a or q["default"]),
                              source="requester" if a else "assumed_default") for q, a in zip(questions, answers)]
    else:
        clar = collect_answers(questions, mode=mode, answers_file=answers_file, ask=ask)
    req, _ = build_requirements(llm, brief, docs, clar)

    # 2. groundability guard (uses a neutral index, independent of the agent's later retrieval config)
    guard_index = BM25Index(chunk_documents(docs, 800, 100) + schema_chunks(docs))
    req = run_guard(llm, guard_index, req)
    write_json(out / "requirements.json", req.model_dump())
    (out / "requirements.md").write_text(requirements_markdown(req), encoding="utf-8")
    if strict_groundability and req.unsupported_topics:
        raise SystemExit("Strict groundability: the brief asks for topics the documents cannot support: "
                         + ", ".join(t.name for t in req.unsupported_topics) + f". See {out / 'requirements.md'}")

    # human checkpoint (stretch)
    req = human_checkpoint(req, out, approve, ask)
    write_json(out / "requirements.json", req.model_dump())
    (out / "requirements.md").write_text(requirements_markdown(req), encoding="utf-8")

    # 3. generator (+ tournament candidates)
    styles = styles or list(PROMPT_STYLES)
    candidates, gen_log = generate_definition(llm, req, docs, styles)
    for c in candidates:
        write_json(out / "definitions" / f"candidate_{c.provenance['prompt_style']}.json", c.model_dump())

    # 4. evals
    eg = EvalGenerator(llm, req, docs, candidates[0])
    cases = eg.generate(eval_target)
    save_cases(cases, out / "eval_set.json")
    (out / "eval_set.md").write_text(eval_set_md(cases), encoding="utf-8")

    # 5. judge + calibration
    judge = Judge(judge_llm)
    calibration = judge.calibrate(cases)
    write_json(out / "judge_calibration.json", calibration)
    console.info("judge", f"calibration agreement {calibration['agreement']} {calibration['by_probe']}")

    # stretch: prompt tournament
    winner, tour = tournament(candidates, docs, cases, llm, judge)
    write_json(out / "tournament.json", tour)

    # 6. critic-optimizer loop
    critic = Critic(llm, scope=req.scope, all_cases=cases)
    opt = optimize(winner, docs, cases, llm, judge, critic, max_iters=max_iters)
    final = opt["final"]
    try:  # repo-relative when possible, so committed runs work on any machine
        docs_ref = os.path.relpath(Path(docs_dir).resolve(), Path.cwd())
        docs_ref = docs_ref if not docs_ref.startswith("..") else str(Path(docs_dir).resolve())
    except ValueError:  # different drive on Windows
        docs_ref = str(Path(docs_dir).resolve())
    final.provenance.update({"docs_dir": docs_ref, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                             "judge_model": judge_llm.describe(), "iterations_run": len(opt["history"]) - 1})

    # 7. artifacts + report
    write_json(out / "agent_definition.json", final.model_dump())
    for h in opt["history"]:
        write_json(out / "definitions" / f"iteration_{h['iteration']}.json", h["definition"])
    write_json(out / "scorecards.json", [{"iteration": h["iteration"], "kept": h.get("kept", True), **h["scorecard"]} for h in opt["history"]])
    (out / "scorecard.md").write_text(scorecard_md(opt["history"]), encoding="utf-8")
    write_json(out / "changelog.json", opt["changelog"])
    (out / "iteration_log.md").write_text(iteration_log_md(opt["changelog"], opt["stop_reason"]), encoding="utf-8")
    write_rows(out / "final_results.jsonl", opt["final_rows"])
    usage = llm.usage.snapshot()
    usage.update({"judge_llm_calls": judge.llm_calls, "judge_overruled": judge.llm_overruled, "budget_tokens": budget_tokens,
                  "wall_seconds": round(time.time() - t0, 1), "generation_log": gen_log})
    write_json(out / "usage.json", usage)
    (out / "report.md").write_text(final_report_md(req, final, cases, opt, tour, calibration, usage, dict(eg.stats),
                                                   llm.describe(), judge_llm.describe()), encoding="utf-8")
    sc = opt.get("final_scorecard") or opt["history"][-1]["scorecard"]
    console.info("done", f"{final.name}: {sc['pass_rate']:.0%} overall, holdout {sc['holdout_pass_rate']:.0%} -> {out}/report.md "
                 f"({usage['wall_seconds']}s, {usage['total_tokens']} tokens)")
    console.set_event_file(None)
    return {"out": str(out), "scorecard": sc, "definition": final, "requirements": req, "cases": cases}
