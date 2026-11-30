"""ForgeAI command line.

  python -m forgeai build   --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out runs/hr_policy
  python -m forgeai chat    runs/hr_policy
  python -m forgeai ask     runs/hr_policy "How many days of annual leave do I get?"
  python -m forgeai eval    --definition runs/hr_policy/agent_definition.json --evals runs/hr_policy/eval_set.json --docs demos/hr_policy/docs
  python -m forgeai regress --run runs/hr_policy --docs demos/hr_policy/docs_v2 --out runs/hr_policy_regression
  python -m forgeai compare --a runs/hr_policy/agent_definition.json --b baselines/hr_human.json --docs ... --evals ... --out compare.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _load_dotenv():
    p = Path(".env")
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _docs_for(run: Path, override: str | None) -> str:
    if override:
        return override
    d = json.loads((run / "agent_definition.json").read_text(encoding="utf-8"))
    path = d.get("provenance", {}).get("docs_dir")
    if path and Path(path).exists():
        return path
    raise SystemExit("Pass --docs: the run's original document folder was not found.")


def cmd_build(a):
    from .pipeline import build
    brief = Path(a.brief).read_text(encoding="utf-8") if Path(a.brief).exists() else a.brief
    mode = "interactive" if a.interactive else "auto"
    build(brief, a.docs, a.out, mode=mode, answers_file=a.answers, approve="prompt" if a.checkpoint else "auto",
          styles=a.styles.split(",") if a.styles else None, max_iters=a.max_iters, budget_tokens=a.budget,
          eval_target=a.n_evals, strict_groundability=a.strict)


def _agent(run: str, docs: str | None):
    from .agent_runtime import Agent
    from .llm import LLMClient
    p = Path(run)
    defn = p / "agent_definition.json" if p.is_dir() else p
    folder = p if p.is_dir() else p.parent
    return Agent.from_files(defn, _docs_for(folder, docs), LLMClient.from_env("main"))


def _print_resp(r, verbose: bool):
    print(f"\n{r.answer}")
    if r.citations:
        print(f"  sources: {', '.join(r.citations)}")
    if r.tool_calls:
        for tc in r.tool_calls:
            print(f"  tool {tc['tool']}({json.dumps(tc['args'])}) -> {json.dumps(tc['result'], default=str)[:200]}")
    if r.refused:
        print(f"  [refused: {r.refusal_reason}]")
    if verbose:
        print(f"  retrieved: {[(x['chunk_id'], x['coverage']) for x in r.retrieved]}")
        if r.contract_violations:
            print(f"  contract violations: {r.contract_violations}")


def cmd_chat(a):
    agent = _agent(a.run, a.docs)
    d = agent.defn
    print(f"== {d.name} (v{d.version}) ==\n{d.description}\nTools: {[t.name for t in d.tools] or 'none'} | "
          f"{len(agent.chunks)} chunks from {len(agent.docs)} docs. Type 'exit' to quit, ':v' to toggle debug.")
    history, verbose = [], a.verbose
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("exit", "quit", ":q"):
            break
        if q == ":v":
            verbose = not verbose
            continue
        if not q:
            continue
        r = agent.answer(q, history)
        _print_resp(r, verbose)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.answer}]


def cmd_ask(a):
    agent = _agent(a.run, a.docs)
    r = agent.answer(a.question)
    if a.json:
        print(r.model_dump_json(indent=2))
    else:
        _print_resp(r, a.verbose)


def cmd_eval(a):
    from .documents import load_folder
    from .evalgen import load_cases
    from .judge import Judge
    from .llm import LLMClient
    from .optimizer import run_evals
    from .report import write_rows
    from .schemas import AgentDefinition
    d = AgentDefinition.model_validate_json(Path(a.definition).read_text(encoding="utf-8"))
    res = run_evals(d, load_folder(a.docs), load_cases(a.evals), LLMClient.from_env("main"), Judge(LLMClient.from_env("judge")), label="eval")
    print(json.dumps(res["scorecard"], indent=2))
    if a.out:
        write_rows(Path(a.out), res["rows"])


def cmd_regress(a):
    from .regress import regress
    regress(a.run, a.docs, a.out)


def cmd_compare(a):
    from .regress import compare
    print(json.dumps(compare(a.a, a.b, a.docs, a.evals, a.out, a.label_a, a.label_b), indent=2, default=str))


def main(argv=None):
    _load_dotenv()
    p = argparse.ArgumentParser(prog="forgeai", description="ForgeAI - the agent that builds agents")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="run the factory end to end")
    b.add_argument("--brief", required=True, help="path to a brief .txt (or the brief text itself)")
    b.add_argument("--docs", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--interactive", action="store_true", help="ask the clarifying questions in the terminal")
    b.add_argument("--answers", help="JSON file with answers to the clarifying questions (list, in order)")
    b.add_argument("--checkpoint", action="store_true", help="human approves/edits requirements before generation")
    b.add_argument("--styles", help="comma list of prompt styles for the tournament (strict,friendly,checklist)")
    b.add_argument("--max-iters", type=int, default=3)
    b.add_argument("--budget", type=int, default=None, help="total token budget for the run")
    b.add_argument("--n-evals", type=int, default=24)
    b.add_argument("--strict", action="store_true", help="abort if the documents cannot support a requested topic")
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("chat", help="chat with a produced agent")
    c.add_argument("run", help="run folder or agent_definition.json")
    c.add_argument("--docs")
    c.add_argument("-v", "--verbose", action="store_true")
    c.set_defaults(fn=cmd_chat)

    q = sub.add_parser("ask", help="ask a produced agent one question")
    q.add_argument("run")
    q.add_argument("question")
    q.add_argument("--docs")
    q.add_argument("--json", action="store_true")
    q.add_argument("-v", "--verbose", action="store_true")
    q.set_defaults(fn=cmd_ask)

    e = sub.add_parser("eval", help="run an eval set against any definition")
    e.add_argument("--definition", required=True)
    e.add_argument("--evals", required=True)
    e.add_argument("--docs", required=True)
    e.add_argument("--out")
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("regress", help="documents changed: regenerate and re-run the old eval set")
    r.add_argument("--run", required=True)
    r.add_argument("--docs", required=True)
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_regress)

    m = sub.add_parser("compare", help="compare two definitions (e.g. factory vs human) on one eval set")
    m.add_argument("--a", required=True)
    m.add_argument("--b", required=True)
    m.add_argument("--docs", required=True)
    m.add_argument("--evals", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--label-a", default="factory")
    m.add_argument("--label-b", default="human")
    m.set_defaults(fn=cmd_compare)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
