"""ForgeAI web UI (Streamlit): build an agent, inspect the evidence, chat with any produced agent.

streamlit run app.py
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from forgeai import console
from forgeai.cli import _load_dotenv

_load_dotenv()
try:  # Streamlit Cloud / HF Spaces secrets -> env
    for k, v in st.secrets.items():
        os.environ.setdefault(k, str(v))
except Exception:
    pass

from forgeai.agent_runtime import Agent  # noqa: E402
from forgeai.documents import inventory, load_folder  # noqa: E402
from forgeai.intake import generate_questions  # noqa: E402
from forgeai.llm import LLMClient  # noqa: E402
from forgeai.pipeline import build  # noqa: E402
from forgeai.schemas import AgentDefinition  # noqa: E402

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
DEMOS = ROOT / "demos"

st.set_page_config(page_title="ForgeAI - the agent that builds agents", page_icon="⚒️", layout="wide")
st.title("⚒️ ForgeAI")
st.caption("Brief + documents in → a tested agent, its eval set, iteration log and an honest quality report out.")


# ---------------------------------------------------------------- sidebar: model settings
with st.sidebar:
    st.header("Model")
    backend = st.selectbox("Backend", ["ollama", "openai", "stub"], index=["ollama", "openai", "stub"].index(os.getenv("FORGE_BACKEND", "ollama"))
                           if os.getenv("FORGE_BACKEND", "ollama") in ("ollama", "openai", "stub") else 0,
                           help="openai = any OpenAI-compatible endpoint (Groq, LM Studio, vLLM). stub = offline dry run.")
    model = st.text_input("Model", os.getenv("FORGE_MODEL", "qwen2.5:3b"))
    base_url = st.text_input("Base URL (optional)", os.getenv("FORGE_BASE_URL", ""))
    judge_model = st.text_input("Judge model (blank = same)", os.getenv("FORGE_JUDGE_MODEL", ""))
    api_key_set = bool(os.getenv("FORGE_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))
    st.caption(f"API key from environment: {'✅' if api_key_set else '—'}")


def make_llm(role="main") -> LLMClient:
    kw = dict(backend=backend, model=model, base_url=base_url or None)
    if role == "judge" and judge_model:
        kw["model"] = judge_model
    return LLMClient.from_env(role, **kw)


def list_runs() -> list[Path]:
    return sorted([p for p in RUNS.glob("*") if (p / "agent_definition.json").exists()], key=lambda p: p.name)


tab_build, tab_runs, tab_chat = st.tabs(["🏭 Build an agent", "📊 Inspect a run", "💬 Chat with an agent"])

# ---------------------------------------------------------------- build
with tab_build:
    col1, col2 = st.columns([3, 2])
    with col1:
        demo = st.selectbox("Start from", ["(upload my own)"] + sorted(p.name for p in DEMOS.iterdir() if p.is_dir()))
        default_brief = (DEMOS / demo / "brief.txt").read_text(encoding="utf-8") if demo != "(upload my own)" else ""
        brief = st.text_area("One-paragraph brief", default_brief, height=140)
        uploads = None
        if demo == "(upload my own)":
            uploads = st.file_uploader("Documents (PDF, TXT, MD, CSV, DOCX)", accept_multiple_files=True,
                                       type=["pdf", "txt", "md", "csv", "docx", "tsv"])
    with col2:
        run_name = st.text_input("Run name", f"{demo if demo != '(upload my own)' else 'custom'}_ui")
        max_iters = st.slider("Max optimizer iterations", 0, 3, 3)
        n_evals = st.slider("Eval cases", 20, 40, 24)
        styles = st.multiselect("Prompt tournament styles", ["strict", "friendly", "checklist"], ["strict", "friendly", "checklist"])
        budget = st.number_input("Token budget (0 = none)", 0, 5_000_000, 0, step=50_000)

    def docs_dir() -> Path | None:
        if demo != "(upload my own)":
            return DEMOS / demo / "docs"
        if not uploads:
            return None
        d = Path(tempfile.mkdtemp(prefix="forge_docs_"))
        for f in uploads:
            (d / f.name).write_bytes(f.getbuffer())
        return d

    st.subheader("1 · Intake interview")
    if st.button("Generate clarifying questions", disabled=not brief):
        dd = docs_dir()
        if not dd:
            st.error("Upload at least one document.")
        else:
            with st.spinner("Reading the brief and the documents..."):
                qs, fb = generate_questions(make_llm(), brief, inventory(load_folder(dd)))
            st.session_state["questions"] = qs
            st.session_state["docs_dir"] = str(dd)
    answers = []
    for i, q in enumerate(st.session_state.get("questions", [])):
        answers.append(st.text_input(f"Q{i + 1}. {q['question']}", "", placeholder=f"default: {q['default']}", help=q.get("why"), key=f"ans{i}"))

    st.subheader("2 · Build, test and improve")
    if st.button("🚀 Run the factory", type="primary", disabled="questions" not in st.session_state):
        log_box = st.empty()
        lines: list[str] = []
        console.clear_listeners()
        console.add_listener(lambda line: (lines.append(line), log_box.code("\n".join(lines[-25:]))))
        try:
            with st.spinner("Factory running - this makes a few hundred model calls..."):
                res = build(brief, st.session_state["docs_dir"], RUNS / run_name, styles=styles or None, max_iters=max_iters,
                            budget_tokens=budget or None, eval_target=n_evals, llm=make_llm(), judge_llm=make_llm("judge"),
                            questions=st.session_state["questions"], answers=answers)
            sc = res["scorecard"]
            st.success(f"Done: {sc['passed']}/{sc['total']} ({sc['pass_rate']:.0%}) · holdout {sc['holdout_pass_rate']:.0%} → open the 'Inspect a run' tab.")
            if demo == "(upload my own)":  # keep uploaded docs with the run so the chat tab can load them
                keep = RUNS / run_name / "docs"
                shutil.copytree(st.session_state["docs_dir"], keep, dirs_exist_ok=True)
                d = json.loads((RUNS / run_name / "agent_definition.json").read_text(encoding="utf-8"))
                d["provenance"]["docs_dir"] = str(keep.resolve())
                (RUNS / run_name / "agent_definition.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
        except SystemExit as e:
            st.error(str(e))
        finally:
            console.clear_listeners()

# ---------------------------------------------------------------- inspect
with tab_runs:
    runs = list_runs()
    if not runs:
        st.info("No runs yet.")
    else:
        run = st.selectbox("Run", runs, format_func=lambda p: p.name, key="inspect_run")
        sc = json.loads((run / "scorecards.json").read_text(encoding="utf-8"))
        final = [s for s in sc if s.get("kept", True)][-1]
        c = st.columns(5)
        c[0].metric("Overall", f"{final['pass_rate']:.0%}", f"{final['pass_rate'] - sc[0]['pass_rate']:+.0%} vs baseline")
        c[1].metric("Holdout (trust this)", f"{final['holdout_pass_rate']:.0%}")
        c[2].metric("Answer accuracy", f"{final['answer_accuracy']:.0%}")
        c[3].metric("Refusal accuracy", f"{final['refusal_accuracy']:.0%}")
        c[4].metric("Fact recall", f"{(final['fact_recall'] or 0):.0%}")
        st.line_chart({"overall": [s["pass_rate"] for s in sc], "dev": [s["dev_pass_rate"] for s in sc],
                       "holdout": [s["holdout_pass_rate"] for s in sc]})
        for title, fname in [("Report", "report.md"), ("Scorecard", "scorecard.md"), ("Iteration log", "iteration_log.md"),
                             ("Requirements", "requirements.md"), ("Eval set", "eval_set.md")]:
            with st.expander(title, expanded=(fname == "report.md")):
                st.markdown((run / fname).read_text(encoding="utf-8"))
        with st.expander("Agent definition (JSON)"):
            st.json(json.loads((run / "agent_definition.json").read_text(encoding="utf-8")))
        with st.expander("Per-case results"):
            rows = [json.loads(l) for l in (run / "final_results.jsonl").read_text(encoding="utf-8").splitlines()]
            st.dataframe([{"case": r["case_id"], "type": r["type"], "split": r["split"], "pass": r["verdict"]["passed"],
                           "category": r["verdict"]["failure_category"], "question": r["question"], "answer": r["answer"][:200]}
                          for r in rows], width="stretch")

# ---------------------------------------------------------------- chat
with tab_chat:
    runs = list_runs()
    if not runs:
        st.info("Build an agent first (or commit runs/ artifacts).")
    else:
        run = st.selectbox("Agent", runs, format_func=lambda p: p.name, key="chat_run")
        defn = AgentDefinition.model_validate_json((run / "agent_definition.json").read_text(encoding="utf-8"))
        docs_path = defn.provenance.get("docs_dir", "")
        if not Path(docs_path).exists():
            guess = DEMOS / run.name.replace("_ui", "").split("__")[0] / "docs"
            docs_path = str(run / "docs") if (run / "docs").exists() else str(guess)
        st.caption(f"{defn.name} v{defn.version} · tools: {[t.name for t in defn.tools] or 'none'} · docs: {docs_path}")
        key = f"chat::{run}"
        if st.session_state.get("chat_key") != key:
            st.session_state["chat_key"] = key
            st.session_state["history"] = []
            st.session_state["agent"] = Agent(defn, docs_path, make_llm())
        for m in st.session_state["history"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("meta"):
                    st.caption(m["meta"])
        if q := st.chat_input("Ask the agent..."):
            st.session_state["history"].append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("thinking..."):
                    r = st.session_state["agent"].answer(q, [{"role": m["role"], "content": m["content"]} for m in st.session_state["history"][:-1]])
                meta = " · ".join(filter(None, [
                    f"sources: {', '.join(r.citations)}" if r.citations else "",
                    "tools: " + ", ".join(f"{t['tool']}" for t in r.tool_calls) if r.tool_calls else "",
                    f"refused ({r.refusal_reason[:80]})" if r.refused else ""]))
                st.markdown(r.answer)
                if meta:
                    st.caption(meta)
                with st.expander("debug"):
                    st.json(r.model_dump())
            st.session_state["history"].append({"role": "assistant", "content": r.answer, "meta": meta})
