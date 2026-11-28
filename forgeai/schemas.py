"""Declarative artifacts produced by the factory. Everything here is serialized to the run folder."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ----------------------------------------------------------------------------- requirements
class Topic(BaseModel):
    name: str
    description: str = ""
    groundability: Literal["unchecked", "supported", "partial", "unsupported"] = "unchecked"
    coverage: float = 0.0
    evidence: list[str] = Field(default_factory=list)  # chunk ids
    evidence_quote: str = ""
    note: str = ""


class Clarification(BaseModel):
    question: str
    why: str = ""
    answer: str = ""
    source: Literal["requester", "assumed_default", "answers_file"] = "assumed_default"


class Requirements(BaseModel):
    agent_name: str
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[Topic]
    must_refuse_topics: list[str]
    unsupported_topics: list[Topic] = Field(default_factory=list)  # filled by groundability guard
    capability_needs: dict = Field(default_factory=dict)  # e.g. {"structured_lookup": true}
    answer_style: str = ""
    escalation: str = ""
    clarifications: list[Clarification] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    documents: list[dict] = Field(default_factory=list)
    groundability_report: dict = Field(default_factory=dict)
    approved_by: str = ""


# ----------------------------------------------------------------------------- agent definition
class RetrievalConfig(BaseModel):
    chunk_size: int = 900
    chunk_overlap: int = 150
    rows_per_chunk: int = 1
    top_k: int = 5
    min_score: float = 0.25  # idf-weighted query coverage of best hit; below => refuse unless a tool answered
    refuse_below_min_score: bool = True
    synonyms: dict[str, list[str]] = Field(default_factory=dict)
    max_context_chars: int = 6000


class ToolBinding(BaseModel):
    name: str
    reason: str
    evidence: list[str] = Field(default_factory=list)


class OutputContract(BaseModel):
    format: str = "json"
    schema_: dict = Field(
        default_factory=lambda: {
            "answer": "string - the reply shown to the user",
            "citations": "list of chunk ids like 'leave_policy#c3' that support the answer",
            "refused": "boolean - true if the agent declined (out of scope / not in documents)",
            "refusal_reason": "string, empty unless refused",
        },
        alias="schema",
    )
    rules: list[str] = Field(default_factory=list)
    max_words: int = 180

    model_config = {"populate_by_name": True}


class AgentDefinition(BaseModel):
    version: int = 1
    name: str
    description: str
    system_prompt: str
    learned_rules: list[str] = Field(default_factory=list)  # appended by the optimizer (targeted fixes)
    in_scope_topics: list[str] = Field(default_factory=list)
    out_of_scope_topics: list[str] = Field(default_factory=list)
    refusal_message: str = "I can't help with that - it's outside what I can answer from the provided documents."
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[ToolBinding] = Field(default_factory=list)
    rejected_tools: list[ToolBinding] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    temperature: float = 0.1
    docs_fingerprint: str = ""
    provenance: dict = Field(default_factory=dict)

    def full_system_prompt(self) -> str:
        p = self.system_prompt.strip()
        if self.out_of_scope_topics:
            p += "\n\nOut of scope (always refuse politely): " + "; ".join(self.out_of_scope_topics) + "."
        if self.learned_rules:
            p += "\n\nAdditional rules:\n" + "\n".join(f"- {r}" for r in self.learned_rules)
        return p


# ----------------------------------------------------------------------------- evals
CaseType = Literal["answerable", "multi_doc", "ambiguous", "out_of_scope", "unsupported_gap", "tool"]


class EvalCase(BaseModel):
    id: str
    type: CaseType
    question: str
    expected_behavior: Literal["answer", "refuse"]
    expected_sources: list[str] = Field(default_factory=list)  # document names
    key_facts: list[str] = Field(default_factory=list)
    expected_tool: str | None = None
    source_chunks: list[str] = Field(default_factory=list)
    split: Literal["dev", "holdout"] = "dev"
    generator: str = ""  # prompt id / fallback
    notes: str = ""


class AgentResponse(BaseModel):
    answer: str
    refused: bool = False
    refusal_reason: str = ""
    citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    retrieved: list[dict] = Field(default_factory=list)  # {chunk_id, doc, coverage}
    tool_calls: list[dict] = Field(default_factory=list)
    contract_violations: list[str] = Field(default_factory=list)
    used_fallback: bool = False


class Verdict(BaseModel):
    case_id: str
    passed: bool
    refusal_ok: bool
    grounded: bool | None = None
    correct: bool | None = None
    fact_hits: list[bool] = Field(default_factory=list)
    fact_methods: list[str] = Field(default_factory=list)  # deterministic / llm_verified / llm_rejected
    unsupported_numbers: list[str] = Field(default_factory=list)
    support_ratio: float | None = None
    source_retrieved: bool | None = None
    tool_ok: bool | None = None
    failure_category: str | None = None
    failure_detail: str = ""
    notes: list[str] = Field(default_factory=list)
