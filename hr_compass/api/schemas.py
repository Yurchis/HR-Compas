"""The request and response schemas: the contract with the UI. FastAPI validates every request against them (a bad
one gets 422 before any code runs) and builds /docs and /openapi.json from them, so the UI can generate its client.

Versioned under /v1: a change that breaks a client gets /v2, fields are only added within v1.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ConversationId = Field(default=None, pattern=r"^[0-9a-f]{32}$", description="Continue this conversation; "
                       "omit to start a new one")


class AskIn(BaseModel):
    # the example of /docs: without it Swagger invents a conversation_id from the pattern, and "Execute" gets a 404
    model_config = ConfigDict(json_schema_extra={"examples": [{"question": "Скільки днів відпустки мені належить?"}]})

    question: str = Field(min_length=1, description="The employee's message (max api.max_question_chars)")
    conversation_id: str | None = ConversationId


class Citation(BaseModel):
    chunk_id: str
    title: str


class Usage(BaseModel):
    tokens_in: int = 0
    tokens_cached: int = Field(0, description="of tokens_in, read from the provider's prompt cache (billed cheaper)")
    tokens_out: int = 0
    usd: float = 0.0


class ActionOut(BaseModel):
    """A side effect (an invoice, a claim) the assistant prepared: it happens only when the employee confirms it."""

    action_id: str
    tool: Literal["create_contractor_invoice", "submit_claim"]
    args: dict[str, Any]
    status: Literal["pending", "done", "rejected"]
    result: dict[str, Any] | None = None
    conversation_id: str | None = None
    created: str
    expires_at: str


class TraceSpan(BaseModel):
    """One timed stage of the turn (shared/spans.py): names, numbers and statuses, never texts."""

    stage: str = Field(description="guard_in | memory | context | llm | tool:<name> | critic | guard_out; a dotted "
                       "name (search.embed, search.rerank) is a part of the stage it runs in")
    at_ms: float = Field(description="when it started, from the start of the turn")
    ms: float
    step: int | None = Field(None, description="llm: the model call's number in the turn")
    model: str | None = Field(None, description="llm: the model that answered (a fallback shows here)")
    tokens_in: int | None = None
    tokens_cached: int | None = None
    tokens_out: int | None = None
    usd: float | None = Field(None, description="llm: the provider's cost of the call")
    ttft_ms: float | None = Field(None, description="llm: time to the first streamed token")
    tool_calls: int | None = Field(None, description="llm: the tools the model asked for")
    status: str | None = Field(None, description="tool: ok | error | blocked | ...")
    waited_ms: float | None = Field(None, description="tool: the wait for a tool slot, included in ms")
    candidates: int | None = Field(None, description="search.rerank: the chunks reranked")
    model_load: bool | None = Field(None, description="a local model was loaded during the stage")
    error: str | None = Field(None, description="llm: the error type when the call failed")


class TraceTool(BaseModel):
    name: str
    status: str
    step: int | None = Field(None, description="the model call that asked for it")


class TraceGuard(BaseModel):
    stage: str = Field(description="input | retrieval | output")
    decision: str = Field(description="allow | redact | block")
    ms: float | None = None


class TurnTrace(BaseModel):
    """How the turn went: the numbers of the turn's log line, for the UI's details panel. No question, answer,
    arguments or document texts: they may hold personal data, and the employee already sees what is theirs."""

    seconds: float = Field(description="the agent's turn, start to end, on the server")
    model_calls: int
    tool_calls: list[TraceTool] = []
    critic_returns: int = Field(0, description="times the critic sent the answer back for a fix")
    critic_unresolved: bool = Field(False, description="the answer went out with a critic remark")
    guards: list[TraceGuard] = []
    searches: int = 0
    retrieved: int = Field(0, description="the chunks the searches returned")
    dropped_turns: int = Field(0, description="old messages left out of the context to fit its budget")
    memory_chars: int = Field(0, description="the size of what the memory added to the context")
    pii: dict[str, int] = Field(default={}, description="personal data masked before the model, per kind (counts)")
    spans: list[TraceSpan] = []


class AskOut(BaseModel):
    answer: str
    conversation_id: str
    request_id: str
    cached: bool = Field(description="True: the answer came from the cache, no model was called")
    partial: bool = Field(description="True: the turn stopped on a limit; the answer says what was done")
    stop: str = Field(description="answer | max_steps | max_usd | max_seconds | ... | llm_error")
    model: str | None = None
    citations: list[Citation] = []
    pending_actions: list[ActionOut] = Field(default=[], description="Confirm or reject each one: "
                                             "POST /v1/actions/{id}/confirm or /reject")
    usage: Usage = Usage()
    trace: TurnTrace | None = Field(None, description="How the turn went (timings, model calls, tools, checks); "
                                    "None for an answer from the cache")


class Turn(BaseModel):
    question: str
    answer: str


class ConversationOut(BaseModel):
    conversation_id: str
    session: int
    title: str
    turns: list[Turn]
    created: str
    updated: str


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    updated: str


class EndOut(BaseModel):
    conversation_id: str
    episode: str | None = Field(description="What was kept for the next conversations (None: nothing to keep)")


class FeedbackIn(BaseModel):
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=200, description="With a thumbs-down: how answers should change")


class FeedbackOut(BaseModel):
    stored_rule: bool = Field(description="True: the comment became a rule for the form of future answers")


class MemoryOut(BaseModel):
    facts: dict[str, Any] = {}
    feedback: list[str] = []
    episodes: list[dict[str, Any]] = []


class ForgetOut(BaseModel):
    forgotten: bool
    conversations_deleted: int


class Profile(BaseModel):
    employee_id: str
    name: str
    country: str | None = None
    position: str | None = None
    employment: str | None = None


class BudgetOut(BaseModel):
    daily_usd: float
    spent_usd: float
    rate_per_minute: int


class MeOut(BaseModel):
    profile: Profile
    budget: BudgetOut


class BatchIn(BaseModel):
    questions: list[str] = Field(min_length=1, description="Questions answered one by one in the background, each "
                                 "on its own (no conversation, no side effects); max api.batch_max")


class JobAccepted(BaseModel):
    job_id: str
    status: Literal["queued"] = "queued"
    status_url: str


class JobResult(BaseModel):
    index: int
    answer: str | None = None
    cached: bool | None = None
    partial: bool | None = None
    error: str | None = None
    message: str | None = None


class JobOut(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    total: int
    processed: int
    results: list[JobResult]
    created: str


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Ready(BaseModel):
    status: Literal["ready", "not_ready"]
    redis: bool
    index_chunks: int
    model: str
    batch_queue: bool
