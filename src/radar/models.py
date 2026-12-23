from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["search", "lookup", "stats", "out_of_scope"]
Variant = Literal["graph", "react"]


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    authors: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    published: datetime
    updated: datetime
    pdf_url: str | None = None
    ingested_at: datetime | None = None


class Hit(BaseModel):
    id: str
    title: str
    snippet: str
    score: float
    published: datetime


class UpsertResult(BaseModel):
    inserted: int = 0
    updated: int = 0


class IngestResult(BaseModel):
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    errors: list[str] = Field(default_factory=list)


class KBStats(BaseModel):
    doc_count: int
    avg_doc_len: float
    categories: dict[str, int]  # category -> paper count
    earliest_published: datetime | None
    latest_published: datetime | None
    last_ingest: datetime | None


class Filters(BaseModel):
    categories: list[str] | None = None
    since: date | None = None
    paper_id: str | None = None


class NodeTiming(BaseModel):
    node: str
    started_at: datetime
    duration_ms: float


class RunRecord(BaseModel):
    run_id: str
    thread_id: str
    variant: Variant
    question: str
    answer: str
    retrieved_ids: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    flagged_citations: list[str] = Field(default_factory=list)
    intent: Intent | None = None
    model: str
    created_at: datetime
    total_ms: float
    llm_ms: float = 0.0
    tool_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    error: str | None = None
    node_timings: list[NodeTiming] = Field(default_factory=list)


class EvalResult(BaseModel):
    eval_id: str
    run_id: str
    question_id: str
    metric: str
    score: float
