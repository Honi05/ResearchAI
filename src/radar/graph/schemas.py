"""Pydantic schemas for the graph's structured LLM calls."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from radar.models import Intent


class RouteDecision(BaseModel):
    intent: Intent
    categories: list[str] | None = Field(
        default=None, description="arXiv categories to filter by, e.g. ['cs.CL']"
    )
    since: date | None = Field(
        default=None, description="Only papers published on/after this date (YYYY-MM-DD)"
    )
    paper_id: str | None = Field(default=None, description="arXiv id for lookup, no version suffix")


class PlannedQuery(BaseModel):
    query: str = Field(min_length=1, description="BM25 keyword query")


class QueryPlan(PlannedQuery):
    """``plan_query`` output: the keyword query plus the question made standalone."""

    resolved_question: str | None = Field(
        default=None,
        description="The latest question rewritten as a standalone question",
    )


class GradeResult(BaseModel):
    relevant_ids: list[str] = Field(description="ids of the candidate papers that are relevant")


class GeneratedAnswer(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list, description="arXiv ids cited in the answer")
