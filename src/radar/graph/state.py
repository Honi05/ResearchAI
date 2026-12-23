"""Graph state for the Research Radar workflow."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from radar.models import Filters, Hit, Intent, KBStats, NodeTiming, Paper


def add_timings(left: list[NodeTiming] | None, right: list[NodeTiming] | None) -> list[NodeTiming]:
    """Append reducer; ``None`` on the right resets (each new run on a thread starts empty)."""
    if right is None:
        return []
    return [*(left or []), *right]


def merge_counts(a: dict[str, int] | None, b: dict[str, int] | None) -> dict[str, int]:
    """Sum counters key-wise; ``None`` on the right resets to ``{}``."""
    if b is None:
        return {}
    merged = dict(a or {})
    for key, value in b.items():
        merged[key] = merged.get(key, 0) + value
    return merged


class RadarState(TypedDict, total=False):
    run_id: str
    question: str
    resolved_question: str  # standalone form of the question (plan_query); "" = not resolved
    intent: Intent
    filters: Filters
    query: str
    attempts: int
    hits: list[Hit]
    relevant_ids: list[str]
    paper: Paper | None  # set by fetch_paper (lookup intent)
    stats: KBStats | None  # set by fetch_stats (stats intent)
    answer: str
    citations: list[str]
    flagged_citations: list[str]
    error: str | None
    timings: Annotated[list[NodeTiming], add_timings]
    tokens: Annotated[dict[str, int], merge_counts]
    messages: Annotated[list[AnyMessage], add_messages]  # conversation memory


def initial_state(question: str, run_id: str) -> dict[str, Any]:
    """Graph input for a new run: resets every per-run field, keeps ``messages``."""
    return {
        "run_id": run_id,
        "question": question,
        "resolved_question": "",
        "intent": "search",
        "filters": Filters(),
        "query": "",
        "attempts": 0,
        "hits": [],
        "relevant_ids": [],
        "paper": None,
        "stats": None,
        "answer": "",
        "citations": [],
        "flagged_citations": [],
        "error": None,
        "timings": None,
        "tokens": None,
    }
