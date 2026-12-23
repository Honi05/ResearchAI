"""Transport-neutral events emitted by a Runtime (CLI progress, API SSE)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage

from radar.llm._text import content_text
from radar.models import Filters, RunRecord

EventType = Literal["node", "token", "final", "error"]

ANSWER_NODE = "record_run"
"""The node whose state write (the final AIMessage) is surfaced as a ``token`` event."""


@dataclass
class GraphEvent:
    type: EventType
    node: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (SSE payloads)."""
        return {"type": self.type, "node": self.node, "data": self.data}


def summarize_update(node: str, update: Mapping[str, Any]) -> dict[str, Any]:
    """Small JSON-safe summary of a node's state update for progress displays."""
    data: dict[str, Any] = {}
    timings = update.get("timings") or []
    if timings:
        data["duration_ms"] = round(float(timings[-1].duration_ms), 1)
    if "intent" in update:
        data["intent"] = update["intent"]
    filters = update.get("filters")
    if isinstance(filters, Filters):
        dumped = filters.model_dump(mode="json", exclude_none=True)
        if dumped:
            data["filters"] = dumped
    if node in {"plan_query", "rewrite"} and "query" in update:
        data["query"] = update["query"]
    if node == "retrieve":
        data["hits"] = len(update.get("hits") or [])
        data["attempt"] = update.get("attempts")
    if node == "grade_docs":
        data["relevant"] = len(update.get("relevant_ids") or [])
    if node == "fetch_paper":
        data["found"] = update.get("paper") is not None
    if node == "check_citations":
        data["citations"] = list(update.get("citations") or [])
        data["flagged"] = list(update.get("flagged_citations") or [])
    return data


def node_event(node: str, update: Mapping[str, Any] | None) -> GraphEvent:
    return GraphEvent(type="node", node=node, data=summarize_update(node, update or {}))


def token_event(message: BaseMessage, metadata: Mapping[str, Any]) -> GraphEvent | None:
    """Map a ``messages``-mode chunk to a token event (answer text only)."""
    if not isinstance(message, AIMessage):  # AIMessageChunk subclasses AIMessage
        return None
    if metadata.get("langgraph_node") != ANSWER_NODE:
        return None
    text = content_text(message.content)
    if not text:
        return None
    return GraphEvent(type="token", node=ANSWER_NODE, data={"text": text})


def final_event(run: RunRecord) -> GraphEvent:
    return GraphEvent(type="final", data={"run": run.model_dump(mode="json")})


def error_event(message: str, **extra: Any) -> GraphEvent:
    return GraphEvent(type="error", data={"message": message, **extra})
