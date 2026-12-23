"""Test doubles shared by unit and integration tests (no network, no real LLM)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from radar.llm._text import content_text
from radar.mcp_client import RadarToolError
from radar.models import Hit, KBStats, Paper


class ScriptedChatModel(BaseChatModel):
    """Returns scripted replies in order; an ``Exception`` item is raised instead.

    It does not override ``bind_tools``, so ``with_structured_output`` raises
    ``NotImplementedError`` and ``astructured`` exercises its JSON path.
    """

    responses: list[Any] = Field(default_factory=list)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    tokens_in: int = 10
    tokens_out: int = 5

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of scripted responses")
        reply = self.responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = AIMessage(
            content=str(reply),
            usage_metadata={
                "input_tokens": self.tokens_in,
                "output_tokens": self.tokens_out,
                "total_tokens": self.tokens_in + self.tokens_out,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def prompt_texts(self) -> list[str]:
        """Each call's messages joined into one string (for ``in`` assertions)."""
        return ["\n".join(content_text(m.content) for m in call) for call in self.calls]


def make_hit(paper_id: str, title: str | None = None, score: float = 1.0) -> Hit:
    return Hit(
        id=paper_id,
        title=title or f"Paper {paper_id}",
        snippet=f"Snippet of {paper_id}.",
        score=score,
        published=datetime(2024, 1, 15, tzinfo=UTC),
    )


def make_paper(paper_id: str, title: str | None = None) -> Paper:
    return Paper(
        id=paper_id,
        title=title or f"Paper {paper_id}",
        abstract=f"Full abstract of {paper_id}.",
        authors=["A. Author", "B. Author"],
        categories=["cs.CL"],
        published=datetime(2024, 1, 15, tzinfo=UTC),
        updated=datetime(2024, 1, 16, tzinfo=UTC),
    )


def make_stats(doc_count: int = 42) -> KBStats:
    return KBStats(
        doc_count=doc_count,
        avg_doc_len=120.5,
        categories={"cs.CL": 30, "cs.AI": 12},
        earliest_published=datetime(2024, 1, 1, tzinfo=UTC),
        latest_published=datetime(2024, 3, 1, tzinfo=UTC),
        last_ingest=datetime(2024, 3, 2, tzinfo=UTC),
    )


class FakeRadarTools:
    """In-memory ``RadarTools``. ``search_results`` are returned per call in order
    (the last list repeats); ``search_error`` makes every search raise it.
    Unknown paper ids return ``None`` (like ``McpRadarTools``)."""

    def __init__(
        self,
        *,
        search_results: list[list[Hit]] | None = None,
        papers: dict[str, Paper] | None = None,
        stats: KBStats | None = None,
        search_error: Exception | None = None,
        call_ms: float = 2.0,
    ) -> None:
        self.search_results = search_results or [[]]
        self.papers = papers or {}
        self.stats = stats or make_stats()
        self.search_error = search_error
        self.call_ms = call_ms
        self.tool_ms: float = 0.0
        self.search_calls: list[dict[str, Any]] = []
        self.get_calls: list[str] = []

    async def search_papers(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]:
        self.tool_ms += self.call_ms
        self.search_calls.append({"query": query, "k": k, "categories": categories, "since": since})
        if self.search_error is not None:
            raise self.search_error
        index = min(len(self.search_calls) - 1, len(self.search_results) - 1)
        return list(self.search_results[index])[:k]

    async def get_paper(self, paper_id: str) -> Paper | None:
        self.tool_ms += self.call_ms
        self.get_calls.append(paper_id)
        return self.papers.get(paper_id)

    async def kb_stats(self) -> KBStats:
        self.tool_ms += self.call_ms
        if self.search_error is not None:
            raise RadarToolError("kb_stats unavailable", tool="kb_stats")
        return self.stats
