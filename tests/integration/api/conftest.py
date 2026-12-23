"""Fakes and fixtures for the web API tests (no MCP subprocess, no LLM, no network)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from radar.api.app import create_app
from radar.api.reconnect import ReconnectingTools
from radar.api.schemas import IngestRequest
from radar.config import Settings
from radar.graph.events import GraphEvent
from radar.kb.store import KnowledgeBase
from radar.mcp_client import RadarToolError
from radar.models import Hit, IngestResult, KBStats, NodeTiming, Paper, RunRecord

T0 = datetime(2026, 12, 23, 9, 0, tzinfo=UTC)


def make_run(
    i: int = 0,
    *,
    thread_id: str = "t-1",
    answer: str = "BM25 ranks by term statistics [2401.01234].",
    citations: list[str] | None = None,
    error: str | None = None,
) -> RunRecord:
    created = T0 + timedelta(minutes=i)
    return RunRecord(
        run_id=f"run-{i}",
        thread_id=thread_id,
        variant="graph",
        question=f"What is BM25? ({i})",
        answer=answer,
        retrieved_ids=["2401.01234", "2402.00001"],
        citations=["2401.01234"] if citations is None else citations,
        intent="search",
        model="fake:model",
        created_at=created,
        total_ms=1000.0 + 100 * i,
        llm_ms=700.0,
        tool_ms=50.0,
        tokens_in=120,
        tokens_out=40,
        error=error,
        node_timings=[
            NodeTiming(node="route", started_at=created, duration_ms=100.0),
            NodeTiming(
                node="retrieve", started_at=created + timedelta(seconds=1), duration_ms=50.0
            ),
            NodeTiming(
                node="generate", started_at=created + timedelta(seconds=2), duration_ms=800.0
            ),
        ],
    )


def final_event(run: RunRecord) -> GraphEvent:
    return GraphEvent(type="final", data={"run": run.model_dump(mode="json")})


@dataclass
class FakeRuntime:
    """Yields `script` items in order; an Exception item is raised mid-stream."""

    script: list[GraphEvent | Exception] = field(default_factory=list)
    delay_s: float = 0.0
    calls: list[tuple[str, str | None]] = field(default_factory=list)
    active: int = 0
    max_active: int = 0
    closed: bool = False

    def stream(self, question: str, thread_id: str | None = None) -> AsyncIterator[GraphEvent]:
        return self._gen(question, thread_id)

    async def _gen(self, question: str, thread_id: str | None) -> AsyncIterator[GraphEvent]:
        self.calls.append((question, thread_id))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            for item in self.script:
                if self.delay_s:
                    await asyncio.sleep(self.delay_s)
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.active -= 1


PAPERS = {
    "2401.01234": Paper(
        id="2401.01234",
        title="Okapi at Scale: Revisiting BM25",
        abstract="We revisit BM25.",
        authors=["Ada Lovelace", "Alan Turing", "Grace Hopper", "Edsger Dijkstra"],
        categories=["cs.IR"],
        published=datetime(2024, 1, 2, tzinfo=UTC),
        updated=datetime(2024, 1, 2, tzinfo=UTC),
    )
}


@dataclass
class FakeTools:
    fail: bool = False
    tool_ms: float = 0.0
    stats_calls: int = 0

    async def search_papers(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]:
        return []

    async def get_paper(self, paper_id: str) -> Paper | None:
        if self.fail:
            raise RadarToolError("MCP session closed")
        return PAPERS.get(paper_id)

    async def kb_stats(self) -> KBStats:
        self.stats_calls += 1
        if self.fail:
            raise RadarToolError("MCP session closed")
        return KBStats(
            doc_count=1234,
            avg_doc_len=187.5,
            categories={"cs.CL": 800, "cs.AI": 434},
            earliest_published=datetime(2024, 1, 1, tzinfo=UTC),
            latest_published=datetime(2026, 12, 20, tzinfo=UTC),
            last_ingest=datetime(2026, 12, 22, 18, 30, tzinfo=UTC),
        )


@dataclass
class FakeIngest:
    result: IngestResult = field(
        default_factory=lambda: IngestResult(fetched=50, inserted=42, updated=8)
    )
    error: Exception | None = None
    calls: list[IngestRequest] = field(default_factory=list)

    async def __call__(self, kb: KnowledgeBase, req: IngestRequest) -> IngestResult:
        self.calls.append(req)
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "radar.db", checkpoint_path=tmp_path / "checkpoints.db")


@pytest.fixture
def fake_runtime() -> FakeRuntime:
    return FakeRuntime()


@pytest.fixture
def fake_tools() -> FakeTools:
    return FakeTools()


@pytest.fixture
def fake_ingest() -> FakeIngest:
    return FakeIngest()


@pytest.fixture
def app(
    settings: Settings, fake_runtime: FakeRuntime, fake_tools: FakeTools, fake_ingest: FakeIngest
) -> FastAPI:
    @asynccontextmanager
    async def runtime_factory(_settings: Settings, **kwargs: Any) -> AsyncIterator[FakeRuntime]:
        # the app shares its (reconnecting) MCP session with the runtime
        assert isinstance(kwargs["tools"], ReconnectingTools)
        assert kwargs["tools"].current is fake_tools
        yield fake_runtime
        fake_runtime.closed = True

    @asynccontextmanager
    async def tools_factory(_settings: Settings) -> AsyncIterator[tuple[FakeTools, list[Any]]]:
        yield fake_tools, []

    return create_app(
        settings,
        runtime_factory=runtime_factory,
        tools_factory=tools_factory,
        ingest_fn=fake_ingest,
    )


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as c,
    ):
        yield c


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE body into (event, json-data) pairs; ignores comments/pings."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        name, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:") :].removeprefix(" "))
        if data:
            events.append((name, json.loads("\n".join(data))))
    return events


@pytest.fixture(name="make_run")
def make_run_fixture() -> Callable[..., RunRecord]:
    return make_run


@pytest.fixture
def parse_sse() -> Callable[[str], list[tuple[str, dict[str, Any]]]]:
    return _parse_sse
