"""ReconnectingTools: one reconnect after a dead MCP transport, then the error surfaces."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData

from radar.api.app import create_app
from radar.api.reconnect import ReconnectingTools
from radar.config import Settings
from radar.mcp_client import RadarConnectionError, RadarToolError
from radar.testing.fakes import FakeRadarTools, make_hit, make_stats


def session_terminated() -> McpError:
    # exactly what mcp/client/streamable_http.py sends after the server answers 404
    return McpError(ErrorData(code=32600, message="Session terminated"))


class DeadTools(FakeRadarTools):
    """Every call fails like a session the server no longer knows."""

    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error or session_terminated()
        self.calls = 0

    async def search_papers(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        self.tool_ms += 1.0
        await asyncio.sleep(0)
        raise self.error

    async def kb_stats(self) -> Any:
        self.calls += 1
        self.tool_ms += 1.0
        await asyncio.sleep(0)
        raise self.error


class SessionFactory:
    """`open_radar_tools` stand-in yielding the scripted sessions in order.

    A script item that is an Exception is raised instead of connecting. Records the task
    each session was entered and exited in (they must match: anyio cancel scopes)."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.opened = 0
        self.closed = 0
        self.same_task: list[bool] = []

    @asynccontextmanager
    async def __call__(self, _settings: Settings) -> AsyncIterator[tuple[Any, list[Any]]]:
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        entered = asyncio.current_task()
        self.opened += 1
        try:
            yield item, []
        finally:
            self.closed += 1
            self.same_task.append(asyncio.current_task() is entered)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "radar.db", checkpoint_path=tmp_path / "cp.db")


async def test_reconnects_once_and_retried_call_succeeds(settings: Settings) -> None:
    dead, fresh = DeadTools(), FakeRadarTools(search_results=[[make_hit("2401.00001")]])
    factory = SessionFactory([dead, fresh])
    tools = ReconnectingTools(settings, factory)  # type: ignore[arg-type]
    await tools.start()
    try:
        hits = await tools.search_papers("mamba", 3)
        assert [h.id for h in hits] == ["2401.00001"]
        assert dead.calls == 1 and fresh.search_calls[0]["query"] == "mamba"
        assert tools.reconnects == 1 and tools.current is fresh
        assert (factory.opened, factory.closed) == (2, 1)
        assert tools.tool_ms == pytest.approx(1.0 + fresh.call_ms)  # never goes backwards
    finally:
        await tools.aclose()
    assert factory.closed == 2
    assert factory.same_task == [True, True]


async def test_second_consecutive_failure_surfaces(settings: Settings) -> None:
    first, second = DeadTools(), DeadTools()
    factory = SessionFactory([first, second])
    tools = ReconnectingTools(settings, factory)  # type: ignore[arg-type]
    await tools.start()
    try:
        with pytest.raises(McpError, match="Session terminated"):
            await tools.kb_stats()
        assert (first.calls, second.calls, tools.reconnects) == (1, 1, 1)
    finally:
        await tools.aclose()


async def test_connection_closed_also_reconnects(settings: Settings) -> None:
    closed = DeadTools(McpError(ErrorData(code=CONNECTION_CLOSED, message="Connection closed")))
    factory = SessionFactory([closed, FakeRadarTools(stats=make_stats(7))])
    tools = ReconnectingTools(settings, factory)  # type: ignore[arg-type]
    await tools.start()
    try:
        assert (await tools.kb_stats()).doc_count == 7
    finally:
        await tools.aclose()


async def test_ordinary_tool_errors_do_not_reconnect(settings: Settings) -> None:
    failing = DeadTools(RadarToolError("search_papers: bad query"))
    factory = SessionFactory([failing])
    tools = ReconnectingTools(settings, factory)  # type: ignore[arg-type]
    await tools.start()
    try:
        with pytest.raises(RadarToolError):
            await tools.search_papers("q")
        assert tools.reconnects == 0 and factory.opened == 1
    finally:
        await tools.aclose()


async def test_failed_reconnect_raises_and_next_call_retries(settings: Settings) -> None:
    down = RadarConnectionError("could not connect to the Research Radar MCP server")
    factory = SessionFactory([DeadTools(), down, FakeRadarTools(stats=make_stats(9))])
    tools = ReconnectingTools(settings, factory)  # type: ignore[arg-type]
    await tools.start()
    try:
        with pytest.raises(RadarConnectionError):
            await tools.kb_stats()
        assert (await tools.kb_stats()).doc_count == 9  # server is back: reopened lazily
    finally:
        await tools.aclose()


async def test_concurrent_failures_reconnect_only_once(settings: Settings) -> None:
    dead, fresh = DeadTools(), FakeRadarTools(stats=make_stats(3))
    factory = SessionFactory([dead, fresh])
    tools = ReconnectingTools(settings, factory)  # type: ignore[arg-type]
    await tools.start()
    try:
        results = await asyncio.gather(tools.kb_stats(), tools.kb_stats())
        assert [r.doc_count for r in results] == [3, 3]
        assert tools.reconnects == 1 and factory.opened == 2
    finally:
        await tools.aclose()


async def test_start_propagates_connection_error(settings: Settings) -> None:
    factory = SessionFactory([RadarConnectionError("unreachable")])
    tools = ReconnectingTools(settings, factory)  # type: ignore[arg-type]
    with pytest.raises(RadarConnectionError, match="unreachable"):
        await tools.start()
    await tools.aclose()


async def test_web_kb_stats_recovers_after_mcp_server_restart(settings: Settings) -> None:
    factory = SessionFactory([DeadTools(), FakeRadarTools(stats=make_stats(1234))])

    @asynccontextmanager
    async def runtime_factory(_settings: Settings, **_kwargs: Any) -> AsyncIterator[Any]:
        yield object()

    app = create_app(
        settings,
        runtime_factory=runtime_factory,
        tools_factory=factory,  # type: ignore[arg-type]
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c,
    ):
        r = await c.get("/api/kb/stats")
        assert r.status_code == 200
        assert r.json()["doc_count"] == 1234
    assert factory.opened == factory.closed == 2
