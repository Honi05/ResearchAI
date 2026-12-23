"""McpRadarTools against the real in-process server, plus parsing edge cases with a fake session."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, INVALID_REQUEST, CallToolResult, ErrorData, TextContent

from radar.config import Settings
from radar.kb.store import KnowledgeBase
from radar.mcp_client import (
    McpRadarTools,
    RadarToolError,
    RadarTools,
    is_transport_dead,
    mcp_connection,
)
from radar.models import Hit, KBStats, Paper


async def test_search_papers_returns_hits(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        tools = McpRadarTools(session)
        hits = await tools.search_papers("transformer attention", k=3)
    assert hits
    assert all(isinstance(h, Hit) for h in hits)
    assert hits[0].id == "2401.00001"
    assert hits[0].published.tzinfo is not None


async def test_search_papers_passes_filters(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        tools = McpRadarTools(session)
        recent = await tools.search_papers("transformer attention", since=date(2024, 2, 1))
        cl_only = await tools.search_papers("robot", categories=["cs.CL"])
        no_filter = await tools.search_papers("robot", categories=[])
    assert "2401.00001" not in {h.id for h in recent}
    assert cl_only == []
    assert [h.id for h in no_filter] == ["2403.00003"]


async def test_get_paper_and_unknown(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        tools = McpRadarTools(session)
        paper = await tools.get_paper("2402.00002v2")
        missing = await tools.get_paper("9999.99999")
    assert isinstance(paper, Paper)
    assert paper.id == "2402.00002"
    assert missing is None


async def test_kb_stats(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        stats = await McpRadarTools(session).kb_stats()
    assert isinstance(stats, KBStats)
    assert stats.doc_count == 4


async def test_tool_error_becomes_radar_tool_error_with_clean_message(
    mcp_kb: KnowledgeBase, connect
) -> None:
    async with connect(mcp_kb) as session:
        tools = McpRadarTools(session)
        with pytest.raises(RadarToolError) as excinfo:
            await tools.search_papers("rag", k=50)
    assert excinfo.value.message == "k must be between 1 and 20, got 50"
    assert excinfo.value.tool == "search_papers"


async def test_tool_ms_accumulates_and_resets(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        tools = McpRadarTools(session)
        assert tools.tool_ms == 0.0
        await tools.search_papers("transformer")
        await tools.kb_stats()
        with pytest.raises(RadarToolError):
            await tools.search_papers("   ")
        first = tools.tool_ms
        assert first > 0.0
        assert tools.tool_calls == 3
        assert set(tools.timer.by_tool) == {"search_papers", "kb_stats"}
        await tools.get_paper("2401.00001")
        assert tools.tool_ms > first
        tools.reset_metrics()
        assert (tools.tool_ms, tools.tool_calls) == (0.0, 0)


def test_mcp_radar_tools_satisfies_protocol() -> None:
    def accepts(tools: RadarTools) -> RadarTools:
        return tools

    assert accepts(McpRadarTools(FakeSession([])))  # type: ignore[arg-type]


class FakeSession:
    """Stands in for mcp.ClientSession; returns canned results or raises."""

    def __init__(self, results: list[CallToolResult | Exception]) -> None:
        self._results = results
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        self.calls.append((name, arguments))
        item = self._results.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok(structured: dict[str, Any] | None) -> CallToolResult:
    return CallToolResult(content=[], structuredContent=structured, isError=False)


async def test_search_serializes_arguments() -> None:
    session = FakeSession([_ok({"result": []})])
    tools = McpRadarTools(session)  # type: ignore[arg-type]
    await tools.search_papers("rag", 7, categories=["cs.CL"], since=date(2024, 5, 1))
    assert session.calls == [
        ("search_papers", {"query": "rag", "k": 7, "categories": ["cs.CL"], "since": "2024-05-01"})
    ]


@pytest.mark.parametrize(
    "result",
    [
        _ok(None),
        _ok({"hits": []}),
        _ok({"result": [{"id": "x"}]}),
    ],
)
async def test_search_bad_payload_raises(result: CallToolResult) -> None:
    tools = McpRadarTools(FakeSession([result]))  # type: ignore[arg-type]
    with pytest.raises(RadarToolError, match="search_papers"):
        await tools.search_papers("rag")


async def test_error_without_text_has_fallback_message() -> None:
    result = CallToolResult(content=[], isError=True)
    tools = McpRadarTools(FakeSession([result]))  # type: ignore[arg-type]
    with pytest.raises(RadarToolError, match="tool call failed without a message"):
        await tools.kb_stats()


async def test_get_paper_other_errors_propagate() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text="Error executing tool get_paper: db locked")],
        isError=True,
    )
    tools = McpRadarTools(FakeSession([result]))  # type: ignore[arg-type]
    with pytest.raises(RadarToolError, match=r"^db locked$"):
        await tools.get_paper("2401.00001")


async def test_protocol_error_becomes_radar_tool_error() -> None:
    error = McpError(ErrorData(code=-32603, message="session closed"))
    tools = McpRadarTools(FakeSession([error]))  # type: ignore[arg-type]
    with pytest.raises(RadarToolError, match="kb_stats: session closed"):
        await tools.kb_stats()
    assert tools.tool_calls == 1


async def test_connection_closed_propagates_unwrapped() -> None:
    error = McpError(ErrorData(code=CONNECTION_CLOSED, message="Connection closed"))
    tools = McpRadarTools(FakeSession([error]))  # type: ignore[arg-type]
    with pytest.raises(McpError) as excinfo:
        await tools.kb_stats()
    assert not isinstance(excinfo.value, RadarToolError)
    assert tools.tool_calls == 1
    assert tools.tool_ms > 0.0


@pytest.mark.parametrize("code", [32600, INVALID_REQUEST])
async def test_session_terminated_propagates_unwrapped(code: int) -> None:
    # streamable HTTP after a server restart: the SDK turns the 404 into this error
    error = McpError(ErrorData(code=code, message="Session terminated"))
    tools = McpRadarTools(FakeSession([error]))  # type: ignore[arg-type]
    with pytest.raises(McpError) as excinfo:
        await tools.search_papers("q")
    assert not isinstance(excinfo.value, RadarToolError)
    assert is_transport_dead(excinfo.value)


def test_is_transport_dead_is_narrow() -> None:
    def err(code: int, message: str) -> McpError:
        return McpError(ErrorData(code=code, message=message))

    assert is_transport_dead(err(CONNECTION_CLOSED, "Connection closed"))
    assert is_transport_dead(err(32600, "Session terminated"))
    assert not is_transport_dead(err(INVALID_REQUEST, "Invalid request parameters"))
    assert not is_transport_dead(err(-32603, "Session terminated"))
    assert not is_transport_dead(RadarToolError("Session terminated"))


def test_mcp_connection_stdio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RADAR_TOP_K", "9")
    settings = Settings(db_path=tmp_path / "x.db", mcp_transport="stdio", log_level="DEBUG")
    conn = mcp_connection(settings)
    assert conn["transport"] == "stdio"
    assert conn["command"] == sys.executable
    assert conn["args"] == ["-m", "radar", "mcp"]
    assert conn["env"]["RADAR_DB_PATH"] == str((tmp_path / "x.db").resolve())
    assert conn["env"]["RADAR_LOG_LEVEL"] == "DEBUG"
    assert conn["env"]["RADAR_TOP_K"] == "9"
    assert mcp_connection(settings, allow_write=True)["args"][-1] == "--allow-write"


def test_mcp_connection_child_log_level_defaults_to_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RADAR_LOG_LEVEL", raising=False)
    settings = Settings(_env_file=None, db_path=tmp_path / "x.db")
    assert settings.log_level == "INFO"
    assert mcp_connection(settings)["env"]["RADAR_LOG_LEVEL"] == "WARNING"
    monkeypatch.setenv("RADAR_LOG_LEVEL", "INFO")
    explicit = Settings(_env_file=None, db_path=tmp_path / "x.db")
    assert mcp_connection(explicit)["env"]["RADAR_LOG_LEVEL"] == "INFO"


def test_mcp_connection_http() -> None:
    settings = Settings(mcp_transport="http", mcp_url="http://radar-mcp:8765/mcp")
    assert mcp_connection(settings) == {
        "transport": "streamable_http",
        "url": "http://radar-mcp:8765/mcp",
    }
