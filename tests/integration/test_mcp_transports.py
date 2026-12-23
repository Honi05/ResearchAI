"""End-to-end transports: spawn `python -m radar mcp` as a real subprocess (stdio and HTTP)."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from radar.config import Settings
from radar.kb.store import KnowledgeBase
from radar.mcp_client import RadarConnectionError, open_radar_tools


async def test_stdio_subprocess_end_to_end(mcp_kb: KnowledgeBase, mcp_db_path: Path) -> None:
    mcp_kb.close()  # the subprocess opens the DB itself
    # DEBUG logging must not leak onto stdout (the protocol channel).
    settings = Settings(db_path=mcp_db_path, mcp_transport="stdio", log_level="DEBUG")
    async with asyncio.timeout(60):
        async with open_radar_tools(settings) as (tools, lc_tools):
            stats = await tools.kb_stats()
            hits = await tools.search_papers("transformer attention", k=2)
            assert stats.doc_count == 4
            assert hits[0].id == "2401.00001"
            assert {t.name for t in lc_tools} == {"search_papers", "get_paper", "kb_stats"}
            calls_before = tools.tool_calls
            lc_search = next(t for t in lc_tools if t.name == "search_papers")
            output = await lc_search.ainvoke({"query": "retrieval augmented generation"})
            assert "2402.00002" in str(output)
            # LangChain tool calls go through the timing interceptor into the same timer.
            assert tools.tool_calls == calls_before + 1
            assert tools.tool_ms > 0.0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _wait_until_listening(url: str, proc: subprocess.Popen[bytes]) -> None:
    async with httpx.AsyncClient() as client:
        for _ in range(150):
            if proc.poll() is not None:
                raise RuntimeError(f"radar mcp --http exited early with code {proc.returncode}")
            try:
                await client.get(url, timeout=0.5)
                return
            except httpx.TransportError:
                await asyncio.sleep(0.1)
    raise TimeoutError(f"server at {url} did not start")


async def test_streamable_http_subprocess(mcp_kb: KnowledgeBase, mcp_db_path: Path) -> None:
    mcp_kb.close()
    port = _free_port()
    env = {**os.environ, "RADAR_DB_PATH": str(mcp_db_path), "RADAR_LOG_LEVEL": "WARNING"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "radar", "mcp", "--http", f"127.0.0.1:{port}"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/mcp"
    try:
        async with asyncio.timeout(60):
            await _wait_until_listening(url, proc)
            settings = Settings(mcp_transport="http", mcp_url=url)
            async with open_radar_tools(settings) as (tools, lc_tools):
                stats = await tools.kb_stats()
                paper = await tools.get_paper("cs/0101001")
        assert stats.doc_count == 4
        assert paper is not None
        assert paper.title == "Classic Perceptron Networks"
        assert len(lc_tools) == 3
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


async def test_unreachable_http_url_raises_readable_connection_error() -> None:
    url = f"http://127.0.0.1:{_free_port()}/mcp"  # nothing listens there
    settings = Settings(_env_file=None, mcp_transport="http", mcp_url=url)
    async with asyncio.timeout(60):
        with pytest.raises(RadarConnectionError) as excinfo:
            async with open_radar_tools(settings):
                pass  # pragma: no cover
    message = str(excinfo.value)
    assert "streamable HTTP" in message and url in message
    assert "TaskGroup" not in message


async def test_stdio_child_crash_at_startup_raises_readable_connection_error(
    tmp_path: Path,
) -> None:
    # RADAR_DB_PATH pointing at a directory: the child fails to open SQLite and exits.
    settings = Settings(_env_file=None, mcp_transport="stdio", db_path=tmp_path)
    async with asyncio.timeout(60):
        with pytest.raises(RadarConnectionError) as excinfo:
            async with open_radar_tools(settings):
                pass  # pragma: no cover
    message = str(excinfo.value)
    assert "stdio" in message and str(tmp_path.resolve()) in message
    assert "-m radar mcp" in message
    assert "TaskGroup" not in message


async def test_errors_inside_the_session_block_are_not_rewrapped(
    mcp_kb: KnowledgeBase, mcp_db_path: Path
) -> None:
    mcp_kb.close()
    settings = Settings(_env_file=None, db_path=mcp_db_path, mcp_transport="stdio")
    async with asyncio.timeout(60):
        with pytest.raises(BaseException) as excinfo:
            async with open_radar_tools(settings):
                raise ValueError("caller bug")
    assert not isinstance(excinfo.value, RadarConnectionError)
    assert "caller bug" in repr(excinfo.value)
