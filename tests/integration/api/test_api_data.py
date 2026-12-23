from __future__ import annotations

from typing import Any

import httpx
from fastapi import FastAPI

from radar.config import Settings
from radar.kb.store import KnowledgeBase


async def test_lifespan_opens_and_closes_runtime(app: FastAPI, fake_runtime: Any) -> None:
    async with app.router.lifespan_context(app):
        assert app.state.radar.runtime is fake_runtime
        assert not fake_runtime.closed
    assert fake_runtime.closed


async def test_api_runs_shape_newest_first(settings: Settings, app: FastAPI, make_run: Any) -> None:
    with KnowledgeBase(settings.db_path) as kb:
        for i in range(3):
            kb.record_run(make_run(i, error="boom" if i == 1 else None))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c,
    ):
        r = await c.get("/api/runs", params={"limit": 2})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"runs", "summary"}
    assert [run["run_id"] for run in body["runs"]] == ["run-2", "run-1"]
    first = body["runs"][0]
    assert {"question", "answer", "citations", "total_ms", "node_timings", "created_at"} <= set(
        first
    )
    assert first["node_timings"][0] == {
        "node": "route",
        "started_at": "2026-12-23T09:02:00Z",
        "duration_ms": 100.0,
    }
    summary = body["summary"]
    assert summary["count"] == 2
    assert summary["error_count"] == 1
    assert summary["p50_total_ms"] == 1150.0
    assert [n["node"] for n in summary["nodes"]] == ["route", "retrieve", "generate"]


async def test_api_runs_empty_db(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/runs")
    assert r.status_code == 200
    assert r.json()["runs"] == []
    assert r.json()["summary"]["p95_total_ms"] is None


async def test_api_runs_limit_bounds(client: httpx.AsyncClient) -> None:
    assert (await client.get("/api/runs", params={"limit": 0})).status_code == 422
    assert (await client.get("/api/runs", params={"limit": 501})).status_code == 422


async def test_api_kb_stats_via_tools(client: httpx.AsyncClient, fake_tools: Any) -> None:
    r = await client.get("/api/kb/stats")
    assert r.status_code == 200
    assert r.json()["doc_count"] == 1234
    assert r.json()["categories"] == {"cs.CL": 800, "cs.AI": 434}
    assert fake_tools.stats_calls == 1


async def test_api_kb_stats_mcp_failure_is_503(client: httpx.AsyncClient, fake_tools: Any) -> None:
    fake_tools.fail = True
    r = await client.get("/api/kb/stats")
    assert r.status_code == 503
    assert "MCP session closed" in r.json()["detail"]
