from __future__ import annotations

import json
from typing import Any

import httpx
from fastapi import FastAPI

from radar.config import Settings
from radar.kb.store import KnowledgeBase

HX = {"HX-Request": "true"}


async def test_static_assets_served(client: httpx.AsyncClient) -> None:
    for path in ("/static/app.css", "/static/ask.js", "/static/runs.js"):
        r = await client.get(path)
        assert r.status_code == 200, path


async def test_ask_page_renders_and_sets_thread_cookie(client: httpx.AsyncClient) -> None:
    r = await client.get("/")
    assert r.status_code == 200
    assert 'id="ask-form"' in r.text
    assert 'id="trace"' in r.text
    assert 'aria-current="page"' in r.text
    assert "/static/ask.js" in r.text
    assert "htmx.org@2.0.11" in r.text
    thread_id = client.cookies.get("radar_thread")
    assert thread_id
    assert f'data-thread-id="{thread_id}"' in r.text
    # Second visit keeps the same thread.
    r2 = await client.get("/")
    assert f'data-thread-id="{thread_id}"' in r2.text


async def test_thread_cookie_attributes(client: httpx.AsyncClient) -> None:
    r = await client.get("/")
    header = r.headers["set-cookie"].lower()
    assert "radar_thread=" in header
    assert "httponly" in header
    assert "samesite=lax" in header
    assert f"max-age={60 * 60 * 24 * 30}" in header


async def test_new_conversation_rotates_cookie_and_redirects(client: httpx.AsyncClient) -> None:
    await client.get("/")
    old = client.cookies.get("radar_thread")
    r = await client.get("/", params={"new": "1"})
    assert r.status_code == 303
    assert r.headers["location"] == "/"
    new = client.cookies.get("radar_thread")
    assert new and new != old


async def test_malformed_thread_cookie_is_replaced(client: httpx.AsyncClient) -> None:
    client.cookies.set("radar_thread", "bad id with spaces")
    r = await client.get("/")
    assert r.status_code == 200
    assert 'data-thread-id="bad id' not in r.text


async def test_ask_page_shows_this_threads_history_escaped_and_linked(
    settings: Settings, app: FastAPI, make_run: Any
) -> None:
    with KnowledgeBase(settings.db_path) as kb:
        kb.record_run(make_run(0, thread_id="mine"))
        kb.record_run(
            make_run(1, thread_id="mine", answer="<b>bold</b> claim [2401.01234]", citations=[])
        )
        kb.record_run(make_run(2, thread_id="someone-else"))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
            cookies={"radar_thread": "mine"},
        ) as c,
    ):
        r = await c.get("/")
    assert r.status_code == 200
    assert r.text.count('class="turn"') == 2
    assert "What is BM25? (0)" in r.text
    assert "What is BM25? (2)" not in r.text
    assert "&lt;b&gt;bold&lt;/b&gt;" in r.text
    assert '<a class="cite" href="https://arxiv.org/abs/2401.01234"' in r.text
    assert "Okapi at Scale: Revisiting BM25" in r.text  # citation card via MCP get_paper
    assert 'id="thread-empty" class="empty" hidden' in r.text


async def test_runs_page_full_and_partial(settings: Settings, app: FastAPI, make_run: Any) -> None:
    with KnowledgeBase(settings.db_path) as kb:
        for i in range(3):
            kb.record_run(make_run(i, error="boom" if i == 2 else None))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c,
    ):
        full = await c.get("/runs")
        partial = await c.get("/runs", headers=HX)
    assert full.status_code == 200
    assert 'id="runs-chart"' in full.text
    assert "chart.js@4.6.3" in full.text
    assert "/static/runs.js" in full.text
    assert "median <strong>1.1 s</strong>" in full.text
    assert "1 failed" in full.text
    assert partial.status_code == 200
    assert "<html" not in partial.text
    assert 'id="runs-chart-data"' in partial.text
    raw = partial.text.split('id="runs-chart-data">')[1].split("</script>")[0]
    chart = json.loads(raw)
    assert chart["run_ids"] == ["run-0", "run-1", "run-2"]
    assert [d["node"] for d in chart["datasets"]] == ["route", "retrieve", "generate"]


async def test_runs_page_empty_state(client: httpx.AsyncClient) -> None:
    r = await client.get("/runs")
    assert r.status_code == 200
    assert "No runs yet." in r.text
    assert 'id="runs-chart"' not in r.text


async def test_kb_page_shows_stats_and_form(client: httpx.AsyncClient) -> None:
    r = await client.get("/kb")
    assert r.status_code == 200
    assert "1,234" in r.text
    assert "cs.CL" in r.text
    assert "2026-12-22 18:30 UTC" in r.text
    assert 'id="ingest-form"' in r.text
    assert 'hx-post="/api/ingest"' in r.text
    assert 'hx-trigger="kb-updated from:body"' in r.text


async def test_kb_partial_and_mcp_failure(client: httpx.AsyncClient, fake_tools: Any) -> None:
    partial = await client.get("/kb", headers=HX)
    assert "<html" not in partial.text
    assert "1,234" in partial.text
    fake_tools.fail = True
    r = await client.get("/kb")
    assert r.status_code == 200
    assert "Couldn't read the knowledge base." in r.text
    assert "MCP session closed" in r.text
