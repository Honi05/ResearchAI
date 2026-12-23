from __future__ import annotations

import asyncio
from typing import Any

import httpx

from radar.api.sse import ask_events
from radar.graph.events import GraphEvent


def scripted_success(make_run: Any) -> list[GraphEvent | Exception]:
    run = make_run(0, thread_id="t-abc")
    return [
        GraphEvent(type="node", node="route", data={"duration_ms": 12.5}),
        GraphEvent(type="node", node="retrieve", data={"duration_ms": 40.0}),
        GraphEvent(type="token", node="generate", data={"text": "BM25 ranks "}),
        GraphEvent(type="token", node="generate", data={"content": "by term stats."}),
        GraphEvent(type="final", data={"run": run.model_dump(mode="json")}),
    ]


async def test_ask_streams_node_token_final_in_order(
    client: httpx.AsyncClient, fake_runtime: Any, make_run: Any, parse_sse: Any
) -> None:
    fake_runtime.script = scripted_success(make_run)
    r = await client.post("/api/ask", json={"question": "  What is BM25?  ", "thread_id": "t-abc"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-thread-id"] == "t-abc"
    events = parse_sse(r.text)
    assert [name for name, _ in events] == ["node", "node", "token", "token", "final"]
    assert events[0][1] == {"node": "route", "duration_ms": 12.5}
    assert [d["text"] for n, d in events if n == "token"] == ["BM25 ranks ", "by term stats."]
    final = events[-1][1]
    assert final["run"]["run_id"] == "run-0"
    assert final["papers"] == [
        {
            "id": "2401.01234",
            "url": "https://arxiv.org/abs/2401.01234",
            "title": "Okapi at Scale: Revisiting BM25",
            "authors": "Ada Lovelace, Alan Turing, Grace Hopper et al.",
            "published": "2024-01-02",
        }
    ]
    assert fake_runtime.calls == [("What is BM25?", "t-abc")]


async def test_runtime_exception_becomes_error_event(
    client: httpx.AsyncClient, fake_runtime: Any, parse_sse: Any
) -> None:
    fake_runtime.script = [
        GraphEvent(type="node", node="route"),
        RuntimeError("model backend exploded"),
    ]
    r = await client.post("/api/ask", json={"question": "q"})
    assert r.status_code == 200
    events = parse_sse(r.text)
    assert [name for name, _ in events] == ["node", "error"]
    assert events[-1][1]["message"] == "RuntimeError: model backend exploded"


async def test_runtime_error_event_is_forwarded_and_ends_stream(
    client: httpx.AsyncClient, fake_runtime: Any, make_run: Any, parse_sse: Any
) -> None:
    fake_runtime.script = [
        GraphEvent(type="error", node="retrieve", data={"message": "MCP tool failed"}),
        GraphEvent(type="final", data={"run": make_run(0).model_dump(mode="json")}),
    ]
    events = parse_sse((await client.post("/api/ask", json={"question": "q"})).text)
    assert events == [("error", {"message": "MCP tool failed", "node": "retrieve"})]


async def test_stream_without_final_reports_error(
    client: httpx.AsyncClient, fake_runtime: Any, parse_sse: Any
) -> None:
    fake_runtime.script = [GraphEvent(type="node", node="route")]
    events = parse_sse((await client.post("/api/ask", json={"question": "q"})).text)
    assert events[-1] == (
        "error",
        {"message": "The run ended before producing an answer.", "node": None},
    )


async def test_malformed_final_becomes_error(
    client: httpx.AsyncClient, fake_runtime: Any, parse_sse: Any
) -> None:
    fake_runtime.script = [GraphEvent(type="final", data={"run": {"run_id": "x"}})]
    events = parse_sse((await client.post("/api/ask", json={"question": "q"})).text)
    assert [n for n, _ in events] == ["error"]
    assert events[0][1]["message"].startswith("ValidationError")


async def test_citation_lookup_failure_degrades_to_id_cards(
    client: httpx.AsyncClient, fake_runtime: Any, fake_tools: Any, make_run: Any, parse_sse: Any
) -> None:
    fake_tools.fail = True
    fake_runtime.script = [
        GraphEvent(type="final", data={"run": make_run(0).model_dump(mode="json")})
    ]
    events = parse_sse((await client.post("/api/ask", json={"question": "q"})).text)
    assert events[-1][0] == "final"
    assert events[-1][1]["papers"] == [
        {
            "id": "2401.01234",
            "url": "https://arxiv.org/abs/2401.01234",
            "title": None,
            "authors": None,
            "published": None,
        }
    ]


async def test_thread_id_falls_back_to_cookie_then_new(
    client: httpx.AsyncClient, fake_runtime: Any, make_run: Any
) -> None:
    fake_runtime.script = [
        GraphEvent(type="final", data={"run": make_run(0).model_dump(mode="json")})
    ]
    client.cookies.set("radar_thread", "cookie-thread")
    r1 = await client.post("/api/ask", json={"question": "q1"})
    client.cookies.clear()
    r2 = await client.post("/api/ask", json={"question": "q2"})
    assert fake_runtime.calls[0] == ("q1", "cookie-thread")
    assert r1.headers["x-thread-id"] == "cookie-thread"
    new_id = fake_runtime.calls[1][1]
    assert new_id and new_id != "cookie-thread"
    assert r2.headers["x-thread-id"] == new_id


async def test_ask_validation_errors_are_422(client: httpx.AsyncClient) -> None:
    assert (await client.post("/api/ask", json={"question": "   "})).status_code == 422
    assert (await client.post("/api/ask", json={"question": "x" * 2001})).status_code == 422
    assert (await client.post("/api/ask", json={})).status_code == 422
    bad_thread = {"question": "q", "thread_id": "../../etc"}
    assert (await client.post("/api/ask", json=bad_thread)).status_code == 422


async def test_concurrent_asks_are_serialized(
    client: httpx.AsyncClient, fake_runtime: Any, make_run: Any, parse_sse: Any
) -> None:
    fake_runtime.delay_s = 0.02
    fake_runtime.script = scripted_success(make_run)
    r1, r2 = await asyncio.gather(
        client.post("/api/ask", json={"question": "a"}),
        client.post("/api/ask", json={"question": "b"}),
    )
    assert fake_runtime.max_active == 1
    assert parse_sse(r1.text)[-1][0] == "final"
    assert parse_sse(r2.text)[-1][0] == "final"


async def test_client_disconnect_releases_lock_and_closes_stream(
    fake_runtime: Any, fake_tools: Any, make_run: Any
) -> None:
    # sse-starlette closes the generator when the browser goes away; simulate that directly.
    fake_runtime.script = scripted_success(make_run)
    lock = asyncio.Lock()
    gen = ask_events(fake_runtime, fake_tools, "q", "t-1", lock)
    first = await anext(gen)
    assert first.event == "node"
    assert lock.locked()
    await gen.aclose()
    assert not lock.locked()
    assert fake_runtime.active == 0
