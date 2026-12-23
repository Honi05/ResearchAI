from __future__ import annotations

from typing import Any

import httpx
import pytest

HX = {"HX-Request": "true"}


async def test_ingest_json_success(client: httpx.AsyncClient, fake_ingest: Any) -> None:
    r = await client.post("/api/ingest", json={"category": "cs.CL", "max_results": 50})
    assert r.status_code == 200
    assert r.json() == {"fetched": 50, "inserted": 42, "updated": 8, "errors": []}
    assert r.headers["hx-trigger"] == "kb-updated"
    assert len(fake_ingest.calls) == 1
    req = fake_ingest.calls[0]
    assert (req.category, req.query, req.max_results) == ("cs.CL", None, 50)


async def test_ingest_htmx_form_returns_fragment(
    client: httpx.AsyncClient, fake_ingest: Any
) -> None:
    r = await client.post(
        "/api/ingest",
        data={"category": "", "query": "retrieval augmented generation", "max_results": "20"},
        headers=HX,
    )
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Fetched 50 papers from arXiv." in r.text
    assert "42 new, 8 updated." in r.text
    assert "<html" not in r.text
    assert r.headers["hx-trigger"] == "kb-updated"
    req = fake_ingest.calls[0]
    assert (req.category, req.query, req.max_results) == (
        None,
        "retrieval augmented generation",
        20,
    )


@pytest.mark.parametrize("max_results", [0, 201, -1, "lots"])
async def test_ingest_rejects_out_of_bounds_max_results(
    client: httpx.AsyncClient, fake_ingest: Any, max_results: object
) -> None:
    r = await client.post("/api/ingest", json={"category": "cs.CL", "max_results": max_results})
    assert r.status_code == 422
    assert r.json()["detail"][0].startswith("max_results: ")
    assert fake_ingest.calls == []


@pytest.mark.parametrize("category", ["CS AI", "cs.CL;rm", "42"])
async def test_ingest_rejects_bad_category(
    client: httpx.AsyncClient, fake_ingest: Any, category: str
) -> None:
    r = await client.post("/api/ingest", json={"category": category})
    assert r.status_code == 422
    assert r.json() == {
        "detail": ["category: must look like an arXiv category, e.g. cs.CL or math"]
    }
    assert fake_ingest.calls == []


async def test_ingest_requires_category_or_query_htmx(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/ingest", data={"category": " ", "query": ""}, headers=HX)
    assert r.status_code == 422
    assert "Nothing was ingested." in r.text
    assert "give a category, a search query, or both" in r.text


async def test_ingest_bad_json_is_422(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/api/ingest", content=b"[1, 2]", headers={"content-type": "application/json"}
    )
    assert r.status_code == 422
    assert r.json() == {"detail": ["body must be a JSON object"]}


async def test_ingest_failure_is_502(client: httpx.AsyncClient, fake_ingest: Any) -> None:
    fake_ingest.error = TimeoutError("arXiv timed out")
    r = await client.post("/api/ingest", json={"category": "cs.AI"})
    assert r.status_code == 502
    assert r.json()["detail"] == ["Ingest failed: TimeoutError: arXiv timed out"]
    assert "hx-trigger" not in r.headers


async def test_ingest_while_busy_is_409(client: httpx.AsyncClient, app: Any) -> None:
    async with app.state.radar.ingest_lock:
        r = await client.post("/api/ingest", json={"category": "cs.AI"})
    assert r.status_code == 409
    assert "already running" in r.json()["detail"][0]
