import sqlite3
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import date
from pathlib import Path

import httpx
import pytest

from radar.ingest.arxiv_client import ArxivClient
from radar.ingest.service import IngestService
from radar.kb.store import KnowledgeBase
from radar.models import Paper, UpsertResult


class PagedArxiv:
    """MockTransport handler serving recorded pages keyed by the `start` query param."""

    def __init__(self, pages: dict[int, httpx.Response], default: httpx.Response) -> None:
        self.pages = pages
        self.default = default
        self.calls: list[tuple[int, int]] = []
        self.queries: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        self.calls.append((start, int(request.url.params["max_results"])))
        self.queries.append(request.url.params["search_query"])
        return self.pages.get(start, self.default)


async def _no_sleep(_: float) -> None:
    return None


@pytest.fixture
def kb(tmp_path: Path) -> Iterator[KnowledgeBase]:
    with KnowledgeBase(tmp_path / "radar.db") as store:
        yield store


@pytest.fixture
def standard_pages(arxiv_feed: Callable[[str], str]) -> PagedArxiv:
    return PagedArxiv(
        {
            0: httpx.Response(200, text=arxiv_feed("page1.xml")),
            3: httpx.Response(200, text=arxiv_feed("page2.xml")),
        },
        default=httpx.Response(200, text=arxiv_feed("empty.xml")),
    )


def make_client(handler: PagedArxiv, *, max_retries: int = 4) -> ArxivClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ArxivClient(http, sleep=_no_sleep, max_retries=max_retries)


@pytest.fixture
async def client(standard_pages: PagedArxiv) -> AsyncIterator[ArxivClient]:
    async with httpx.AsyncClient(transport=httpx.MockTransport(standard_pages)) as http:
        yield ArxivClient(http, sleep=_no_sleep)


async def test_ingests_all_pages_until_empty_page(
    kb: KnowledgeBase, client: ArxivClient, standard_pages: PagedArxiv
) -> None:
    result = await IngestService(kb, client).ingest(category="cs.CL", page_size=3)
    assert result.model_dump() == {"fetched": 5, "inserted": 5, "updated": 0, "errors": []}
    assert standard_pages.calls == [(0, 3), (3, 3), (5, 3)]
    assert standard_pages.queries == ["cat:cs.CL"] * 3
    assert kb.stats().doc_count == 5
    old = kb.get("cs/0101001")
    assert old is not None
    assert old.title == "Automatic Differentiation Tools in Optimization Software"


async def test_stops_at_max_results_and_truncates_last_page(
    kb: KnowledgeBase, client: ArxivClient, standard_pages: PagedArxiv
) -> None:
    result = await IngestService(kb, client).ingest(category="cs.CL", max_results=4, page_size=3)
    assert result.fetched == 4
    assert result.inserted == 4
    # second request asks for only the 1 remaining paper; no third request is made
    assert standard_pages.calls == [(0, 3), (3, 1)]
    assert kb.stats().doc_count == 4


async def test_reingest_is_idempotent(kb: KnowledgeBase, client: ArxivClient) -> None:
    service = IngestService(kb, client)
    await service.ingest(category="cs.CL", page_size=3)
    again = await service.ingest(category="cs.CL", page_size=3)
    assert again.fetched == 5
    assert again.inserted == 0
    assert again.updated == 5
    assert kb.stats().doc_count == 5


async def test_passes_date_window_and_query_to_arxiv(
    kb: KnowledgeBase, client: ArxivClient, standard_pages: PagedArxiv
) -> None:
    await IngestService(kb, client).ingest(
        category="cs.CL", query="retrieval", since=date(2026, 12, 16), max_results=3
    )
    query = standard_pages.queries[0]
    assert query.startswith("cat:cs.CL AND (all:retrieval) AND submittedDate:[202612160000 TO ")


async def test_duplicates_across_pages_are_counted_once(
    kb: KnowledgeBase, arxiv_feed: Callable[[str], str]
) -> None:
    # Page 2 repeats page 1 (happens when new submissions shift a descending listing).
    handler = PagedArxiv(
        {
            0: httpx.Response(200, text=arxiv_feed("page1.xml")),
            3: httpx.Response(200, text=arxiv_feed("page1.xml")),
        },
        default=httpx.Response(200, text=arxiv_feed("empty.xml")),
    )
    client = make_client(handler)
    result = await IngestService(kb, client).ingest(category="cs.CL", page_size=3)
    assert result.fetched == 3
    assert result.inserted == 3
    assert handler.calls == [(0, 3), (3, 3), (6, 3)]


async def test_fetch_failure_keeps_earlier_pages_and_reports_error(
    kb: KnowledgeBase, arxiv_feed: Callable[[str], str]
) -> None:
    handler = PagedArxiv(
        {0: httpx.Response(200, text=arxiv_feed("page1.xml"))},
        default=httpx.Response(503),
    )
    client = make_client(handler, max_retries=1)
    result = await IngestService(kb, client).ingest(category="cs.CL", page_size=3)
    assert result.fetched == 3
    assert result.inserted == 3
    assert len(result.errors) == 1
    assert "start=3" in result.errors[0] and "HTTP 503" in result.errors[0]
    assert kb.stats().doc_count == 3
    assert kb.get("2612.37726") is not None
    assert kb.get("2612.30001") is None


async def test_api_error_on_first_page_returns_empty_result(
    kb: KnowledgeBase, arxiv_feed: Callable[[str], str]
) -> None:
    handler = PagedArxiv({}, default=httpx.Response(400, text=arxiv_feed("error_400.xml")))
    client = make_client(handler)
    result = await IngestService(kb, client).ingest(category="cs.CL")
    assert (result.fetched, result.inserted, result.updated) == (0, 0, 0)
    assert "max_results must be non-negative" in result.errors[0]
    assert handler.calls == [(0, 100)]
    assert kb.stats().doc_count == 0


class FailingSecondWriteKB:
    """Delegates to a real KB but raises a SQLite error on the second upsert."""

    def __init__(self, inner: KnowledgeBase) -> None:
        self.inner = inner
        self.calls = 0

    def upsert_papers(self, papers: list[Paper]) -> UpsertResult:
        self.calls += 1
        if self.calls == 2:
            raise sqlite3.OperationalError("database is locked")
        return self.inner.upsert_papers(papers)


async def test_kb_write_failure_stops_and_reports(kb: KnowledgeBase, client: ArxivClient) -> None:
    flaky = FailingSecondWriteKB(kb)
    result = await IngestService(flaky, client).ingest(category="cs.CL", page_size=3)  # type: ignore[arg-type]
    assert result.inserted == 3
    assert result.fetched == 5
    assert result.errors == ["knowledge base write failed at start=3: database is locked"]
    assert kb.stats().doc_count == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"category": "cs.CL", "max_results": 0},
        {"category": "cs.CL", "page_size": 0},
        {"category": "cs.CL", "page_size": 2001},
        {"category": "not a category"},
        {},
    ],
)
async def test_invalid_arguments_raise_before_any_request(
    kb: KnowledgeBase, client: ArxivClient, standard_pages: PagedArxiv, kwargs: dict[str, object]
) -> None:
    with pytest.raises(ValueError):
        await IngestService(kb, client).ingest(**kwargs)  # type: ignore[arg-type]
    assert standard_pages.calls == []
