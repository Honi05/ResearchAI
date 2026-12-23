from collections.abc import Callable
from typing import Any

import httpx
import pytest

from radar.ingest.arxiv_client import (
    ARXIV_API_URL,
    ArxivAPIError,
    ArxivClient,
    ArxivUnavailableError,
)


class FakeTime:
    """Deterministic monotonic clock; sleep() advances it instead of waiting."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Script:
    """MockTransport handler replaying responses/exceptions in order (last one repeats)."""

    def __init__(self, *steps: httpx.Response | Exception) -> None:
        self.steps = list(steps)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        return step


def make_client(script: Script, fake: FakeTime, **kwargs: Any) -> ArxivClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(script))
    return ArxivClient(http, sleep=fake.sleep, clock=fake.clock, **kwargs)


def ok(body: str) -> httpx.Response:
    return httpx.Response(200, text=body)


async def test_fetch_page_sends_expected_params(arxiv_feed: Callable[[str], str]) -> None:
    fake = FakeTime()
    script = Script(ok(arxiv_feed("page1.xml")))
    client = make_client(script, fake)
    papers = await client.fetch_page("cat:cs.CL", start=3, max_results=25)
    assert [p.id for p in papers] == ["2612.37726", "2612.31234", "2612.37656"]
    req = script.requests[0]
    assert str(req.url).startswith(ARXIV_API_URL)
    assert dict(req.url.params) == {
        "search_query": "cat:cs.CL",
        "start": "3",
        "max_results": "25",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    assert fake.sleeps == []


async def test_second_request_waits_full_interval(arxiv_feed: Callable[[str], str]) -> None:
    fake = FakeTime()
    client = make_client(Script(ok(arxiv_feed("empty.xml"))), fake)
    await client.fetch_page("cat:cs.CL", start=0, max_results=1)
    await client.fetch_page("cat:cs.CL", start=1, max_results=1)
    assert fake.sleeps == [3.0]


async def test_wait_is_reduced_by_elapsed_time(arxiv_feed: Callable[[str], str]) -> None:
    fake = FakeTime()
    client = make_client(Script(ok(arxiv_feed("empty.xml"))), fake)
    await client.fetch_page("cat:cs.CL", start=0, max_results=1)
    fake.now += 1.0
    await client.fetch_page("cat:cs.CL", start=1, max_results=1)
    fake.now += 5.0
    await client.fetch_page("cat:cs.CL", start=2, max_results=1)
    assert fake.sleeps == [2.0]


async def test_custom_min_interval(arxiv_feed: Callable[[str], str]) -> None:
    fake = FakeTime()
    client = make_client(Script(ok(arxiv_feed("empty.xml"))), fake, min_interval_s=0.5)
    await client.fetch_page("cat:cs.CL", start=0, max_results=1)
    await client.fetch_page("cat:cs.CL", start=1, max_results=1)
    assert fake.sleeps == [0.5]


async def test_retries_5xx_with_exponential_backoff(arxiv_feed: Callable[[str], str]) -> None:
    fake = FakeTime()
    script = Script(httpx.Response(503), httpx.Response(502), ok(arxiv_feed("page1.xml")))
    client = make_client(script, fake)
    papers = await client.fetch_page("cat:cs.CL", start=0, max_results=3)
    assert len(papers) == 3
    assert len(script.requests) == 3
    # backoff 2.0 -> throttle tops up to 3.0 s since last request (1.0) -> backoff 4.0
    assert fake.sleeps == [2.0, 1.0, 4.0]


async def test_retries_timeouts_and_transport_errors(arxiv_feed: Callable[[str], str]) -> None:
    fake = FakeTime()
    req = httpx.Request("GET", ARXIV_API_URL)
    script = Script(
        httpx.ReadTimeout("read timed out", request=req),
        httpx.ConnectError("connection refused", request=req),
        ok(arxiv_feed("page1.xml")),
    )
    client = make_client(script, fake)
    papers = await client.fetch_page("cat:cs.CL", start=0, max_results=3)
    assert len(papers) == 3
    assert len(script.requests) == 3


async def test_retries_429(arxiv_feed: Callable[[str], str]) -> None:
    fake = FakeTime()
    script = Script(httpx.Response(429), ok(arxiv_feed("empty.xml")))
    client = make_client(script, fake)
    assert await client.fetch_page("cat:cs.CL", start=0, max_results=1) == []
    assert len(script.requests) == 2


async def test_gives_up_after_max_retries() -> None:
    fake = FakeTime()
    script = Script(httpx.Response(503))
    client = make_client(script, fake, max_retries=2)
    with pytest.raises(ArxivUnavailableError, match=r"after 3 attempts \(last: HTTP 503\)"):
        await client.fetch_page("cat:cs.CL", start=0, max_results=1)
    assert len(script.requests) == 3
    assert fake.sleeps == [2.0, 1.0, 4.0]


async def test_backoff_base_is_configurable() -> None:
    fake = FakeTime()
    client = make_client(Script(httpx.Response(500)), fake, max_retries=3, backoff_base_s=5.0)
    with pytest.raises(ArxivUnavailableError):
        await client.fetch_page("cat:cs.CL", start=0, max_results=1)
    assert fake.sleeps == [5.0, 10.0, 20.0]


async def test_4xx_is_not_retried_and_reports_arxiv_message(
    arxiv_feed: Callable[[str], str],
) -> None:
    fake = FakeTime()
    script = Script(httpx.Response(400, text=arxiv_feed("error_400.xml")))
    client = make_client(script, fake)
    with pytest.raises(ArxivAPIError, match=r"HTTP 400: .*max_results must be non-negative"):
        await client.fetch_page("cat:cs.CL", start=0, max_results=1)
    assert len(script.requests) == 1
    assert fake.sleeps == []


async def test_4xx_with_non_feed_body() -> None:
    fake = FakeTime()
    script = Script(httpx.Response(404, text="<html><body>Not Found</body></html>"))
    client = make_client(script, fake)
    with pytest.raises(ArxivAPIError, match="HTTP 404"):
        await client.fetch_page("cat:cs.CL", start=0, max_results=1)
    assert len(script.requests) == 1


async def test_error_entry_in_200_response_is_not_retried(
    arxiv_feed: Callable[[str], str],
) -> None:
    fake = FakeTime()
    script = Script(ok(arxiv_feed("error_400.xml")))
    client = make_client(script, fake)
    with pytest.raises(ArxivAPIError):
        await client.fetch_page("cat:cs.CL", start=0, max_results=1)
    assert len(script.requests) == 1


@pytest.mark.parametrize(("start", "max_results"), [(-1, 10), (0, 0), (0, 2001)])
async def test_invalid_paging_args_raise_before_any_request(start: int, max_results: int) -> None:
    fake = FakeTime()
    script = Script(httpx.Response(200))
    client = make_client(script, fake)
    with pytest.raises(ValueError):
        await client.fetch_page("cat:cs.CL", start=start, max_results=max_results)
    assert script.requests == []


async def test_injected_http_client_is_not_closed() -> None:
    http = httpx.AsyncClient(transport=httpx.MockTransport(Script(httpx.Response(200))))
    async with ArxivClient(http):
        pass
    assert not http.is_closed
    await http.aclose()


async def test_owned_http_client_is_closed() -> None:
    client = ArxivClient()
    async with client:
        pass
    assert client._http.is_closed
