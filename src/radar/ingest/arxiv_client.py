"""arXiv Atom API client: query building, feed parsing, polite HTTP with retries."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, date, datetime
from types import TracebackType
from typing import Any, Self

import feedparser
import httpx

from radar.kb.categories import is_valid_category
from radar.models import Paper

logger = logging.getLogger(__name__)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "research-radar/0.1 (+https://info.arxiv.org/help/api/)"
MAX_PAGE_SIZE = 2000
_EARLIEST_SUBMISSION = date(1991, 1, 1)
_WORD_RE = re.compile(r"[\w.\-]+")
# Matches a bare id or the tail of an abs URL; strips the version suffix.
# New style: 2401.01234 (4 or 5 digits after the dot). Old style: cs/0101001, math.GT/0309136.
_ID_RE = re.compile(
    r"(?:^|/abs/)(?P<id>\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Za-z\-]+)?/\d{7})(?:v\d+)?$"
)


class ArxivError(Exception):
    """Base class for arXiv ingestion errors."""


class ArxivAPIError(ArxivError):
    """arXiv rejected the request (HTTP 4xx or an error entry in the feed). Never retried."""


class ArxivParseError(ArxivError):
    """The response body was not a parseable Atom feed."""


class ArxivUnavailableError(ArxivError):
    """Retries exhausted on 5xx / 429 / timeouts / transport errors."""


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def extract_arxiv_id(raw: str) -> str:
    """`http://arxiv.org/abs/2401.01234v2` -> `2401.01234`; `cs/0101001v1` -> `cs/0101001`."""
    match = _ID_RE.search(raw.strip())
    if match is None:
        raise ValueError(f"not an arXiv id or abs URL: {raw!r}")
    return match.group("id")


def build_search_query(
    *,
    category: str | None = None,
    query: str | None = None,
    since: date | None = None,
    until: date | None = None,
) -> str:
    """Build an arXiv `search_query` string. Raises ValueError on unusable input."""
    parts: list[str] = []
    if category is not None and category.strip():
        cat = category.strip()
        if not is_valid_category(cat):
            raise ValueError(f"invalid arXiv category: {category!r}")
        parts.append(f"cat:{cat}")
    if query is not None and query.strip():
        text = query.strip()
        if ":" in text:
            # Caller used arXiv field syntax (ti:, abs:, au:, all:, ...): pass through as a group.
            parts.append(f"({text})")
        else:
            words = _WORD_RE.findall(text)
            if not words:
                raise ValueError(f"query has no searchable words: {query!r}")
            parts.append("(" + " AND ".join(f"all:{w}" for w in words) + ")")
    if since is not None or until is not None:
        start = since if since is not None else _EARLIEST_SUBMISSION
        end = until if until is not None else datetime.now(UTC).date()
        if start > end:
            raise ValueError(f"since ({start}) is after until ({end})")
        parts.append(f"submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]")
    if not parts:
        raise ValueError("at least one of category, query, since or until is required")
    return " AND ".join(parts)


def _to_utc(struct: Any) -> datetime | None:
    if struct is None:
        return None
    # feedparser normalises *_parsed fields to a UTC time.struct_time.
    year, month, day, hour, minute, second = struct[:6]
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


def _categories(entry: Mapping[str, Any]) -> list[str]:
    terms: list[str] = []
    primary = entry.get("arxiv_primary_category")
    if isinstance(primary, Mapping) and primary.get("term"):
        terms.append(str(primary["term"]))
    for tag in entry.get("tags") or []:
        term = tag.get("term")
        if term and str(term) not in terms:
            terms.append(str(term))
    # Drop ACM/MSC class codes such as "I.2.7" that arXiv sometimes emits as category terms.
    return [t for t in terms if is_valid_category(t)]


def _pdf_url(entry: Mapping[str, Any]) -> str | None:
    for link in entry.get("links") or []:
        if link.get("type") == "application/pdf" or link.get("title") == "pdf":
            href = link.get("href")
            return str(href) if href else None
    return None


def _entry_to_paper(feed_entry: Mapping[str, Any]) -> Paper:
    # Plain-dict copy: FeedParserDict.get("updated_parsed") silently falls back to
    # published_parsed and emits a DeprecationWarning; a plain dict does neither.
    entry: dict[str, Any] = dict(feed_entry)
    paper_id = extract_arxiv_id(str(entry["id"]))
    title = _normalize_ws(str(entry.get("title", "")))
    if not title:
        raise ValueError("missing title")
    published = _to_utc(entry.get("published_parsed"))
    if published is None:
        raise ValueError("missing published date")
    updated = _to_utc(entry.get("updated_parsed")) or published
    authors = [_normalize_ws(str(a.get("name", ""))) for a in entry.get("authors") or []]
    return Paper(
        id=paper_id,
        title=title,
        abstract=_normalize_ws(str(entry.get("summary", ""))),
        authors=[a for a in authors if a],
        categories=_categories(entry),
        published=published,
        updated=updated,
        pdf_url=_pdf_url(entry),
    )


def parse_feed(xml: str) -> list[Paper]:
    """Parse an arXiv Atom feed. Malformed entries are skipped (logged); API errors raise."""
    # BytesIO: feedparser treats a bare str that looks like a URL or path as something to open.
    parsed = feedparser.parse(io.BytesIO(xml.encode("utf-8")))
    entries: list[Mapping[str, Any]] = list(parsed.get("entries") or [])
    if not entries and (parsed.get("bozo") or not parsed.get("version")):
        # Empty body, HTML error page, or non-Atom XML. (A valid empty feed has version "atom10".)
        detail = parsed.get("bozo_exception") or "no Atom feed found"
        raise ArxivParseError(f"not a valid Atom feed: {detail}")
    papers: list[Paper] = []
    for entry in entries:
        entry_id = str(entry.get("id", ""))
        if "/api/errors" in entry_id:
            message = _normalize_ws(str(entry.get("summary", ""))) or entry_id
            raise ArxivAPIError(f"arXiv API error: {message}")
        try:
            papers.append(_entry_to_paper(entry))
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("skipping malformed arXiv entry %r: %s", entry_id, exc)
    return papers


def _error_detail(body: str) -> str:
    try:
        parse_feed(body)
    except ArxivAPIError as exc:
        return str(exc)
    except ArxivError:
        pass
    return _normalize_ws(body)[:200] or "no details"


class ArxivClient:
    """Async arXiv API client: >= min_interval_s between requests, retries with backoff."""

    def __init__(
        self,
        http: httpx.AsyncClient | None = None,
        *,
        base_url: str = ARXIV_API_URL,
        min_interval_s: float = 3.0,
        max_retries: int = 4,
        backoff_base_s: float = 2.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._owns_http = http is None
        if http is None:
            http = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=10.0),
                headers={"User-Agent": USER_AGENT},
                follow_redirects=True,
            )
        self._http = http
        self._base_url = base_url
        self._min_interval_s = min_interval_s
        self._max_retries = max_retries
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep
        self._clock = clock
        self._lock = asyncio.Lock()
        self._last_request_at: float | None = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def fetch_page(self, search_query: str, *, start: int, max_results: int) -> list[Paper]:
        if start < 0:
            raise ValueError(f"start must be >= 0, got {start}")
        if not 1 <= max_results <= MAX_PAGE_SIZE:
            raise ValueError(f"max_results must be in 1..{MAX_PAGE_SIZE}, got {max_results}")
        params = {
            "search_query": search_query,
            "start": str(start),
            "max_results": str(max_results),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        response = await self._get_with_retries(params)
        return parse_feed(response.text)

    async def _get_with_retries(self, params: dict[str, str]) -> httpx.Response:
        attempts = self._max_retries + 1
        last_problem = "no attempt made"
        for attempt in range(attempts):
            if attempt > 0:
                delay = self._backoff_base_s * 2 ** (attempt - 1)
                logger.warning(
                    "arXiv request failed (%s); retry %d/%d in %.1fs",
                    last_problem,
                    attempt,
                    self._max_retries,
                    delay,
                )
                await self._sleep(delay)
            try:
                response = await self._send(params)
            except httpx.TransportError as exc:  # includes every httpx timeout
                last_problem = f"{type(exc).__name__}: {exc}"
                continue
            status = response.status_code
            if status >= 500 or status == 429:
                last_problem = f"HTTP {status}"
                continue
            if status >= 400:
                raise ArxivAPIError(f"HTTP {status}: {_error_detail(response.text)}")
            return response
        raise ArxivUnavailableError(
            f"arXiv unavailable after {attempts} attempts (last: {last_problem})"
        )

    async def _send(self, params: dict[str, str]) -> httpx.Response:
        async with self._lock:
            if self._last_request_at is not None:
                wait = self._min_interval_s - (self._clock() - self._last_request_at)
                if wait > 0:
                    await self._sleep(wait)
            self._last_request_at = self._clock()
            return await self._http.get(self._base_url, params=params)
