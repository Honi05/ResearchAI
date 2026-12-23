"""Ingest arXiv pages into the knowledge base, page by page."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date

import httpx

from radar.ingest.arxiv_client import MAX_PAGE_SIZE, ArxivClient, ArxivError, build_search_query
from radar.kb.store import KnowledgeBase
from radar.models import IngestResult, Paper

logger = logging.getLogger(__name__)


class IngestService:
    def __init__(self, kb: KnowledgeBase, client: ArxivClient) -> None:
        self._kb = kb
        self._client = client

    async def ingest(
        self,
        *,
        category: str | None = None,
        query: str | None = None,
        max_results: int = 100,
        since: date | None = None,
        page_size: int = 100,
    ) -> IngestResult:
        """Fetch up to `max_results` unique papers; upsert each page in one KB transaction.

        Fetch or KB failures stop pagination and are reported in `errors`; pages already
        upserted stay committed. Invalid arguments raise ValueError before any request.
        """
        if max_results < 1:
            raise ValueError(f"max_results must be >= 1, got {max_results}")
        if not 1 <= page_size <= MAX_PAGE_SIZE:
            raise ValueError(f"page_size must be in 1..{MAX_PAGE_SIZE}, got {page_size}")
        search_query = build_search_query(category=category, query=query, since=since)

        result = IngestResult()
        seen: set[str] = set()
        start = 0
        while result.fetched < max_results:
            want = min(page_size, max_results - result.fetched)
            try:
                page = await self._client.fetch_page(search_query, start=start, max_results=want)
            except (ArxivError, httpx.HTTPError) as exc:
                self._fail(result, f"fetch failed at start={start}: {exc}")
                break
            if not page:
                break
            page_start = start
            start += len(page)
            fresh: list[Paper] = []
            for paper in page:
                if paper.id not in seen and result.fetched + len(fresh) < max_results:
                    seen.add(paper.id)
                    fresh.append(paper)
            if not fresh:
                continue
            result.fetched += len(fresh)
            try:
                upserted = self._kb.upsert_papers(fresh)
            except sqlite3.Error as exc:
                self._fail(result, f"knowledge base write failed at start={page_start}: {exc}")
                break
            result.inserted += upserted.inserted
            result.updated += upserted.updated
            logger.info("ingested page start=%d: %d papers", page_start, len(fresh))
        return result

    @staticmethod
    def _fail(result: IngestResult, message: str) -> None:
        logger.error(message)
        result.errors.append(message)
