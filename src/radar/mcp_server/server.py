"""Research Radar MCP server built on the official `mcp` SDK (FastMCP, mcp 1.x).

Tools return Pydantic models, so FastMCP publishes an `outputSchema` and returns
`structuredContent`. Validation failures raise `ToolError`; FastMCP reports them as
`isError=True` results whose text is `"Error executing tool <name>: <message>"`.
"""

from __future__ import annotations

import logging
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from radar.ingest.arxiv_client import ArxivClient
from radar.ingest.service import IngestService
from radar.kb.store import KnowledgeBase
from radar.mcp_server.errors import UNKNOWN_PAPER_PREFIX
from radar.mcp_server.validation import (
    normalize_paper_id,
    parse_since,
    validate_categories,
    validate_category,
    validate_k,
    validate_max_results,
    validate_query,
)
from radar.models import Hit, IngestResult, KBStats, Paper

logger = logging.getLogger(__name__)

SERVER_NAME = "research-radar"

INSTRUCTIONS = """\
Research Radar: a local knowledge base of recent arXiv papers (titles + abstracts).
Use `search_papers` (BM25 keyword search; prefer specific keywords over full sentences),
then `get_paper` for full abstracts. `kb_stats` shows what the knowledge base covers.
Cite papers by their arXiv id, e.g. [2401.01234]."""


def build_server(
    kb: KnowledgeBase,
    *,
    allow_write: bool = False,
    ingest_service: IngestService | None = None,
) -> FastMCP[Any]:
    """Create the Research Radar FastMCP server bound to `kb`.

    `ingest_arxiv` is registered only when `allow_write` is true. Without an
    `ingest_service`, each `ingest_arxiv` call opens its own `ArxivClient`.
    """
    mcp: FastMCP[Any] = FastMCP(SERVER_NAME, instructions=INSTRUCTIONS, log_level="WARNING")

    @mcp.tool()
    def search_papers(
        query: str,
        k: int = 5,
        categories: list[str] | None = None,
        since: str | None = None,
    ) -> list[Hit]:
        """Search the arXiv knowledge base with BM25 keyword ranking.

        Args:
            query: Keywords, e.g. "retrieval augmented generation evaluation".
            k: Number of results, 1-20.
            categories: Optional arXiv categories to restrict to, e.g. ["cs.CL"].
            since: Optional earliest publication date, YYYY-MM-DD.

        Returns hits (id, title, snippet, score, published), best first. An empty
        list means nothing matched.
        """
        cleaned_query = validate_query(query)
        validate_k(k)
        cats = validate_categories(categories)
        since_date = parse_since(since)
        hits = kb.search(cleaned_query, k, categories=cats, since=since_date)
        logger.info("search_papers query=%r k=%d -> %d hits", cleaned_query, k, len(hits))
        return hits

    @mcp.tool()
    def get_paper(paper_id: str) -> Paper:
        """Fetch one paper (title, abstract, authors, categories, dates) by arXiv id.

        Versioned ids such as "2401.01234v2" resolve to "2401.01234".
        """
        pid = normalize_paper_id(paper_id)
        paper = kb.get(pid)
        if paper is None:
            raise ToolError(f"{UNKNOWN_PAPER_PREFIX}: {pid}")
        return paper

    @mcp.tool()
    def kb_stats() -> KBStats:
        """Knowledge-base coverage: paper count, per-category counts, date range, last ingest."""
        return kb.stats()

    if allow_write:

        @mcp.tool()
        async def ingest_arxiv(
            category: str | None = None,
            query: str | None = None,
            max_results: int = 50,
        ) -> IngestResult:
            """Fetch recent papers from the arXiv API into the knowledge base (write tool).

            Args:
                category: arXiv category such as "cs.AI".
                query: Free-text arXiv query. At least one of category/query is required.
                max_results: Number of papers to fetch, 1-200.
            """
            cat = validate_category(category) if category is not None else None
            q = query.strip() if query is not None and query.strip() else None
            if cat is None and q is None:
                raise ToolError("provide at least one of 'category' or 'query'")
            validate_max_results(max_results)
            logger.info("ingest_arxiv category=%r query=%r max=%d", cat, q, max_results)
            if ingest_service is not None:
                return await ingest_service.ingest(category=cat, query=q, max_results=max_results)
            async with ArxivClient() as client:
                return await IngestService(kb, client).ingest(
                    category=cat, query=q, max_results=max_results
                )

    return mcp
