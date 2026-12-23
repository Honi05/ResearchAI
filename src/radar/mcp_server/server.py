"""Research Radar MCP server built on the official `mcp` SDK (FastMCP, mcp 1.x).

Tools return Pydantic models, so FastMCP publishes an `outputSchema` and returns
`structuredContent`. Validation failures raise `ToolError`; FastMCP reports them as
`isError=True` results whose text is `"Error executing tool <name>: <message>"`.
"""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime, timedelta
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ResourceError, ToolError
from mcp.server.transport_security import TransportSecuritySettings

from radar.config import Settings
from radar.ingest.arxiv_client import ArxivClient
from radar.ingest.service import IngestService
from radar.kb.store import KnowledgeBase
from radar.mcp_server.errors import UNKNOWN_PAPER_PREFIX
from radar.mcp_server.validation import (
    normalize_paper_id,
    parse_http_addr,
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
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

INSTRUCTIONS = """\
Research Radar: a local knowledge base of recent arXiv papers (titles + abstracts).
Use `search_papers` (BM25 keyword search; prefer specific keywords over full sentences),
then `get_paper` for full abstracts. `kb_stats` shows what the knowledge base covers.
Cite papers by their arXiv id, e.g. [2401.01234]."""


def render_paper(paper: Paper) -> str:
    """Markdown view of a paper, served by the `paper://{paper_id}` resource."""
    authors = ", ".join(paper.authors) if paper.authors else "unknown authors"
    categories = ", ".join(paper.categories) if paper.categories else "uncategorized"
    return (
        f"# {paper.title}\n\n"
        f"arXiv:{paper.id} | published {paper.published.date().isoformat()} | {categories}\n"
        f"Authors: {authors}\n\n"
        f"{paper.abstract}\n"
    )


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

    @mcp.resource(
        "paper://{paper_id}",
        name="paper",
        description="Title, metadata and abstract of one paper. Old-style ids: paper://cs%2F0101001",
        mime_type="text/markdown",
    )
    def paper_resource(paper_id: str) -> str:
        # FastMCP matches {paper_id} with [^/]+, so ids containing "/" arrive URL-encoded;
        # normalize_paper_id unquotes them.
        pid = normalize_paper_id(paper_id)
        paper = kb.get(pid)
        if paper is None:
            raise ResourceError(f"{UNKNOWN_PAPER_PREFIX}: {pid}")
        return render_paper(paper)

    @mcp.resource(
        "kb://stats",
        name="kb_stats",
        description="Knowledge-base statistics as JSON (same data as the kb_stats tool).",
        mime_type="application/json",
    )
    def stats_resource() -> str:
        return kb.stats().model_dump_json(indent=2)

    @mcp.prompt(
        name="research_brief", description="Write a cited brief on a topic's recent papers."
    )
    def research_brief(topic: str, days: int = 7) -> str:
        if not 1 <= days <= 365:
            raise ValueError(f"days must be between 1 and 365, got {days}")
        since = (datetime.now(UTC).date() - timedelta(days=days)).isoformat()
        return (
            f'Write a short research brief on "{topic}" covering arXiv papers from the last '
            f"{days} days (published on or after {since}).\n\n"
            f"1. Call `search_papers` with a focused keyword query for the topic, k=10, "
            f'since="{since}".\n'
            "2. Call `get_paper` for the 3-5 most relevant hits to read their full abstracts.\n"
            "3. Summarize the main themes, notable methods and open questions in 3-6 bullets.\n"
            "4. Cite every claim with arXiv ids in square brackets, e.g. [2401.01234]. Cite only "
            "ids returned by the tools. If fewer than two relevant papers exist, say the "
            "evidence is insufficient instead of guessing."
        )

    return mcp


def configure_logging(level: str) -> None:
    """Send all logging to stderr; stdout is the MCP stdio channel and must stay clean."""
    logging.basicConfig(
        stream=sys.stderr,
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    if level.upper() != "DEBUG":
        # The SDK logs every request at INFO ("Processing request of type ...").
        logging.getLogger("mcp").setLevel(logging.WARNING)


def transport_security_for(host: str) -> TransportSecuritySettings | None:
    """DNS-rebinding protection on loopback; off for 0.0.0.0 (docker), where Host varies."""
    if host in LOOPBACK_HOSTS:
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
            allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
        )
    return None


def run_server(settings: Settings, *, http: str | None = None, allow_write: bool = False) -> None:
    """Serve on stdio when `http` is None, else streamable HTTP at http://HOST:PORT/mcp."""
    configure_logging(settings.log_level)
    kb = KnowledgeBase(settings.db_path)
    try:
        server = build_server(kb, allow_write=allow_write)
        if http is None:
            logger.info("research-radar MCP server on stdio (db=%s)", settings.db_path)
            server.run("stdio")
            return
        host, port = parse_http_addr(http)
        server.settings.host = host
        server.settings.port = port
        server.settings.transport_security = transport_security_for(host)
        logger.info(
            "research-radar MCP server on http://%s:%d/mcp (db=%s)", host, port, settings.db_path
        )
        server.run("streamable-http")
    finally:
        kb.close()
