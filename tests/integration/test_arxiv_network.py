import re

import pytest

from radar.ingest.arxiv_client import ArxivClient, build_search_query

pytestmark = pytest.mark.network

ID_RE = re.compile(r"^(\d{4}\.\d{4,5}|[a-z][a-z\-]*(\.[A-Za-z\-]+)?/\d{7})$")


async def test_live_arxiv_returns_parseable_page() -> None:
    async with ArxivClient() as client:
        papers = await client.fetch_page(
            build_search_query(category="cs.CL"), start=0, max_results=2
        )
    assert len(papers) == 2
    for paper in papers:
        assert ID_RE.match(paper.id), paper.id
        assert paper.title and paper.abstract
        assert "cs.CL" in paper.categories
        assert paper.published.tzinfo is not None
