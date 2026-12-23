"""In-process MCP server tests: real FastMCP server + real ClientSession over memory streams."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import TextContent
from pydantic import AnyUrl

from radar.kb.store import KnowledgeBase
from radar.models import IngestResult, KBStats, Paper

HIT_KEYS = {"id", "title", "snippet", "score", "published"}


def _text(result: Any) -> str:
    return " ".join(b.text for b in result.content if isinstance(b, TextContent))


async def test_default_server_lists_read_only_tools(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        tools = (await session.list_tools()).tools
    assert {t.name for t in tools} == {"search_papers", "get_paper", "kb_stats"}
    for tool in tools:
        assert tool.outputSchema is not None, f"{tool.name} must publish an outputSchema"
        assert tool.description


async def test_allow_write_registers_ingest_tool(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb, allow_write=True) as session:
        names = {t.name for t in (await session.list_tools()).tools}
    assert names == {"search_papers", "get_paper", "kb_stats", "ingest_arxiv"}


async def test_search_papers_structured_output(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("search_papers", {"query": "transformer attention"})
    assert result.isError is False
    assert result.structuredContent is not None
    # FastMCP wraps list return values under "result".
    assert set(result.structuredContent) == {"result"}
    hits = result.structuredContent["result"]
    assert hits, "expected at least one hit"
    assert set(hits[0]) == HIT_KEYS
    assert hits[0]["id"] == "2401.00001"
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


async def test_search_papers_k_limits_results(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("search_papers", {"query": "learning networks", "k": 1})
    assert result.structuredContent is not None
    assert len(result.structuredContent["result"]) <= 1


async def test_search_papers_category_and_since_filters(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        by_cat = await session.call_tool(
            "search_papers", {"query": "reinforcement learning robot", "categories": ["cs.CL"]}
        )
        by_date = await session.call_tool(
            "search_papers", {"query": "transformer attention", "since": "2024-02-01"}
        )
    assert by_cat.structuredContent == {"result": []}
    assert by_date.structuredContent is not None
    assert "2401.00001" not in {h["id"] for h in by_date.structuredContent["result"]}


async def test_search_papers_no_match_is_empty_list_not_error(
    mcp_kb: KnowledgeBase, connect
) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("search_papers", {"query": "zyxwvut qqqq"})
    assert result.isError is False
    assert result.structuredContent == {"result": []}


async def test_search_papers_blank_optional_args_mean_no_filter(
    mcp_kb: KnowledgeBase, connect
) -> None:
    # LLM tool callers often send "" / [] for optional arguments.
    async with connect(mcp_kb) as session:
        result = await session.call_tool(
            "search_papers", {"query": "transformer attention", "since": "", "categories": []}
        )
    assert result.isError is False
    assert result.structuredContent is not None
    assert result.structuredContent["result"][0]["id"] == "2401.00001"


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({"query": "rag", "k": 0}, "k must be between 1 and 20"),
        ({"query": "rag", "k": 21}, "k must be between 1 and 20"),
        ({"query": "rag", "since": "2024/01/01"}, "YYYY-MM-DD"),
        ({"query": "rag", "since": "2023-02-29"}, "not a valid calendar date"),
        ({"query": "rag", "categories": ["not a cat!"]}, "invalid arXiv category"),
        ({"query": "   "}, "query must not be empty"),
        ({"query": "rag", "k": "many"}, "validation error"),
        ({}, "query"),
    ],
)
async def test_search_papers_invalid_input_is_tool_error(
    mcp_kb: KnowledgeBase, connect, arguments: dict[str, Any], fragment: str
) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("search_papers", arguments)
    assert result.isError is True
    assert result.structuredContent is None
    assert fragment in _text(result)
    assert _text(result).startswith("Error executing tool search_papers: ")


async def test_get_paper_structured_output(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("get_paper", {"paper_id": "2402.00002"})
    assert result.isError is False
    paper = Paper.model_validate(result.structuredContent)
    assert paper.id == "2402.00002"
    assert paper.categories == ["cs.CL"]
    assert paper.published.tzinfo is not None


async def test_get_paper_accepts_versioned_id(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("get_paper", {"paper_id": "arXiv:2402.00002v3"})
    assert result.isError is False
    assert result.structuredContent is not None
    assert result.structuredContent["id"] == "2402.00002"


async def test_get_paper_unknown_id_is_tool_error(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("get_paper", {"paper_id": "9999.99999"})
    assert result.isError is True
    assert "Unknown paper id: 9999.99999" in _text(result)


async def test_kb_stats_structured_output(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("kb_stats", {})
    assert result.isError is False
    stats = KBStats.model_validate(result.structuredContent)
    assert stats.doc_count == 4
    assert stats.categories["cs.CL"] == 2


async def test_kb_stats_on_empty_kb(tmp_path, connect) -> None:
    with KnowledgeBase(tmp_path / "empty.db") as kb:
        async with connect(kb) as session:
            result = await session.call_tool("kb_stats", {})
            search = await session.call_tool("search_papers", {"query": "anything"})
    stats = KBStats.model_validate(result.structuredContent)
    assert stats.doc_count == 0
    assert stats.latest_published is None
    assert search.structuredContent == {"result": []}


class FakeIngestService:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def ingest(self, **kwargs: Any) -> IngestResult:
        self.calls.append(kwargs)
        return IngestResult(fetched=3, inserted=2, updated=1)


async def test_ingest_arxiv_calls_service(mcp_kb: KnowledgeBase, connect) -> None:
    fake = FakeIngestService()
    async with connect(mcp_kb, allow_write=True, ingest_service=fake) as session:
        result = await session.call_tool(
            "ingest_arxiv", {"category": " cs.AI ", "max_results": 200}
        )
    assert result.isError is False
    assert result.structuredContent == {"fetched": 3, "inserted": 2, "updated": 1, "errors": []}
    assert fake.calls == [{"category": "cs.AI", "query": None, "max_results": 200}]


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({}, "provide at least one of 'category' or 'query'"),
        ({"query": "   "}, "provide at least one of 'category' or 'query'"),
        ({"category": "cs.AI", "max_results": 201}, "max_results must be between 1 and 200"),
        ({"category": "cs.AI", "max_results": 0}, "max_results must be between 1 and 200"),
        ({"category": "bad category"}, "invalid arXiv category"),
    ],
)
async def test_ingest_arxiv_invalid_input(
    mcp_kb: KnowledgeBase, connect, arguments: dict[str, Any], fragment: str
) -> None:
    fake = FakeIngestService()
    async with connect(mcp_kb, allow_write=True, ingest_service=fake) as session:
        result = await session.call_tool("ingest_arxiv", arguments)
    assert result.isError is True
    assert fragment in _text(result)
    assert fake.calls == []


async def test_ingest_arxiv_not_callable_without_allow_write(
    mcp_kb: KnowledgeBase, connect
) -> None:
    async with connect(mcp_kb) as session:
        result = await session.call_tool("ingest_arxiv", {"category": "cs.AI"})
    assert result.isError is True
    assert "Unknown tool: ingest_arxiv" in _text(result)


async def test_paper_resource(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        templates = (await session.list_resource_templates()).resourceTemplates
        result = await session.read_resource(AnyUrl("paper://2401.00001"))
    assert "paper://{paper_id}" in {t.uriTemplate for t in templates}
    text = result.contents[0].text  # type: ignore[union-attr]
    assert text.startswith("# Transformer Attention Scaling Laws")
    assert "arXiv:2401.00001" in text
    assert "transformer attention heads" in text


async def test_paper_resource_old_style_id_url_encoded(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        result = await session.read_resource(AnyUrl("paper://cs%2F0101001"))
    assert "Classic Perceptron Networks" in result.contents[0].text  # type: ignore[union-attr]


async def test_paper_resource_unknown_id_raises(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        with pytest.raises(McpError, match="Unknown paper id"):
            await session.read_resource(AnyUrl("paper://9999.99999"))


async def test_stats_resource_is_json(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        resources = (await session.list_resources()).resources
        result = await session.read_resource(AnyUrl("kb://stats"))
    assert "kb://stats" in {str(r.uri) for r in resources}
    payload = json.loads(result.contents[0].text)  # type: ignore[union-attr]
    assert KBStats.model_validate(payload).doc_count == 4


async def test_research_brief_prompt(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        prompts = (await session.list_prompts()).prompts
        result = await session.get_prompt("research_brief", {"topic": "RAG", "days": "3"})
    assert "research_brief" in {p.name for p in prompts}
    text = result.messages[0].content.text  # type: ignore[union-attr]
    assert '"RAG"' in text
    assert "last 3 days" in text
    assert "search_papers" in text
    assert re.search(r'since="\d{4}-\d{2}-\d{2}"', text)


async def test_research_brief_rejects_bad_days(mcp_kb: KnowledgeBase, connect) -> None:
    async with connect(mcp_kb) as session:
        with pytest.raises(McpError, match="days must be between 1 and 365"):
            await session.get_prompt("research_brief", {"topic": "RAG", "days": "0"})
