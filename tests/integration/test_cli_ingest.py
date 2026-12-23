import functools
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

import radar.cli
from radar.cli import app
from radar.ingest.arxiv_client import ArxivClient
from radar.kb.store import KnowledgeBase
from radar.models import Paper

runner = CliRunner()


@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "radar.db"
    monkeypatch.setenv("RADAR_DB_PATH", str(path))
    return path


def test_ingest_fetches_and_stores(db_path: Path, arxiv_feed: Callable[[str], str]) -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(host="export.arxiv.org", path="/api/query").mock(
            return_value=httpx.Response(200, text=arxiv_feed("page1.xml"))
        )
        result = runner.invoke(
            app, ["ingest", "--category", "cs.CL", "--max-results", "3", "--days", "7"]
        )
    assert result.exit_code == 0, result.output
    assert "Fetched 3, inserted 3, updated 0" in result.output
    assert route.call_count == 1
    params = route.calls[0].request.url.params
    assert params["max_results"] == "3"
    assert params["search_query"].startswith("cat:cs.CL AND submittedDate:[")
    with KnowledgeBase(db_path) as kb:
        assert kb.stats().doc_count == 3


def test_ingest_with_query_only(db_path: Path, arxiv_feed: Callable[[str], str]) -> None:
    with respx.mock as mock:
        route = mock.get(host="export.arxiv.org", path="/api/query").mock(
            return_value=httpx.Response(200, text=arxiv_feed("page1.xml"))
        )
        result = runner.invoke(app, ["ingest", "-q", "retrieval augmented", "-n", "3"])
    assert result.exit_code == 0, result.output
    assert route.calls[0].request.url.params["search_query"] == (
        "(all:retrieval AND all:augmented)"
    )


def test_ingest_requires_category_or_query(db_path: Path) -> None:
    result = runner.invoke(app, ["ingest", "--days", "7"])
    assert result.exit_code == 2
    assert "--category" in result.output


def test_ingest_rejects_invalid_category(db_path: Path) -> None:
    with respx.mock as mock:
        route = mock.get(host="export.arxiv.org", path="/api/query")
        result = runner.invoke(app, ["ingest", "--category", "CS AI"])
    assert result.exit_code == 2
    assert "invalid arXiv category" in result.output
    assert route.call_count == 0


def test_ingest_rejects_out_of_range_max_results(db_path: Path) -> None:
    result = runner.invoke(app, ["ingest", "-c", "cs.AI", "--max-results", "0"])
    assert result.exit_code == 2


def test_ingest_reports_arxiv_outage_with_exit_code_1(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No retries so the test does not wait through real backoff sleeps.
    monkeypatch.setattr(radar.cli, "ArxivClient", functools.partial(ArxivClient, max_retries=0))
    with respx.mock as mock:
        mock.get(host="export.arxiv.org", path="/api/query").mock(return_value=httpx.Response(503))
        result = runner.invoke(app, ["ingest", "-c", "cs.AI"])
    assert result.exit_code == 1
    assert "Fetched 0, inserted 0, updated 0" in result.output
    assert "HTTP 503" in result.output


def _paper(pid: str, cats: list[str]) -> Paper:
    ts = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    return Paper(
        id=pid,
        title=f"Paper {pid}",
        abstract="An abstract about retrieval.",
        categories=cats,
        published=ts,
        updated=ts,
    )


def test_kb_stats_shows_counts_and_categories(db_path: Path) -> None:
    with KnowledgeBase(db_path) as kb:
        kb.upsert_papers(
            [_paper("2612.00001", ["cs.CL", "cs.AI"]), _paper("2612.00002", ["cs.CL"])]
        )
    result = runner.invoke(app, ["kb", "stats"])
    assert result.exit_code == 0, result.output
    assert "Documents" in result.output
    assert "2026-12-20 12:00 UTC" in result.output
    lines = result.output.splitlines()
    assert any("cs.CL" in line and "2" in line for line in lines)
    assert any("cs.AI" in line and "1" in line for line in lines)


def test_kb_stats_on_empty_kb(db_path: Path) -> None:
    result = runner.invoke(app, ["kb", "stats"])
    assert result.exit_code == 0, result.output
    assert "Documents" in result.output
    assert any("Documents" in line and "0" in line for line in result.output.splitlines())
