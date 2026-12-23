from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from radar.ingest.arxiv_client import (
    ArxivAPIError,
    ArxivParseError,
    extract_arxiv_id,
    parse_feed,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://arxiv.org/abs/2401.01234v2", "2401.01234"),
        ("http://arxiv.org/abs/2401.01234", "2401.01234"),
        ("https://arxiv.org/abs/2612.37726v12", "2612.37726"),
        ("http://arxiv.org/abs/0704.0001v1", "0704.0001"),
        ("http://arxiv.org/abs/cs/0101001v1", "cs/0101001"),
        ("http://arxiv.org/abs/math.GT/0309136v1", "math.GT/0309136"),
        ("http://arxiv.org/abs/hep-th/9901001", "hep-th/9901001"),
        ("2401.01234v3", "2401.01234"),
        ("cs/0101001", "cs/0101001"),
        ("  2401.01234v1\n", "2401.01234"),
    ],
)
def test_extract_arxiv_id(raw: str, expected: str) -> None:
    assert extract_arxiv_id(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "https://arxiv.org/api/errors#bad", "http://arxiv.org/abs/", "http://example.com/x"],
)
def test_extract_arxiv_id_rejects_garbage(raw: str) -> None:
    with pytest.raises(ValueError):
        extract_arxiv_id(raw)


def test_parse_page1_basic_fields(arxiv_feed: Callable[[str], str]) -> None:
    papers = parse_feed(arxiv_feed("page1.xml"))
    assert [p.id for p in papers] == ["2612.37726", "2612.31234", "2612.37656"]
    first = papers[0]
    assert first.title.startswith('Is Holm Correction the New "Delve"?')
    assert first.authors == ["Mona Schirmer", "Edward Eichhorn", "Metod Jazbec"]
    assert first.categories == ["cs.AI", "cs.CL"]
    assert first.pdf_url == "https://arxiv.org/pdf/2612.37726v1"
    assert first.published == datetime(2026, 12, 22, 18, 55, 53, tzinfo=UTC)
    assert first.ingested_at is None


def test_parse_normalizes_whitespace(arxiv_feed: Callable[[str], str]) -> None:
    paper = parse_feed(arxiv_feed("page1.xml"))[1]
    assert paper.title == "Retrieval-Augmented Generation for Long-Context Question Answering"
    assert paper.abstract.startswith("We study retrieval-augmented generation (RAG) when the ")
    assert "  " not in paper.abstract and "\n" not in paper.abstract
    assert paper.abstract.endswith("three QA benchmarks.")
    assert paper.authors == ["Ada Lovelace", "Alan Turing"]


def test_parse_versioned_entry_keeps_both_dates_in_utc(arxiv_feed: Callable[[str], str]) -> None:
    paper = parse_feed(arxiv_feed("page1.xml"))[1]
    assert paper.published == datetime(2026, 12, 10, 14, 30, tzinfo=UTC)
    assert paper.updated == datetime(2026, 12, 21, 9, 12, tzinfo=UTC)
    assert paper.published.tzinfo is UTC and paper.updated.tzinfo is UTC


def test_parse_categories_primary_first_and_drops_acm_codes(
    arxiv_feed: Callable[[str], str],
) -> None:
    papers = parse_feed(arxiv_feed("page1.xml"))
    assert papers[1].categories == ["cs.CL", "cs.LG"]
    assert papers[2].categories == ["cs.GT", "cs.CL"]


def test_parse_old_style_id(arxiv_feed: Callable[[str], str]) -> None:
    papers = parse_feed(arxiv_feed("page2.xml"))
    old = papers[1]
    assert old.id == "cs/0101001"
    assert old.authors == ["Jorge J. Moré"]
    assert old.categories == ["cs.MS"]
    assert old.pdf_url == "https://arxiv.org/pdf/cs/0101001v1"
    assert old.published == datetime(2001, 1, 3, 17, 33, 59, tzinfo=UTC)


def test_parse_empty_feed(arxiv_feed: Callable[[str], str]) -> None:
    assert parse_feed(arxiv_feed("empty.xml")) == []


def test_parse_error_feed_raises_api_error(arxiv_feed: Callable[[str], str]) -> None:
    with pytest.raises(ArxivAPIError, match="max_results must be non-negative"):
        parse_feed(arxiv_feed("error_400.xml"))


@pytest.mark.parametrize("body", ["", "<html><body>Service Unavailable", "not xml <<"])
def test_parse_garbage_raises_parse_error(body: str) -> None:
    with pytest.raises(ArxivParseError):
        parse_feed(body)


def test_parse_never_fetches_url_like_input() -> None:
    # feedparser.parse("https://...") would perform an HTTP request; parse_feed must not.
    with pytest.raises(ArxivParseError):
        parse_feed("https://export.arxiv.org/api/query?search_query=cat:cs.AI")


def test_parse_skips_malformed_entry_but_keeps_good_ones() -> None:
    xml = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2612.00001v1</id>
    <title>No published date here</title>
    <summary>Broken.</summary>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2612.00002v1</id>
    <title>Fine paper</title>
    <summary>Fine.</summary>
    <published>2026-12-01T00:00:00Z</published>
  </entry>
</feed>"""
    papers = parse_feed(xml)
    assert [p.id for p in papers] == ["2612.00002"]
    assert papers[0].updated == papers[0].published
    assert papers[0].pdf_url is None
    assert papers[0].authors == [] and papers[0].categories == []
