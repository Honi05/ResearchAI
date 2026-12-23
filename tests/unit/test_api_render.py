from datetime import UTC, datetime

from radar.api.render import (
    arxiv_url,
    category_rows,
    format_authors,
    format_dt,
    format_ms,
    linkify_citations,
    paper_card,
)
from radar.api.templating import STATIC_DIR, TEMPLATES_DIR, templates
from radar.models import KBStats, Paper


def test_linkify_single_and_multiple_ids() -> None:
    html = str(linkify_citations("BM25 works [2401.01234]; see also [2402.00001, cs/0101001]."))
    assert '<a class="cite" href="https://arxiv.org/abs/2401.01234"' in html
    assert ">2401.01234</a>]" in html
    assert 'href="https://arxiv.org/abs/2402.00001"' in html
    assert 'href="https://arxiv.org/abs/cs/0101001"' in html


def test_linkify_escapes_and_ignores_non_ids() -> None:
    html = str(linkify_citations("<script>x</script> [not an id] [1] [2401.01234v2]"))
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "[not an id]" in html
    assert "[1]" in html
    assert 'href="https://arxiv.org/abs/2401.01234v2"' in html


def test_linkify_plain_text_roundtrip() -> None:
    assert str(linkify_citations("no citations & fine")) == "no citations &amp; fine"


def test_format_helpers() -> None:
    assert format_ms(None) == "n/a"
    assert format_ms(842.4) == "842 ms"
    assert format_ms(3412) == "3.4 s"
    assert format_dt(None) == "never"
    assert format_dt(datetime(2026, 12, 23, 14, 5, tzinfo=UTC)) == "2026-12-23 14:05 UTC"
    assert format_authors([]) is None
    assert format_authors(["A", "B"]) == "A, B"
    assert format_authors(["A", "B", "C", "D"]) == "A, B, C et al."
    assert arxiv_url("2401.01234") == "https://arxiv.org/abs/2401.01234"


def test_paper_card_with_and_without_paper() -> None:
    p = Paper(
        id="2401.01234",
        title="A Title",
        abstract="x",
        authors=["Ada", "Bo"],
        published=datetime(2024, 1, 2, tzinfo=UTC),
        updated=datetime(2024, 1, 3, tzinfo=UTC),
    )
    card = paper_card("2401.01234", p)
    assert card == {
        "id": "2401.01234",
        "url": "https://arxiv.org/abs/2401.01234",
        "title": "A Title",
        "authors": "Ada, Bo",
        "published": "2024-01-02",
    }
    missing = paper_card("2401.99999", None)
    assert missing["title"] is None
    assert missing["url"] == "https://arxiv.org/abs/2401.99999"


def test_category_rows_sorted_and_scaled() -> None:
    stats = KBStats(
        doc_count=10,
        avg_doc_len=100.0,
        categories={"cs.AI": 4, "cs.CL": 8, "cs.LG": 4},
        earliest_published=None,
        latest_published=None,
        last_ingest=None,
    )
    rows = category_rows(stats, limit=2)
    assert rows == [
        {"name": "cs.CL", "count": 8, "pct": 100.0},
        {"name": "cs.AI", "count": 4, "pct": 50.0},
    ]


def test_template_env_has_filters_and_dirs() -> None:
    assert {"cite_links", "ms", "dt"} <= set(templates.env.filters)
    assert TEMPLATES_DIR.is_dir()
    assert STATIC_DIR.is_dir()
