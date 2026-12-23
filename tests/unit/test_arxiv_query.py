import re
from datetime import date

import pytest

from radar.ingest.arxiv_client import build_search_query


def test_category_only() -> None:
    assert build_search_query(category="cs.AI") == "cat:cs.AI"


def test_category_is_stripped() -> None:
    assert build_search_query(category="  cs.CL ") == "cat:cs.CL"


@pytest.mark.parametrize("bad", ["CS.AI", "cs.AI OR cat:x", "cs AI", "cs.AI)"])
def test_invalid_category_raises(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid arXiv category"):
        build_search_query(category=bad)


def test_free_text_becomes_anded_all_terms() -> None:
    assert (
        build_search_query(query="retrieval augmented generation")
        == "(all:retrieval AND all:augmented AND all:generation)"
    )


def test_free_text_strips_punctuation_but_keeps_hyphens() -> None:
    assert build_search_query(query='LLaMA-3, "agents"!') == "(all:LLaMA-3 AND all:agents)"


def test_field_syntax_is_passed_through_as_group() -> None:
    assert (
        build_search_query(query="ti:transformer OR abs:attention")
        == "(ti:transformer OR abs:attention)"
    )


def test_query_without_words_raises() -> None:
    with pytest.raises(ValueError, match="no searchable words"):
        build_search_query(query="!!! ???")


def test_blank_query_is_ignored() -> None:
    assert build_search_query(category="cs.AI", query="   ") == "cat:cs.AI"


def test_date_window() -> None:
    assert (
        build_search_query(since=date(2026, 12, 16), until=date(2026, 12, 23))
        == "submittedDate:[202612160000 TO 202612232359]"
    )


def test_since_only_runs_until_today() -> None:
    q = build_search_query(since=date(2026, 12, 16))
    assert re.fullmatch(r"submittedDate:\[202612160000 TO \d{8}2359\]", q)


def test_until_only_starts_at_arxiv_epoch() -> None:
    q = build_search_query(until=date(2026, 1, 31))
    assert q == "submittedDate:[199101010000 TO 202601312359]"


def test_combined_parts_are_anded_in_fixed_order() -> None:
    q = build_search_query(
        category="cs.CL",
        query="rag",
        since=date(2026, 12, 16),
        until=date(2026, 12, 23),
    )
    assert q == "cat:cs.CL AND (all:rag) AND submittedDate:[202612160000 TO 202612232359]"


def test_since_after_until_raises() -> None:
    with pytest.raises(ValueError, match="after"):
        build_search_query(since=date(2026, 12, 24), until=date(2026, 12, 23))


def test_nothing_given_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_search_query()
