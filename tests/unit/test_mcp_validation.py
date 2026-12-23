from datetime import date

import pytest
from mcp.server.fastmcp.exceptions import ToolError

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


def test_validate_query_strips_and_rejects_blank() -> None:
    assert validate_query("  rag  ") == "rag"
    with pytest.raises(ToolError, match="query must not be empty"):
        validate_query("   ")


@pytest.mark.parametrize("k", [1, 5, 20])
def test_validate_k_accepts_bounds(k: int) -> None:
    assert validate_k(k) == k


@pytest.mark.parametrize("k", [0, -1, 21, 1000])
def test_validate_k_rejects_out_of_range(k: int) -> None:
    with pytest.raises(ToolError, match="k must be between 1 and 20"):
        validate_k(k)


def test_parse_since_valid_and_empty() -> None:
    assert parse_since("2024-02-29") == date(2024, 2, 29)
    assert parse_since(" 2024-01-01 ") == date(2024, 1, 1)
    assert parse_since(None) is None
    assert parse_since("") is None


@pytest.mark.parametrize("value", ["2024/01/01", "20240101", "yesterday", "2024-1-1"])
def test_parse_since_rejects_bad_format(value: str) -> None:
    with pytest.raises(ToolError, match="YYYY-MM-DD"):
        parse_since(value)


def test_parse_since_rejects_impossible_date() -> None:
    with pytest.raises(ToolError, match="not a valid calendar date"):
        parse_since("2023-02-29")


def test_validate_categories() -> None:
    assert validate_categories(None) is None
    assert validate_categories([]) is None
    assert validate_categories([" cs.AI", "hep-th "]) == ["cs.AI", "hep-th"]
    with pytest.raises(ToolError, match="invalid arXiv category 'cs AI'"):
        validate_categories(["cs.CL", "cs AI"])


def test_validate_category_single() -> None:
    assert validate_category(" cs.CL ") == "cs.CL"
    with pytest.raises(ToolError, match="invalid arXiv category"):
        validate_category("not a category!")


@pytest.mark.parametrize("n", [0, 201])
def test_validate_max_results_rejects(n: int) -> None:
    with pytest.raises(ToolError, match="max_results must be between 1 and 200"):
        validate_max_results(n)


def test_validate_max_results_accepts_bounds() -> None:
    assert validate_max_results(1) == 1
    assert validate_max_results(200) == 200


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2401.01234", "2401.01234"),
        ("2401.01234v3", "2401.01234"),
        (" arXiv:2401.01234v1 ", "2401.01234"),
        ("cs/0101001v2", "cs/0101001"),
        ("cs%2F0101001", "cs/0101001"),
    ],
)
def test_normalize_paper_id(raw: str, expected: str) -> None:
    assert normalize_paper_id(raw) == expected


def test_normalize_paper_id_rejects_blank() -> None:
    with pytest.raises(ToolError, match="paper_id must not be empty"):
        normalize_paper_id("  ")


@pytest.mark.parametrize(
    ("addr", "expected"),
    [
        (":8765", ("127.0.0.1", 8765)),
        ("0.0.0.0:8765", ("0.0.0.0", 8765)),
        ("localhost:9000", ("localhost", 9000)),
        ("[::1]:8765", ("::1", 8765)),
    ],
)
def test_parse_http_addr(addr: str, expected: tuple[str, int]) -> None:
    assert parse_http_addr(addr) == expected


@pytest.mark.parametrize("addr", ["8765", "host:", ":abc", ":0", ":70000"])
def test_parse_http_addr_rejects(addr: str) -> None:
    with pytest.raises(ValueError, match="invalid HTTP address"):
        parse_http_addr(addr)
