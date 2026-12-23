"""Input validation for MCP tool arguments.

Every validator raises `ToolError` with a message meant to be read by a human or an LLM;
FastMCP turns it into a `CallToolResult(isError=True)`.
"""

from __future__ import annotations

import re
from datetime import date
from urllib.parse import unquote

from mcp.server.fastmcp.exceptions import ToolError

from radar.kb.categories import is_valid_category

K_MIN = 1
K_MAX = 20
MAX_INGEST_RESULTS = 200
DEFAULT_HTTP_HOST = "127.0.0.1"

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VERSION_SUFFIX_RE = re.compile(r"v\d+$")


def validate_query(query: str) -> str:
    cleaned = query.strip()
    if not cleaned:
        raise ToolError("query must not be empty")
    return cleaned


def validate_k(k: int) -> int:
    if not K_MIN <= k <= K_MAX:
        raise ToolError(f"k must be between {K_MIN} and {K_MAX}, got {k}")
    return k


def parse_since(value: str | None) -> date | None:
    """Parse a strict `YYYY-MM-DD` date. `None` or blank means "no date filter"."""
    if value is None or not value.strip():
        return None
    cleaned = value.strip()
    if not _DATE_RE.match(cleaned):
        raise ToolError(f"since must be a date in YYYY-MM-DD format, got {value!r}")
    try:
        return date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ToolError(f"since is not a valid calendar date: {value!r} ({exc})") from exc


def _bad_category_message(bad: list[str]) -> str:
    return (
        f"invalid arXiv category {', '.join(repr(c) for c in bad)}; "
        "expected a form like 'cs.AI', 'cs.CL' or 'hep-th'"
    )


def validate_categories(categories: list[str] | None) -> list[str] | None:
    """Strip whitespace and reject malformed arXiv categories. Empty list means "no filter"."""
    if not categories:
        return None
    cleaned = [c.strip() for c in categories]
    bad = [c for c in cleaned if not is_valid_category(c)]
    if bad:
        raise ToolError(_bad_category_message(bad))
    return cleaned


def validate_category(category: str) -> str:
    cleaned = category.strip()
    if not is_valid_category(cleaned):
        raise ToolError(_bad_category_message([cleaned]))
    return cleaned


def validate_max_results(max_results: int) -> int:
    if not 1 <= max_results <= MAX_INGEST_RESULTS:
        raise ToolError(
            f"max_results must be between 1 and {MAX_INGEST_RESULTS}, got {max_results}"
        )
    return max_results


def normalize_paper_id(paper_id: str) -> str:
    """Return the versionless id for `2401.01234v2`, `arXiv:2401.01234`, `cs%2F0101001`, ..."""
    cleaned = unquote(paper_id).strip()
    if cleaned.lower().startswith("arxiv:"):
        cleaned = cleaned[len("arxiv:") :]
    cleaned = _VERSION_SUFFIX_RE.sub("", cleaned)
    if not cleaned:
        raise ToolError("paper_id must not be empty")
    return cleaned


def parse_http_addr(addr: str) -> tuple[str, int]:
    """Parse `host:port`, `:port` or `[ipv6]:port`. A missing host means 127.0.0.1."""
    host, sep, port_text = addr.strip().rpartition(":")
    if not sep:
        raise ValueError(f"invalid HTTP address {addr!r}: expected HOST:PORT or :PORT")
    host = host.strip("[]") or DEFAULT_HTTP_HOST
    try:
        port = int(port_text)
    except ValueError:
        raise ValueError(f"invalid HTTP address {addr!r}: port must be an integer") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"invalid HTTP address {addr!r}: port must be between 1 and 65535")
    return host, port
