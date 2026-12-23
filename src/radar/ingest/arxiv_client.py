"""arXiv Atom API client: query building, feed parsing, polite HTTP with retries."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime

from radar.kb.categories import is_valid_category

ARXIV_API_URL = "https://export.arxiv.org/api/query"
MAX_PAGE_SIZE = 2000
_EARLIEST_SUBMISSION = date(1991, 1, 1)
_WORD_RE = re.compile(r"[\w.\-]+")


def build_search_query(
    *,
    category: str | None = None,
    query: str | None = None,
    since: date | None = None,
    until: date | None = None,
) -> str:
    """Build an arXiv `search_query` string. Raises ValueError on unusable input."""
    parts: list[str] = []
    if category is not None and category.strip():
        cat = category.strip()
        if not is_valid_category(cat):
            raise ValueError(f"invalid arXiv category: {category!r}")
        parts.append(f"cat:{cat}")
    if query is not None and query.strip():
        text = query.strip()
        if ":" in text:
            # Caller used arXiv field syntax (ti:, abs:, au:, all:, ...): pass through as a group.
            parts.append(f"({text})")
        else:
            words = _WORD_RE.findall(text)
            if not words:
                raise ValueError(f"query has no searchable words: {query!r}")
            parts.append("(" + " AND ".join(f"all:{w}" for w in words) + ")")
    if since is not None or until is not None:
        start = since if since is not None else _EARLIEST_SUBMISSION
        end = until if until is not None else datetime.now(UTC).date()
        if start > end:
            raise ValueError(f"since ({start}) is after until ({end})")
        parts.append(f"submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]")
    if not parts:
        raise ValueError("at least one of category, query, since or until is required")
    return " AND ".join(parts)
