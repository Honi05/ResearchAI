"""Presentation helpers shared by Jinja templates and the SSE stream."""

from __future__ import annotations

import re
from datetime import datetime
from typing import TypedDict

from markupsafe import Markup, escape

from radar.models import KBStats, Paper

ARXIV_ABS = "https://arxiv.org/abs/"

# New-style (2401.01234) and old-style (cs/0101001, math.GT/0309136) ids, optional version.
_ARXIV_ID = r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?"
ARXIV_ID_RE = re.compile(rf"^{_ARXIV_ID}$")
_BRACKET_RE = re.compile(r"\[([^\[\]]{1,200})\]")
_SPLIT_RE = re.compile(r"\s*[,;]\s*")


class PaperCard(TypedDict):
    id: str
    url: str
    title: str | None
    authors: str | None
    published: str | None


class CategoryRow(TypedDict):
    name: str
    count: int
    pct: float


def arxiv_url(paper_id: str) -> str:
    return ARXIV_ABS + paper_id


def linkify_citations(text: str) -> Markup:
    """Escape `text`, turning bracketed arXiv ids like `[2401.01234]` or
    `[2401.01234, cs/0101001]` into links. Brackets holding anything else stay text."""
    parts: list[Markup] = []
    pos = 0
    for m in _BRACKET_RE.finditer(text):
        ids = _SPLIT_RE.split(m.group(1).strip())
        if not ids or not all(ARXIV_ID_RE.match(i) for i in ids):
            continue
        parts.append(escape(text[pos : m.start()]))
        links = Markup(", ").join(
            Markup('<a class="cite" href="{url}" target="_blank" rel="noopener">{id}</a>').format(
                url=arxiv_url(i), id=i
            )
            for i in ids
        )
        parts.append(Markup("[") + links + Markup("]"))
        pos = m.end()
    parts.append(escape(text[pos:]))
    return Markup("").join(parts)


def format_ms(value: float | None) -> str:
    """842.4 -> '842 ms'; 3412 -> '3.4 s'; None -> 'n/a'."""
    if value is None:
        return "n/a"
    if value < 1000:
        return f"{value:.0f} ms"
    return f"{value / 1000:.1f} s"


def format_dt(value: datetime | None) -> str:
    if value is None:
        return "never"
    return value.strftime("%Y-%m-%d %H:%M UTC")


def format_authors(authors: list[str], limit: int = 3) -> str | None:
    if not authors:
        return None
    if len(authors) <= limit:
        return ", ".join(authors)
    return ", ".join(authors[:limit]) + " et al."


def paper_card(paper_id: str, paper: Paper | None) -> PaperCard:
    """Card data for a cited paper; `paper` is None when the lookup failed."""
    if paper is None:
        return PaperCard(
            id=paper_id, url=arxiv_url(paper_id), title=None, authors=None, published=None
        )
    return PaperCard(
        id=paper.id,
        url=arxiv_url(paper.id),
        title=paper.title,
        authors=format_authors(paper.authors),
        published=paper.published.date().isoformat(),
    )


def category_rows(stats: KBStats, limit: int = 12) -> list[CategoryRow]:
    """Top categories by paper count; pct is relative to the largest (for bar widths)."""
    top = sorted(stats.categories.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    if not top:
        return []
    biggest = top[0][1] or 1
    return [
        CategoryRow(name=name, count=count, pct=round(100.0 * count / biggest, 1))
        for name, count in top
    ]
