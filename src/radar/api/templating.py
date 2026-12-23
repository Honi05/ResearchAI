"""Jinja environment for the web UI (templates live in radar/web/templates)."""

from __future__ import annotations

from pathlib import Path

from fastapi import Request
from fastapi.templating import Jinja2Templates

from radar.api.render import format_dt, format_ms, linkify_citations

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"

templates = Jinja2Templates(directory=TEMPLATES_DIR)
templates.env.filters["cite_links"] = linkify_citations
templates.env.filters["ms"] = format_ms
templates.env.filters["dt"] = format_dt


def is_htmx(request: Request) -> bool:
    """True for HTMX-initiated requests (they want an HTML fragment, not a page)."""
    return request.headers.get("HX-Request") == "true"
