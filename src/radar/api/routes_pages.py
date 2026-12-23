"""HTML pages: GET / (ask), GET /runs, GET /kb. HTMX requests get the inner fragment."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import RedirectResponse, Response
from starlette.concurrency import run_in_threadpool

from radar.api.render import PaperCard, category_rows
from radar.api.sse import citation_cards
from radar.api.state import RadarAppState, get_state
from radar.api.stats import chart_data, summarize_runs
from radar.api.templating import is_htmx, templates
from radar.api.threads import (
    THREAD_COOKIE,
    THREAD_COOKIE_MAX_AGE,
    new_thread_id,
    thread_from_cookie,
)
from radar.models import KBStats, RunRecord

logger = logging.getLogger(__name__)
router = APIRouter()

HISTORY_SCAN = 500  # recent runs scanned for this thread's history
HISTORY_TURNS = 20  # turns shown on the ask page
CHART_RUNS = 30  # bars in the latency chart


def _base_ctx(state: RadarAppState, active: str) -> dict[str, Any]:
    return {"active": active, "model": state.settings.model}


def _set_thread_cookie(response: Response, thread_id: str) -> None:
    response.set_cookie(
        THREAD_COOKIE, thread_id, max_age=THREAD_COOKIE_MAX_AGE, httponly=True, samesite="lax"
    )


@router.get("/", response_model=None)
async def ask_page(request: Request, new: bool = False) -> Response:
    state = get_state(request)
    if new:
        redirect = RedirectResponse("/", status_code=303)
        _set_thread_cookie(redirect, new_thread_id())
        return redirect

    thread_id = thread_from_cookie(request) or new_thread_id()
    recent = await run_in_threadpool(state.kb.list_runs, HISTORY_SCAN)
    turns: list[RunRecord] = sorted(
        (r for r in recent if r.thread_id == thread_id), key=lambda r: r.created_at
    )[-HISTORY_TURNS:]
    cards_by_run: dict[str, list[PaperCard]] = {
        r.run_id: await citation_cards(state.tools, r.citations) for r in turns
    }
    response = templates.TemplateResponse(
        request,
        "ask.html",
        {
            **_base_ctx(state, "ask"),
            "thread_id": thread_id,
            "turns": turns,
            "cards_by_run": cards_by_run,
        },
    )
    _set_thread_cookie(response, thread_id)
    return response


@router.get("/runs", response_model=None)
async def runs_page(request: Request, limit: Annotated[int, Query(ge=1, le=500)] = 50) -> Response:
    state = get_state(request)
    runs = await run_in_threadpool(state.kb.list_runs, limit)
    ctx = {
        **_base_ctx(state, "runs"),
        "runs": runs,
        "limit": limit,
        "summary": summarize_runs(runs),
        "chart": chart_data(runs[:CHART_RUNS]).model_dump(mode="json"),
    }
    name = "partials/_runs_body.html" if is_htmx(request) else "runs.html"
    return templates.TemplateResponse(request, name, ctx)


@router.get("/kb", response_model=None)
async def kb_page(request: Request) -> Response:
    state = get_state(request)
    stats: KBStats | None = None
    error: str | None = None
    try:
        stats = await state.tools.kb_stats()
    except Exception as exc:
        logger.exception("kb_stats via MCP failed")
        error = f"{type(exc).__name__}: {exc}"
    ctx = {
        **_base_ctx(state, "kb"),
        "stats": stats,
        "error": error,
        "categories": category_rows(stats) if stats else [],
    }
    name = "partials/_kb_stats.html" if is_htmx(request) else "kb.html"
    return templates.TemplateResponse(request, name, ctx)
