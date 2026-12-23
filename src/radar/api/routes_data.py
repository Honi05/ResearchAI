"""JSON read endpoints: GET /api/runs and GET /api/kb/stats."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from radar.api.state import get_state
from radar.api.stats import summarize_runs

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/api/runs")
async def api_runs(
    request: Request, limit: Annotated[int, Query(ge=1, le=500)] = 50
) -> dict[str, Any]:
    state = get_state(request)
    runs = await run_in_threadpool(state.kb.list_runs, limit)
    return {
        "runs": [r.model_dump(mode="json") for r in runs],
        "summary": summarize_runs(runs).model_dump(mode="json"),
    }


@router.get("/api/kb/stats", response_model=None)
async def api_kb_stats(request: Request) -> JSONResponse:
    state = get_state(request)
    try:
        stats = await state.tools.kb_stats()
    except Exception as exc:
        logger.exception("kb_stats via MCP failed")
        return JSONResponse(
            {"detail": f"Knowledge base stats are unavailable: {exc}"}, status_code=503
        )
    return JSONResponse(stats.model_dump(mode="json"))
