"""POST /api/ingest: fetch from arXiv into the KB. JSON for API clients, a fragment for HTMX."""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import parse_qsl

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from radar.api.schemas import IngestRequest, error_messages
from radar.api.state import get_state
from radar.api.templating import is_htmx, templates
from radar.models import IngestResult

logger = logging.getLogger(__name__)
router = APIRouter()

KB_UPDATED_EVENT = "kb-updated"


async def read_payload(request: Request) -> dict[str, Any]:
    """JSON body or urlencoded form body (HTMX default), without python-multipart."""
    raw = await request.body()
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("application/json"):
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"body is not valid JSON: {exc.msg}") from exc
        if not isinstance(data, dict):
            raise ValueError("body must be a JSON object")
        return data
    return dict(parse_qsl(raw.decode("utf-8", errors="replace"), keep_blank_values=True))


def _respond(
    request: Request,
    status: int,
    *,
    result: IngestResult | None = None,
    errors: list[str] | None = None,
    headers: dict[str, str] | None = None,
) -> Response:
    if is_htmx(request):
        return templates.TemplateResponse(
            request,
            "partials/_ingest_result.html",
            {"result": result, "errors": errors or []},
            status_code=status,
            headers=headers,
        )
    if result is not None:
        return JSONResponse(result.model_dump(mode="json"), status_code=status, headers=headers)
    return JSONResponse({"detail": errors or []}, status_code=status, headers=headers)


def csrf_rejection(request: Request) -> str | None:
    """Why a state-changing request looks forged (cross-site), else ``None``.

    Browsers send ``Sec-Fetch-Site``; a cross-site page can still post a plain HTML form
    (no CORS preflight), so form bodies must also carry HTMX's ``HX-Request`` header, which
    a cross-site page cannot set without a preflight. JSON bodies already need a preflight.
    """
    if request.headers.get("sec-fetch-site", "").lower() == "cross-site":
        return "Cross-site requests are not allowed."
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("application/json") and not is_htmx(request):
        return "Form posts are accepted only from the web UI (missing HX-Request header)."
    return None


@router.post("/api/ingest", response_model=None)
async def api_ingest(request: Request) -> Response:
    state = get_state(request)
    if (reason := csrf_rejection(request)) is not None:
        logger.warning("rejected POST /api/ingest: %s", reason)
        return _respond(request, 403, errors=[reason])
    try:
        req = IngestRequest.model_validate(await read_payload(request))
    except ValueError as exc:  # ValidationError is a ValueError subclass
        msgs = error_messages(exc) if isinstance(exc, ValidationError) else [str(exc)]
        return _respond(request, 422, errors=msgs)

    if state.ingest_lock.locked():
        return _respond(
            request, 409, errors=["An ingest is already running. Try again when it finishes."]
        )

    async with state.ingest_lock:
        try:
            result = await state.ingest_fn(state.kb, req)
        except Exception as exc:
            logger.exception("ingest failed")
            return _respond(request, 502, errors=[f"Ingest failed: {type(exc).__name__}: {exc}"])

    return _respond(request, 200, result=result, headers={"HX-Trigger": KB_UPDATED_EVENT})
