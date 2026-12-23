"""POST /api/ask: run the graph and stream progress as Server-Sent Events."""

from __future__ import annotations

from fastapi import APIRouter, Request
from sse_starlette import EventSourceResponse

from radar.api.schemas import AskRequest
from radar.api.sse import ask_events
from radar.api.state import get_state
from radar.api.threads import new_thread_id, thread_from_cookie

router = APIRouter()

SSE_PING_S = 15


@router.post("/api/ask", response_model=None)
async def api_ask(request: Request, body: AskRequest) -> EventSourceResponse:
    state = get_state(request)
    thread_id = body.thread_id or thread_from_cookie(request) or new_thread_id()
    return EventSourceResponse(
        ask_events(state.runtime, state.tools, body.question, thread_id, state.ask_lock),
        ping=SSE_PING_S,
        headers={"X-Thread-Id": thread_id, "Cache-Control": "no-store"},
    )
