"""Turn a Runtime's GraphEvent stream into Server-Sent Events.

Wire format (one JSON object per `data:` line):
  event: node   data: {"node": "<name>", ...GraphEvent.data}
  event: token  data: {"text": "<chunk>"}
  event: final  data: {"run": <RunRecord json>, "papers": [<PaperCard>, ...]}
  event: error  data: {"message": "<what went wrong>", "node": "<name>" | null}
Exactly one terminal event (final or error) ends every stream.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Sequence
from typing import Any

from sse_starlette import ServerSentEvent

from radar.api.render import PaperCard, paper_card
from radar.api.state import AskRuntime
from radar.graph.events import GraphEvent
from radar.mcp_client import RadarTools
from radar.models import RunRecord

logger = logging.getLogger(__name__)

PAPER_LOOKUP_TIMEOUT_S = 5.0


def _sse(event: str, payload: dict[str, Any]) -> ServerSentEvent:
    return ServerSentEvent(data=json.dumps(payload, default=str), event=event)


def token_text(data: dict[str, Any]) -> str:
    """Token chunk text; tolerant of the key the runtime uses ("text", "content" or "delta")."""
    for key in ("text", "content", "delta"):
        value = data.get(key)
        if isinstance(value, str):
            return value
    return ""


def error_message(data: dict[str, Any]) -> str:
    for key in ("message", "error", "detail"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    return "The run failed without an error message."


async def citation_cards(
    tools: RadarTools, ids: Sequence[str], *, timeout_s: float = PAPER_LOOKUP_TIMEOUT_S
) -> list[PaperCard]:
    """Look up cited papers over MCP; a failed lookup degrades to an id-only card."""

    async def one(paper_id: str) -> PaperCard:
        try:
            paper = await asyncio.wait_for(tools.get_paper(paper_id), timeout_s)
        except Exception:
            logger.warning("get_paper(%s) failed; showing id-only card", paper_id, exc_info=True)
            paper = None
        return paper_card(paper_id, paper)

    return list(await asyncio.gather(*(one(i) for i in dict.fromkeys(ids))))


async def ask_events(
    runtime: AskRuntime,
    tools: RadarTools,
    question: str,
    thread_id: str,
    lock: asyncio.Lock,
) -> AsyncIterator[ServerSentEvent]:
    async with lock:
        stream = runtime.stream(question, thread_id)
        finished = False
        try:
            async for ev in stream:
                out = await _translate(ev, tools)
                if out is not None:
                    yield out
                if ev.type in ("final", "error"):
                    finished = True
                    break
        except Exception as exc:
            logger.exception("runtime stream failed")
            finished = True
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}", "node": None})
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()
        if not finished:
            yield _sse(
                "error",
                {"message": "The run ended before producing an answer.", "node": None},
            )


async def _translate(ev: GraphEvent, tools: RadarTools) -> ServerSentEvent | None:
    if ev.type == "node":
        return _sse("node", {**ev.data, "node": ev.node})
    if ev.type == "token":
        text = token_text(ev.data)
        return _sse("token", {"text": text}) if text else None
    if ev.type == "final":
        run = RunRecord.model_validate(ev.data["run"])
        papers = await citation_cards(tools, run.citations)
        return _sse("final", {"run": run.model_dump(mode="json"), "papers": papers})
    return _sse("error", {"message": error_message(ev.data), "node": ev.node})
