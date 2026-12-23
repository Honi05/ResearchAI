"""App-lifetime state and the injectable factory types used by create_app."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from fastapi import Request

from radar.api.schemas import IngestRequest
from radar.config import Settings
from radar.graph.events import GraphEvent
from radar.kb.store import KnowledgeBase
from radar.mcp_client import RadarTools
from radar.models import IngestResult


class AskRuntime(Protocol):
    """The slice of radar.graph.runtime.Runtime the web layer needs."""

    def stream(self, question: str, thread_id: str | None = None) -> AsyncIterator[GraphEvent]: ...


# open_runtime(settings, *, tools=...) -> async CM yielding a Runtime
RuntimeFactory = Callable[..., AbstractAsyncContextManager[AskRuntime]]
# open_radar_tools(settings) -> async CM yielding (RadarTools, langchain tools)
ToolsFactory = Callable[[Settings], AbstractAsyncContextManager[tuple[RadarTools, list[Any]]]]
# (kb, validated request) -> IngestResult
IngestFn = Callable[[KnowledgeBase, IngestRequest], Awaitable[IngestResult]]


@dataclass
class RadarAppState:
    settings: Settings
    kb: KnowledgeBase
    tools: RadarTools
    runtime: AskRuntime
    ingest_fn: IngestFn
    # One graph run at a time: the MCP session and tool-time metrics are shared.
    ask_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # One ingest at a time: arXiv asks for >= 3 s between requests.
    ingest_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def get_state(request: Request) -> RadarAppState:
    return cast(RadarAppState, request.app.state.radar)
