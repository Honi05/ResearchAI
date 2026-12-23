"""Reconnect-once proxy over the app's MCP session.

The web app keeps one MCP session for its lifetime. If the MCP server restarts (HTTP: the
server forgets our session id -> "Session terminated"; stdio: the child died ->
CONNECTION_CLOSED), every later call would fail. :class:`ReconnectingTools` reopens the
session once and retries the failed call; a second consecutive failure surfaces.

Each session's context manager is entered and exited inside its own background task:
the MCP client uses anyio task groups, whose cancel scopes must be exited by the task that
entered them, and a reconnect happens in a request task, not the lifespan task.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import date
from typing import TypeVar

from radar.api.state import ToolsFactory
from radar.config import Settings
from radar.mcp_client import RadarTools, is_transport_dead
from radar.models import Hit, KBStats, Paper

logger = logging.getLogger(__name__)

T = TypeVar("T")


class _Session:
    """One ``tools_factory(settings)`` context, owned by a dedicated task."""

    def __init__(self, factory: ToolsFactory, settings: Settings) -> None:
        self._factory = factory
        self._settings = settings
        self._ready: asyncio.Future[RadarTools] = asyncio.get_running_loop().create_future()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def open(self) -> RadarTools:
        """Start the owner task; return the tools or raise the connection error."""
        self._task = asyncio.create_task(self._run(), name="radar-mcp-session")
        return await self._ready

    async def _run(self) -> None:
        try:
            async with self._factory(self._settings) as (tools, _lc_tools):
                self._ready.set_result(tools)
                await self._stop.wait()
        except BaseException as exc:
            if self._ready.done():
                raise  # failed after connecting: reported by close()
            if isinstance(exc, asyncio.CancelledError):
                exc = RuntimeError("the MCP session task was cancelled while connecting")
            self._ready.set_exception(exc)

    async def close(self) -> None:
        """Exit the session context (in its owner task) and wait; errors are logged only."""
        self._stop.set()
        if self._task is None:
            return
        # asyncio.wait never raises the task's own exception or cancellation into the caller
        await asyncio.wait([self._task])
        if self._task.cancelled():
            logger.warning("the MCP session task was cancelled")
        elif (exc := self._task.exception()) is not None:
            logger.warning("error while closing the MCP session", exc_info=exc)


class ReconnectingTools:
    """`RadarTools` that reopens the MCP session once when its transport is dead."""

    def __init__(self, settings: Settings, factory: ToolsFactory) -> None:
        self._settings = settings
        self._factory = factory
        self._lock = asyncio.Lock()
        self._session: _Session | None = None
        self._tools: RadarTools | None = None
        self._ms_offset = 0.0  # tool time of closed sessions, so tool_ms never goes back
        self.reconnects = 0

    @property
    def current(self) -> RadarTools:
        """The live underlying tools (raises before :meth:`start`)."""
        if self._tools is None:
            raise RuntimeError("ReconnectingTools used before start()")
        return self._tools

    @property
    def tool_ms(self) -> float:
        return self._ms_offset + (self._tools.tool_ms if self._tools is not None else 0.0)

    async def start(self) -> None:
        """Open the first session; connection errors (RadarConnectionError) propagate."""
        async with self._lock:
            await self._open_locked()

    async def _open_locked(self) -> RadarTools:
        session = _Session(self._factory, self._settings)
        tools = await session.open()
        self._session, self._tools = session, tools
        return tools

    async def aclose(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            await session.close()

    async def _reconnect(self, failed: RadarTools) -> None:
        async with self._lock:
            if self._tools is not failed:
                return  # another request already reconnected
            logger.warning("MCP session lost; reconnecting once")
            self._ms_offset += failed.tool_ms
            old, self._session, self._tools = self._session, None, None
            if old is not None:
                await old.close()
            self.reconnects += 1
            await self._open_locked()

    async def _live(self) -> RadarTools:
        async with self._lock:  # wait for a reconnect in progress instead of racing it
            if self._tools is None:  # not started, or the last reconnect failed: try again
                return await self._open_locked()
            return self._tools

    async def _with_retry(self, call: Callable[[RadarTools], Awaitable[T]]) -> T:
        tools = await self._live()
        try:
            return await call(tools)
        except Exception as exc:
            if not is_transport_dead(exc):
                raise
        # RadarConnectionError here (server still down) names the target; it propagates.
        await self._reconnect(tools)
        return await call(await self._live())  # a second dead-transport failure surfaces

    async def search_papers(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]:
        return await self._with_retry(
            lambda t: t.search_papers(query, k, categories=categories, since=since)
        )

    async def get_paper(self, paper_id: str) -> Paper | None:
        return await self._with_retry(lambda t: t.get_paper(paper_id))

    async def kb_stats(self) -> KBStats:
        return await self._with_retry(lambda t: t.kb_stats())
