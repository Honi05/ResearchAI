"""Client side of the Research Radar MCP server.

`McpRadarTools` is the typed interface the LangGraph workflow uses. `open_radar_tools` also
yields LangChain tools (langchain-mcp-adapters) over the *same* MCP session for the ReAct
baseline; both share one `ToolTimer`.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Any, Protocol, cast

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import Connection
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, INVALID_REQUEST, CallToolResult, TextContent
from pydantic import TypeAdapter, ValidationError

from radar.config import Settings
from radar.mcp_server.errors import UNKNOWN_PAPER_PREFIX
from radar.models import Hit, KBStats, Paper
from radar.tracing.mcp_timing import ToolTimer, ToolTimingInterceptor

SERVER_KEY = "radar"
CHILD_DEFAULT_LOG_LEVEL = "WARNING"
_TOOL_ERROR_PREFIX_RE = re.compile(r"^Error executing tool \S+: ")
_HITS_ADAPTER: TypeAdapter[list[Hit]] = TypeAdapter(list[Hit])
SESSION_TERMINATED_MESSAGE = "Session terminated"


class RadarToolError(Exception):
    """An MCP tool call failed (validation error, unknown id, protocol error, bad payload)."""

    def __init__(self, message: str, *, tool: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.tool = tool


class RadarConnectionError(Exception):
    """The MCP server could not be reached or crashed while the session was starting.

    The message names the transport and target (URL, or command + DB path)."""


class RadarTools(Protocol):
    """What the graph needs from the knowledge base. Fakes may use a plain `tool_ms` attribute."""

    @property
    def tool_ms(self) -> float: ...

    async def search_papers(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]: ...

    async def get_paper(self, paper_id: str) -> Paper | None: ...

    async def kb_stats(self) -> KBStats: ...


def is_transport_dead(exc: BaseException) -> bool:
    """True if ``exc`` means the MCP session itself is gone, not that one tool call failed.

    - ``CONNECTION_CLOSED``: the stdio child exited / the stream closed.
    - "Session terminated": over streamable HTTP the server answered 404 for our session id
      (it restarted and forgot the session). The SDK reports this with code ``+32600``
      (mcp/client/streamable_http.py, ``_send_session_terminated_error``) rather than
      ``INVALID_REQUEST`` (-32600), so both signs are accepted, together with the message.
    """
    if not isinstance(exc, McpError):
        return False
    code = exc.error.code
    if code == CONNECTION_CLOSED:
        return True
    return code in (INVALID_REQUEST, -INVALID_REQUEST) and (
        exc.error.message == SESSION_TERMINATED_MESSAGE
    )


def _error_text(result: CallToolResult) -> str:
    texts = [block.text for block in result.content if isinstance(block, TextContent)]
    message = " ".join(texts).strip() or "tool call failed without a message"
    return _TOOL_ERROR_PREFIX_RE.sub("", message)


class McpRadarTools:
    """`RadarTools` over an initialized `mcp.ClientSession`; parses `structuredContent`."""

    def __init__(self, session: ClientSession, *, timer: ToolTimer | None = None) -> None:
        self._session = session
        self.timer = timer if timer is not None else ToolTimer()

    @property
    def tool_ms(self) -> float:
        return self.timer.total_ms

    @property
    def tool_calls(self) -> int:
        return self.timer.calls

    def reset_metrics(self) -> None:
        self.timer.reset()

    async def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self.timer.measure(name):
            try:
                result = await self._session.call_tool(name, arguments)
            except McpError as exc:
                if is_transport_dead(exc):
                    raise  # a dead server/session must not look like an ordinary tool error
                raise RadarToolError(f"{name}: {exc.error.message}", tool=name) from exc
        if result.isError:
            raise RadarToolError(_error_text(result), tool=name)
        if result.structuredContent is None:
            raise RadarToolError(f"{name} returned no structured content", tool=name)
        return result.structuredContent

    async def search_papers(
        self,
        query: str,
        k: int = 5,
        *,
        categories: list[str] | None = None,
        since: date | None = None,
    ) -> list[Hit]:
        arguments: dict[str, Any] = {"query": query, "k": k}
        if categories:
            arguments["categories"] = list(categories)
        if since is not None:
            arguments["since"] = since.isoformat()
        data = await self._call("search_papers", arguments)
        # FastMCP wraps non-object return types (here list[Hit]) as {"result": [...]}.
        try:
            return _HITS_ADAPTER.validate_python(data["result"])
        except (KeyError, ValidationError) as exc:
            raise RadarToolError(
                f"search_papers returned an unexpected payload: {exc}", tool="search_papers"
            ) from exc

    async def get_paper(self, paper_id: str) -> Paper | None:
        try:
            data = await self._call("get_paper", {"paper_id": paper_id})
        except RadarToolError as exc:
            if exc.message.startswith(UNKNOWN_PAPER_PREFIX):
                return None
            raise
        try:
            return Paper.model_validate(data)
        except ValidationError as exc:
            raise RadarToolError(
                f"get_paper returned an unexpected payload: {exc}", tool="get_paper"
            ) from exc

    async def kb_stats(self) -> KBStats:
        data = await self._call("kb_stats", {})
        try:
            return KBStats.model_validate(data)
        except ValidationError as exc:
            raise RadarToolError(
                f"kb_stats returned an unexpected payload: {exc}", tool="kb_stats"
            ) from exc


def mcp_connection(settings: Settings, *, allow_write: bool = False) -> dict[str, Any]:
    """langchain-mcp-adapters connection config for the Research Radar server.

    stdio spawns `<this python> -m radar mcp`. The MCP SDK passes only a small "safe" set of
    environment variables to the child, so every RADAR_* variable is forwarded explicitly and
    RADAR_DB_PATH is pinned to the absolute DB path. Over http, write access is decided by
    whoever started the server, so `allow_write` is ignored.
    """
    if settings.mcp_transport == "http":
        return {"transport": "streamable_http", "url": settings.mcp_url}
    env = {key: value for key, value in os.environ.items() if key.startswith("RADAR_")}
    env["RADAR_DB_PATH"] = str(settings.db_path.resolve())
    # The child logs to stderr, which the terminal shows: keep it quiet (WARNING) unless a
    # level was chosen explicitly (RADAR_LOG_LEVEL in the environment or .env, or in code;
    # pydantic-settings records all of these in model_fields_set).
    explicit = "log_level" in settings.model_fields_set
    env["RADAR_LOG_LEVEL"] = settings.log_level if explicit else CHILD_DEFAULT_LOG_LEVEL
    env["PYTHONIOENCODING"] = "utf-8"
    args = ["-m", "radar", "mcp"]
    if allow_write:
        args.append("--allow-write")
    return {"transport": "stdio", "command": sys.executable, "args": args, "env": env}


def _innermost(exc: BaseException) -> BaseException:
    """Unwrap (nested) exception groups to their first leaf exception."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def describe_target(settings: Settings) -> str:
    """Human-readable transport + target of the MCP connection (for error messages)."""
    if settings.mcp_transport == "http":
        return f"streamable HTTP at {settings.mcp_url}"
    return (
        f"stdio (command: {sys.executable} -m radar mcp, "
        f"RADAR_DB_PATH={settings.db_path.resolve()})"
    )


def _connection_error(settings: Settings, cause: BaseException) -> RadarConnectionError:
    detail = f"{type(cause).__name__}: {cause}".rstrip(": ")
    hint = ""
    if settings.mcp_transport == "stdio" and isinstance(cause, McpError):
        hint = " - the server process exited during startup; its error output is shown above"
    elif settings.mcp_transport == "http":
        hint = " - is `radar mcp --http` running there?"
    return RadarConnectionError(
        f"could not connect to the Research Radar MCP server over "
        f"{describe_target(settings)}: {detail}{hint}"
    )


@asynccontextmanager
async def open_radar_tools(
    settings: Settings,
) -> AsyncIterator[tuple[McpRadarTools, list[BaseTool]]]:
    """Open one MCP session; yield the typed wrapper and LangChain tools sharing a ToolTimer.

    Failures while connecting/initialising (server unreachable, child crashed at startup)
    raise :class:`RadarConnectionError`; exceptions from the caller's block pass through.
    """
    client = MultiServerMCPClient({SERVER_KEY: cast(Connection, mcp_connection(settings))})
    timer = ToolTimer()
    connected = False
    try:
        async with client.session(SERVER_KEY) as session:
            lc_tools = await load_mcp_tools(
                session,
                tool_interceptors=[ToolTimingInterceptor(timer)],
                server_name=SERVER_KEY,
            )
            connected = True
            yield McpRadarTools(session, timer=timer), lc_tools
    except (Exception, BaseExceptionGroup) as exc:
        cause = _innermost(exc)
        if connected or not isinstance(cause, Exception):
            raise
        raise _connection_error(settings, cause) from exc
