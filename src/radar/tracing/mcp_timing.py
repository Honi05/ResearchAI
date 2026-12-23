"""Wall-clock timing of MCP tool calls (kept separate from LLM time)."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from types import TracebackType

from langchain_mcp_adapters.interceptors import MCPToolCallRequest, MCPToolCallResult


class ToolTimer:
    """Accumulates milliseconds spent in MCP tool calls.

    `with timer.measure("search_papers"):` records a per-tool breakdown; plain
    `with timer:` records under the name "tool". Time is recorded even if the call raises.
    """

    def __init__(self) -> None:
        self.total_ms: float = 0.0
        self.calls: int = 0
        self.by_tool: dict[str, float] = {}
        self._starts: list[float] = []

    def add(self, name: str, elapsed_ms: float) -> None:
        self.total_ms += elapsed_ms
        self.calls += 1
        self.by_tool[name] = self.by_tool.get(name, 0.0) + elapsed_ms

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - start) * 1000.0)

    def reset(self) -> None:
        self.total_ms = 0.0
        self.calls = 0
        self.by_tool.clear()

    def __enter__(self) -> ToolTimer:
        self._starts.append(time.perf_counter())
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        start = self._starts.pop()
        self.add("tool", (time.perf_counter() - start) * 1000.0)


class ToolTimingInterceptor:
    """langchain-mcp-adapters tool interceptor that records LangChain tool calls in a ToolTimer.

    Lets the ReAct baseline (which calls MCP through LangChain tools) report `tool_ms` too.
    """

    def __init__(self, timer: ToolTimer) -> None:
        self._timer = timer

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[MCPToolCallResult]],
    ) -> MCPToolCallResult:
        with self._timer.measure(request.name):
            return await handler(request)
