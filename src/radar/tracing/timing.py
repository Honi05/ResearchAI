"""Run-level metrics: node timings, LLM time and token usage."""

from __future__ import annotations

import functools
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig

from radar.models import NodeTiming, RunRecord


class AsyncNode[S](Protocol):
    """An async LangGraph node taking ``(state, config)`` (names matter to LangGraph's typing)."""

    def __call__(self, state: S, config: RunnableConfig) -> Awaitable[dict[str, Any]]: ...


METRICS_KEY = "radar_metrics"
"""Key under ``config["configurable"]`` holding the current run's :class:`RunMetrics`."""


@dataclass
class RunMetrics:
    """Mutable per-run accumulator shared by callbacks, nodes and the runtime."""

    llm_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    llm_calls: int = 0
    errors: list[str] = field(default_factory=list)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    t0: float = field(default_factory=time.perf_counter)
    tool_ms_start: float = 0.0
    record: RunRecord | None = None

    def add_error(self, where: str, error: BaseException | str) -> None:
        self.errors.append(f"{where}: {error}")

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0


def metrics_from_config(config: RunnableConfig | None) -> RunMetrics:
    """Return the run's :class:`RunMetrics` from ``config``, creating one if absent."""
    configurable = (config or {}).get("configurable") or {}
    metrics = configurable.get(METRICS_KEY)
    if isinstance(metrics, RunMetrics):
        return metrics
    fresh = RunMetrics()
    if config is not None:
        config.setdefault("configurable", {})[METRICS_KEY] = fresh
    return fresh


class LLMTimingCallback(AsyncCallbackHandler):
    """Accumulates summed per-call LLM time (not wall-clock), tokens and errors into RunMetrics."""

    def __init__(self, metrics: RunMetrics) -> None:
        super().__init__()
        self.metrics = metrics
        self._starts: dict[UUID, float] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._starts[run_id] = time.perf_counter()

    async def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._starts[run_id] = time.perf_counter()

    def _stop(self, run_id: UUID) -> None:
        start = self._starts.pop(run_id, None)
        if start is not None:
            self.metrics.llm_ms += (time.perf_counter() - start) * 1000.0
            self.metrics.llm_calls += 1

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._stop(run_id)
        for generations in response.generations:
            for generation in generations:
                if not isinstance(generation, ChatGeneration):
                    continue
                message = generation.message
                usage = message.usage_metadata if isinstance(message, AIMessage) else None
                if usage:
                    self.metrics.tokens_in += int(usage.get("input_tokens", 0))
                    self.metrics.tokens_out += int(usage.get("output_tokens", 0))

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._stop(run_id)
        self.metrics.add_error("llm", error)


def timed[S](name: str) -> Callable[[AsyncNode[S]], AsyncNode[S]]:
    """Decorate an async graph node ``(state, config) -> dict`` to append a NodeTiming.

    The timing is added to the node's returned update under ``"timings"`` (a list
    reducer in the graph state), so it is checkpointed with the run.
    """

    def decorator(fn: AsyncNode[S]) -> AsyncNode[S]:
        @functools.wraps(fn)
        async def wrapper(state: S, config: RunnableConfig) -> dict[str, Any]:
            started_at = datetime.now(UTC)
            t0 = time.perf_counter()
            update = await fn(state, config)
            timing = NodeTiming(
                node=name,
                started_at=started_at,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return {**update, "timings": [*update.get("timings", []), timing]}

        return wrapper

    return decorator
