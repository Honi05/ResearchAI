"""Runtime: wires model + MCP tools + recorder + checkpointer and runs/streams questions."""

from __future__ import annotations

import asyncio
import importlib
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import aiosqlite
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import StreamMode

from radar.config import Settings
from radar.graph.build import RadarGraph, build_graph
from radar.graph.events import GraphEvent, error_event, final_event, node_event, token_event
from radar.graph.recorder import KBRunRecorder, RunRecorder
from radar.graph.state import RadarState, initial_state
from radar.kb.store import KnowledgeBase
from radar.llm.factory import get_chat_model
from radar.mcp_client import RadarTools, open_radar_tools
from radar.models import NodeTiming, RunRecord, Variant
from radar.tracing.langsmith import run_config
from radar.tracing.timing import METRICS_KEY, LLMTimingCallback, RunMetrics

logger = logging.getLogger(__name__)

CHECKPOINT_TYPES: tuple[str, ...] = ("Filters", "Hit", "KBStats", "NodeTiming", "Paper")
"""radar.models types stored in graph state; allow-listed for checkpoint deserialisation."""


STREAM_MODES: list[StreamMode] = ["updates", "messages"]


class RadarRunError(RuntimeError):
    """A run failed before producing a RunRecord (``error`` event)."""


def new_thread_id() -> str:
    return uuid4().hex[:12]


def make_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(
        allowed_msgpack_modules=[("radar.models", name) for name in CHECKPOINT_TYPES]
    )


class Runtime:
    """Common interface for the graph runtime and the ReAct baseline (Plan 05).

    Note: tool_ms is approximate under concurrent asks on one Runtime (shared tools counter).
    """

    variant: Variant
    model_name: str

    def stream(
        self, question: str, thread_id: str | None = None
    ) -> AsyncGenerator[GraphEvent, None]:
        """Yield ``node``/``token`` events, then exactly one ``final`` or ``error`` event."""
        raise NotImplementedError

    async def ask(self, question: str, thread_id: str | None = None) -> RunRecord:
        async with aclosing(self.stream(question, thread_id)) as events:
            async for event in events:
                if event.type == "final":
                    return RunRecord.model_validate(event.data["run"])
                if event.type == "error":
                    raise RadarRunError(str(event.data.get("message", "unknown error")))
        raise RadarRunError("run ended without a final event")


class GraphRuntime(Runtime):
    def __init__(
        self,
        graph: RadarGraph,
        *,
        tools: RadarTools,
        model_name: str,
        variant: Variant = "graph",
        recorder: RunRecorder | None = None,
    ) -> None:
        self.graph = graph
        self.tools = tools
        self.model_name = model_name
        self.variant = variant
        self.recorder = recorder  # records runs that fail before the graph's record_run node

    async def _record_failed_run(
        self,
        *,
        run_id: str,
        thread_id: str,
        question: str,
        metrics: RunMetrics,
        timings: list[NodeTiming],
        error: str,
    ) -> None:
        if self.recorder is None:
            return
        run = RunRecord(
            run_id=run_id,
            thread_id=thread_id,
            variant=self.variant,
            question=question,
            answer="",
            model=self.model_name,
            created_at=metrics.started_at,
            total_ms=metrics.elapsed_ms(),
            llm_ms=metrics.llm_ms,
            tool_ms=max(0.0, self.tools.tool_ms - metrics.tool_ms_start),
            tokens_in=metrics.tokens_in,
            tokens_out=metrics.tokens_out,
            error="; ".join([*metrics.errors, error]),
            node_timings=timings,
        )
        try:
            await asyncio.to_thread(self.recorder.record, run)
        except Exception:
            logger.exception("recording failed run %s failed", run_id)

    async def stream(
        self, question: str, thread_id: str | None = None
    ) -> AsyncGenerator[GraphEvent, None]:
        question = question.strip()
        if not question:
            yield error_event("question must not be empty")
            return
        thread_id = thread_id or new_thread_id()
        run_id = str(uuid4())
        metrics = RunMetrics(tool_ms_start=self.tools.tool_ms)
        config = run_config(
            variant=self.variant,
            model=self.model_name,
            thread_id=thread_id,
            run_id=run_id,
            callbacks=[LLMTimingCallback(metrics)],
        )
        config["configurable"][METRICS_KEY] = metrics
        timings: list[NodeTiming] = []
        try:
            async for item in self.graph.astream(
                cast(RadarState, initial_state(question, run_id)), config, stream_mode=STREAM_MODES
            ):
                # With a list of stream modes, LangGraph yields (mode, chunk) tuples.
                mode, chunk = cast(tuple[str, Any], item)
                if mode == "updates":
                    for node, update in chunk.items():
                        if not node.startswith("__"):
                            if isinstance(update, dict):
                                timings.extend(update.get("timings") or [])
                            yield node_event(node, update)
                elif mode == "messages":
                    message, metadata = chunk
                    event = token_event(message, metadata)
                    if event is not None:
                        yield event
        except Exception as exc:
            logger.exception("graph run %s failed", run_id)
            message = f"{type(exc).__name__}: {exc}"
            if metrics.record is None:  # record_run did not get to run (spec section 12)
                await self._record_failed_run(
                    run_id=run_id,
                    thread_id=thread_id,
                    question=question,
                    metrics=metrics,
                    timings=timings,
                    error=message,
                )
            yield error_event(message, run_id=run_id, thread_id=thread_id)
            return
        if metrics.record is None:
            yield error_event("run finished without a record", run_id=run_id, thread_id=thread_id)
            return
        yield final_event(metrics.record)


@asynccontextmanager
async def open_checkpointer(path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(str(path)) as conn:
        saver = AsyncSqliteSaver(conn, serde=make_serde())
        await saver.setup()
        yield saver


def _build_react_runtime(**kwargs: Any) -> Runtime:
    """Delegate to Plan 05's ``radar.graph.react_baseline.build_react_runtime``."""
    try:
        module = importlib.import_module("radar.graph.react_baseline")
    except ModuleNotFoundError as exc:
        if exc.name != "radar.graph.react_baseline":
            raise
        raise NotImplementedError(
            "variant 'react' needs radar.graph.react_baseline (Plan 05)"
        ) from exc
    factory = getattr(module, "build_react_runtime", None)
    if factory is None:
        raise NotImplementedError("radar.graph.react_baseline.build_react_runtime is missing")
    runtime = factory(**kwargs)
    if not isinstance(runtime, Runtime):
        raise TypeError(f"build_react_runtime returned {type(runtime).__name__}, not Runtime")
    return runtime


@asynccontextmanager
async def open_runtime(
    settings: Settings,
    *,
    variant: Variant = "graph",
    model: BaseChatModel | None = None,
    tools: RadarTools | None = None,
    recorder: RunRecorder | None = None,
) -> AsyncIterator[Runtime]:
    """Open everything a run needs; injected ``model``/``tools``/``recorder`` win (tests)."""
    if variant not in ("graph", "react"):
        raise ValueError(f"unknown variant {variant!r}")
    async with AsyncExitStack() as stack:
        chat_model = model if model is not None else get_chat_model(settings.model)
        lc_tools: list[BaseTool] | None = None
        if tools is None:
            mcp_tools, lc_tools = await stack.enter_async_context(open_radar_tools(settings))
            tools = mcp_tools
        if recorder is None:
            kb = KnowledgeBase(settings.db_path)
            stack.callback(kb.close)
            recorder = KBRunRecorder(kb)
        checkpointer: BaseCheckpointSaver[Any] = await stack.enter_async_context(
            open_checkpointer(settings.checkpoint_path)
        )
        if variant == "react":
            yield _build_react_runtime(
                model=chat_model,
                tools=tools,
                lc_tools=lc_tools,
                recorder=recorder,
                settings=settings,
                model_name=settings.model,
                checkpointer=checkpointer,
            )
            return
        graph = build_graph(
            model=chat_model,
            tools=tools,
            recorder=recorder,
            settings=settings,
            model_name=settings.model,
            checkpointer=checkpointer,
        )
        yield GraphRuntime(graph, tools=tools, model_name=settings.model, recorder=recorder)
