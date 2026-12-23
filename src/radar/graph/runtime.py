"""Runtime: wires model + MCP tools + recorder + checkpointer and runs/streams questions."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any, cast
from uuid import uuid4

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import StreamMode

from radar.graph.build import RadarGraph
from radar.graph.events import GraphEvent, error_event, final_event, node_event, token_event
from radar.graph.state import RadarState, initial_state
from radar.mcp_client import RadarTools
from radar.models import RunRecord, Variant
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
    """Common interface for the graph runtime and the ReAct baseline (Plan 05)."""

    variant: Variant
    model_name: str

    def stream(self, question: str, thread_id: str | None = None) -> AsyncIterator[GraphEvent]:
        """Yield ``node``/``token`` events, then exactly one ``final`` or ``error`` event."""
        raise NotImplementedError

    async def ask(self, question: str, thread_id: str | None = None) -> RunRecord:
        async for event in self.stream(question, thread_id):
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
    ) -> None:
        self.graph = graph
        self.tools = tools
        self.model_name = model_name
        self.variant = variant

    async def stream(
        self, question: str, thread_id: str | None = None
    ) -> AsyncIterator[GraphEvent]:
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
        try:
            async for item in self.graph.astream(
                cast(RadarState, initial_state(question, run_id)), config, stream_mode=STREAM_MODES
            ):
                # With a list of stream modes, LangGraph yields (mode, chunk) tuples.
                mode, chunk = cast(tuple[str, Any], item)
                if mode == "updates":
                    for node, update in chunk.items():
                        if not node.startswith("__"):
                            yield node_event(node, update)
                elif mode == "messages":
                    message, metadata = chunk
                    event = token_event(message, metadata)
                    if event is not None:
                        yield event
        except Exception as exc:
            logger.exception("graph run %s failed", run_id)
            yield error_event(f"{type(exc).__name__}: {exc}", run_id=run_id, thread_id=thread_id)
            return
        if metrics.record is None:
            yield error_event("run finished without a record", run_id=run_id, thread_id=thread_id)
            return
        yield final_event(metrics.record)
