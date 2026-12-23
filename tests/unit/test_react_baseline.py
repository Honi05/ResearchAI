from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData

from radar.config import Settings
from radar.graph.react_baseline import (
    REACT_SYSTEM_PROMPT,
    ReactRuntime,
    ReactUnsupportedModelError,
    build_react_agent,
    build_react_runtime,
    ids_from_tool_message,
    langchain_tools_from,
)
from radar.graph.recorder import MemoryRunRecorder
from radar.graph.runtime import RadarRunError, Runtime
from radar.testing.fakes import (
    FakeRadarTools,
    FakeToolCallingModel,
    final_answer,
    make_hit,
    make_paper,
    tool_call,
)

A, B, C = "2406.00001", "2406.00002", "2406.00003"


@pytest.fixture
def radar_tools() -> FakeRadarTools:
    return FakeRadarTools(
        search_results=[[make_hit(A), make_hit(C)]],
        papers={A: make_paper(A), B: make_paper(B, "Speculative decoding")},
    )


def _runtime(model: FakeToolCallingModel, tools: FakeRadarTools, **kw: Any) -> ReactRuntime:
    agent = build_react_agent(model, langchain_tools_from(tools))
    return ReactRuntime(
        agent=agent,
        tools=tools,
        recorder=kw.pop("recorder", MemoryRunRecorder()),
        model_name="fake:react",
        **kw,
    )


def test_ids_from_tool_message_prefers_structured_artifact() -> None:
    msg = ToolMessage(
        content="ignored",
        tool_call_id="c1",
        name="search_papers",
        artifact={"structured_content": {"result": [{"id": A}, {"id": B}]}},
    )
    assert ids_from_tool_message(msg) == [A, B]
    single = ToolMessage(
        content="x", tool_call_id="c2", name="get_paper", artifact={"structured_content": {"id": C}}
    )
    assert ids_from_tool_message(single) == [C]


def test_ids_from_tool_message_falls_back_to_text_and_skips_errors_and_stats() -> None:
    blocks = ToolMessage(
        content=[
            {"type": "text", "text": '{"id": "2406.00009", "title": "x"}'},
            {"type": "text", "text": '{"id": "2406.00008", "title": "y"}'},
        ],
        tool_call_id="c1",
        name="search_papers",
    )
    assert ids_from_tool_message(blocks) == ["2406.00009", "2406.00008"]
    error = ToolMessage(
        content="k must be 1-20", tool_call_id="c2", name="search_papers", status="error"
    )
    assert ids_from_tool_message(error) == []
    stats = ToolMessage(content='{"id": "nope"}', tool_call_id="c3", name="kb_stats")
    assert ids_from_tool_message(stats) == []


def test_build_react_agent_refuses_models_without_tool_calling() -> None:
    no_tools = GenericFakeChatModel(messages=iter([AIMessage(content="x")]))
    with pytest.raises(ReactUnsupportedModelError, match="tool calling"):
        build_react_agent(no_tools, [])


def test_build_react_agent_refuses_claude_code_backend() -> None:
    class ClaudeCodeLike(FakeToolCallingModel):
        @property
        def _llm_type(self) -> str:
            return "claude-code"

    with pytest.raises(ReactUnsupportedModelError, match="claude-code"):
        build_react_agent(ClaudeCodeLike(responses=[]), [])


async def test_react_runtime_answers_with_validated_citations(radar_tools: FakeRadarTools) -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("search_papers", {"query": "retrieval augmented", "k": 5}),
            final_answer(f"RAG combines retrieval with generation [{A}] [9999.99999]."),
        ]
    )
    recorder = MemoryRunRecorder()
    runtime = build_react_runtime(
        model=model,
        tools=radar_tools,
        lc_tools=None,
        recorder=recorder,
        settings=Settings(_env_file=None, model="fake:react"),  # type: ignore[call-arg]
        model_name="fake:react",
        checkpointer=InMemorySaver(),
    )
    assert isinstance(runtime, Runtime) and runtime.variant == "react"
    run = await runtime.ask("What is retrieval augmented generation?", thread_id="t1")

    assert model.bound_tools == ["search_papers", "get_paper", "kb_stats"]
    assert radar_tools.search_calls[0]["query"] == "retrieval augmented"
    assert run.variant == "react" and run.model == "fake:react" and run.intent is None
    assert run.retrieved_ids == [A, C]
    assert run.citations == [A]
    assert run.flagged_citations == ["9999.99999"]
    assert run.tokens_in == 170 and run.tokens_out == 50  # via LLMTimingCallback
    assert [t.node for t in run.node_timings] == ["agent", "tools", "agent"]
    assert run.tool_ms == pytest.approx(radar_tools.call_ms)  # counter delta, one tool call
    assert run.total_ms >= sum(t.duration_ms for t in run.node_timings) - 1e-6
    assert run.error is None
    assert recorder.runs == [run]
    assert str(model.received[0][0].content) == REACT_SYSTEM_PROMPT


async def test_stream_event_order(radar_tools: FakeRadarTools) -> None:
    model = FakeToolCallingModel(
        responses=[tool_call("get_paper", {"paper_id": B}), final_answer(f"Drafts [{B}].")]
    )
    events = [e async for e in _runtime(model, radar_tools).stream(f"Summarize {B}")]
    kinds = [(e.type, e.node) for e in events]
    assert kinds == [
        ("node", "agent"),
        ("node", "tools"),
        ("node", "agent"),
        ("token", "agent"),
        ("final", None),
    ]
    assert all(e.data["duration_ms"] >= 0 for e in events if e.type == "node")
    assert events[3].data == {"text": f"Drafts [{B}]."}
    run = events[-1].data["run"]
    assert run["retrieved_ids"] == [B] and run["citations"] == [B]


async def test_tool_errors_are_fed_back_not_raised(radar_tools: FakeRadarTools) -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("get_paper", {"paper_id": "0000.00000"}),
            final_answer("The knowledge base has insufficient evidence to answer."),
        ]
    )
    run = await _runtime(model, radar_tools).ask("What is 0000.00000 about?")
    assert run.error is None
    assert run.retrieved_ids == [] and run.citations == [] and run.flagged_citations == []
    tool_reply = model.received[1][-1]
    assert isinstance(tool_reply, ToolMessage) and "not found" in str(tool_reply.content)


async def test_runaway_agent_is_recorded_and_surfaces_one_error(
    radar_tools: FakeRadarTools,
) -> None:
    loop = [tool_call("search_papers", {"query": "rag"}, call_id=f"c{i}") for i in range(20)]
    recorder = MemoryRunRecorder()
    runtime = _runtime(
        FakeToolCallingModel(responses=loop), radar_tools, recorder=recorder, recursion_limit=5
    )
    events = [e async for e in runtime.stream("loop forever")]
    assert [e.type for e in events if e.type in ("final", "error", "token")] == ["error"]
    assert "exceeded 5 steps" in events[-1].data["message"]
    recorded = recorder.runs[0]
    assert recorded.error is not None and recorded.answer.startswith("Error:")
    with pytest.raises(RadarRunError, match="exceeded"):
        await runtime.ask("loop again")


async def test_empty_question_is_an_error_event(radar_tools: FakeRadarTools) -> None:
    events = [
        e async for e in _runtime(FakeToolCallingModel(responses=[]), radar_tools).stream(" ")
    ]
    assert [e.type for e in events] == ["error"]


async def test_thread_memory_via_checkpointer(radar_tools: FakeRadarTools) -> None:
    model = FakeToolCallingModel(responses=[final_answer("First."), final_answer("Second.")])
    runtime = ReactRuntime(
        agent=build_react_agent(model, langchain_tools_from(radar_tools), InMemorySaver()),
        tools=radar_tools,
        recorder=MemoryRunRecorder(),
        model_name="fake:react",
    )
    await runtime.ask("hello", thread_id="th")
    second = await runtime.ask("and again?", thread_id="th")
    assert second.answer == "Second."
    assert [m.content for m in model.received[1] if m.type == "human"] == ["hello", "and again?"]


async def test_tool_ms_is_per_run_counter_delta(radar_tools: FakeRadarTools) -> None:
    model = FakeToolCallingModel(
        responses=[
            tool_call("search_papers", {"query": "rag"}),
            final_answer("One."),
            tool_call("search_papers", {"query": "rag"}, call_id="c2"),
            final_answer("Two."),
        ]
    )
    runtime = _runtime(model, radar_tools)
    first = await runtime.ask("q1")
    second = await runtime.ask("q2")
    assert first.tool_ms == pytest.approx(radar_tools.call_ms)
    assert second.tool_ms == pytest.approx(radar_tools.call_ms)  # not cumulative
    assert radar_tools.tool_ms == pytest.approx(2 * radar_tools.call_ms)


async def test_slow_consumer_does_not_inflate_node_durations(
    radar_tools: FakeRadarTools,
) -> None:
    model = FakeToolCallingModel(
        responses=[tool_call("get_paper", {"paper_id": B}), final_answer(f"Drafts [{B}].")]
    )
    durations: list[float] = []
    async for event in _runtime(model, radar_tools).stream("Summarize"):
        if event.type == "node":
            durations.append(event.data["duration_ms"])
        await asyncio.sleep(0.2)
    assert len(durations) == 3
    assert all(d < 150 for d in durations), durations


async def test_unexpected_tool_exception_is_one_recorded_error() -> None:
    class DeadTools(FakeRadarTools):
        async def search_papers(self, *args: Any, **kwargs: Any) -> Any:
            raise McpError(ErrorData(code=CONNECTION_CLOSED, message="Connection closed"))

    tools = DeadTools()
    model = FakeToolCallingModel(
        responses=[tool_call("search_papers", {"query": "rag"}), final_answer("never")]
    )
    recorder = MemoryRunRecorder()
    events = [e async for e in _runtime(model, tools, recorder=recorder).stream("q")]
    assert [e.type for e in events if e.type in ("final", "error")] == ["error"]
    assert "Connection closed" in events[-1].data["message"]
    assert len(recorder.runs) == 1 and recorder.runs[0].error is not None
