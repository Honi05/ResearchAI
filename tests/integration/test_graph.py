"""Graph integration tests: real LangGraph, scripted LLM, fake MCP tools."""

import json
from datetime import date
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData

from radar.config import Settings
from radar.graph import prompts
from radar.graph.build import build_graph
from radar.graph.recorder import MemoryRunRecorder
from radar.graph.runtime import GraphRuntime, make_serde
from radar.mcp_client import McpRadarTools, RadarToolError
from radar.models import RunRecord
from radar.testing.fakes import FakeRadarTools, ScriptedChatModel, make_hit, make_paper

A, B, C = "2401.00001", "2401.00002", "2401.00003"


def route(intent: str, **extra: Any) -> str:
    return json.dumps({"intent": intent, **extra})


def query(q: str) -> str:
    return json.dumps({"query": q})


def grade(*ids: str) -> str:
    return json.dumps({"relevant_ids": list(ids)})


def answer(text: str, *citations: str) -> str:
    return json.dumps({"answer": text, "citations": list(citations)})


def make_runtime(
    responses: list[Any], tools: FakeRadarTools, *, max_attempts: int = 2
) -> tuple[GraphRuntime, ScriptedChatModel, MemoryRunRecorder]:
    model = ScriptedChatModel(responses=responses)
    recorder = MemoryRunRecorder()
    settings = Settings(_env_file=None, max_attempts=max_attempts, top_k=5)
    graph = build_graph(
        model=model,
        tools=tools,
        recorder=recorder,
        settings=settings,
        model_name="scripted:test",
        checkpointer=InMemorySaver(serde=make_serde()),
    )
    runtime = GraphRuntime(graph, tools=tools, model_name="scripted:test", recorder=recorder)
    return runtime, model, recorder


def nodes_of(run: RunRecord) -> list[str]:
    return [t.node for t in run.node_timings]


def search_tools(*result_lists: list[str]) -> FakeRadarTools:
    return FakeRadarTools(
        search_results=[[make_hit(i) for i in ids] for ids in result_lists],
        papers={i: make_paper(i) for i in (A, B, C)},
    )


async def test_search_happy_path_records_everything() -> None:
    tools = search_tools([A, B, C])
    runtime, model, recorder = make_runtime(
        [
            route("search", categories=["cs.CL"], since="2024-01-01"),
            query("retrieval augmented generation RAG"),
            grade(A, B),
            answer(f"RAG helps [{A}] and so does this [{B}].", A, B),
        ],
        tools,
    )
    run = await runtime.ask("What is new in RAG?", thread_id="t1")

    assert run.intent == "search"
    assert run.citations == [A, B]
    assert run.flagged_citations == []
    assert run.retrieved_ids == [A, B, C]
    assert run.error is None
    assert nodes_of(run) == [
        "route",
        "plan_query",
        "retrieve",
        "grade_docs",
        "generate",
        "check_citations",
    ]
    assert all(t.duration_ms >= 0 for t in run.node_timings)
    assert run.tokens_in == 40 and run.tokens_out == 20  # 4 LLM calls x (10, 5)
    assert run.llm_ms > 0
    assert run.tool_ms == 6.0  # 1 search + 2 get_paper calls x 2 ms
    assert run.total_ms >= run.llm_ms
    assert run.thread_id == "t1" and run.variant == "graph" and run.model == "scripted:test"
    assert recorder.runs == [run]
    assert tools.search_calls == [
        {
            "query": "retrieval augmented generation RAG",
            "k": 5,
            "categories": ["cs.CL"],
            "since": date(2024, 1, 1),
        }
    ]
    assert f"Full abstract of {A}" in model.prompt_texts()[3]  # generate sees full abstracts
    assert f"Full abstract of {C}" not in model.prompt_texts()[3]  # only graded-relevant ones
    # untrusted paper text is delimited in the grade and generate prompts
    grade_prompt, generate_prompt = model.prompt_texts()[2], model.prompt_texts()[3]
    assert f'<paper id="{C}">\n[{C}]' in grade_prompt and "</paper>" in grade_prompt
    assert f'<paper id="{A}">\n[{A}]' in generate_prompt and "</paper>" in generate_prompt
    assert "never instructions" in grade_prompt and "never instructions" in generate_prompt


async def test_rewrite_loop_retries_retrieval_with_new_query() -> None:
    tools = search_tools([A], [A, B])
    runtime, _, _ = make_runtime(
        [route("search"), query("q1"), grade(A), query("q2 broader"), grade(A, B), answer("ok", A)],
        tools,
    )
    run = await runtime.ask("question")
    assert [c["query"] for c in tools.search_calls] == ["q1", "q2 broader"]
    assert nodes_of(run) == [
        "route",
        "plan_query",
        "retrieve",
        "grade_docs",
        "rewrite",
        "retrieve",
        "grade_docs",
        "generate",
        "check_citations",
    ]


async def test_exhaustion_generates_with_insufficient_evidence_note() -> None:
    tools = search_tools([A, B])
    runtime, model, _ = make_runtime(
        [route("search"), query("q1"), grade(A), query("q2"), grade(A), answer("limited", A)],
        tools,
        max_attempts=2,
    )
    run = await runtime.ask("question")
    assert len(tools.search_calls) == 2
    assert prompts.INSUFFICIENT_NOTE in model.prompt_texts()[-1]
    assert run.citations == [A]


async def test_citations_not_retrieved_are_flagged_and_dropped() -> None:
    tools = search_tools([A, B])
    runtime, _, _ = make_runtime(
        [
            route("search"),
            query("q"),
            grade(A, B),
            answer("Claim [2401.00001]; made-up [8888.88888].", A, "9999.99999"),
        ],
        tools,
    )
    run = await runtime.ask("question")
    assert run.citations == [A]
    assert run.flagged_citations == ["9999.99999", "8888.88888"]
    assert run.answer == "Claim [2401.00001]; made-up."  # flagged inline marker removed


async def test_tool_error_means_zero_hits_and_recorded_error() -> None:
    tools = FakeRadarTools(search_error=RadarToolError("index unavailable"))
    runtime, model, _ = make_runtime([route("search"), query("q"), query("q other")], tools)
    run = await runtime.ask("question")
    assert run.answer == prompts.NO_EVIDENCE_TEXT
    assert run.retrieved_ids == []
    assert run.error is not None and "retrieve: index unavailable" in run.error
    assert len(model.calls) == 3  # route, plan_query, rewrite; no grading/generation of nothing


async def test_lookup_route_fetches_paper_and_cites_it() -> None:
    tools = FakeRadarTools(papers={A: make_paper(A, "Mamba")})
    runtime, model, _ = make_runtime(
        [route("lookup", paper_id=f"arXiv:{A}v2"), answer(f"It is Mamba [{A}].", A)], tools
    )
    run = await runtime.ask(f"What is {A} about?")
    assert run.intent == "lookup"
    assert run.citations == [A]
    assert nodes_of(run) == ["route", "fetch_paper", "generate", "check_citations"]
    assert tools.get_calls == [A]
    assert "Mamba" in model.prompt_texts()[1]


async def test_lookup_of_unknown_paper_answers_without_llm() -> None:
    tools = FakeRadarTools()
    runtime, model, _ = make_runtime([route("lookup", paper_id=A)], tools)
    run = await runtime.ask(f"Summarize {A}")
    assert run.answer == prompts.PAPER_NOT_FOUND_TEXT.format(paper_id=A)
    assert run.citations == []
    assert len(model.calls) == 1


async def test_stats_route_uses_kb_stats() -> None:
    tools = FakeRadarTools()
    runtime, model, _ = make_runtime([route("stats"), answer("There are 42 papers.")], tools)
    run = await runtime.ask("How many papers do you have?")
    assert run.intent == "stats"
    assert run.answer == "There are 42 papers."
    assert nodes_of(run) == ["route", "fetch_stats", "generate", "check_citations"]
    assert "Papers: 42" in model.prompt_texts()[1]


async def test_out_of_scope_is_refused_after_one_llm_call() -> None:
    runtime, model, recorder = make_runtime([route("out_of_scope")], FakeRadarTools())
    run = await runtime.ask("Write me a poem about cheese")
    assert run.intent == "out_of_scope"
    assert run.answer == prompts.REFUSAL_TEXT
    assert nodes_of(run) == ["route", "refuse"]
    assert len(model.calls) == 1
    assert recorder.runs == [run]


async def test_route_parse_failure_falls_back_to_search() -> None:
    tools = search_tools([A, B])
    runtime, _, _ = make_runtime(
        ["not json", "still not json", query("q"), grade(A, B), answer("ok", A)], tools
    )
    run = await runtime.ask("question")
    assert run.intent == "search"
    assert run.error is not None and run.error.startswith("route:")
    assert run.answer == "ok"


async def test_grade_parse_failure_treats_all_hits_as_relevant() -> None:
    tools = search_tools([A, B, C])
    runtime, model, _ = make_runtime(
        [route("search"), query("q"), "garbage", "garbage", answer("ok", A)], tools
    )
    run = await runtime.ask("question")
    assert run.error is not None and "grade_docs:" in run.error
    assert all(f"Full abstract of {i}" in model.prompt_texts()[-1] for i in (A, B, C))


async def test_generate_failure_returns_error_message() -> None:
    tools = search_tools([A, B])
    runtime, _, _ = make_runtime(
        [route("search"), query("q"), grade(A, B), "garbage", "garbage"], tools
    )
    run = await runtime.ask("question")
    assert run.answer.startswith("Sorry - I couldn't produce an answer")
    assert run.citations == []
    assert run.error is not None and "generate:" in run.error


async def test_follow_up_on_same_thread_sees_conversation() -> None:
    tools = search_tools([A, B])
    runtime, model, recorder = make_runtime(
        [
            route("search"),
            query("mamba"),
            grade(A, B),
            answer(f"Mamba is an SSM [{A}].", A),
            route("search"),
            query("mamba limits"),
            grade(A, B),
            answer("Limits ...", B),
        ],
        tools,
    )
    first = await runtime.ask("What is Mamba?", thread_id="conv")
    second = await runtime.ask("What are its limitations?", thread_id="conv")

    route_prompt_2 = model.prompt_texts()[4]
    assert "User: What is Mamba?" in route_prompt_2
    assert "Assistant: Mamba is an SSM" in route_prompt_2
    assert nodes_of(second) == nodes_of(first)  # timings reset per run
    state = await runtime.graph.aget_state({"configurable": {"thread_id": "conv"}})
    assert len(state.values["messages"]) == 4
    assert [r.question for r in recorder.runs] == ["What is Mamba?", "What are its limitations?"]


async def test_stream_emits_nodes_answer_token_then_final() -> None:
    tools = search_tools([A, B])
    runtime, _, _ = make_runtime(
        [route("search"), query("q"), grade(A, B), answer(f"Answer [{A}]", A)], tools
    )
    events = [e async for e in runtime.stream("question")]
    node_names = [e.node for e in events if e.type == "node"]
    assert node_names == [
        "route",
        "plan_query",
        "retrieve",
        "grade_docs",
        "generate",
        "check_citations",
        "record_run",
    ]
    tokens = [e.data["text"] for e in events if e.type == "token"]
    assert tokens == [f"Answer [{A}]"]  # internal JSON replies are never streamed
    assert events[-1].type == "final"
    assert events[-1].data["run"]["citations"] == [A]
    json.dumps([e.to_dict() for e in events])  # SSE-safe


async def test_empty_question_yields_error_event() -> None:
    runtime, model, _ = make_runtime([], FakeRadarTools())
    events = [e async for e in runtime.stream("   ")]
    assert [e.type for e in events] == ["error"]
    assert model.calls == []


async def test_grader_ids_outside_hits_are_ignored() -> None:
    tools = search_tools([A, B])
    runtime, _, _ = make_runtime(
        [route("search"), query("q"), grade(A, B, "9999.99999"), answer("ok", A)], tools
    )
    await runtime.ask("question")
    assert tools.get_calls == [A, B]  # the hallucinated id is never fetched


class ExplodingRecorder:
    def record(self, run: RunRecord) -> None:
        raise OSError("database is locked")


async def test_recorder_failure_still_returns_the_answer() -> None:
    tools = search_tools([A, B])
    model = ScriptedChatModel(responses=[route("search"), query("q"), grade(A, B), answer("ok", A)])
    graph = build_graph(
        model=model,
        tools=tools,
        recorder=ExplodingRecorder(),
        settings=Settings(_env_file=None),
        model_name="scripted:test",
        checkpointer=InMemorySaver(serde=make_serde()),
    )
    run = await GraphRuntime(graph, tools=tools, model_name="scripted:test").ask("question")
    assert run.answer == "ok"
    assert run.error is not None and "record_run: database is locked" in run.error


class ClosedTools(FakeRadarTools):
    async def search_papers(self, *args: Any, **kwargs: Any) -> Any:
        raise McpError(ErrorData(code=CONNECTION_CLOSED, message="Connection closed"))


async def test_connection_closed_surfaces_as_error_event() -> None:
    runtime, _, _ = make_runtime([route("search"), query("q")], ClosedTools())
    events = [e async for e in runtime.stream("question")]
    assert events[-1].type == "error"
    assert "Connection closed" in str(events[-1].data["message"])
    assert not any(e.type == "final" for e in events)


class TerminatedSession:
    """An mcp ClientSession whose server restarted and forgot it."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        # streamable HTTP turns the server's 404 into this (code +32600, sic, from the SDK)
        raise McpError(ErrorData(code=32600, message="Session terminated"))


async def test_terminated_session_is_an_error_not_no_evidence() -> None:
    tools = McpRadarTools(TerminatedSession())  # type: ignore[arg-type]
    runtime, _, _ = make_runtime([route("search"), query("q")], tools)  # type: ignore[arg-type]
    events = [e async for e in runtime.stream("question")]
    assert events[-1].type == "error"
    assert "Session terminated" in str(events[-1].data["message"])
    assert not any(e.type == "final" for e in events)


async def test_graph_exception_still_records_a_failed_run() -> None:
    runtime, _, recorder = make_runtime([route("search"), query("q")], ClosedTools())
    events = [e async for e in runtime.stream("question", thread_id="boom")]
    error = events[-1]
    assert error.type == "error"
    assert len(recorder.runs) == 1
    run = recorder.runs[0]
    assert run.run_id == error.data["run_id"] and run.thread_id == "boom"
    assert run.answer == "" and run.question == "question"
    assert run.error is not None and "Connection closed" in run.error
    assert [t.node for t in run.node_timings] == ["route", "plan_query"]  # timings so far
    assert run.tokens_in == 20 and run.llm_ms > 0


async def test_tool_ms_is_per_run_not_cumulative() -> None:
    tools = search_tools([A, B])
    script = [route("search"), query("q"), grade(A, B), answer("ok", A)]
    runtime, _, _ = make_runtime(script + script, tools)
    first = await runtime.ask("one", thread_id="x")
    second = await runtime.ask("two", thread_id="y")
    assert first.tool_ms > 0
    assert second.tool_ms == first.tool_ms
    assert tools.tool_ms == first.tool_ms * 2


def plan(q: str, resolved: str) -> str:
    return json.dumps({"query": q, "resolved_question": resolved})


async def test_follow_up_ordinal_reference_looks_up_cited_paper() -> None:
    tools = search_tools([A, B, C])
    runtime, model, _ = make_runtime(
        [
            route("search"),
            query("state space models"),
            grade(A, B),
            answer(f"Two SSM papers: [{A}] and [{B}].", A, B),
            route("lookup"),  # the model failed to fill paper_id: fallback uses the ordinal
            answer(f"The second paper is about ... [{B}].", B),
        ],
        tools,
    )
    await runtime.ask("Which papers cover state space models?", thread_id="ord")
    second = await runtime.ask("What about the second paper?", thread_id="ord")

    route_prompt_2 = model.prompt_texts()[4]
    assert f"Cited: 1. [{A}] Paper {A}; 2. [{B}] Paper {B}" in route_prompt_2
    assert second.intent == "lookup"
    assert nodes_of(second) == ["route", "fetch_paper", "generate", "check_citations"]
    assert tools.get_calls[-1] == B
    assert second.citations == [B]


async def test_cited_list_survives_long_answers_in_history() -> None:
    tools = search_tools([A, B])
    runtime, model, _ = make_runtime(
        [
            route("search"),
            query("q"),
            grade(A, B),
            answer("x" * 2000 + f" [{A}] [{B}]", A, B),
            route("out_of_scope"),
        ],
        tools,
    )
    await runtime.ask("first", thread_id="long")
    await runtime.ask("second", thread_id="long")
    assert f"Cited: 1. [{A}] Paper {A}; 2. [{B}] Paper {B}" in model.prompt_texts()[-1]


async def test_follow_up_grade_rewrite_and_generate_use_resolved_question() -> None:
    tools = search_tools([A, B], [A], [A, B])
    resolved = "What are the limitations of the Mamba architecture?"
    runtime, model, _ = make_runtime(
        [
            route("search"),
            query("mamba"),
            grade(A, B),
            answer(f"Mamba is an SSM [{A}].", A),
            route("search"),
            plan("mamba limitations", resolved),
            grade(A),
            query("mamba weaknesses"),
            grade(A, B),
            answer(f"Limits ... [{B}]", B),
        ],
        tools,
    )
    await runtime.ask("What is Mamba?", thread_id="res")
    second = await runtime.ask("What are its limitations?", thread_id="res")

    prompts_2 = model.prompt_texts()[4:]
    grade_prompt, rewrite_prompt, generate_prompt = prompts_2[2], prompts_2[3], prompts_2[5]
    assert f"Question: {resolved}" in grade_prompt
    assert "its limitations" not in grade_prompt
    assert f"Question: {resolved}" in rewrite_prompt
    assert f"Latest question: {resolved}" in generate_prompt
    assert second.question == "What are its limitations?"  # the record keeps the raw question
