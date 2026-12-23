from datetime import date

from langchain_core.messages import AIMessage, HumanMessage

from radar.config import Settings
from radar.graph.build import build_graph
from radar.graph.nodes import make_route_after_grade, sanitize_route
from radar.graph.prompts import history_text
from radar.graph.recorder import MemoryRunRecorder
from radar.graph.schemas import RouteDecision
from radar.models import Filters
from radar.testing.fakes import FakeRadarTools, ScriptedChatModel


def test_sanitize_route_drops_bad_categories_and_normalizes_id() -> None:
    intent, filters = sanitize_route(
        RouteDecision(
            intent="lookup", categories=["cs.CL", "not a category!"], paper_id="arXiv:2401.01234v2"
        ),
        "tell me about it",
    )
    assert intent == "lookup"
    assert filters == Filters(categories=["cs.CL"], paper_id="2401.01234")


def test_sanitize_route_lookup_without_id_uses_question_or_falls_back() -> None:
    intent, filters = sanitize_route(RouteDecision(intent="lookup"), "what is 2401.01234 about?")
    assert (intent, filters.paper_id) == ("lookup", "2401.01234")
    intent, filters = sanitize_route(RouteDecision(intent="lookup"), "that paper")
    assert (intent, filters.paper_id) == ("search", None)


def test_sanitize_route_keeps_since() -> None:
    _, filters = sanitize_route(RouteDecision(intent="search", since=date(2024, 3, 1)), "q")
    assert filters.since == date(2024, 3, 1)


def test_route_after_grade_rules() -> None:
    decide = make_route_after_grade(max_attempts=2)
    assert decide({"relevant_ids": ["a", "b"], "attempts": 1}) == "generate"
    assert decide({"relevant_ids": ["a"], "attempts": 1}) == "rewrite"
    assert decide({"relevant_ids": [], "attempts": 2}) == "generate"


def test_history_text_keeps_last_turns_and_truncates_long_messages() -> None:
    messages = []
    for i in range(10):
        messages += [HumanMessage(f"q{i}"), AIMessage("x" * 5000)]
    text = history_text(messages)
    lines = text.splitlines()
    assert len(lines) == 6
    assert lines[0] == "User: q7"
    assert all(len(line) <= len("Assistant: ") + 603 for line in lines)


def test_build_graph_has_spec_nodes_and_edges() -> None:
    graph = build_graph(
        model=ScriptedChatModel(),
        tools=FakeRadarTools(),
        recorder=MemoryRunRecorder(),
        settings=Settings(_env_file=None),
        model_name="scripted:test",
    )
    drawn = graph.get_graph()
    assert set(drawn.nodes) == {
        "__start__",
        "__end__",
        "route",
        "plan_query",
        "retrieve",
        "grade_docs",
        "rewrite",
        "generate",
        "check_citations",
        "record_run",
        "refuse",
        "fetch_stats",
        "fetch_paper",
    }
    edges = {(e.source, e.target) for e in drawn.edges}
    assert {
        ("route", "refuse"),
        ("route", "fetch_stats"),
        ("route", "fetch_paper"),
        ("route", "plan_query"),
        ("grade_docs", "rewrite"),
        ("grade_docs", "generate"),
        ("rewrite", "retrieve"),
        ("check_citations", "record_run"),
        ("refuse", "record_run"),
    } <= edges
