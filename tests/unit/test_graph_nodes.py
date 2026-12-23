from datetime import date

from langchain_core.messages import AIMessage, HumanMessage

from radar.config import Settings
from radar.graph.build import build_graph
from radar.graph.nodes import make_route_after_grade, ordinal_index, sanitize_route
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


def test_ordinal_index() -> None:
    assert ordinal_index("what about the second paper?", 3) == 1
    assert ordinal_index("And the 3rd one?", 3) == 2
    assert ordinal_index("the last paper", 3) == 2
    assert ordinal_index("the fifth paper", 2) is None
    assert ordinal_index("that paper", 2) is None


def test_sanitize_route_lookup_falls_back_to_previous_citations() -> None:
    prior = ["2401.00001", "2401.00002"]
    lookup = RouteDecision(intent="lookup")
    assert sanitize_route(lookup, "What about the second paper?", prior)[1].paper_id == prior[1]
    assert sanitize_route(lookup, "and the last one?", prior)[1].paper_id == prior[1]
    # a reference word is ambiguous with two prior citations: search, don't guess
    intent, filters = sanitize_route(lookup, "tell me more about that paper", prior)
    assert (intent, filters.paper_id) == ("search", None)
    intent, filters = sanitize_route(lookup, "and the fourth paper?", prior)
    assert (intent, filters.paper_id) == ("search", None)  # out-of-range ordinal: no guess
    explicit = RouteDecision(intent="lookup", paper_id="2402.00009")
    assert sanitize_route(explicit, "the second paper", prior)[1].paper_id == "2402.00009"


def test_sanitize_route_lookup_fallback_needs_a_paper_reference() -> None:
    prior = ["2401.00001", "2401.00002"]
    lookup = RouteDecision(intent="lookup")
    # no ordinal/reference to a prior paper: a named paper is a search, not prior[0]
    intent, filters = sanitize_route(lookup, "Tell me about the Mamba paper", prior)
    assert (intent, filters.paper_id) == ("search", None)
    # "last week" / "at last" are not ordinals that pick a paper
    question = "what did the paper published last week find"
    assert sanitize_route(lookup, question, prior) == ("search", Filters())
    assert sanitize_route(lookup, "at last, what is BM25?", prior)[0] == "search"
    assert sanitize_route(lookup, "the second paper", prior)[1].paper_id == prior[1]
    assert sanitize_route(lookup, "the 1st study", prior)[1].paper_id == prior[0]


def test_sanitize_route_single_prior_citation_resolves_reference_words() -> None:
    lookup = RouteDecision(intent="lookup")
    only = ["2401.00007"]
    assert sanitize_route(lookup, "what are its limitations?", only) == (
        "lookup",
        Filters(paper_id="2401.00007"),
    )
    assert sanitize_route(lookup, "summarize that paper", only)[1].paper_id == only[0]
    assert sanitize_route(lookup, "Tell me about the Mamba approach", only)[0] == "search"
    # "item" does not contain the word "it"
    assert sanitize_route(lookup, "what is an item embedding", only)[0] == "search"


def test_history_text_keeps_cited_list_untruncated() -> None:
    cited = [{"id": f"2401.0000{i}", "title": f"Title {i}"} for i in range(1, 4)]
    messages = [HumanMessage("q"), AIMessage("y" * 5000, additional_kwargs={"citations": cited})]
    lines = history_text(messages).splitlines()
    assert lines[-1] == (
        "Cited: 1. [2401.00001] Title 1; 2. [2401.00002] Title 2; 3. [2401.00003] Title 3"
    )
    assert lines[1].endswith("...")
